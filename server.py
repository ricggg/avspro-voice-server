# AVSPro voice server: the WebSocket service the AVSPro site's voice changer connects to.
#
# Same wire protocol as VectorClone's voice changer, so the browser code (lib/voiceConversion.ts) is unchanged:
#   1. connect to  wss://<host>/ws?session_token=<token minted by the AVSPro site>
#   2. client sends ONE binary frame: [4-byte big-endian length][WAV bytes of the target-voice reference]
#   3. server replies once with JSON {"sample_rate": <sr>, "chunk_frames": <n>}
#   4. client streams int16 mono PCM chunks at sample_rate; server answers each with the converted chunk.
#
# Tokens are HMAC-SHA256 signed by the site with VOICE_SERVER_SECRET (see lib/selfVoice.ts in the site):
#   base64url(json {"u": user, "s": session, "d": block_seconds, "exp": unix_seconds, "n": nonce}) + "." + base64url(hmac)
# "d" is the block length the site recorded; the stream is closed after it (like a VectorClone block) and the browser
# opens the next block on its own.
#
# Environment: VOICE_SERVER_SECRET (required), VC_MAX_STREAMS (upper limit, default 3), plus the VC_* model settings in
# engine.py. The real limit is measured: the server times its own GPU work and only offers as many slots as it can serve
# in real time (see capacity()), so a slower GPU or heavier settings never make every voice break up.
# Licence: GPL-3.0 (derived from Seed-VC). See LICENSE.

import asyncio
import base64
import hashlib
import hmac
import io
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from engine import Engine, Settings, Stream

SECRET = os.environ.get("VOICE_SERVER_SECRET", "").encode()
MAX_STREAMS = max(1, int(os.environ.get("VC_MAX_STREAMS", "3")))
HANDSHAKE_TIMEOUT_S = 20
IDLE_TIMEOUT_S = 30
MAX_REFERENCE_BYTES = 8 * 1024 * 1024
BLOCK_GRACE_S = 15  # extra time past the block length, so the browser's own block switch happens first
DEFAULT_BLOCK_S = 600
MAX_BACKLOG_BLOCKS = 3  # blocks waiting for the GPU before the oldest are dropped (stay real time, never drift)

app = FastAPI(title="AVSPro voice server", docs_url=None, redoc_url=None)
engine: Engine | None = None
gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
active = 0
used_nonces: dict[str, float] = {}
stats = {"started_at": time.time(), "streams_total": 0, "blocks": 0, "dropped": 0, "last_infer_ms": 0.0}
GPU_BUDGET = 0.85  # share of each block's real time the GPU may spend; the rest is headroom for jitter
infer_ema_ms: float | None = None  # average GPU time of a speech block (silent blocks are skipped on the GPU)


def capacity() -> int:
    """Streams this GPU can convert in real time at the current settings, capped by VC_MAX_STREAMS."""
    if engine is None:
        return 0
    if not infer_ema_ms:
        return MAX_STREAMS
    block_ms = engine.block_frame / engine.sr * 1000
    return max(1, min(MAX_STREAMS, int(GPU_BUDGET * block_ms // infer_ema_ms)))


def _timed_process(stream, block):
    t0 = time.perf_counter()
    out = stream.process(block)
    return out, (time.perf_counter() - t0) * 1000


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def verify_token(token: str) -> dict | None:
    if not SECRET or not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    want = hmac.new(SECRET, body.encode(), hashlib.sha256).digest()
    try:
        if not hmac.compare_digest(want, _b64d(sig)):
            return None
        claims = json.loads(_b64d(body))
    except Exception:
        return None
    now = time.time()
    if not isinstance(claims, dict) or float(claims.get("exp", 0)) < now:
        return None
    nonce = str(claims.get("n", ""))
    # Prune spent nonces, then refuse a token that was already used (one connection per mint).
    for k, exp in list(used_nonces.items()):
        if exp < now:
            used_nonces.pop(k, None)
    if not nonce or nonce in used_nonces:
        return None
    used_nonces[nonce] = float(claims["exp"])
    return claims


@app.on_event("startup")
async def _load():
    global engine
    if not SECRET:
        raise RuntimeError("VOICE_SERVER_SECRET is not set")
    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(gpu, lambda: Engine(Settings()))
    global infer_ema_ms
    infer_ema_ms = getattr(engine, "warm_infer_ms", None) or None
    print(f"[server] model ready: sr={engine.sr} block={engine.block_frame} gpu_ms={infer_ema_ms} capacity={capacity()}", flush=True)


@app.get("/health")
async def health():
    ready = engine is not None
    cap = capacity()
    return JSONResponse(
        {
            "ok": ready,
            "active": active,
            "capacity": cap,
            "free": max(0, cap - active) if ready else 0,
            "sample_rate": engine.sr if ready else None,
            "last_infer_ms": round(stats["last_infer_ms"], 1),
            "avg_infer_ms": round(infer_ema_ms or 0.0, 1),
            "dropped_blocks": stats["dropped"],
            "uptime_s": int(time.time() - stats["started_at"]),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global active
    claims = verify_token(ws.query_params.get("session_token", ""))
    await ws.accept()
    if claims is None:
        await ws.close(code=4401, reason="invalid or expired session token")
        return
    if engine is None:
        await ws.close(code=1013, reason="model is loading")
        return
    if active >= capacity():
        await ws.close(code=1013, reason="voice server is full")
        return
    active += 1
    stats["streams_total"] += 1
    loop = asyncio.get_running_loop()
    try:
        # 2. handshake: one binary frame [len][wav]
        msg = await asyncio.wait_for(ws.receive_bytes(), timeout=HANDSHAKE_TIMEOUT_S)
        if len(msg) < 4:
            await ws.close(code=4400, reason="bad handshake")
            return
        (n,) = struct.unpack(">I", msg[:4])
        if n != len(msg) - 4 or n > MAX_REFERENCE_BYTES:
            await ws.close(code=4400, reason="bad handshake length")
            return
        wav, wav_sr = sf.read(io.BytesIO(msg[4:]), dtype="float32", always_2d=False)
        ref = await loop.run_in_executor(gpu, engine.prepare_reference, wav, int(wav_sr))
        stream = Stream(engine, ref)

        # 3. format
        bf = engine.block_frame
        await ws.send_text(json.dumps({"sample_rate": engine.sr, "chunk_frames": bf}))

        # 4. audio: incoming chunks are re-cut into exact blocks; the GPU worker handles them in order and drops the
        # oldest when it falls behind, so the voice stays live instead of lagging further and further.
        pending = np.zeros(0, dtype=np.float32)
        queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

        async def worker():
            global infer_ema_ms
            while True:
                block = await queue.get()
                while queue.qsize() >= MAX_BACKLOG_BLOCKS:
                    block = queue.get_nowait()
                    stats["dropped"] += 1
                out, ms = await loop.run_in_executor(gpu, _timed_process, stream, block)
                stats["last_infer_ms"] = ms
                if ms > 20:  # a speech block (silence skips the model and takes ~2 ms)
                    infer_ema_ms = ms if infer_ema_ms is None else 0.9 * infer_ema_ms + 0.1 * ms
                stats["blocks"] += 1
                pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                await ws.send_bytes(pcm)

        try:
            block_s = max(60.0, float(claims.get("d", DEFAULT_BLOCK_S)))
        except (TypeError, ValueError):
            block_s = float(DEFAULT_BLOCK_S)
        deadline = time.monotonic() + block_s + BLOCK_GRACE_S

        task = asyncio.create_task(worker())
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    await ws.close(code=1000, reason="voice block ended")
                    break
                data = await asyncio.wait_for(ws.receive_bytes(), timeout=min(IDLE_TIMEOUT_S, left))
                samples = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
                pending = np.concatenate([pending, samples])
                while pending.size >= bf:
                    await queue.put(pending[:bf].copy())
                    pending = pending[bf:]
        finally:
            task.cancel()
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except Exception as exc:
        print(f"[server] stream error: {exc!r}", flush=True)
        try:
            await ws.close(code=1011, reason="voice server error")
        except Exception:
            pass
    finally:
        active -= 1
