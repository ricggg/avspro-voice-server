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
import subprocess
import time
import urllib.request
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
user_streams: dict[str, int] = {}  # user id -> open streams (a block renewal briefly overlaps the old stream)
used_nonces: dict[str, float] = {}
stats = {"started_at": time.time(), "streams_total": 0, "blocks": 0, "dropped": 0, "last_infer_ms": 0.0}
# Idle self-stop (RunPod): with no stream for this long the pod stops itself, so an idle GPU costs nothing. The site starts
# it again when someone turns the voice changer on. 0 disables it (for a pod you run by hand).
IDLE_STOP_S = int(os.environ.get("VC_IDLE_STOP_S", "120"))
last_activity = time.time()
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


def _timed_process(stream, block, skipped):
    t0 = time.perf_counter()
    for b in skipped:  # blocks dropped for being late still feed the model's context (cheap: no inference)
        stream.skip(b)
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
    asyncio.create_task(_idle_watch())
    print(f"[server] model ready: sr={engine.sr} block={engine.block_frame} gpu_ms={infer_ema_ms} capacity={capacity()}", flush=True)


def _touch():
    global last_activity
    last_activity = time.time()


def _stop_this_pod() -> bool:
    """Stop this RunPod pod with its own pod-scoped key (RUNPOD_API_KEY / RUNPOD_POD_ID are set by RunPod in every pod)."""
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod:
        return False
    if key:
        try:
            req = urllib.request.Request(
                f"https://api.runpod.io/v2/pods/{pod}/action",
                data=json.dumps({"action": "stop"}).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as res:
                if 200 <= res.status < 300:
                    return True
        except Exception as exc:
            print(f"[server] idle stop via API failed: {exc!r}", flush=True)
    try:  # fallback: runpodctl, preinstalled in RunPod pods
        return subprocess.run(["runpodctl", "pod", "stop", pod], timeout=30).returncode == 0
    except Exception as exc:
        print(f"[server] idle stop via runpodctl failed: {exc!r}", flush=True)
        return False


async def _idle_watch():
    if IDLE_STOP_S <= 0 or not os.environ.get("RUNPOD_POD_ID"):
        return
    while True:
        await asyncio.sleep(30)
        if active == 0 and time.time() - last_activity >= IDLE_STOP_S:
            print(f"[server] idle for {IDLE_STOP_S}s: stopping this pod", flush=True)
            if await asyncio.get_running_loop().run_in_executor(None, _stop_this_pod):
                return
            _touch()  # failed: try again after another idle period (the site's cron also stops idle pods)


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
            # Anonymous ids of users streaming here, so the site sends a user's next voice block to the same pod.
            "users": [hashlib.sha256(u.encode()).hexdigest()[:16] for u in user_streams],
            "idle_s": 0 if active else int(time.time() - last_activity),
            "idle_stop_s": IDLE_STOP_S,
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
    user = str(claims.get("u", ""))
    # A user who is already streaming here may open one overlapping stream: the next voice block connects before the
    # old one is closed. Anyone else waits for a free slot.
    renewing = bool(user) and user_streams.get(user, 0) == 1
    if active >= capacity() and not renewing:
        await ws.close(code=1013, reason="voice server is full")
        return
    active += 1
    if user:
        user_streams[user] = user_streams.get(user, 0) + 1
    stats["streams_total"] += 1
    _touch()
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
                skipped = []
                while queue.qsize() >= MAX_BACKLOG_BLOCKS:
                    skipped.append(block)
                    block = queue.get_nowait()
                    stats["dropped"] += 1
                out, ms = await loop.run_in_executor(gpu, _timed_process, stream, block, skipped)
                stats["last_infer_ms"] = ms
                if ms > 20 and not skipped:  # a speech block (silence skips the model and takes ~2 ms)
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
        if user:
            left = user_streams.get(user, 1) - 1
            if left > 0:
                user_streams[user] = left
            else:
                user_streams.pop(user, None)
        _touch()
