# AVSPro voice server

Real-time zero-shot voice changer for AVSPro.tech, self-hosted on one GPU. It speaks the same WebSocket protocol as
VectorClone's voice changer, so the site's browser code does not change. Model: Seed-VC `seed-uvit-tat-xlsr-tiny`
(https://github.com/Plachtaa/seed-vc). Licence: GPL-3.0 (see LICENSE).

## Run on RunPod

1. **Deploy a Pod:**
   - GPU: RTX 4090. An RTX 3090 or A5000 also works.
   - Template: **RunPod PyTorch 2.x** (CUDA 12).
   - Container disk: 30 GB.
   - Volume: 30 GB, mounted at `/workspace`. It keeps the models and pip packages, so restarts take about 1 minute instead of about 8.
   - Expose HTTP port: `8000`.
   - Environment variable: `VOICE_SERVER_SECRET` = a long random value (the same value goes in Vercel).
   - Start command:
     ```
     bash -c "curl -fsSL https://raw.githubusercontent.com/ricggg/avspro-voice-server/main/start.sh | bash"
     ```
2. **Wait for the first start.** The server is ready when `https://<pod-id>-8000.proxy.runpod.net/health` shows `"ok": true`.
3. **Connect the site.** In Vercel (production), set:
   - `VOICE_SERVER_URL` = `https://<pod-id>-8000.proxy.runpod.net`
   - `VOICE_SERVER_SECRET` = the same value as the Pod's
   - `VOICE_ENGINE` = `auto` (own server first, VectorClone when it is down or full), or `selfhosted`
   - Then redeploy.

Optional tuning (Pod env): `VC_MAX_STREAMS` (default 3), `VC_DIFFUSION_STEPS` (10; lower = faster, rougher),
`VC_BLOCK_TIME` (0.18 s), `VC_MAX_PROMPT` (3 s of reference). Watch `last_infer_ms` in `/health`: it must stay below the
block time (180 ms) for every active stream together.

## Protocol

1. `wss://<host>/ws?session_token=<token>`. The site signs the token with HMAC-SHA256. It is single-use, expires after 60 s, and carries the block length.
2. Client sends one binary frame: `[4-byte big-endian length][WAV reference clip]`.
3. Server replies with `{"sample_rate": 22050, "chunk_frames": 3969}`.
4. Int16 mono PCM chunks flow both ways. The server drops the oldest audio rather than fall behind, and it closes the stream when the block ends.
