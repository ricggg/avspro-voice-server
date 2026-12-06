#!/usr/bin/env bash
# RunPod start command for the AVSPro voice server (any RunPod PyTorch 2.x + CUDA 12 template).
# Installs once into /workspace (the persistent volume), then starts the server on port 8000.
# Pod environment: VOICE_SERVER_SECRET (required, same value as the site's), optional VC_* settings (engine.py).
set -euo pipefail
cd /workspace

SEEDVC_COMMIT=51383efd921027683c89e5348211d93ff12ac2a8
export HF_HOME=/workspace/hf
export SEEDVC_DIR=/workspace/seed-vc

if [ ! -d seed-vc ]; then
  git clone https://github.com/Plachtaa/seed-vc.git seed-vc
  git -C seed-vc checkout "$SEEDVC_COMMIT"
fi

if [ -d avspro-voice-server/.git ]; then
  git -C avspro-voice-server pull --ff-only || true
else
  git clone https://github.com/ricggg/avspro-voice-server.git avspro-voice-server
fi

if [ ! -f /workspace/.vc-deps-ok ]; then
  # Seed-VC's requirements without torch (keep the image's CUDA build) and without its desktop GUI / Windows extras.
  grep -viE '^(--|torch|torchvision|torchaudio|gradio|freesimplegui|sounddevice|pyaudio|triton|onnxruntime-gpu|jiwer|modelscope|funasr)' \
    seed-vc/requirements.txt > /tmp/seedvc-req.txt
  pip install --no-cache-dir -r /tmp/seedvc-req.txt
  pip install --no-cache-dir -r avspro-voice-server/requirements.txt
  touch /workspace/.vc-deps-ok
fi

cd avspro-voice-server
exec python -m uvicorn server:app --host 0.0.0.0 --port 8000 --ws-ping-interval 20 --ws-ping-timeout 20 --no-access-log
