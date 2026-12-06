#!/usr/bin/env bash
# RunPod start command for the AVSPro voice server (RunPod's official PyTorch template, CUDA 12.x).
# Installs once into /workspace (the persistent volume), then starts the server on port 8000.
# Pod environment: VOICE_SERVER_SECRET (required, same value as the site's), optional VC_* settings (engine.py).
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PYTHONUNBUFFERED=1 TQDM_DISABLE=1
# Seed-VC (written for torch 2.4) loads its published checkpoints with plain torch.load; torch >= 2.6 defaults to
# weights_only=True, which can refuse them. Same behaviour as the torch Seed-VC was built for.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p /workspace && cd /workspace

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
  # Only what Seed-VC's real-time model imports (its full requirements.txt also pins a torch build, the desktop GUI and
  # web-app packages that do not install on newer images). torch/torchaudio come from the image.
  pip install --no-cache-dir "numpy<2" "transformers==4.46.3" "huggingface-hub>=0.28.1,<1" "munch==4.0.0" "einops==0.8.0"     "descript-audio-codec==1.0.0" "librosa==0.10.2" scipy "hydra-core==1.3.2" pyyaml python-dotenv soundfile tqdm matplotlib
  pip install --no-cache-dir -r avspro-voice-server/requirements.txt
  python -c "import torch, torchaudio; print('[start] torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  touch /workspace/.vc-deps-ok
fi

cd avspro-voice-server
exec python -m uvicorn server:app --host 0.0.0.0 --port 8000 --ws-ping-interval 20 --ws-ping-timeout 20 --no-access-log --log-level warning
