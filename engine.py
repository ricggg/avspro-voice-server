# AVSPro voice server: real-time zero-shot voice conversion engine.
#
# Wraps Seed-VC's real-time model (seed-uvit-tat-xlsr-tiny, https://github.com/Plachtaa/seed-vc, GPL-3.0). The model
# loading is Seed-VC's own `load_models` (imported from its real-time-gui.py, whose module level has no GUI code); the
# per-block inference and the SOLA crossfade below follow that file's `custom_infer` and `audio_callback`, with one
# change: the reference ("prompt") cache lives on each stream instead of in module globals, so several users with
# different voices can share one GPU.
#
# Licence: GPL-3.0 (derived from Seed-VC). See LICENSE.

import importlib.util
import math
import os
import sys
import threading
import time
import types
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

SEEDVC_DIR = os.environ.get("SEEDVC_DIR", "/workspace/seed-vc")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # Seed-VC's real-time recommendations (README benchmark: RTX 3060 laptop, 430 ms total latency).
    block_time: float = _env_float("VC_BLOCK_TIME", 0.18)
    crossfade_time: float = _env_float("VC_CROSSFADE", 0.04)
    extra_time_ce: float = _env_float("VC_EXTRA_CE", 2.5)  # content-encoder left context
    extra_time_dit: float = _env_float("VC_EXTRA_DIT", 0.5)  # DiT left context (must be <= extra_time_ce)
    extra_time_right: float = _env_float("VC_EXTRA_RIGHT", 0.02)
    diffusion_steps: int = int(_env_float("VC_DIFFUSION_STEPS", 10))
    inference_cfg_rate: float = _env_float("VC_CFG_RATE", 0.7)
    max_prompt_length: float = _env_float("VC_MAX_PROMPT", 3.0)  # seconds of the reference used
    silence_dbfs: float = _env_float("VC_SILENCE_DBFS", -50.0)  # below this the block is treated as no speech
    fp16: bool = os.environ.get("VC_FP16", "1") != "0"


class Engine:
    """Loads the model once. `infer` runs on the GPU and must be called from one thread at a time (self.lock)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Seed-VC uses paths relative to its own folder (configs/, checkpoints/).
        os.chdir(SEEDVC_DIR)
        if SEEDVC_DIR not in sys.path:
            sys.path.insert(0, SEEDVC_DIR)
        spec = importlib.util.spec_from_file_location("seedvc_rt", os.path.join(SEEDVC_DIR, "real-time-gui.py"))
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)  # module level = imports + globals only (the GUI lives under __main__)
        rt.device = self.device
        args = types.SimpleNamespace(fp16=settings.fp16, checkpoint_path=None, config_path=None)
        self.model_set = rt.load_models(args)
        (self.model, self.semantic_fn, self.vocoder_fn, self.campplus, self.to_mel, mel_args) = self.model_set
        self.sr: int = int(mel_args["sampling_rate"])
        self.hop: int = int(mel_args["hop_size"])

        s = settings
        self.zc = self.sr // 50
        rnd = lambda t: int(np.round(t * self.sr / self.zc)) * self.zc  # noqa: E731
        self.block_frame = rnd(s.block_time)
        self.block_frame_16k = 320 * self.block_frame // self.zc
        self.crossfade_frame = rnd(s.crossfade_time)
        self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
        self.sola_search_frame = self.zc
        self.extra_frame = rnd(s.extra_time_ce)
        self.extra_frame_right = rnd(s.extra_time_right)
        self.input_len = (
            self.extra_frame + self.crossfade_frame + self.sola_search_frame + self.block_frame + self.extra_frame_right
        )
        self.skip_head = self.extra_frame // self.zc
        self.skip_tail = self.extra_frame_right // self.zc
        self.return_length = (self.block_frame + self.sola_buffer_frame + self.sola_search_frame) // self.zc
        self.cd_difference = max(0.0, s.extra_time_ce - s.extra_time_dit)
        self.fade_in = (
            torch.sin(0.5 * math.pi * torch.linspace(0.0, 1.0, steps=self.sola_buffer_frame, device=self.device)) ** 2
        )
        self.fade_out = 1 - self.fade_in
        self.silence_amp = 10 ** (s.silence_dbfs / 20)
        self._warm_up()

    # ---------------------------------------------------------------- reference voice
    @torch.no_grad()
    def prepare_reference(self, wav: np.ndarray, wav_sr: int):
        """Reference clip -> (prompt_condition, mel2, style2), computed once per stream (custom_infer's cache)."""
        ref = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(self.device)
        if ref.dim() > 1:
            ref = ref.mean(dim=-1)
        if wav_sr != self.sr:
            ref = torchaudio.functional.resample(ref, wav_sr, self.sr)
        ref = ref[: int(self.sr * self.settings.max_prompt_length)]
        if ref.numel() < self.sr // 2:
            raise ValueError("reference clip is shorter than 0.5 s")
        with self.lock:
            ref16 = torchaudio.functional.resample(ref, self.sr, 16000)
            s_ori = self.semantic_fn(ref16.unsqueeze(0))
            feat2 = torchaudio.compliance.kaldi.fbank(ref16.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            style2 = self.campplus(feat2.unsqueeze(0))
            mel2 = self.to_mel(ref.unsqueeze(0))
            lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)
            prompt = self.model.length_regulator(s_ori, ylens=lengths, n_quantizers=3, f0=None)[0]
        return prompt, mel2, style2

    # ---------------------------------------------------------------- one block
    @torch.no_grad()
    def infer(self, ref, input_wav_res: torch.Tensor) -> torch.Tensor:
        prompt, mel2, style2 = ref
        s = self.settings
        with self.lock:
            s_alt = self.semantic_fn(input_wav_res.unsqueeze(0))
            ce_dit_frames = int(self.cd_difference * 50)
            s_alt = s_alt[:, ce_dit_frames:]
            target_len = torch.LongTensor(
                [int((self.skip_head + self.return_length + self.skip_tail - ce_dit_frames) / 50 * self.sr // self.hop)]
            ).to(s_alt.device)
            cond = self.model.length_regulator(s_alt, ylens=target_len, n_quantizers=3, f0=None)[0]
            cat = torch.cat([prompt, cond], dim=1)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16 if s.fp16 else torch.float32):
                vc = self.model.cfm.inference(
                    cat,
                    torch.LongTensor([cat.size(1)]).to(mel2.device),
                    mel2,
                    style2,
                    None,
                    n_timesteps=s.diffusion_steps,
                    inference_cfg_rate=s.inference_cfg_rate,
                )
                vc = vc[:, :, mel2.size(-1):]
                wave = self.vocoder_fn(vc).squeeze()
        out_len = self.return_length * self.sr // 50
        tail_len = self.skip_tail * self.sr // 50
        return wave[-out_len - tail_len: -tail_len].float()

    def _warm_up(self):
        """A few speech-like blocks: compiles the CUDA kernels before the first user, and measures the GPU time per block
        (warm_infer_ms) so the server knows from the start how many streams this GPU can serve in real time."""
        self.warm_infer_ms = None
        try:
            t = np.linspace(0, 1.5, int(1.5 * self.sr), dtype=np.float32)
            ref = self.prepare_reference(0.1 * np.sin(2 * np.pi * 220 * t), self.sr)
            stream = Stream(self, ref)
            n = self.block_frame
            tone = (0.2 * np.sin(2 * np.pi * 180 * np.arange(n) / self.sr)).astype(np.float32)
            times = []
            for _ in range(6):
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                stream.process(tone)
                times.append((time.perf_counter() - t0) * 1000)
            self.warm_infer_ms = float(np.median(times[2:]))  # the first runs include kernel compilation
            print(f"[engine] warm-up done: {self.warm_infer_ms:.0f} ms per {n / self.sr * 1000:.0f} ms block", flush=True)
        except Exception as exc:  # warm-up must never stop the server from starting
            print(f"[engine] warm-up skipped: {exc}", flush=True)


def soft_limit(x: torch.Tensor, knee: float = 0.9) -> torch.Tensor:
    """Peaks above `knee` are bent smoothly toward 1.0 (tanh) instead of being cut flat at 1.0. A flat cut (clamp) on a
    loud syllable is heard as a crackle; this curve is continuous with the same slope at the knee, so it is not."""
    a = x.abs()
    over = a > knee
    if not bool(over.any()):
        return x
    bent = knee + (1.0 - knee) * torch.tanh((a - knee) / (1.0 - knee))
    return torch.where(over, torch.sign(x) * bent, x)


class Stream:
    """One user's live conversion: rolling input buffers + SOLA crossfade state (audio_callback, per connection)."""

    def __init__(self, engine: Engine, ref):
        self.e = engine
        self.ref = ref
        dev = engine.device
        self.input_wav = torch.zeros(engine.input_len, device=dev, dtype=torch.float32)
        self.input_wav_res = torch.zeros(320 * engine.input_len // engine.zc, device=dev, dtype=torch.float32)
        self.sola_buffer = torch.zeros(engine.sola_buffer_frame, device=dev, dtype=torch.float32)
        self.quiet_blocks = 0

    def _push(self, block: np.ndarray) -> torch.Tensor:
        """Appends one input block to the rolling buffers (the model's left context)."""
        e = self.e
        bf = e.block_frame
        x = torch.from_numpy(np.ascontiguousarray(block[:bf], dtype=np.float32)).to(e.device)
        if x.numel() < bf:
            x = F.pad(x, (0, bf - x.numel()))
        self.input_wav[:-bf] = self.input_wav[bf:].clone()
        self.input_wav[-bf:] = x
        self.input_wav_res[: -e.block_frame_16k] = self.input_wav_res[e.block_frame_16k:].clone()
        tail = self.input_wav[-bf - 2 * e.zc:]
        self.input_wav_res[-320 * (bf // e.zc + 1):] = torchaudio.functional.resample(tail, e.sr, 16000)[320:]
        return x

    def skip(self, block: np.ndarray) -> None:
        """A block the GPU had no time for (server backlog): no output for it, but it still goes into the context so the
        next converted block follows on from the real speech, and that block fades in from silence instead of being
        crossfaded with audio from before the gap."""
        x = self._push(block)
        self.quiet_blocks = self.quiet_blocks + 1 if float(x.abs().max()) < self.e.silence_amp else 0
        self.sola_buffer.zero_()

    def process(self, block: np.ndarray) -> np.ndarray:
        """block_frame float32 samples at engine.sr in -> block_frame converted samples out."""
        e = self.e
        bf = e.block_frame
        x = self._push(block)

        # No speech in the last two blocks: send silence (Seed-VC's GUI does the same with a VAD) and save the GPU.
        peak = float(x.abs().max()) if x.numel() else 0.0
        self.quiet_blocks = self.quiet_blocks + 1 if peak < e.silence_amp else 0
        if self.quiet_blocks >= 2:
            infer_wav = torch.zeros(e.input_len - e.extra_frame, device=e.device)
        else:
            infer_wav = e.infer(self.ref, self.input_wav_res)

        # SOLA (from DDSP-SVC, as in Seed-VC's real-time GUI): align and crossfade with the previous block's tail.
        conv_input = infer_wav[None, None, : e.sola_buffer_frame + e.sola_search_frame]
        cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
        cor_den = torch.sqrt(
            F.conv1d(conv_input ** 2, torch.ones(1, 1, e.sola_buffer_frame, device=e.device)) + 1e-8
        )
        corr = cor_nom[0, 0] / cor_den[0, 0]
        offset = int(torch.argmax(corr, dim=0).item()) if corr.numel() > 1 else 0
        infer_wav = infer_wav[offset:]
        infer_wav[: e.sola_buffer_frame] *= e.fade_in
        infer_wav[: e.sola_buffer_frame] += self.sola_buffer * e.fade_out
        self.sola_buffer[:] = infer_wav[bf: bf + e.sola_buffer_frame]
        return soft_limit(infer_wav[:bf]).clamp(-1.0, 1.0).cpu().numpy()
