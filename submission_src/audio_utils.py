from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    peak_target: float = 0.98
    rms_target: float = 0.06
    rms_mix: float = 0.5  # 0=peak-only, 1=rms-only
    trim_db: Optional[float] = None  # e.g. 35.0
    trim_margin_ms: float = 40.0


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # mixdown to mono
    wav = wav.mean(axis=1)
    return wav, int(sr)


def resample_if_needed(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    t = torch.from_numpy(wav).unsqueeze(0)  # [1, T]
    t = torchaudio.functional.resample(t, orig_sr, target_sr)
    return t.squeeze(0).cpu().numpy()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + 1e-12))


def normalize_level(wav: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)) + 1e-12)
    rms = _rms(wav)

    peak_gain = cfg.peak_target / peak
    rms_gain = cfg.rms_target / rms
    gain = (1.0 - cfg.rms_mix) * peak_gain + cfg.rms_mix * rms_gain
    wav = wav * gain

    # final safety clip
    wav = np.clip(wav, -1.0, 1.0)
    return wav.astype(np.float32)


def conservative_trim(wav: np.ndarray, sr: int, trim_db: float, margin_ms: float) -> np.ndarray:
    if wav.size == 0:
        return wav

    # threshold relative to peak
    peak = float(np.max(np.abs(wav)) + 1e-12)
    thr = peak * (10.0 ** (-trim_db / 20.0))
    idx = np.where(np.abs(wav) >= thr)[0]
    if idx.size == 0:
        return wav

    margin = int((margin_ms / 1000.0) * sr)
    start = max(0, int(idx[0]) - margin)
    end = min(wav.shape[0], int(idx[-1]) + margin + 1)
    return wav[start:end]


def preprocess_audio(path: Path, cfg: AudioConfig) -> tuple[np.ndarray, int]:
    wav, sr = load_audio(path)
    wav = resample_if_needed(wav, sr, cfg.sample_rate)
    sr = cfg.sample_rate

    if cfg.trim_db is not None:
        wav = conservative_trim(wav, sr, cfg.trim_db, cfg.trim_margin_ms)

    wav = normalize_level(wav, cfg)
    return wav, sr


def pad_to_multiple(wav: torch.Tensor, multiple: int = 320) -> torch.Tensor:
    # WavLM/Hubert conv feature extractor expects lengths multiple of ~320 for efficiency.
    if wav.dim() != 2:
        raise ValueError(f"Expected wav [B, T], got {tuple(wav.shape)}")
    t = wav.shape[1]
    pad = (multiple - (t % multiple)) % multiple
    if pad == 0:
        return wav
    return torch.nn.functional.pad(wav, (0, pad))
