from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torchaudio


@dataclass
class AugmentConfig:
    speed_probs: tuple[float, float, float] = (0.2, 0.6, 0.2)
    speeds: tuple[float, float, float] = (0.9, 1.0, 1.1)
    pitch_shift_prob: float = 0.35
    pitch_semitones: tuple[int, int] = (-2, 2)
    noise_prob: float = 0.6
    snr_db_range: tuple[float, float] = (5.0, 25.0)
    rir_prob: float = 0.25
    rir_seconds: float = 0.25
    specaug_prob: float = 0.0  # enable if using log-mel frontend
    # Phonetic-specific augmentations
    time_stretch_prob: float = 0.3
    time_stretch_range: tuple[float, float] = (0.8, 1.2)
    frequency_mask_prob: float = 0.2
    frequency_mask_range: tuple[int, int] = (2, 5)


def _rand_uniform(a: float, b: float) -> float:
    return a + (b - a) * random.random()


def speed_perturb(wav: torch.Tensor, sr: int, speed: float) -> torch.Tensor:
    if speed == 1.0:
        return wav
    # resample trick: change sample rate then resample back
    new_sr = int(sr * speed)
    wav2 = torchaudio.functional.resample(wav, sr, new_sr)
    wav3 = torchaudio.functional.resample(wav2, new_sr, sr)
    return wav3


def pitch_shift(wav: torch.Tensor, sr: int, semitones: float) -> torch.Tensor:
    if semitones == 0:
        return wav
    # torchaudio pitch_shift works on CPU/GPU (uses sox effect chain)
    return torchaudio.functional.pitch_shift(wav, sr, n_steps=semitones)


def add_noise_snr(wav: torch.Tensor, snr_db: float) -> torch.Tensor:
    # white noise
    noise = torch.randn_like(wav)
    sig_pow = wav.pow(2).mean().clamp_min(1e-12)
    noise_pow = noise.pow(2).mean().clamp_min(1e-12)
    target_noise_pow = sig_pow / (10 ** (snr_db / 10.0))
    noise = noise * torch.sqrt(target_noise_pow / noise_pow)
    return (wav + noise).clamp(-1.0, 1.0)


def add_simple_rir(wav: torch.Tensor, sr: int, seconds: float) -> torch.Tensor:
    # Lightweight synthetic RIR: exponentially decaying noise kernel
    k_len = max(16, int(seconds * sr))
    t = torch.arange(k_len, device=wav.device, dtype=wav.dtype)
    decay = torch.exp(-t / (0.04 * sr))
    kernel = torch.randn(k_len, device=wav.device, dtype=wav.dtype) * decay
    kernel = kernel / (kernel.abs().sum().clamp_min(1e-12))
    # conv1d expects [B, C, T]
    x = wav.unsqueeze(1)
    k = kernel.view(1, 1, -1)
    y = torch.nn.functional.conv1d(x, k, padding=k_len - 1)
    y = y.squeeze(1)
    # keep original length
    y = y[:, : wav.shape[1]]
    return y.clamp(-1.0, 1.0)


def time_stretch(wav: torch.Tensor, stretch_factor: float) -> torch.Tensor:
    """Time stretching for better phoneme boundary learning"""
    if stretch_factor == 1.0:
        return wav
    # Use resampling for time stretching
    orig_len = wav.shape[1]
    new_len = int(orig_len * stretch_factor)
    if new_len <= 0:
        return wav
    # Interpolate to new length
    wav_stretched = torch.nn.functional.interpolate(
        wav.unsqueeze(1), size=new_len, mode='linear', align_corners=False
    ).squeeze(1)
    return wav_stretched


def frequency_mask(wav: torch.Tensor, mask_params: int) -> torch.Tensor:
    """Frequency masking for phonetic robustness"""
    # Apply random frequency masking in the time domain
    mask_size = random.randint(1, mask_params)
    mask_start = random.randint(0, max(0, wav.shape[1] - mask_size))
    wav[:, mask_start:mask_start + mask_size] = 0.0
    return wav


def apply_augment(wav: torch.Tensor, sr: int, cfg: AugmentConfig) -> torch.Tensor:
    # wav: [1, T] or [B, T]
    if wav.dim() != 2:
        raise ValueError(f"Expected wav [B, T], got {tuple(wav.shape)}")

    # Speed
    speed = random.choices(cfg.speeds, weights=cfg.speed_probs, k=1)[0]
    wav = speed_perturb(wav, sr, speed)

    # Pitch
    if random.random() < cfg.pitch_shift_prob:
        st_min, st_max = cfg.pitch_semitones
        semitones = random.randint(st_min, st_max)
        if semitones != 0:
            wav = pitch_shift(wav, sr, semitones)

    # Noise
    if random.random() < cfg.noise_prob:
        snr = _rand_uniform(*cfg.snr_db_range)
        wav = add_noise_snr(wav, snr)

    # Reverb
    if random.random() < cfg.rir_prob:
        wav = add_simple_rir(wav, sr, cfg.rir_seconds)
    
    # Phonetic-specific augmentations
    # Time stretching for better phoneme boundary learning
    if random.random() < cfg.time_stretch_prob:
        stretch_factor = _rand_uniform(*cfg.time_stretch_range)
        wav = time_stretch(wav, stretch_factor)
    
    # Frequency masking for phonetic robustness
    if random.random() < cfg.frequency_mask_prob:
        mask_params = random.randint(*cfg.frequency_mask_range)
        wav = frequency_mask(wav, mask_params)

    return wav.clamp(-1.0, 1.0)
