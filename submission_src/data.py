from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from audio_utils import AudioConfig, preprocess_audio
from augment import AugmentConfig, apply_augment
from ipa_norm import normalize_ipa


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


@dataclass
class ManifestConfig:
    data_root: Path
    train_manifest: Path
    audio_subdir: str = "audio"


def load_train_df(cfg: ManifestConfig) -> pd.DataFrame:
    items = read_jsonl(cfg.train_manifest)
    df = pd.DataFrame(items)
    # absolute path for training convenience
    df["audio_abs"] = df["audio_path"].apply(lambda p: str((cfg.data_root / p).resolve()))
    df["phonetic_text_norm"] = df["phonetic_text"].apply(normalize_ipa)
    return df


def add_duration_bucket(df: pd.DataFrame) -> pd.DataFrame:
    # heuristic buckets
    bins = [0.0, 0.8, 1.6, 2.5, 4.0, 8.0, 1e9]
    labels = ["<=0.8", "0.8-1.6", "1.6-2.5", "2.5-4", "4-8", ">8"]
    df = df.copy()
    df["duration_bucket"] = pd.cut(df["audio_duration_sec"], bins=bins, labels=labels, include_lowest=True)
    df["duration_bucket"] = df["duration_bucket"].astype(str)
    return df


def make_folds_groupkfold(df: pd.DataFrame, n_splits: int = 5, group_col: str = "child_id", seed: int = 42) -> pd.DataFrame:
    # Deterministic assignment by hashing group id then chunking.
    # This avoids sklearn dependency in the submission runtime.
    df = df.copy()
    groups = df[group_col].astype(str).unique().tolist()
    # stable hash
    def h(x: str) -> int:
        v = 2166136261
        for ch in x:
            v ^= ord(ch)
            v = (v * 16777619) & 0xFFFFFFFF
        return v

    groups_sorted = sorted(groups, key=lambda g: (h(g) ^ seed) & 0xFFFFFFFF)
    fold_for_group = {g: i % n_splits for i, g in enumerate(groups_sorted)}
    df["fold"] = df[group_col].astype(str).map(fold_for_group).astype(int)
    return df


class PhonCtcDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        audio_cfg: AudioConfig,
        data_root: Path = None,
        augment_cfg: Optional[AugmentConfig] = None,
        train: bool = True,
        cache_audio: bool = False,  # Disable caching for speed
    ):
        self.df = df.reset_index(drop=True)
        self.audio_cfg = audio_cfg
        self.data_root = data_root or Path("Competition_Data")
        self.augment_cfg = augment_cfg
        self.train = train
        self.cache_audio = cache_audio and train  # Only cache training data
        self.audio_cache = {} if self.cache_audio else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        
        # Handle audio path - use data_root properly
        audio_path = row["audio_path"]
        if audio_path.startswith("audio/"):
            audio_path = audio_path.replace("audio/", "")
        
        # Use data_root for proper path resolution
        full_audio_path = self.data_root / "audio" / audio_path
        
        # Direct loading without caching for speed
        wav_np, sr = preprocess_audio(full_audio_path, self.audio_cfg)
        wav = torch.from_numpy(wav_np).unsqueeze(0)  # [1, T]

        if self.train and self.augment_cfg is not None:
            wav = apply_augment(wav, sr, self.augment_cfg)

        item = {
            "utterance_id": row["utterance_id"],
            "child_id": row.get("child_id", ""),
            "age_bucket": row.get("age_bucket", "unknown"),
            "audio_duration_sec": float(row.get("audio_duration_sec", wav.shape[1] / sr)),
            "waveform": wav.squeeze(0),  # [T]
            "sampling_rate": sr,
            "text": row.get("phonetic_text", ""),
        }
        return item


def collate_ctc(batch: list[dict[str, Any]], processor, pad_to_multiple: int = 320) -> dict[str, Any]:
    # processor: Wav2Vec2Processor
    wavs = [b["waveform"].numpy() for b in batch]
    srs = [b["sampling_rate"] for b in batch]
    if len(set(srs)) != 1:
        raise ValueError("All sampling rates in batch must match")
    sr = srs[0]

    inputs = processor(wavs, sampling_rate=sr, return_tensors="pt", padding=True)
    if pad_to_multiple is not None:
        # additional right-padding for efficiency
        input_values = inputs["input_values"]
        t = input_values.shape[1]
        pad = (pad_to_multiple - (t % pad_to_multiple)) % pad_to_multiple
        if pad:
            inputs["input_values"] = torch.nn.functional.pad(input_values, (0, pad))
            if "attention_mask" in inputs:
                inputs["attention_mask"] = torch.nn.functional.pad(inputs["attention_mask"], (0, pad))

    out: dict[str, Any] = {
        "input_values": inputs["input_values"],
        "attention_mask": inputs.get("attention_mask", None),
    }

    if "text" in batch[0]:
        labels = processor.tokenizer([b["text"] for b in batch], return_tensors="pt", padding=True)
        out["labels"] = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)

    return out
