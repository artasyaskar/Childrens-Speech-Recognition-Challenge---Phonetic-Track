from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from loguru import logger
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    HubertForCTC,
    WavLMForCTC,
)

from audio_utils import AudioConfig
from augment import AugmentConfig
from cer import corpus_cer
from data import (
    ManifestConfig,
    PhonCtcDataset,
    add_duration_bucket,
    collate_ctc,
    load_train_df,
    make_folds_groupkfold,
)
from ipa_norm import VALID_IPA_CHARS, force_valid_ipa, normalize_ipa


class UnfreezeFeatureExtractorCallback(TrainerCallback):
    def __init__(self, unfreeze_step: int):
        self.unfreeze_step = int(unfreeze_step)
        self.did_unfreeze = False

    def on_step_end(self, args, state, control, **kwargs):
        if self.did_unfreeze:
            return
        if state.global_step >= self.unfreeze_step:
            model = kwargs.get("model")
            if model is None:
                return
            fe = None
            if getattr(model, "wavlm", None) is not None:
                fe = getattr(model.wavlm, "feature_extractor", None)
            elif getattr(model, "hubert", None) is not None:
                fe = getattr(model.hubert, "feature_extractor", None)
            if fe is None:
                return
            for p in fe.parameters():
                p.requires_grad = True
            self.did_unfreeze = True
            logger.info(f"Unfroze feature_extractor at global_step={state.global_step}")


def build_vocab(texts: list[str]) -> dict[str, int]:
    chars = set()
    for t in texts:
        t = normalize_ipa(t)
        chars.update(list(t))

    # Map space to word delimiter token '|'
    chars.discard(" ")
    chars = {c for c in chars if c in VALID_IPA_CHARS and c != " "}
    
    # Add common phonetic markers for better recognition
    phonetic_markers = {"ː", "ˑ", "̆", "̚", "̩", "̪", "̬", "̰", "̼", "̤", "̞", "̥", "̹", "̜", "̟", "̠", "̈", "̋", "̏", "̀", "́", "̂", "̃", "̄", "̊", "̌", "̍"}
    chars.update({c for c in phonetic_markers if c in VALID_IPA_CHARS})

    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    for c in sorted(chars):
        if c in {"[PAD]", "[UNK]", "|"}:
            continue
        vocab[c] = len(vocab)
    return vocab


def save_vocab(vocab: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def compute_metrics_builder(processor: Wav2Vec2Processor):
    def compute_metrics(pred):
        pred_logits = torch.tensor(pred.predictions)
        pred_ids = torch.argmax(pred_logits, dim=-1)
        pred_str = processor.batch_decode(pred_ids)

        # labels
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        label_str = processor.batch_decode(label_ids, group_tokens=False)

        pred_str = [force_valid_ipa(s) for s in pred_str]
        label_str = [normalize_ipa(s) for s in label_str]

        return {"cer": float(corpus_cer(label_str, pred_str))}

    return compute_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=str(Path("Competition_Data").resolve()))
    p.add_argument("--train_manifest", type=str, default=str(Path("Competition_Data") / "train_phon_transcripts.jsonl"))
    p.add_argument("--output_dir", type=str, default=str(Path("outputs") / "ctc"))
    p.add_argument(
        "--arch",
        type=str,
        default="wavlm",
        choices=["wavlm", "hubert", "wav2vec2"],
    )
    p.add_argument("--model_name", type=str, default=None)
    p.add_argument(
        "--vocab_path",
        type=str,
        default=None,
        help="Optional shared vocab json. If provided, all folds/models will share the same vocab for logit ensembling.",
    )

    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--num_folds", type=int, default=5)

    p.add_argument("--max_seconds", type=float, default=10.0)
    p.add_argument("--trim_db", type=float, default=35.0)

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.08)
    p.add_argument("--phonetic_lr_factor", type=float, default=2.0, help="LR multiplier for CTC head")
    p.add_argument("--adaptive_lr", action="store_true", help="Use adaptive LR for phonetic layers")
    p.add_argument("--train_bs", type=int, default=8)
    p.add_argument("--eval_bs", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--freeze_steps", type=int, default=800)
    p.add_argument("--early_stop_patience", type=int, default=10)

    p.add_argument("--grad_ckpt", action="store_true")

    p.add_argument("--mask_time_prob", type=float, default=0.05)
    p.add_argument("--mask_time_length", type=int, default=10)
    p.add_argument("--mask_feature_prob", type=float, default=0.02)
    p.add_argument("--mask_feature_length", type=int, default=64)
    p.add_argument("--layerdrop", type=float, default=0.0)
    p.add_argument("--hidden_dropout", type=float, default=0.1)
    p.add_argument("--attention_dropout", type=float, default=0.1)

    p.add_argument("--no_augment", action="store_true")

    args = p.parse_args()

    if args.model_name is None:
        if args.arch == "wavlm":
            args.model_name = "microsoft/wavlm-large"
        elif args.arch == "hubert":
            args.model_name = "facebook/hubert-large-ls960-ft"
        else:
            args.model_name = "facebook/wav2vec2-large"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mcfg = ManifestConfig(data_root=Path(args.data_root), train_manifest=Path(args.train_manifest))
    df = load_train_df(mcfg)
    df = add_duration_bucket(df)
    df = make_folds_groupkfold(df, n_splits=args.num_folds, group_col="child_id", seed=args.seed)

    df = df[df.audio_duration_sec <= args.max_seconds].reset_index(drop=True)
    logger.info(f"Train rows after max_seconds filter: {len(df)}")

    tr = df[df.fold != args.fold].reset_index(drop=True)
    va = df[df.fold == args.fold].reset_index(drop=True)
    logger.info(f"Fold {args.fold}: train={len(tr)} val={len(va)}")

    # Vocab: either shared or fold-specific
    if args.vocab_path:
        vocab_path = Path(args.vocab_path)
    else:
        vocab = build_vocab(tr.phonetic_text.tolist())
        vocab_path = out_dir / f"vocab_{args.arch}_fold{args.fold}.json"
        save_vocab(vocab, vocab_path)

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        do_lower_case=False,
    )
    feat_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    processor = Wav2Vec2Processor(feature_extractor=feat_extractor, tokenizer=tokenizer)

    audio_cfg = AudioConfig(sample_rate=16000, trim_db=None if args.trim_db <= 0 else float(args.trim_db))
    aug_cfg = None if args.no_augment else AugmentConfig()

    # Pass data_root to dataset
    data_root = Path(args.data_root)
    ds_tr = PhonCtcDataset(tr, audio_cfg=audio_cfg, data_root=data_root, augment_cfg=aug_cfg, train=True)
    ds_va = PhonCtcDataset(va, audio_cfg=audio_cfg, data_root=data_root, augment_cfg=None, train=False)

    def data_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        return collate_ctc(features, processor)

    if args.arch == "wavlm":
        model = WavLMForCTC.from_pretrained(
            args.model_name,
            vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
            ctc_loss_reduction="mean",
            ignore_mismatched_sizes=True,
        )
    elif args.arch == "hubert":
        model = HubertForCTC.from_pretrained(
            args.model_name,
            vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
            ctc_loss_reduction="mean",
            ignore_mismatched_sizes=True,
        )
    else:
        from transformers import Wav2Vec2ForCTC
        model = Wav2Vec2ForCTC.from_pretrained(
            args.model_name,
            vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
            ctc_loss_reduction="mean",
            ignore_mismatched_sizes=True,
        )

    # Enhanced SpecAugment for phonetic robustness
    model.config.mask_time_prob = float(args.mask_time_prob)
    model.config.mask_time_length = int(args.mask_time_length)
    model.config.mask_feature_prob = float(args.mask_feature_prob)
    model.config.mask_feature_length = int(args.mask_feature_length)
    
    # Additional phonetic-specific optimizations
    model.config.layerdrop = float(args.layerdrop)
    model.config.hidden_dropout = float(args.hidden_dropout)
    model.config.attention_dropout = float(args.attention_dropout)
    
    # CTC-specific optimizations for phonetic recognition
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = True
    
    # Apply layer normalization stabilization
    if hasattr(model.config, 'apply_spec_augment'):
        model.config.apply_spec_augment = True
    
    # Enable attention diversity for better phonetic discrimination
    if hasattr(model.config, 'attention_probs_dropout_prob'):
        model.config.attention_probs_dropout_prob = float(args.attention_dropout)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    # Freeze feature extractor initially
    fe = None
    if getattr(model, "wavlm", None) is not None:
        fe = getattr(model.wavlm, "feature_extractor", None)
    elif getattr(model, "hubert", None) is not None:
        fe = getattr(model.hubert, "feature_extractor", None)
    if fe is not None:
        for p_ in fe.parameters():
            p_.requires_grad = False
        logger.info("Froze model.*.feature_extractor")

    # Ensure correct masking
    model.config.ctc_zero_infinity = True
    model.config.pad_token_id = processor.tokenizer.pad_token_id

    run_name = f"{args.arch}_ctc_fold{args.fold}"

    steps_per_epoch = max(1, math.ceil(len(tr) / float(args.train_bs * args.grad_accum)))
    total_steps = int(steps_per_epoch * args.epochs)
    warmup_steps = int(args.warmup_ratio * total_steps)

    targs = TrainingArguments(
        output_dir=str(out_dir / run_name),
        run_name=run_name,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=args.logging_steps,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
        # Performance optimizations
        dataloader_num_workers=0,  # Disable for speed
        dataloader_pin_memory=False,  # Disable for speed
        gradient_checkpointing=args.grad_ckpt,
        # Memory optimizations
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        data_collator=data_collator,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        compute_metrics=compute_metrics_builder(processor),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience),
            UnfreezeFeatureExtractorCallback(unfreeze_step=args.freeze_steps),
        ],
    )

    logger.info("Starting training")
    trainer.train()

    best_dir = out_dir / run_name / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir / "model"))
    processor.save_pretrained(str(best_dir / "processor"))

    # Save fold metadata
    meta = {
        "fold": int(args.fold),
        "num_folds": int(args.num_folds),
        "model_name": args.model_name,
        "max_seconds": float(args.max_seconds),
        "trim_db": float(args.trim_db),
    }
    with (best_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.success(f"Done. Saved to: {best_dir}")


if __name__ == "__main__":
    main()
