from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from loguru import logger

from cer import corpus_cer
from data import add_duration_bucket, read_jsonl
from ipa_norm import VALID_IPA_CHARS, force_valid_ipa, normalize_ipa, validate_ipa_characters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=str, required=True)
    ap.add_argument("--gt", type=str, required=True)
    ap.add_argument("--train_manifest", type=str, default=str(Path("Competition_Data") / "train_phon_transcripts.jsonl"))
    args = ap.parse_args()

    pred = pd.DataFrame(read_jsonl(Path(args.pred)))
    gt = pd.DataFrame(read_jsonl(Path(args.gt)))

    if "phonetic_text" not in gt.columns:
        raise ValueError("Ground truth jsonl must contain phonetic_text")

    pred["phonetic_text"] = pred["phonetic_text"].fillna("").astype(str).map(force_valid_ipa)
    gt["phonetic_text"] = gt["phonetic_text"].fillna("").astype(str).map(normalize_ipa)

    # invalid char check
    invalid = 0
    for s in pred["phonetic_text"].tolist():
        if not validate_ipa_characters(s, raise_error=False):
            invalid += 1
    logger.info(f"Invalid-char rows (after force_valid_ipa): {invalid} / {len(pred)}")

    merged = gt.merge(pred, on="utterance_id", how="inner", suffixes=("_gt", "_pred")).sort_values("utterance_id")
    logger.info(f"Scoring on {len(merged)} rows")

    overall = corpus_cer(merged["phonetic_text_gt"].tolist(), merged["phonetic_text_pred"].tolist())
    logger.success(f"Overall CER: {overall:.6f}")

    # Add metadata for stratification if available
    train_df = pd.DataFrame(read_jsonl(Path(args.train_manifest)))[
        ["utterance_id", "age_bucket", "audio_duration_sec"]
    ]
    merged = merged.merge(train_df, on="utterance_id", how="left")
    merged = add_duration_bucket(merged)

    for col in ["age_bucket", "duration_bucket"]:
        if col not in merged.columns:
            continue
        logger.info(f"CER by {col}")
        for k, g in merged.groupby(col):
            cer_k = corpus_cer(g["phonetic_text_gt"].tolist(), g["phonetic_text_pred"].tolist())
            logger.info(f"  {col}={k}  n={len(g)}  cer={cer_k:.6f}")


if __name__ == "__main__":
    main()
