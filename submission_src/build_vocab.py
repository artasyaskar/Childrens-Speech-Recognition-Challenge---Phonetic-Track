from __future__ import annotations

import argparse
import json
from pathlib import Path

from ipa_norm import VALID_IPA_CHARS, normalize_ipa


def build_vocab_from_jsonl(train_manifest: Path) -> dict[str, int]:
    chars = set()
    with train_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = normalize_ipa(str(obj.get("phonetic_text", "")))
            chars.update(list(t))

    chars.discard(" ")
    chars = {c for c in chars if c in VALID_IPA_CHARS and c != " "}

    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    for c in sorted(chars):
        if c in vocab:
            continue
        vocab[c] = len(vocab)
    return vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_manifest", type=str, default=str(Path("Competition_Data") / "train_phon_transcripts.jsonl"))
    ap.add_argument("--out", type=str, default=str(Path("outputs") / "shared_vocab.json"))
    args = ap.parse_args()

    vocab = build_vocab_from_jsonl(Path(args.train_manifest))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
