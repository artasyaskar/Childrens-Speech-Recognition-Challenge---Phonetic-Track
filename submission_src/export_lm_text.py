from __future__ import annotations

import argparse
import json
from pathlib import Path

from ipa_norm import normalize_ipa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_manifest", type=str, default=str(Path("Competition_Data") / "train_phon_transcripts.jsonl"))
    ap.add_argument("--out", type=str, default=str(Path("outputs") / "lm" / "train.txt"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with Path(args.train_manifest).open("r", encoding="utf-8") as fr, out.open("w", encoding="utf-8") as fw:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = normalize_ipa(str(obj.get("phonetic_text", "")))
            if t:
                fw.write(t + "\n")


if __name__ == "__main__":
    main()
