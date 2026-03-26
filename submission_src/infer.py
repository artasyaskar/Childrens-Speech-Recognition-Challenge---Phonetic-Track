from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from loguru import logger
from tqdm import tqdm
from transformers import AutoModelForCTC, Wav2Vec2Processor

from audio_utils import AudioConfig, preprocess_audio
from decode import average_logits, beam_decode_ctc, greedy_decode, medoid_vote
from ipa_norm import force_valid_ipa


def load_models(model_dirs: list[Path]) -> tuple[list[torch.nn.Module], Wav2Vec2Processor]:
    models: list[torch.nn.Module] = []
    processor = None
    for d in model_dirs:
        m = AutoModelForCTC.from_pretrained(str(d / "model"))
        m.eval()
        models.append(m)
        if processor is None:
            processor = Wav2Vec2Processor.from_pretrained(str(d / "processor"))
    assert processor is not None
    return models, processor


@torch.inference_mode()
def predict_one(
    models: list[torch.nn.Module],
    processor: Wav2Vec2Processor,
    wav,
    sr: int,
    device: str,
    beam_width: int,
    lm_path: str | None,
    alpha: float,
    beta: float,
) -> str:
    inp = processor([wav], sampling_rate=sr, return_tensors="pt", padding=True)
    inp = {k: v.to(device) for k, v in inp.items()}

    logits_list: list[torch.Tensor] = []
    for m in models:
        m.to(device)
        out = m(**inp)
        logits_list.append(out.logits.detach().cpu())

    # If all models share vocab size, do logit averaging.
    if len({x.shape[-1] for x in logits_list}) == 1:
        logits = average_logits(logits_list)
        if beam_width > 1:
            texts = beam_decode_ctc(
                logits,
                processor,
                beam_width=beam_width,
                lm_path=lm_path,
                alpha=alpha,
                beta=beta,
            )
        else:
            texts = greedy_decode(logits, processor)
        return force_valid_ipa(texts[0])

    # Heterogeneous models (different vocab): decode per-model then vote.
    cands: list[str] = []
    for logits in logits_list:
        if beam_width > 1:
            t = beam_decode_ctc(
                logits,
                processor,
                beam_width=beam_width,
                lm_path=lm_path,
                alpha=alpha,
                beta=beta,
            )[0]
        else:
            t = greedy_decode(logits, processor)[0]
        cands.append(force_valid_ipa(t))
    return medoid_vote(cands)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(Path("Competition_Data").resolve()))
    ap.add_argument("--manifest", type=str, default=str(Path("Competition_Data") / "submission_format_m6IfViy.jsonl"))
    ap.add_argument("--model_dir", type=str, nargs="+", required=True, help="One or more best/ dirs")
    ap.add_argument("--out", type=str, default=str(Path("preds.jsonl").resolve()))
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--lm", type=str, default=None, help="Optional kenlm .arpa/.bin path (used if pyctcdecode+kenlm installed)")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model_dirs = [Path(x) for x in args.model_dir]
    models, processor = load_models(model_dirs)

    audio_cfg = AudioConfig(sample_rate=16000, trim_db=None)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)

    with out_path.open("w", encoding="utf-8") as fw:
        for item in tqdm(list(iter_jsonl(Path(args.manifest)))):
            wav, sr = preprocess_audio(data_dir / item["audio_path"], audio_cfg)
            pred = predict_one(models, processor, wav, sr, args.device, args.beam, args.lm, args.alpha, args.beta)
            fw.write(json.dumps({"utterance_id": item["utterance_id"], "phonetic_text": pred}, ensure_ascii=False) + "\n")

    logger.success(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
