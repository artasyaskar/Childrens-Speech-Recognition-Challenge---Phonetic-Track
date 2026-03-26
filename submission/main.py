import json
import os
from pathlib import Path

import torch
from loguru import logger
from tqdm import tqdm
from transformers import AutoModelForCTC, Wav2Vec2Processor

from audio_utils import AudioConfig, preprocess_audio
from decode import average_logits, beam_decode_ctc, greedy_decode, medoid_vote
from ipa_norm import force_valid_ipa, validate_ipa_characters


def _parse_model_dirs(src_root: Path) -> list[Path]:
    env = os.getenv("KIDSASR_MODEL_DIRS", "").strip()
    if env:
        parts = [p.strip() for p in env.split(";") if p.strip()]
        return [Path(p) for p in parts]

    default = src_root / "models"
    if default.exists():
        candidates = []
        for p in sorted(default.glob("**/best")):
            if (p / "model").exists() and (p / "processor").exists():
                candidates.append(p)
        if candidates:
            return candidates

    raise FileNotFoundError(
        "No model directories found. Set KIDSASR_MODEL_DIRS to a ';' separated list of 'best' dirs "
        "(each must contain ./model and ./processor), or package them under ./models/**/best in the submission.zip."
    )


def _load_models(model_dirs: list[Path]) -> tuple[list[torch.nn.Module], Wav2Vec2Processor]:
    models = []
    processor = None
    for d in model_dirs:
        logger.info(f"Loading model from: {d}")
        m = AutoModelForCTC.from_pretrained(str(d / "model"))
        m.eval()
        models.append(m)
        if processor is None:
            processor = Wav2Vec2Processor.from_pretrained(str(d / "processor"))
    if processor is None:
        raise RuntimeError("Failed to load processor")
    return models, processor


@torch.inference_mode()
def _predict_batch(models, processor, wavs, sr: int, device: str) -> list[str]:
    beam = int(os.getenv("KIDSASR_BEAM", "1"))
    lm_path = os.getenv("KIDSASR_LM_PATH", "").strip() or None
    alpha = float(os.getenv("KIDSASR_LM_ALPHA", "0.6"))
    beta = float(os.getenv("KIDSASR_LM_BETA", "1.0"))

    inp = processor(wavs, sampling_rate=sr, return_tensors="pt", padding=True)
    inp = {k: v.to(device) for k, v in inp.items()}

    logits_list = []
    for m in models:
        out = m(**inp)
        logits_list.append(out.logits.detach().cpu())

    # If vocab sizes match, average logits then decode.
    if len({x.shape[-1] for x in logits_list}) == 1:
        logits = average_logits(logits_list)
        if beam > 1:
            texts = beam_decode_ctc(logits, processor, beam_width=beam, lm_path=lm_path, alpha=alpha, beta=beta)
        else:
            texts = greedy_decode(logits, processor)
        return [force_valid_ipa(t) for t in texts]

    # Otherwise decode per-model and vote per utterance.
    decoded_per_model: list[list[str]] = []
    for logits in logits_list:
        if beam > 1:
            decoded_per_model.append(
                beam_decode_ctc(logits, processor, beam_width=beam, lm_path=lm_path, alpha=alpha, beta=beta)
            )
        else:
            decoded_per_model.append(greedy_decode(logits, processor))

    out: list[str] = []
    for i in range(len(wavs)):
        cands = [force_valid_ipa(decoded_per_model[m][i]) for m in range(len(decoded_per_model))]
        out.append(medoid_vote(cands))
    return out


def main():
    src_root = Path(__file__).parent.resolve()
    model_dirs = _parse_model_dirs(src_root)

    device = os.getenv("KIDSASR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.getenv("KIDSASR_BATCH_SIZE", "16"))

    models, processor = _load_models(model_dirs)

    for m in models:
        m.to(device)

    audio_cfg = AudioConfig(sample_rate=16000, trim_db=None)

    data_dir = Path("data")
    manifest_path = data_dir / "utterance_metadata.jsonl"
    submission_format_path = data_dir / "submission_format.jsonl"
    submission_path = Path("submission") / "submission.jsonl"
    submission_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest_lines = [line for line in f.readlines() if line.strip()]

    logger.info(f"Processing {len(manifest_lines)} utterances")

    predictions: dict[str, str] = {}
    cur_wavs = []
    cur_ids = []

    step = max(1, len(manifest_lines) // 100)
    with tqdm(total=len(manifest_lines), file=open(os.devnull, "w")) as pbar:
        for idx, line in enumerate(manifest_lines):
            item = json.loads(line)
            wav, sr = preprocess_audio(data_dir / item["audio_path"], audio_cfg)
            cur_wavs.append(wav)
            cur_ids.append(item["utterance_id"])

            if len(cur_wavs) >= batch_size:
                preds = _predict_batch(models, processor, cur_wavs, sr=sr, device=device)
                for u, t in zip(cur_ids, preds, strict=True):
                    predictions[u] = t
                cur_wavs = []
                cur_ids = []

            pbar.update(1)
            if idx % step == 0:
                logger.info(str(pbar))

        if cur_wavs:
            preds = _predict_batch(models, processor, cur_wavs, sr=sr, device=device)
            for u, t in zip(cur_ids, preds, strict=True):
                predictions[u] = t

    invalid = 0
    for t in predictions.values():
        if not validate_ipa_characters(t, raise_error=False):
            invalid += 1
    logger.info(f"Invalid predictions (should be 0): {invalid}")

    logger.info(f"Writing submission file to {submission_path}")
    with submission_format_path.open("r", encoding="utf-8") as fr, submission_path.open(
        "w", encoding="utf-8"
    ) as fw:
        for line in fr:
            item = json.loads(line)
            item["phonetic_text"] = predictions[item["utterance_id"]]
            fw.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.success("Done.")


if __name__ == "__main__":
    main()
