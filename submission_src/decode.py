from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ipa_norm import force_valid_ipa
from ipa_norm import normalize_ipa


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


@dataclass
class DecodeConfig:
    beam_width: int = 1
    lm_path: Optional[str] = None
    alpha: float = 0.6
    beta: float = 1.0
    hotwords: Optional[list[str]] = None


def greedy_decode(logits: torch.Tensor, processor) -> list[str]:
    # logits: [B, T, V]
    pred_ids = torch.argmax(logits, dim=-1)
    texts = processor.batch_decode(pred_ids)
    return [force_valid_ipa(t) for t in texts]


def _labels_for_pyctcdecode(processor) -> list[str]:
    vocab = processor.tokenizer.get_vocab()
    id_to_token = [""] * len(vocab)
    for tok, idx in vocab.items():
        if idx < 0 or idx >= len(id_to_token):
            continue
        id_to_token[idx] = tok

    blank_id = int(processor.tokenizer.pad_token_id)
    out: list[str] = []
    for i, tok in enumerate(id_to_token):
        if i == blank_id:
            out.append("")
            continue
        if tok == "|":
            out.append(" ")
            continue
        if tok in {"[PAD]", "[UNK]"}:
            out.append("")
            continue
        out.append(tok)
    return out


_DECODER_CACHE: dict[tuple[tuple[str, ...], Optional[str], float, float], object] = {}


def _get_pyctcdecode_decoder(processor, lm_path: Optional[str], alpha: float, beta: float):
    labels = _labels_for_pyctcdecode(processor)
    key = (tuple(labels), lm_path, float(alpha), float(beta))
    if key in _DECODER_CACHE:
        return _DECODER_CACHE[key]

    from pyctcdecode import build_ctcdecoder

    decoder = build_ctcdecoder(labels, kenlm_model_path=lm_path, alpha=alpha, beta=beta)
    _DECODER_CACHE[key] = decoder
    return decoder


def beam_decode_ctc(
    logits: torch.Tensor,
    processor,
    beam_width: int = 100,
    lm_path: Optional[str] = None,
    alpha: float = 0.6,
    beta: float = 1.0,
    hotwords: Optional[list[str]] = None,
) -> list[str]:
    if beam_width <= 1:
        return greedy_decode(logits, processor)

    # Prefer true beam decoding if available.
    try:
        decoder = _get_pyctcdecode_decoder(processor, lm_path=lm_path, alpha=alpha, beta=beta)
    except Exception:
        return greedy_decode(logits, processor)

    # pyctcdecode expects log probs (numpy)
    log_probs = torch.log_softmax(logits, dim=-1).detach().cpu().numpy()
    texts: list[str] = []
    for lp in log_probs:
        if hotwords:
            t = decoder.decode(lp, beam_width=beam_width, hotwords=hotwords)
        else:
            t = decoder.decode(lp, beam_width=beam_width)
        texts.append(force_valid_ipa(t))
    return texts


def medoid_vote(texts: list[str]) -> str:
    # Choose the candidate with minimal sum edit distance to others.
    if not texts:
        return ""
    if len(texts) == 1:
        return force_valid_ipa(texts[0])
    normed = [normalize_ipa(t) for t in texts]
    costs = []
    for i in range(len(normed)):
        c = 0
        for j in range(len(normed)):
            if i == j:
                continue
            c += _levenshtein(normed[i], normed[j])
        costs.append(c)
    best_i = int(min(range(len(costs)), key=lambda i: costs[i]))
    return force_valid_ipa(texts[best_i])


def average_logits(logits_list: list[torch.Tensor]) -> torch.Tensor:
    # logits_list: list of [B, T, V]
    # align lengths by min T (safe if pre-padding used)
    t_min = min(x.shape[1] for x in logits_list)
    xs = [x[:, :t_min] for x in logits_list]
    return torch.stack(xs, dim=0).mean(dim=0)
