from __future__ import annotations

from dataclasses import dataclass

from ipa_norm import normalize_ipa


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # O(min(n, m)) space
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
class CerStats:
    edits: int
    ref_chars: int

    @property
    def cer(self) -> float:
        return self.edits / max(1, self.ref_chars)


def cer(ref: str, hyp: str) -> CerStats:
    ref_n = normalize_ipa(ref)
    hyp_n = normalize_ipa(hyp)
    return CerStats(edits=_levenshtein(ref_n, hyp_n), ref_chars=len(ref_n))


def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    edits = 0
    ref_chars = 0
    for r, h in zip(refs, hyps, strict=True):
        s = cer(r, h)
        edits += s.edits
        ref_chars += s.ref_chars
    return edits / max(1, ref_chars)
