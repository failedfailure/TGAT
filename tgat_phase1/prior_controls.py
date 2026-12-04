"""Mechanistic prior controls: morphological vs. anti-morphological shifted boundaries.

Kept separate from tgat_phase1.boundaries so Phase 1 SHA-256 provenance checks
on frozen runs/pilot manifests remain bit-for-bit valid.
"""

import hashlib
from pathlib import Path
import random

from .boundaries import (
    JAPANESE_ENDINGS,
    JAPANESE_INFLECTION,
    LATIN_WORD,
    MIN_STEM_COUNT,
    SUFFIXES,
    boundary_hints,
    fold_word,
)

PRIOR_MODES = ("morph", "shifted", "random_interior")


def _shifted_offset(cut, start, end):
    """Shift an interior boundary left by 1 char (or right by 1 if at start+1)."""
    if cut - 1 > start:
        return cut - 1
    if cut + 1 < end:
        return cut + 1
    return None


def _random_interior_offset(cut, start, end, key):
    """Pick a deterministic interior char offset distinct from the morph boundary."""
    candidates = [pos for pos in range(start + 1, end) if pos != cut]
    if not candidates:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "little"))
    return rng.choice(candidates)


def boundary_hints_for_mode(text, lang, stems, mode="morph"):
    """Generate boundary hints under 'morph', 'shifted', or 'random_interior'."""
    if mode == "morph":
        return boundary_hints(text, lang, stems)
    if mode not in PRIOR_MODES:
        raise ValueError(f"Unsupported prior mode: {mode!r}; expected one of {PRIOR_MODES}")

    hints = {}
    if lang == "jpn_Jpan":
        for match in JAPANESE_INFLECTION.finditer(text):
            cut = match.start("ending")
            weight = JAPANESE_ENDINGS[match.group("ending")]
            if mode == "shifted":
                pos = _shifted_offset(cut, match.start(), match.end())
            else:
                pos = _random_interior_offset(
                    cut, match.start(), match.end(), f"{lang}:{match.group()}:{cut}"
                )
            if pos is not None and pos != cut:
                hints[pos] = weight
        return hints

    for match in LATIN_WORD.finditer(text):
        surface = match.group()
        word = fold_word(surface, lang)
        if len(word) != len(surface):
            continue
        for suffix, weight in SUFFIXES[lang]:
            cut = len(word) - len(suffix)
            if cut >= 3 and word.endswith(suffix) and stems[lang][word[:cut]] >= MIN_STEM_COUNT:
                morph_pos = match.start() + cut
                if mode == "shifted":
                    pos = _shifted_offset(morph_pos, match.start(), match.end())
                else:
                    pos = _random_interior_offset(
                        morph_pos, match.start(), match.end(), f"{lang}:{word}:{cut}"
                    )
                if pos is not None and pos != morph_pos:
                    hints[pos] = weight
                break
    return hints


def calibrate_lambda(docs, segmenters, stems, target_lang, target_token_delta,
                     mode="shifted", low=0.0, high=32.0, steps=14):
    """Binary-search lambda so token delta on target_lang matches R_morph."""
    lang_docs = [row for row in docs if row["lang"] == target_lang]
    seg = segmenters[target_lang]
    prepared = [
        (row["text"], boundary_hints_for_mode(row["text"], target_lang, stems, mode=mode),
         len(seg.encode(row["text"])))
        for row in lang_docs
    ]

    def delta_at(weight):
        total = 0
        for text, hints, base_len in prepared:
            if not hints or weight == 0.0:
                continue
            ids = seg.encode(text, {offset: weight * conf for offset, conf in hints.items()})
            total += len(ids) - base_len
        return total

    lo, hi = low, high
    hi_delta = delta_at(hi)
    while hi_delta < target_token_delta and hi < 128.0:
        hi *= 2.0
        hi_delta = delta_at(hi)

    best_lambda, best_delta = hi, hi_delta
    best_err = abs(hi_delta - target_token_delta)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        d = delta_at(mid)
        err = abs(d - target_token_delta)
        if err < best_err:
            best_lambda, best_delta, best_err = mid, d, err
        if d < target_token_delta:
            lo = mid
        else:
            hi = mid
    return round(best_lambda, 4), best_delta
