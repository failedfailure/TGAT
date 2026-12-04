"""Universal ByteLevel Unigram path rescorer for multi-model Phase 2 replication.

Supports any HuggingFace ByteLevel BPE model converted to Unigram by LangMAP
(Qwen3, SmolLM2, OLMo-2, etc.):
- Dynamically uses the model's own HF pre_tokenizer (Split+ByteLevel,
  Digits+ByteLevel, Punct+ByteLevel+Digits, etc.) rather than hardcoded regexes.
- Handles added_tokens whether inside the base vocab (e.g. SmolLM2 ID 0) or
  appended after the base vocab (e.g. Qwen3).
- Preserves exact tie-breaking semantics of the native Rust Unigram Viterbi
  decoder and verifies 100% zero-weight parity against pinned native LangMAP.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
import json
import math
import re

from tgat_phase1.data import LANGUAGES, read_json
from tgat_phase1.rescoring import BYTE_FROM_SYMBOL
from tgat_phase1.tokenization import langmap_paths


def _decode_bytelevel_symbol(token_str):
    """Convert a GPT-2 ByteLevel token string back to raw UTF-8 bytes."""
    return bytes(BYTE_FROM_SYMBOL[ch] for ch in token_str)


def _strip_bytelevel_pretokenizer_json(pretok_cfg):
    """Return a pre_tokenizer JSON without trailing ByteLevel, if possible."""
    if pretok_cfg is None:
        return None
    if pretok_cfg.get("type") == "Sequence":
        items = list(pretok_cfg.get("pretokenizers", []))
        if items and items[-1].get("type") == "ByteLevel" and not items[-1].get("use_regex", False):
            remaining = items[:-1]
            if not remaining:
                return None
            if len(remaining) == 1:
                return remaining[0]
            return {"type": "Sequence", "pretokenizers": remaining}
    return None


def _build_hf_pretokenizer(config):
    """Build a lightweight HF Tokenizer whose pre_tokenizer matches tokenizer.json."""
    from tokenizers import Tokenizer

    # Construct a minimal Tokenizer JSON with only normalizer + pre_tokenizer.
    # Keeping the full config's pre_tokenizer preserves exact Rust behavior.
    minimal = {
        "version": config.get("version", "1.0"),
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": config.get("pre_tokenizer"),
        "post_processor": None,
        "decoder": config.get("decoder"),
        "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0]]},
    }
    tok = Tokenizer.from_str(json.dumps(minimal))
    return tok.pre_tokenizer


class GenericFrozenUnigram:
    """Lossless ByteLevel Unigram Viterbi rescorer with arbitrary HF pre_tokenizer."""

    def __init__(self, vocab, added_tokens=(), pre_tokenizer=None, *, add_prefix_space=False):
        self.pre_tokenizer = pre_tokenizer
        self.add_prefix_space = add_prefix_space
        self.added_ids = {}
        special_ids = set()
        for tok in added_tokens:
            content = tok["content"]
            tid = tok["id"]
            if content:
                self.added_ids[content] = tid
                if tok.get("special", False):
                    special_ids.add(tid)

        # Build id -> raw bytes mapping and piece -> (id, score) lookup.
        max_id = max([len(vocab) - 1, *(tok["id"] for tok in added_tokens)], default=-1)
        self.pieces = [b""] * (max_id + 1)
        self.entries = {}
        for index, (token_str, score) in enumerate(vocab):
            if index in special_ids:
                self.pieces[index] = token_str.encode("utf-8")
                continue
            try:
                raw = _decode_bytelevel_symbol(token_str)
            except KeyError:
                # Non-ByteLevel special/control entry inside vocab
                self.pieces[index] = token_str.encode("utf-8")
                continue
            self.pieces[index] = raw
            if raw and math.isfinite(score):
                # Preserve first ID on duplicate byte representations if any.
                if raw not in self.entries:
                    self.entries[raw] = (index, float(score))

        # Populate any appended added_tokens beyond vocab length.
        for tok in added_tokens:
            tid = tok["id"]
            if not self.pieces[tid]:
                self.pieces[tid] = tok["content"].encode("utf-8")

        if not self.entries:
            raise ValueError("Vocabulary contains no valid ByteLevel entries")

        lengths = defaultdict(set)
        for piece in self.entries:
            lengths[piece[0]].add(len(piece))
        self.lengths = {byte: sorted(sizes) for byte, sizes in lengths.items()}

        literals = sorted(self.added_ids, key=len, reverse=True)
        self.added_pattern = re.compile("|".join(map(re.escape, literals))) if literals else None

    @lru_cache(maxsize=65536)
    def best_path(self, raw, bonuses=()):
        """Solve a pretoken lattice in increasing start order, retaining ties."""
        end = len(raw)
        weights = dict(bonuses)
        scores = [-math.inf] * (end + 1)
        scores[0] = 0.0
        back = [None] * (end + 1)
        for start, first_byte in enumerate(raw):
            base_score = scores[start]
            if base_score == -math.inf:
                continue
            for size in self.lengths[first_byte]:
                stop = start + size
                if stop > end:
                    break
                entry = self.entries.get(raw[start:stop])
                if entry is None:
                    continue
                index, score = entry
                candidate = base_score + score
                if stop in weights:
                    candidate += weights[stop]
                if candidate > scores[stop]:
                    scores[stop] = candidate
                    back[stop] = start, index
        result = []
        while end:
            step = back[end]
            if step is None:
                raise ValueError(f"Unigram lattice has no valid path for bytes: {raw!r}")
            end, index = step
            result.append(index)
        return tuple(reversed(result))

    def _pretokenize_segment(self, text, seg_start, seg_end):
        """Yield (char_start, char_end, raw_bytes) for a non-special text segment."""
        part = text[seg_start:seg_end]
        if not part:
            return
        if self.pre_tokenizer is None:
            raw = part.encode("utf-8")
            if self.add_prefix_space and seg_start == 0 and not raw.startswith(b" "):
                raw = b" " + raw
            yield seg_start, seg_end, raw
            return
        # HF tokenizers' pre_tokenize_str returns (piece_str, (start, end)) where
        # offsets are Unicode character indices into `part`.
        # When ByteLevel is included in pre_tokenizer, piece_str is ByteLevel-encoded.
        for piece_str, (local_start, local_end) in self.pre_tokenizer.pre_tokenize_str(part):
            raw = _decode_bytelevel_symbol(piece_str)
            yield seg_start + local_start, seg_start + local_end, raw

    def spans(self, text):
        start = 0
        added = self.added_pattern.finditer(text) if self.added_pattern else ()
        for match in added:
            if match.start() > start:
                for left, right, raw in self._pretokenize_segment(text, start, match.start()):
                    yield left, right, raw, None
            yield match.start(), match.end(), None, self.added_ids[match.group()]
            start = match.end()
        if start < len(text):
            for left, right, raw in self._pretokenize_segment(text, start, len(text)):
                yield left, right, raw, None

    def encode(self, text, rewards=None):
        """Return token IDs with bonuses at internal Unicode character offsets."""
        if not text:
            raise ValueError("Cannot encode empty text")
        rewards = rewards or {}
        positions = sorted(rewards)
        ids = []
        for start, end, raw, special in self.spans(text):
            if special is not None:
                ids.append(special)
                continue
            offsets = positions[bisect_right(positions, start):bisect_left(positions, end)]
            if offsets:
                # Account for optional leading space added by ByteLevel(add_prefix_space=True)
                raw_span = text[start:end].encode("utf-8")
                prefix_shift = len(raw) - len(raw_span)
                bonuses = tuple(
                    (prefix_shift + len(text[start:offset].encode("utf-8")), rewards[offset])
                    for offset in offsets if rewards[offset]
                )
            else:
                bonuses = ()
            ids.extend(self.best_path(raw, bonuses))
        reconstructed = b"".join(self.pieces[index] for index in ids)
        expected_bytes = text.encode("utf-8")
        if reconstructed != expected_bytes:
            if not (self.add_prefix_space and reconstructed == b" " + expected_bytes):
                raise ValueError("GenericFrozenUnigram produced a non-reversible path")
        return tuple(ids)

    def boundaries(self, text, ids):
        """Project token ends onto character offsets, excluding UTF-8 fragments."""
        offsets = accumulate(len(char.encode("utf-8")) for char in text)
        characters = {byte: i for i, byte in enumerate(offsets, 1)}
        ends = accumulate(len(self.pieces[index]) for index in ids)
        return {characters[end] for end in ends if end in characters and characters[end] < len(text)}


def _has_add_prefix_space(pretok_cfg):
    if not isinstance(pretok_cfg, dict):
        return False
    if pretok_cfg.get("type") == "ByteLevel":
        return bool(pretok_cfg.get("add_prefix_space", False))
    if pretok_cfg.get("type") == "Sequence":
        return any(_has_add_prefix_space(item) for item in pretok_cfg.get("pretokenizers", []))
    return False


def load_generic_segmenters(langmap_dir):
    """Load GenericFrozenUnigram segmenters for all languages in a LangMAP directory."""
    original = read_json(langmap_dir / "model_tokenizer/tokenizer.json")
    original_vocab = original["model"]["vocab"]
    component_keys = ("normalizer", "pre_tokenizer", "decoder", "post_processor", "added_tokens")

    segmenters = {}
    for lang, path in langmap_paths(langmap_dir).items():
        config = read_json(path)
        model = config["model"]
        vocab = model["vocab"]
        if model["type"] != "Unigram" or model.get("byte_fallback", False):
            raise ValueError(f"{path}: expected a ByteLevel Unigram model without byte_fallback")
        for key in component_keys:
            if config.get(key) != original.get(key):
                raise ValueError(f"{path}: tokenizer component {key!r} differs from original")
        if len(vocab) != len(original_vocab):
            raise ValueError(f"{path}: vocab size {len(vocab)} != original {len(original_vocab)}")
        if any(original_vocab.get(piece) != index for index, (piece, _) in enumerate(vocab)):
            raise ValueError(f"{path}: token-to-ID mapping differs from original")

        hf_pretok = _build_hf_pretokenizer(config)
        add_prefix = _has_add_prefix_space(config.get("pre_tokenizer"))
        segmenters[lang] = GenericFrozenUnigram(
            vocab,
            config.get("added_tokens", ()),
            pre_tokenizer=hf_pretok,
            add_prefix_space=add_prefix,
        )
    return segmenters


def verify_zero_weight_parity(langmap_dir, splits_dict, segmenters):
    """Verify 100% exact token-ID match between GenericFrozenUnigram(lambda=0) and native LangMAP."""
    from tokenizers import Tokenizer

    native = {lang: Tokenizer.from_file(str(path)) for lang, path in langmap_paths(langmap_dir).items()}
    report = {}
    for split_name, rows in splits_dict.items():
        counts = {lang: {"checked": 0, "identical": 0, "mismatched": 0} for lang in LANGUAGES}
        mismatches = []
        for row in rows:
            lang, text = row["lang"], row["text"]
            nat_ids = tuple(native[lang].encode(text, add_special_tokens=False).ids)
            gen_ids = segmenters[lang].encode(text)
            stats = counts[lang]
            stats["checked"] += 1
            if nat_ids == gen_ids:
                stats["identical"] += 1
            else:
                stats["mismatched"] += 1
                if len(mismatches) < 10:
                    idx = next((i for i, (a, b) in enumerate(zip(nat_ids, gen_ids)) if a != b),
                               min(len(nat_ids), len(gen_ids)))
                    mismatches.append({
                        "doc_id": row["id"], "lang": lang, "first_diff": idx,
                        "native_len": len(nat_ids), "generic_len": len(gen_ids),
                        "native_slice": list(nat_ids[max(0, idx - 2):idx + 3]),
                        "generic_slice": list(gen_ids[max(0, idx - 2):idx + 3]),
                    })
        counts["all"] = {
            k: sum(counts[lang][k] for lang in LANGUAGES)
            for k in ("checked", "identical", "mismatched")
        }
        report[split_name] = {"by_language": counts, "mismatches": mismatches}
    return report
