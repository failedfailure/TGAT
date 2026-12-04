"""Construct scoring paths using the shared Qwen ID-to-byte mapping."""

from dataclasses import dataclass
from itertools import accumulate
from math import ceil
import re


WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
SIDES = ("good", "bad")
MATCHING = {
    "max_token_count_delta_difference_per_side": 1,
    "max_relative_position_difference_per_side": 0.40,
    "max_byte_length_difference_per_side": "max(2, ceil(target_bytes / 2))",
    "ranking": ["changed-side mismatch", "token-count delta distance", "byte-length distance",
                "relative-position distance", "lowest good and bad byte starts"],
}


@dataclass(frozen=True)
class TokenPath:
    ids: tuple[int, ...]
    offsets: dict[int, int]

    @classmethod
    def from_text(cls, text, ids, pieces):
        ids = tuple(ids)
        chunks = [pieces[token] for token in ids]
        if not chunks or any(not chunk for chunk in chunks) or b"".join(chunks) != text.encode("utf-8"):
            raise ValueError("Complete token path failed its byte round trip")
        return cls(ids, {end: index for index, end in enumerate(accumulate(map(len, chunks)), 1)} | {0: 0})

    def split(self, span):
        start, end = span
        if start not in self.offsets or end not in self.offsets:
            return None
        begin, finish = self.offsets[start], self.offsets[end]
        return self.ids[:begin], self.ids[begin:finish], self.ids[finish:]


def whole_paths(text, language, router, pieces):
    return tuple(TokenPath.from_text(text, router.encode(text, language, group), pieces)
                 for group in ("G4", "G1"))


def byte_offsets(text):
    return (0, *accumulate(len(char.encode("utf-8")) for char in text))


def validate_span(text, site):
    offsets = byte_offsets(text)
    preceding = text.encode("utf-8")
    lexical_start, lexical_end = site["lexical_span"]
    splice_start, splice_end = site["splice_span"]
    edit_start, edit_end = site["edit_span"]
    if not all(offset in offsets for offset in (lexical_start, lexical_end, splice_start,
                                                splice_end, edit_start, edit_end)):
        raise ValueError("An annotation offset splits a UTF-8 character")
    expected_start = lexical_start - int(lexical_start > 0 and preceding[lexical_start - 1:lexical_start] == b" ")
    if not (splice_start == expected_start <= lexical_start <= edit_start <= edit_end <= lexical_end == splice_end
            and lexical_start < lexical_end
            and preceding[lexical_start:lexical_end].decode("utf-8") == site["target_word"]):
        raise ValueError("Annotation does not match the frozen target and whitespace rule")
    return splice_start, splice_end


def compose_path(parts):
    left, target, right = parts
    return {"ids": left + target + right, "target": (len(left), len(left) + len(target))}


def local_paths(text, routes, span, pieces):
    native, alternate = (route.split(span) for route in routes)
    if native is None or alternate is None:
        return None
    variants = {
        "A": compose_path(native),
        "T": compose_path((native[0], alternate[1], native[2])),
        "O": compose_path((alternate[0], native[1], alternate[2])),
        "F": compose_path(alternate),
    }
    raw = text.encode("utf-8")
    for variant in variants.values():
        if b"".join(pieces[token] for token in variant["ids"]) != raw:
            raise ValueError("Mixed token path failed its byte round trip")
    start, end = variants["T"]["target"]
    if variants["T"]["ids"][:start] != native[0] or variants["T"]["ids"][end:] != native[2]:
        raise ValueError("Target-only intervention changed the outside token IDs")
    return variants


def word_spans(text):
    boundaries = byte_offsets(text)
    for match in WORD.finditer(text):
        start = match.start()
        if start and text[start - 1] == " ":
            start -= 1
        yield boundaries[start], boundaries[match.end()]


def unchanged_word_spans(pair, targets):
    """Align context words by byte identity on each side of the annotated edit."""
    good, bad = (pair[side].encode("utf-8") for side in SIDES)
    common_start = next((i for i, (a, b) in enumerate(zip(good, bad)) if a != b), min(len(good), len(bad)))
    common_end = next((i for i, (a, b) in enumerate(zip(reversed(good), reversed(bad))) if a != b),
                      min(len(good), len(bad)))
    good_left, good_right = targets["good"]
    bad_left, bad_right = targets["bad"]
    offset = len(bad) - len(good)
    bad_words = set(word_spans(pair["bad"]))
    for start, end in word_spans(pair["good"]):
        if end <= min(common_start, good_left, bad_left):
            peer = (start, end)
        elif start >= max(len(good) - common_end, good_right, bad_right - offset):
            peer = (start + offset, end + offset)
        else:
            continue
        if peer in bad_words and good[start:end] == bad[peer[0]:peer[1]]:
            yield {"good": (start, end), "bad": peer}


def intervention_info(routes, span, size):
    native, alternate = (route.split(span) for route in routes)
    if native is None or alternate is None:
        return None
    start, end = span
    return native[1] != alternate[1], len(alternate[1]) - len(native[1]), end - start, (start + end) / (2 * size)


def matched_control(pair, targets, routes, pieces, length_limit):
    sizes = {side: len(pair[side].encode("utf-8")) for side in SIDES}
    target = [intervention_info(routes[side], targets[side], sizes[side]) for side in SIDES]
    ranked = []
    for candidate in unchanged_word_spans(pair, targets):
        control = [intervention_info(routes[side], candidate[side], sizes[side]) for side in SIDES]
        if any(info is None for info in control) or not any(info[0] for info in control):
            continue
        differences = [[abs(a - b) for a, b in zip(original, match)]
                       for original, match in zip(target, control)]
        if any(delta[1] > 1 or delta[2] > max(2, ceil(info[2] / 2)) or delta[3] > 0.40
               for info, delta in zip(target, differences)):
            continue
        paths = {side: local_paths(pair[side], routes[side], candidate[side], pieces)["T"] for side in SIDES}
        if any(len(path["ids"]) > length_limit for path in paths.values()):
            continue
        rank = tuple(sum(values) for values in zip(*differences)) + (candidate["good"][0], candidate["bad"][0])
        ranked.append((rank, candidate, paths, differences))
    if not ranked:
        return None
    _, spans, paths, differences = min(ranked, key=lambda row: row[0])
    return {"span": spans, "paths": paths, "differences": dict(zip(SIDES, differences))}
