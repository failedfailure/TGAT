"""Annotate orthographic predicate targets in the frozen Turkish MultiBLiMP panel.

MultiBLiMP creates subject–verb (SV) and subject–participle (SP) pairs by
reinflecting a treebank target. The frozen input carries the original phenomenon
but no source-sentence IDs or dependency analysis. Substituting one whitespace
field can change a treebank token that is only part of an orthographic word.
The pilot uses the released pair text and phenomenon, with Turkish orthography
and a conservative screen for ambiguous predicate complexes. Selection uses
no scores, model tokenization, or experiment outcomes. This is target-location
annotation. The benchmark's agreement judgments are inherited.

A phenomenon is the coarsest available grouping. Multiple pairs can share the
same original sentence and even the same replacement, so the row IDs and
duplicates are preserved. Grouping by exact good-text hash can capture observed
sentence reuse. The frozen fields cannot identify all related source templates.

https://aclanthology.org/2026.tacl-1.10/
https://huggingface.co/datasets/jumelet/multiblimp
https://universaldependencies.org/tr/index.html
https://tdk.gov.tr/icerik/yazim-kurallari/ek-fiilin-yazilisi/
https://tdk.gov.tr/icerik/yazim-kurallari/soru-eki-mi-mi-mu-munun-yazilisi/
"""

from hashlib import sha256
import re
from unicodedata import category

from .local_target_annotations import PAIR_KEY, byte_span, word_edit


ANNOTATION_VERSION = 1
PANEL = ("multiblimp", "tur_Latn")
PHENOMENA = frozenset(("SP-#", "SP-P", "SV-#", "SV-P"))
FIELD = re.compile(r"\S+")
TURKISH_LOWER = str.maketrans({"I": "ı", "İ": "i"})

# Whole isolated forms, including the alternations observed in the benchmark.
HIGH_VOWEL = r"[ıiuü]"
PAST = rf"[dt]{HIGH_VOWEL}(?:[mnk]|n{HIGH_VOWEL}z|l[ae]r)?"
PRESENT_ENDING = rf"(?:{HIGH_VOWEL}[mz]|s{HIGH_VOWEL}n(?:{HIGH_VOWEL}z)?|l[ae]r)"
EVIDENTIAL = rf"m{HIGH_VOWEL}ş(?:{PRESENT_ENDING})?"
CONDITIONAL = rf"s[ae](?:[mnk]|n{HIGH_VOWEL}z|l[ae]r)?"
COPULA_STEM = rf"(?:{PAST}|{EVIDENTIAL}|{CONDITIONAL}|ken)"
BOUND_FORM = re.compile(rf"(?:y?{COPULA_STEM}|[dt]{HIGH_VOWEL}r|l[ae]rd{HIGH_VOWEL}r|y?{PRESENT_ENDING})")
FREE_COPULA = re.compile(rf"i{COPULA_STEM}")
QUESTION_PARTICLE = re.compile(rf"m{HIGH_VOWEL}(?:y{COPULA_STEM}|y?{PRESENT_ENDING})?")

# Turkish ol- has lexical uses and auxiliary uses. Restrict the latter check
# to recognizable ol- forms beside an immediately preceding verbal form.
OL_FORM = re.compile(r"ol(?:a(?:$|c|m|n|y|r|b)|d[ıiuü]|m[aeu]|s[aeu]|u[rnşy]|$).*")
VERBAL_HOST_ENDING = re.compile(r"(?:[dt][ıiuü]kt[ae]|[ae]c[ae]k|[ıiuü]yor|[aeıiuü]r|m[ıiuü]ş|m[ae]z)$")
# These observed right neighbors are the subject pronoun and quantifier.
LEXICAL_NEIGHBORS = frozenset(("sen", "tüm"))

# Isolated generated forms for which the frozen text reveals a lexical/category
# shift, or a split conditional homograph that a full-form pattern cannot rule out.
AMBIGUOUS_REPLACEMENTS = frozenset((
    ("doğuş", "doğdun"),
    ("edinmişiz", "etmişsin"),
    ("evdir", "evliyim"),
))
EXTRA_BOUND_FORMS = frozenset(("seniz",))


def lexical_limits(field):
    """Locate the core of a surface field inside unchanged punctuation."""
    start, end = 0, len(field)
    while start < end and category(field[start]).startswith("P"):
        start += 1
    while end > start and category(field[end - 1]).startswith("P"):
        end -= 1
    return start, end


def lower(word):
    return word.translate(TURKISH_LOWER).lower()


def neighbor(fields, index, *, right=False):
    """Get an immediate neighbor, respecting intervening punctuation."""
    if not 0 <= index < len(fields):
        return ""
    value = fields[index].group()
    if right:
        start, end = lexical_limits(value)
        if start == 0:
            value = value[:end]
    return lower(value) if value.isalpha() else ""


def exclusion(words, before, after):
    if any("\u0307" in word for word in words):
        return "generated_combining_dot"
    if not all(word.isalpha() for word in words):
        return "nonalphabetic_target"
    good, bad = (lower(word) for word in words)
    if good == bad:
        return "capitalization_only"
    if any(QUESTION_PARTICLE.fullmatch(word) for word in (good, bad)):
        return "question_particle_target"
    # dur is a real imperative in the dursun/dur paradigm, as well as a bound
    # copular allomorph in the treebank segmentation.
    if {good, bad} != {"dur", "dursun"} and any(
        BOUND_FORM.fullmatch(word) or word in EXTRA_BOUND_FORMS for word in (good, bad)
    ):
        return "separated_bound_suffix"
    if any(FREE_COPULA.fullmatch(word) or word.startswith("değil") for word in (good, bad)):
        return "ambiguous_copular_target"
    if ((after not in LEXICAL_NEIGHBORS and BOUND_FORM.fullmatch(after))
            or FREE_COPULA.fullmatch(after) or after.startswith("değil")
            or (OL_FORM.fullmatch(good) and VERBAL_HOST_ENDING.search(before))
            or (OL_FORM.fullmatch(after) and VERBAL_HOST_ENDING.search(good))):
        return "adjacent_auxiliary_or_copula"
    if (good, bad) in AMBIGUOUS_REPLACEMENTS:
        return "ambiguous_lexical_or_category_change"
    return None


def side_target(sentence, start, word, edit):
    end = start + len(word)
    splice_start = start - int(start > 0 and sentence[start - 1] == " ")
    edit_start, edit_end = (start + offset for offset in edit)
    return {
        "target_word": word,
        "lexical_span": byte_span(sentence, start, end),
        "splice_span": byte_span(sentence, splice_start, end),
        "edit_span": byte_span(sentence, edit_start, edit_end),
        "edit_char_span": [edit_start, edit_end],
    }


def replacement(good, bad):
    good_fields, bad_fields = (list(FIELD.finditer(sentence)) for sentence in (good, bad))
    if len(good_fields) != len(bad_fields):
        return "altered_field_count", None
    differences = [index for index, (left, right) in enumerate(zip(good_fields, bad_fields))
                   if left.group() != right.group()]
    if len(differences) != 1:
        return "requires_one_replaced_field", None
    index = differences[0]
    good_field, bad_field = good_fields[index], bad_fields[index]
    good_left, good_right = lexical_limits(good_field.group())
    bad_left, bad_right = lexical_limits(bad_field.group())
    good_start, good_end = good_field.start() + good_left, good_field.start() + good_right
    bad_start, bad_end = bad_field.start() + bad_left, bad_field.start() + bad_right
    if good[:good_start] != bad[:bad_start] or good[good_end:] != bad[bad_end:]:
        return "text_differs_outside_target", None
    words = (good[good_start:good_end], bad[bad_start:bad_end])
    before = neighbor(good_fields, index - 1)
    after = neighbor(good_fields, index + 1, right=True)
    reason = exclusion(words, before, after)
    if reason:
        return reason, None
    good_edit, bad_edit = word_edit(*words)
    return None, (side_target(good, good_start, words[0], good_edit),
                  side_target(bad, bad_start, words[1], bad_edit))


def annotate(pair):
    if (pair["dataset"], pair["lang"]) != PANEL or pair["phenomenon"] not in PHENOMENA:
        raise ValueError("Expected a frozen MultiBLiMP Turkish agreement pair")
    row = {field: pair[field] for field in PAIR_KEY}
    reason, spans = replacement(pair["good"], pair["bad"])
    role = "agreeing_participle" if pair["phenomenon"].startswith("SP-") else "agreeing_predicate"
    row.update(
        annotation_version=ANNOTATION_VERSION,
        template_family=pair["phenomenon"],
        target_role=role if spans else None,
        status="annotated" if spans else "excluded",
        reason=reason,
    )
    for index, side in enumerate(("good", "bad")):
        row[f"{side}_text_sha256"] = sha256(pair[side].encode("utf-8")).hexdigest()
        row[side] = spans[index] if spans else None
    return row
