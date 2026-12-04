"""Annotate singleton lexical targets in the frozen English BLiMP panel.

Only the normalized pair text and published paradigm identity enter annotation.
The target roles follow the published BLiMP descriptions and examples (Table 4):
https://aclanthology.org/2020.tacl-1.25/
https://github.com/alexwarstadt/blimp/tree/3e56b06fcabca9b30822fc66435fca6b1aa40bb1
https://github.com/alexwarstadt/data_generation/tree/blimp/generation_projects/blimp
"""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re


ANNOTATION_VERSION = 1
PAIR_KEY = ("dataset", "lang", "phenomenon", "id")
WORD = r"[^\W\d_]+(?:['’\-][^\W\d_]+)*"
TOKEN = re.compile(rf"(?P<word>{WORD})|[^\s]")

# Each grouping keeps related paradigms together for held-out prediction folds.
# BLiMP's released rows carry a paradigm UID but no finer generator-template ID.
TARGETS = (
    ("anaphor_agreement", "reflexive", ("anaphor_gender_agreement", "anaphor_number_agreement")),
    ("animacy", "agent_head", ("animate_subject_passive", "animate_subject_trans")),
    ("verb_argument_structure", "verb", ("causative", "drop_argument", "inchoative", "intransitive", "transitive")),
    ("determiner_noun_agreement", "noun", (
        "determiner_noun_agreement_1", "determiner_noun_agreement_irregular_1",
        "determiner_noun_agreement_with_adj_irregular_1",
        "determiner_noun_agreement_with_adjective_1",
    )),
    ("determiner_noun_agreement", "demonstrative", (
        "determiner_noun_agreement_2", "determiner_noun_agreement_irregular_2",
        "determiner_noun_agreement_with_adj_2", "determiner_noun_agreement_with_adj_irregular_2",
    )),
    ("subject_verb_agreement", "agreeing_verb", (
        "distractor_agreement_relational_noun", "distractor_agreement_relative_clause",
        "irregular_plural_subject_verb_agreement_1", "regular_plural_subject_verb_agreement_1",
    )),
    ("subject_verb_agreement", "subject_head", (
        "irregular_plural_subject_verb_agreement_2", "regular_plural_subject_verb_agreement_2",
    )),
    ("raising", "selecting_predicate", (
        "existential_there_object_raising", "existential_there_subject_raising",
        "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2",
    )),
    ("existential_there_quantification", "quantifier", ("existential_there_quantifiers_1",)),
    ("irregular_participle", "verb_form", (
        "irregular_past_participle_adjectives", "irregular_past_participle_verbs",
    )),
    ("npi", "polarity_item", ("npi_present_1", "npi_present_2")),
    ("npi", "only_licensor", ("only_npi_licensor_present",)),
    ("npi", "negation_licensor", ("sentential_negation_npi_licensor_present",)),
    ("passive", "verb", ("passive_1", "passive_2")),
    ("principle_A", "reflexive", ("principle_A_c_command", "principle_A_domain_2")),
    ("principle_A", "embedded_subject", ("principle_A_case_1",)),
    ("principle_A", "embedded_verb_form", ("principle_A_case_2",)),
    ("principle_A", "embedded_object", ("principle_A_domain_1",)),
    ("superlative_quantification", "subject_quantifier", ("superlative_quantifiers_2",)),
    ("island", "embedded_wh_word_or_subject", ("wh_island",)),
    ("wh_gap", "embedded_clause_marker", (
        "wh_vs_that_no_gap", "wh_vs_that_no_gap_long_distance",
        "wh_vs_that_with_gap", "wh_vs_that_with_gap_long_distance",
    )),
)

EXCLUSIONS = (
    ("island", "distributed_or_moved_target", (
        "adjunct_island", "complex_NP_island", "coordinate_structure_constraint_complex_left_branch",
        "coordinate_structure_constraint_object_extraction", "left_branch_island_echo_question",
        "left_branch_island_simple_question", "sentential_subject_island",
    )),
    ("ellipsis", "distributed_or_moved_target", ("ellipsis_n_bar_1", "ellipsis_n_bar_2")),
    ("existential_there_quantification", "distributed_or_moved_target", ("existential_there_quantifiers_2",)),
    ("npi", "distributed_or_moved_target", (
        "matrix_question_npi_licensor_present", "only_npi_scope", "sentential_negation_npi_scope",
    )),
    ("principle_A", "distributed_or_moved_target", ("principle_A_domain_3", "principle_A_reconstruction")),
    ("superlative_quantification", "multiword_target", ("superlative_quantifiers_1",)),
    ("wh_gap", "distributed_or_moved_target", (
        "wh_questions_object_gap", "wh_questions_subject_gap", "wh_questions_subject_gap_long_distance",
    )),
)

TARGET_BY_UID = {uid: (family, role) for family, role, uids in TARGETS for uid in uids}
EXCLUSION_BY_UID = {uid: (family, reason) for family, reason, uids in EXCLUSIONS for uid in uids}

REFLEXIVES = frozenset(("himself", "herself", "itself", "themselves"))
DEMONSTRATIVES = frozenset(("this", "that", "these", "those"))
ADVERBS = frozenset(("also", "certainly", "clearly", "often", "really", "fortunately", "probably"))
WH_WORDS = frozenset(("who", "what"))
WORD_CONSTRAINTS = {
    "reflexive": (REFLEXIVES, REFLEXIVES),
    "demonstrative": (DEMONSTRATIVES, DEMONSTRATIVES),
    "quantifier": (frozenset(("a", "few", "many", "no", "some")), frozenset(("all", "each", "every", "most"))),
    "polarity_item": (ADVERBS, frozenset(("ever",))),
    "only_licensor": (frozenset(("only",)), frozenset(("even",))),
    "negation_licensor": (frozenset(("not",)), ADVERBS),
    "embedded_subject": (frozenset(("he", "she", "they")), REFLEXIVES),
    "embedded_object": (frozenset(("him", "her", "them")), REFLEXIVES),
    "subject_quantifier": (frozenset(("a", "each", "every", "some", "that", "the", "this")), frozenset(("no",))),
    "embedded_wh_word_or_subject": (frozenset(("he", "it", "she", "they")), WH_WORDS),
    "embedded_clause_marker": (WH_WORDS | {"that"}, WH_WORDS | {"that"}),
}


def byte_span(text, start, end):
    return [len(text[:start].encode("utf-8")), len(text[:end].encode("utf-8"))]


def word_edit(good, bad):
    """Return minimal character edit offsets inside the two target words."""
    start = 0
    shorter = min(len(good), len(bad))
    while start < shorter and good[start] == bad[start]:
        start += 1
    good_end, bad_end = len(good), len(bad)
    while good_end > start and bad_end > start and good[good_end - 1] == bad[bad_end - 1]:
        good_end -= 1
        bad_end -= 1
    return (start, good_end), (start, bad_end)


def side_target(text, match, edit):
    start, end = match.span()
    splice_start = start - 1 if start > 0 and text[start - 1] == " " else start
    edit_start, edit_end = (start + offset for offset in edit)
    return {
        "target_word": match.group(),
        "lexical_span": byte_span(text, start, end),
        "splice_span": byte_span(text, splice_start, end),
        "edit_span": byte_span(text, edit_start, edit_end),
        "edit_char_span": [edit_start, edit_end],
    }


def replacement(good, bad, role):
    good_matches = list(TOKEN.finditer(good))
    bad_matches = list(TOKEN.finditer(bad))
    good_tokens = [match.group() for match in good_matches]
    bad_tokens = [match.group() for match in bad_matches]
    differences = [
        opcode for opcode in SequenceMatcher(a=good_tokens, b=bad_tokens, autojunk=False).get_opcodes()
        if opcode[0] != "equal"
    ]
    if not differences:
        return "no_lexical_edit", None
    if len(differences) != 1:
        return "distributed_or_moved_edit", None
    kind, good_start, good_end, bad_start, bad_end = differences[0]
    if kind != "replace":
        return f"token_{kind}", None
    if good_end - good_start != 1 or bad_end - bad_start != 1:
        return "multiword_replacement", None
    good_match, bad_match = good_matches[good_start], bad_matches[bad_start]
    if good_match.lastgroup != "word" or bad_match.lastgroup != "word":
        return "nonlexical_replacement", None
    if (good[:good_match.start()] != bad[:bad_match.start()]
            or good[good_match.end():] != bad[bad_match.end():]):
        return "text_differs_outside_target", None
    good_word, bad_word = good_match.group(), bad_match.group()
    if good_word.casefold() == bad_word.casefold():
        return "capitalization_only", None
    if role in WORD_CONSTRAINTS:
        allowed_good, allowed_bad = WORD_CONSTRAINTS[role]
        if good_word.casefold() not in allowed_good or bad_word.casefold() not in allowed_bad:
            return "unexpected_word_for_paradigm", None
    edits = word_edit(good_word, bad_word)
    return None, (side_target(good, good_match, edits[0]), side_target(bad, bad_match, edits[1]))


def annotate(pair):
    row = {field: pair[field] for field in PAIR_KEY}
    uid = pair["phenomenon"]
    for side in ("good", "bad"):
        row[f"{side}_text_sha256"] = sha256(pair[side].encode("utf-8")).hexdigest()
        row[side] = None
    if uid in EXCLUSION_BY_UID:
        family, reason = EXCLUSION_BY_UID[uid]
        role = None
        spans = None
    else:
        family, role = TARGET_BY_UID[uid]
        reason, spans = replacement(pair["good"], pair["bad"], role)
    row.update(
        annotation_version=ANNOTATION_VERSION,
        template_family=family,
        target_role=role,
        status="annotated" if spans else "excluded",
        reason=reason,
    )
    if spans:
        row["good"], row["bad"] = spans
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path, help="Frozen downstream pairs.jsonl")
    parser.add_argument("--output", required=True, type=Path, help="Path to the new target annotation JSONL")
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8") as source:
        pairs = [json.loads(line) for line in source if line.strip()]
    rows = [annotate(pair) for pair in pairs if (pair["dataset"], pair["lang"]) == ("blimp", "eng_Latn")]
    keys = {tuple(row[field] for field in PAIR_KEY) for row in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("Expected unique English BLiMP pairs")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise FileExistsError(f"Target annotations already exist and differ: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            output.write(payload)
    print(json.dumps({
        "pairs": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "exclusions": dict(Counter(row["reason"] for row in rows if row["reason"])),
        "targets_sha256": sha256(payload).hexdigest(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
