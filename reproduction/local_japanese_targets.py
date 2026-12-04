"""Annotate conservative Japanese lexical replacements in the frozen JBLiMP panel.

The review used the 331 JBLiMP rows in runs/pilot/downstream/data/pairs.jsonl.
Only the released pair IDs, phenomenon labels, and sentence text were inspected.
Model scores, tokenizer boundaries, and previously observed outcomes played no
part in choosing the review set. The released phenomenon label groups related
pairs because the frozen file provides no finer template identity.

A target is one contiguous lexical unit in its surface form, including attached
inflection, lexicalized compounds, the conventional pronoun 私たち, or a fixed
name with its conventional title.
The surrounding text must stay identical, including adjacent case particles.
This review omits standalone particles, function-only edits such as copula and
polarity changes, and pairs with movement, insertion, deletion, or changes
across several lexical units. Bound stems next to auxiliary material and unclear
lexical boundaries are also left out.
"""

from hashlib import sha256

from .local_target_annotations import PAIR_KEY, byte_span, word_edit


ANNOTATION_VERSION = 1
PANEL = ("jblimp", "jpn_Jpan")

# Each entry records the released ID, the two reviewed forms, and their role.
TARGETS = {
    "argument structure": {
        "23": ("焼き払われた", "建てられた", "passive_verb"),
        "242": ("渡された", "送られた", "passive_verb"),
        "281": ("兄弟", "お金", "existential_subject"),
        "294": ("自慢した", "自殺した", "predicate"),
        "295": ("真っ直ぐ", "クタクタ", "manner_expression"),
        "300": ("子供", "だるま", "causative_subject"),
    },
    "binding": {
        "14": ("太郎", "誰", "object"),
        "15": ("太郎", "誰", "object"),
    },
    "control/raising": {
        "303": ("太郎", "ビル", "subject"),
    },
    "island effects": {
        "180": ("言って", "知って", "embedded_verb"),
    },
    "morphology": {
        "52": ("早く", "早い", "adjectival_form"),
        "345": ("大きい", "大きな", "adjectival_form"),
    },
    "nominal structure": {
        "304": ("雑誌", "正雄", "modified_noun"),
        "318": ("高さ", "低さ", "measure_noun"),
        "319": ("高さ", "低さ", "measure_noun"),
        "320": ("重さ", "軽さ", "measure_noun"),
        "321": ("重さ", "軽さ", "measure_noun"),
    },
    "verbal agreement": {
        "24": ("私", "あなた", "experiencer"),
        "25": ("私", "彼", "experiencer"),
        "26": ("私", "あなた", "experiencer"),
        "27": ("私", "彼", "experiencer"),
        "28": ("あなた", "私", "experiencer"),
        "29": ("あなた", "彼", "experiencer"),
        "30": ("あなた", "私", "experiencer"),
        "31": ("あなた", "彼", "experiencer"),
        "32": ("私", "メアリー", "experiencer"),
        "33": ("私", "メアリー", "experiencer"),
        "34": ("私", "彼", "experiencer"),
        "35": ("彼女", "私", "experiencer"),
        "36": ("彼女", "私", "experiencer"),
        "37": ("彼女", "あなた", "experiencer"),
        "38": ("彼女", "あなた", "experiencer"),
        "282": ("伊藤先生", "私", "honorific_subject"),
        "283": ("伊藤先生", "私たち", "honorific_subject"),
        "284": ("兄弟", "私", "honorific_subject"),
        "285": ("太郎", "私", "honorific_dative"),
        "340": ("僕", "彼", "experiencer"),
        "341": ("彼", "僕", "experiencer"),
    },
}


def target_start(good, bad, good_word, bad_word):
    """Find the sole replacement of the reviewed forms in identical context."""
    starts = []
    for start in range(len(good) - len(good_word) + 1):
        if (good.startswith(good_word, start) and bad.startswith(bad_word, start)
                and good[:start] == bad[:start]
                and good[start + len(good_word):] == bad[start + len(bad_word):]):
            starts.append(start)
    if len(starts) != 1:
        raise ValueError(f"Expected one context-preserving replacement of {good_word!r} with {bad_word!r}")
    return starts[0]


def side_target(sentence, start, word, edit):
    end = start + len(word)
    splice_start = start - 1 if start > 0 and sentence[start - 1] == " " else start
    edit_start, edit_end = (start + offset for offset in edit)
    return {
        "target_word": word,
        "lexical_span": byte_span(sentence, start, end),
        "splice_span": byte_span(sentence, splice_start, end),
        "edit_span": byte_span(sentence, edit_start, edit_end),
        "edit_char_span": [edit_start, edit_end],
    }


def annotate(pair):
    if (pair["dataset"], pair["lang"]) != PANEL:
        raise ValueError("Expected a frozen JBLiMP Japanese pair")
    row = {field: pair[field] for field in PAIR_KEY}
    for side in ("good", "bad"):
        row[f"{side}_text_sha256"] = sha256(pair[side].encode("utf-8")).hexdigest()
        row[side] = None
    row.update(
        annotation_version=ANNOTATION_VERSION,
        template_family=pair["phenomenon"],
        status="excluded",
        reason="no_confident_single_lexical_replacement",
        target_role=None,
    )
    target = TARGETS.get(pair["phenomenon"], {}).get(str(pair["id"]))
    if target is None:
        return row

    good_word, bad_word, role = target
    start = target_start(pair["good"], pair["bad"], good_word, bad_word)
    good_edit, bad_edit = word_edit(good_word, bad_word)
    row.update(
        status="annotated",
        reason=None,
        target_role=role,
        good=side_target(pair["good"], start, good_word, good_edit),
        bad=side_target(pair["bad"], start, bad_word, bad_edit),
    )
    return row
