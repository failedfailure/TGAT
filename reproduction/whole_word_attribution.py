"""Offline attribution of morphology-reward degradation to whole-word splitting.

Analyzes existing frozen Qwen3-0.6B-Base artifacts (no GPU required):
1. FineWeb test word-level segmentation shifts (G2 -> G3 and BPE -> G3):
   how much token growth and Unigram log-score sacrifice comes from splitting
   single-token high-frequency whole words vs. re-segmenting multi-token words.
2. Downstream minimal-pair accuracy & margin attribution (G4 vs. G2+rows across
   seeds 42-44 on English BLiMP, English MultiBLiMP, and Turkish MultiBLiMP):
   stratifies pair-level losses by whether R_morph split a single-token whole
   word (overall and at the annotated grammatical target).
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean, stdev

from tokenizers import Tokenizer

from tgat_phase1.boundaries import LATIN_WORD, boundary_hints, fold_word, training_stems
from tgat_phase1.data import LANGUAGES, load_split, read_json, write_json
from tgat_phase1.rescoring import load_segmenters


SEEDS = (42, 43, 44)
GROUP_G2_ROWS = "G2-langmap-g4-rows"
GROUP_G4 = "G4"
GROUP_G1 = "G1"


def token_byte_spans(pieces, ids):
    """Return list of (byte_start, byte_end, token_id) for a sequence of IDs."""
    spans = []
    pos = 0
    for tid in ids:
        size = len(pieces[tid])
        spans.append((pos, pos + size, tid))
        pos += size
    return spans


def word_token_counts(text, pieces, ids):
    """Map each LATIN_WORD match (char_start, char_end) to tokens overlapping its span.

    Because ByteLevel pre-tokenization attaches a leading space to word-initial
    tokens (e.g. ' walked'), we count tokens whose byte span overlaps the word's
    byte span (excluding tokens that end strictly before or start at/after).
    """
    char_to_byte = [0]
    for ch in text:
        char_to_byte.append(char_to_byte[-1] + len(ch.encode("utf-8")))
    tok_spans = token_byte_spans(pieces, ids)
    results = []
    t_idx = 0
    n_tok = len(tok_spans)
    for match in LATIN_WORD.finditer(text):
        b_start = char_to_byte[match.start()]
        b_end = char_to_byte[match.end()]
        while t_idx < n_tok and tok_spans[t_idx][1] <= b_start:
            t_idx += 1
        k = t_idx
        word_tids = []
        while k < n_tok and tok_spans[k][0] < b_end:
            word_tids.append(tok_spans[k][2])
            k += 1
        results.append((match.start(), match.end(), match.group(), tuple(word_tids)))
    return results


def classify_word_change(base_tids, new_tids):
    if base_tids == new_tids:
        return "unchanged"
    if len(base_tids) == 1 and len(new_tids) >= 2:
        return "whole_word_split"
    if len(base_tids) >= 2 and len(new_tids) >= 2:
        return "multi_token_reboundary"
    if len(base_tids) >= 2 and len(new_tids) == 1:
        return "merged"
    return "single_token_swap"


def freq_bucket(rank):
    if rank is None:
        return "unseen_in_train"
    if rank <= 1000:
        return "top_1k"
    if rank <= 5000:
        return "1k_5k"
    if rank <= 20000:
        return "5k_20k"
    return "tail_gt_20k"


def analyze_fineweb_test(run, segmenters, bpe_tokenizer, stems, selected_lambda):
    """Stratify G2 -> G3 (and BPE -> G3) word-level changes on FineWeb test."""
    test_docs = load_split(run / "g3-eval", "test.jsonl")
    train_docs = load_split(run / "corpus", "train.jsonl")

    # Build per-language training word frequency & rank tables.
    word_freqs = {lang: Counter() for lang in ("eng_Latn", "tur_Latn")}
    for row in train_docs:
        lang = row["lang"]
        if lang in word_freqs:
            word_freqs[lang].update(
                fold_word(m.group(), lang) for m in LATIN_WORD.finditer(row["text"])
            )
    word_ranks = {
        lang: {w: idx + 1 for idx, (w, _) in enumerate(cnt.most_common())}
        for lang, cnt in word_freqs.items()
    }

    summary = {}
    top_splits = {}
    for lang in ("eng_Latn", "tur_Latn"):
        seg = segmenters[lang]
        pieces = seg.pieces
        # Unigram score lookup by token id
        id_score = {idx: score for (_, (idx, score)) in seg.entries.items()}

        cat_counts = Counter()
        cat_token_delta = Counter()
        cat_unigram_delta = defaultdict(float)
        bpe_vs_g3_cats = Counter()
        bucket_counts = Counter()
        bucket_token_delta = Counter()
        split_word_examples = Counter()
        total_words = 0
        total_doc_token_delta = 0

        for row in test_docs:
            if row["lang"] != lang:
                continue
            text = row["text"]
            hints = boundary_hints(text, lang, stems)
            g2_ids = seg.encode(text)
            g3_ids = seg.encode(text, {k: selected_lambda * v for k, v in hints.items()})
            bpe_ids = tuple(bpe_tokenizer.encode(text, add_special_tokens=False).ids)
            total_doc_token_delta += len(g3_ids) - len(g2_ids)

            w_g2 = word_token_counts(text, pieces, g2_ids)
            w_g3 = word_token_counts(text, pieces, g3_ids)
            w_bpe = word_token_counts(text, pieces, bpe_ids)
            for (_, _, surface, g2_t), (_, _, _, g3_t), (_, _, _, bpe_t) in zip(w_g2, w_g3, w_bpe, strict=True):
                total_words += 1
                cat = classify_word_change(g2_t, g3_t)
                delta_tok = len(g3_t) - len(g2_t)
                cat_counts[cat] += 1
                cat_token_delta[cat] += delta_tok
                if cat != "unchanged":
                    g2_sc = sum(id_score.get(t, 0.0) for t in g2_t)
                    g3_sc = sum(id_score.get(t, 0.0) for t in g3_t)
                    cat_unigram_delta[cat] += (g3_sc - g2_sc)
                    bpe_cat = classify_word_change(bpe_t, g3_t)
                    bpe_vs_g3_cats[bpe_cat] += 1
                    folded = fold_word(surface, lang)
                    if cat == "whole_word_split":
                        bkt = freq_bucket(word_ranks[lang].get(folded))
                        bucket_counts[bkt] += 1
                        bucket_token_delta[bkt] += delta_tok
                        g3_pieces = "+".join(
                            pieces[t].decode("utf-8", errors="replace").lstrip(" ") for t in g3_t
                        )
                        split_word_examples[(folded, g3_pieces)] += 1

        changed_total = total_words - cat_counts["unchanged"]
        summary[lang] = {
            "total_words": total_words,
            "changed_words": changed_total,
            "total_doc_token_delta_g3_minus_g2": total_doc_token_delta,
            "categories_g2_to_g3": {
                cat: {
                    "word_count": cat_counts[cat],
                    "share_of_changed_words": (cat_counts[cat] / changed_total) if changed_total else 0.0,
                    "token_delta": cat_token_delta[cat],
                    "share_of_total_token_delta": (
                        cat_token_delta[cat] / total_doc_token_delta if total_doc_token_delta else 0.0
                    ),
                    "mean_unigram_logp_delta": (
                        cat_unigram_delta[cat] / cat_counts[cat] if cat_counts[cat] else 0.0
                    ),
                }
                for cat in ("whole_word_split", "multi_token_reboundary", "merged", "single_token_swap")
                if cat_counts[cat]
            },
            "changed_words_by_bpe_to_g3_type": dict(bpe_vs_g3_cats),
            "whole_word_splits_by_train_freq_rank": {
                bkt: {
                    "count": bucket_counts[bkt],
                    "share": (bucket_counts[bkt] / cat_counts["whole_word_split"])
                    if cat_counts["whole_word_split"] else 0.0,
                    "token_delta": bucket_token_delta[bkt],
                }
                for bkt in ("top_1k", "1k_5k", "5k_20k", "tail_gt_20k", "unseen_in_train")
            },
        }
        top_splits[lang] = [
            {
                "word": w,
                "g3_split": sp,
                "test_count": cnt,
                "train_freq": word_freqs[lang].get(w, 0),
                "train_rank": word_ranks[lang].get(w),
            }
            for (w, sp), cnt in split_word_examples.most_common(25)
        ]

    return summary, top_splits


def load_pair_scores(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            (r["dataset"], r["lang"], r["phenomenon"], r["id"]): {
                "good_logp": float(r["good_logp"]),
                "bad_logp": float(r["bad_logp"]),
                "raw_margin": float(r["raw_margin"]),
                "raw_correct": int(r["raw_correct"]),
                "byte_margin": float(r["byte_margin"]),
                "byte_correct": int(r["byte_correct"]),
            }
            for r in csv.DictReader(stream)
        }


def analyze_downstream(run, segmenters, bpe_tokenizer, stems, selected_lambda):
    """Stratify G4 - G2+rows accuracy and logp losses on minimal pairs."""
    pairs_path = run / "downstream/data/pairs.jsonl"
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Precompute pair-level segmentation change category under G2 -> G3 (and BPE -> G3).
    pair_meta = {}
    for pair in pairs:
        lang = pair["lang"]
        if lang not in ("eng_Latn", "tur_Latn"):
            continue
        seg = segmenters[lang]
        pieces = seg.pieces
        key = (pair["dataset"], lang, pair["phenomenon"], pair["id"])

        cats_g2 = Counter()
        cats_bpe = Counter()
        split_words_in_pair = []
        tok_delta_good = 0
        tok_delta_bad = 0
        # Also detect words that differ between good and bad sentences (approximate lexical target!).
        good_words = [m.group() for m in LATIN_WORD.finditer(pair["good"])]
        bad_words = [m.group() for m in LATIN_WORD.finditer(pair["bad"])]
        diff_words_lower = set(w.lower() for w in good_words) ^ set(w.lower() for w in bad_words)
        target_whole_split = False
        target_changed = False

        for side in ("good", "bad"):
            text = pair[side]
            hints = boundary_hints(text, lang, stems)
            g2_ids = seg.encode(text)
            g3_ids = seg.encode(text, {k: selected_lambda * v for k, v in hints.items()})
            bpe_ids = tuple(bpe_tokenizer.encode(text, add_special_tokens=False).ids)
            if side == "good":
                tok_delta_good = len(g3_ids) - len(g2_ids)
            else:
                tok_delta_bad = len(g3_ids) - len(g2_ids)

            w_g2 = word_token_counts(text, pieces, g2_ids)
            w_g3 = word_token_counts(text, pieces, g3_ids)
            w_bpe = word_token_counts(text, pieces, bpe_ids)
            for (_, _, surf, g2_t), (_, _, _, g3_t), (_, _, _, bpe_t) in zip(w_g2, w_g3, w_bpe, strict=True):
                c = classify_word_change(g2_t, g3_t)
                cats_g2[c] += 1
                if c != "unchanged":
                    cats_bpe[classify_word_change(bpe_t, g3_t)] += 1
                    is_target = surf.lower() in diff_words_lower
                    if is_target:
                        target_changed = True
                    if c == "whole_word_split":
                        split_words_in_pair.append((
                            side,
                            surf,
                            "+".join(pieces[t].decode("utf-8", errors="replace").lstrip(" ") for t in g3_t),
                            is_target,
                        ))
                        if is_target:
                            target_whole_split = True

        if cats_g2["whole_word_split"] > 0:
            stratum = "target_whole_word_split" if target_whole_split else "context_only_whole_word_split"
        elif any(cats_g2[k] > 0 for k in ("multi_token_reboundary", "merged", "single_token_swap")):
            stratum = "multi_token_reboundary_only"
        else:
            stratum = "unchanged_by_R_morph"

        pair_meta[key] = {
            "dataset": pair["dataset"],
            "lang": lang,
            "phenomenon": pair["phenomenon"],
            "id": pair["id"],
            "good": pair["good"],
            "bad": pair["bad"],
            "stratum": stratum,
            "has_whole_word_split": cats_g2["whole_word_split"] > 0,
            "target_whole_split": target_whole_split,
            "target_changed": target_changed,
            "whole_word_split_count": cats_g2["whole_word_split"],
            "reboundary_count": cats_g2["multi_token_reboundary"],
            "tok_delta_good": tok_delta_good,
            "tok_delta_bad": tok_delta_bad,
            "split_words": split_words_in_pair,
        }

    # Load saved downstream scores for G2+rows and G4 across seeds 42-44.
    results_dir = run / "downstream/results"
    scores_g2 = {s: load_pair_scores(results_dir / f"{GROUP_G2_ROWS}-seed-{s}/pairs.csv") for s in SEEDS}
    scores_g4 = {s: load_pair_scores(results_dir / f"{GROUP_G4}-seed-{s}/pairs.csv") for s in SEEDS}
    scores_g1 = {s: load_pair_scores(results_dir / f"{GROUP_G1}-seed-{s}/pairs.csv") for s in SEEDS}

    panels = [("blimp", "eng_Latn"), ("multiblimp", "eng_Latn"), ("multiblimp", "tur_Latn")]
    strata_order = (
        "all",
        "unchanged_by_R_morph",
        "any_whole_word_split",
        "target_whole_word_split",
        "context_only_whole_word_split",
        "multi_token_reboundary_only",
    )

    panel_summaries = {}
    flipped_examples = {}
    for dataset, lang in panels:
        panel_keys = [k for k, m in pair_meta.items() if m["dataset"] == dataset and m["lang"] == lang]
        # Total net correct loss (G4 - G2+rows) per seed across the full panel
        total_net_loss_by_seed = {
            s: sum(scores_g4[s][k]["raw_correct"] - scores_g2[s][k]["raw_correct"] for k in panel_keys)
            for s in SEEDS
        }
        rows = {}
        for stratum in strata_order:
            if stratum == "all":
                keys = panel_keys
            elif stratum == "any_whole_word_split":
                keys = [k for k in panel_keys if pair_meta[k]["has_whole_word_split"]]
            else:
                keys = [k for k in panel_keys if pair_meta[k]["stratum"] == stratum]
            if not keys:
                continue
            g2_accs, g4_accs, g1_accs = [], [], []
            raw_deltas_pp, byte_deltas_pp = [], []
            net_pair_deltas, g2_to_g4_losses, g2_to_g4_gains = [], [], []
            good_logp_deltas, margin_deltas = [], []
            for s in SEEDS:
                n = len(keys)
                g2_c = sum(scores_g2[s][k]["raw_correct"] for k in keys)
                g4_c = sum(scores_g4[s][k]["raw_correct"] for k in keys)
                g1_c = sum(scores_g1[s][k]["raw_correct"] for k in keys)
                g2_b = sum(scores_g2[s][k]["byte_correct"] for k in keys)
                g4_b = sum(scores_g4[s][k]["byte_correct"] for k in keys)
                losses = sum(
                    1 for k in keys if scores_g2[s][k]["raw_correct"] == 1 and scores_g4[s][k]["raw_correct"] == 0
                )
                gains = sum(
                    1 for k in keys if scores_g2[s][k]["raw_correct"] == 0 and scores_g4[s][k]["raw_correct"] == 1
                )
                g2_accs.append(100.0 * g2_c / n)
                g4_accs.append(100.0 * g4_c / n)
                g1_accs.append(100.0 * g1_c / n)
                raw_deltas_pp.append(100.0 * (g4_c - g2_c) / n)
                byte_deltas_pp.append(100.0 * (g4_b - g2_b) / n)
                net_pair_deltas.append(g4_c - g2_c)
                g2_to_g4_losses.append(losses)
                g2_to_g4_gains.append(gains)
                good_logp_deltas.append(mean(scores_g4[s][k]["good_logp"] - scores_g2[s][k]["good_logp"] for k in keys))
                margin_deltas.append(mean(scores_g4[s][k]["raw_margin"] - scores_g2[s][k]["raw_margin"] for k in keys))

            mean_total_net = mean(total_net_loss_by_seed.values())
            mean_stratum_net = mean(net_pair_deltas)
            rows[stratum] = {
                "pairs": len(keys),
                "share_of_panel": len(keys) / len(panel_keys),
                "g1_acc_mean": mean(g1_accs),
                "g2_rows_acc_mean": mean(g2_accs),
                "g4_acc_mean": mean(g4_accs),
                "g4_minus_g2_rows_raw_pp_mean": mean(raw_deltas_pp),
                "g4_minus_g2_rows_raw_pp_sd": stdev(raw_deltas_pp),
                "g4_minus_g2_rows_byte_pp_mean": mean(byte_deltas_pp),
                "g4_minus_g2_rows_byte_pp_sd": stdev(byte_deltas_pp),
                "mean_net_pair_change": mean_stratum_net,
                "share_of_panel_net_pair_change": (mean_stratum_net / mean_total_net) if mean_total_net else None,
                "mean_correct_to_wrong": mean(g2_to_g4_losses),
                "mean_wrong_to_correct": mean(g2_to_g4_gains),
                "mean_good_logp_delta": mean(good_logp_deltas),
                "mean_raw_margin_delta": mean(margin_deltas),
            }
        panel_summaries[f"{dataset}:{lang}"] = rows

        # Collect concrete examples that flip correct->wrong in >=2 of 3 seeds
        persistent_losses = []
        for k in panel_keys:
            loss_seeds = [
                s for s in SEEDS
                if scores_g2[s][k]["raw_correct"] == 1 and scores_g4[s][k]["raw_correct"] == 0
            ]
            if len(loss_seeds) >= 2:
                m = pair_meta[k]
                persistent_losses.append({
                    "id": m["id"],
                    "phenomenon": m["phenomenon"],
                    "stratum": m["stratum"],
                    "loss_seeds": loss_seeds,
                    "mean_g2_margin": mean(scores_g2[s][k]["raw_margin"] for s in SEEDS),
                    "mean_g4_margin": mean(scores_g4[s][k]["raw_margin"] for s in SEEDS),
                    "split_words": m["split_words"],
                    "good": m["good"],
                    "bad": m["bad"],
                })
        persistent_losses.sort(key=lambda x: (-len(x["loss_seeds"]), x["mean_g4_margin"] - x["mean_g2_margin"]))
        flipped_examples[f"{dataset}:{lang}"] = persistent_losses[:20]

    return panel_summaries, flipped_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase2/qwen3-0.6b-attribution"))
    args = parser.parse_args()

    selection = read_json(args.run / "g3-eval/boundary-pilot/run.json")
    selected_lambda = float(selection["selected_lambda"])
    train_docs = load_split(args.run / "corpus", "train.jsonl")
    stems = training_stems(train_docs)
    segmenters = load_segmenters(args.run)
    bpe_tokenizer = Tokenizer.from_file(str(args.run / "langmap/model_tokenizer/tokenizer.json"))

    fineweb_summary, top_splits = analyze_fineweb_test(
        args.run, segmenters, bpe_tokenizer, stems, selected_lambda
    )
    downstream_summary, flipped_examples = analyze_downstream(
        args.run, segmenters, bpe_tokenizer, stems, selected_lambda
    )

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "run": str(args.run),
        "selected_lambda": selected_lambda,
        "fineweb_test_word_attribution": fineweb_summary,
        "downstream_minimal_pair_attribution": downstream_summary,
    }
    write_json(args.out / "attribution_summary.json", report)
    write_json(args.out / "top_split_whole_words.json", top_splits)
    write_json(args.out / "persistent_loss_examples.json", flipped_examples)

    # Concise stdout summary
    print("=== FineWeb Test Word-Splitting Attribution (G2 -> G3, lambda=8) ===")
    for lang, data in fineweb_summary.items():
        print(f"\n[{lang}] total_words={data['total_words']}, changed={data['changed_words']}, "
              f"doc_tok_delta={data['total_doc_token_delta_g3_minus_g2']:+d}")
        for cat, stats in data["categories_g2_to_g3"].items():
            print(f"  {cat:<24} words={stats['word_count']:5d} ({100*stats['share_of_changed_words']:5.1f}%) "
                  f"tok_delta={stats['token_delta']:+5d} ({100*stats['share_of_total_token_delta']:5.1f}%) "
                  f"mean_dlogp={stats['mean_unigram_logp_delta']:+.3f}")
        print("  Whole-word splits by train freq rank:")
        for bkt, stats in data["whole_word_splits_by_train_freq_rank"].items():
            print(f"    {bkt:<16} count={stats['count']:5d} ({100*stats['share']:5.1f}%)")

    print("\n=== Downstream Minimal-Pair Attribution (G4 vs G2+rows, seeds 42-44) ===")
    for panel, strata in downstream_summary.items():
        print(f"\n[{panel}]")
        for stratum, st in strata.items():
            share = f"{100*st['share_of_panel_net_pair_change']:6.1f}%" if st["share_of_panel_net_pair_change"] is not None else "   n/a "
            print(f"  {stratum:<32} N={st['pairs']:4d} ({100*st['share_of_panel']:5.1f}%) "
                  f"G2+r={st['g2_rows_acc_mean']:5.2f}% G4={st['g4_acc_mean']:5.2f}% "
                  f"dRaw={st['g4_minus_g2_rows_raw_pp_mean']:+5.2f}±{st['g4_minus_g2_rows_raw_pp_sd']:.2f}pp "
                  f"net={st['mean_net_pair_change']:+6.2f} ({share}) "
                  f"dGoodLogP={st['mean_good_logp_delta']:+.3f}")
    print(f"\nSaved full JSON outputs under: {args.out}")


if __name__ == "__main__":
    main()
