"""End-to-end mechanistic prior control: R_morph vs. R_shifted (same-lambda & fertility-matched).

Reuses frozen Phase 1 corpus, LangMAP segmenters, UD stem reference, and
downstream minimal pairs without modifying runs/pilot/.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from tgat_phase1 import downstream, row_selection
from tgat_phase1.boundaries import LATIN_WORD, training_stems
from tgat_phase1.data import LANGUAGES, load_split, read_json, sha256_file, write_json
from tgat_phase1.embedding_ablation import (
    LANGS,
    SEEDS,
    artifact_names,
    trained_group,
    verified_group,
    verified_runtime,
)
from tgat_phase1.g3 import SPLITS, boundary_metrics, reference_rows
from tgat_phase1.g3_lora import budget, saved_model
from tgat_phase1.prior_controls import boundary_hints_for_mode, calibrate_lambda
from tgat_phase1.rescoring import load_segmenters
from tgat_phase1.tied_rows import load_tied_rows
from tgat_phase1.tokenization import encode_documents, original_tokenizer
from tgat_phase1.train import evaluate as evaluate_bpb, load_model


def _lang_weight(weight_spec, lang):
    if isinstance(weight_spec, dict):
        return float(weight_spec[lang])
    return float(weight_spec)


def _encode_with_mode(rows, segmenters, stems, mode, weight_spec):
    paths = []
    for row in rows:
        lang = row["lang"]
        text = row["text"]
        weight = _lang_weight(weight_spec, lang)
        if weight == 0.0:
            ids = segmenters[lang].encode(text)
        else:
            hints = boundary_hints_for_mode(text, lang, stems, mode=mode)
            ids = segmenters[lang].encode(text, {k: weight * v for k, v in hints.items()})
        paths.append(ids)
    return paths


def _ud_metrics(rows, segmenters, stems, mode, weight_spec):
    counts = {lang: Counter() for lang in LANGUAGES}
    for row in rows:
        lang = row["lang"]
        text = row["text"]
        weight = _lang_weight(weight_spec, lang)
        if weight == 0.0:
            ids = segmenters[lang].encode(text)
        else:
            hints = boundary_hints_for_mode(text, lang, stems, mode=mode)
            ids = segmenters[lang].encode(text, {k: weight * v for k, v in hints.items()})
        edges = segmenters[lang].boundaries(text, ids)
        stats = counts[lang]
        stats["documents"] += 1
        for span in row["spans"]:
            gold = set(span["boundaries"])
            pred = {e for e in edges if span["start"] < e < span["end"]}
            stats.update(spans=1, gold=len(gold), predicted=len(pred), matches=len(gold & pred))
    out = {}
    for lang, stats in counts.items():
        p = stats["matches"] / stats["predicted"] if stats["predicted"] else 0.0
        r = stats["matches"] / stats["gold"]
        f1 = 2 * stats["matches"] / (stats["predicted"] + stats["gold"])
        out[lang] = {
            "gold": stats["gold"], "predicted": stats["predicted"], "matches": stats["matches"],
            "precision": p, "recall": r, "f1": f1,
        }
    out["macro_f1"] = mean(out[lang]["f1"] for lang in LANGUAGES)
    return out


def _fineweb_token_stats(rows, base_paths, alt_paths):
    by_lang = {lang: Counter() for lang in LANGUAGES}
    for row, b_ids, a_ids in zip(rows, base_paths, alt_paths, strict=True):
        lang = row["lang"]
        by_lang[lang]["bytes"] += len(row["text"].encode("utf-8"))
        by_lang[lang]["base_tokens"] += len(b_ids)
        by_lang[lang]["alt_tokens"] += len(a_ids)
        by_lang[lang]["delta_tokens"] += len(a_ids) - len(b_ids)
        by_lang[lang]["changed_docs"] += int(b_ids != a_ids)
    agg = Counter()
    for c in by_lang.values():
        agg.update(c)
    by_lang["all"] = agg
    return {
        lang: {
            **c,
            "base_tpb": c["base_tokens"] / c["bytes"],
            "alt_tpb": c["alt_tokens"] / c["bytes"],
            "delta_pct": 100.0 * c["delta_tokens"] / c["base_tokens"],
        }
        for lang, c in by_lang.items()
    }


def screen(run, out):
    """Screen R_morph vs. R_shifted (same-lambda & fertility-matched) on CPU."""
    train_docs = load_split(run / "corpus", "train.jsonl")
    stems = training_stems(train_docs)
    segmenters = load_segmenters(run)
    selection = read_json(run / "g3-eval/boundary-pilot/run.json")
    morph_lambda = float(selection["selected_lambda"])

    val_docs = load_split(run / "g3-eval", "validation.jsonl")
    test_docs = load_split(run / "g3-eval", "test.jsonl")
    ud_test = reference_rows(run / "g3-eval/stem-reference", "test")

    val_base = _encode_with_mode(val_docs, segmenters, stems, "morph", 0.0)
    test_base = _encode_with_mode(test_docs, segmenters, stems, "morph", 0.0)
    val_morph = _encode_with_mode(val_docs, segmenters, stems, "morph", morph_lambda)
    val_target_deltas = {
        lang: sum(
            len(m) - len(b) for row, b, m in zip(val_docs, val_base, val_morph, strict=True)
            if row["lang"] == lang
        )
        for lang in LANGUAGES
    }

    shifted_lambdas, shifted_val_deltas = {}, {}
    rand_lambdas, rand_val_deltas = {}, {}
    for lang in LANGUAGES:
        lam_s, d_s = calibrate_lambda(
            val_docs, segmenters, stems, lang, val_target_deltas[lang], mode="shifted"
        )
        lam_r, d_r = calibrate_lambda(
            val_docs, segmenters, stems, lang, val_target_deltas[lang], mode="random_interior"
        )
        shifted_lambdas[lang], shifted_val_deltas[lang] = lam_s, d_s
        rand_lambdas[lang], rand_val_deltas[lang] = lam_r, d_r

    arms = {
        "G2-langmap": {"mode": "morph", "lambda": {lang: 0.0 for lang in LANGUAGES}},
        "G4-morph": {"mode": "morph", "lambda": {lang: morph_lambda for lang in LANGUAGES}},
        "G4-shifted-same-lambda": {"mode": "shifted", "lambda": {lang: morph_lambda for lang in LANGUAGES}},
        "G4-shifted-matched": {"mode": "shifted", "lambda": shifted_lambdas},
        "G4-random-matched": {"mode": "random_interior", "lambda": rand_lambdas},
    }

    report = {
        "morph_lambda": morph_lambda,
        "val_target_token_deltas": val_target_deltas,
        "calibration": {
            "shifted_matched_lambdas": shifted_lambdas,
            "shifted_val_token_deltas": shifted_val_deltas,
            "random_matched_lambdas": rand_lambdas,
            "random_val_token_deltas": rand_val_deltas,
        },
        "arms": {},
    }

    print(f"=== Prior Control Screen (FineWeb val target token deltas = {val_target_deltas}) ===")
    print(f"Calibrated shifted lambdas = {shifted_lambdas} (val deltas = {shifted_val_deltas})")
    print(f"Calibrated random  lambdas = {rand_lambdas} (val deltas = {rand_val_deltas})\n")
    print(f"{'Arm':<24} {'Mode':<15} {'EN_lam':>7} {'UD EN-F1':>9} {'UD MacF1':>9} "
          f"{'EN Val dTok':>12} {'EN Test dTok':>13} {'All Test d%':>11}")
    for name, cfg in arms.items():
        ud = _ud_metrics(ud_test, segmenters, stems, cfg["mode"], cfg["lambda"])
        v_paths = _encode_with_mode(val_docs, segmenters, stems, cfg["mode"], cfg["lambda"])
        t_paths = _encode_with_mode(test_docs, segmenters, stems, cfg["mode"], cfg["lambda"])
        v_stats = _fineweb_token_stats(val_docs, val_base, v_paths)
        t_stats = _fineweb_token_stats(test_docs, test_base, t_paths)
        report["arms"][name] = {
            **cfg,
            "ud_test": ud,
            "fineweb_validation": v_stats,
            "fineweb_test": t_stats,
        }
        print(
            f"{name:<24} {cfg['mode']:<15} {cfg['lambda']['eng_Latn']:>7.3f} "
            f"{ud['eng_Latn']['f1']:>9.4f} {ud['macro_f1']:>9.4f} "
            f"{v_stats['eng_Latn']['delta_tokens']:>+12d} "
            f"{t_stats['eng_Latn']['delta_tokens']:>+13d} "
            f"{t_stats['all']['delta_pct']:>+10.2f}%"
        )

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "prior_screen.json", report)
    print(f"\nSaved screen manifest: {out / 'prior_screen.json'}")


class _PriorControlRouter:
    """Minimal downstream router for scoring a prior-control checkpoint."""
    def __init__(self, segmenters, stems, mode, weight_spec, eos_id):
        self.segmenters = segmenters
        self.stems = stems
        self.mode = mode
        self.weight_spec = weight_spec
        self.eos_id = eos_id

    def encode(self, text, lang, group):
        weight = _lang_weight(self.weight_spec, lang)
        if weight == 0.0:
            return self.segmenters[lang].encode(text)
        hints = boundary_hints_for_mode(text, lang, self.stems, mode=self.mode)
        return self.segmenters[lang].encode(text, {k: weight * v for k, v in hints.items()})


def run_arm(run, out, arm_name, seeds, smoke=False):
    """Train a prior-control arm with drift-selected 512 rows & score FineWeb + downstream."""
    screen_data = read_json(out / "prior_screen.json")
    if arm_name not in screen_data["arms"]:
        raise ValueError(f"Unknown arm {arm_name!r}; expected one of {list(screen_data['arms'])}")
    cfg = screen_data["arms"][arm_name]
    mode, weight = cfg["mode"], cfg["lambda"]

    train_docs = load_split(run / "corpus", "train.jsonl")
    stems = training_stems(train_docs)
    segmenters = load_segmenters(run)
    tokenizer = original_tokenizer()
    bpe_train_ids = [ids for _, ids in encode_documents(train_docs, tokenizer.backend_tokenizer)]
    vocab = tokenizer.backend_tokenizer.get_vocab()
    special = set(tokenizer.all_special_ids)
    special.update(i for i, tok in tokenizer.added_tokens_decoder.items() if tok.special)
    ordinary = set(vocab.values()) - special

    arm_train_paths = _encode_with_mode(train_docs, segmenters, stems, mode, weight)
    encoded_train = [(row["lang"], ids) for row, ids in zip(train_docs, arm_train_paths, strict=True)]

    # Select 512 drift rows using exact G4 row_selection policy.
    draw = row_selection.select_rows(bpe_train_ids, arm_train_paths, ordinary, size=512, min_support=32, seed=42)
    selected_ids = draw["selected_ids"]

    # Compare overlap with original G4 512 rows for transparency.
    g4_plan = read_json(run / "g3-eval/embedding-ablation/run.json")
    g4_ids = set(g4_plan["draws"]["42"]["selected_ids"])
    overlap_with_g4 = len(set(selected_ids) & g4_ids)

    eval_splits = {}
    for split in SPLITS:
        docs = load_split(run / "g3-eval", f"{split}.jsonl")
        paths = _encode_with_mode(docs, segmenters, stems, mode, weight)
        eval_splits[split] = (docs, {arm_name: paths})

    pairs, reference_sha = downstream.audited_pairs(run, run / "downstream")
    if smoke:
        pairs = downstream.fixed_smoke(pairs)

    arm_root = out / arm_name
    arm_root.mkdir(parents=True, exist_ok=True)
    write_json(arm_root / "plan.json", {
        "arm": arm_name, "mode": mode, "lambda": weight,
        "selected_ids": selected_ids,
        "eligible_rows": draw["eligible_rows"],
        "overlap_with_g4_morph_rows": overlap_with_g4,
        "ud_test": cfg["ud_test"],
    })
    print(f"Arm {arm_name} (mode={mode}, lambda={weight}): "
          f"512 drift rows selected ({overlap_with_g4}/512 overlap with G4-morph)", flush=True)

    pilot42 = read_json(run / "seed-42/run.json")
    device, dtype = verified_runtime(pilot42)
    router = _PriorControlRouter(segmenters, stems, mode, weight, pilot42["eos_id"])

    for seed in seeds:
        pilot = read_json(run / f"seed-{seed}/run.json")
        expected_budget = budget(arm_train_paths, pilot["context"], pilot["grad_accum"])
        seed_dir = arm_root / (f"smoke-seed-{seed}" if smoke else f"seed-{seed}")
        seed_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = seed_dir / arm_name

        # Train (or reload if already verified) and evaluate FineWeb BPB.
        if (seed_dir / "bpb.csv").exists() and ckpt_dir.exists():
            print(f"[{arm_name} seed {seed}] Reusing existing verified checkpoint and BPB", flush=True)
            verified_group(ckpt_dir, expected_budget, smoke=smoke, smoke_steps=2)
            base = saved_model(load_model(device, dtype), ckpt_dir)
            load_tied_rows(base, ckpt_dir / "rows.safetensors", selected_ids)
            model = base
        else:
            train_data = encoded_train[:16] if smoke else encoded_train
            model = trained_group(
                ckpt_dir, selected_ids, train_data, pilot, expected_budget, dtype, device,
                smoke=smoke, smoke_steps=2,
            )
            stats = verified_group(ckpt_dir, expected_budget, smoke=smoke, smoke_steps=2)
            bpb_rows = []
            for split in (("validation",) if smoke else SPLITS):
                docs, paths_map = eval_splits[split]
                if smoke:
                    # Include at least 1 doc per language so bpb_rows has nonzero bytes for all languages
                    idx = [next(i for i, d in enumerate(docs) if d["lang"] == lg) for lg in LANGUAGES]
                    docs = [docs[i] for i in idx]
                    paths_use = [paths_map[arm_name][i] for i in idx]
                else:
                    paths_use = paths_map[arm_name]
                encoded_eval = [(row["lang"], ids) for row, ids in zip(docs, paths_use, strict=True)]
                measured = evaluate_bpb(model, docs, encoded_eval, pilot["eos_id"], pilot["context"], device)
                bpb_rows.extend({"stage": "after_lora", "split": split, "group": arm_name, **row} for row in measured)
            with (seed_dir / "bpb.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(bpb_rows[0]))
                writer.writeheader()
                writer.writerows(bpb_rows)
            write_json(seed_dir / "run.json", {
                "arm": arm_name, "mode": mode, "lambda": weight, "seed": seed,
                "smoke": smoke, "budget": expected_budget, "training": stats,
                "overlap_with_g4_morph_rows": overlap_with_g4,
            })

        # Score downstream minimal pairs if not yet done.
        ds_dir = seed_dir / "downstream"
        if not (ds_dir / "summary.csv").exists():
            print(f"[{arm_name} seed {seed}] Scoring {len(pairs)} downstream minimal pairs...", flush=True)
            ds_rows = downstream.score_pairs(model, router, pairs, arm_name, device, batch_size=32)
            ds_dir.mkdir(exist_ok=True)
            downstream.write_csv(ds_dir / "pairs.csv", ds_rows)
            downstream.write_csv(ds_dir / "summary.csv", downstream.aggregate(ds_rows))
            write_json(ds_dir / "run.json", {
                "arm": arm_name, "mode": mode, "lambda": weight, "seed": seed,
                "smoke": smoke, "pairs": len(pairs), "reference_sha256": reference_sha,
            })
        del model
        import torch
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[{arm_name} seed {seed}] Completed FineWeb + Downstream!", flush=True)


def _read_bpb_map(path, split="test", group=None):
    out = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["split"] != split:
                continue
            if group is not None and r["group"] != group:
                continue
            out[r["lang"]] = float(r["bpb"])
    return out


def _read_ds_map(path):
    out = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["subset"] == "full" and r["phenomenon"] == "all":
                out[f"{r['dataset']}:{r['lang']}"] = 100.0 * float(r["raw_accuracy"])
    return out


def summarize(run, out, arms, seeds):
    """Print paired summary comparing G2+rows, G4-Morph, and R_shifted controls."""
    screen_data = read_json(out / "prior_screen.json")
    print(f"\n=== Prior Control Summary (seeds={seeds}) ===")
    print(f"{'Condition':<24} {'UD EN-F1':>8} {'FW EN BPB':>10} {'FW All BPB':>10} "
          f"{'BLiMP EN':>9} {'MBLiMP EN':>10} {'MBLiMP TR':>10}")

    # Reference Phase 1 arms: G2+rows and G4-Morph
    ref_specs = [
        ("G2+rows (λ=0)",
         screen_data["arms"]["G2-langmap"]["ud_test"]["eng_Latn"]["f1"],
         lambda s: _read_bpb_map(run / f"g3-eval/review-g2-same-rows/seed-{s}/results/bpb.csv", "test"),
         lambda s: _read_ds_map(run / f"downstream/results/G2-langmap-g4-rows-seed-{s}/summary.csv")),
        ("G4-Morph (λ=8)",
         screen_data["arms"]["G4-morph"]["ud_test"]["eng_Latn"]["f1"],
         lambda s: _read_bpb_map(run / f"g3-eval/embedding-ablation/seed-{s}/bpb.csv", "test", "G4-drift"),
         lambda s: _read_ds_map(run / f"downstream/results/G4-seed-{s}/summary.csv")),
    ]
    all_specs = list(ref_specs)
    for arm in arms:
        if not (out / arm / f"seed-{seeds[0]}/bpb.csv").exists():
            continue
        all_specs.append((
            arm,
            screen_data["arms"][arm]["ud_test"]["eng_Latn"]["f1"],
            lambda s, a=arm: _read_bpb_map(out / a / f"seed-{s}/bpb.csv", "test"),
            lambda s, a=arm: _read_ds_map(out / a / f"seed-{s}/downstream/summary.csv"),
        ))

    collected = {}
    for label, ud_f1, bpb_fn, ds_fn in all_specs:
        bpbs = [bpb_fn(s) for s in seeds]
        dss = [ds_fn(s) for s in seeds]
        collected[label] = (bpbs, dss)
        print(
            f"{label:<24} {ud_f1:>8.4f} "
            f"{mean(b['eng_Latn'] for b in bpbs):>10.4f} "
            f"{mean(b['all'] for b in bpbs):>10.4f} "
            f"{mean(d['blimp:eng_Latn'] for d in dss):>8.2f}% "
            f"{mean(d['multiblimp:eng_Latn'] for d in dss):>9.2f}% "
            f"{mean(d['multiblimp:tur_Latn'] for d in dss):>9.2f}%"
        )

    if "G2+rows (λ=0)" in collected:
        base_b, base_d = collected["G2+rows (λ=0)"]
        print("\nPaired deltas vs. G2+rows (λ=0):")
        for label, (bpbs, dss) in collected.items():
            if label == "G2+rows (λ=0)":
                continue
            d_en_bpb = [a["eng_Latn"] - b["eng_Latn"] for a, b in zip(bpbs, base_b)]
            d_all_bpb = [a["all"] - b["all"] for a, b in zip(bpbs, base_b)]
            d_blimp = [a["blimp:eng_Latn"] - b["blimp:eng_Latn"] for a, b in zip(dss, base_d)]
            d_mblimp = [a["multiblimp:eng_Latn"] - b["multiblimp:eng_Latn"] for a, b in zip(dss, base_d)]
            sd = lambda vals: f"±{stdev(vals):.4f}" if len(vals) > 1 else ""
            sd2 = lambda vals: f"±{stdev(vals):.2f}" if len(vals) > 1 else ""
            print(
                f"  {label:<22} dEN_BPB={mean(d_en_bpb):+.4f}{sd(d_en_bpb)}  "
                f"dAll_BPB={mean(d_all_bpb):+.4f}{sd(d_all_bpb)}  "
                f"dBLiMP={mean(d_blimp):+.2f}{sd2(d_blimp)}pp  "
                f"dEN_MBLiMP={mean(d_mblimp):+.2f}{sd2(d_mblimp)}pp"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("screen", "smoke", "run", "summary"))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase2/qwen3-0.6b-prior-control"))
    parser.add_argument("--arm", default="G4-shifted-matched")
    parser.add_argument("--arms", nargs="+", default=["G4-shifted-same-lambda", "G4-shifted-matched"])
    parser.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=[42])
    args = parser.parse_args()
    if args.command == "screen":
        screen(args.run, args.out)
    elif args.command == "smoke":
        run_arm(args.run, args.out, args.arm, [args.seed[0]], smoke=True)
    elif args.command == "run":
        run_arm(args.run, args.out, args.arm, args.seed, smoke=False)
    else:
        summarize(args.run, args.out, args.arms, args.seed)


if __name__ == "__main__":
    main()
