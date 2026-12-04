"""Cross-model local target-only intervention (A/T/O/F/P) for Phase 2 models.

Reuses the exact blind target annotations and five-path splicing rules from Phase 1
(`reproduction.local_target_annotations`, `reproduction.local_turkish_targets`,
`reproduction.local_intervention_paths`, `reproduction.local_token_scores`)
across any Phase 2 model (SmolLM2-360M, OLMo-2-1B).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from tgat_phase1 import downstream, downstream_data
from tgat_phase1.boundaries import training_stems
from tgat_phase1.data import load_split, read_json, write_json
from tgat_phase1.prior_controls import boundary_hints_for_mode
from tgat_phase1.train import hardware

from reproduction import downstream_local_intervention as local
from reproduction import local_target_annotations, local_turkish_targets
from reproduction.local_intervention_paths import SIDES, TokenPath
from reproduction.local_token_scores import score_noise

from .models import load_base_model, load_tokenizer, resolve_profile
from .rescoring_generic import load_generic_segmenters
from .untied_rows import load_selective_rows


PANELS = {
    "blimp-en": ("blimp", "eng_Latn", local_target_annotations),
    "multiblimp-tr": ("multiblimp", "tur_Latn", local_turkish_targets),
}


class _DualRouteRouter:
    """Minimal router exposing G4 (guided morph) and G1 (original BPE) for whole_paths."""

    def __init__(self, eos_id, bpe_backend, segmenters, stems, morph_lambda):
        self.eos_id = eos_id
        self._bpe = bpe_backend
        self._segmenters = segmenters
        self._stems = stems
        self._lambda = float(morph_lambda)

    def encode(self, text, lang, group):
        if group == "G1":
            return tuple(self._bpe.encode(text, add_special_tokens=False).ids)
        if group == "G4":
            hints = boundary_hints_for_mode(text, lang, self._stems, "morph")
            return self._segmenters[lang].encode(
                text, {k: self._lambda * v for k, v in hints.items()}
            )
        raise ValueError(f"Unsupported local-intervention route group: {group}")


def _make_router_and_segmenters(pilot_run, out_root):
    langmap_dir = out_root / "langmap"
    lm_manifest = read_json(langmap_dir / "manifest.json")
    screen_data = read_json(out_root / "screen.json")
    train_docs = load_split(pilot_run / "corpus", "train.jsonl")
    stems = training_stems(train_docs)
    segmenters = load_generic_segmenters(langmap_dir)
    orig_tok = load_tokenizer(lm_manifest["model"], lm_manifest["model_revision"])
    router = _DualRouteRouter(
        int(lm_manifest["eos_id"]),
        orig_tok.backend_tokenizer,
        segmenters,
        stems,
        float(screen_data["selected_lambda"]),
    )
    return router, segmenters, lm_manifest, screen_data


def _padded_width(row):
    longest = max(len(route["ids"]) for side in row["paths"].values() for route in side.values())
    return max(16, 1 << longest.bit_length())


def _bucket_batches(eligible):
    by_width = {}
    for row in eligible:
        by_width.setdefault(_padded_width(row), []).append(row)
    batches = []
    for width, rows in sorted(by_width.items()):
        size = min(local.BATCH_SIZE, local.LENGTH_LIMIT // width)
        repeat_size = max(1, size // 2)
        if repeat_size == size:
            # Ensure two distinct batch layouts even for very long sequences.
            repeat_size = 1
        batches.append(({"width": width, "batch_size": size, "repeat_batch_size": repeat_size}, rows))
    return batches


def prepare_local(pilot_run, out_root, panels):
    router, segmenters, lm_manifest, screen_data = _make_router_and_segmenters(pilot_run, out_root)
    all_pairs = downstream_data.load_pairs(pilot_run / "downstream/data")
    local_root = out_root / "local-intervention"
    local_root.mkdir(parents=True, exist_ok=True)
    summary = {"model": lm_manifest["model"], "selected_lambda": screen_data["selected_lambda"], "panels": {}}

    for panel in panels:
        dataset, lang, annot_mod = PANELS[panel]
        pairs = [p for p in all_pairs if (p["dataset"], p["lang"]) == (dataset, lang)]
        pieces = segmenters[lang].pieces
        records = []
        for pair in pairs:
            ann = annot_mod.annotate(pair)
            row = local.prepare_pair(pair, ann, router, pieces, match_outside=True)
            if panel == "multiblimp-tr":
                row["template_family"] = row["good_sha256"]
            row["bytes"] = {side: len(pair[side].encode("utf-8")) for side in SIDES}
            records.append(row)

        cov = local.coverage_report(records)
        panel_dir = local_root / panel
        panel_dir.mkdir(parents=True, exist_ok=True)
        local.write_rows(panel_dir / "paths.jsonl", records)
        write_json(panel_dir / "coverage.json", cov)
        summary["panels"][panel] = cov["overall"]
        print(f"[{lm_manifest['profile']} | {panel}] coverage: {cov['overall']}", flush=True)

    write_json(local_root / "prepare_summary.json", summary)
    return summary


def _summarize_scored_rows(rows):
    """Compute Table 2 metrics: A->T vs A->P stable flips, fixed-count subset, cancellation."""
    def _route_stats(subset, target_route):
        n = len(subset)
        flips = 0
        same_dir = 0
        sum_abs = []
        abs_diff = []
        for r in subset:
            a_m = r["a_margin"]
            t_m = r[f"{target_route.lower()}_margin"]
            a_alt = r["alternate_margins"]["A"]
            t_alt = r["alternate_margins"][target_route]
            if r["stable_routes"].get("A") and r["stable_routes"].get(target_route):
                if (a_m > 0) != (t_m > 0) and (a_alt > 0) != (t_alt > 0):
                    flips += 1
            d_good = r["sentences"]["good"][target_route]["logp"] - r["sentences"]["good"]["A"]["logp"]
            d_bad = r["sentences"]["bad"][target_route]["logp"] - r["sentences"]["bad"]["A"]["logp"]
            if (d_good > 0 and d_bad > 0) or (d_good < 0 and d_bad < 0):
                same_dir += 1
            sum_abs.append(abs(d_good) + abs(d_bad))
            abs_diff.append(abs(d_good - d_bad))
        return {
            "n": n,
            "stable_flips": flips,
            "flip_rate": (flips / n) if n else 0.0,
            "same_direction_rate": (same_dir / n) if n else 0.0,
            "mean_sum_abs_delta": mean(sum_abs) if sum_abs else 0.0,
            "mean_abs_margin_delta": mean(abs_diff) if abs_diff else 0.0,
        }

    fixed_t = [
        r for r in rows
        if (r["token_counts"]["good"]["T"] == r["token_counts"]["good"]["A"]
            and r["token_counts"]["bad"]["T"] == r["token_counts"]["bad"]["A"])
    ]
    with_p = [r for r in rows if "P" in r["alternate_margins"]]
    fixed_p = [
        r for r in with_p
        if (r["token_counts"]["good"]["P"] == r["token_counts"]["good"]["A"]
            and r["token_counts"]["bad"]["P"] == r["token_counts"]["bad"]["A"])
    ]
    both_fixed = [
        r for r in with_p
        if (r["token_counts"]["good"]["T"] == r["token_counts"]["good"]["A"]
            and r["token_counts"]["bad"]["T"] == r["token_counts"]["bad"]["A"]
            and r["token_counts"]["good"]["P"] == r["token_counts"]["good"]["A"]
            and r["token_counts"]["bad"]["P"] == r["token_counts"]["bad"]["A"])
    ]
    return {
        "T_all": _route_stats(rows, "T"),
        "T_fixed_count": _route_stats(fixed_t, "T"),
        "P_all": _route_stats(with_p, "P"),
        "P_fixed_count": _route_stats(fixed_p, "P"),
        "matched_pair_T_vs_P_all": {
            "T": _route_stats(with_p, "T"),
            "P": _route_stats(with_p, "P"),
        },
        "matched_pair_T_vs_P_fixed": {
            "T": _route_stats(both_fixed, "T"),
            "P": _route_stats(both_fixed, "P"),
        },
    }


def _score_seed_panel(eligible, model, eos_id, device, seed):
    all_scored = []
    calibrations = []
    for geom, batch_rows in _bucket_batches(eligible):
        width = geom["width"]
        primary = local.layout_scores(batch_rows, model, eos_id, device, width=width, batch_size=geom["batch_size"])
        repeat = local.layout_scores(batch_rows, model, eos_id, device, width=width, batch_size=geom["batch_size"])
        alternate = local.layout_scores(batch_rows, model, eos_id, device, width=width, batch_size=geom["repeat_batch_size"])
        same = score_noise(list(primary.values()), list(repeat.values()))
        alt_drift = score_noise(list(primary.values()), list(alternate.values()))
        cal = {
            "geometry": geom,
            "pair_count": len(batch_rows),
            "max_identical_layout_token_delta": same.max_token_delta,
            "max_identical_layout_margin_delta": same.max_margin_delta,
            "max_alternate_layout_margin_delta": alt_drift.max_margin_delta,
            "near_zero_margin_tolerance": max(local.MIN_TOLERANCE, local.NOISE_MULTIPLIER * same.max_margin_delta),
        }
        calibrations.append(cal)
        scored = local.score_rows(batch_rows, primary, alternate, seed, cal)
        # Attach token counts per route so fixed-count filtering is self-contained.
        by_key = local.index(batch_rows)
        for item in scored:
            src = by_key[downstream.pair_key(item)]
            item["token_counts"] = {
                side: {route: len(path["ids"]) for route, path in src["paths"][side].items()}
                for side in SIDES
            }
        all_scored.extend(scored)
    return all_scored, calibrations


def run_local(pilot_run, out_root, panels, seeds, arm="G4-morph", device_name="cuda"):
    import torch
    from peft import PeftModel

    lm_manifest = read_json(out_root / "langmap/manifest.json")
    model_id = lm_manifest["model"]
    revision = lm_manifest["model_revision"]
    eos_id = int(lm_manifest["eos_id"])
    local_root = out_root / "local-intervention"

    for panel in panels:
        if not (local_root / panel / "paths.jsonl").exists():
            prepare_local(pilot_run, out_root, [panel])

    device, dtype = hardware(argparse.Namespace(device=device_name))
    # Load row IDs from arm training plan (reconstruct deterministically via checkpoint rows.safetensors).
    from safetensors.torch import load_file

    for seed in seeds:
        ckpt_dir = out_root / f"runs/{arm}/seed-{seed}/checkpoint"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_dir}")
        pending_panels = [
            p for p in panels if not (local_root / p / f"{arm}-seed-{seed}/summary.json").exists()
        ]
        if not pending_panels:
            print(f"[{model_id} | {arm} | seed {seed}] Local intervention already complete; skipping.", flush=True)
            continue

        base = load_base_model(model_id, revision, device, dtype)
        model = PeftModel.from_pretrained(base, str(ckpt_dir / "adapter"), is_trainable=False)
        rows_path = ckpt_dir / "rows.safetensors"
        if rows_path.exists():
            saved_ids = load_file(str(rows_path))["ids"].tolist()
            load_selective_rows(model, rows_path, saved_ids, trainable=False)

        for panel in pending_panels:
            records = local.read_rows(local_root / panel / "paths.jsonl")
            eligible = [r for r in records if r["status"] == "eligible"]
            print(f"[{model_id} | {arm} | seed {seed} | {panel}] Scoring {len(eligible)} eligible pairs in dual BF16 layouts...", flush=True)
            scored, calibrations = _score_seed_panel(eligible, model, eos_id, device, seed)
            stats = _summarize_scored_rows(scored)
            out_dir = local_root / panel / f"{arm}-seed-{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            local.write_rows(out_dir / "scores.jsonl", scored)
            write_json(out_dir / "summary.json", {
                "model": model_id, "arm": arm, "seed": seed, "panel": panel,
                "calibrations": calibrations, "metrics": stats,
            })
            t_all = stats["T_all"]
            p_all = stats["P_all"]
            print(
                f"  -> {panel} seed {seed}: A->T flips={t_all['stable_flips']}/{t_all['n']} ({100*t_all['flip_rate']:.2f}%), "
                f"A->P flips={p_all['stable_flips']}/{p_all['n']} ({100*p_all['flip_rate']:.2f}%), "
                f"T same-dir={100*t_all['same_direction_rate']:.1f}% vs P same-dir={100*p_all['same_direction_rate']:.1f}%",
                flush=True,
            )

        del model, base
        if device.type == "cuda":
            torch.cuda.empty_cache()


def summarize_local(out_root, panels, seeds, arm="G4-morph"):
    local_root = out_root / "local-intervention"
    lm_manifest = read_json(out_root / "langmap/manifest.json")
    print(f"\n=== Local Target Intervention Summary: {lm_manifest['model']} ({arm}, seeds={seeds}) ===")
    for panel in panels:
        per_seed = []
        for s in seeds:
            p = local_root / panel / f"{arm}-seed-{s}/summary.json"
            if p.exists():
                per_seed.append(read_json(p)["metrics"])
        if not per_seed:
            continue
        t_flips = sum(m["T_all"]["stable_flips"] for m in per_seed)
        t_n = sum(m["T_all"]["n"] for m in per_seed)
        p_flips = sum(m["P_all"]["stable_flips"] for m in per_seed)
        p_n = sum(m["P_all"]["n"] for m in per_seed)
        mf_t_flips = sum(m["matched_pair_T_vs_P_fixed"]["T"]["stable_flips"] for m in per_seed)
        mf_p_flips = sum(m["matched_pair_T_vs_P_fixed"]["P"]["stable_flips"] for m in per_seed)
        mf_n = sum(m["matched_pair_T_vs_P_fixed"]["T"]["n"] for m in per_seed)
        print(
            f"  [{panel}] A->T={t_flips}/{t_n} ({100*t_flips/t_n if t_n else 0:.2f}%) | "
            f"A->P={p_flips}/{p_n} ({100*p_flips/p_n if p_n else 0:.2f}%) | "
            f"Fixed-count T vs P: {mf_t_flips} vs {mf_p_flips} / {mf_n}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "summary"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--pilot-run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--arm", default="G4-morph")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    profile_info = resolve_profile(args.profile)
    out_root = args.out or (Path("runs/phase2") / profile_info["profile"])

    if args.command == "prepare":
        prepare_local(args.pilot_run, out_root, args.panels)
    elif args.command == "run":
        run_local(args.pilot_run, out_root, args.panels, args.seed, arm=args.arm, device_name=args.device)
    else:
        summarize_local(out_root, args.panels, args.seed, arm=args.arm)


if __name__ == "__main__":
    main()
