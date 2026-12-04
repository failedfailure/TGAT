"""Run the reward-only G4 contrast and the fixed-checkpoint G1 extension."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path

from tgat_phase1 import downstream, downstream_crossover, downstream_data
from tgat_phase1.data import read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import SEEDS, verified_runtime
from tgat_phase1.rescoring import load_segmenters

from . import local_intervention_summary as metrics
from . import downstream_local_intervention as local
from .local_intervention_paths import SIDES, TokenPath
from .local_token_scores import score_noise


GROUPS = {"reward-only": "G4", "g1": "G1"}


def reward_paths(g2_paths, text, lang, router, pieces):
    return (TokenPath.from_text(text, router.encode(text, lang, "G4"), pieces),
            TokenPath.from_text(text, g2_paths[text], pieces))


def verified_g2_paths(pairs, router, segmenter):
    """Check the native G2 IDs against the same fixed segmenter at zero reward."""
    sentences = dict.fromkeys(pair[side] for pair in pairs for side in SIDES)
    paths = {}
    for text in sentences:
        native = tuple(router.encode(text, local.PANEL[1], "G2"))
        if native != tuple(segmenter.encode(text)):
            raise ValueError(f"BLiMP G2 differs from zero-reward G3 for text SHA {sha256(text.encode('utf-8')).hexdigest()}")
        paths[text] = native
    return paths


def overlap_with_bpe(records, original):
    reference = local.index([row for row in original if row["status"] == "eligible"])
    selected = local.index([row for row in records if row["status"] == "eligible"])
    common = sorted(reference.keys() & selected.keys())
    same = [key for key in common if all(tuple(reference[key]["paths"][side]["T"]["ids"])
                                        == tuple(selected[key]["paths"][side]["T"]["ids"]) for side in SIDES)]
    return {"g3_to_bpe_eligible": len(reference), "g3_to_g2_eligible": len(selected), "common_eligible": len(common),
            "same_replacement_paths_both_sides": len(same), "common_ids": [key[-1] for key in common],
            "same_replacement_ids": [key[-1] for key in same]}


def root_of(output, control):
    return output / "extensions" / control


def prepare_reward(run, existing, output):
    original, manifest = local.read_paths(existing, output)
    annotations_path = output / "targets.jsonl"
    if sha256_file(annotations_path) != manifest["target_sha256"]:
        raise ValueError("Frozen BLiMP target annotations differ from the original intervention")
    annotations = local.index(local.read_rows(annotations_path))
    pairs = [pair for pair in downstream_data.load_pairs(existing / "data") if local.inside_panel(pair)]
    if set(local.index(pairs)) != set(annotations):
        raise ValueError("Reward control requires the same complete BLiMP target manifest")
    router = DownstreamModels(run)
    segmenter = load_segmenters(run)[local.PANEL[1]]
    g2_paths = verified_g2_paths(pairs, router, segmenter)
    encode = partial(reward_paths, g2_paths)
    records = [local.prepare_pair(pair, annotations[downstream.pair_key(pair)], router, segmenter.pieces, encode)
               for pair in pairs]
    coverage = local.coverage_report(records)
    overlap = overlap_with_bpe(records, original)
    checkpoint = router.provenance("G4", 42)
    selection_path = router.boundary / "run.json"
    selection = read_json(selection_path)
    if (sha256_file(selection_path) != checkpoint["g3_selection_sha256"]
            or selection["selected_lambda"] != 8.0 or selection["length_weight"] != 0.0):
        raise ValueError("The reward-only study requires the archived lambda-8 G3 routes")
    with local.publish(root_of(output, "reward-only") / "paths") as pending:
        local.write_rows(pending / "paths.jsonl", records)
        local.write_json(pending / "coverage.json", {**coverage, "overlap": overlap})
        local.write_json(pending / "manifest.json", {"scoring_routes": {"native": "G3", "alternate": "G2"},
                         "checkpoint_group": "G4", "g3_lambda": selection["selected_lambda"], "g2_lambda": 0.0,
                         "g3_selection_sha256": checkpoint["g3_selection_sha256"],
                         "g2_parity_unique_sentences": len(g2_paths), "g2_parity_exact": True,
                         "data_manifest_sha256": manifest["data_manifest_sha256"], "target_sha256": manifest["target_sha256"],
                         "original_g3_to_bpe_paths_sha256": manifest["paths_sha256"],
                         "paths_sha256": sha256_file(pending / "paths.jsonl"),
                         "coverage_sha256": sha256_file(pending / "coverage.json")})
    print(f"Verified exact G2/zero-reward paths on {len(g2_paths)} sentences. "
          f"Eligible: {overlap['g3_to_g2_eligible']}; common with BPE: {overlap['common_eligible']}; "
          f"same target paths: {overlap['same_replacement_paths_both_sides']}.", flush=True)


def prepared_records(existing, output, control):
    original, baseline = local.read_paths(existing, output)
    if control == "g1":
        return original, baseline, local.coverage_report(original)
    root = root_of(output, control) / "paths"
    manifest = read_json(root / "manifest.json")
    expected = {
        "original_g3_to_bpe_paths_sha256": baseline["paths_sha256"],
        "data_manifest_sha256": baseline["data_manifest_sha256"], "target_sha256": baseline["target_sha256"],
        "paths_sha256": sha256_file(root / "paths.jsonl"), "coverage_sha256": sha256_file(root / "coverage.json"),
    }
    if not manifest["g2_parity_exact"] or any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Reward-control routes fail the frozen paths manifest")
    return local.read_rows(root / "paths.jsonl"), manifest, read_json(root / "coverage.json")


def g1_archives(existing, router, pairs, ref, seed):
    settings = downstream_crossover.score_settings(existing, ref, smoke=False)
    cells = downstream_crossover.collect_cells(existing, seed, False, router, pairs, settings)
    return {"A": local.index(cells["G1", "G3"]), "F": local.index(cells["G1", "BPE"])}


def control_layout_scores(rows, model, router, device, geometry, *, alternate=False):
    batch = geometry["repeat_batch_size"] if alternate else geometry["batch_size"]
    return local.layout_scores(rows, model, router.eos_id, device, width=geometry["width"], batch_size=batch)


def reward_smoke(rows, model, router, device, geometry):
    first = control_layout_scores(rows, model, router, device, geometry)
    repeated = control_layout_scores(rows, model, router, device, geometry)
    second = control_layout_scores(rows, model, router, device, geometry, alternate=True)
    same = score_noise(list(first.values()), list(repeated.values()))
    alternate = score_noise(list(first.values()), list(second.values()))
    return first, second, {"smoke_pair_count": len(rows), "geometry": geometry,
                           "max_identical_layout_token_delta": same.max_token_delta,
                           "max_identical_layout_margin_delta": same.max_margin_delta,
                           "max_alternate_layout_margin_delta": alternate.max_margin_delta,
                           "near_zero_margin_tolerance": max(local.MIN_TOLERANCE, local.NOISE_MULTIPLIER * same.max_margin_delta)}


def evaluate(run, existing, output, control, seed, records, manifest):
    rows = [row for row in records if row["status"] == "eligible"]
    if not rows:
        print(f"{control}: no target paths change for seed {seed}; no model scores are required", flush=True)
        return
    group = GROUPS[control]
    device, dtype = verified_runtime(read_json(run / "seed-42/run.json"))
    router = DownstreamModels(run, device=device, dtype=dtype)
    checkpoint = router.provenance(group, seed)
    if control == "reward-only":
        original = read_json(output / f"seed-{seed}/run.json")
        if original["checkpoint"] != checkpoint or original["paths_sha256"] != manifest["original_g3_to_bpe_paths_sha256"]:
            raise ValueError("Reward-only control must keep the original G4 checkpoint and target data")
    model = router.load(group, seed)
    geometry = local.layout(records)
    sample = local.smoke_rows(records)
    anchor_delta = None
    if control == "g1":
        pairs, ref = downstream.audited_pairs(run, existing)
        archive = g1_archives(existing, router, pairs, ref, seed)
        smoke, alternate, calibration = local.calibrate(sample, archive, model, router.eos_id, device, geometry)
        print(f"G1 seed {seed}: verifying both historical scoring routes on {len(pairs)} pairs", flush=True)
        anchor_delta = local.baseline_scores(rows, pairs, archive, router, model, device)
    else:
        smoke, alternate, calibration = reward_smoke(sample, model, router, device, geometry)
    local.score_rows(sample, smoke, alternate, seed, calibration)
    for row in sample:
        if row["status"] == "no_op":
            key = downstream.pair_key(row)
            if any(smoke[key, side, "A"] != smoke[key, side, "T"] for side in SIDES):
                raise ValueError("An unchanged target received a different score")
    scores = control_layout_scores(rows, model, router, device, geometry)
    alternate = control_layout_scores(rows, model, router, device, geometry, alternate=True)
    scored = local.score_rows(rows, scores, alternate, seed, calibration)
    alternate_group = "G2" if control == "reward-only" else "G1"
    with local.publish(root_of(output, control) / f"seed-{seed}") as pending:
        local.write_rows(pending / "scores.jsonl", scored)
        local.write_json(pending / "run.json", {"seed": seed, "checkpoint": checkpoint, "control": control,
                         "native_route": "g3-boundary",
                         "alternate_route": router.provenance(alternate_group, seed)["tokenizer"],
                         "paths_sha256": manifest["paths_sha256"], "calibration": calibration, "n_rows": len(scored),
                         "canonical_archive_max_sentence_delta": anchor_delta,
                         "scores_sha256": sha256_file(pending / "scores.jsonl")})
    print(f"{control} seed {seed}: verified local scores for {len(scored)} eligible pairs", flush=True)


def read_control_scores(output, control, seed, paths_sha, expected):
    root = root_of(output, control) / f"seed-{seed}"
    manifest = read_json(root / "run.json")
    path = root / "scores.jsonl"
    if any(manifest.get(key) != value for key, value in {"control": control, "seed": seed, "paths_sha256": paths_sha,
                                                        "scores_sha256": sha256_file(path), "n_rows": len(expected)}.items()):
        raise ValueError("Control score manifest fails validation")
    rows = local.read_rows(path)
    if set(local.index(rows)) != expected or any(row["seed"] != seed for row in rows):
        raise ValueError("Control scores differ from the eligible panel")
    return rows, manifest


def summarize(run, existing, output, control, seeds, records, manifest, coverage):
    by_key = local.index(records)
    expected = {key for key, row in by_key.items() if row["status"] == "eligible"}
    scores = []
    manifests = {}
    for seed in seeds:
        if expected:
            shell, identity = read_control_scores(output, control, seed, manifest["paths_sha256"], expected)
            scores.extend(shell)
            manifests[seed] = identity
    if control == "reward-only":
        report = metrics.summarize_eligible(scores, seeds, population_size=len(records))
    else:
        pairs, ref = downstream.audited_pairs(run, existing)
        router = DownstreamModels(run)
        reference = []
        for seed in seeds:
            archive = g1_archives(existing, router, pairs, ref, seed)
            for key, row in by_key.items():
                reference.append({**{field: row[field] for field in local.KEY + ("template_family", "good_sha256", "bad_sha256")},
                                  "seed": seed, "a_margin": archive["A"][key]["raw_margin"],
                                  "f_margin": archive["F"][key]["raw_margin"]})
        report = metrics.summarize(reference, scores)
    cases = [{field: row[field] for field in ("seed", "id", "phenomenon", "a_margin", "t_margin", "o_margin", "f_margin", "stable")}
             for row in scores if row["a_margin"] > 0 > row["t_margin"]]
    report.update(control=control, coverage=coverage, strict_target_flip_cases=cases,
                  run_manifests=manifests, scoring_routes=manifest.get("scoring_routes", {"native": "G3", "alternate": "BPE"}))
    with local.publish(root_of(output, control) / ("report-" + "-".join(map(str, seeds)))) as pending:
        local.write_json(pending / "summary.json", report)
        bridge = [{"seed": seed, **{field: value for field, value in row.items() if field != "transition_counts"}}
                  for seed, scope in (*report["by_seed"].items(), ("all", report["aggregate"])) for row in scope["bridge"]]
        downstream.write_csv(pending / "bridge.csv", bridge)
    print(f"{control}: verified report for seeds {seeds} with {len(expected)} eligible pairs per seed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary", "execute"))
    parser.add_argument("--control", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path, default=Path("runs/pilot/downstream"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.control)) != len(args.control) or len(set(args.seed)) != len(args.seed):
        parser.error("Controls and seeds must be unique")
    if args.action == "prepare":
        prepare_reward(args.run, args.existing, args.output)
        return
    for control in args.control:
        records, manifest, coverage = prepared_records(args.existing, args.output, control)
        root = root_of(args.output, control)
        if args.action in ("run", "execute"):
            for seed in args.seed:
                if args.action == "run" or not (root / f"seed-{seed}").exists():
                    evaluate(args.run, args.existing, args.output, control, seed, records, manifest)
        if args.action in ("summary", "execute"):
            if not (root / ("report-" + "-".join(map(str, args.seed)))).exists() or args.action == "summary":
                summarize(args.run, args.existing, args.output, control, args.seed, records, manifest, coverage)


if __name__ == "__main__":
    main()
