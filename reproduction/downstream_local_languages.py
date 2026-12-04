"""Score blind-annotated Japanese and Turkish target spans on the frozen G4 checkpoints."""

import argparse
from collections import Counter
from pathlib import Path

from tgat_phase1 import downstream, downstream_data
from tgat_phase1.data import read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import SEEDS, verified_runtime
from tgat_phase1.rescoring import load_segmenters

from . import downstream_local_intervention as local
from . import local_intervention_summary as metrics
from .local_intervention_paths import SIDES
from .local_token_scores import TokenSequenceScore


PANELS = {"jblimp": ("jblimp", "jpn_Jpan"), "multiblimp-tr": ("multiblimp", "tur_Latn")}
ARCHIVE_METRICS = {"raw": "raw_margin", "byte": "byte_margin"}
SCORE_FILES = {"raw": "scores.jsonl", "byte": "scores-per-byte.jsonl"}


def root_of(output, panel):
    return output / "extensions" / panel


def annotation_module(panel):
    if panel == "jblimp":
        from . import local_japanese_targets

        return local_japanese_targets
    from . import local_turkish_targets

    return local_turkish_targets


def prepare_panel(pairs, existing, output, panel, router, segmenter):
    module = annotation_module(panel)
    annotations = [module.annotate(pair) for pair in pairs]
    records = []
    for pair, annotation in zip(pairs, annotations, strict=True):
        if downstream.pair_key(pair) != downstream.pair_key(annotation):
            raise ValueError("Multilingual annotation changed a frozen pair key")
        row = local.prepare_pair(pair, annotation, router, segmenter.pieces, match_outside=panel != "jblimp")
        if panel == "multiblimp-tr":
            row["template_family"] = row["good_sha256"]
        row["bytes"] = {side: len(pair[side].encode("utf-8")) for side in SIDES}
        records.append(row)
    eligible = [row for row in records if row["status"] == "eligible"]
    coverage = local.coverage_report(records)
    source_histogram = Counter(pair["good"] for pair in pairs)
    coverage["dependence"] = {
        "exact_distinct_pairs": len({(pair["good"], pair["bad"]) for pair in pairs}),
        "accepted_sentence_groups": len(source_histogram),
        "items_with_a_reused_accepted_sentence": sum(count for count in source_histogram.values() if count > 1),
        "eligible_groups_for_bootstrap": len({row["template_family"] for row in eligible}),
    }
    geometry = local.layout(local.smoke_rows(records) + eligible) if eligible else None
    if geometry:
        geometry["repeat_batch_size"] = max(1, geometry["batch_size"] // 2)
        if geometry["repeat_batch_size"] == geometry["batch_size"]:
            raise ValueError("This panel needs two distinct scoring batch sizes")
    with local.publish(root_of(output, panel) / "paths") as pending:
        local.write_rows(pending / "targets.jsonl", annotations)
        local.write_rows(pending / "paths.jsonl", records)
        local.write_json(pending / "coverage.json", coverage)
        local.write_json(pending / "manifest.json", {
            "panel": list(PANELS[panel]), "geometry": geometry, "checkpoint_group": "G4",
            "resampling_group": "accepted sentence SHA-256" if panel == "multiblimp-tr" else "JBLiMP phenomenon proxy",
            "matched_outside_control": panel != "jblimp",
            "data_manifest_sha256": sha256_file(existing / "data/manifest.json"),
            "annotation_source_sha256": sha256_file(Path(module.__file__)),
            "language_runner_sha256": sha256_file(Path(__file__)),
            "outputs": {name: sha256_file(pending / name) for name in ("paths.jsonl", "targets.jsonl", "coverage.json")},
        })
    print(f"{panel}: {coverage['overall']}; geometry {geometry}", flush=True)


def prepare(run, existing, output, panels):
    pairs = downstream_data.load_pairs(existing / "data")
    router = DownstreamModels(run)
    segmenters = load_segmenters(run)
    for panel in panels:
        dataset, lang = PANELS[panel]
        selected = [pair for pair in pairs if (pair["dataset"], pair["lang"]) == (dataset, lang)]
        prepare_panel(selected, existing, output, panel, router, segmenters[lang])


def read_panel(existing, output, panel):
    root = root_of(output, panel) / "paths"
    manifest = read_json(root / "manifest.json")
    expected = {"panel": list(PANELS[panel]), "data_manifest_sha256": sha256_file(existing / "data/manifest.json"),
                "annotation_source_sha256": sha256_file(Path(annotation_module(panel).__file__))}
    runner_hashes = {sha256_file(Path(__file__))}
    archived_runner = output / "extensions/language-runner-before-buckets.py"
    if archived_runner.exists():
        runner_hashes.add(sha256_file(archived_runner))
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest["language_runner_sha256"] not in runner_hashes
            or any(sha256_file(root / name) != digest for name, digest in manifest["outputs"].items())):
        raise ValueError("Frozen multilingual input does not match its manifest")
    return local.read_rows(root / "paths.jsonl"), manifest


def per_byte_scores(scores, rows):
    lookup = local.index(rows)
    scaled = {}
    for (key, side, route), score in scores.items():
        size = lookup[key]["bytes"][side]
        scaled[key, side, route] = TokenSequenceScore(tuple(logp / size for logp in score.logps), score.total / size)
    return scaled


def padded_width(row):
    longest = max(len(route["ids"]) for side in row["paths"].values() for route in side.values())
    return max(16, 1 << longest.bit_length())


def planned_batches(output, panel, records, manifest):
    eligible = [row for row in records if row["status"] == "eligible"]
    if panel != "multiblimp-tr" or not eligible:
        return [(manifest["geometry"], eligible)] if eligible else []
    by_width = {}
    for row in eligible:
        by_width.setdefault(padded_width(row), []).append(row)
    batches = []
    for width, rows in sorted(by_width.items()):
        size = min(local.BATCH_SIZE, local.LENGTH_LIMIT // width)
        if size < 2:
            raise ValueError("Length buckets require two distinct batch sizes")
        geometry = {"width": width, "batch_size": size, "repeat_batch_size": size // 2}
        batches.append((geometry, rows))
    plan = {"policy": "smallest power of two wider than all paths in the pair, at least 16 positions",
            "paths_sha256": manifest["outputs"]["paths.jsonl"], "runner_sha256": sha256_file(Path(__file__)),
            "buckets": [{"geometry": geometry, "ids": [row["id"] for row in rows]} for geometry, rows in batches]}
    root = root_of(output, panel) / "scoring-plan"
    if root.exists():
        if read_json(root / "manifest.json") != plan:
            raise ValueError("Length-bucket plan differs from the frozen assignments")
    else:
        with local.publish(root) as pending:
            local.write_json(pending / "manifest.json", plan)
    return batches


def score_batch_group(records, eligible, geometry, archive, model, router, device, seed):
    usable_noop = next((row for row in records if row["status"] == "no_op"
                        and padded_width(row) <= geometry["width"]), None)
    sample = local.smoke_rows(eligible + ([usable_noop] if usable_noop else []))
    sample_scores, sample_repeat, calibration = local.calibrate(sample, archive, model, router.eos_id, device, geometry)
    local.score_rows(sample, sample_scores, sample_repeat, seed, calibration)
    scores = local.layout_scores(eligible, model, router.eos_id, device,
                                 width=geometry["width"], batch_size=geometry["batch_size"])
    alternate = local.layout_scores(eligible, model, router.eos_id, device,
                                    width=geometry["width"], batch_size=geometry["repeat_batch_size"])
    return {
        "raw": local.score_rows(eligible, scores, alternate, seed, calibration),
        "byte": local.score_rows(eligible, per_byte_scores(scores, eligible), per_byte_scores(alternate, eligible), seed, calibration),
    }, calibration


def evaluate_seed(run, existing, output, panels, seed):
    device, dtype = verified_runtime(read_json(run / "seed-42/run.json"))
    pairs, ref = downstream.audited_pairs(run, existing)
    router = DownstreamModels(run, device=device, dtype=dtype)
    archive = local.archived_cells(run, existing, seed, router, pairs, ref)
    checkpoint = router.provenance("G4", seed)
    if checkpoint != read_json(output / f"seed-{seed}/run.json")["checkpoint"]:
        raise ValueError("Multilingual experiments require the same verified G4 snapshot")
    model = router.load("G4", seed)
    for panel in panels:
        records, manifest = read_panel(existing, output, panel)
        batches = planned_batches(output, panel, records, manifest)
        if not batches:
            print(f"{panel} seed {seed}: no target paths change", flush=True)
            continue
        calibrations = []
        results = {metric: [] for metric in SCORE_FILES}
        for geometry, eligible in batches:
            print(f"{panel} seed {seed} width {geometry['width']}: scoring {len(eligible)} pairs in two layouts", flush=True)
            scored, calibration = score_batch_group(records, eligible, geometry, archive, model, router, device, seed)
            calibrations.append(calibration)
            for metric, rows in scored.items():
                results[metric].extend(rows)
        path = root_of(output, panel) / f"seed-{seed}"
        plan_path = root_of(output, panel) / "scoring-plan/manifest.json"
        with local.publish(path) as pending:
            for metric, rows in results.items():
                local.write_rows(pending / SCORE_FILES[metric], rows)
            local.write_json(pending / "run.json", {"seed": seed, "checkpoint": checkpoint, "calibration_by_width": calibrations,
                             "scoring_plan_sha256": sha256_file(plan_path) if plan_path.exists() else None,
                             "paths_sha256": manifest["outputs"]["paths.jsonl"], "rows": len(results["raw"]),
                             "outputs": {name: sha256_file(pending / name) for name in SCORE_FILES.values()}})


def summarize_panel(run, existing, output, panel, seeds):
    records, input_identity = read_panel(existing, output, panel)
    dataset = local.index(records)
    expected = {key for key, row in dataset.items() if row["status"] == "eligible"}
    panel_root = root_of(output, panel)
    router = DownstreamModels(run)
    pairs, ref = downstream.audited_pairs(run, existing)
    references = {metric: [] for metric in ARCHIVE_METRICS}
    results = {metric: [] for metric in ARCHIVE_METRICS}
    run_manifests = {}
    plan_path = panel_root / "scoring-plan/manifest.json"
    plan_hash = sha256_file(plan_path) if plan_path.exists() else None
    for seed in seeds:
        archive = local.archived_cells(run, existing, seed, router, pairs, ref)
        if expected:
            seed_root = panel_root / f"seed-{seed}"
            identity = read_json(seed_root / "run.json")
            if (identity["paths_sha256"] != input_identity["outputs"]["paths.jsonl"] or identity["seed"] != seed
                    or identity.get("scoring_plan_sha256") != plan_hash
                    or identity["rows"] != len(expected) or identity["checkpoint"] != router.provenance("G4", seed)
                    or any(sha256_file(seed_root / name) != digest for name, digest in identity["outputs"].items())):
                raise ValueError("Multilingual score manifest fails verification")
            run_manifests[seed] = identity
        for metric, archived_key in ARCHIVE_METRICS.items():
            references[metric].extend(
                {**{field: row[field] for field in local.KEY + ("template_family", "good_sha256", "bad_sha256")},
                 "seed": seed, "a_margin": archive["A"][key][archived_key], "f_margin": archive["F"][key][archived_key]}
                for key, row in dataset.items())
            if expected:
                scores = local.read_rows(seed_root / SCORE_FILES[metric])
                if set(local.index(scores)) != expected or any(row["seed"] != seed for row in scores):
                    raise ValueError("Multilingual score keys differ from frozen eligibility")
                results[metric].extend(scores)
    reports = {metric: metrics.summarize(references[metric], results[metric]) for metric in results}
    with local.publish(panel_root / ("report-" + "-".join(map(str, seeds)))) as pending:
        local.write_json(pending / "summary.json", {"panel": list(PANELS[panel]), "raw": reports["raw"], "byte": reports["byte"],
                         "inputs": input_identity, "run_manifests": run_manifests,
                         "scoring_plan": read_json(plan_path) if plan_hash else None,
                         "coverage": read_json(panel_root / "paths/coverage.json")})
        bridge = [{"metric": metric, "seed": seed, **{key: value for key, value in row.items() if key != "transition_counts"}}
                  for metric, report in reports.items() for seed, scope in (*report["by_seed"].items(), ("all", report["aggregate"]))
                  for row in scope["bridge"]]
        downstream.write_csv(pending / "bridge.csv", bridge)
    print(f"{panel}: verified reports for seeds {seeds}, {len(expected)} eligible pairs per seed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute"))
    parser.add_argument("--panel", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path, default=Path("runs/pilot/downstream"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.panel)) != len(args.panel) or len(set(args.seed)) != len(args.seed):
        parser.error("Panels and seeds must be unique")
    if args.action == "prepare":
        prepare(args.run, args.existing, args.output, args.panel)
        return
    for seed in args.seed:
        missing = [panel for panel in args.panel if not (root_of(args.output, panel) / f"seed-{seed}").exists()]
        if missing:
            evaluate_seed(args.run, args.existing, args.output, missing, seed)
    for panel in args.panel:
        report = root_of(args.output, panel) / ("report-" + "-".join(map(str, args.seed)))
        if not report.exists():
            summarize_panel(args.run, args.existing, args.output, panel, args.seed)


if __name__ == "__main__":
    main()
