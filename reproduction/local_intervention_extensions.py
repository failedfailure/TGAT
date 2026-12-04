"""Derive reverse-direction and UTF-8 byte-normalized local effects from saved scores."""

import argparse
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path

from tgat_phase1 import downstream, downstream_crossover
from tgat_phase1.data import read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import SEEDS

from . import local_intervention_summary
from .downstream_local_intervention import (
    KEY, archived_cells, index, publish, read_paths, read_rows, write_json, write_rows,
)
from .local_intervention_paths import SIDES


FORWARD = dict(zip("ATOF", "ATOF", strict=True))
REVERSE = dict(zip("ATOF", "FOTA", strict=True))
SCENARIOS = {
    "bpe_to_g3_raw": ("BPE", "G3", "raw", REVERSE),
    "g3_to_bpe_byte": ("G3", "BPE", "byte", FORWARD),
    "bpe_to_g3_byte": ("BPE", "G3", "byte", REVERSE),
}
TEXT_FIELDS = ("template_family", "good_sha256", "bad_sha256")
REGION_FIELDS = ("prefix_margin_delta", "target_margin_delta", "suffix_margin_delta")
NUMERIC_TOLERANCE = 1e-10


def pair_identity(row):
    return {field: row[field] for field in (*KEY, *TEXT_FIELDS)}


def stable_margin(main, alternate, tolerance):
    return (main > tolerance and alternate > tolerance) or (main < -tolerance and alternate < -tolerance)


def verified_local_scores(results, seed, frozen_eligible, path_identity, checkpoint):
    directory = results / f"seed-{seed}"
    manifest_path = directory / "run.json"
    manifest = read_json(manifest_path)
    path = directory / "scores.jsonl"
    expected = {
        "seed": seed, "smoke": False, "checkpoint": checkpoint, "n_rows": len(frozen_eligible),
        "paths_sha256": path_identity["paths_sha256"], "scorer_source_sha256": path_identity["scorer_source_sha256"],
        "scores_sha256": sha256_file(path),
    }
    if any(manifest.get(field) != value for field, value in expected.items()):
        raise ValueError(f"Seed {seed} does not match the frozen local-score manifest")
    rows = index(read_rows(path))
    if rows.keys() != frozen_eligible.keys():
        raise ValueError(f"Seed {seed} differs from the frozen eligible panel")
    tolerance = manifest["calibration"]["near_zero_margin_tolerance"]
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"Seed {seed} has invalid near-zero tolerance")

    for key, score in rows.items():
        frozen = frozen_eligible[key]
        if score["seed"] != seed or pair_identity(score) != pair_identity(frozen):
            raise ValueError(f"Seed {seed} has inconsistent score identity for {key}")
        routes = {*FORWARD, "P"} if "control" in frozen else set(FORWARD)
        if any(set(score["sentences"][side]) != routes for side in SIDES):
            raise ValueError(f"Seed {seed} has incomplete sentence paths for {key}")
        if set(score["alternate_margins"]) != routes or set(score["stable_routes"]) != routes:
            raise ValueError(f"Seed {seed} has incomplete alternative-layout scores for {key}")
        for route in routes:
            for side in SIDES:
                sentence = score["sentences"][side][route]
                path_record = frozen["paths"][side][route]
                tokens = sentence["token_logps"]
                start, end = path_record["target"]
                regions = [fsum(span) for span in (tokens[:start], tokens[start:end], tokens[end:])]
                if (len(tokens) != len(path_record["ids"]) or not isfinite(sentence["logp"])
                        or sentence["regions"] != regions
                        or not isclose(fsum(tokens), sentence["logp"], rel_tol=0, abs_tol=NUMERIC_TOLERANCE)):
                    raise ValueError(f"Seed {seed} has inconsistent token and sentence scores for {key}/{side}/{route}")
            good, bad = (score["sentences"][side][route]["logp"] for side in SIDES)
            alternate = score["alternate_margins"][route]
            if (good - bad != score[f"{route.lower()}_margin"] or not isfinite(alternate)
                    or score["stable_routes"][route] != stable_margin(good - bad, alternate, tolerance)):
                raise ValueError(f"Seed {seed} has inconsistent pair margin for {key}/{route}")
    return rows, {"manifest_sha256": sha256_file(manifest_path), "scores_sha256": expected["scores_sha256"]}


def derived_score(row, byte_lengths, metric, routes):
    output = {**pair_identity(row), "seed": row["seed"]}
    divisors = byte_lengths if metric == "byte" else (1, 1)
    route_map = {**routes}
    if routes == FORWARD and "P" in row["sentences"]["good"]:
        route_map["P"] = "P"

    def margin(route, field):
        left, right = (row["sentences"][side][route][field] for side in SIDES)
        if field == "logp":
            return left / divisors[0] - right / divisors[1]
        return [good / divisors[0] - bad / divisors[1] for good, bad in zip(left, right, strict=True)]

    for target, source in route_map.items():
        output[f"{target.lower()}_margin"] = margin(source, "logp")
    delta_regions = [t - a for t, a in zip(margin(routes["T"], "regions"), margin(routes["A"], "regions"), strict=True)]
    if (not isclose(delta_regions[0], 0.0, rel_tol=0, abs_tol=NUMERIC_TOLERANCE)
            or not isclose(fsum(delta_regions), output["t_margin"] - output["a_margin"],
                           rel_tol=0, abs_tol=NUMERIC_TOLERANCE)):
        raise ValueError(f"Inconsistent target-only region deltas for {row['id']}")
    output.update(zip(REGION_FIELDS, delta_regions, strict=True))
    if metric == "raw":
        output["alternate_margins"] = {target: row["alternate_margins"][source] for target, source in route_map.items()}
        output["stable_routes"] = {target: row["stable_routes"][source] for target, source in route_map.items()}
        output["stable"] = output["stable_routes"]["A"] and output["stable_routes"]["T"]
    return output


def summarized(full, local, metric):
    if metric == "raw":
        return local_intervention_summary.summarize(full, local)

    # Omit unsupported stability outputs because only raw alternate-layout margins were saved.
    report = local_intervention_summary.summarize(full, [{**row, "stable": False} for row in local])
    for group in (report["aggregate"], *report["by_seed"].values()):
        for field in ("stable_only", "stable_t_and_f", "alternate_batch"):
            del group[field]
        del group["matched_t_vs_p"]["stable_only"]
        del group["clustered_intervals"]["rates"]["stable_t_strict_flip_rate"]
    for field in ("stable_any_seed", "stable_all_seeds"):
        del report["target_strict_flip_ids"][field]
    return report


def run_extensions(run, existing, results, out, seeds):
    frozen_rows, path_identity = read_paths(existing, results)
    if path_identity["target_sha256"] != sha256_file(results / "targets.jsonl"):
        raise ValueError("The target annotation file differs from the frozen paths")
    frozen = index(frozen_rows)
    eligible = {key: row for key, row in frozen.items() if row["status"] == "eligible"}
    pairs, reference = downstream.audited_pairs(run, existing)
    pair_lookup = index(pairs)
    byte_lengths = {}
    for key, row in frozen.items():
        encoded = [pair_lookup[key][side].encode("utf-8") for side in SIDES]
        for side, sentence in zip(SIDES, encoded, strict=True):
            if not sentence or sha256(sentence).hexdigest() != row[f"{side}_sha256"]:
                raise ValueError(f"Frozen benchmark text differs from prepared paths for {key}/{side}")
        byte_lengths[key] = tuple(map(len, encoded))

    router = DownstreamModels(run)
    inputs = {}
    full_by_scenario = {scenario: [] for scenario in SCENARIOS}
    local_by_scenario = {scenario: [] for scenario in SCENARIOS}
    for seed in seeds:
        archive = archived_cells(run, existing, seed, router, pairs, reference)
        checkpoint = router.provenance("G4", seed)
        saved, identity = verified_local_scores(results, seed, eligible, path_identity, checkpoint)
        inputs[str(seed)] = {**identity, "checkpoint": checkpoint, "archive_manifest_sha256": {
            "G3": sha256_file(downstream.result_path(existing, "G4", seed) / "run.json"),
            "BPE": sha256_file(downstream_crossover.output_dir(existing, seed, False) / "G4-BPE/run.json"),
        }}
        for scenario, (_, _, metric, routes) in SCENARIOS.items():
            full_by_scenario[scenario].extend({
                **pair_identity(row), "seed": seed,
                **{f"{route.lower()}_margin": archive[routes[route]][key][f"{metric}_margin"] for route in ("A", "F")},
            } for key, row in frozen.items())
            local_by_scenario[scenario].extend(derived_score(row, byte_lengths[key], metric, routes)
                                               for key, row in saved.items())

    reports = {}
    bridge, flips = [], []
    for scenario, (baseline, alternative, metric, routes) in SCENARIOS.items():
        report = summarized(full_by_scenario[scenario], local_by_scenario[scenario], metric)
        report["design"] = {"checkpoint": "G4", "baseline_tokenization": baseline,
                            "alternative_tokenization": alternative, "metric": metric,
                            "source_routes": routes, "reuses_approximate_control": routes == FORWARD,
                            "alternate_batch_stability_available": metric == "raw"}
        reports[scenario] = report
        for seed, group in (*report["by_seed"].items(), ("all", report["aggregate"])):
            bridge.extend({"scenario": scenario, "seed": seed,
                           **{field: value for field, value in row.items() if field != "transition_counts"}}
                          for row in group["bridge"])
            layouts = {"primary": group["transitions"]["T"]}
            if metric == "raw":
                layouts.update(alternate=group["alternate_batch"]["T"], stable_subset=group["stable_only"]["T"])
            flips.extend({"scenario": scenario, "seed": seed, "layout": layout,
                          **{field: value for field, value in counts.items() if field != "transition_counts"}}
                         for layout, counts in layouts.items())

    with publish(out) as pending:
        write_json(pending / "summary.json", reports)
        downstream.write_csv(pending / "bridge.csv", bridge)
        downstream.write_csv(pending / "flips.csv", flips)
        write_rows(pending / "margins.jsonl", ({"scenario": scenario, **row}
                                                for scenario, rows in local_by_scenario.items() for row in rows))
        write_json(pending / "manifest.json", {
            "derived_source_sha256": sha256_file(Path(__file__)), "original_paths": path_identity,
            "archive_reference_manifest_sha256": reference, "seeds": inputs, "eligible_pairs": len(eligible),
            "byte_margin": "good_logp / good_utf8_bytes - bad_logp / bad_utf8_bytes",
            "reverse_matched_control": "not scored; saved control is a G3-to-BPE splice on a G3 baseline",
            "byte_alternate_layout": "not scored; saved alternate layout contains pair margins only",
            "output_sha256": {path.name: sha256_file(path) for path in sorted(pending.iterdir())},
        })
    print(f"Verified reverse and byte-normalized effects on {len(eligible)} eligible pairs: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    run_extensions(args.run, args.existing or args.run / "downstream", args.results,
                   args.out or args.results / "extensions/reverse-and-byte", sorted(set(args.seed)))


if __name__ == "__main__":
    main()
