"""Prepare and score G4 target-only interventions on the archived English BLiMP panel."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from tempfile import mkdtemp
from shutil import rmtree

from tgat_phase1 import downstream, downstream_crossover, downstream_data
from tgat_phase1.data import read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import SEEDS, verified_runtime
from tgat_phase1.rescoring import load_segmenters

from . import local_intervention_summary
from .local_intervention_paths import MATCHING, SIDES, local_paths, matched_control, validate_span, whole_paths
from .local_token_scores import region_totals, score_fixed_sequences, score_noise, score_token_sequences


BASE_COMMIT = "2301bb444396a1ab50334acec1b780eb6bcb61a1"
PANEL = ("blimp", "eng_Latn")
BATCH_SIZE = downstream_crossover.BATCH_SIZE
ARCHIVE_TOLERANCE = 1e-5
MIN_TOLERANCE = 1e-6
NOISE_MULTIPLIER = 2
KEY = ("dataset", "lang", "phenomenon", "id")
LENGTH_LIMIT = downstream.PROTOCOL["batch_positions"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


@contextmanager
def publish(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError(f"Results already published to {directory}. Choose a new output or use the saved results.")
    pending = Path(mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        yield pending
        pending.rename(directory)
    finally:
        if pending.exists():
            rmtree(pending)


def index(rows):
    by_key = {downstream.pair_key(row): row for row in rows}
    if len(rows) != len(by_key):
        raise ValueError("Duplicate minimal-pair key")
    return by_key


def inside_panel(row):
    return (row["dataset"], row["lang"]) == PANEL


def prepare_pair(pair, annotation, router, pieces, encode_paths=whole_paths, *, match_outside=True):
    row = {field: pair[field] for field in KEY}
    row["template_family"] = annotation["template_family"]
    row["annotated"] = annotation["status"] == "annotated"
    for side in SIDES:
        digest = sha256(pair[side].encode("utf-8")).hexdigest()
        if digest != annotation[f"{side}_text_sha256"]:
            raise ValueError(f"Annotation refers to a different sentence: {pair['id']} {side}")
        row[f"{side}_sha256"] = digest
    if not row["annotated"]:
        return {**row, "status": "unannotated", "reason": annotation["reason"]}
    row["sites"] = {side: annotation[side] for side in SIDES}
    targets = {side: validate_span(pair[side], annotation[side]) for side in SIDES}
    routes = {side: encode_paths(pair[side], pair["lang"], router, pieces) for side in SIDES}
    variants = {side: local_paths(pair[side], routes[side], targets[side], pieces) for side in SIDES}
    if any(parts is None for parts in variants.values()):
        return {**row, "status": "crosses_boundary", "sides": [side for side in SIDES if variants[side] is None]}
    row["paths"] = variants
    row["changed_sides"] = [side for side in SIDES if variants[side]["A"]["ids"] != variants[side]["T"]["ids"]]
    if not row["changed_sides"]:
        return {**row, "status": "no_op"}
    if any(len(path["ids"]) > LENGTH_LIMIT for paths in variants.values() for path in paths.values()):
        return {**row, "status": "over_length"}
    control = matched_control(pair, targets, routes, pieces, LENGTH_LIMIT) if match_outside else None
    if control:
        for side in SIDES:
            variants[side]["P"] = control["paths"][side]
        row["control"] = {field: control[field] for field in ("span", "differences")}
    return {**row, "status": "eligible"}


def coverage(rows):
    counts = Counter(row["status"] for row in rows)
    return {"total": len(rows), "annotated": sum(row["annotated"] for row in rows),
            "both_sides_splice": counts["eligible"] + counts["no_op"] + counts["over_length"],
            "changed_and_scorable": counts["eligible"], "matched_control": sum("control" in row for row in rows),
            "status": dict(counts), "unannotated_reasons": dict(Counter(row["reason"] for row in rows if not row["annotated"]))}


def coverage_report(records):
    by_phenomenon = {}
    for row in records:
        by_phenomenon.setdefault(row["phenomenon"], []).append(row)
    return {"overall": coverage(records), "by_phenomenon": {
        name: coverage(by_phenomenon[name]) for name in sorted(by_phenomenon)}}


def prepare(run, existing, targets, output):
    data_dir = existing / "data"
    all_pairs = downstream_data.load_pairs(data_dir)
    pairs = [pair for pair in all_pairs if inside_panel(pair)]
    annotations = index(read_rows(targets))
    if set(index(pairs)) != set(annotations):
        raise ValueError("The independent target list must cover the entire frozen English BLiMP panel")
    router = DownstreamModels(run)
    segmenters = load_segmenters(run)
    records = [prepare_pair(pair, annotations[downstream.pair_key(pair)], router, segmenters[PANEL[1]].pieces)
               for pair in pairs]
    fixture = next(pair for pair in all_pairs if pair["lang"] == "jpn_Jpan")
    multibyte = whole_paths(fixture["good"], fixture["lang"], router, segmenters[fixture["lang"]].pieces)
    smoke_checks = {"multibyte_roundtrip_id": fixture["id"], "multibyte_g3_targets": len(multibyte[0].ids),
                    "multibyte_bpe_targets": len(multibyte[1].ids)}
    report = coverage_report(records)
    with publish(output / "paths") as pending:
        write_rows(pending / "paths.jsonl", records)
        write_json(pending / "coverage.json", report)
        write_json(pending / "manifest.json", {
            "schema_version": 1, "baseline_commit": BASE_COMMIT, "panel": list(PANEL), "matching": MATCHING,
            "data_manifest_sha256": sha256_file(data_dir / "manifest.json"), "target_sha256": sha256_file(targets),
            "paths_sha256": sha256_file(pending / "paths.jsonl"), "scoring_protocol": downstream.PROTOCOL,
            "scorer_source_sha256": sha256_file(Path(downstream.__file__)), "checks": smoke_checks,
        })
    print(json.dumps(report["overall"], ensure_ascii=False), flush=True)


def read_paths(existing, output):
    root = output / "paths"
    manifest = read_json(root / "manifest.json")
    expected = {"data_manifest_sha256": sha256_file(existing / "data/manifest.json"),
                "paths_sha256": sha256_file(root / "paths.jsonl"), "scorer_source_sha256": sha256_file(Path(downstream.__file__))}
    if any(manifest.get(field) != value for field, value in expected.items()):
        raise ValueError("Prepared paths differ from their frozen manifest")
    return read_rows(root / "paths.jsonl"), manifest


def smoke_rows(records):
    eligible = [row for row in records if row["status"] == "eligible"]
    distinct = {}
    for row in eligible:
        distinct.setdefault((tuple(row["changed_sides"]), "control" in row), row)
    chosen = list(distinct.values())
    chosen_ids = {row["id"] for row in chosen}
    phenomena = {row["phenomenon"] for row in chosen}
    for row in eligible:
        if len(chosen) >= 12:
            break
        if row["phenomenon"] not in phenomena:
            chosen.append(row)
            chosen_ids.add(row["id"])
            phenomena.add(row["phenomenon"])
    chosen += [row for row in eligible if row["id"] not in chosen_ids][:12 - len(chosen)]
    noop = next((row for row in records if row["status"] == "no_op"), None)
    return chosen + ([noop] if noop is not None else [])


def archived_cells(run, existing, seed, router=None, pairs=None, ref=None):
    if pairs is None:
        pairs, ref = downstream.audited_pairs(run, existing)
    router = router or DownstreamModels(run)
    protocol = downstream_crossover.score_settings(existing, ref, False)
    cells = downstream_crossover.collect_cells(existing, seed, False, router, pairs, protocol)
    return {"A": index(cells["G4", "G3"]), "F": index(cells["G4", "BPE"])}


def layout(records):
    longest = max(len(path["ids"]) for row in records if "paths" in row
                  for paths in row["paths"].values() for path in paths.values())
    if longest >= LENGTH_LIMIT:
        raise ValueError("The local panel requires a padded slot beyond the longest path")
    width = min(1 << longest.bit_length(), LENGTH_LIMIT)
    return {"width": width, "batch_size": min(BATCH_SIZE, LENGTH_LIMIT // width), "repeat_batch_size": 1}


def layout_scores(rows, model, eos, device, *, width, batch_size):
    routes = ("A", "T", "O", "F", "P")
    if batch_size == 1:
        # Every real row has the same padded singleton shape, regardless of route or order.
        slots = {(downstream.pair_key(row), side, route): tuple(row["paths"][side][route]["ids"])
                 for route in routes for row in rows if route in row["paths"]["good"] for side in SIDES}
        unique_paths = list(dict.fromkeys(slots.values()))
        scores = score_fixed_sequences(model, unique_paths, eos, device, width=width, batch_size=batch_size)
        by_path = dict(zip(unique_paths, scores, strict=True))
        return {slot: by_path[ids] for slot, ids in slots.items()}
    scores = {}
    for route in routes:
        if all(route not in row["paths"]["good"] for row in rows):
            continue
        side_paths = [row["paths"][side] for row in rows for side in SIDES]
        ids = [paths.get(route, paths["A"])["ids"] for paths in side_paths]
        values = score_fixed_sequences(model, ids, eos, device, width=width, batch_size=batch_size)
        for row, good, bad in zip(rows, values[::2], values[1::2], strict=True):
            if route not in row["paths"]["good"]:
                continue
            key = downstream.pair_key(row)
            scores[key, "good", route] = good
            scores[key, "bad", route] = bad
    return scores


def calibrate(rows, archive, model, eos, device, geometry):
    width = geometry["width"]
    batch = geometry["batch_size"]
    primary = layout_scores(rows, model, eos, device, width=width, batch_size=batch)
    repeat = layout_scores(rows, model, eos, device, width=width, batch_size=batch)
    alternate = layout_scores(rows, model, eos, device, width=width, batch_size=geometry["repeat_batch_size"])
    same = score_noise(list(primary.values()), list(repeat.values()))
    alternate_drift = score_noise(list(primary.values()), list(alternate.values()))
    archive_margin_delta = []
    for route in ("A", "F"):
        ids = [row["paths"][side][route]["ids"] for row in rows for side in SIDES]
        historical_layout = score_token_sequences(model, ids, eos, device, BATCH_SIZE)
        historical_scorer = downstream.score_sequences(model, ids, eos, device, BATCH_SIZE)
        if any(not isclose(a.total, b, rel_tol=0, abs_tol=ARCHIVE_TOLERANCE)
               for a, b in zip(historical_layout, historical_scorer, strict=True)):
            raise ValueError(f"Per-token totals disagree with the original scorer on route {route}")
        for row in rows:
            key = downstream.pair_key(row)
            past = archive[route][key]
            good, bad = (primary[key, side, route] for side in SIDES)
            if len(good.logps) != past["good_tokens"] or len(bad.logps) != past["bad_tokens"]:
                raise ValueError(f"Smoke path differs from its archived token count for {key}")
            archive_margin_delta.append(abs(good.total - bad.total - past["raw_margin"]))
            if row["status"] == "no_op" and route == "A":
                for side in SIDES:
                    if primary[key, side, "A"] != primary[key, side, "T"]:
                        raise ValueError(f"No-op path changed its score for {key} {side}")
    measurement = {
        "smoke_pair_count": len(rows), "geometry": geometry,
        "max_archive_sample_margin_delta": max(archive_margin_delta),
        "max_identical_layout_token_delta": same.max_token_delta,
        "max_identical_layout_margin_delta": same.max_margin_delta,
        "max_alternate_layout_margin_delta": alternate_drift.max_margin_delta,
        "near_zero_margin_tolerance": max(MIN_TOLERANCE, NOISE_MULTIPLIER * same.max_margin_delta),
    }
    return primary, alternate, measurement


def baseline_scores(rows, pairs, archive, router, model, device):
    sentence_keys = list(dict.fromkeys((pair["lang"], pair[side]) for pair in pairs for side in SIDES))
    positions = {key: i for i, key in enumerate(sentence_keys)}
    indexed_pairs = index(pairs)
    deltas = {}
    for route, group in (("A", "G4"), ("F", "G1")):
        inputs = [router.encode(text, lang, group) for lang, text in sentence_keys]
        baseline = score_token_sequences(model, inputs, router.eos_id, device, BATCH_SIZE)
        max_difference = 0.0
        for key, past in archive[route].items():
            for side in SIDES:
                sentence = indexed_pairs[key][side]
                score = baseline[positions[key[1], sentence]]
                difference = abs(score.total - past[f"{side}_logp"])
                max_difference = max(max_difference, difference)
                if len(score.logps) != past[f"{side}_tokens"] or difference > ARCHIVE_TOLERANCE:
                    raise ValueError(f"Canonical {route} failed original full-batch parity for {key} {side}")
        for row in rows:
            key = downstream.pair_key(row)
            for side in SIDES:
                pos = positions[key[1], indexed_pairs[key][side]]
                if list(inputs[pos]) != row["paths"][side][route]["ids"]:
                    raise ValueError(f"Prepared path does not match canonical {route} for {key} {side}")
        deltas[route] = max_difference
    return deltas


def score_rows(rows, scores, alternate, seed, calibration):
    results = []
    for row in rows:
        output = {field: row[field] for field in KEY + ("template_family", "good_sha256", "bad_sha256", "changed_sides")}
        key = downstream.pair_key(row)
        output.update(seed=seed, sentences={side: {} for side in SIDES}, alternate_margins={}, stable_routes={})
        tolerance = calibration["near_zero_margin_tolerance"]
        for route in row["paths"]["good"]:
            for side in SIDES:
                path = row["paths"][side][route]
                score = scores[key, side, route]
                regions = region_totals(score, *path["target"])
                output["sentences"][side][route] = {"logp": score.total, "regions": regions, "token_logps": score.logps}
            main_margin = scores[key, "good", route].total - scores[key, "bad", route].total
            repeat_margin = alternate[key, "good", route].total - alternate[key, "bad", route].total
            output[f"{route.lower()}_margin"] = main_margin
            output["alternate_margins"][route] = repeat_margin
            output["stable_routes"][route] = ((main_margin > tolerance and repeat_margin > tolerance)
                                               or (main_margin < -tolerance and repeat_margin < -tolerance))
        delta = {}
        for side in SIDES:
            variants = output["sentences"][side]
            delta[side] = [after - before for after, before in zip(variants["T"]["regions"], variants["A"]["regions"])]
            prefix_tokens = row["paths"][side]["A"]["target"][0]
            prefix_tolerance = max(ARCHIVE_TOLERANCE, NOISE_MULTIPLIER * prefix_tokens
                                   * calibration["max_identical_layout_token_delta"])
            if abs(delta[side][0]) > prefix_tolerance:
                raise ValueError(f"Causal prefix differs beyond smoke tolerance for {key} {side}")
        regions = [good - bad for good, bad in zip(delta["good"], delta["bad"])]
        residual = fsum(regions) - (output["t_margin"] - output["a_margin"])
        if abs(residual) > ARCHIVE_TOLERANCE:
            raise ValueError(f"Region contributions do not add back to the margin change for {key}")
        fields = ("prefix_margin_delta", "target_margin_delta", "suffix_margin_delta")
        output.update(zip(fields, regions))
        output["region_residual"] = residual
        output["stable"] = all(output["stable_routes"][route] for route in ("A", "T"))
        results.append(output)
    return results


def evaluate(run, existing, output, seed, smoke):
    records, manifest = read_paths(existing, output)
    if not smoke:
        readiness = read_json(output / "smoke-seed-42/run.json")
        if readiness["paths_sha256"] != manifest["paths_sha256"]:
            raise ValueError("The seed 42 GPU smoke used a different prepared panel")
    pairs, ref = downstream.audited_pairs(run, existing)
    device, dtype = verified_runtime(read_json(run / "seed-42/run.json"))
    router = DownstreamModels(run, device=device, dtype=dtype)
    archive = archived_cells(run, existing, seed, router, pairs, ref)
    model = router.load("G4", seed)
    sample = smoke_rows(records)
    if not sample or not any(row["status"] == "eligible" for row in sample):
        raise ValueError("No annotated target permits a change, see the frozen coverage report")
    geometry = layout(records)
    sample_scores, sample_alternate, calibration = calibrate(sample, archive, model, router.eos_id, device, geometry)
    archive_deltas = None
    if smoke:
        rows, scores, alternate = sample, sample_scores, sample_alternate
    else:
        rows = [row for row in records if row["status"] == "eligible"]
        print(f"Seed {seed}: calibrated on {len(sample)} smoke pairs, scoring canonical paths for {len(pairs)} archived pairs", flush=True)
        archive_deltas = baseline_scores(rows, pairs, archive, router, model, device)
        print(f"Seed {seed}: archived A/F verified, scoring interventions on {len(rows)} eligible pairs", flush=True)
        scores = layout_scores(rows, model, router.eos_id, device, width=geometry["width"], batch_size=geometry["batch_size"])
        alternate = layout_scores(rows, model, router.eos_id, device, width=geometry["width"], batch_size=geometry["repeat_batch_size"])
    results = score_rows(rows, scores, alternate, seed, calibration)
    name = f"smoke-seed-{seed}" if smoke else f"seed-{seed}"
    with publish(output / name) as pending:
        write_rows(pending / "scores.jsonl", results)
        write_json(pending / "run.json", {"seed": seed, "smoke": smoke, "paths_sha256": manifest["paths_sha256"],
                   "scorer_source_sha256": manifest["scorer_source_sha256"], "scores_sha256": sha256_file(pending / "scores.jsonl"),
                   "checkpoint": router.provenance("G4", seed), "calibration": calibration,
                   "n_rows": len(rows), "canonical_archive_max_sentence_delta": archive_deltas,
                   "canonical_archive_tolerance": ARCHIVE_TOLERANCE})
    print(f"{name}: {len(rows)} scored pairs, calibration {json.dumps(calibration)}", flush=True)


def summarize(run, existing, output, seeds):
    records, manifest = read_paths(existing, output)
    lookup = index(records)
    pairs, ref = downstream.audited_pairs(run, existing)
    router = DownstreamModels(run)
    full_rows, local_rows = [], []
    run_manifests = {}
    for seed in seeds:
        archived = archived_cells(run, existing, seed, router, pairs, ref)
        for key, row in lookup.items():
            full_rows.append({**{field: row[field] for field in KEY + ("template_family", "good_sha256", "bad_sha256")},
                              "seed": seed, "a_margin": archived["A"][key]["raw_margin"], "f_margin": archived["F"][key]["raw_margin"]})
        root = output / f"seed-{seed}"
        identity = read_json(root / "run.json")
        if (identity["seed"] != seed or identity["paths_sha256"] != manifest["paths_sha256"]
                or identity["scores_sha256"] != sha256_file(root / "scores.jsonl")):
            raise ValueError(f"Seed {seed} results fail the frozen score manifest")
        run_manifests[str(seed)] = identity
        local = read_rows(root / "scores.jsonl")
        if (any(row["seed"] != seed for row in local)
                or set(index(local)) != {key for key, row in lookup.items() if row["status"] == "eligible"}):
            raise ValueError(f"Seed {seed} local scores do not cover the frozen eligible panel")
        local_rows.extend(local)
    report = local_intervention_summary.summarize(full_rows, local_rows)
    report["run_manifests"] = run_manifests
    name = "report-" + "-".join(map(str, seeds))
    with publish(output / name) as pending:
        write_json(pending / "summary.json", report)
        write_json(pending / "coverage.json", coverage_report(records))
        bridge = []
        for label, scope in (*report["by_seed"].items(), ("all", report["aggregate"])):
            for row in scope["bridge"]:
                bridge.append({"seed": label, **{key: value for key, value in row.items() if key != "transition_counts"}})
        downstream.write_csv(pending / "bridge.csv", bridge)
    print(f"Verified summary: {output / name / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "run", "summary"))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path, default=Path("runs/pilot/downstream"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=[42])
    args = parser.parse_args()
    if args.action == "prepare":
        if args.targets is None:
            parser.error("prepare requires --targets")
        prepare(args.run, args.existing, args.targets, args.output)
    elif args.action == "summary":
        summarize(args.run, args.existing, args.output, args.seed)
    else:
        for seed in args.seed:
            evaluate(args.run, args.existing, args.output, seed, smoke=args.action == "smoke")


if __name__ == "__main__":
    main()
