"""Summarize the archived crossover and the new local scoring interventions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean


PAIR_FIELDS = ("dataset", "lang", "phenomenon", "id")
HASH_FIELDS = ("good_sha256", "bad_sha256")
REGION_FIELDS = ("prefix_margin_delta", "target_margin_delta", "suffix_margin_delta")
PATHS = ("A", "T", "O", "F")


def _number(value, field):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {field}: {value!r}")
    return number


def _is_stable(value):
    if value in (True, 1, "1", "true", "True"):
        return True
    if value in (False, 0, "0", "false", "False"):
        return False
    raise ValueError(f"Invalid stable flag: {value!r}")


def _index(rows, paths, *, local=False):
    by_seed = defaultdict(dict)
    templates = {}
    hashes = {}
    for row in rows:
        pair = tuple(str(row[field]) for field in PAIR_FIELDS)
        seed = int(row["seed"])
        if pair in by_seed[seed]:
            raise ValueError(f"Duplicate seed/pair: {seed}, {pair}")
        margins = {path: _number(row[f"{path.lower()}_margin"], f"{path} margin") for path in paths}
        template = str(row.get("template_family") or row["phenomenon"])
        if templates.setdefault(pair, template) != template:
            raise ValueError(f"Template family differs across seeds for {pair}")
        fields = hashes.setdefault(pair, {})
        for field in HASH_FIELDS:
            digest = row.get(field)
            if digest and fields.setdefault(field, digest) != digest:
                raise ValueError(f"Text hash differs across seeds for {pair}: {field}")
        record = {**margins, "template": template, "stable": _is_stable(row.get("stable", True))}
        if local:
            p_margin = row.get("p_margin")
            if p_margin not in (None, ""):
                record["P"] = _number(p_margin, "P margin")
            routes = tuple(path for path in (*PATHS, "P") if path in record)
            flags = row.get("stable_routes")
            if flags is not None:
                if set(flags) != set(routes):
                    raise ValueError(f"Incomplete stability routes for {pair}")
                record["stable_routes"] = {path: _is_stable(flags[path]) for path in routes}
                if record["stable"] != (record["stable_routes"]["A"] and record["stable_routes"]["T"]):
                    raise ValueError(f"Combined stability flag disagrees with A/T stability for {pair}")
            alternate = row.get("alternate_margins")
            if alternate is not None:
                if set(alternate) != set(routes):
                    raise ValueError(f"Incomplete alternate batch margins for {pair}")
                record["alternate"] = {path: _number(alternate[path], f"alternate {path}") for path in routes}
            for field in REGION_FIELDS:
                if row.get(field) not in (None, ""):
                    record[field] = _number(row[field], field)
        by_seed[seed][pair] = record
    return by_seed, hashes


def _aligned(full_rows, local_rows):
    archived, archived_hashes = _index(full_rows, ("A", "F"))
    local, local_hashes = _index(local_rows, PATHS, local=True)
    if not archived:
        raise ValueError("The archived full panel is empty")
    if local and archived.keys() != local.keys():
        raise ValueError("Archived and local results have different seed sets")
    first_seed = min(archived)
    full_keys = archived[first_seed].keys()
    local_keys = local.get(first_seed, {}).keys()
    for seed, panel in archived.items():
        if panel.keys() != full_keys:
            raise ValueError(f"Unexpected archived panel keys at seed {seed}")
        if local.get(seed, {}).keys() != local_keys:
            raise ValueError(f"Unexpected local eligible keys at seed {seed}")
    if not local_keys <= full_keys:
        raise ValueError("Local eligible pairs must belong to the archived panel")
    for pair in local_keys:
        old, new = archived_hashes[pair], local_hashes[pair]
        if any(old[field] != new[field] for field in old.keys() & new.keys()):
            raise ValueError(f"Archived and local text hashes differ for {pair}")
    return archived, local


def _rate(events, total):
    return events / total if total else None


def _sign(margin):
    return "correct" if margin > 0 else "wrong" if margin < 0 else "tie"


def _transition_table(rows, after):
    labels = ("correct", "wrong", "tie")
    transitions = {before: dict.fromkeys(labels, 0) for before in labels}
    for row in rows:
        transitions[_sign(row["A"])][_sign(row[after])] += 1
    correct_before = sum(transitions["correct"].values())
    correct_after = sum(transitions[before]["correct"] for before in labels)
    strict_flip = transitions["correct"]["wrong"]
    net_correct = correct_after - correct_before
    return {
        "pairs": len(rows),
        "baseline_correct": correct_before,
        "correct": correct_after,
        "ties": sum(transitions[before]["tie"] for before in labels),
        "accuracy": _rate(correct_after, len(rows)),
        "strict_correct_to_wrong": strict_flip,
        "strict_wrong_to_correct": transitions["wrong"]["correct"],
        "strict_flip_rate": _rate(strict_flip, correct_before),
        "net_correct": net_correct,
        "net_accuracy_change_pp": 100 * net_correct / len(rows) if rows else None,
        "transition_counts": transitions,
    }


def _intersections(rows, first, second):
    baseline = [row for row in rows if row["A"] > 0]
    a_only = sum(row[first] < 0 <= row[second] for row in baseline)
    b_only = sum(row[second] < 0 <= row[first] for row in baseline)
    both = sum(row[first] < 0 and row[second] < 0 for row in baseline)
    return {
        "baseline_correct": len(baseline),
        "both": both,
        f"{first.lower()}_only": a_only,
        f"{second.lower()}_only": b_only,
        "neither": len(baseline) - both - a_only - b_only,
        f"{first.lower()}_wrong_{second.lower()}_correct":
            sum(row[first] < 0 < row[second] for row in baseline),
        f"{first.lower()}_wrong_{second.lower()}_tie":
            sum(row[first] < 0 == row[second] for row in baseline),
    }


def _quantile(sorted_values, fraction):
    position = fraction * (len(sorted_values) - 1)
    left = int(position)
    right = math.ceil(position)
    return sorted_values[left] + (position - left) * (sorted_values[right] - sorted_values[left])


def _distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "min": None, "q25": None, "median": None,
                "q75": None, "max": None}
    return {"n": len(values), "mean": mean(values), "min": values[0],
            "q25": _quantile(values, 0.25), "median": _quantile(values, 0.5),
            "q75": _quantile(values, 0.75), "max": values[-1]}


def _cluster_rates(counts):
    baseline, t, o, f, matched, matched_t, matched_p, stable, stable_t = counts
    return {
        "t_strict_flip_rate": _rate(t, baseline),
        "o_strict_flip_rate": _rate(o, baseline),
        "f_strict_flip_rate": _rate(f, baseline),
        "matched_t_strict_flip_rate": _rate(matched_t, matched),
        "matched_p_strict_flip_rate": _rate(matched_p, matched),
        "matched_t_minus_p_strict_flip_rate": _rate(matched_t - matched_p, matched),
        "stable_t_strict_flip_rate": _rate(stable_t, stable),
    }


def _cluster_intervals(rows, reps, random_seed):
    clusters = {row["template"]: [0] * 9 for row in rows}
    for row in rows:
        if row["A"] <= 0:
            continue
        t_flip, o_flip, f_flip = (row[path] < 0 for path in ("T", "O", "F"))
        p_matched = "P" in row
        stable = row["stable"]
        increment = (1, t_flip, o_flip, f_flip, p_matched, p_matched and t_flip,
                     p_matched and row["P"] < 0, stable, stable and t_flip)
        counts = clusters[row["template"]]
        for index, count in enumerate(increment):
            counts[index] += count
    cluster_counts = [clusters[name] for name in sorted(clusters)]
    totals = [sum(counts) for counts in zip(*cluster_counts)] if clusters else [0] * 9
    point_estimates = _cluster_rates(totals)
    draws = {key: [] for key in point_estimates}
    cluster_support = dict.fromkeys(point_estimates, 0)
    for counts in cluster_counts:
        for key, rate in _cluster_rates(counts).items():
            cluster_support[key] += rate is not None
    rng = random.Random(random_seed)
    if clusters:
        for _ in range(reps):
            samples = rng.choices(cluster_counts, k=len(cluster_counts))
            rates = _cluster_rates([sum(counts) for counts in zip(*samples)])
            for key, rate in rates.items():
                if rate is not None:
                    draws[key].append(rate)
    intervals = {}
    for key, values in draws.items():
        values.sort()
        # A single cluster cannot identify between-template uncertainty.
        bounds = None
        if values and cluster_support[key] > 1:
            bounds = [_quantile(values, 0.025), _quantile(values, 0.975)]
        intervals[key] = {
            "estimate": point_estimates[key], "interval_95": bounds,
            "supporting_templates": cluster_support[key], "valid_bootstrap_draws": len(values),
            "degenerate_interval": bounds is not None and bounds[0] == bounds[1],
        }
    return {"n_templates": len(clusters), "replicates": reps, "rates": intervals}


def _bridge(archived, archive_eligible, rows, matched, population_size):
    bridge = []
    populations = [
        ("local_eligible", rows, PATHS),
        ("p_matched", matched, ("A", "T", "P")),
    ]
    if archived:
        populations[:0] = [
            ("archived_full_panel", archived, ("A", "F")),
            ("archived_on_local_eligible", archive_eligible, ("A", "F")),
        ]
    for population, data, paths in populations:
        for path in paths:
            bridge.append({"population": population, "path": path,
                           "fraction_of_archived_panel": _rate(len(data), population_size),
                           **_transition_table(data, path)})
    return bridge


def _stable_on(rows, *paths):
    return [row for row in rows if all(row.get("stable_routes", {}).get(path, row["stable"]) for path in paths)]


def _report(archived, archive_eligible, rows, reps, random_seed, *, population_size=None):
    matched = [row for row in rows if "P" in row]
    comparisons = {path: _transition_table(rows, path) for path in ("T", "O", "F")}
    matched_t = _transition_table(matched, "T")
    matched_p = _transition_table(matched, "P")
    regions = {field: _distribution(row[field] for row in rows if field in row)
               for field in REGION_FIELDS}
    regions["sum_residual"] = _distribution(
        sum(row[field] for field in REGION_FIELDS) - (row["T"] - row["A"])
        for row in rows if all(field in row for field in REGION_FIELDS)
    )
    return {
        "bridge": _bridge(archived, archive_eligible, rows, matched,
                          len(archived) if population_size is None else population_size),
        "transitions": comparisons,
        "strict_flip_intersections": {"t_and_f": _intersections(rows, "T", "F"),
                                     "t_and_o": _intersections(rows, "T", "O")},
        "matched_t_vs_p": {
            "pairs": len(matched), "coverage_of_eligible": _rate(len(matched), len(rows)),
            "t": matched_t, "p": matched_p,
            "paired_strict_flip_rate_difference": _rate(
                matched_t["strict_correct_to_wrong"] - matched_p["strict_correct_to_wrong"],
                matched_t["baseline_correct"],
            ),
            "strict_flip_intersection": _intersections(matched, "T", "P"),
            "stable_only": _intersections(_stable_on(matched, "A", "T", "P"), "T", "P"),
            "t_minus_p_margin": _distribution(row["T"] - row["P"] for row in matched),
        },
        "stable_only": {path: _transition_table(_stable_on(rows, "A", path), path) for path in ("T", "O", "F")},
        "stable_t_and_f": _intersections(_stable_on(rows, "A", "T", "F"), "T", "F"),
        "alternate_batch": {path: _transition_table([row["alternate"] for row in rows if "alternate" in row], path)
                            for path in ("T", "O", "F")},
        "margin_delta": {path: _distribution(row[path] - row["A"] for row in rows)
                         for path in ("T", "O", "F")},
        "interaction_margin": _distribution(row["F"] - row["T"] - row["O"] + row["A"] for row in rows),
        "regions": regions,
        "clustered_intervals": _cluster_intervals(rows, reps, random_seed),
    }


def _archive_parity(archived, local):
    return {path: {
        "same_correctness": sum((row[path] > 0) == (archived[key][path] > 0) for key, row in local.items()),
        "same_sign": sum(_sign(row[path]) == _sign(archived[key][path]) for key, row in local.items()),
        "margin_delta": _distribution(row[path] - archived[key][path] for key, row in local.items()),
    } for path in ("A", "F")}


def summarize_eligible(rows, seeds, *, population_size, bootstrap_reps=2000, random_seed=6721):
    """Report local scores when the alternate full panel has no archived reference."""
    if population_size < 1 or bootstrap_reps < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected a positive panel size, bootstrap budget and unique seeds")
    indexed, _ = _index(rows, PATHS, local=True)
    expected = indexed.get(seeds[0], {}).keys()
    if indexed and (set(indexed) != set(seeds) or any(panel.keys() != expected for panel in indexed.values())):
        raise ValueError("Local score keys differ between seeds")
    by_seed = {seed: _report([], [], list(indexed.get(seed, {}).values()), bootstrap_reps, random_seed,
                             population_size=population_size) for seed in seeds}
    return {"seeds": list(seeds), "population_size": population_size,
            "by_seed": by_seed, "aggregate": _report([], [], [row for seed in seeds for row in indexed.get(seed, {}).values()],
                                                      bootstrap_reps, random_seed, population_size=population_size * len(seeds))}


def summarize(full_rows, local_rows, *, bootstrap_reps=2000, random_seed=6721):
    """Report raw-margin interventions on an aligned archived and eligible panel.

    Both inputs are streams of mappings keyed by dataset, lang, phenomenon, id and
    seed. The archive requires a_margin and f_margin. Local rows also require
    t_margin and o_margin and may supply p_margin, template_family, stable, both
    sentence hashes, and the three individual T−A margin deltas in REGION_FIELDS.
    The aggregate is pooled over seed/item observations. Resampling clusters keep
    every item and seed of the selected template together.
    """
    if bootstrap_reps < 1:
        raise ValueError("Bootstrap replicates must be positive")
    archive, local = _aligned(full_rows, local_rows)
    seeds = sorted(archive)
    by_seed = {}
    by_phenomenon = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        saved = archive[seed]
        eligible = local.get(seed, {})
        report = _report(list(saved.values()), [saved[key] for key in eligible], list(eligible.values()),
                         bootstrap_reps, random_seed)
        report["archive_parity_on_eligible"] = _archive_parity(saved, eligible)
        by_seed[seed] = report
        for key in saved:
            panels = by_phenomenon[key[:3]]
            panels["full"].append(saved[key])
            if key in eligible:
                panels["local"].append(eligible[key])
    aggregate = _report([row for seed in seeds for row in archive[seed].values()],
                        [archive[seed][key] for seed in seeds for key in local.get(seed, {})],
                        [row for seed in seeds for row in local.get(seed, {}).values()],
                        bootstrap_reps, random_seed)
    strict_by_seed = [{key for key, row in local.get(seed, {}).items() if row["A"] > 0 > row["T"]}
                      for seed in seeds]
    stable_by_seed = [{key for key, row in local.get(seed, {}).items() if row["A"] > 0 > row["T"] and row["stable"]}
                      for seed in seeds]
    return {
        "seeds": seeds,
        "method": {"aggregate_unit": "seed/item observation", "cluster_unit": "template family",
                   "bootstrap_rng_seed": random_seed,
                   "interval": "95% cluster percentile; a degenerate interval describes resampling only",
                   "rates": "fractions, except fields suffixed _pp"},
        "aggregate": aggregate,
        "target_strict_flip_ids": {
            "any_seed": [list(key) for key in sorted(set.union(*strict_by_seed))],
            "all_seeds": [list(key) for key in sorted(set.intersection(*strict_by_seed))],
            "stable_any_seed": [list(key) for key in sorted(set.union(*stable_by_seed))],
            "stable_all_seeds": [list(key) for key in sorted(set.intersection(*stable_by_seed))],
        },
        "by_seed": by_seed,
        "by_phenomenon": [
            {**dict(zip(PAIR_FIELDS[:3], key)), "archived_pairs": len(panels["full"]),
             "local_eligible_fraction": _rate(len(panels["local"]), len(panels["full"])),
             "t_vs_a": _transition_table(panels["local"], "T")}
            for key, panels in sorted(by_phenomenon.items())
        ],
        "seed_rate_ranges": {
            path: _distribution(rate for report in by_seed.values()
                                if (rate := report["transitions"][path]["strict_flip_rate"]) is not None)
            for path in ("T", "O", "F")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_csv", type=Path)
    parser.add_argument("local_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=6721)
    args = parser.parse_args()
    with (args.archived_csv.open(encoding="utf-8", newline="") as archived_file,
          args.local_csv.open(encoding="utf-8", newline="") as local_file):
        report = summarize(csv.DictReader(archived_file), csv.DictReader(local_file),
                           bootstrap_reps=args.bootstrap_reps, random_seed=args.random_seed)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                encoding="utf-8")


if __name__ == "__main__":
    main()
