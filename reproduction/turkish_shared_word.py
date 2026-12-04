"""Decompose archived Turkish target and matched shared-word score changes."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import quantiles


SEEDS = (42, 43, 44)
SIDES = ("good", "bad")
ROUTES = ("T", "P")
KEY = ("dataset", "lang", "phenomenon", "id")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def keyed_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    indexed = {tuple(row[field] for field in KEY): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate pair keys in {path}")
    return indexed


def observations(root):
    path_dir = root / "paths"
    manifest = read_json(path_dir / "manifest.json")
    paths_file = path_dir / "paths.jsonl"
    path_hash = digest(paths_file)
    plan = root / "scoring-plan/manifest.json"
    plan_hash = digest(plan)
    if manifest["panel"] != ["multiblimp", "tur_Latn"] or manifest["outputs"]["paths.jsonl"] != path_hash:
        raise ValueError("Turkish path archive does not match its manifest")
    if read_json(plan)["paths_sha256"] != path_hash:
        raise ValueError("Scoring plan refers to a different path archive")
    paths = {key: row for key, row in keyed_rows(paths_file).items() if row["status"] == "eligible"}
    for seed in SEEDS:
        seed_root = root / f"seed-{seed}"
        score_file = seed_root / "scores.jsonl"
        run = read_json(seed_root / "run.json")
        scores = keyed_rows(score_file)
        if (run["seed"] != seed or run["paths_sha256"] != path_hash or run["scoring_plan_sha256"] != plan_hash
                or run["outputs"]["scores.jsonl"] != digest(score_file) or scores.keys() != paths.keys()
                or run["rows"] != len(scores)):
            raise ValueError(f"Original score and path manifests disagree for seed {seed}")
        for key, path in paths.items():
            score = scores[key]
            if (score["seed"] != seed or any(path[f"{side}_sha256"] != score[f"{side}_sha256"] for side in SIDES)
                    or ("control" in path) != ("p_margin" in score)):
                raise ValueError(f"Score metadata differ for {key} seed {seed}")
            if "control" not in path:
                continue
            counts = {side: {r: len(path["paths"][side][r]["ids"]) for r in ("A", *ROUTES)} for side in SIDES}
            matched_counts = all(counts[s][r] == counts[s]["A"] for s in SIDES for r in ROUTES)
            sent = {}
            for side in SIDES:
                sent[side] = {}
                for route in ("A", *ROUTES):
                    variant = score["sentences"][side][route]
                    if len(variant["token_logps"]) != counts[side][route]:
                        raise ValueError(f"Score and token-path lengths disagree for {key} {side} {route}")
                    sent[side][route] = variant["logp"]
            row = {**dict(zip(KEY, key)), "seed": seed, "good_sha256": path["good_sha256"],
                   "matched_counts": matched_counts, "a_margin": score["a_margin"],
                   "alternate_a_margin": score["alternate_margins"]["A"]}
            for side in SIDES:
                row.update({f"{side}_{route.lower()}_tokens": count for route, count in counts[side].items()})
            for route in ("A", *ROUTES):
                margin = sent["good"][route] - sent["bad"][route]
                if not math.isfinite(margin) or not math.isclose(margin, score[f"{route.lower()}_margin"],
                                                                 rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"Sentence scores do not recover margin for {key} {route}")
            for route in ROUTES:
                good, bad = (sent[side][route] - sent[side]["A"] for side in SIDES)
                shift = abs(good) + abs(bad)
                delta = good - bad
                values = {"delta_good": good, "delta_bad": bad, "same_direction": good * bad > 0,
                          "sentence_movement": shift, "margin_movement": abs(delta),
                          "both_zero": shift == 0, "one_zero": (good == 0) != (bad == 0),
                          "cancellation": 1 - abs(delta) / shift if shift else None,
                          "margin": score[f"{route.lower()}_margin"],
                          "alternate_margin_movement": abs(score["alternate_margins"][route] -
                                                           score["alternate_margins"]["A"])}
                row.update({f"{route.lower()}_{name}": value for name, value in values.items()})
                row[f"alternate_{route.lower()}_margin"] = score["alternate_margins"][route]
            yield row


MEASURES = ("same_direction", "sentence_movement", "margin_movement", "cancellation",
            "both_zero", "one_zero", "alternate_margin_movement")


def estimates(rows, *, repeats, rng):
    specs = {f"{r.lower()}_{m}": (f"{r.lower()}_{m}",) for r in ROUTES for m in MEASURES}
    specs.update({f"p_minus_t_{m}": (f"p_{m}", f"t_{m}") for m in MEASURES})
    names = list(specs)
    n_fields = len(names)
    clusters = defaultdict(lambda: [0.0] * (n_fields * 2))
    for row in rows:
        vector = clusters[row["good_sha256"]]
        for i, fields in enumerate(specs.values()):
            values = [row[field] for field in fields]
            if None in values:
                continue
            vector[i] += values[0] if len(values) == 1 else values[0] - values[1]
            vector[i + n_fields] += 1
    ordered = [clusters[key] for key in sorted(clusters)]

    def totals(vectors):
        return [sum(column) for column in zip(*vectors)] if vectors else [0.0] * (n_fields * 2)

    sums = totals(ordered)
    result = {name: {"estimate": sums[i] / sums[i+n_fields] if sums[i+n_fields] else None,
                     "n": int(sums[i+n_fields])} for i, name in enumerate(names)}
    if repeats:
        draws = [[] for name in names]
        for _ in range(repeats):
            values = totals(rng.choices(ordered, k=len(ordered)))
            for i, series in enumerate(draws):
                denominator = values[i + n_fields]
                if denominator:
                    series.append(values[i] / denominator)
        for i, series in enumerate(draws):
            bounds = quantiles(series, n=40, method="inclusive") if len(series) > 1 else None
            result[names[i]]["ci95"] = [bounds[0], bounds[-1]] if bounds and sum(r[i+n_fields] > 0 for r in ordered) > 1 else None
    return result


def flips(rows, prefix=""):
    baseline_correct = [row for row in rows if row[f"{prefix}a_margin"] > 0]
    return {"baseline_correct": len(baseline_correct),
            **{f"{r.lower()}_strict_flips": sum(row[f"{prefix}{r.lower()}_margin"] < 0 for row in baseline_correct)
               for r in ROUTES}}


def summary(rows, *, repeats, rng):
    return {"observations": len(rows), "items": len({row["id"] for row in rows}),
            "accepted_sentence_clusters": len({row["good_sha256"] for row in rows}),
            "primary_flips": flips(rows), "alternate_flips": flips(rows, "alternate_"),
            "metrics": estimates(rows, repeats=repeats, rng=rng)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(observations(args.archive))
    subsets = {"both_routes_preserve_each_sentence_count": [row for row in rows if row["matched_counts"]],
               "all_matched": rows}
    sizes = (577, 1453)
    counts = ((45, 4), (200, 18))
    for sample, size, (t, p) in zip(subsets.values(), sizes, counts, strict=True):
        if flips(sample) != {"baseline_correct": size, "t_strict_flips": t, "p_strict_flips": p}:
            raise ValueError("Archived strict-flip counts differ from the experiment checklist")
    repetitions, random_seed = 4000, 6721
    rng = random.Random(random_seed)
    report = {"bootstrap": {"replicates": repetitions, "seed": random_seed, "cluster": "good_sha256",
                            "interval": "percentile 95%", "applied_to": "pooled estimates"},
              "note": "Same direction requires both deltas nonzero. Cancellation is undefined when both deltas are zero. Paired contrast uses observations defined for both routes.",
              "subsets": {}}
    for name, subset in subsets.items():
        report["subsets"][name] = {}
        for population, sample in (("all", subset), ("primary_baseline_correct", [r for r in subset if r["a_margin"] > 0])):
            scopes = {str(seed): summary([row for row in sample if row["seed"] == seed], repeats=0, rng=rng)
                      for seed in SEEDS}
            scopes["pooled"] = summary(sample, repeats=repetitions, rng=rng)
            report["subsets"][name][population] = scopes
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
