"""Freeze, predict and evaluate strict target-only flips on new English families."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
from pathlib import Path

from tgat_phase1 import downstream, downstream_data
from tgat_phase1.data import canonical_text, read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import verified_runtime
from tgat_phase1.rescoring import load_segmenters

from . import external_prediction_model as predictors
from .downstream_local_intervention import BASE_COMMIT, publish, read_paths, read_rows, write_json, write_rows
from .local_intervention_paths import SIDES, local_paths, validate_span, whole_paths
from .local_target_annotations import TOKEN, replacement
from .local_token_scores import score_fixed_sequences


DATASET = "external-authored-en"
LANGUAGE = "eng_Latn"
SEED = 42
WIDTH = 32
BATCH_SIZE = 16
REPEAT_BATCH_SIZE = 1
NEAR_ZERO = 1e-6
PREFIX_TOLERANCE = 1e-5
FUNCTION_WORDS = frozenset("""
  a an the all any no not nor neither either every each some both few many much more most less such so too just only
  i you it he she we they me him her us them my your his its our their myself yourself herself himself themselves
  and but or if whether than as that this these those which what who whom whose where when why how
  do does did is am are was were be been being have has had having will would shall should can could may might must
  above across after against along among around at before behind below beside between by during for from in into
  near of off on onto out over past since through to toward under until upon with within without
""".split())


def sources():
    names = ("external_prediction.py", "external_prediction_model.py", "external_templates_a.py", "external_templates_b.py",
             "local_intervention_paths.py", "local_target_annotations.py", "local_token_scores.py")
    root = Path(__file__).parent
    return {name: sha256_file(root / name) for name in names}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(canonical_text(text).casefold().split())


def template_shape(text):
    shape = []
    for match in TOKEN.finditer(text.casefold()):
        token = match.group()
        shape.append("_" if match.lastgroup == "word" and token not in FUNCTION_WORDS else token)
    return tuple(shape)


def signatures(pair):
    sentences = tuple(normalized(pair[side]) for side in SIDES)
    return sentences, tuple(sorted(sentences)), tuple(sorted(template_shape(text) for text in sentences))


def annotated_candidates(old_pairs):
    from . import external_templates_a, external_templates_b

    old_sentences, old_keys, old_shapes = set(), set(), set()
    for pair in old_pairs:
        if pair["lang"] == LANGUAGE:
            sentences, key, shape = signatures(pair)
            old_sentences.update(sentences)
            old_keys.add(key)
            old_shapes.add(shape)
    items = [*external_templates_a.pairs(), *external_templates_b.pairs()]
    seen_sentences, seen_keys, shape_families = set(), set(), {}
    for candidate in sorted(items, key=lambda row: (row["family"], row["template"], row["good"], row["bad"])):
        family, template = candidate["family"], candidate["template"]
        sentences, key, shape = signatures(candidate)
        for side in SIDES:
            if canonical_text(candidate[side]) != candidate[side]:
                raise ValueError(f"Template emits noncanonical text in {family}/{template}")
        reason, sites = replacement(candidate["good"], candidate["bad"], "external")
        if reason or any(site["target_word"] != candidate[f"{side}_target"] for side, site in zip(SIDES, sites or ())):
            raise ValueError(f"Invalid external singleton target for {family}/{template}: {reason}, {candidate}")
        exclusion = None
        if key in old_keys:
            exclusion = "old_exact_or_reversed_pair"
        elif any(text in old_sentences for text in sentences):
            exclusion = "old_exact_sentence"
        elif shape in old_shapes:
            exclusion = "old_lexically_delexicalized_template"
        elif key in seen_keys or any(text in seen_sentences for text in sentences):
            exclusion = "internal_exact_pair_or_sentence"
        elif shape in shape_families and shape_families[shape] != family:
            exclusion = "internal_cross_family_template"
        else:
            seen_keys.add(key)
            seen_sentences.update(sentences)
            shape_families[shape] = family
        identity = digest("\n".join((family, template, *sentences)))[:20]
        yield {**candidate, "dataset": DATASET, "lang": LANGUAGE, "phenomenon": family,
               "id": f"{family}:{template}:{identity}", "template_family": family,
               "good_sha256": digest(candidate["good"]), "bad_sha256": digest(candidate["bad"]),
               "sites": dict(zip(SIDES, sites, strict=True)), "exclusion": exclusion}


def boundary_offsets(ids, pieces):
    return list(accumulate(len(pieces[token]) for token in ids))


def input_features(row, pieces):
    """Calculate all non-score features from complete encodings and the frozen annotation."""
    sizes = []
    changes = []
    features = {}
    for side in SIDES:
        native, full = (row["paths"][side][route] for route in ("A", "F"))
        a_bound, f_bound = (boundary_offsets(path["ids"], pieces) for path in (native, full))
        size = a_bound[-1]
        if f_bound[-1] != size:
            raise ValueError("Feature paths must encode the same bytes")
        sizes.append(size)
        boundaries = set(a_bound) ^ set(f_bound)
        start, end = row["sites"][side]["splice_span"]
        a_start, a_end = native["target"]
        f_start, f_end = full["target"]
        changes.append(native["ids"][a_start:a_end] != full["ids"][f_start:f_end])
        features.update({f"whole_boundary_changes_{side}": len(boundaries),
                         f"g3_target_tokens_{side}": a_end - a_start,
                         f"target_token_delta_{side}": (f_end - f_start) - (a_end - a_start),
                         f"target_boundary_changes_{side}": sum(start < offset < end for offset in boundaries),
                         f"bytes_after_target_{side}": size - end})
    features.update(mean_bytes=sum(sizes) / 2, byte_length_difference=abs(sizes[0] - sizes[1]),
                    only_bad_changes=int(changes == [False, True]))
    return features


def prepare_row(pair, router, pieces):
    if pair["exclusion"]:
        return {**pair, "status": pair["exclusion"]}
    paths = {}
    for side in SIDES:
        text = pair[side]
        span = validate_span(text, pair["sites"][side])
        paths[side] = local_paths(text, whole_paths(text, LANGUAGE, router, pieces), span, pieces)
    if any(variant is None for variant in paths.values()):
        return {**pair, "status": "crosses_boundary"}
    if all(paths[side]["A"]["ids"] == paths[side]["T"]["ids"] for side in SIDES):
        return {**pair, "status": "no_op"}
    if any(len(paths[side][route]["ids"]) >= WIDTH for side in SIDES for route in ("A", "T")):
        return {**pair, "status": "above_fixed_width"}
    features = input_features({**pair, "paths": paths}, pieces)
    return {**pair, "status": "eligible", "features": features,
            "paths": {side: {route: paths[side][route] for route in ("A", "T")} for side in SIDES}}


def discovery_features(existing, output, pieces):
    records, _ = read_paths(existing, output)
    return [{"id": row["id"], "template_family": row["template_family"], "features": input_features(row, pieces),
             **{f"{side}_sha256": row[f"{side}_sha256"] for side in SIDES}}
            for row in records if row["status"] == "eligible"]


def protocol():
    return {"base_commit": BASE_COMMIT, "checkpoint_group": "G4", "seed": SEED, "conditions": ["A", "T"],
            "split": "Seed-42 frozen BLiMP for development with leave-one-template-family-out diagnostics; independently authored external families for the held-out test",
            "test_construction": "Synthetic English templates authored by two assistants without model scores; independence is defined at the item and construction-template level",
            "model": "Standardized L2 logistic likelihood with half-positive and half-negative intercept pseudo-observations",
            "l2": predictors.RIDGE, "phenomenon_prior_weight": predictors.PRIOR_WEIGHT,
            "conditional_models": predictors.CONDITIONAL, "joint_text_only_models": predictors.JOINT,
            "primary_increment": "margin_target_minus_margin", "metric": "average precision with equal-score grouping",
            "label": "A margin > 0 and T margin < 0", "conditional_population": "eligible and strict A-correct",
            "text_only_joint_population": "all eligible before any margin filtering", "ties": "not strict flips",
            "threshold": predictors.ALERT_THRESHOLD, "bootstrap_reps": predictors.REPLICATES,
            "bootstrap_rng_seed": predictors.RNG_SEED, "bootstrap_cluster": "external construction family",
            "geometry": {"width": WIDTH, "batch_size": BATCH_SIZE, "alternate_batch_size": REPEAT_BATCH_SIZE,
                         "stability_floor": NEAR_ZERO},
            "dedup": "Case-folded normalized sentences, unordered exact pair, and unordered closed-class token skeleton with open-class words masked; human-readable construction review before scoring"}


def prepare(run, existing, output, root):
    pairs = downstream_data.load_pairs(existing / "data")
    router = DownstreamModels(run)
    pieces = load_segmenters(run)[LANGUAGE].pieces
    candidates = [prepare_row(pair, router, pieces) for pair in annotated_candidates(pairs)]
    if not candidates or len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError("No external candidates or nonunique candidate IDs")
    categories = defaultdict(Counter)
    for row in candidates:
        categories[row["family"]][row["status"]] += 1
    counts = {"total": len(candidates), "by_family": categories, "status": Counter(row["status"] for row in candidates)}
    with publish(root / "frozen") as pending:
        write_rows(pending / "pairs.jsonl", candidates)
        write_rows(pending / "development-features.jsonl", discovery_features(existing, output, pieces))
        write_json(pending / "coverage.json", counts)
        write_json(pending / "protocol.json", {**protocol(), "source_sha256": sources(),
                   "reference_data_manifest_sha256": sha256_file(existing / "data/manifest.json"),
                   "checkpoint": router.provenance("G4", SEED), "outputs": {
                       name: sha256_file(pending / name) for name in ("pairs.jsonl", "development-features.jsonl", "coverage.json")}})
    print(f"Frozen external text and tokenization: {counts['status']}; {len(categories)} authored families", flush=True)


def load_frozen(existing, root):
    frozen = root / "frozen"
    manifest = read_json(frozen / "protocol.json")
    if (manifest["source_sha256"] != sources()
            or manifest["reference_data_manifest_sha256"] != sha256_file(existing / "data/manifest.json")
            or any(sha256_file(frozen / name) != sha for name, sha in manifest["outputs"].items())):
        raise ValueError("Frozen protocol or external input hashes changed")
    eligible = [row for row in read_rows(frozen / "pairs.jsonl") if row["status"] == "eligible"]
    if not eligible:
        raise ValueError("No score-blind, tokenizer-eligible external pairs")
    return eligible, manifest


def aligned_rows(rows, path):
    actual = read_rows(path)
    fields = ("id", "good_sha256", "bad_sha256")
    expected_keys = [tuple(row[field] for field in fields) for row in rows]
    actual_keys = [tuple(row[field] for field in fields) for row in actual]
    if actual_keys != expected_keys:
        raise ValueError(f"Missing, reordered or mismatched external identities in {path}")
    return actual


def score_route(run, rows, route, manifest):
    device, dtype = verified_runtime(read_json(run / "seed-42/run.json"))
    router = DownstreamModels(run, device=device, dtype=dtype)
    if router.provenance("G4", SEED) != manifest["checkpoint"]:
        raise ValueError("External scoring checkpoint differs from the frozen checkpoint")
    model = router.load("G4", SEED)
    ids = [row["paths"][side][route]["ids"] for row in rows for side in SIDES]
    print(f"External {route}: scoring {len(rows)} pairs in two fixed layouts", flush=True)
    primary = score_fixed_sequences(model, ids, router.eos_id, device, width=WIDTH, batch_size=BATCH_SIZE)
    alternate = score_fixed_sequences(model, ids, router.eos_id, device, width=WIDTH, batch_size=REPEAT_BATCH_SIZE)
    scored = []
    for i, row in enumerate(rows):
        good, bad = primary[2 * i:2 * i + 2]
        alt_good, alt_bad = alternate[2 * i:2 * i + 2]
        scored.append({**{field: row[field] for field in ("id", "good_sha256", "bad_sha256")},
                       "margin": good.total - bad.total, "alternate_margin": alt_good.total - alt_bad.total,
                       "sentences": {side: {"logp": score.total, "token_logps": score.logps}
                                     for side, score in zip(SIDES, (good, bad), strict=True)}})
    return scored


def baseline(run, existing, root):
    rows, manifest = load_frozen(existing, root)
    if (root / "baseline").exists():
        raise ValueError("Baseline is already published")
    scores = score_route(run, rows, "A", manifest)
    with publish(root / "baseline") as pending:
        write_rows(pending / "a.jsonl", scores)
        write_json(pending / "manifest.json", {"protocol_sha256": sha256_file(root / "frozen/protocol.json"),
                   "a_sha256": sha256_file(pending / "a.jsonl")})


def read_baseline(root, rows):
    identity = read_json(root / "baseline/manifest.json")
    path = root / "baseline/a.jsonl"
    if (identity["protocol_sha256"] != sha256_file(root / "frozen/protocol.json")
            or identity["a_sha256"] != sha256_file(path)):
        raise ValueError("External baseline differs from its manifest")
    return aligned_rows(rows, path)


def development(output, root):
    features = {row["id"]: row for row in read_rows(root / "frozen/development-features.jsonl")}
    archived = output / f"seed-{SEED}"
    manifest = read_json(archived / "run.json")
    score_path = archived / "scores.jsonl"
    if (manifest["seed"] != SEED or manifest["scores_sha256"] != sha256_file(score_path)
            or manifest["paths_sha256"] != sha256_file(output / "paths/paths.jsonl")):
        raise ValueError("Development margins differ from their frozen score manifest")
    matches = []
    seen_ids = set()
    for score in read_rows(score_path):
        idx = score["id"]
        row = features[idx]
        if (idx in seen_ids or score["seed"] != SEED or row["template_family"] != score["template_family"]
                or any(row[f"{side}_sha256"] != score[f"{side}_sha256"] for side in SIDES)):
            raise ValueError(f"Unexpected development result for {idx}")
        seen_ids.add(idx)
        matches.append({"id": idx, "family": row["template_family"],
                        "features": predictors.conditional_features(row["features"], score["a_margin"]),
                        "label": int(score["a_margin"] > 0 > score["t_margin"]), "correct": score["a_margin"] > 0})
    if seen_ids != set(features):
        raise ValueError("Incomplete development scores")
    return matches, manifest["scores_sha256"]


def predict(existing, output, root):
    import torch

    if (root / "labels").exists():
        raise ValueError("External labels are already present; predictions must precede intervention scoring")
    torch.set_num_threads(1)
    external, _ = load_frozen(existing, root)
    margins = read_baseline(root, external)
    training, train_sha = development(output, root)
    conditional_training = [row for row in training if row["correct"]]
    definitions = {"conditional": predictors.CONDITIONAL, "text_only_joint": predictors.JOINT}
    cohorts = {"conditional": conditional_training, "text_only_joint": training}
    fits = {name: predictors.fit_models(cohorts[name], models) for name, models in definitions.items()}
    cv = {name: predictors.evaluate_predictions(predictors.grouped_predictions(cohorts[name], models), models, bootstrap=False)
          for name, models in definitions.items()}
    held_out = []
    for row, score in zip(external, margins, strict=True):
        text_input = {"family": row["template_family"], "features": row["features"]}
        model_input = {**text_input, "features": predictors.conditional_features(row["features"], score["margin"])}
        held_out.append({**{key: row[key] for key in ("id", "good_sha256", "bad_sha256")},
                         "baseline_correct": score["margin"] > 0,
                         "conditional": predictors.predict_models(fits["conditional"], model_input) if score["margin"] > 0 else None,
                         "text_only_joint": predictors.predict_models(fits["text_only_joint"], text_input)})
    with publish(root / "predictions") as pending:
        write_json(pending / "models.json", fits)
        write_json(pending / "development_oof.json", cv)
        write_rows(pending / "predictions.jsonl", held_out)
        write_json(pending / "manifest.json", {"protocol_sha256": sha256_file(root / "frozen/protocol.json"),
                   "baseline_manifest_sha256": sha256_file(root / "baseline/manifest.json"), "development_scores_sha256": train_sha,
                   "outputs": {name: sha256_file(pending / name)
                               for name in ("models.json", "predictions.jsonl", "development_oof.json")}})
    print(f"Frozen {len(held_out)} external predictions before intervention scoring", flush=True)


def read_predictions(root, external):
    saved = root / "predictions"
    manifest = read_json(saved / "manifest.json")
    if (manifest["protocol_sha256"] != sha256_file(root / "frozen/protocol.json")
            or manifest["baseline_manifest_sha256"] != sha256_file(root / "baseline/manifest.json")
            or any(sha256_file(saved / name) != sha for name, sha in manifest["outputs"].items())):
        raise ValueError("Predictions differ from the pre-intervention manifest")
    return aligned_rows(external, saved / "predictions.jsonl")


def label_stable(a, t):
    return all((row["margin"] > NEAR_ZERO and row["alternate_margin"] > NEAR_ZERO)
               or (row["margin"] < -NEAR_ZERO and row["alternate_margin"] < -NEAR_ZERO) for row in (a, t))


def intervention(run, existing, root):
    external, manifest = load_frozen(existing, root)
    predictions = read_predictions(root, external)
    metrics_a = read_baseline(root, external)
    if (root / "labels").exists():
        raise ValueError("External labels are already published")
    if any(row["baseline_correct"] != (a["margin"] > 0) for row, a in zip(predictions, metrics_a, strict=True)):
        raise ValueError("Prediction population disagrees with the frozen baseline")
    metrics_t = score_route(run, external, "T", manifest)
    labels = []
    for row, a, t in zip(external, metrics_a, metrics_t, strict=True):
        for side in SIDES:
            prefix, _ = row["paths"][side]["A"]["target"]
            before = a["sentences"][side]["token_logps"][:prefix]
            after = t["sentences"][side]["token_logps"][:prefix]
            if any(abs(x - y) > PREFIX_TOLERANCE for x, y in zip(before, after, strict=True)):
                raise ValueError(f"Target-only splice changes causal prefix scores for {row['id']}/{side}")
        labels.append({**{key: row[key] for key in ("id", "good_sha256", "bad_sha256")},
                       "a_margin": a["margin"], "t_margin": t["margin"], "stable": label_stable(a, t),
                       "baseline_correct": a["margin"] > 0, "strict_flip": a["margin"] > 0 > t["margin"],
                       "target_tie": t["margin"] == 0.0})
    with publish(root / "labels") as pending:
        write_rows(pending / "t.jsonl", metrics_t)
        write_rows(pending / "labels.jsonl", labels)
        write_json(pending / "manifest.json", {"predictions_manifest_sha256": sha256_file(root / "predictions/manifest.json"),
                   "outputs": {name: sha256_file(pending / name) for name in ("t.jsonl", "labels.jsonl")}})


def report(existing, root):
    external, _ = load_frozen(existing, root)
    saved = root / "labels"
    label_identity = read_json(saved / "manifest.json")
    if (label_identity["predictions_manifest_sha256"] != sha256_file(root / "predictions/manifest.json")
            or any(sha256_file(saved / name) != sha for name, sha in label_identity["outputs"].items())):
        raise ValueError("Intervention labels differ from the frozen results")
    predictions = read_predictions(root, external)
    labels = aligned_rows(external, saved / "labels.jsonl")
    conditional, joint, stable = [], [], []
    for row, predicted, label in zip(external, predictions, labels, strict=True):
        data = {"id": row["id"], "family": row["template_family"], "label": label["strict_flip"]}
        joint.append({**data, "predictions": predicted["text_only_joint"]})
        if label["baseline_correct"]:
            conditional.append({**data, "predictions": predicted["conditional"]})
            if label["stable"]:
                stable.append(conditional[-1])
    reports = {
        "conditional": predictors.evaluate_predictions(conditional, predictors.CONDITIONAL),
        "text_only_joint": predictors.evaluate_predictions(joint, predictors.JOINT),
        "conditional_stable_only": predictors.evaluate_predictions(stable, predictors.CONDITIONAL),
    }
    with publish(root / "report") as pending:
        write_json(pending / "summary.json", {**reports, "coverage": read_json(root / "frozen/coverage.json"),
                   "target_ties_baseline_correct": sum(label["baseline_correct"] and label["target_tie"] for label in labels),
                   "protocol_sha256": sha256_file(root / "frozen/protocol.json"),
                   "predictions_manifest_sha256": label_identity["predictions_manifest_sha256"]})
        downstream.write_csv(pending / "metrics.csv", [
            {"population": population, "model": model, "n": result["n"], "positives": result["positives"],
             **{name: value for name, value in metrics.items() if name != "calibration_bins"}}
            for population, result in reports.items() for model, metrics in result["models"].items()])
    print(f"External report: {len(conditional)} baseline-correct pairs, {sum(row['label'] for row in conditional)} strict flips", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "baseline", "predict", "intervention", "report", "execute"))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path, default=Path("runs/pilot/downstream"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output / "external"
    if args.action == "prepare":
        prepare(args.run, args.existing, args.output, root)
    if args.action == "baseline" or (args.action == "execute" and not (root / "baseline").exists()):
        baseline(args.run, args.existing, root)
    if args.action == "predict" or (args.action == "execute" and not (root / "predictions").exists()):
        predict(args.existing, args.output, root)
    if args.action == "intervention" or (args.action == "execute" and not (root / "labels").exists()):
        intervention(args.run, args.existing, root)
    if args.action == "report" or (args.action == "execute" and not (root / "report").exists()):
        report(args.existing, root)


if __name__ == "__main__":
    main()
