"""Fixed, low-capacity prediction models and paired external evaluation."""

from collections import Counter, defaultdict
from itertools import groupby
from math import exp, isfinite, log, log1p
from random import Random
from statistics import mean, pstdev


GENERAL = ("mean_bytes", "byte_length_difference", "whole_boundary_changes_good", "whole_boundary_changes_bad")
TARGET = ("g3_target_tokens_good", "g3_target_tokens_bad", "target_token_delta_good", "target_token_delta_bad",
          "target_boundary_changes_good", "target_boundary_changes_bad", "only_bad_changes",
          "bytes_after_target_good", "bytes_after_target_bad")
MARGIN = ("log1p_g3_margin",)
CONDITIONAL = {
    "prevalence": (), "phenomenon_prior": (), "general": GENERAL, "general_target": GENERAL + TARGET,
    "margin": MARGIN, "margin_target": MARGIN + TARGET,
    "margin_general": MARGIN + GENERAL, "margin_general_target": MARGIN + GENERAL + TARGET,
}
JOINT = {name: CONDITIONAL[name] for name in ("prevalence", "phenomenon_prior", "general", "general_target")}
INCREMENTS = {
    "margin_target_minus_margin": ("margin_target", "margin"),
    "margin_general_target_minus_margin_general": ("margin_general_target", "margin_general"),
    "general_target_minus_general": ("general_target", "general"),
}
RIDGE = 1.0
PRIOR_WEIGHT = 20
ALERT_THRESHOLD = 0.10
REPLICATES = 2000
RNG_SEED = 8113


def conditional_features(features, margin):
    return {**features, MARGIN[0]: log1p(max(margin, 0.0))}


def fit_logistic(rows, features, prevalence):
    import torch
    from torch.nn import functional

    if not rows or not 0 < prevalence < 1:
        raise ValueError("Logistic fit requires nonempty data and a smoothed prevalence")
    means = [mean(row["features"][name] for row in rows) for name in features]
    scales = [pstdev(row["features"][name] for row in rows) or 1.0 for name in features]
    matrix = torch.tensor([[(row["features"][key] - center) / scale
                            for key, center, scale in zip(features, means, scales, strict=True)]
                           for row in rows], dtype=torch.float64)
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.float64)
    params = torch.tensor([log(prevalence / (1.0 - prevalence)), *([0.0] * len(features))],
                          dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([params], max_iter=200, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def objective():
        opt.zero_grad()
        logits = params[0] + matrix @ params[1:]
        data_loss = functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        # Two half-weight intercept-only examples keep folds with no positive items identifiable.
        prior = 0.5 * (functional.softplus(params[0]) + functional.softplus(-params[0]))
        loss = data_loss + prior + 0.5 * RIDGE * params[1:].square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    coefficients = params.detach().tolist()
    if not all(isfinite(value) for value in coefficients):
        raise ValueError("Nonfinite logistic coefficients")
    return {"type": "ridge_logistic", "features": list(features), "means": means, "scales": scales,
            "intercept": coefficients[0], "weights": coefficients[1:]}


def fit_models(rows, definitions):
    if not rows:
        raise ValueError("No development observations for the requested population")
    positives = sum(row["label"] for row in rows)
    prevalence = (positives + 0.5) / (len(rows) + 1.0)
    category = defaultdict(list)
    for row in rows:
        category[row["family"]].append(row["label"])
    models = {
        "prevalence": {"type": "constant", "value": prevalence},
        "phenomenon_prior": {"type": "family_prior", "value": prevalence, "rates": {
            key: (sum(labels) + PRIOR_WEIGHT * prevalence) / (len(labels) + PRIOR_WEIGHT)
            for key, labels in sorted(category.items())}},
    }
    for name, features in definitions.items():
        if features:
            models[name] = fit_logistic(rows, features, prevalence)
    return {"n": len(rows), "positives": positives, "models": models}


def probability(model, row):
    if model["type"] == "constant":
        return model["value"]
    if model["type"] == "family_prior":
        return model["rates"].get(row["family"], model["value"])
    z = model["intercept"] + sum((row["features"][name] - center) / scale * weight
                                 for name, center, scale, weight in zip(
                                     model["features"], model["means"], model["scales"], model["weights"], strict=True))
    return 1.0 / (1.0 + exp(-z)) if z >= 0 else exp(z) / (1.0 + exp(z))


def predict_models(fit, row):
    return {name: probability(model, row) for name, model in fit["models"].items()}


def grouped_predictions(rows, definitions):
    result = []
    families = sorted({row["family"] for row in rows})
    for family in families:
        train = [row for row in rows if row["family"] != family]
        valid = [row for row in rows if row["family"] == family]
        fit = fit_models(train, definitions)
        result.extend({**row, "predictions": predict_models(fit, row)} for row in valid)
    return result


def ap_ladder(rows, model):
    ordered = sorted(rows, key=lambda row: row["predictions"][model], reverse=True)
    ladder = []
    for _, tied in groupby(ordered, key=lambda row: row["predictions"][model]):
        totals, positives = Counter(), Counter()
        for row in tied:
            family = row["family"]
            totals[family] += 1
            positives[family] += row["label"]
        ladder.append(tuple((family, positives[family], count) for family, count in totals.items()))
    return ladder


def average_precision(ladder, weights):
    positives = total = 0
    contribution = 0.0
    for tied in ladder:
        next_positives = sum(weights.get(family, 0) * count for family, count, _ in tied)
        positives += next_positives
        total += sum(weights.get(family, 0) * count for family, _, count in tied)
        if next_positives:
            contribution += next_positives * positives / total
    return contribution / positives if positives else None


def interval(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return [ordered[round((len(ordered) - 1) * fraction)] for fraction in (0.025, 0.975)]


def evaluate_point(rows, model, ap):
    if not rows:
        return {"average_precision": ap, "brier": None, "precision_at_threshold": None,
                "recall_at_threshold": None, "flagged": 0, "true_positives": 0, "calibration_bins": []}
    labels = [row["label"] for row in rows]
    probs = [row["predictions"][model] for row in rows]
    flagged = [label for label, prob in zip(labels, probs, strict=True) if prob >= ALERT_THRESHOLD]
    bins = []
    edges = (0.0, 0.025, 0.05, 0.10, 0.20, 0.50, 1.0)
    for low, high in zip(edges, edges[1:]):
        selected = [(label, prob) for label, prob in zip(labels, probs, strict=True)
                    if low <= prob < high or prob == high == 1.0]
        if selected:
            bins.append({"interval": [low, high], "rows": len(selected),
                         "mean_prediction": mean(prob for _, prob in selected),
                         "observed_rate": mean(label for label, _ in selected)})
    return {"average_precision": ap,
            "brier": mean((prob - label) ** 2 for label, prob in zip(labels, probs, strict=True)),
            "precision_at_threshold": mean(flagged) if flagged else None,
            "recall_at_threshold": sum(flagged) / sum(labels) if sum(labels) else None,
            "flagged": len(flagged), "true_positives": sum(flagged), "calibration_bins": bins}


def evaluate_predictions(rows, definitions, *, bootstrap=True):
    family_counts = Counter(row["family"] for row in rows)
    family_positives = Counter(row["family"] for row in rows if row["label"])
    families = sorted(family_counts)
    counts = {family: {"n": family_counts[family], "flips": family_positives[family]} for family in families}
    weights = dict.fromkeys(families, 1)
    ladders = {model: ap_ladder(rows, model) for model in definitions}
    observations = {model: average_precision(ladder, weights) for model, ladder in ladders.items()}
    comparisons = {name: pair for name, pair in INCREMENTS.items() if all(model in definitions for model in pair)}
    samples = defaultdict(list)
    rate_samples = []
    if bootstrap and len(families) > 1:
        rng = Random(RNG_SEED)
        relevant = {model for pair in comparisons.values() for model in pair}
        for _ in range(REPLICATES):
            selected = Counter(rng.choices(families, k=len(families)))
            n = sum(count * family_counts[family] for family, count in selected.items())
            flips = sum(count * family_positives[family] for family, count in selected.items())
            rate_samples.append(flips / n)
            if flips:
                aps = {model: average_precision(ladders[model], selected) for model in relevant}
                for name, (new, base) in comparisons.items():
                    samples[name].append(aps[new] - aps[base])
    count = len(rows)
    positives = sum(family_positives.values())
    return {"n": count, "positives": positives, "positive_rate": positives / count if count else None,
            "positive_rate_cluster_interval_95": interval(rate_samples),
            "zero_event_iid_upper_95_reference": 1.0 - 0.05 ** (1.0 / count) if count and not positives else None,
            "families": counts, "alert_threshold": ALERT_THRESHOLD,
            "models": {model: evaluate_point(rows, model, ap) for model, ap in observations.items()},
            "paired_ap_differences": {name: {
                "difference": observations[new] - observations[base] if positives else None,
                "cluster_interval_95": interval(samples[name]), "valid_bootstrap_draws": len(samples[name]),
            } for name, (new, base) in comparisons.items()}}
