"""Ablate only the target-span boundary reward on the frozen Turkish G4 panel."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

from tgat_phase1 import downstream_data
from tgat_phase1.boundaries import boundary_hints, training_stems
from tgat_phase1.data import load_split, read_json, sha256_file
from tgat_phase1.downstream_models import DownstreamModels
from tgat_phase1.embedding_ablation import SEEDS, verified_runtime
from tgat_phase1.g3 import load_selection, rescored_ids
from tgat_phase1.rescoring import load_segmenters

from . import downstream_local_intervention as local
from .downstream_local_languages import padded_width
from .local_intervention_paths import SIDES, TokenPath, byte_offsets, local_paths, validate_span
from .local_intervention_summary import _transition_table
from .local_token_scores import score_fixed_sequences


PANEL = ("multiblimp", "tur_Latn")
ROUTES = ("A", "T")
LAYOUTS = {"primary": "batch_size", "alternate": "repeat_batch_size"}
TIERS = ("eligible", "preserved_count_gap", "preserved_both_counts")
EPSILON = 1e-6


def archives(output):
    return output / "extensions/multiblimp-tr"


def root_of(output):
    return output / "extensions/multiblimp-tr-reward-only"


def strata(row):
    changes = [len(row["paths"][side]["T"]["ids"]) - len(row["paths"][side]["A"]["ids"]) for side in SIDES]
    if changes[0] != changes[1]:
        return TIERS[:1]
    return TIERS if changes[0] == 0 else TIERS[:2]


def prepare(run, existing, output):
    source = archives(output) / "paths"
    manifest = read_json(source / "manifest.json")
    if (manifest["panel"] != list(PANEL)
            or manifest["data_manifest_sha256"] != sha256_file(existing / "data/manifest.json")
            or any(sha256_file(source / name) != digest for name, digest in manifest["outputs"].items())):
        raise ValueError("Frozen Turkish inputs differ from the archived manifest")
    prior = local.index(local.read_rows(source / "paths.jsonl"))
    annotations = local.index(local.read_rows(source / "targets.jsonl"))
    pairs = [p for p in downstream_data.load_pairs(existing / "data") if (p["dataset"], p["lang"]) == PANEL]
    if local.index(pairs).keys() != annotations.keys() or prior.keys() != annotations.keys():
        raise ValueError("Frozen Turkish pairs, annotations, and BPE path keys differ")
    router = DownstreamModels(run)
    selection = load_selection(run, run / "g3-eval/stem-reference", router.boundary)
    if selection["selected_lambda"] != 8.0 or selection["length_weight"] != 0.0:
        raise ValueError("Expected the frozen lambda-8 baseline and zero length weight")
    segmenters = load_segmenters(run)
    pieces = segmenters[PANEL[1]].pieces
    stems = training_stems(load_split(run / "corpus", "train.jsonl"))
    encoded = {}

    def paths_for(text):
        if text not in encoded:
            lang = PANEL[1]
            hints = boundary_hints(text, lang, stems)
            paths = tuple(TokenPath.from_text(text, rescored_ids({"text": text, "lang": lang},
                                                                 hints, reward, segmenters), pieces)
                          for reward in (8.0, 0.0))
            offsets = byte_offsets(text)
            encoded[text] = paths, {offsets[index]: value for index, value in hints.items()}
        return encoded[text]

    rows = []
    for pair in pairs:
        key = tuple(pair[k] for k in local.KEY)
        annotation = annotations[key]
        row = {k: pair[k] for k in local.KEY}
        for side in SIDES:
            digest = sha256(pair[side].encode("utf-8")).hexdigest()
            if digest != annotation[f"{side}_text_sha256"]:
                raise ValueError(f"Annotation text hash differs for {key} {side}")
            row[f"{side}_sha256"] = digest
        row["template_family"] = row["good_sha256"]
        row["annotated"] = annotation["status"] == "annotated"
        if not row["annotated"]:
            rows.append({**row, "status": "unannotated", "reason": annotation["reason"]})
            continue
        row["sites"] = {side: annotation[side] for side in SIDES}
        row["paths"] = {}
        row["boundaries"] = {}
        incompatible = []
        for side in SIDES:
            sentence = pair[side]
            start, end = validate_span(sentence, annotation[side])
            paths, hints = paths_for(sentence)
            if "paths" in prior[key] and list(paths[0].ids) != prior[key]["paths"][side]["A"]["ids"]:
                raise ValueError(f"Lambda-8 paths differ from the archived baseline for {key} {side}")
            variants = local_paths(sentence, paths, (start, end), pieces)
            if variants is None:
                incompatible.append(side)
                continue
            row["paths"][side] = {route: variants[route] for route in ROUTES}
            row["boundaries"][side] = [
                {"byte_offset": offset, "word_byte_offset": offset - annotation[side]["lexical_span"][0],
                 "hint_confidence": confidence, "lambda8": offset in paths[0].offsets,
                 "lambda0": offset in paths[1].offsets}
                for offset, confidence in sorted(hints.items()) if start < offset < end
            ]
        if incompatible:
            del row["paths"], row["boundaries"]
            rows.append({**row, "status": "crosses_boundary", "sides": incompatible})
            continue
        row["changed_sides"] = [side for side in SIDES if row["paths"][side]["A"]["ids"] != row["paths"][side]["T"]["ids"]]
        if not row["changed_sides"]:
            status = "no_op"
        elif padded_width(row) * 2 > local.LENGTH_LIMIT:
            status = "over_length"
        else:
            status = "eligible"
        rows.append({**row, "status": status})
    coverage = local.coverage_report(rows)
    coverage["strata"] = {tier: sum(row["status"] == "eligible" and tier in strata(row) for row in rows)
                          for tier in TIERS}
    with local.publish(root_of(output) / "paths") as pending:
        local.write_rows(pending / "paths.jsonl", rows)
        local.write_json(pending / "coverage.json", coverage)
        local.write_json(pending / "manifest.json",
                         {"inputs": {name: manifest["outputs"][name] for name in ("targets.jsonl", "paths.jsonl")},
                          "data_manifest_sha256": manifest["data_manifest_sha256"],
                          "selection_sha256": sha256_file(router.boundary / "run.json"),
                          "rewards": {"A": 8.0, "T": 0.0},
                          "outputs": {name: sha256_file(pending / name)
                                      for name in ("paths.jsonl", "coverage.json")}})
    print(json.dumps(coverage["overall"], ensure_ascii=False), coverage["strata"], flush=True)


def prepared(output):
    root = root_of(output) / "paths"
    manifest = read_json(root / "manifest.json")
    if any(sha256_file(root / name) != digest for name, digest in manifest["outputs"].items()):
        raise ValueError("Reward-only paths or coverage differ from the frozen manifest")
    return local.read_rows(root / "paths.jsonl"), manifest


def scoring_plan(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["status"] == "eligible":
            buckets[padded_width(row)].append(row)
    plan = []
    for width, group in sorted(buckets.items()):
        batch = min(local.BATCH_SIZE, local.LENGTH_LIMIT // width)
        plan.append(({"width": width, "batch_size": batch, "repeat_batch_size": batch // 2}, group))
    return plan


def score_layout(model, eos, device, geometry, rows, layout, selected=None):
    width, batch = geometry["width"], geometry[LAYOUTS[layout]]
    slots = [(row["id"], side) for row in rows for side in SIDES]
    by_route = {route: [row["paths"][side][route]["ids"] for row in rows for side in SIDES] for route in ROUTES}
    padding = (-len(slots)) % batch
    filler = [by_route["A"][-1]] * padding
    for paths in by_route.values():
        paths.extend(filler)
    starts = range(0, len(slots), batch)
    if selected is not None:
        starts = [start for start in starts if any(pair_id in selected for pair_id, _ in slots[start:start + batch])]
    values = {}
    for route, paths in by_route.items():
        indices = [index for start in starts for index in range(start, start + batch)]
        scores = score_fixed_sequences(model, [paths[index] for index in indices], eos, device,
                                       width=width, batch_size=batch)
        for index, score in zip(indices, scores, strict=True):
            if index < len(slots):
                pair_id, side = slots[index]
                if selected is None or pair_id in selected:
                    values[pair_id, side, route] = score
    return values


def evaluate(output, run, rows, manifest, seed, *, selected=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    root = root_of(output)
    device, dtype = verified_runtime(read_json(run / "seed-42/run.json"))
    fp32 = selected is not None
    router = DownstreamModels(run, device=device, dtype=dtype)
    checkpoint = router.provenance("G4", seed)
    original = read_json(archives(output) / f"seed-{seed}/run.json")["checkpoint"]
    if checkpoint != original or checkpoint["g3_selection_sha256"] != manifest["selection_sha256"]:
        raise ValueError("The reward-only run requires the same verified G4 checkpoint")
    model = router.load("G4", seed)
    effective_rows_sha256 = None
    if fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tied = model.tied_rows
        effective = tied.effective_rows().detach().float()
        effective_rows_sha256 = sha256(effective.cpu().contiguous().numpy().tobytes()).hexdigest()
        model.float()
        # Preserve the BF16-effective values used by the embedding and logit hooks.
        tied.register_buffer("reference_effective_rows", effective, persistent=False)
        tied.effective_rows = lambda: tied.reference_effective_rows
        if (model.get_input_embeddings().weight is not model.get_output_embeddings().weight
                or any(value.is_floating_point() and value.dtype != torch.float32
                       for value in (*model.parameters(), *model.buffers()))):
            raise ValueError("FP32 promotion did not preserve the tied weights and precision")
    result = []
    for geometry, bucket in scoring_plan(rows):
        wanted = [r for r in bucket if selected is None or r["id"] in selected]
        if not wanted:
            continue
        print(f"{'FP32' if fp32 else 'BF16'} seed {seed} width {geometry['width']}: {len(wanted)} pairs", flush=True)
        with (sdpa_kernel(SDPBackend.MATH) if fp32 else nullcontext()), torch.autocast(device.type, enabled=False):
            layouts = {layout: score_layout(model, router.eos_id, device, geometry, bucket, layout, selected)
                       for layout in LAYOUTS}
        for row in wanted:
            out = {k: row[k] for k in local.KEY}
            out.update(seed=seed, strata=strata(row))
            for layout, scores in layouts.items():
                sentences = {side: {route: scores[row["id"], side, route].total for route in ROUTES} for side in SIDES}
                margins = {route: sentences["good"][route] - sentences["bad"][route] for route in ROUTES}
                for side in SIDES:
                    left = scores[row["id"], side, "A"].logps
                    right = scores[row["id"], side, "T"].logps
                    prefix = row["paths"][side]["A"]["target"][0]
                    if any(abs(a - b) > 1e-5 for a, b in zip(left[:prefix], right[:prefix], strict=True)):
                        raise ValueError(f"Causal prefix differs across reward routes for {row['id']} {side} {layout}")
                    if side not in row["changed_sides"] and left != right:
                        raise ValueError(f"An unchanged token path changed its scores for {row['id']} {side} {layout}")
                out[layout] = {"sentences": sentences, "margins": margins}
            result.append(out)
    with local.publish(root / (f"fp32-seed-{seed}" if fp32 else f"seed-{seed}")) as pending:
        local.write_rows(pending / "scores.jsonl", result)
        local.write_json(pending / "run.json", {
            "seed": seed, "dtype": str(torch.float32 if fp32 else dtype), "checkpoint": checkpoint,
            "paths_sha256": manifest["outputs"]["paths.jsonl"],
            "scoring_plan_sha256": sha256_file(root / "scoring-plan.json"),
            "scores_sha256": sha256_file(pending / "scores.jsonl"), "rows": len(result),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "tf32_disabled": True if fp32 else None,
            "effective_rows_fp32_sha256": effective_rows_sha256,
            "attention_backend": "SDPA math" if fp32 else "SDPA automatic",
        })


def both_status(row, route):
    signs = [row[layout]["margins"][route] for layout in LAYOUTS]
    if min(signs) > EPSILON:
        return "correct"
    if max(signs) < -EPSILON:
        return "wrong"
    if any(abs(value) <= EPSILON for value in signs):
        return "near_zero"
    return "opposite_sign"


def summarize_scope(rows):
    layouts = {layout: _transition_table([row[layout]["margins"] for row in rows], "T") for layout in LAYOUTS}
    stable = []
    failures = dict.fromkeys(("opposite_sign", "near_zero"), 0)
    route_statuses = {route: dict.fromkeys(("correct", "wrong", *failures), 0) for route in ROUTES}
    for row in rows:
        a, t = (both_status(row, route) for route in ROUTES)
        route_statuses["A"][a] += 1
        route_statuses["T"][t] += 1
        for status in failures:
            failures[status] += status in (a, t)
        if a not in failures and t not in failures:
            stable.append(row["primary"]["margins"])
    return {"observations": len(rows), "layouts": layouts,
            "stable": _transition_table(stable, "T"), "stable_route_statuses": route_statuses,
            "observations_with_unstable_sign": len(rows) - len(stable), "instability_causes": failures}


def read_scores(output, root, manifest, seed, expected):
    recorded = read_json(root / "run.json")
    if root.name.startswith("fp32-") and not recorded.get("effective_rows_fp32_sha256"):
        raise ValueError("FP32 scores must preserve the BF16-effective embedding rows")
    if (recorded["paths_sha256"] != manifest["outputs"]["paths.jsonl"]
            or recorded["checkpoint"] != read_json(archives(output) / f"seed-{seed}/run.json")["checkpoint"]
            or recorded["scoring_plan_sha256"] != sha256_file(root_of(output) / "scoring-plan.json")
            or recorded["scores_sha256"] != sha256_file(root / "scores.jsonl") or recorded["seed"] != seed):
        raise ValueError("Score identity does not match the recorded inputs")
    rows = local.read_rows(root / "scores.jsonl")
    if len(rows) != recorded["rows"] or len(rows) != len(expected) or {r["id"] for r in rows} != expected:
        raise ValueError("Score coverage does not match frozen eligibility")
    return rows


def report(output, paths, manifest, seeds):
    root = root_of(output)
    eligible = {row["id"]: row for row in paths if row["status"] == "eligible"}
    per_seed = {seed: read_scores(output, root / f"seed-{seed}", manifest, seed, set(eligible)) for seed in seeds}
    all_rows = [row for rows in per_seed.values() for row in rows]
    stable_flips = [row for row in all_rows if both_status(row, "A") == "correct" and both_status(row, "T") == "wrong"]
    def strict_flip(row, layout):
        m = row[layout]["margins"]
        return m["A"] > 0 > m["T"]

    flips = []
    for row in all_rows:
        layouts = [layout for layout in LAYOUTS if strict_flip(row, layout)]
        if layouts:
            path_row = eligible[row["id"]]
            flips.append({**row, "strict_flip_layouts": layouts, "stable_flip": row in stable_flips,
                          **{key: path_row[key] for key in ("sites", "changed_sides", "boundaries")}})
    report_path = root / ("report-" + "-".join(map(str, seeds)))
    if report_path.exists():
        return
    with local.publish(report_path) as pending:
        local.write_rows(pending / "flips.jsonl", flips)
        local.write_json(pending / "summary.json", {
            "margin_tolerance": EPSILON, "coverage": read_json(root / "paths/coverage.json"),
            "scopes": {scope: {tier: summarize_scope([r for r in rows if tier in r["strata"]]) for tier in TIERS}
                       for scope, rows in (*per_seed.items(), ("all", all_rows))},
            "distinct_stable_flip_items": {tier: len({r["id"] for r in stable_flips if tier in r["strata"]}) for tier in TIERS},
            "flip_output_sha256": sha256_file(pending / "flips.jsonl"),
        })


def fp32_check(output, run, paths, manifest, seeds):
    root = root_of(output)
    report_path = root / ("report-" + "-".join(map(str, seeds)))
    report_manifest = read_json(report_path / "summary.json")
    flip_path = report_path / "flips.jsonl"
    if sha256_file(flip_path) != report_manifest["flip_output_sha256"]:
        raise ValueError("BF16 flip details differ from their report")
    selected = defaultdict(set)
    bf16 = {}
    for row in local.read_rows(flip_path):
        if row["stable_flip"]:
            selected[row["seed"]].add(row["id"])
            bf16[row["seed"], row["id"]] = row
    results = []
    for seed, ids in sorted(selected.items()):
        path = root / f"fp32-seed-{seed}"
        if not path.exists():
            evaluate(output, run, paths, manifest, seed, selected=ids)
        for row in read_scores(output, path, manifest, seed, ids):
            results.append({**row, "bf16_margins": {layout: bf16[seed, row["id"]][layout]["margins"] for layout in LAYOUTS},
                            "stable_flip_confirmed": both_status(row, "A") == "correct" and both_status(row, "T") == "wrong"})
    destination = root / ("fp32-report-" + "-".join(map(str, seeds)))
    if not destination.exists():
        with local.publish(destination) as pending:
            local.write_rows(pending / "scores.jsonl", results)
            local.write_json(pending / "summary.json", {
                tier: {"checked": sum(tier in r["strata"] for r in results),
                       "confirmed": sum(tier in r["strata"] and r["stable_flip_confirmed"] for r in results)}
                for tier in TIERS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute", "fp32"))
    parser.add_argument("--run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--existing", type=Path, default=Path("runs/pilot/downstream"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.seed)) != len(args.seed):
        parser.error("Seeds must be unique")
    root = root_of(args.output)
    if not (root / "paths").exists():
        prepare(args.run, args.existing, args.output)
    if args.action == "prepare":
        return
    paths, manifest = prepared(args.output)
    plan = [{"geometry": g, "ids": [r["id"] for r in rows]} for g, rows in scoring_plan(paths)]
    plan_path = root / "scoring-plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Scoring plan differs from the frozen assignments")
    else:
        local.write_json(plan_path, plan)
    if args.action == "fp32":
        fp32_check(args.output, args.run, paths, manifest, args.seed)
        return
    for seed in args.seed:
        if not (root / f"seed-{seed}").exists():
            evaluate(args.output, args.run, paths, manifest, seed)
    report(args.output, paths, manifest, args.seed)


if __name__ == "__main__":
    main()
