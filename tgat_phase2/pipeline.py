"""Unified Phase 2 multi-model pipeline: LangMAP fit, parity/screen, LoRA+rows train, and summary.

Reuses frozen Phase 1 corpora (runs/pilot/corpus, runs/pilot/g3-eval, UD v2.16
stem reference, and runs/pilot/downstream/data) so all models are compared on
the exact same bytes, splits, and minimal pairs.
"""

import argparse
from collections import Counter
import csv
from importlib.metadata import version
from itertools import islice
import json
import logging
import math
from pathlib import Path
import random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

from tgat_phase1 import downstream, row_selection
from tgat_phase1.boundaries import training_stems
from tgat_phase1.data import (
    LANGMAP_REVISION,
    LANGUAGES,
    load_split,
    read_json,
    sha256_file,
    split_records,
    write_json,
)
from tgat_phase1.g3 import SPLITS, WEIGHTS, reference_rows
from tgat_phase1.g3_lora import budget
from tgat_phase1.prior_controls import boundary_hints_for_mode, calibrate_lambda
from tgat_phase1.tokenization import checked_langmap, encode_documents, langmap_paths
from tgat_phase1.train import evaluate as evaluate_bpb, hardware, sequence_loss

from .models import (
    is_tied_weights,
    load_base_model,
    load_tokenizer,
    resolve_eos_id,
    resolve_hf_revision,
    resolve_profile,
)
from .rescoring_generic import load_generic_segmenters, verify_zero_weight_parity
from .untied_rows import (
    attach_selective_rows,
    get_selective_rows_module,
    load_selective_rows,
    selective_row_param_count,
    verify_rows_updated,
)

SEEDS = (42, 43, 44)
DEFAULT_ARMS = ("G1", "G2-rows", "G4-morph", "G4-shifted")


def _lang_weight(weight_spec, lang):
    if isinstance(weight_spec, dict):
        return float(weight_spec[lang])
    return float(weight_spec)


def _encode_rows(rows, segmenters, stems, mode, weight_spec):
    paths = []
    for row in rows:
        lang, text = row["lang"], row["text"]
        w = _lang_weight(weight_spec, lang)
        if w == 0.0:
            ids = segmenters[lang].encode(text)
        else:
            hints = boundary_hints_for_mode(text, lang, stems, mode=mode)
            ids = segmenters[lang].encode(text, {k: w * v for k, v in hints.items()})
        paths.append(ids)
    return paths


def _ud_scores(rows, segmenters, stems, mode, weight_spec):
    counts = {lang: Counter() for lang in LANGUAGES}
    for row in rows:
        lang, text = row["lang"], row["text"]
        w = _lang_weight(weight_spec, lang)
        if w == 0.0:
            ids = segmenters[lang].encode(text)
        else:
            hints = boundary_hints_for_mode(text, lang, stems, mode=mode)
            ids = segmenters[lang].encode(text, {k: w * v for k, v in hints.items()})
        edges = segmenters[lang].boundaries(text, ids)
        st = counts[lang]
        st["documents"] += 1
        for span in row["spans"]:
            gold = set(span["boundaries"])
            pred = {e for e in edges if span["start"] < e < span["end"]}
            st.update(spans=1, gold=len(gold), predicted=len(pred), matches=len(gold & pred))
    out = {}
    for lang, st in counts.items():
        p = st["matches"] / st["predicted"] if st["predicted"] else 0.0
        r = st["matches"] / st["gold"]
        f1 = 2 * st["matches"] / (st["predicted"] + st["gold"])
        out[lang] = {
            "gold": st["gold"], "predicted": st["predicted"], "matches": st["matches"],
            "precision": p, "recall": r, "f1": f1,
        }
    out["macro_f1"] = mean(out[lang]["f1"] for lang in LANGUAGES)
    return out


def fit_model_langmap(pilot_run, out_root, profile_info, fit_docs=1000, em_iterations=10):
    """Fit LangMAP tokenizers on the frozen pilot training corpus for any HF model."""
    from code.language_specific_unigramlm import LanguageSpecificUnigramLMTokenizer
    from code.standard_unigramlm import StandardUnigramLMTokenizer

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = out_root / "langmap"
    if (out / "manifest.json").exists():
        print(f"LangMAP already fitted: {out / 'manifest.json'}", flush=True)
        return read_json(out / "manifest.json")

    model_id = profile_info["model"]
    revision = resolve_hf_revision(model_id, profile_info["revision"])
    print(f"Fitting LangMAP for {model_id} @ {revision}", flush=True)

    corpus = pilot_run / "corpus"
    train = load_split(corpus, "train.jsonl")
    heldout = load_split(corpus, "heldout.jsonl")

    out.mkdir(parents=True, exist_ok=True)
    work = out / "corpora"
    work.mkdir(exist_ok=True)
    original = load_tokenizer(model_id, revision)
    original.save_pretrained(out / "model_tokenizer")

    fit_counts, corpora = {}, {}
    for lang in LANGUAGES:
        records = [row for row in train if row["lang"] == lang]
        selected = records[:fit_docs] if fit_docs else records
        fit_counts[lang] = len(selected)
        path = work / f"{lang}.txt"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in selected:
                for line in row["text"].split("\n"):
                    for start in range(0, len(line), 512):
                        segment = line[start:start + 512]
                        if segment.strip():
                            stream.write(segment + "\n")
        corpora[lang] = str(path)

    start = perf_counter()
    base_path = out / "base_tokenizer.json"
    seed_path = out / "model_tokenizer/tokenizer.json"
    unknown = original.unk_token or original.eos_token
    base = StandardUnigramLMTokenizer(
        from_base_tokenizer=str(seed_path), unk_token=unknown,
        em_mode="soft", num_iterations=em_iterations,
    )
    base.train(list(corpora.values()), str(base_path), corpus_info=corpora)
    las = LanguageSpecificUnigramLMTokenizer(
        unk_token=unknown, reestimation_em_mode="soft", num_iterations=em_iterations,
    )
    las.train(
        corpus_info=corpora, base_tokenizer_path=str(base_path), output_dir=str(out),
        tokenizer_path_format=str(out / "langspec_{lang_code}.json"),
        load_tokenizers_if_exists=False, max_workers=1,
    )

    tokenizers = checked_langmap(out, original)
    for _ in encode_documents(heldout, original.backend_tokenizer):
        pass
    for _ in encode_documents(heldout, tokenizers):
        pass
    manifest = {
        "profile": profile_info["profile"],
        "model": model_id,
        "model_revision": revision,
        "eos_id": resolve_eos_id(original),
        "vocab_size": len(original.backend_tokenizer.get_vocab()),
        "unimixlm_revision": LANGMAP_REVISION,
        "train_sha256": sha256_file(corpus / "train.jsonl"),
        "em_iterations_requested": em_iterations,
        "fit_seconds": perf_counter() - start,
        "fit_documents_per_language": fit_counts,
        "tokenizer_sha256": {
            p.name: sha256_file(p) for p in [base_path, *langmap_paths(out).values()]
        },
    }
    write_json(out / "manifest.json", manifest)
    print(f"LangMAP fitted and round-trip verified in {manifest['fit_seconds']:.1f}s: {out}", flush=True)
    return manifest


def screen_model(pilot_run, out_root):
    """Verify 100% zero-weight parity, select morph lambda on UD dev, and calibrate shifted lambdas."""
    langmap_dir = out_root / "langmap"
    lm_manifest = read_json(langmap_dir / "manifest.json")
    train = load_split(pilot_run / "corpus", "train.jsonl")
    heldout = load_split(pilot_run / "corpus", "heldout.jsonl")
    segmenters = load_generic_segmenters(langmap_dir)

    print("Verifying 100% zero-weight parity against native LangMAP on train + heldout...", flush=True)
    parity = verify_zero_weight_parity(langmap_dir, {"train": train, "heldout": heldout}, segmenters)
    total_mismatches = sum(s["by_language"]["all"]["mismatched"] for s in parity.values())
    write_json(out_root / "parity.json", parity)
    print(json.dumps({k: v["by_language"]["all"] for k, v in parity.items()}, indent=2), flush=True)
    if total_mismatches > 0:
        raise RuntimeError(f"Zero-weight parity failed with {total_mismatches} mismatched documents; see {out_root / 'parity.json'}")

    stems = training_stems(train)
    ref_dir = pilot_run / "g3-eval/stem-reference"
    ud_val = reference_rows(ref_dir, "validation")
    ud_test = reference_rows(ref_dir, "test")

    val_macro = {}
    for w in WEIGHTS:
        scores = _ud_scores(ud_val, segmenters, stems, "morph", w)
        val_macro[str(w)] = scores["macro_f1"]
        print(f"UD dev lambda={w:g}: macro-F1={scores['macro_f1']:.4f} "
              f"(EN={scores['eng_Latn']['f1']:.4f}, TR={scores['tur_Latn']['f1']:.4f})", flush=True)
    chosen = min(WEIGHTS, key=lambda w: (-val_macro[str(w)], w))

    # Calibrate per-language shifted lambdas to match R_morph on FineWeb validation.
    fw_val = load_split(pilot_run / "g3-eval", "validation.jsonl")
    fw_test = load_split(pilot_run / "g3-eval", "test.jsonl")
    val_base = _encode_rows(fw_val, segmenters, stems, "morph", 0.0)
    val_morph = _encode_rows(fw_val, segmenters, stems, "morph", chosen)
    val_target_deltas = {
        lang: sum(
            len(m) - len(b) for row, b, m in zip(fw_val, val_base, val_morph, strict=True)
            if row["lang"] == lang
        )
        for lang in LANGUAGES
    }
    shifted_lambdas, shifted_val_deltas = {}, {}
    for lang in LANGUAGES:
        lam, delta = calibrate_lambda(
            fw_val, segmenters, stems, lang, val_target_deltas[lang], mode="shifted"
        )
        shifted_lambdas[lang], shifted_val_deltas[lang] = lam, delta

    ud_test_scores = {
        "G2-langmap": _ud_scores(ud_test, segmenters, stems, "morph", 0.0),
        "G4-morph": _ud_scores(ud_test, segmenters, stems, "morph", chosen),
        "G4-shifted": _ud_scores(ud_test, segmenters, stems, "shifted", shifted_lambdas),
    }

    test_base = _encode_rows(fw_test, segmenters, stems, "morph", 0.0)
    test_morph = _encode_rows(fw_test, segmenters, stems, "morph", chosen)
    test_shifted = _encode_rows(fw_test, segmenters, stems, "shifted", shifted_lambdas)
    token_deltas = {}
    for label, paths in (("G4-morph", test_morph), ("G4-shifted", test_shifted)):
        by_lang = {
            lang: sum(len(p) - len(b) for r, b, p in zip(fw_test, test_base, paths, strict=True) if r["lang"] == lang)
            for lang in LANGUAGES
        }
        by_lang["all"] = sum(by_lang.values())
        token_deltas[label] = by_lang

    screen_report = {
        "model": lm_manifest["model"],
        "model_revision": lm_manifest["model_revision"],
        "eos_id": lm_manifest["eos_id"],
        "parity_zero_mismatches": True,
        "selected_lambda": chosen,
        "ud_dev_macro_f1": val_macro,
        "val_target_token_deltas": val_target_deltas,
        "shifted_lambdas": shifted_lambdas,
        "shifted_val_token_deltas": shifted_val_deltas,
        "ud_test": ud_test_scores,
        "fineweb_test_token_deltas": token_deltas,
    }
    write_json(out_root / "screen.json", screen_report)
    print(f"\nSelected lambda={chosen:g}; shifted lambdas={shifted_lambdas}")
    print(f"UD test EN-F1: G2={ud_test_scores['G2-langmap']['eng_Latn']['f1']:.4f} -> "
          f"Morph={ud_test_scores['G4-morph']['eng_Latn']['f1']:.4f} vs "
          f"Shifted={ud_test_scores['G4-shifted']['eng_Latn']['f1']:.4f}")
    print(f"FineWeb test token deltas: Morph={token_deltas['G4-morph']} | Shifted={token_deltas['G4-shifted']}")
    return screen_report


def train_lora_generic(model, encoded, eos, *, seed, epochs, context, grad_accum, lr,
                       target_modules, device, prepare_trainable=None, max_steps=None,
                       gradient_checkpointing=True):
    """Tied/untied LoRA + optional selective embedding row trainer."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=list(target_modules), bias="none",
    ))
    if (model.get_input_embeddings().weight.requires_grad
            or model.get_output_embeddings().weight.requires_grad):
        raise RuntimeError("Base input/output embedding weights must remain frozen under LoRA")
    if prepare_trainable is not None:
        prepare_trainable(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    processed, step, loss_sum = 0, 0, 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    epoch_rng = random.Random(seed)
    for epoch in range(epochs):
        order = list(range(len(encoded)))
        epoch_rng.shuffle(order)
        windows = split_records((encoded[i] for i in order), eos, context)
        while (max_steps is None or step < max_steps) and (batch := list(islice(windows, grad_accum))):
            optimizer.zero_grad(set_to_none=True)
            count = sum(len(ids) - 1 for _, ids in batch)
            step_loss = torch.zeros((), device=device)
            for _, ids in batch:
                targets = len(ids) - 1
                loss = sequence_loss(model, ids, device)
                (loss * (targets / count)).backward()
                step_loss += loss.detach() * targets
            loss_value = step_loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss at step {step + 1}")
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss_value
            processed += count
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"epoch={epoch + 1} step={step} tokens={processed} "
                      f"loss={loss_value / count:.4f}", flush=True)
        if max_steps is not None and step >= max_steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return model, {
        "optimizer_steps": step,
        "train_tokens": processed,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "train_seconds": elapsed,
        "train_tokens_per_second": processed / elapsed if elapsed else 0.0,
        "train_mean_nll": loss_sum / processed if processed else 0.0,
        "train_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "train_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
    }


class _ModelRouter:
    def __init__(self, eos_id, encode_fn):
        self.eos_id = eos_id
        self._encode_fn = encode_fn

    def encode(self, text, lang, group):
        return self._encode_fn(text, lang)


def _save_and_verify_reload(model, base_loader, ckpt_dir, selected_ids, eos_id, device, stats):
    import torch
    from peft import PeftModel

    probe_ids = [eos_id, *(selected_ids[:3] if selected_ids else [1, 2, 3])]
    sample = torch.tensor([probe_ids], dtype=torch.long, device=device)
    model.eval()
    with torch.inference_mode():
        before_logits = model(input_ids=sample, use_cache=False).logits.detach().cpu()

    with TemporaryDirectory(prefix=".ckpt-", dir=ckpt_dir.parent) as tmp:
        staged = Path(tmp) / "ckpt"
        staged.mkdir()
        model.save_pretrained(staged / "adapter", save_embedding_layers=False)
        if selected_ids is not None:
            rows_mod = get_selective_rows_module(model)
            verify_rows_updated(rows_mod)
            stats["embedding_parameters"] = selective_row_param_count(rows_mod)
            rows_mod.save(staged / "rows.safetensors")
        else:
            stats["embedding_parameters"] = 0

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        reloaded_base = base_loader()
        reloaded = PeftModel.from_pretrained(reloaded_base, str(staged / "adapter"), is_trainable=False)
        if selected_ids is not None:
            load_selective_rows(reloaded, staged / "rows.safetensors", selected_ids, trainable=False)
        reloaded.eval()
        with torch.inference_mode():
            after_logits = reloaded(input_ids=sample, use_cache=False).logits.detach().cpu()
        if not torch.equal(before_logits, after_logits):
            max_diff = (before_logits.float() - after_logits.float()).abs().max().item()
            raise RuntimeError(f"Reloaded logits differ from trained logits (max_diff={max_diff})")
        stats["reload_logits_exact"] = True
        write_json(staged / "training.json", stats)
        staged.rename(ckpt_dir)
    return reloaded, stats


def train_arms(pilot_run, out_root, profile_info, arms, seeds, *, epochs=1, context=512,
               grad_accum=8, lr=2e-4, row_size=512, min_support=32, smoke=False, device_name="cuda"):
    """Train requested Phase 2 arms and evaluate FineWeb BPB + downstream minimal pairs."""
    import torch
    from peft import PeftModel
    from transformers import set_seed

    langmap_dir = out_root / "langmap"
    lm_manifest = read_json(langmap_dir / "manifest.json")
    screen_data = read_json(out_root / "screen.json")
    model_id = lm_manifest["model"]
    revision = lm_manifest["model_revision"]
    eos_id = int(lm_manifest["eos_id"])
    target_modules = profile_info["target_modules"]

    train_docs = load_split(pilot_run / "corpus", "train.jsonl")
    stems = training_stems(train_docs)
    segmenters = load_generic_segmenters(langmap_dir)
    orig_tok = load_tokenizer(model_id, revision)
    bpe_backend = orig_tok.backend_tokenizer

    # Precompute BPE & arm training token paths and drift-selected row sets.
    bpe_train_paths = [ids for _, ids in encode_documents(train_docs, bpe_backend)]
    vocab = bpe_backend.get_vocab()
    special = set(orig_tok.all_special_ids)
    special.update(i for i, tok in orig_tok.added_tokens_decoder.items() if tok.special)
    ordinary = set(vocab.values()) - special

    morph_lambda = float(screen_data["selected_lambda"])
    shifted_lambdas = screen_data["shifted_lambdas"]

    morph_train_paths = _encode_rows(train_docs, segmenters, stems, "morph", morph_lambda)
    morph_draw = row_selection.select_rows(
        bpe_train_paths, morph_train_paths, ordinary, size=row_size, min_support=min_support, seed=42
    )
    morph_rows = morph_draw["selected_ids"]

    shifted_train_paths = None
    shifted_rows = None
    if "G4-shifted" in arms:
        shifted_train_paths = _encode_rows(train_docs, segmenters, stems, "shifted", shifted_lambdas)
        shifted_draw = row_selection.select_rows(
            bpe_train_paths, shifted_train_paths, ordinary, size=row_size, min_support=min_support, seed=42
        )
        shifted_rows = shifted_draw["selected_ids"]

    arm_configs = {
        "G1": {
            "train_paths": bpe_train_paths,
            "row_ids": None,
            "encode_fn": lambda text, lang: tuple(bpe_backend.encode(text, add_special_tokens=False).ids),
        },
        "G2-rows": {
            "train_paths": _encode_rows(train_docs, segmenters, stems, "morph", 0.0),
            "row_ids": morph_rows,  # exact same 512 rows as G4-morph (controlled factorial!)
            "encode_fn": lambda text, lang: segmenters[lang].encode(text),
        },
        "G4-morph": {
            "train_paths": morph_train_paths,
            "row_ids": morph_rows,
            "encode_fn": lambda text, lang: segmenters[lang].encode(
                text, {k: morph_lambda * v for k, v in boundary_hints_for_mode(text, lang, stems, "morph").items()}
            ),
        },
        "G4-shifted": {
            "train_paths": shifted_train_paths,
            "row_ids": shifted_rows,
            "encode_fn": lambda text, lang: segmenters[lang].encode(
                text,
                {k: _lang_weight(shifted_lambdas, lang) * v
                 for k, v in boundary_hints_for_mode(text, lang, stems, "shifted").items()},
            ),
        },
    }

    eval_docs_by_split = {sp: load_split(pilot_run / "g3-eval", f"{sp}.jsonl") for sp in SPLITS}
    pairs, ref_sha = downstream.audited_pairs(pilot_run, pilot_run / "downstream")
    if smoke:
        pairs = downstream.fixed_smoke(pairs)

    device, dtype = hardware(argparse.Namespace(device=device_name))
    base_loader = lambda: load_base_model(model_id, revision, device, dtype)

    for arm in arms:
        cfg = arm_configs[arm]
        row_ids = cfg["row_ids"]
        train_paths = cfg["train_paths"]
        encoded_train = [(r["lang"], ids) for r, ids in zip(train_docs, train_paths, strict=True)]
        expected_budget = budget(train_paths, context, grad_accum)
        router = _ModelRouter(eos_id, cfg["encode_fn"])
        bpe_router = _ModelRouter(eos_id, arm_configs["G1"]["encode_fn"])

        for seed in seeds:
            arm_dir_name = arm if epochs == 1 else f"{arm}-ep{epochs}"
            run_dir = out_root / "runs" / arm_dir_name / (f"smoke-seed-{seed}" if smoke else f"seed-{seed}")
            run_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir = run_dir / "checkpoint"
            crossover_ok = (arm != "G4-morph") or (run_dir / "downstream-bpe-crossover/summary.csv").exists()
            if (run_dir / "bpb.csv").exists() and (run_dir / "downstream/summary.csv").exists() and crossover_ok:
                print(f"[{model_id} | {arm_dir_name} | seed {seed}] Already complete; skipping.", flush=True)
                continue

            set_seed(seed)
            if ckpt_dir.exists() and (ckpt_dir / "training.json").exists():
                print(f"[{model_id} | {arm} | seed {seed}] Reloading verified checkpoint...", flush=True)
                base = base_loader()
                tied = is_tied_weights(base)
                model = PeftModel.from_pretrained(base, str(ckpt_dir / "adapter"), is_trainable=False)
                if row_ids is not None:
                    load_selective_rows(model, ckpt_dir / "rows.safetensors", row_ids, trainable=False)
                stats = read_json(ckpt_dir / "training.json")
            else:
                print(f"[{model_id} | {arm} | seed {seed}] Training (smoke={smoke}, rows={len(row_ids) if row_ids else 0})...", flush=True)
                base = base_loader()
                tied = is_tied_weights(base)
                prepare_fn = (lambda m, ids=row_ids: attach_selective_rows(m, ids)) if row_ids is not None else None
                train_subset = encoded_train[:24] if smoke else encoded_train
                model, stats = train_lora_generic(
                    base, train_subset, eos_id,
                    seed=seed, epochs=epochs, context=context, grad_accum=grad_accum, lr=lr,
                    target_modules=target_modules, device=device,
                    prepare_trainable=prepare_fn, max_steps=(2 if smoke else None),
                )
                stats["tied_word_embeddings"] = tied
                model, stats = _save_and_verify_reload(
                    model, base_loader, ckpt_dir, row_ids, eos_id, device, stats
                )

            # Evaluate FineWeb BPB
            if not (run_dir / "bpb.csv").exists():
                bpb_rows = []
                for split in (("validation",) if smoke else SPLITS):
                    docs = eval_docs_by_split[split]
                    if smoke:
                        idx = [next(i for i, d in enumerate(docs) if d["lang"] == lg) for lg in LANGUAGES]
                        docs = [docs[i] for i in idx]
                    enc = [(d["lang"], cfg["encode_fn"](d["text"], d["lang"])) for d in docs]
                    measured = evaluate_bpb(model, docs, enc, eos_id, context, device)
                    bpb_rows.extend({"stage": "after_lora", "split": split, "group": arm, **row} for row in measured)
                with (run_dir / "bpb.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(bpb_rows[0]))
                    writer.writeheader()
                    writer.writerows(bpb_rows)

            # Evaluate downstream minimal pairs (native tokenizer)
            ds_dir = run_dir / "downstream"
            if not (ds_dir / "summary.csv").exists():
                print(f"[{model_id} | {arm} | seed {seed}] Scoring {len(pairs)} minimal pairs...", flush=True)
                ds_rows = downstream.score_pairs(model, router, pairs, arm, device, batch_size=32)
                ds_dir.mkdir(exist_ok=True)
                downstream.write_csv(ds_dir / "pairs.csv", ds_rows)
                downstream.write_csv(ds_dir / "summary.csv", downstream.aggregate(ds_rows))

            # For G4-morph, also score with original BPE (crossover recovery!)
            if arm == "G4-morph":
                x_dir = run_dir / "downstream-bpe-crossover"
                if not (x_dir / "summary.csv").exists():
                    print(f"[{model_id} | {arm} | seed {seed}] Scoring BPE crossover on {len(pairs)} pairs...", flush=True)
                    x_rows = downstream.score_pairs(model, bpe_router, pairs, arm, device, batch_size=32)
                    x_dir.mkdir(exist_ok=True)
                    downstream.write_csv(x_dir / "pairs.csv", x_rows)
                    downstream.write_csv(x_dir / "summary.csv", downstream.aggregate(x_rows))

            write_json(run_dir / "run.json", {
                "model": model_id, "model_revision": revision, "arm": arm, "seed": seed,
                "epochs": epochs, "context": context, "grad_accum": grad_accum, "lr": lr,
                "row_size": len(row_ids) if row_ids else 0, "smoke": smoke,
                "tied_word_embeddings": stats.get("tied_word_embeddings"),
                "budget": expected_budget, "training": stats,
                "reference_sha256": ref_sha,
                "packages": {p: version(p) for p in ("torch", "transformers", "peft", "tokenizers")},
            })
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[{model_id} | {arm} | seed {seed}] Done!", flush=True)


def summarize_model(out_root, arms, seeds, epochs=1):
    screen_data = read_json(out_root / "screen.json")
    print(f"\n=== Phase 2 Summary: {screen_data['model']} (epochs={epochs}, seeds={seeds}) ===")
    print(f"UD test EN-F1: G2={screen_data['ud_test']['G2-langmap']['eng_Latn']['f1']:.4f} | "
          f"Morph(λ={screen_data['selected_lambda']})={screen_data['ud_test']['G4-morph']['eng_Latn']['f1']:.4f} | "
          f"Shifted={screen_data['ud_test']['G4-shifted']['eng_Latn']['f1']:.4f}")
    print(f"\n{'Arm':<16} {'FW EN BPB':>10} {'FW All BPB':>10} {'BLiMP EN':>9} {'MBLiMP EN':>10} {'JBLiMP JA':>10} {'MBLiMP TR':>10}")
    for arm in arms:
        arm_dir_name = arm if epochs == 1 else f"{arm}-ep{epochs}"
        bpbs, dss = [], []
        for s in seeds:
            bpb_path = out_root / f"runs/{arm_dir_name}/seed-{s}/bpb.csv"
            ds_path = out_root / f"runs/{arm_dir_name}/seed-{s}/downstream/summary.csv"
            if not (bpb_path.exists() and ds_path.exists()):
                continue
            with bpb_path.open(newline="", encoding="utf-8") as f:
                bpbs.append({r["lang"]: float(r["bpb"]) for r in csv.DictReader(f) if r["split"] == "test"})
            with ds_path.open(newline="", encoding="utf-8") as f:
                dss.append({
                    f"{r['dataset']}:{r['lang']}": 100.0 * float(r["raw_accuracy"])
                    for r in csv.DictReader(f) if r["subset"] == "full" and r["phenomenon"] == "all"
                })
        if not bpbs:
            continue
        print(
            f"{arm:<16} "
            f"{mean(b['eng_Latn'] for b in bpbs):>10.4f} "
            f"{mean(b['all'] for b in bpbs):>10.4f} "
            f"{mean(d['blimp:eng_Latn'] for d in dss):>8.2f}% "
            f"{mean(d['multiblimp:eng_Latn'] for d in dss):>9.2f}% "
            f"{mean(d['jblimp:jpn_Jpan'] for d in dss):>9.2f}% "
            f"{mean(d['multiblimp:tur_Latn'] for d in dss):>9.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "screen", "smoke", "train", "summary"))
    parser.add_argument("--profile", required=True, help="Model profile (smollm2-360m, olmo2-1b) or HF model ID")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--pilot-run", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fit-docs", type=int, default=1000)
    parser.add_argument("--em-iterations", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--row-size", type=int, default=512)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    profile_info = resolve_profile(args.profile, args.revision)
    out_root = args.out or (Path("runs/phase2") / profile_info["profile"])

    if args.command == "fit":
        fit_model_langmap(args.pilot_run, out_root, profile_info,
                          fit_docs=args.fit_docs, em_iterations=args.em_iterations)
    elif args.command == "screen":
        screen_model(args.pilot_run, out_root)
    elif args.command == "smoke":
        train_arms(args.pilot_run, out_root, profile_info, args.arms, [args.seed[0]],
                   epochs=1, row_size=args.row_size, smoke=True, device_name=args.device)
    elif args.command == "train":
        train_arms(args.pilot_run, out_root, profile_info, args.arms, args.seed,
                   epochs=args.epochs, row_size=args.row_size, smoke=False, device_name=args.device)
    else:
        summarize_model(out_root, args.arms, args.seed, epochs=args.epochs)


if __name__ == "__main__":
    main()
