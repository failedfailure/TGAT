# TGAT-Adapt

TGAT-Adapt studies fixed-vocabulary retokenization, decoding-time morphological boundary rewards, selective tied/untied embedding adaptation, and localized grammatical-target preference reversals across three open-source model families (**Qwen3-0.6B-Base**, **SmolLM2-360M**, and **OLMo-2-0425-1B**) in English, Japanese, and Turkish. All tokenizers preserve pretrained token IDs and exact UTF-8 round-trip decoding. We compare original BPE (`G1`), language-specific LangMAP (`G2`/`G2-rows`), morphology-guided decoding (`G4-morph`), and a fertility-matched shifted-boundary control (`G4-shifted`).

## Models

| Profile | Hugging Face Model | Family | Vocab | Embeddings |
| --- | --- | --- | ---: | --- |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B-Base` | Qwen3 | 151,936 | Tied (`TiedRows`) |
| `smollm2-360m` | `HuggingFaceTB/SmolLM2-360M` | Llama | 49,152 | Tied (`TiedRows`) |
| `olmo2-1b` | `allenai/OLMo-2-0425-1B` | OLMo-2 | 100,352 | Untied (`UntiedRows`) |

## Quick start

Use Linux or WSL 2 with Bash, Python 3.11 or newer, Docker Compose v2, and an NVIDIA GPU exposed to Docker. On WSL, clone into the Linux filesystem and enable Docker's WSL integration. The container builds the pinned LangMAP tokenizer forks and uses PyTorch 2.9.1 with CUDA 12.8. The experiments were run on an RTX 4070 Ti. Building the image and preparing data require access to the upstream package, model, and dataset hosts.

From the repository root:

```bash
bash run.sh build
bash run.sh check
bash run.sh smoke
```

The smoke run downloads the base model, streams a small three-language sample, fits two tokenizers, and trains and scores two LoRA adapters. It writes to `runs/smoke/`. The normal `pilot` command writes to `runs/pilot/` and resolves the current FineWeb and FineWeb2 revisions. Use the pinned procedure below to reconstruct the archived corpus.

```bash
python3 -m unittest discover -s tests -v
# After building the image, run with its pinned Python dependencies
docker compose run --rm tgat python -m unittest discover -s tests -v
```

The host test command skips tests whose optional ML dependencies are unavailable. Run `bash run.sh --help` to see individual stages.

## Reproduce the experiments

### 1. Prepare the pinned corpus and train the baselines

The [corpus manifest](reproduction/paper-corpus-manifest.json) records the exact FineWeb and FineWeb2 revisions, split seed, and expected SHA-256 digests. The preparation helper streams those versions and checks the outputs before publishing them to the local run directory. Use a fresh `runs/pilot/` or a directory that contains only the matching paper corpus. Build the image before running these steps.

```bash
TGAT_UID="$(id -u)" TGAT_GID="$(id -g)" docker compose run --rm tgat \
    python -m reproduction.prepare_corpus
bash run.sh fit --run runs/pilot --fit-docs 1000 --em-iterations 10
bash run.sh compare --run runs/pilot --seed 42 --context 512 --grad-accum 8
bash run.sh batch
bash run.sh summary

bash run.sh pooled-batch
bash run.sh pooled-summary
bash run.sh batch --epochs 2
bash run.sh summary --epochs 2
```

G1 uses original BPE and G2 uses language-conditioned LangMAP with frozen embeddings. The pooled control uses one shared Unigram fit. The two-epoch comparison starts from the base checkpoint. `batch` reuses the completed seed-42 inputs and processes the remaining seeds.

### 2. Rebuild the morphology reference and score G3

Prepare the second FineWeb split first. The six Universal Dependencies files below are checked against the Git blob hashes in [`g3_reference.py`](tgat_phase1/g3_reference.py).

```bash
bash run.sh prepare-g3
mkdir -p data/ud-r2.16
for treebank in UD_English-EWT/en_ewt UD_Japanese-GSDLUW/ja_gsdluw UD_Turkish-Kenet/tr_kenet; do
    repo="${treebank%/*}"
    prefix="${treebank#*/}"
    for split in dev test; do
        filename="${prefix}-ud-${split}.conllu"
        curl -fLsS "https://raw.githubusercontent.com/UniversalDependencies/${repo}/r2.16/${filename}" \
            -o "data/ud-r2.16/${filename}" || exit 1
    done
done
python3 -m tgat_phase1.g3_reference data/ud-r2.16 runs/pilot/g3-eval/stem-reference
bash run.sh g3-screen
bash run.sh g3-bpb
for seed in 42 43 44; do
    bash run.sh g3-lora --seed "$seed" || exit 1
done
```

G3 selects the boundary reward on UD dev and reports stem-boundary alignment on UD test. Its likelihood runs use the separate FineWeb validation and test documents. G3 trains attention LoRA with the tied embedding table frozen.

The suffix tables, Japanese ending rules, and their fixed weights are defined in [`boundaries.py`](tgat_phase1/boundaries.py). `g3-screen` derives English and Turkish stem counts from the frozen pilot training split and records the rule file's SHA-256 under `inputs.hints_code` in the selection `run.json`. Pass `--out PATH` to reproduce the selection in a separate directory.

After `g3-screen`, run `bash run.sh g3-parity` to compare the complete ordered token ID sequences for zero-reward G3 and pinned native G2 on the pilot training and original holdout sets. The CPU command reports checked, identical, and mismatched document counts by language and split as JSON. If a sequence differs, it includes the document ID and token IDs around the first difference and exits with status 1.

### 3. Run the embedding controls

```bash
bash run.sh embedding-plan
bash run.sh embedding-run --seed 42 43 44
bash run.sh embedding-summary --seed 42 43 44

bash run.sh embedding-followup-plan
bash run.sh embedding-followup-run --arm matched full --seed 42
bash run.sh embedding-followup-summary --arm matched full --seed 42
```

G4 ranks rows by the change in token usage between BPE and G3. G6 samples from the same eligible pool. The frequency-matched arm preserves row counts by G3 frequency band and dominant training language. G5 updates the full tied table.

After those runs, score the saved G1 adapters on the same FineWeb test documents as G2 and G4. Then train with native LangMAP and the fixed 512 row IDs from G4 to measure the boundary reward with the trainable row set held fixed.

```bash
TGAT_UID="$(id -u)" TGAT_GID="$(id -g)" docker compose run --rm tgat-gpu \
    env HF_HUB_OFFLINE=1 python -m reproduction.score_fineweb_g1
TGAT_UID="$(id -u)" TGAT_GID="$(id -g)" docker compose run --rm tgat-gpu \
    env HF_HUB_OFFLINE=1 python -m reproduction.g2_same_rows --smoke-first --seed 42 43 44
python3 -m reproduction.g2_same_rows --summary --seed 42 43 44
```

The commands write paired BPB and run provenance to `runs/pilot/g3-eval/review-bpe/` and `runs/pilot/g3-eval/review-g2-same-rows/`. Each module accepts `--out` to select a different output directory.

After all the checkpoints are available, run `bash run.sh fineweb-single-window` for the FineWeb sensitivity check. The scorer retains the same validation and test documents across all routes, keeping only documents that fit within 511 content tokens under BPE, native LangMAP, and G3 so that a leading EOS fits in the 512-position window. It writes document inclusion, split and language sample sizes, byte-weighted BPB, and paired contrasts to `runs/pilot/g3-eval/single-window-bpb/`. Use `--out PATH` to rescore into another directory.

### 4. Score minimal pairs and FLORES-200

```bash
bash run.sh downstream-prepare
bash run.sh downstream-run --seed 42
bash run.sh downstream-run --groups G1 G3 G4 G6 --seed 43 44
bash run.sh downstream-summary --groups G1 G3 G4 G6 --seed 42 43 44 --baseline G1
bash run.sh downstream-same-rows-run --seed 42 43 44
bash run.sh downstream-same-rows-summary --seed 42 43 44
bash run.sh downstream-crossover-run --seed 42 43 44
bash run.sh downstream-crossover-summary --seed 42 43 44

bash run.sh routing-quality-prepare
bash run.sh routing-quality-run --seed 42
bash run.sh routing-quality-summary --seed 42
bash run.sh hybrid-training-plan
bash run.sh hybrid-training-run --seed 42
bash run.sh hybrid-training-summary --seed 42
```

The downstream preparation stage checks the pinned BLiMP, JBLiMP, and MultiBLiMP sources. The matched-row comparison uses the saved LangMAP checkpoints from step 3 and verifies their row IDs and training provenance against G4. It scores each checkpoint with its training tokenizer and reuses verified G4 results when available. The summary reports whole-sentence and byte-normalized accuracy and the paired G4-minus-LangMAP differences in percentage points. Pair-level scores and settings are saved alongside the other downstream results. Pass `--same-rows-root PATH` to use a different matched-row training output, or use `downstream-same-rows-smoke --seed 42` to score eight pairs.

FLORES-200 preparation verifies the original Meta archive and accepts `--archive PATH` for a previously downloaded copy. The fixed mixed route uses BPE for English and Japanese and the G3 tokenizer for Turkish. The mixed-training experiment scores both G4 checkpoints with that route.

### 5. Read the outputs

Generated corpora, manifests, weights, scores, and logs are stored in `runs/`. The model cache is `.hf-cache/`. The summary commands verify local run artifacts. BPB reports bits per UTF-8 byte under the scored token path. Aggregated BPB weights languages by their byte counts. Across-seed differences are paired by seed and reported as mean plus or minus sample standard deviation. Dataset regeneration verifies corpus hashes. Training results can vary with software and hardware.

## Turkish MultiBLiMP target interventions

Use the frozen Turkish paths, scores, and run manifests from the local-intervention supplement for the CPU-only shared-word decomposition. If generating them from the restored runtime, run `bash run-local.sh languages prepare --panel multiblimp-tr` followed by `bash run-local.sh languages execute --panel multiblimp-tr` in a fresh results directory. The decomposition checks the archives against their recorded hashes and writes an observation CSV and cluster-bootstrap summary JSON.

```bash
export TGAT_RUNTIME_PATH=/absolute/path/to/TGAT_Phase1
export TGAT_LOCAL_RESULTS=/absolute/path/to/writable/results
python3 -B -m reproduction.turkish_shared_word \
  "$TGAT_LOCAL_RESULTS/extensions/multiblimp-tr" \
  "$TGAT_LOCAL_RESULTS/extensions/multiblimp-tr-shared-word"
bash run-local.sh turkish-reward execute
bash run-local.sh turkish-reward fp32
```

The GPU steps require the `tgat-phase1:cu128` image and the restored Qwen cache, LangMAP artifacts, and three G4 checkpoints. `turkish-reward prepare` can freeze paths and coverage before the forward pass. `execute` scores the guided and zero-reward target paths in both BF16 layouts and resumes from completed seeds. `fp32` repeats stable flips in both layouts with the BF16-effective tied rows held fixed. To rerun the forward passes from the supplement, copy `extensions/multiblimp-tr` to the writable results directory and let the launcher create a new `extensions/multiblimp-tr-reward-only` directory.

With both sentence token counts fixed, the shared-word swap moves both scores in the same direction in 95.2% of observations, versus 33.2% for the target swap. The reward ablation changes a target path on 20 of 1,082 annotated pairs. It yields 3/53 stable reversals from one pair, all confirmed in FP32, and 0/9 in the subset that preserves both sentence token counts.

## Phase 2: cross-family replication and mechanistic prior controls

The Phase 2 pipeline (`tgat_phase2/`, `tgat_phase1/prior_controls.py`, and `reproduction/`) extends the frozen Qwen3-0.6B-Base benchmark to two additional ungated open model families—**SmolLM2-360M** (`HuggingFaceTB/SmolLM2-360M`, Llama family, 49k tied vocabulary) and **OLMo-2-0425-1B** (`allenai/OLMo-2-0425-1B`, OLMo-2 family, 100k untied vocabulary)—and adds fertility-matched shifted-boundary controls (`R_shifted`) plus offline whole-word splitting attribution.

```bash
# 1. Qwen3-0.6B offline whole-word splitting attribution & shifted prior control
bash run-phase2.sh attribution
bash run-phase2.sh prior-screen
bash run-phase2.sh prior-run --arm G4-shifted-matched --seed 42 43 44
bash run-phase2.sh prior-summary --arm G4-shifted-matched --seed 42 43 44

# 2. Cross-family LangMAP fit, 100% zero-weight parity, training & local target interventions
for profile in smollm2-360m olmo2-1b; do
    bash run-phase2.sh fit --profile "$profile"
    bash run-phase2.sh screen --profile "$profile"
    bash run-phase2.sh train --profile "$profile" --arms G1 G2-rows G4-morph G4-shifted --seed 42 43 44
    bash run-phase2.sh local-prepare --profile "$profile"
    bash run-phase2.sh local-run --profile "$profile" --seed 42 43 44 --arm G4-morph
done

# 3. Consolidated tables and unit tests
bash run-phase2.sh summary-all
bash run-phase2.sh paper-numbers
bash run-phase2.sh test
```

## Repository layout

| Path | Contents |
| --- | --- |
| `tgat_phase1/` | Phase 1 dataset preparation, tokenization, adaptation, evaluation, and `prior_controls.py` |
| `tgat_phase2/` | Model-agnostic ByteLevel Unigram rescorer, tied/untied selective row updates, multi-model pipeline, and cross-family local target interventions |
| `tests/` | Unit tests for Phase 1 and Phase 2 rescoring, prior controls, untied rows, and evaluation |
| `run.sh`, `run-local.sh`, `run-phase2.sh` | Experiment entry points and container launchers |
| `Dockerfile`, `compose.yaml`, `requirements.txt` | Reproducible container setup |
| `reproduction/` | Pinned corpus preparation, whole-word attribution, Qwen3 prior control, and local-intervention scripts |

## Upstream sources

The experiments use pinned revisions of:

- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
- [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49)
- [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B/tree/a1847dff35000b4271fa70afc5db10fd29fedbdf)
- [LangMAP (`unimixlm`)](https://github.com/cimeister/unimixlm/tree/ec6d1db61f5c1ed374717b1c88af2db54235655d)

Datasets and benchmarks:

- Training and language modeling evaluation use [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) and [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).
- Stem-boundary annotations are derived from [Universal Dependencies 2.16](https://hdl.handle.net/11234/1-5901).
- Minimal-pair evaluation uses [BLiMP](https://aclanthology.org/2020.tacl-1.25/), [JBLiMP](https://aclanthology.org/2023.findings-eacl.117/), and [MultiBLiMP](https://aclanthology.org/2026.tacl-1.10/).
- Known-language routing uses the [original FLORES-200 release](https://github.com/facebookresearch/flores/blob/a6c830c6e1051fb4ac1a44b32358f00463f332bd/flores200/README.md).

Models and datasets are obtained from their respective sources and are subject to their upstream terms.
