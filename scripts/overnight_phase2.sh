#!/usr/bin/env bash
set -uo pipefail

cd /home/jiang/tgat-experiment/TGAT_Phase2
export TGAT_UID="$(id -u)" TGAT_GID="$(id -g)"

LOG="runs/phase2/overnight.log"
mkdir -p runs/phase2

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"
}

dc() {
    docker compose -f compose.yaml -f compose.override.yaml "$@"
}

refresh_summary() {
    log "Updating runs/phase2/PHASE2_SUMMARY.md ..."
    dc run --rm tgat python -m tgat_phase2.summary_all >> "$LOG" 2>&1 || true
}

run_step() {
    local label="$1"
    shift
    log "START: $label"
    if "$@" >> "$LOG" 2>&1; then
        log "DONE:  $label"
        return 0
    else
        local rc=$?
        log "FAIL (exit $rc): $label"
        return $rc
    fi
}

# Wait for any active TGAT GPU container (e.g. Qwen3 G4-shifted-matched) to finish.
while docker ps --format '{{.Names}}' | grep -q 'tgat_phase2-tgat-gpu'; do
    log "Waiting for active GPU container to finish..."
    sleep 30
done

log "=== Overnight Phase 2 queue starting ==="

# 1. Summarize Qwen3-0.6B prior control (G4-shifted-matched)
run_step "Qwen3-0.6B prior-control summary" \
    dc run --rm tgat python -m reproduction.run_prior_control summary --arm G4-shifted-matched --seed 42 43 44
refresh_summary

# 2. SmolLM2-360M (Cross-family #1: Llama, 49k tied) + 2-epoch budget scaling + local intervention
if run_step "SmolLM2-360M GPU smoke" \
    dc run --rm tgat-gpu python -m tgat_phase2.pipeline smoke --profile smollm2-360m --seed 42; then
    run_step "SmolLM2-360M full 4-arm x 3-seed" \
        dc run --rm tgat-gpu python -m tgat_phase2.pipeline train --profile smollm2-360m --arms G1 G2-rows G4-morph G4-shifted --seed 42 43 44 --epochs 1
    refresh_summary
    run_step "SmolLM2-360M local target intervention (3 seeds)" \
        dc run --rm tgat-gpu python -m tgat_phase2.local_intervention run --profile smollm2-360m --seed 42 43 44 --arm G4-morph
    refresh_summary
    run_step "SmolLM2-360M 2-epoch budget scaling (G2-rows & G4-morph, 3 seeds)" \
        dc run --rm tgat-gpu python -m tgat_phase2.pipeline train --profile smollm2-360m --arms G2-rows G4-morph --seed 42 43 44 --epochs 2
    refresh_summary
fi

# 3. OLMo-2-1B (Cross-family #2: OLMo2, 100k untied) + local intervention
if run_step "OLMo-2-1B GPU smoke" \
    dc run --rm tgat-gpu python -m tgat_phase2.pipeline smoke --profile olmo2-1b --seed 42; then
    run_step "OLMo-2-1B full 4-arm x 3-seed" \
        dc run --rm tgat-gpu python -m tgat_phase2.pipeline train --profile olmo2-1b --arms G1 G2-rows G4-morph G4-shifted --seed 42 43 44 --epochs 1
    refresh_summary
    run_step "OLMo-2-1B local target intervention (3 seeds)" \
        dc run --rm tgat-gpu python -m tgat_phase2.local_intervention run --profile olmo2-1b --seed 42 43 44 --arm G4-morph
    refresh_summary
fi

# 4. Granite-3.1-2B (Cross-family #3: Granite, 49k tied, 12-lang multilingual) + local intervention
if run_step "Granite-3.1-2B GPU smoke" \
    dc run --rm tgat-gpu python -m tgat_phase2.pipeline smoke --profile granite-3.1-2b --seed 42; then
    run_step "Granite-3.1-2B full 4-arm x 3-seed" \
        dc run --rm tgat-gpu python -m tgat_phase2.pipeline train --profile granite-3.1-2b --arms G1 G2-rows G4-morph G4-shifted --seed 42 43 44 --epochs 1
    refresh_summary
    run_step "Granite-3.1-2B local target intervention (3 seeds)" \
        dc run --rm tgat-gpu python -m tgat_phase2.local_intervention run --profile granite-3.1-2b --seed 42 43 44 --arm G4-morph
    refresh_summary
fi

# 5. Qwen3-1.7B (Same-family scale-up 0.6B -> 1.7B, 151k tied) + local intervention
if run_step "Qwen3-1.7B GPU smoke" \
    dc run --rm tgat-gpu python -m tgat_phase2.pipeline smoke --profile qwen3-1.7b --seed 42; then
    run_step "Qwen3-1.7B full 4-arm x 3-seed" \
        dc run --rm tgat-gpu python -m tgat_phase2.pipeline train --profile qwen3-1.7b --arms G1 G2-rows G4-morph G4-shifted --seed 42 43 44 --epochs 1
    refresh_summary
    run_step "Qwen3-1.7B local target intervention (3 seeds)" \
        dc run --rm tgat-gpu python -m tgat_phase2.local_intervention run --profile qwen3-1.7b --seed 42 43 44 --arm G4-morph
    refresh_summary
fi

# 6. Supplementary: Qwen3-0.6B G4-shifted-same (same-lambda=8 control, 3 seeds)
run_step "Qwen3-0.6B G4-shifted-same (3 seeds)" \
    dc run --rm -e HF_HUB_OFFLINE=1 tgat-gpu python -m reproduction.run_prior_control run --arm G4-shifted-same --seed 42 43 44
refresh_summary

log "=== Overnight Phase 2 queue finished ==="
