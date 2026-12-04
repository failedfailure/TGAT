#!/usr/bin/env bash
set -euo pipefail

cd /home/jiang/tgat-experiment/TGAT_Phase2
export TGAT_UID="$(id -u)" TGAT_GID="$(id -g)"

LOG="runs/phase2/olmo2.log"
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

log "=== Starting OLMo-2-1B full 3-seed + local intervention ==="

log "START: OLMo-2-1B GPU smoke"
dc run --rm tgat-gpu python -m tgat_phase2.pipeline smoke --profile olmo2-1b --seed 42 >> "$LOG" 2>&1
log "DONE:  OLMo-2-1B GPU smoke"

for seed in 42 43 44; do
    log "START: OLMo-2-1B 4 arms (seed $seed)"
    dc run --rm tgat-gpu python -m tgat_phase2.pipeline train \
        --profile olmo2-1b \
        --arms G1 G2-rows G4-morph G4-shifted \
        --seed "$seed" \
        --epochs 1 >> "$LOG" 2>&1
    log "DONE:  OLMo-2-1B 4 arms (seed $seed)"

    log "START: OLMo-2-1B local target intervention (seed $seed)"
    dc run --rm tgat-gpu python -m tgat_phase2.local_intervention run \
        --profile olmo2-1b \
        --seed "$seed" \
        --arm G4-morph >> "$LOG" 2>&1
    log "DONE:  OLMo-2-1B local target intervention (seed $seed)"

    refresh_summary
done

log "=== OLMo-2-1B full 3-seed + local intervention COMPLETE ==="
