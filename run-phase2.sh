#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export TGAT_UID="$(id -u)" TGAT_GID="$(id -g)"

cpu() {
    docker compose run --rm tgat "$@"
}

gpu() {
    docker compose run --rm tgat-gpu "$@"
}

case "${1:-help}" in
    attribution)
        shift
        cpu python -m reproduction.whole_word_attribution "$@"
        ;;
    prior-screen)
        shift
        cpu python -m reproduction.run_prior_control screen "$@"
        ;;
    prior-smoke|prior-run)
        cmd="${1#prior-}"
        shift
        gpu env HF_HUB_OFFLINE=1 python -m reproduction.run_prior_control "$cmd" "$@"
        ;;
    prior-summary)
        shift
        cpu python -m reproduction.run_prior_control summary "$@"
        ;;
    fit)
        shift
        cpu env PYTHONPATH=/opt/unimixlm:/workspace python -m tgat_phase2.pipeline fit "$@"
        ;;
    screen|summary)
        cmd="$1"
        shift
        cpu python -m tgat_phase2.pipeline "$cmd" "$@"
        ;;
    smoke|train)
        cmd="$1"
        shift
        gpu python -m tgat_phase2.pipeline "$cmd" "$@"
        ;;
    local-prepare|local-summary)
        cmd="${1#local-}"
        shift
        cpu python -m tgat_phase2.local_intervention "$cmd" "$@"
        ;;
    local-run)
        shift
        gpu python -m tgat_phase2.local_intervention run "$@"
        ;;
    summary-all)
        shift
        cpu python -m tgat_phase2.summary_all "$@"
        ;;
    paper-numbers)
        shift
        cpu python -m tgat_phase2.paper_numbers "$@"
        ;;
    test)
        shift
        cpu python -m unittest discover -s tests -v "$@"
        ;;
    help|-h|--help)
        cat <<'EOF'
Usage: bash run-phase2.sh COMMAND [ARGS]
  attribution                           Offline whole-word splitting attribution on Phase 1 Qwen3
  prior-screen                          Screen R_morph vs R_shifted (same-lambda & fertility-matched)
  prior-smoke|prior-run [ARGS]          Run Qwen3 prior-control training + FineWeb + downstream
  prior-summary [ARGS]                  Summarize Qwen3 prior-control arms vs G2+rows & G4-morph
  fit --profile PROFILE [ARGS]          Fit LangMAP on frozen pilot corpus for a Phase 2 model
  screen --profile PROFILE [ARGS]       Verify 100% zero-weight parity, select lambda, calibrate shifted
  smoke|train --profile PROFILE [ARGS]  Train G1/G2-rows/G4-morph/G4-shifted + FineWeb + downstream
  summary --profile PROFILE [ARGS]      Summarize Phase 2 model results
  local-prepare|local-summary [ARGS]    Prepare or summarize cross-model local target interventions
  local-run --profile PROFILE [ARGS]    Run dual-layout BF16 local target interventions on GPU
  summary-all                           Generate consolidated runs/phase2/PHASE2_SUMMARY.md
  paper-numbers                         Extract exact raw/byte and strict-loss paper tables
  test                                  Run full Phase 1 + Phase 2 unit test suite in container

Profiles: smollm2-360m, olmo2-1b
EOF
        ;;
    *)
        printf 'Unknown command: %s\n' "$1" >&2
        exit 2
        ;;
esac
