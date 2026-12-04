#!/usr/bin/env bash
set -euo pipefail

study_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
default_runtime=$study_root
if [[ ! -f "$default_runtime/runs/pilot/downstream/data/manifest.json" ]]; then
    default_runtime=/home/jiang/tgat-experiment/TGAT_Experiment_Transfer/TGAT_Phase1
fi
runtime=${TGAT_RUNTIME_PATH:-$default_runtime}
results=${TGAT_LOCAL_RESULTS:-$study_root/runs/local-intervention}
[[ $runtime == /* ]] || runtime=$PWD/$runtime
[[ $results == /* ]] || results=$PWD/$results
action=${1:-help}
if (($#)); then shift; fi

container() {
    exec docker run --rm --pull=never --network=none --init --shm-size=2g \
        --user "$(id -u):$(id -g)" \
        --mount "type=bind,src=$runtime,dst=/workspace,readonly" \
        --mount "type=bind,src=$study_root,dst=/study,readonly" \
        --mount "type=bind,src=$results,dst=/results" \
        --env HF_HUB_OFFLINE=1 --env PYTHONDONTWRITEBYTECODE=1 \
        --env PYTHONPATH=/study:/workspace --workdir /workspace "$@"
}

case "$action" in
    annotate)
        mkdir -p "$results"
        python3 -B "$study_root/reproduction/local_target_annotations.py" \
            --pairs "$runtime/runs/pilot/downstream/data/pairs.jsonl" --output "$results/targets.jsonl" "$@"
        ;;
    prepare)
        container tgat-phase1:cu128 python -m reproduction.downstream_local_intervention prepare \
            --targets /results/targets.jsonl --output /results "$@"
        ;;
    smoke|run)
        container --gpus all tgat-phase1:cu128 python -m reproduction.downstream_local_intervention "$action" \
            --output /results "$@"
        ;;
    summary)
        cd "$runtime"
        PYTHONPATH="$study_root:$runtime" python3 -B -m reproduction.downstream_local_intervention summary \
            --output "$results" "$@"
        ;;
    extensions)
        cd "$runtime"
        PYTHONPATH="$study_root:$runtime" python3 -B -m reproduction.local_intervention_extensions \
            --results "$results" "$@"
        ;;
    external)
        external_action=${1:?Provide an external prediction phase}
        shift
        gpu_options=()
        case "$external_action" in
            baseline|intervention|execute) gpu_options=(--gpus all) ;;
        esac
        container "${gpu_options[@]}" tgat-phase1:cu128 python -m reproduction.external_prediction "$external_action" \
            --output /results "$@"
        ;;
    controls)
        control_action=${1:?Provide a local control phase}
        shift
        gpu_options=()
        case "$control_action" in
            run|execute) gpu_options=(--gpus all) ;;
        esac
        container "${gpu_options[@]}" tgat-phase1:cu128 python -m reproduction.downstream_local_controls "$control_action" \
            --output /results "$@"
        ;;
    languages)
        language_action=${1:?Provide a multilingual phase}
        shift
        gpu_options=()
        if [[ "$language_action" == execute ]]; then gpu_options=(--gpus all); fi
        container "${gpu_options[@]}" tgat-phase1:cu128 python -m reproduction.downstream_local_languages "$language_action" \
            --output /results "$@"
        ;;
    turkish-reward)
        reward_action=${1:?Provide prepare, execute, or fp32}
        shift
        gpu_options=()
        case "$reward_action" in
            execute|fp32) gpu_options=(--gpus all) ;;
        esac
        container "${gpu_options[@]}" tgat-phase1:cu128 python -m reproduction.turkish_reward_ablation "$reward_action" \
            --output /results "$@"
        ;;
    test)
        mkdir -p "$results"
        container tgat-phase1:cu128 python -m unittest discover -s /study/tests -p 'test_local*.py' "$@"
        ;;
    *)
        printf 'Usage: bash run-local.sh {annotate|prepare|smoke|run|summary|extensions|external|controls|languages|turkish-reward|test} [options]\n'
        printf 'Pass --seed 42 43 44 to run or summary. Results are kept under runs/local-intervention/ by default.\n'
        printf 'External stages: prepare, baseline, predict, intervention, report. Execute resumes after prepare.\n'
        printf 'Control stages: prepare, run, summary, execute. Select --control reward-only or g1.\n'
        printf 'Multilingual stages: prepare and execute. Select --panel jblimp or multiblimp-tr.\n'
        printf 'Turkish reward ablation stages: prepare, execute, and fp32.\n'
        printf 'Set TGAT_RUNTIME_PATH or TGAT_LOCAL_RESULTS to use a different runtime or results directory.\n'
        ;;
esac
