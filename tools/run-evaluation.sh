#!/bin/bash
usage() {
    echo "Usage: $0 TRAIN_DIR [NUM_GAMES] [ITER_STRIDE] [-n NAME] [-g GPUS] [-b BATCH] [-conf_str STR]"
}

repo=$1; shift
num_games=100
[[ $1 != -* ]] && num_games=$1 && shift
stride=100
[[ $1 != -* ]] && stride=$1 && shift
if [[ ! -e "$repo" || ! $num_games =~ ^[0-9]+$ || ! $stride =~ ^[0-9]+$ ]]; then
    usage
    exit 1
fi

colorize() { cat; }
log() { echo "${@:2}" | colorize $1 >&2; }
[[ $@ =~ --color\ ?(auto|always|never)? ]] && color=${BASH_REMATCH[1]:-auto}
if [[ $color == always ]] || ([[ $color != never ]] && [ -t 1 ] && [ -t 2 ]); then # enable color support
    export TERM=xterm-256color
    colorize() {
        local fmtset=$(tput sgr0)
        local fmtclr=${fmtset}
        case "${1:-N}" in
            r)  fmtset=$(tput setaf 1); ;; # red
            g)  fmtset=$(tput setaf 2); ;; # green
            y|WARN*|OUT_TRAIN_SP)  fmtset=$(tput setaf 3); ;; # yellow
            b)  fmtset=$(tput setaf 4); ;; # blue
            m)  fmtset=$(tput setaf 5); ;; # magenta
            c)  fmtset=$(tput setaf 6); ;; # cyan
            w)  fmtset=$(tput setaf 7); ;; # white
            K|OUT_CONSOLE_ERR)  fmtset=$(tput setaf 8); ;; # gray
            R|ERR*)  fmtset=$(tput setaf 9); ;; # light red
            G)  fmtset=$(tput setaf 10); ;; # light green
            Y)  fmtset=$(tput setaf 11); ;; # light yellow
            B)  fmtset=$(tput setaf 12); ;; # light blue
            M)  fmtset=$(tput setaf 13); ;; # light magenta
            C|OUT_TRAIN_OP)  fmtset=$(tput setaf 14); ;; # light cyan
            W|OUT_BUILD|OUT_TRAIN|OUT_EVAL|OUT_CONSOLE_GOGUI)  fmtset=$(tput setaf 15); ;; # light white
            k)  fmtset=$(tput setaf 16); ;; # black
            n)  fmtset=$(tput sgr0); ;; # none
            N|INFO)  unset fmtset fmtclr; ;; # none
        esac
        local code
        while { IFS= read -r -t ${TMOUT:-0.1} line; (( (code=$?) != 1 )); }; do
            case $code in
                0) echo    "${fmtset}${line}${fmtclr}"; ;;
                *) echo -n "${fmtset}${line}${fmtclr}"; ;;
            esac
        done
    }
fi

eval_name="evaluation"
GPUs=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | xargs | tr ' ' ',')}
batch_size=$((num_games < 100 ? num_games : 100))
conf_str=""
while [[ $# -gt 0 ]]; do
    case $1 in
    -n) eval_name="$2"; shift 2; ;;
    -g) GPUs="$2"; shift 2; ;;
    -b) batch_size="$2"; shift 2; ;;
    -conf_str) conf_str="$2"; shift 2; ;;
    --color) shift 2; ;;
    *) log ERR "Unknown option: $1"; exit 1; ;;
    esac
done

game=${repo%%_*}
conf_file=$(ls "$repo"/*.cfg 2>/dev/null | head -n1)
step=$(grep "^learner_training_step" $conf_file 2>/dev/null | grep -Eo -m1 "[0-9]+")
max_iter=$(ls "$repo"/model 2>/dev/null | grep -E "weight_iter_.+\.pt" | sort -V | tail -n1 | grep -Eo -m1 "[0-9]+")
if [[ ! $conf_file || ! $step || ! $max_iter ]]; then
    log ERR "Failed to load configurations from the folder: $repo"
    exit 1
fi
GPUs=($(grep -Eo "[0-9]" <<< "$GPUs" | sort -u))
if [[ ${#GPUs[@]} -eq 0 ]]; then
    log ERR "No GPUs specified or detected."
    exit 1
fi
mkdir -p "$repo/$eval_name"
if [ ! -d "$repo/$eval_name" ]; then
    log ERR "Failed to create evaluation directory: $repo/$eval_name"
    exit 1
fi
extra_args=()
if [[ $conf_str ]]; then
    extra_args+=("-conf_str" "$conf_str")
fi

cleanup() {
    echo >&2
    log Y "Script interrupted or killed. Terminating background jobs..."
    kill -TERM $(jobs -p) 2>/dev/null
    exit 1
}
trap cleanup INT TERM

log W "Starting evaluations for $repo using stride $stride..."
declare -A PIDs
for (( it=0; it<=max_iter; it+=step*stride )); do
    iter=$((it/step))
    eval_dir="$repo/$eval_name/weight_iter_$it"
    weight_pt="$repo/model/weight_iter_$it.pt"
    if [[ -d "$eval_dir" ]]; then
        log INFO "Evaluation already exists for iteration $iter: $eval_dir"
        continue
    fi
    if [[ ! -e "$weight_pt" ]]; then
        log ERR "Weight file not found for iteration $iter: $weight_pt"
        continue
    fi

    assigned_gpu=""
    while [[ ! $assigned_gpu ]]; do
        for gpu in ${GPUs[@]}; do
            pid=${PIDs[$gpu]}
            if [[ ! $pid ]] || ! kill -0 $pid 2>/dev/null; then
                assigned_gpu=$gpu
                break
            fi
        done
        if [[ ! $assigned_gpu ]]; then
            wait -n 2>/dev/null
        fi
    done

    log INFO "Evaluating iteration $iter (weight_iter_$it) on GPU $assigned_gpu ..."
    tools/run-selfplay.sh "$game" "$weight_pt" "$conf_file" "$eval_dir" "$num_games" -b "$batch_size" -g "$assigned_gpu" "${extra_args[@]}" &
    PIDs[$assigned_gpu]=$!
done
wait

log g "All evaluations finished!"
echo "Summary of $repo $eval_name:"
for (( it=0; it<=max_iter; it+=step*stride )); do
    iter=$((it/step))
    eval_dir="$repo/$eval_name/weight_iter_$it"
    returns=$(grep -Eo "RE\[[^]]+\]" $eval_dir/evaluation.sgf 2>/dev/null | tr -d "RE[]")
    result=$(echo "$returns" | awk '{sum+=$1} END {if (NR > 0) print sum/NR; else print "N/A"}')
    echo "Iteration $iter (weight_iter_$it): $result"
done
