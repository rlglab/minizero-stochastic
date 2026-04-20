#!/bin/bash
usage() {
    cat << USAGE
Usage: $0 GAME_TYPE NN_FILE_NAME CONF_FILE OUTPUT_DIR NUM_GAMES [OPTIONS]

  -conf_str  set config string
  -g         set GPU for the evaluation
  -b         set zero_num_parallel_games
  -c         set zero_num_threads
  -p         set zero_server_port
USAGE
}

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

# parse required arguments
game=$1; shift
if [[ ${game:--h} =~ ^(|-h|--help)$ ]]; then
    usage
    exit 0
fi
nn_file_name=$1; shift
conf_file=$1; shift
eval_dir=$1; shift
zero_num_evaluation_games=$1; shift
# parse optional arguments
while [[ $1 ]]; do
    case "$1" in
    -conf_str)          conf_str+=${conf_str:+:}${2}; shift; ;;
    -g|--gpu)           CUDA_VISIBLE_DEVICES=$(echo ${2//,/} | grep -o . | xargs | tr ' ' ','); shift; ;;
    -b|--batch_size)    batch_size=$2; shift; ;;
    -c|--cpu_thread_per_gpu|--num_threads)  num_threads=$2; shift; ;;
    -p|--port)          zero_server_port=$2; shift; ;;
    -h)                 usage; exit 0; ;;
    *)                  log ERR "Unsupported argument: $1"; exit 1; ;;
    esac
    shift
done

# validate arguments
executable=build/${game}/stochastic_${game}
sgf_file=${eval_dir}/evaluation.sgf
[ -e $executable ] || { log ERR "Failed to find the executable for $game (no such file)"; exit 1; }
[ -e $nn_file_name ] || { log ERR "Failed to find the neural network file: $nn_file_name"; exit 1; }
[ -e $conf_file ] || { log ERR "Failed to find the config file: $conf_file"; exit 1; }
mkdir -p $eval_dir || { log ERR "Failed to create evaluation directory: $eval_dir"; exit 1; }
log INFO "Evaluation folder: $eval_dir"
if [[ -e $sgf_file ]]; then
    log WARN "SGF file $sgf_file ($(wc -l < $sgf_file) records) already exists!"
    read -n1 -p "Reset? [Y/n] " option
    [[ $option ]] && echo >&2
    [[ ${option,,} == n ]] && exit 0
    rm $sgf_file || { log ERR "Failed to reset the SGF file: $sgf_file"; exit 1; }
fi
touch $sgf_file || { log ERR "Failed to create SGF file: $sgf_file"; exit 1; }
zero_num_threads=${num_threads:-16}
zero_num_parallel_games=${batch_size:-100}
zero_num_evaluation_games=${zero_num_evaluation_games:-100}
zero_actor_intermediate_sequence_length=${zero_actor_intermediate_sequence_length:-0}
if (( zero_num_evaluation_games % zero_num_parallel_games != 0 )); then
    zero_num_parallel_games=1
    log WARN "zero_num_parallel_games reset to 1 since it should be a divisor of zero_num_evaluation_games"
fi
zero_server_port=${zero_server_port:-$((RANDOM % 10000 + 10000))}
conf_str+=${conf_str:+:}nn_file_name=$nn_file_name:program_auto_seed=true:zero_num_threads=$zero_num_threads:zero_num_parallel_games=$zero_num_parallel_games:zero_actor_intermediate_sequence_length=$zero_actor_intermediate_sequence_length:zero_server_port=$zero_server_port
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | xargs | tr ' ' ',')}

# launch zero server
echo y | {
    $executable -conf_file $conf_file -conf_str ${conf_str}:zero_training_directory=$eval_dir -gen ${eval_dir}/evaluation.cfg 2>/dev/null
}
if [[ ! -e ${eval_dir}/evaluation.cfg ]]; then
    log ERR "Failed to generate evaluation configuration file: ${eval_dir}/evaluation.cfg"
    exit 1
fi

# launch sp worker
log INFO "Generating $((zero_num_evaluation_games - $(wc -l < $sgf_file))) self-play games ..."
coproc SELFPLAY {
    $executable -mode sp -conf_file ${eval_dir}/evaluation.cfg 2>${eval_dir}/sp.log
}
echo start >&${SELFPLAY[1]}
while ps -p $SELFPLAY_PID >/dev/null && IFS= read -r selfplay <&${SELFPLAY[0]}; do
    if (( $(wc -l < $sgf_file) < $zero_num_evaluation_games )); then
        [[ $selfplay =~ ^.+IDX\[([0-9]+)\].+#$ ]]
        idx=${BASH_REMATCH[1]:--1}
        if (( idx >= 1 && idx <= zero_num_evaluation_games / zero_num_parallel_games )); then
            echo $selfplay | sed -E "s/^.+\(/(/" >> $sgf_file
            [[ $selfplay =~ RE\[([^]]+)\] ]]
            log w "${eval_dir}: ${BASH_REMATCH[1]:-N/A} (#$(wc -l < $sgf_file)/$zero_num_evaluation_games)"
        fi
    else
        echo quit >&${SELFPLAY[1]}
    fi
done
# check the result
if [[ $(wc -l < $sgf_file) == $zero_num_evaluation_games ]]; then
    returns=$(grep -Eo "RE\[[^]]+\]" $sgf_file | tr -d "RE[]")
    result=$(echo "$returns" | awk '{sum+=$1} END {if (NR > 0) print sum/NR; else print "N/A"}')
    if [[ $result != "N/A" ]]; then
        log W "${eval_dir}: $result"
        log g "Evaluation successfully completed!"
    else
        log WARN "Evaluation completed but failed to parse returns!"
    fi
    exit 0
else
    log ERR "Evaluation incomplete!"
    exit 1
fi
