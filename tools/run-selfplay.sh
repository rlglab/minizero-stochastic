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

if [[ ! $container ]] && [[ ! $SCRIPT ]]; then # workaround for the issue caused by exec -it
    export SCRIPT="$0 $@"
    script -q -c "$SCRIPT" /dev/null
    exit $?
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

executable=build/${game}/stochastic_${game}
[ -e $executable ] || { log ERR "Failed to find the executable for $game (no such file)"; exit 1; }
[ -e $nn_file_name ] || { log ERR "Failed to find the neural network file: $nn_file_name"; exit 1; }
[ -e $conf_file ] || { log ERR "Failed to find the config file: $conf_file"; exit 1; }
mkdir $eval_dir || { log ERR "Failed to create evaluation directory: $eval_dir"; exit 1; }
mkdir $eval_dir/sgf || { log ERR "Failed to create evaluation directory: $eval_dir/sgf"; exit 1; }
log INFO "Evaluation folder: $eval_dir"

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

zero_num_threads=${num_threads:-16}
zero_num_parallel_games=${batch_size:-100}
zero_num_evaluation_games=${zero_num_evaluation_games:-100}
zero_server_port=${zero_server_port:-$((RANDOM % 10000 + 10000))}
conf_str+=${conf_str:+:}nn_file_name=$nn_file_name:program_auto_seed=true:zero_num_threads=$zero_num_threads:zero_num_parallel_games=$zero_num_parallel_games:zero_num_evaluation_games=$zero_num_evaluation_games:zero_server_port=$zero_server_port
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | xargs | tr ' ' ',')}

# check container
container_tool=$(basename $(which podman || which docker) 2>/dev/null)
if [[ $container_tool ]] && [[ ! $container ]]; then
    log INFO "Start a container for launching the program ..."
    container=$(scripts/start-container.sh --name $session_name -d | tail -n1)
    if [[ ! $container == $($container_tool ps -n 1 -q)* ]]; then
        unset container
        log ERR "Failed to start container"
        exit 1
    fi
    log INFO "Container: $container"
    launch="$container_tool exec -e CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES -it $container"

    cleanup() {
        rm .$session_name.* 2>/dev/null

        kill $(jobs -p) ${!PID[@]} 2>/dev/null
        if ! $container_tool kill $container >/dev/null; then
            log WARN "Failed to terminate the container: $container"
        # else
            # log INFO "Container terminated: $container"
        fi
    }
else
    if [[ $container == podman || $container == docker ]]; then
        log INFO "Already running inside the container, will launch the program directly"
    else
        log WARN "Container tool unavailable, will launch the program directly"
    fi
    unset launch

    cleanup() {
        rm .$session_name.* 2>/dev/null

        declare -A PPID_
        while read -r pid ppid; do
            PPID_[$ppid]+="$pid "
        done <<< $(ps -o "%p %P" --no-headers)

        local pids=(${PPID_[$$]})
        while [[ $pids ]]; do
            echo $pids
            pids=(${pids[@]:1} ${PPID_[$pids]})
        done | xargs kill 2>/dev/null
    }
fi
trap 'exit 127' INT TERM
trap 'code=$?; cleanup >/dev/null; exit $code' EXIT
trap - SIGUSR1

watchdog() {
    while IFS= read -r line; do
        [[ $line =~ $1 ]] && kill -SIGUSR1 $$
    done
}

declare -A PID

# launch zero server
{
    $launch $executable -conf_file $conf_file -conf_str ${conf_str}:zero_training_directory=$eval_dir:zero_start_iteration=1:zero_end_iteration=1000000 -gen ${eval_dir}/evaluation.cfg 2>/dev/null
    $launch $executable -conf_file ${eval_dir}/evaluation.cfg -mode zero_server
} 2>&1 | tee >(watchdog "Worker Disconnection|^Failed to|Segmentation fault|Killed|Aborted|^[A-Za-z.]+Error") | colorize OUT_TRAIN &
PID[$!]=server
sleep 5
if ! ps -p $! >/dev/null; then
    log ERR "Failed to start zero server"
    exit 1
fi

# launch sp worker
{
    $launch scripts/zero-worker.sh $game $(hostname) $zero_server_port sp -b $zero_num_parallel_games -c $zero_num_threads -g ${CUDA_VISIBLE_DEVICES//,/} -conf_str $conf_str
} 2>&1 | tee ${eval_dir}/sp.log | tee >(watchdog "^Failed to|Segmentation fault|Killed|Aborted|^[A-Za-z.]+Error") >/dev/null & # | colorize OUT_TRAIN_SP &
PID[$!]=sp
sleep 1
if ! ps -p $! >/dev/null; then
    log ERR "Failed to start sp worker"
    exit 1
fi

# wait for the evaluation to finish
trap 'eval "log() { echo -en \"\r\" >&2; $(type log | tail -n+3); echo -en \"\r\" >&2; }"' SIGUSR1 # workaround for exec -it issue
wait -n
ls $eval_dir/sgf/*.sgf | sort -V | xargs cat > ${eval_dir}/evaluation.sgf
if [[ $(wc -l < ${eval_dir}/evaluation.sgf) == $zero_num_evaluation_games ]]; then
    log g "Evaluation successfully completed!"
    rm -r $eval_dir/sgf
    exit 0
else
    log ERR "Evaluation incomplete!"
    exit 1
fi
