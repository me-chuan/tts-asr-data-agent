#!/usr/bin/env bash
# Shared VC submission and payload helpers. Source from a strict-mode wrapper.
TTT_ROOT="${TTT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$TTT_ROOT/configs/local.env" ] && . "$TTT_ROOT/configs/local.env"
TTT_HOME="${TTT_HOME:-${HOME:-/root}}"
: "${RSI_ROOT:=$TTT_HOME/rsi/RSI-sure-tagger-base}"
: "${RSI_MODELS_ROOT:=$TTT_HOME/rsi/models}"
: "${RSI_CODE_ROOT:=$TTT_HOME/rsi/code}"
: "${RSI_OPENASR_ROOT:=$RSI_CODE_ROOT/hf_openasr}"
: "${RSI_DATA_ROOT:=$TTT_HOME/rsi/data}"
: "${DOTS_REPO:=$TTT_HOME/rsi/dots-tts}"
: "${RSI_PYTHON:=python3}"
: "${RSI_REGISTRY:=localhost}"
export TTT_ROOT TTT_HOME RSI_ROOT RSI_MODELS_ROOT RSI_CODE_ROOT RSI_OPENASR_ROOT
export RSI_DATA_ROOT DOTS_REPO RSI_PYTHON RSI_REGISTRY
VC_PARTITION=${VC_PARTITION:-pdgpu-k100}
VC_PROJECT=${VC_PROJECT:-asr-data}
VC_IMAGE=${VC_IMAGE:-${RSI_REGISTRY}/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel}
VC_ENABLE_RDMA=${VC_ENABLE_RDMA:-0}
VC_POLL_SEC=${VC_POLL_SEC:-15}
VC_TIMEOUT_SEC=${VC_TIMEOUT_SEC:-14400}
vc_prefix=(env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY vc)
vc_cmd() {
    "${vc_prefix[@]}" "$@"
}
vc_die() { echo "$*" >&2; exit 2; }
# Set the named CLI fields (hyphenated options become underscored variables).
vc_parse() {
    local fields=$1 key name
    declare -A _seen=()
    shift
    while (($#)); do
        key=${1#--}; name=${key//-/_}
        [[ $1 == --* && " $fields " == *" $key "* && -n ${2:-} && $2 != --* ]] || vc_die "Unexpected or incomplete option: $1"
        [[ ! ${_seen[$key]+seen} ]] || vc_die "Duplicate option: $1"
        _seen[$key]=1
        printf -v "$name" '%s' "$2"; shift 2
    done
    for key in $fields; do [[ ${_seen[$key]+seen} ]] || vc_die "Missing --$key"; done
}
vc_require_writable_mount() {
    [[ ${VC_DRY_RUN:-0} != 1 ]] || return 0
    local path ancestor
    path=$(realpath -m -- "$1") || vc_die "Cannot resolve: $1"
    case "$path" in
        "$TTT_ROOT"/*|"$RSI_ROOT"/*) ;;
        *) vc_die "Not inside writable VC mount: $path" ;;
    esac
    ancestor=$path
    while [[ ! -e $ancestor ]]; do ancestor=$(dirname -- "$ancestor"); done
    [[ -d $ancestor && -w $ancestor && -x $ancestor ]] || vc_die "Not writable: $ancestor"
}
# Freeze values into the shared payload: --nopassenv must not change the run.
vc_payload() {
    local path=$1; shift
    { echo '#!/usr/bin/env bash'; echo 'set -euo pipefail'; declare -p "$@"; declare -f payload; echo payload; } > "$path"
}
vc_node_rank() {
    local host rank=${NODE_RANK:-${RANK:-}}
    if [[ $1 == 1 ]]; then echo 0; return; fi
    if [[ -z $rank ]]; then
        host=$(hostname -s)
        if [[ $host =~ -master-0$ ]]; then rank=0; elif [[ $host =~ -worker-([0-9]+)$ ]]; then rank=$((10#${BASH_REMATCH[1]} + 1)); fi
    fi
    [[ $rank =~ ^(0|[1-9][0-9]*)$ ]] && ((rank < $1)) || return 1
    echo "$rank"
}
vc_submit_and_wait() (
    set -euo pipefail
    local job=$1 work payload_script nodes=$3 gpus=$4 cpus=$5 mem=$6
    local runner cmd src mode dest start remaining status
    for n in "$nodes" "$gpus" "$cpus" "$VC_POLL_SEC" "$VC_TIMEOUT_SEC"; do [[ $n =~ ^[1-9][0-9]*$ ]] || vc_die "Invalid resource/time: $n"; done
    mkdir -p -- "$2"; work=$(realpath "$2"); payload_script=$(realpath -e "$7"); runner=$work/vc_runner.sh
    rm -f -- "$work"/VC_JOB_{DONE,FAILED}.json "$work"/.vc-node-*.done
    {
        echo '#!/usr/bin/env bash'; echo 'set -euo pipefail'; declare -p work payload_script nodes VC_TIMEOUT_SEC TTT_HOME; declare -f vc_node_rank
        cat <<'RUNNER'
export HOME=$TTT_HOME
started=$(date -u +%FT%TZ); start=$SECONDS
finish() {
    local rc=$? marker=FAILED tmp
    trap - EXIT
    if ((rc == 0)); then
        ((VC_NODE_RANK == 0)) || exit 0
        for ((i=1;i<nodes;i++)); do
            while [[ ! -f $work/.vc-node-$i.done ]]; do
                if [[ -f $work/VC_JOB_FAILED.json ]] || ((SECONDS-start >= VC_TIMEOUT_SEC)); then rc=1; break 2; fi
                sleep 1
            done
        done
    fi
    ((rc != 0)) || marker=DONE
    tmp=$(mktemp "$work/.marker.XXXXXX")
    printf '{"exit_code":%d,"elapsed_sec":%d,"started_at":"%s","finished_at":"%s"}\n' "$rc" "$((SECONDS-start))" "$started" "$(date -u +%FT%TZ)" > "$tmp"
    mv -f -- "$tmp" "$work/VC_JOB_$marker.json"; exit "$rc"
}
trap finish EXIT
VC_NODE_RANK=$(vc_node_rank "$nodes"); export VC_NODE_RANK
bash "$payload_script" 2>&1 | tee -a "$work/vc_job.log"
touch "$work/.vc-node-$VC_NODE_RANK.done"
RUNNER
    } > "$runner"
    printf -v cmd 'bash %q' "$runner"
    local -a args=(submit --type pytorch --partition "$VC_PARTITION" --project "$VC_PROJECT" --image "$VC_IMAGE" --job "$job" --num-task "$nodes" --gpu-per-task "$gpus" --cpu-per-task "$cpus" --mem-per-task "$mem" --enable-rdma "$VC_ENABLE_RDMA" --dir "$work")
    local -a roots=()
    read -r -a roots <<< "${VC_MOUNT_ROOTS:-$TTT_ROOT $RSI_ROOT $RSI_MODELS_ROOT $RSI_CODE_ROOT}"
    for src in "${roots[@]}"; do
        [[ -n $src ]] || continue
        mode=:ro; [[ $src != "$TTT_ROOT" ]] || mode=''
        args+=(--volume "$src:$src$mode")
        if [[ -n ${VC_MOUNT_PREFIX:-} ]]; then
            args+=(--volume "${VC_MOUNT_PREFIX}${src}:${src}${mode}")
        fi
    done
    args+=(--nopassenv --cmd "$cmd")
    { printf '%q ' "${vc_prefix[@]}" "${args[@]}"; echo; } > "$work/vc_submit_cmd.txt"
    if [[ ${VC_DRY_RUN:-0} == 1 ]]; then echo "Dry run: $work/vc_submit_cmd.txt"; return 0; fi
    vc_cmd "${args[@]}" 2>&1 | tee "$work/vc_submit.log"
    start=$SECONDS
    while :; do
        [[ ! -f $work/VC_JOB_FAILED.json ]] || return 1
        [[ ! -f $work/VC_JOB_DONE.json ]] || return 0
        remaining=$((VC_TIMEOUT_SEC - SECONDS + start)); if ((remaining <= 0)); then
            echo "Warning: timeout; attempting cancellation of $job" >&2
            vc_cmd delete --job "$job" || true
            return 124
        fi
        if status=$(timeout "$remaining" bash -c "$(declare -p vc_prefix; declare -f vc_cmd)"$'\nvc_cmd list -j "$1"' _ "$job" 2>/dev/null); then
            if grep -Eq '(^|[[:space:]|])(Failed|Error|Canceled|Killed|Terminated|Aborted)([[:space:]|]|$)' <<< "$status"; then echo "$status" >&2; return 1; fi
        fi
        remaining=$((VC_TIMEOUT_SEC - SECONDS + start)); ((remaining > 0)) || continue
        sleep "$((remaining < VC_POLL_SEC ? remaining : VC_POLL_SEC))"
    done
)
