#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
source "$here/vc_common.sh"
vc_parse 'checkpoint manifest output-jsonl' "$@"
checkpoint=$(realpath -m "$checkpoint"); manifest=$(realpath -m "$manifest")
output_jsonl=$(realpath -m "$output_jsonl")
rsi=$RSI_ROOT
qwen=$RSI_CODE_ROOT/Qwen3-ASR
base=$(realpath -m "${OFFICIAL_BASE_CHECKPOINT:-$RSI_MODELS_ROOT/Qwen3-ASR-1.7B}")
cache=${BASE_DEV74K_PREDICTIONS:-$rsi/runs/qwen3_base_dev74617_8dcu_20261130/report/predictions.jsonl.gz}
out_parent=$(dirname "$output_jsonl")
mkdir -p -- "$out_parent"
shared_path() { [[ $1 == "$TTT_ROOT"/* ]]; }
root=${EVAL_WORK_DIR:-$out_parent}
if [[ -z ${EVAL_WORK_DIR:-} ]] && ! shared_path "$root"; then
    root=$TTT_ROOT/outputs/_vc_eval_work
fi
root=$(realpath -m -- "$root")
# Convert on the submission host, then rename within the destination filesystem.
publish() (
    stage=$(mktemp -d -- "$out_parent/.vc-publish-XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    "${convert[@]}" --output-jsonl "$stage/${output_jsonl##*/}" --predictions "$@"
    mv -fT -- "$stage/${output_jsonl##*/}" "$output_jsonl"
)
convert=(/usr/bin/python3 "$here/convert_rsi_eval_predictions.py" --dev-manifest "$manifest")
if [[ -n ${TEST_METADATA:-} ]]; then convert+=(--test-metadata "$TEST_METADATA"); fi
if [[ $(realpath -m -- "$checkpoint") == "$(realpath -m -- "$base")" && -f $cache ]]; then
    digest=$(sha256sum < "$manifest")
    if [[ ${digest%% *} == "${OFFICIAL_SURE_DEV74K_SHA256:-abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690}" ]]; then
        predictions_digest=$(sha256sum < "$cache")
        [[ ${predictions_digest%% *} == "${BASE_DEV74K_PREDICTIONS_SHA256:-1913e4d278c12c3899d55cbf7ca8708f63c2873bf4346148fb81e164d50d1415}" ]] || vc_die 'Base predictions SHA-256 mismatch'
        if [[ ${VC_DRY_RUN:-0} == 1 ]]; then
            mkdir -p -- "$root"
            work=$(mktemp -d "$root/vc-cache-XXXXXXXX")
            echo '# BASE_CACHE_FAST_PATH' > "$work/vc_submit_cmd.txt"
            exit 0
        fi
        publish "$cache"
        exit 0
    fi
fi
vc_require_writable_mount "$root"
nodes=${EVAL_NNODES:-1}; gpus=${EVAL_GPUS_PER_NODE:-4}
mkdir -p -- "$root"
job="eval-$(/usr/bin/python3 -c 'import uuid; print(uuid.uuid4().hex[:16])')"
work=$root/$job
mkdir -- "$work"
mkdir -- "$work/shards"
payload() {
    export PYTHONPATH="$rsi/pipeline:$qwen"
    local -a pids=()
    local local_rank rank pid failed=0
    for ((local_rank=0;local_rank<gpus;local_rank++)); do
        rank=$((VC_NODE_RANK*gpus + local_rank))
        HIP_VISIBLE_DEVICES=$local_rank CUDA_VISIBLE_DEVICES=$local_rank \
            python3 "$rsi/pipeline/qwen3_rsi_test_decode.py" --model "$checkpoint" \
            --manifest "$manifest" --rank "$rank" --world-size "$((nodes*gpus))" \
            --output "$work/shards/pred.rank${rank}.jsonl" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
vc_payload "$work/payload.sh" rsi qwen checkpoint manifest work nodes gpus
vc_submit_and_wait "$job" "${work}" "$nodes" "$gpus" "${EVAL_CPU_PER_TASK:-32}" "${EVAL_MEM_PER_TASK:-192G}" "$work/payload.sh"
[[ ${VC_DRY_RUN:-0} != 1 ]] || exit 0
shards=()
for ((i=0;i<nodes*gpus;i++)); do shards+=("$work/shards/pred.rank$i.jsonl"); done
publish "${shards[@]}"
