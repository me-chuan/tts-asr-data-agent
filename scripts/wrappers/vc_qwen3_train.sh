#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
source "$here/vc_common.sh"
vc_parse 'base-checkpoint train-jsonl output-dir run-id' "$@"
base_checkpoint=$(realpath -m "$base_checkpoint"); train_jsonl=$(realpath -m "$train_jsonl")
vc_require_writable_mount "$output_dir"
mkdir -p -- "$output_dir"; output_dir=$(realpath "$output_dir")
mkdir -- "$output_dir/.train_lock" || vc_die "Training attempt locked: $output_dir"
trap 'rmdir "$output_dir/.train_lock" 2>/dev/null || true' EXIT
# Never certify a checkpoint from a prior training attempt.
if compgen -G "$output_dir/checkpoint-*" >/dev/null || [[ -e $output_dir/TRAINING_COMPLETE.json || -L $output_dir/TRAINING_COMPLETE.json ]]; then
    vc_die "Refusing output directory with existing training artifacts: $output_dir"
fi
work=$(mktemp -d "$output_dir/vc-train-XXXXXXXX")
job="train-${work##*-}"; job=${job,,}
repo=$(realpath "$here/../..")
nodes=${TRAIN_NNODES:-1}; gpus=${TRAIN_GPUS_PER_NODE:-4}
lr=${TRAIN_LR:-2e-6}; epochs=${TRAIN_EPOCHS:-1}; strategy=${TRAIN_SAVE_STRATEGY:-epoch}
batch=${TRAIN_BATCH_SIZE:-1}; accum=${TRAIN_GRAD_ACC:-4}; steps=${TRAIN_SAVE_STEPS:-200}; limit=${TRAIN_SAVE_TOTAL_LIMIT:-2}
eval_file=${TRAIN_EVAL_FILE:-}
if [[ -z $eval_file ]]; then
    # The released trainer hardcodes eval_strategy=steps and refuses to start
    # without an eval dataset. Two training rows satisfy the constructor while
    # eval_steps=200 keeps the single-epoch run from actually scoring them.
    eval_file="$work/eval_smoke.jsonl"
    head -n 2 "$train_jsonl" > "$eval_file"
fi
payload() {
    # Qwen3-ASR finetuning plus this repo and the RSI py311 support paths
    # (pipeline/librosa.py shim, kaldialign/rapidfuzz/regex).
    export PYTHONPATH="$RSI_CODE_ROOT/Qwen3-ASR:$repo:$RSI_ROOT/pipeline:$RSI_ROOT/runtime/rsi_cpu_py311${PYTHONPATH:+:$PYTHONPATH}"
    echo "Training $run_id"
    local -a dist=(--standalone)
    if ((nodes > 1)); then
        dist=(--nnodes="$nodes" --node_rank="$VC_NODE_RANK" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}")
    fi
    python3 -c 'import tts_asr_agent, kaldialign, soundfile, soxr'
    exec python3 -m torch.distributed.run "${dist[@]}" --nproc_per_node="$gpus" \
        "$RSI_CODE_ROOT/Qwen3-ASR/finetuning/qwen3_asr_sft.py" --model_path "$base_checkpoint" \
        --train_file "$train_jsonl" --eval_file "$eval_file" --output_dir "$output_dir" --batch_size "$batch" \
        --grad_acc "$accum" --lr "$lr" --epochs "$epochs" --save_strategy "$strategy" \
        --save_steps "$steps" --save_total_limit "$limit"
}
vc_payload "$work/payload.sh" nodes gpus lr epochs strategy batch accum steps limit base_checkpoint train_jsonl output_dir run_id repo eval_file RSI_CODE_ROOT RSI_ROOT
vc_submit_and_wait "$job" "$work" "$nodes" "$gpus" "${TRAIN_CPU_PER_TASK:-32}" "${TRAIN_MEM_PER_TASK:-192G}" "$work/payload.sh"
[[ ${VC_DRY_RUN:-0} != 1 ]] || exit 0
/usr/bin/python3 - "$output_dir" "$work" "$job" "$((nodes*gpus))" "$lr" "$epochs" "$strategy" <<'PY'
import json
import os
import re
import sys
import tempfile
from pathlib import Path

root, work = map(Path, sys.argv[1:3])
job, cards, lr, epochs, strategy = sys.argv[3:]
checkpoints = []
for path in root.iterdir():
    match = re.fullmatch(r'checkpoint-(\d+)', path.name)
    if match:
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != root:
            raise ValueError(f'unsafe checkpoint: {path}')
        checkpoints.append((int(match[1]), path))
if not checkpoints:
    raise SystemExit(f'no checkpoint in {root}')
checkpoint = max(checkpoints)[1]
wall = json.loads((work / 'VC_JOB_DONE.json').read_text())['elapsed_sec']
receipt = dict(status='complete', checkpoint_path=checkpoint.name, gpu_hours=wall*int(cards)/3600,
               wall_time_sec=wall, num_gpus=int(cards), lr=float(lr), epochs=float(epochs),
               save_strategy=strategy, vc_job_name=job)
for directory in (checkpoint, root):
    with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as file:
        try:
            json.dump(receipt, file, allow_nan=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, directory / 'TRAINING_COMPLETE.json')
        finally:
            Path(file.name).unlink(missing_ok=True)
PY
