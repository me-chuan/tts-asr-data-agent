#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
source "$here/vc_common.sh"
VC_IMAGE="${LOOPBACK_IMAGE:-${RSI_REGISTRY:-localhost}/hpc/ai_asr-fireredaudio-torch211-py310:v1}"
vc_parse 'candidates-json output-dir refs-manifest whisper-python whisper-model dots-checkpoint voice-count run-id' "$@"
candidates_json=$(realpath -m "$candidates_json")
output_dir=$(realpath -m "$output_dir")
refs_manifest=$(realpath -m "$refs_manifest")
vc_require_writable_mount "$output_dir"
mkdir -p -- "$output_dir"
repo=$(realpath "$here/../..")
[[ -f $candidates_json ]] || vc_die "Missing candidates JSON: $candidates_json"
[[ -f $refs_manifest ]] || vc_die "Missing reference manifest: $refs_manifest"
work=$(mktemp -d "$output_dir/vc-loopback-XXXXXXXX")
job="loopback-${work##*-}"; job=${job,,}
payload() {
    export HOME=$TTT_HOME
    export LD_LIBRARY_PATH="/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}"
    export DOTS_TTS_PRECISION="${DOTS_TTS_PRECISION:-bfloat16}"
    export PYTHONPATH="$DOTS_REPO/src:$repo:$repo/outputs/_shared_augment/py310:${PYTHONPATH:-}"
    local candidate
    for candidate in "$DOTS_REPO/.venv-k100/bin/python" "$(command -v python3 || true)" /usr/bin/python3; do
        if [[ -x $candidate ]] && "$candidate" -c 'import torch, dots_tts, tts_asr_agent, kaldialign, soundfile, soxr; assert torch.cuda.is_available()'; then
            exec "$candidate" "$repo/scripts/vc_prompt_loopback.py" \
                --candidates-json "$candidates_json" --output-dir "$output_dir" \
                --refs-manifest "$refs_manifest" --whisper-python "$whisper_python" \
                --whisper-model "$whisper_model" --dots-checkpoint "$dots_checkpoint" \
                --voice-count "$voice_count" --run-id "$run_id"
        fi
    done
    echo 'No GPU-capable Dots interpreter' >&2; return 1
}
vc_payload "$work/payload.sh" candidates_json output_dir refs_manifest whisper_python whisper_model dots_checkpoint voice_count run_id repo TTT_HOME DOTS_REPO
vc_submit_and_wait "$job" "$work" 1 1 "${LOOPBACK_CPU:-12}" "${LOOPBACK_MEM:-64G}" "$work/payload.sh"
