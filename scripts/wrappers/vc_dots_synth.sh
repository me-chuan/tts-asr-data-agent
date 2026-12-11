#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
source "$here/vc_common.sh"
VC_IMAGE="${SYNTH_IMAGE:-${RSI_REGISTRY:-localhost}/hpc/ai_asr-fireredaudio-torch211-py310:v1}"
vc_parse 'plan-json output-dir run-id' "$@"
plan_json=$(realpath -m "$plan_json")
vc_require_writable_mount "$output_dir"
mkdir -p -- "$output_dir"; output_dir=$(realpath "$output_dir")
repo=$(realpath "$here/../..")
if [[ ${VC_DRY_RUN:-0} != 1 && ! -f $repo/scripts/vc_tier2_worker.py ]]; then
    vc_die "Missing Tier 2 worker: $repo/scripts/vc_tier2_worker.py"
fi
work=$(mktemp -d "$output_dir/vc-synth-XXXXXXXX")
job="synth-${work##*-}"; job=${job,,}
payload() {
    export HOME=$TTT_HOME
    export LD_LIBRARY_PATH="/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}"
    export DOTS_TTS_PRECISION="${DOTS_TTS_PRECISION:-bfloat16}"
    # Shared audiomentations target dir (kept outside .venv-k100); optional.
    export PYTHONPATH="$DOTS_REPO/src:$repo:$repo/outputs/_shared_augment/py310:${PYTHONPATH:-}"
    local candidate
    for candidate in "$DOTS_REPO/.venv-k100/bin/python" "$(command -v python3 || true)" /usr/bin/python3; do
        if [[ -x $candidate ]] && "$candidate" -c 'import torch, dots_tts, loguru, transformers, tts_asr_agent, kaldialign, soundfile, soxr; assert torch.cuda.is_available()'; then
            export DOTS_TTS_PYTHON="$candidate"
            printf 'DOTS_TTS_PYTHON=%s\n' "$DOTS_TTS_PYTHON"
            "$candidate" - <<'AUGPRE'
try:
    import audiomentations
    print(f'AUGMENT audiomentations={audiomentations.__version__}', flush=True)
except Exception as exc:  # clean-only fallback; worker logs augmentation_active=false
    print(f'AUGMENT unavailable: {type(exc).__name__}: {exc}', flush=True)
AUGPRE
            "$candidate" - "$plan_json" <<'PREFLIGHT'
import json, os, subprocess, sys
from pathlib import Path
plan = Path(sys.argv[1])
config = json.loads(plan.read_text())
if config.get('require_augmentation'):
    try:
        import audiomentations
    except Exception as exc:
        raise SystemExit(f'augmentation is required but audiomentations is unavailable: {exc}')
    assets = Path(config.get('assets_root', '')).expanduser()
    if not assets.is_dir():
        raise SystemExit(f'augmentation is required but assets_root is missing: {assets}')
    print(f"Augmentation required: audiomentations {audiomentations.__version__}", flush=True)
binary, model = (Path(config[k]).expanduser() for k in ('whisper_python', 'whisper_model'))
if not binary.is_file() or not os.access(binary, os.X_OK):
    raise SystemExit(f'Missing or non-executable Whisper verifier binary={binary} realpath={os.path.realpath(binary)}')
if not model.exists():
    raise SystemExit(f'Missing Whisper verifier model={model} realpath={os.path.realpath(model)}')
# Pin the venv site-packages explicitly: container images may shadow
# /usr/bin/python3 with an interpreter that cannot see the venv prefix.
sites = [str(p) for p in binary.parent.parent.glob('lib/python*/site-packages')]
env = {**os.environ, 'PYTHONPATH': os.pathsep.join([*sites, os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep)}
probe = subprocess.run([str(binary), '-c', 'import faster_whisper'], env=env, capture_output=True, text=True)
if probe.returncode:
    raise SystemExit(f'Whisper verifier import failed: {(probe.stderr or probe.stdout).strip()[-1200:]}')
print('Whisper verifier preflight ok', flush=True)
PREFLIGHT
            exec "$candidate" "$repo/scripts/vc_tier2_worker.py" --plan-json "$plan_json" \
                --output-dir "$output_dir" --run-id "$run_id"
        fi
    done
    echo 'No GPU-capable Dots interpreter' >&2; return 1
}
vc_payload "$work/payload.sh" plan_json output_dir run_id repo TTT_HOME DOTS_REPO
vc_submit_and_wait "$job" "$work" 1 "${SYNTH_GPUS:-1}" "${SYNTH_CPU:-12}" "${SYNTH_MEM:-64G}" "$work/payload.sh"
