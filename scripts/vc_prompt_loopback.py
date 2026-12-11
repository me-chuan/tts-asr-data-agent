#!/usr/bin/python3
"""Synthesize and ASR-verify planner candidates before the round plan freezes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tts_asr_agent._json_io import atomic_text
from tts_asr_agent.asr_normalizer import normalize_for_asr_scoring
from tts_asr_agent.audio import file_hash
from tts_asr_agent.backends import CommandASRBackend
from vc_tier2_worker import probe_verifier, verifier_command


def _tokens(text):
    # Match the delivery gate (contractions, numbers, filler handling) so the
    # loopback does not reject audio merely because Whisper writes "it's".
    return normalize_for_asr_scoring(text, 'en').split()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--candidates-json', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--refs-manifest', required=True, type=Path)
    parser.add_argument('--whisper-python', required=True)
    parser.add_argument('--whisper-model', required=True)
    parser.add_argument('--dots-checkpoint', required=True)
    parser.add_argument('--voice-count', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-id', default='prompt-loopback')
    args = parser.parse_args(argv)
    if args.voice_count < 1:
        raise SystemExit('--voice-count must be positive')
    candidates = json.loads(args.candidates_json.read_text(encoding='utf-8'))['candidates']
    refs = json.loads(args.refs_manifest.read_text(encoding='utf-8'))['refs'][:args.voice_count]
    if not refs:
        raise SystemExit('no reference voices in manifest')
    output = args.output_dir.expanduser().resolve()
    (output / 'audio').mkdir(parents=True, exist_ok=True)

    command, env = verifier_command(Path(args.whisper_python), Path(args.whisper_model))
    probe_verifier(command, env)
    asr = CommandASRBackend(command, timeout_sec=300, env=env)

    from dots_tts.runtime import DotsTtsRuntime
    from dots_tts.utils.util import seed_everything
    from kaldialign import edit_distance
    import soundfile as sf

    started = time.monotonic()
    runtime = DotsTtsRuntime.from_pretrained(args.dots_checkpoint, precision='bfloat16',
                                             max_generate_length=220)
    print(f'[loopback] runtime ready in {time.monotonic() - started:.1f}s; '
          f'{len(candidates)} candidates, {len(refs)} voices', flush=True)
    with atomic_text(output / 'loopback.jsonl') as out:
        for index, candidate in enumerate(candidates):
            reference = refs[index % len(refs)]
            seed = (args.seed + index) % 2**32
            request_started = time.monotonic()
            seed_everything(seed)
            result = runtime.generate(
                text=candidate['text'], prompt_audio_path=reference['wav'],
                prompt_text=reference.get('transcript'), language='en',
                num_steps=10, speaker_scale=1.5)
            wav = output / 'audio' / f"{candidate['candidate_id']}.wav"
            sf.write(str(wav), result['audio'].float().cpu().squeeze().numpy(), result['sample_rate'])
            hypothesis = asr.transcribe(str(wav), language='en')
            counts = edit_distance(tuple(_tokens(candidate['text'])), tuple(_tokens(hypothesis)),
                                   merge_compounds=True)
            accuracy = 1.0 - counts['total'] / max(1, counts['ref_len'])
            duration = result['audio'].shape[-1] / result['sample_rate']
            record = dict(
                candidate_id=candidate['candidate_id'], text=candidate['text'],
                audio_path=str(wav), audio_sha256=file_hash(str(wav)),
                asr_transcript=hypothesis, word_accuracy=round(accuracy, 6),
                wer=round(counts['err_rate'], 6), duration_sec=round(duration, 3),
                seed=seed, voice=reference.get('speaker_id'),
                verifier_model=Path(args.whisper_model).name,
                verifier_model_path=str(args.whisper_model),
                elapsed_sec=round(time.monotonic() - request_started, 1),
            )
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
            out.flush()
            print(f"[loopback] {index + 1}/{len(candidates)} {candidate['candidate_id']} "
                  f"acc={accuracy:.3f} dur={duration:.2f}s voice={reference.get('speaker_id')}",
                  flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
