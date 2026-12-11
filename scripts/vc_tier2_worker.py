#!/usr/bin/python3
"""Production Tier 2 voice-correction synthesis, export, and blind-audit worker."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_asr_agent._json_io import atomic_text, read_jsonl
from tts_asr_agent.audit import BlindAuditKit
from tts_asr_agent.backends import CommandASRBackend, InProcessDotsTTSBackend, MockASRBackend, MockTTSBackend
from tts_asr_agent.controller import BatchDeliveryController
from tts_asr_agent.exporters import Qwen3ASRExporter
from tts_asr_agent.models import BatchPlan, ConditionProfile, DatasetPolicy, SampleSpec
from tts_asr_agent.pipeline import PipelineRunner
from tts_asr_agent.preflight import prepare_sample
from tts_asr_agent.split_registry import GlobalSplitRegistry, _cache_metadata_hashes, _manifest_keys
from tts_asr_agent.audio import compute_pcm_float32_sha256, file_hash, read_wav
from tts_asr_agent.text import TextVerifier


def _path(value, base):
    p = Path(value).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def _literal_path(value, base):
    """Absolute path without following symlinks (needed for venv interpreters)."""
    p = Path(value).expanduser()
    return Path(os.path.abspath((base / p) if not p.is_absolute() else p))


def _register_holdouts(registry, config):
    audit, metadata, dev = (Path(config[key]).expanduser().resolve() for key in
                            ('test_audit_manifest', 'test_metadata', 'dev_manifest'))
    digests = {path: file_hash(str(path)) for path in (audit, metadata, dev)}
    def registered(db, path, split):
        return db.execute('SELECT 1 FROM split_protected_manifests WHERE manifest_sha256=? AND split=?',
                          (digests[path], split)).fetchone() is not None

    with registry._transaction() as db:
        missing = [path for path in (audit, metadata) if not registered(db, path, 'test')]
    for path in missing:
        registry.import_holdout_manifest(path, split='test', metadata_path=metadata if path == audit else None,
                                         use_precomputed_hashes=True)
    with registry._transaction(write=True) as db:
        scan_dev = not registered(db, dev, 'dev')
        precomputed_pcm, precomputed_audio = {}, {}
        for path in (audit, metadata):
            if not scan_dev and path not in missing:
                continue
            for row in read_jsonl(path):
                if path == metadata:
                    _cache_metadata_hashes(row, precomputed_pcm, precomputed_audio)
                if row.get('audio_sha256'):
                    registry.claim_in_transaction(db, {'reference_audio_hash': {row['audio_sha256'].lower()}}, 'test', str(path))

        if not scan_dev:
            return
        count = 0
        for count, row in enumerate(read_jsonl(dev), 1):
            keys = _manifest_keys(row, dev.parent, use_precomputed_hashes=True,
                                  precomputed_pcm=precomputed_pcm, precomputed_audio=precomputed_audio)
            if row.get('audio_sha256'):
                keys['reference_audio_hash'].add(row['audio_sha256'].lower())
            pairs = registry.identity_pairs(keys)
            if not pairs:
                raise ValueError(f'{dev}: dev row has no protectable identity')
            hits = registry._conflicts(db, pairs, 'dev')
            test_keys = {(hit.kind, hit.key) for hit in hits if hit.existing_split == 'test'}
            # A Test utterance may expose extra aliases in Dev. Protect those
            # as Test too. Shared speakers/text alone do not make it the same row.
            split = 'test' if any(kind in {'sample_id', 'canonical_path', 'reference_audio_hash', 'pcm_float32_sha256'} for kind, _ in test_keys) else 'dev'
            remaining = {}
            for kind, key in pairs:
                if (kind, key) not in test_keys:
                    remaining.setdefault(kind, set()).add(key)
            if remaining:
                registry.claim_in_transaction(db, remaining, split, str(dev))
        db.execute('INSERT INTO split_protected_manifests VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)',
                   (digests[dev], str(dev), 'dev', 'holdout', count))


def _speaker_key(row, audio_path):
    for field in ('speaker_id', 'speaker', 'spk_id'):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    match = re.search(r'(\d{3,})-(\d+)-(\d+)\.wav$', str(audio_path))
    if match:
        return match.group(1)
    value = row.get('sample_id')
    if isinstance(value, str) and value.strip():
        return value.strip()
    return str(Path(audio_path).parent)


def _anchors(source, output, registry, target, per_speaker_cap=1):
    """Stream at most target safe full-file anchors, stratified by speaker.

    The GT pool starts with a long contiguous LibriSpeech speaker block, so a
    plain first-N selection produced 54 anchors from a single speaker. Cap the
    per-speaker count and skip repeats before hashing so 54 anchors cover many
    speakers at negligible cost.
    """
    import wave
    from collections import Counter
    accepted = 0
    counts = Counter()
    with atomic_text(output) as out:
        for row in read_jsonl(source):
            if accepted >= target:
                break
            row = dict(row)
            if 'split' in row and row['split'] != 'train':
                continue
            audio = row.get('audio_path') or row.get('audio')
            if not audio:
                continue
            audio_path = _path(audio, Path(source).resolve().parent)
            speaker = _speaker_key(row, audio_path)
            if counts[speaker] >= per_speaker_cap:
                continue
            if not audio_path.is_file():
                continue
            try:
                with wave.open(str(audio_path), 'rb') as wav:
                    frames = wav.getnframes()
                    end = row.get('end_sample_16k', frames)
                    if (row.get('audio_container') is not None or wav.getframerate() != 16000
                            or row.get('start_sample_16k', 0) != 0
                            or type(end) is not int or abs(end - frames) > 160):
                        continue
                    # Stage tolerated timestamp rounding as an exact whole-file span.
                    row['end_sample_16k'] = frames
                    duration = frames / wav.getframerate()
                if not .2 <= duration <= 30:
                    continue
                digest = compute_pcm_float32_sha256(audio_path, require_16k=True)
            except (OSError, ValueError, EOFError, wave.Error):
                continue
            text = next((v.strip() for k in ('training_transcript', 'text', 'reference')
                         if isinstance(v := row.get(k), str) and v.strip()), '')
            text = text.removeprefix('language English<asr_text>').strip()
            if not text:
                continue
            ids = _manifest_keys(row, Path(source).resolve().parent)
            ids['canonical_path'].add(str(audio_path))
            ids['pcm_float32_sha256'].add(digest)
            if registry.check_identities(ids, 'train'):
                continue
            row.update(audio_path=str(audio_path), audio=str(audio_path), training_transcript=text,
                       transcript=text, split='train', duration_sec=duration)
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            registry.register_identities(ids, 'train', f'real-anchor:{source}')
            counts[speaker] += 1
            accepted += 1
    print(f'[tier2] staged {accepted} real anchors across {len(counts)} speakers', flush=True)
    return accepted


_STOPWORDS = frozenset(
    'a an the and or but if then than that this these those i me my we our you your he she '
    'it its they them their is are was were be been being am do does did have has had of to '
    'in on at for with from by as so not no yes can will would should could may might must'.split())
# Curated, TTS-safe business vocabulary. Diagnostic confusion pairs are almost
# always function-word deletions ("and -> _eps"), so sentences are built from
# whole templates that contain those function words naturally instead of
# substituting raw tokens into a grammatical slot.
_TOPICS = ('revenue', 'margin', 'guidance', 'outlook', 'quarter', 'report', 'growth',
           'demand', 'market', 'forecast', 'performance', 'business', 'customer',
           'service', 'product', 'price', 'cost', 'team', 'data', 'pipeline', 'budget')
_ADJECTIVES = ('strong', 'steady', 'clear', 'solid', 'good', 'weak', 'flat', 'positive', 'stable', 'mixed')
_VERBS = ('review', 'share', 'discuss', 'check', 'confirm', 'measure', 'track')
_MONTHS = ('March', 'April', 'May', 'June', 'July', 'August')
# Every template is 6-12 words, contains only letters/spaces/punctuation, and
# together they cover each function word seen in the diagnostic confusion pairs.
_TEMPLATES = (
    'The {t1} is {adj} today and the {t2} still looks {adj2} now.',
    'I think the {t1} is {adj} and we can {verb} it soon.',
    'We reviewed the {t1} and it is {adj} for the {t2}.',
    'The {t1} of the {t2} is {adj} and we all know it.',
    'You can see the {t1} in the {t2} and the {t3} too.',
    'It is the {t1} or the {t2} that we {verb} in {month}.',
    'The {t1} is in the {t2} and we {verb} it again today.',
    'I know the {t1} is {adj} and the {t2} is {adj2} today.',
    'We plan to {verb} the {t1} and the {t2} is {adj} now.',
)


def _confusion_terms(pairs):
    """Keep human-readable content words from confusion pairs; drop _eps junk."""
    terms = []
    for pair in pairs:
        if isinstance(pair, dict):
            values = (pair.get(key, '') for key in ('reference_token', 'hypothesis_token', 'reference', 'hypothesis'))
        elif isinstance(pair, (list, tuple)):
            values = pair
        else:
            values = (pair,)
        for value in values:
            token = str(value).strip().casefold()
            if re.fullmatch(r'[a-z]{3,}', token) and token not in _STOPWORDS:
                terms.append(token)
    return list(dict.fromkeys(terms))


def prompt_sentences(pairs, domain, target, seed=0):
    """Build deterministic, natural, TTS-safe prompts (6-12 words, no digits)."""
    del domain, seed  # reserved for future domain-conditioned selection
    if type(target) is not int or target < 1:
        raise ValueError('target must be a positive integer')
    topics = list(dict.fromkeys(_confusion_terms(pairs) + list(_TOPICS)))
    sentences, seen = [], set()
    for i in range(target * 100):
        if len(sentences) >= target:
            break
        t1 = topics[i % len(topics)]
        t2 = topics[(i * 7 + 3) % len(topics)]
        t3 = topics[(i * 11 + 5) % len(topics)]
        if t2 == t1:
            t2 = topics[(topics.index(t1) + 1) % len(topics)]
        if t3 in (t1, t2):
            t3 = topics[(topics.index(t3) + 1) % len(topics)]
        sentence = _TEMPLATES[i % len(_TEMPLATES)].format(
            t1=t1, t2=t2, t3=t3, adj=_ADJECTIVES[i % len(_ADJECTIVES)],
            adj2=_ADJECTIVES[(i * 3 + 1) % len(_ADJECTIVES)],
            verb=_VERBS[i % len(_VERBS)], month=_MONTHS[i % len(_MONTHS)])
        if sentence in seen or not 6 <= len(sentence.split()) <= 12:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z ,.'-]*\.", sentence) or '_eps' in sentence.casefold():
            continue
        seen.add(sentence)
        sentences.append(sentence)
    if len(sentences) < target:
        raise ValueError(f'could not build {target} distinct clean prompts (got {len(sentences)})')
    return sentences


def verifier_command(whisper_python, whisper_model):
    """Run the verifier with its venv site-packages pinned explicitly.

    Some container images replace /usr/bin/python3 with a non-venv-aware
    interpreter, so a venv symlink alone can silently lose its site-packages.
    PYTHONPATH makes the verifier import deterministic on every node.
    """
    python = Path(whisper_python)
    sites = sorted(str(path) for path in python.parent.parent.glob('lib/python*/site-packages'))
    existing = os.environ.get('PYTHONPATH', '')
    parts = [*sites, *([existing] if existing else [])]
    env = {'PYTHONPATH': os.pathsep.join(parts)} if sites else {}
    return [str(python), '-m', 'tts_asr_agent.local_models', 'asr', '--model', str(whisper_model)], env


def probe_verifier(command, env):
    """Fail fast (before paying for synthesis) if the verifier cannot import."""
    probe = subprocess.run([command[0], '-c', 'import sys, faster_whisper; print(sys.executable); print(sys.path)'],
                           env={**os.environ, **env}, capture_output=True, text=True, timeout=180)
    if probe.returncode != 0:
        raise RuntimeError('Whisper verifier import failed: '
                           f'{probe.stderr.strip()[-1200:] or probe.stdout.strip()[-1200:]}')
    print('[tier2] verifier probe ok: ' + ' | '.join(probe.stdout.strip().splitlines()), flush=True)


def _readable_16k_wav(path):
    import wave
    try:
        audio = read_wav(str(path))
    except (OSError, ValueError, EOFError, wave.Error):
        return False
    return audio.sample_rate == 16000 and any(audio.samples)


def _augmentation_files(root):
    """Pick a real MUSAN noise and a readable 16 kHz RIR (never a point-source noise)."""
    root = Path(root).expanduser().resolve() if root else None
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.wav') if root and root.is_dir() else []
    normalized = {path: str(path).replace('\\', '/') for path in files}
    noise = next((p for p in files if '/musan/noise/' in normalized[p]), None) or \
        next((p for p in files if re.search(r'musan|noise', normalized[p], re.I)), None)
    # rirs_noises/pointsource_noises holds noise samples, not impulse responses;
    # *_noise_* files inside real_rirs are noise recordings too. Some RVB RIRs
    # are WAVE_FORMAT_EXTENSIBLE, which the PCM16 preflight cannot read, so
    # probe candidates and take the first readable 16 kHz file.
    groups = (
        [p for p in files if '/rirs_noises/real_rirs' in normalized[p]
         and 'noise' not in Path(p).name.lower() and re.search(r'rir', Path(p).name, re.I)],
        [p for p in files if '/rirs_noises/real_rirs' in normalized[p]
         and 'noise' not in Path(p).name.lower()],
        [p for p in files if '/rirs_noises/simulated_rirs/' in normalized[p]],
        [p for p in files if 'pointsource' not in normalized[p].lower()
         and 'noise' not in Path(p).name.lower()
         and re.search(r'(^|[_/ -])rir([_/ -]|$)|reverb', normalized[p], re.I)],
    )
    seen = set()
    rir = None
    for group in groups:
        for path in group:
            if path in seen:
                continue
            seen.add(path)
            if _readable_16k_wav(path) and (noise is None or file_hash(str(path)) != file_hash(str(noise))):
                rir = path
                break
        if rir is not None:
            break
    return noise, rir


def _assets(root, required=False):
    """Discover actual noise/RIR WAVs, retaining clean plus augmented profiles.

    When ``required`` is true the capability must exist: missing audiomentations
    or missing noise/RIR assets is a hard error. A clean profile is still
    returned alongside the augmented one, so individual samples may stay clean.
    """
    clean = ConditionProfile(profile_id='clean', error_signature='diagnostic_target', noise_class='clean')
    try:
        import audiomentations  # noqa: F401
    except ImportError as error:
        if required:
            raise ValueError(
                f'augmentation is required but audiomentations is not importable: {error}') from error
        return [clean], None
    noise, rir = _augmentation_files(root)
    if required and (not noise or not rir):
        raise ValueError(f'augmentation is required but assets are missing under {root!r}: '
                         f'noise={noise} rir={rir}')
    if not noise:
        return [clean], None
    aug = ConditionProfile(profile_id='musan_rir' if rir else 'musan',
        error_signature='diagnostic_target', noise_class='noise', target_snr_db=20.0,
        rir_id=rir.stem if rir else None, rt60_sec=.3 if rir else None)
    print(f'[tier2] augmentation enabled: noise={noise} rir={rir}', flush=True)
    return [clean, aug], (noise, rir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan-json', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--allow-mock', action='store_true', default=False,
                        help='test-only; permit mock backends (production is the default)')
    args = parser.parse_args(argv)
    started = time.monotonic()
    plan_path = args.plan_json.expanduser().resolve()
    config = json.loads(plan_path.read_text(encoding='utf-8'))
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get('seed', 0))
    random.seed(seed)
    registry = GlobalSplitRegistry(outdir / 'split_registry.db')
    _register_holdouts(registry, config)

    target = int(config['target_samples'])
    share = float(config['min_real_anchor_share'])
    if target < 1 or not 0 <= share < 1:
        raise ValueError('target_samples must be positive and anchor share in [0,1)')
    domain = str(config['target_domain'])
    slice_ids = config['target_slice_ids']
    pairs = config.get('confusion_pairs', [])
    frozen = config.get('dots_prompt_candidates') or []
    if frozen:
        sentences = [str(candidate['text']).strip() for candidate in frozen]
        if len(sentences) != target or len({sentence.casefold() for sentence in sentences}) != target:
            raise ValueError('frozen prompt candidates must be unique and match target_samples')
        planner = config.get('prompt_planner') or {}
        print(f"[tier2] using {len(sentences)} frozen planner candidates "
              f"(kind={planner.get('kind', '?')}, model={planner.get('model', '?')}, "
              f"prompt_hash={str(planner.get('prompt_hash', ''))[:12]}, "
              f"plan_sha256={str(config.get('prompt_plan_sha256', ''))[:12]})", flush=True)
    else:
        sentences = prompt_sentences(pairs, domain, target, seed)
        print('[tier2] WARNING: plan has no frozen planner candidates; legacy rule templates used', flush=True)

    verifier_model_name = Path(str(config.get('whisper_model', ''))).name or 'faster-whisper'
    policy = DatasetPolicy(language='en', domain=domain, output_root=str(outdir / 'runtime'),
        target_sample_count=target, target_duration_range_sec=(2.0, 15.0), random_seed=seed,
        dataset_id=f'vc-tier2-{args.run_id}', verifier_asr_id=verifier_model_name,
        verifier_asr_revision=f'local-{verifier_model_name}', gate_mode='legacy_v3',
        # dots.tts onset quality varies with the sampling seed; give each
        # sample a third in-stage synthesis attempt before the controller
        # escalates the slot.
        max_attempts_per_stage={'text': 1, 'tts': 3, 'clean_audio': 1, 'augment': 2, 'final_asr': 1})
    policy.validate()
    require_augmentation = bool(config.get('require_augmentation', False)) and not args.allow_mock
    profiles, assets = _assets(config.get('assets_root', ''), required=require_augmentation)
    if require_augmentation and not any(profile.noise_class != 'clean' for profile in profiles):
        raise ValueError('required augmentation produced no augmented profile')
    print(f'[tier2] condition profiles: {[p.profile_id for p in profiles]} '
          f'(clean subset allowed)', flush=True)
    asset_info = {kind: dict(path=str(path), sha256=file_hash(path))
                  for kind, path in zip(('noise', 'rir'), assets or ()) if path}
    if args.allow_mock:
        tts = MockTTSBackend()
        transcripts = {f'{args.run_id}-{i:05d}': sentence for i, sentence in enumerate(sentences)}
        def transcript(path):
            return next((text for sid, text in transcripts.items() if Path(path).parent.name.startswith(sid + '-')), '')
        asr = MockASRBackend(responses=transcript)
    else:
        dots_repo = _path(config['dots_repo'], plan_path.parent)
        revision = str(config.get('dots_revision', 'configured-tier2'))
        tts = InProcessDotsTTSBackend(
            str(dots_repo), revision, checkpoint=str(config['dots_checkpoint']),
            max_generate_length=int(config.get('dots_max_generate_length', 220)),
            num_steps=config.get('dots_num_steps', 10),
            progress=lambda message: print(message, flush=True))
        whisper_python = _literal_path(config['whisper_python'], plan_path.parent)
        whisper_model = _literal_path(config['whisper_model'], plan_path.parent)
        command, verifier_env = verifier_command(whisper_python, whisper_model)
        probe_verifier(command, verifier_env)
        asr = CommandASRBackend(command, timeout_sec=300, env=verifier_env)
    refs = config.get('dots_ref_speakers') or []
    if not args.allow_mock and not refs:
        refs = [dict(speaker_id='vc-tier2', wav=config['dots_ref_wav'],
                     transcript=config.get('dots_ref_transcript'))]
    if not args.allow_mock:
        for ref in refs:
            if not _path(ref['wav'], plan_path.parent).is_file() or not str(ref.get('transcript') or '').strip():
                raise ValueError(f'invalid reference voice: {ref}')
        print(f"[tier2] rotating {len(refs)} reference voices: "
              + ', '.join(ref['speaker_id'] for ref in refs), flush=True)
    specs = []
    for i, sentence in enumerate(sentences):
        candidate = frozen[i] if frozen else None
        ref = refs[i % len(refs)] if refs else None
        profile = profiles[i % len(profiles)]
        kwargs = {}
        if assets and profile.noise_class != 'clean':
            noise, rir = assets
            kwargs.update(noise_path=str(noise), noise_id=noise.stem, snr_db=20.0)
            if rir:
                kwargs.update(rir_path=str(rir), rir_id=rir.stem, rt60_sec=.3)
        spec = SampleSpec(sample_id=f'{args.run_id}-{i:05d}', batch_id=args.run_id,
            language='en', domain=domain,
            text_family_id=f"{domain}-{(candidate or {}).get('candidate_id', 'diagnostic')}",
            condition_profile_id=profile.profile_id, training_transcript=sentence, tts_input=sentence,
            speaker_id='default' if args.allow_mock else f"vc-tier2-{ref['speaker_id']}",
            reference_audio=None if args.allow_mock else str(_path(ref['wav'], plan_path.parent)),
            reference_transcript=None if args.allow_mock else ref.get('transcript'),
            source_id=(candidate or {}).get('candidate_id'),
            split='train', tts_backend_id=tts.backend_id, tts_backend_revision=tts.backend_revision,
            target_duration_range_sec=(2.0, 15.0), augmentation_seed=seed+i,
            sample_variant_id=f'{args.run_id}-{i:05d}', **kwargs)
        from tts_asr_agent.models import TextArtifact
        from tts_asr_agent.models import content_hash
        artifact = TextArtifact(sample_id=spec.sample_id, variant_id=spec.variant_id,
            original_text=sentence, tts_input=sentence, training_transcript=sentence,
            normalized_tts_input=sentence.casefold(), semantic_spec=None, edit_operations=(), input_hash=content_hash(sentence))
        text_report = TextVerifier().verify(artifact, spec, policy)
        if text_report.status != 'accepted':
            raise ValueError(f'text preflight failed: {text_report.failure_codes}')
        prepared = prepare_sample(policy, spec, profile, tts.backend_id, tts.backend_revision, split_registry=registry)
        if prepared.report.status != 'accepted':
            raise ValueError(f'sample preflight failed: {prepared.report.failure_codes}')
        specs.append(spec)
    planner = config.get('prompt_planner') or {}
    plan = BatchPlan(batch_id=args.run_id, policy_version=policy.policy_version,
        condition_profile_ids=tuple(p.profile_id for p in profiles), sample_specs=tuple(specs),
        scenario=(f'Diagnostic slices {slice_ids}; '
                  f"planner={planner.get('kind', 'legacy')}/{planner.get('model', 'rule')}; "
                  f"prompt_hash={planner.get('prompt_hash', '')[:12]}"))
    runner = PipelineRunner(policy, tts, asr, allow_mock_commit=args.allow_mock, split_registry=registry)
    controller = BatchDeliveryController(runner, split_registry=registry)
    plan_id = controller.initialize_plan_slots(plan)
    try:
        report = controller.run_delivery(plan, condition_profiles={p.profile_id: p for p in profiles})
    finally:
        close = getattr(tts, 'close', None)
        if close is not None:
            close()
    synth_count = report.totals.uniquely_committed
    if synth_count < 1:
        raise RuntimeError('no synthetic utterances were committed')

    required = math.ceil(synth_count * share / (1.0-share)) if share else 0
    # The exporter balances the two decks to the exact ratio when given the
    # exact anchor count; a cushion makes it duplicate a synthetic row and
    # land just below the requested share.
    anchor_target = required
    anchor_path = Path(config['train_anchors_jsonl']).expanduser().resolve()
    staged_anchors = outdir / 'real_anchors.jsonl'
    real_count = _anchors(anchor_path, staged_anchors, registry, anchor_target)
    if real_count < required:
        raise RuntimeError(f'insufficient safe real anchors: have {real_count}, require {required}')
    exporter = Qwen3ASRExporter()
    train_path = outdir / 'train.jsonl'
    exporter.export(runner.committer.ledger, train_path, real_anchor_jsonl=staged_anchors,
        target_real_ratio=share, split_registry=registry, random_seed=seed,
        allow_mock_export=args.allow_mock, approved_verifier_digests=policy.approved_verifier_digests)
    receipt_path = outdir / 'train.export_receipt.json'
    receipt_data = json.loads(receipt_path.read_text(encoding='utf-8'))
    actual_share = float(receipt_data.get('real_share', receipt_data.get('realized_real_share', 0)))
    if actual_share + 1e-12 < share:
        raise RuntimeError(f'post-export real anchor share {actual_share} below required {share}')
    audit_dir = outdir / 'blind_audit'
    quarantine_path = runner.quarantine_path
    BlindAuditKit.build_worksheet_from_ledger(runner.committer.ledger,
        quarantine_path=quarantine_path if quarantine_path.exists() else None, output_dir=audit_dir, seed=seed)
    elapsed = time.monotonic() - started
    num_gpus = int(config.get('num_gpus', 1))
    bundle = dict(plan_sha256=file_hash(str(plan_path)), augmentation_active=bool(assets), augmentation_assets=asset_info, plan_id=plan_id, delivery_report=dict(totals=asdict(report.totals),
        escalations=[asdict(x) for x in report.escalations], slots=runner.committer.ledger.list_quota_slots(policy.dataset_id, plan_id)),
        train_jsonl_path=str(train_path), export_receipt_path=str(receipt_path),
        gpu_hours_synth=(elapsed / 3600.0) * num_gpus, human_review_count=report.totals.review_pending,
        blind_audit_dir=str(audit_dir), real_anchor_count=int(receipt_data.get('real_rows', 0)),
        synthetic_count=int(receipt_data.get('synth_rows', 0)),
        sample_previews=[dict(sample_id=s.sample_id, text=s.training_transcript,
                              candidate_id=(frozen[i].get('candidate_id') if frozen else None),
                              target_phenomenon=(frozen[i].get('target_phenomenon') if frozen else None),
                              covered_words=(frozen[i].get('covered_words') if frozen else None),
                              intent=(frozen[i].get('intent') if frozen else None))
                         for i, s in enumerate(specs[:10])])
    with atomic_text(outdir / 'tier2_bundle.json') as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print(json.dumps(bundle, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
