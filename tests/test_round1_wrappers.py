import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import shlex
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace

from tts_asr_agent.experiment import ExperimentLedger
from tts_asr_agent.split_registry import GlobalSplitRegistry
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'scripts'
W = S / 'wrappers'
PY = '/usr/bin/python3'
PREFIX = 'env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY vc submit '


class Round1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.refs = [dict(sample_id=f's{i}', uttid=f'u{i}', dataset='calls', reference='send fifteen boxes') for i in range(3)]
        self.dev = self.table('dev.jsonl', self.refs)
        self.meta = self.table('metadata.jsonl', [dict(sample_id='s0', group='a', source_id='unused'),
                                dict(sample_id='s1', source_id='b'), dict(sample_id='s2', group='c')])
        self.hyps = [dict(sample_id=r['sample_id'], prediction='send fifty boxes') for r in self.refs]
        self.out = self.root / 'joined.jsonl'

    def table(self, name, rows, compressed=False):
        p = self.root / name
        with (gzip.open if compressed else open)(p, 'wt') as f:
            for row in rows:
                print(json.dumps(row), file=f)
        return p

    def call(self, *args, env=None, error=None):
        result = subprocess.run(args, capture_output=True, text=True, timeout=90,
                                env={**os.environ, 'VC_DRY_RUN': '1', **(env or {})})
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        return result.stdout

    def convert(self, *shards, error=None):
        self.call(PY, W / 'convert_rsi_eval_predictions.py', '--dev-manifest', self.dev,
                  '--test-metadata', self.meta, '--output-jsonl', self.out, '--predictions', *shards, error=error)

    def test_magic_byte_join(self):
        self.convert(self.table('0.jsonl', self.hyps[1:], True), self.table('1.jsonl', self.hyps[:1]))
        rows = list(map(json.loads, self.out.read_text().splitlines()))
        self.assertEqual([(r['sample_id'], r['speaker_id'], r['hypothesis']) for r in rows],
                         [(f's{i}', speaker, 'send fifty boxes') for i, speaker in enumerate('abc')])

    def test_reject_invalid_ids(self):
        for rows, error in [(self.hyps[1:], 'missing metadata or prediction'), (self.hyps * 2, 'duplicate sample_id'),
                            ([{'prediction': 'x'}], 'missing sample_id')]:
            with self.subTest(error=error):
                self.convert(self.table('bad.jsonl', rows), error=error)
                self.assertFalse(self.out.exists())

    def test_eval_base_cache(self):
        cache = self.table('cached.jsonl', self.hyps, True)
        base = self.root / 'base'
        args = [W / 'vc_qwen3_eval.sh', '--manifest', self.dev, '--checkpoint', base, '--output-jsonl', self.out]
        env = dict(BASE_DEV74K_PREDICTIONS=str(cache), TEST_METADATA=str(self.meta), OFFICIAL_BASE_CHECKPOINT=str(base),
                   OFFICIAL_SURE_DEV74K_SHA256=hashlib.sha256(self.dev.read_bytes()).hexdigest(),
                   BASE_DEV74K_PREDICTIONS_SHA256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                   EVAL_WORK_DIR=str(self.root), VC_DRY_RUN='0')
        self.call(*args, env=env)
        self.assertEqual(len(self.out.read_text().splitlines()), 3)
        self.out.write_text('keep me')
        self.call(*args, env={**env, 'VC_DRY_RUN': '1'})
        self.assertEqual(self.out.read_text(), 'keep me')
        cache.write_bytes(cache.read_bytes() + b'x')
        self.call(*args, env=env, error='SHA')
        self.assertEqual(self.out.read_text(), 'keep me')

    def check_submission(self, root, gpus):
        cmd, = root.rglob('vc_submit_cmd.txt')
        text = cmd.read_text()
        self.assertTrue(text.startswith(PREFIX), text)
        tokens = shlex.split(text)
        self.assertIn('--nopassenv', tokens)
        self.assertEqual(tokens[tokens.index('--gpu-per-task') + 1], str(gpus))
        mounts = {tokens[i+1] for i, t in enumerate(tokens) if t == '--volume'}
        roots = [str(ROOT)]
        roots += [os.environ.get('RSI_ROOT', str(Path.home() / 'rsi' / 'RSI-sure-tagger-base')),
                  os.environ.get('RSI_MODELS_ROOT', str(Path.home() / 'rsi' / 'models')),
                  os.environ.get('RSI_CODE_ROOT', str(Path.home() / 'rsi' / 'code'))]
        for src in roots:
            mode = '' if src == str(ROOT) else ':ro'
            self.assertIn(f'{src}:{src}{mode}', mounts)
        return cmd.parent

    def test_shared_eval_dry_run(self):
        if not os.access(ROOT, os.W_OK):
            self.skipTest('requires a writable shared VC work directory')
        with tempfile.TemporaryDirectory(dir=ROOT) as shared:
            self.call(W / 'vc_qwen3_eval.sh', '--manifest', self.dev, '--checkpoint', self.root / 'candidate',
                      '--output-jsonl', self.out, env=dict(EVAL_WORK_DIR=shared, EVAL_GPUS_PER_NODE='2'))
            self.check_submission(Path(shared), 2)
            self.assertFalse(self.out.exists())

    def test_training_and_synthesis_dry_run(self):
        for name, options, cards in [('qwen3_train', ['--base-checkpoint', 'base', '--train-jsonl', self.dev], 4),
                                     ('dots_synth', ['--plan-json', self.dev], 1)]:
            with self.subTest(wrapper=name):
                dest = self.root / name
                self.call(W / f'vc_{name}.sh', *options, '--output-dir', dest, '--run-id', 'trial',
                          env=dict(TRAIN_GPUS_PER_NODE='4', SYNTH_GPUS='1'))
                work = self.check_submission(dest, cards)
                if name == 'qwen3_train':
                    payload = (work / 'payload.sh').read_text()
                    self.assertIn(str(ROOT), payload)
                    self.assertIn('Qwen3-ASR/finetuning/qwen3_asr_sft.py', payload)
                    self.assertIn('$RSI_ROOT/pipeline', payload)
                    self.assertIn('--eval_file', payload)
                    for script in (work / 'vc_runner.sh', work / 'payload.sh'):
                        self.call('bash', '-n', script)
                        self.assertNotRegex(script.read_text().lower(), r'plan_json|whisper')

    def test_hook1_earnings_parent_wer(self):
        dataset = 'earnings22_cleaned_aa_chunked'
        reference = 'our revenue rose in the first quarter and we expect steady growth for the coming year'
        # Keep the calls slice eligible for planning. The Earnings slice should
        # contain only one unit, ordered numerically despite reversed input.
        for index, prediction, duration in [('10', 'we expect steady growth for the coming', 12),
                                            ('2', 'our revenue rose in the first quarter and', 4)]:
            sid = f'earnings-{index}'
            self.refs.append(dict(sample_id=sid, dataset=dataset, reference=reference,
                                  parent_id='call', chunk_index=index, duration_sec=duration))
            self.hyps.append(dict(sample_id=sid, prediction=prediction))
        self.dev = self.table('dev.jsonl', self.refs)
        assignments = self.table('assignments.jsonl', [dict(sample_id=r['sample_id'],
                                 cluster=7 if r['sample_id'] == 'earnings-10' else 1) for r in self.refs])
        run, _, _ = self.fixture_round('run', '--k12-assignments', assignments)
        snapshot = json.loads((run / 'diagnostic_snapshot.json').read_text())
        parent, = [s for s in snapshot['slices'] if s['dataset'] == dataset]
        self.assertEqual((parent['sample_count'], parent['cluster_id']), (1, 7))
        # Only the final word ("year") is missing: exactly 1/16 WER.
        self.assertEqual((parent['word_errors'], parent['reference_words']), (1, 16))

    def test_hook1_rejects_wrong_base_predictions_hash(self):
        run = self.root / 'run'
        predictions = self.table('wrong.jsonl', self.hyps, True)
        self.call(PY, S / 'run_round1_minimal.py', '--run-dir', run, '--stage', 'hook1',
                  '--base-predictions', predictions, error='base predictions SHA-256 mismatch')
        self.assertFalse((run / 'diagnostic_snapshot.json').exists())

    def test_hook1_default_support_and_snapshot_reuse(self):
        source, _, _ = self.fixture_round()
        dest = self.root / 'reuse'
        script = S / 'run_round1_minimal.py'
        with patch.object(sys, 'path', [str(S), *sys.path]):
            runner = runpy.run_path(str(script))
        argv = [str(script), '--stage', 'hook1', '--run-dir', str(dest), '--reuse-snapshot',
                str(source / 'diagnostic_snapshot.json'), '--allow-custom-dev-pin', '--dev-manifest',
                str(self.dev), '--approved-dev-sha256', hashlib.sha256(self.dev.read_bytes()).hexdigest(),
                '--base-predictions', str(self.root / 'cached.jsonl'), '--train-anchors', str(self.root / 'anchors.jsonl'),
                '--prompt-planner-kind', 'rule', '--no-loopback']
        with patch.object(sys, 'argv', argv):
            self.assertEqual(runner['arguments']().min_slice_support, 50)
            argv.extend(['--min-slice-support', '2'])
            with self.assertRaisesRegex(ValueError, 'base predictions SHA-256 mismatch'):
                runner['main']()
            pin = hashlib.sha256((self.root / 'cached.jsonl').read_bytes()).hexdigest()
            with patch.dict(runner['snapshot'].__globals__, OFFICIAL_BASE_DEV74K_PREDICTIONS_SHA256=pin):
                runner['main']()
        self.assertEqual((dest / 'diagnostic_snapshot.json').read_bytes(),
                         (source / 'diagnostic_snapshot.json').read_bytes())

    def test_runner_stages(self):
        run = self.root / 'run'
        runner = [PY, S / 'run_round1_minimal.py', '--run-dir', run]
        for stage, approval in [('hook2', 'hook1'), ('train_and_eval', 'hook2')]:
            self.call(*runner, '--stage', stage, '--dry-run', error=f'requires --approve-{approval}')
        self.assertFalse(run.exists())
        self.call(*runner, '--stage', 'hook1', '--approved-dev-sha256', '0'*64, error='--allow-custom-dev-pin')
        runner.append('--allow-custom-dev-pin')
        self.freeze(runner)
        frozen = json.loads((run / 'round1_plan.json').read_text())
        self.assertEqual(frozen['target_domain'], 'calls')
        self.assertIn('doing very well', frozen['dots_ref_transcript'])
        self.assertEqual([ref['speaker_id'] for ref in frozen['dots_ref_speakers']], ['voice-a', 'voice-b'])
        self.assertIs(frozen['require_augmentation'], True)
        self.assertEqual(frozen['prompt_planner']['kind'], 'rule')
        self.assertEqual(len(frozen['dots_prompt_candidates']), frozen['target_samples'])
        self.assertEqual(frozen['prompt_loopback']['status'], 'skipped')
        self.assertEqual(frozen['prompt_plan_sha256'], frozen['prompt_plan']['plan_sha256'])
        self.assertTrue(all(candidate['text'] for candidate in frozen['dots_prompt_candidates']))
        self.assertTrue(any((run / 'handoffs').rglob('*.md')))
        self.assertIn(PREFIX, self.call(*runner, '--stage', 'hook2', '--approve-hook1', '--dry-run'))
        self.assertFalse((run / 'tier2/tier2_bundle.json').exists())

        plan = run / 'round1_plan.json'
        original = plan.read_bytes()
        plan.write_bytes(original + b' ')
        self.call(*runner, '--stage', 'hook2', '--approve-hook1', '--dry-run', error='hash mismatch')
        plan.write_bytes(original)

    def freeze(self, runner, *options):
        refs = self.root / 'refs.json'
        refs.write_text(json.dumps(dict(refs=[
            dict(speaker_id='voice-a', wav=str(self.root / 'a.wav'), transcript='hello there friend'),
            dict(speaker_id='voice-b', wav=str(self.root / 'b.wav'), transcript='we review the plan'),
        ])))
        self.call(*runner, '--stage', 'hook1', '--min-slice-support', '2', '--dev-manifest', self.dev, '--test-metadata', self.meta,
                  '--approved-dev-sha256', hashlib.sha256(self.dev.read_bytes()).hexdigest(), '--base-predictions',
                  self.table('cached.jsonl', self.hyps, True), '--k12-assignments', self.table('clusters.jsonl',
                  [dict(sample_id=r['sample_id'], cluster=1) for r in self.refs]), '--train-anchors',
                  self.table('anchors.jsonl', [dict(domain='calls')]), '--dots-repo', self.root,
                  '--refs-manifest', str(refs), '--prompt-planner-kind', 'rule', '--no-loopback', *options)

    def fixture_round(self, name='run', *options):
        run = self.root / name
        runner = [PY, S / 'run_round1_minimal.py', '--run-dir', run, '--allow-custom-dev-pin']
        self.freeze(runner, *options)
        ledger = ExperimentLedger(run / 'experiment_ledger.db')
        self.addCleanup(ledger.close)
        return run, runner, ledger

    def test_vc_parse_inherited_run_id(self):
        args = [W / 'vc_dots_synth.sh', '--plan-json', self.dev, '--output-dir', self.root]
        self.call(*args, env={'run_id': 'inherited'}, error='Missing --run-id')
        self.call(*args, '--run-id', 'explicit', env={'run_id': 'inherited'})
        payload, = self.root.rglob('payload.sh')
        self.assertIn('run_id="explicit"', payload.read_text())

    def test_delivery_requires_waiver(self):
        run, runner, ledger = self.fixture_round()
        rid = 'round1_minimal'
        ledger.transition(rid, 'producing')
        ledger.transition(rid, 'gate_auditing')
        tier = run / 'tier2'
        tier.mkdir()
        memo = dict(cell_key='calls', planned=1, uniquely_committed=0, deficit=1,
                    attempts_quality=1, top_failure_codes={}, recommended_action='review')
        for deficit, escalations in [(1, []), (0, [memo])]:
            with self.subTest(deficit=deficit):
                delivery = dict(totals=dict(deficit=deficit), escalations=escalations, slots=[])
                (tier / 'tier2_bundle.json').write_text(json.dumps(dict(plan_id='batch', delivery_report=delivery)))
                self.call(*runner, '--stage', 'train_and_eval', '--approve-hook2', '--dry-run',
                          error='require --allow-deficit-waiver')
                self.assertEqual(ledger.get_round(rid).state, 'gate_auditing')
                self.assertFalse((run / 'training').exists())

    def test_checkpoint_ledger_ids(self):
        ids = []
        for name in ('first', 'second'):
            ckpt = self.root / name / 'checkpoint-100'
            ckpt.mkdir(parents=True)
            _, _, ledger = self.fixture_round(name, '--base-checkpoint', ckpt)
            ids.append(ledger.get_state()['active_promoted_checkpoint'])
            self.assertRegex(ids[-1], r'^checkpoint-100_[0-9a-f]{8}$')
        self.assertNotEqual(*ids)

    def test_hook2_dry_run_failure_keeps_round_frozen(self):
        _, runner, ledger = self.fixture_round()
        self.call(*runner, '--stage', 'hook2', '--approve-hook1', '--dry-run',
                  env={'SYNTH_GPUS': '0'}, error='CalledProcessError')
        self.assertEqual(ledger.get_round('round1_minimal').state, 'plan_frozen')

    def test_hook2_synth_failure_closes_round(self):
        run, runner, ledger = self.fixture_round()
        # Invalid GPU count forces a wrapper failure before any submission.
        self.call(*runner, '--stage', 'hook2', '--approve-hook1', env={'SYNTH_GPUS': '0'}, error='CalledProcessError')
        record = ledger.get_round('round1_minimal')
        self.assertEqual((record.decision, record.state), ('round_aborted', 'round_closed'))
        summary = run / 'handoffs' / 'round1_minimal' / '04_round_summary'
        self.assertTrue(summary.with_suffix('.md').is_file())
        self.assertEqual(json.loads(summary.with_suffix('.json').read_text())['summary']['state'], 'round_aborted')

    def test_prompt_sentences_are_clean_and_targeted(self):
        worker = runpy.run_path(str(S / 'vc_tier2_worker.py'))
        targets = 'and the is it i of to you in or'.split()
        pairs = [dict(reference_token=word, hypothesis_token='_eps') for word in targets]
        sentences = worker['prompt_sentences'](pairs, 'urgent2024', 36, seed=42)
        self.assertEqual(len(sentences), 36)
        self.assertEqual(len(set(sentences)), 36)
        vocabulary = set()
        for sentence in sentences:
            self.assertRegex(sentence, r"^[A-Za-z][A-Za-z ,.'-]*\.$")
            self.assertNotRegex(sentence, r'[0-9_]')
            self.assertNotIn('_eps', sentence.casefold())
            self.assertTrue(6 <= len(sentence.split()) <= 12, sentence)
            vocabulary.update(word.strip('.,').casefold() for word in sentence.split())
        self.assertTrue(set(targets) <= vocabulary, set(targets) - vocabulary)

    def test_verifier_command_pins_venv_site_packages(self):
        worker = runpy.run_path(str(S / 'vc_tier2_worker.py'))
        python = self.root / 'venv/bin/python'
        site = self.root / 'venv/lib/python3.10/site-packages'
        site.mkdir(parents=True)
        python.parent.mkdir(parents=True)
        python.symlink_to('/usr/bin/python3')
        # The venv symlink must not be resolved to the host interpreter: doing
        # so silently drops the venv's site-packages on container nodes.
        literal = worker['_literal_path'](str(python), self.root)
        self.assertEqual(str(literal), str(python))
        command, env = worker['verifier_command'](str(literal), '/model')
        self.assertEqual(command, [str(python), '-m', 'tts_asr_agent.local_models', 'asr', '--model', '/model'])
        self.assertIn(str(site), env['PYTHONPATH'].split(os.pathsep))

    def test_anchor_selection_is_speaker_stratified(self):
        worker = runpy.run_path(str(S / 'vc_tier2_worker.py'))
        rows, speakers = [], ['s1', 's1', 's1', 's2', 's2', 's3']
        for i, speaker in enumerate(speakers):
            audio = self.root / f'anchor-{i}.wav'
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(bytes([i + 1, 0]) * 32000)
            rows.append(dict(sample_id=f'row-{i}', speaker_id=speaker, audio=str(audio), text=f'anchor number {i}'))
        source = self.root / 'anchor_pool.jsonl'
        source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        out = self.root / 'real_anchors.jsonl'
        registry = GlobalSplitRegistry(self.root / 'anchor_registry.db')
        self.assertEqual(worker['_anchors'](source, out, registry, 3), 3)
        selected = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([row['speaker_id'] for row in selected], ['s1', 's2', 's3'])
        self.assertEqual(worker['_speaker_key']({}, '/x/LibriSpeech__train-other-500__1006-135212-0000.wav'), '1006')

    def test_hook2_reuse_adopts_completed_bundle(self):
        run, runner, ledger = self.fixture_round()
        plan = json.loads((run / 'round1_plan.json').read_text())
        worker = runpy.run_path(str(S / 'vc_tier2_worker.py'))
        sentences = worker['prompt_sentences'](plan['confusion_pairs'], plan['target_domain'],
                                               plan['target_samples'], plan['seed'])
        tier = run / 'tier2'
        tier.mkdir()
        train = tier / 'train.jsonl'
        train.write_text('{"id": "row"}\n')
        receipt = tier / 'train.export_receipt.json'
        receipt.write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
                                           synth_rows=2, real_rows=3)))
        bundle = dict(plan_sha256=hashlib.sha256((run / 'round1_plan.json').read_bytes()).hexdigest(),
                      plan_id='plan', train_jsonl_path=str(train), export_receipt_path=str(receipt),
                      gpu_hours_synth=.1, human_review_count=0, blind_audit_dir=str(tier / 'blind_audit'),
                      real_anchor_count=3, synthetic_count=2,
                      delivery_report=dict(totals=dict(planned=2, uniquely_committed=2, deficit=0),
                                           escalations=[], slots=[]),
                      sample_previews=[dict(sample_id=f'round1_minimal-{i:05d}', text=text)
                                       for i, text in enumerate(sentences[:2])])
        (tier / 'tier2_bundle.json').write_text(json.dumps(bundle))
        self.call(*runner, '--stage', 'hook2', '--approve-hook1', '--reuse-tier2')
        self.assertEqual(ledger.get_round('round1_minimal').state, 'gate_auditing')
        self.assertTrue((run / 'handoffs' / 'round1_minimal' / '02_tier2_to_training.md').is_file())

    def test_hook2_reuse_rejects_bundle_from_other_plan(self):
        run, runner, _ = self.fixture_round()
        tier = run / 'tier2'
        tier.mkdir()
        (tier / 'tier2_bundle.json').write_text(json.dumps(dict(
            plan_sha256='0' * 64, sample_previews=[], train_jsonl_path='x', export_receipt_path='y',
            delivery_report=dict(totals={}, escalations=[], slots=[]))))
        self.call(*runner, '--stage', 'hook2', '--approve-hook1', '--reuse-tier2',
                  error='built from a different plan')

    def test_reuse_training_result_is_validated(self):
        run, _, _ = self.fixture_round()
        with patch.object(sys, 'path', [str(S), *sys.path]):
            driver = runpy.run_path(str(S / 'run_round1_minimal.py'))
        plan = json.loads((run / 'round1_plan.json').read_text())
        tier = run / 'tier2'
        tier.mkdir()
        train = tier / 'train.jsonl'
        train.write_text('{"id": "row"}\n')
        receipt = tier / 'train.export_receipt.json'
        receipt.write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
                                           split='train', split_checked=True)))
        output = run / 'training'
        checkpoint = output / 'checkpoint-6'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'config.json').write_text('{}')
        (checkpoint / 'model.safetensors').touch()
        marker = output / 'TRAINING_COMPLETE.json'
        marker.write_text(json.dumps(dict(status='complete', checkpoint_path='checkpoint-6', gpu_hours=.125,
                                          wall_time_sec=113, num_gpus=4, vc_job_name='train-test')))
        batch = SimpleNamespace(train_jsonl_path=str(train), export_receipt_path=str(receipt))
        result = driver['load_training_result'](output, batch, plan)
        self.assertEqual(result.output_checkpoint, str(checkpoint.resolve()))
        self.assertEqual((result.run_id, result.num_gpus, result.gpu_hours), ('train-test', 4, .125))
        receipt.write_text(json.dumps(dict(manifest_sha256='0' * 64, split='train', split_checked=True)))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            driver['load_training_result'](output, batch, plan)

    def test_augmentation_asset_selection_and_clean_fallback(self):
        worker = runpy.run_path(str(S / 'vc_tier2_worker.py'))
        root = self.root / 'assets'
        for relative in ('musan/music/music-0000.wav', 'musan/noise/noise-0001.wav',
                         'rirs_noises/pointsource_noises/noise-free-sound-0000.wav'):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'RIFF' + relative.encode())
        rir_path = root / 'rirs_noises/real_rirs_isotropic_noises/RVB2014_type1_rir_largeroom1.wav'
        rir_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(rir_path), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(bytes([1, 0]) * 1600)
        noise, rir = worker['_augmentation_files'](root)
        self.assertIn('/musan/noise/', str(noise))
        self.assertIn('RVB2014_type1_rir', str(rir))
        with patch.dict(sys.modules, {'audiomentations': None}):
            profiles, assets = worker['_assets'](root)
            self.assertEqual([profile.profile_id for profile in profiles], ['clean'])
            self.assertIsNone(assets)
            with self.assertRaisesRegex(ValueError, 'required'):
                worker['_assets'](root, required=True)
        fake = ModuleType('audiomentations')
        with patch.dict(sys.modules, {'audiomentations': fake}):
            profiles, assets = worker['_assets'](root, required=True)
            self.assertEqual([profile.profile_id for profile in profiles], ['clean', 'musan_rir'])
            self.assertIsNotNone(assets)
            empty = self.root / 'empty-assets'
            empty.mkdir()
            with self.assertRaisesRegex(ValueError, 'assets are missing'):
                worker['_assets'](empty, required=True)

    def test_require_augmentation_defaults_on(self):
        with patch.object(sys, 'path', [str(S), *sys.path]):
            runner = runpy.run_path(str(S / 'run_round1_minimal.py'))
        argv = [str(S / 'run_round1_minimal.py'), '--stage', 'hook1', '--run-dir', str(self.root / 'x')]
        with patch.object(sys, 'argv', argv):
            self.assertIs(runner['arguments']().require_augmentation, True)
        with patch.object(sys, 'argv', argv + ['--no-require-augmentation']):
            self.assertIs(runner['arguments']().require_augmentation, False)

    def test_worker_mock_delivery(self):
        anchors = []
        for i in range(6):
            audio = self.root / f'{i}.wav'
            with wave.open(str(audio), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(bytes([i+1, 0]) * 16000)
            anchors.append(dict(sample_id=f'anchor{i}', audio=str(audio), text=f'anchor number {i}'))
        anchors[1]['start_sample_16k'] = 1
        anchors[2]['end_sample_16k'] = 15839
        anchors[3]['end_sample_16k'] = 15840
        plan = dict(dev_manifest=str(self.dev), test_metadata=str(self.meta), test_audit_manifest=str(self.table('holdout.jsonl', anchors[:1])),
                    target_samples=2, min_real_anchor_share=.6, target_domain='calls', target_slice_ids=['calls'],
                    train_anchors_jsonl=str(self.table('anchors.jsonl', anchors)), assets_root=str(self.root / 'none'),
                    dots_prompt_candidates=[
                        dict(candidate_id='prompt-001', text='The revenue is strong today and the outlook still looks steady now.',
                             target_phenomenon='minimal_pair_confusion', covered_words=['the', 'and'], intent='retain function words'),
                        dict(candidate_id='prompt-002', text='I know the demand is positive and the performance is clear today.',
                             target_phenomenon='minimal_pair_confusion', covered_words=['the', 'and'], intent='retain function words')],
                    prompt_planner=dict(kind='rule', model='deterministic-rule', prompt_hash='x' * 64),
                    prompt_plan_sha256='y' * 64)
        p = self.root / 'plan.json'
        p.write_text(json.dumps(plan))
        dest = self.root / 'worker'
        self.call(PY, S / 'vc_tier2_worker.py', '--allow-mock', '--run-id', 'trial', '--plan-json', p, '--output-dir', dest)
        data = json.loads((dest / 'tier2_bundle.json').read_text())
        self.assertEqual(data['plan_sha256'], hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual(data['sample_previews'][0]['candidate_id'], 'prompt-001')
        self.assertEqual(data['sample_previews'][0]['text'], 'The revenue is strong today and the outlook still looks steady now.')
        receipt = json.loads((dest / 'train.export_receipt.json').read_text())
        rows = list(map(json.loads, (dest / 'train.jsonl').read_text().splitlines()))
        self.assertNotIn(anchors[0]['audio'], [r['audio'] for r in rows])
        for i in (1, 2):
            self.assertNotIn(anchors[i]['audio'], [r['audio'] for r in rows])
        self.assertNotIn('anchor0', (dest / 'real_anchors.jsonl').read_text())
        self.assertEqual(data['delivery_report']['totals']['uniquely_committed'], 2)
        self.assertGreater(data['synthetic_count'], 0)
        self.assertGreaterEqual(data['real_anchor_count'] / len(rows), .6)
        self.assertGreaterEqual(receipt['real_share'], .6)
        self.assertTrue(any((dest / 'blind_audit').iterdir()))
