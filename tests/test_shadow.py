"""Paired gate replay must use the same evidence without publishing or retrying."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tts_asr_agent.models import SampleSpec, TargetPhenomenonSpec
from tts_asr_agent.pipeline import PipelineRunner

from tts_asr_agent import (CriticalSpanSpec, DatasetPolicy, MockAcousticTaggerBackend,
                           MockForcedAlignerBackend, ShadowBlindCalibration, ShadowClip,
                           ShadowGateEvaluator, WordAlignment)
from tts_asr_agent.audio import AudioData, write_wav
from tts_asr_agent.backends import MockASRBackend


REF = 'please deliver the green package to the south entrance tomorrow'
NEAR = REF.replace('deliver', 'carry')
SWAP = REF.replace('south', 'north')
C = 'clean_passed_no_final'
A, R, Q = 'accepted_normal', 'review_required', 'quarantined'


def counts(accepted, review, quarantined):
    return {A: accepted, R: review, Q: quarantined, C: 0}


def snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes()) if p.is_file() else None
            for p in root.rglob('*')}


class ShadowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        policy = DatasetPolicy('en', 'test', tmp.name)
        self.policies = dict(legacy_policy=policy, shadow_policy=replace(policy, gate_mode='asymmetric_v4'))
        self.base = ShadowClip('sample', 'routine', REF, REF, REF, condition_profile_id='quiet',
                               phenomenon_type='plain_utterance')

    def evaluate(self, clips, **kwargs):
        return ShadowGateEvaluator.evaluate_clips(clips, **self.policies, **kwargs)

    def test_transitions_and_cross_cutting_groups(self):
        near = replace(self.base, variant_id='near', condition_profile_id='street', final_transcript=NEAR)
        swap = replace(self.base, variant_id='swap', phenomenon_type='minimal_pair_confusion',
                       final_transcript=SWAP, critical_spans=(CriticalSpanSpec('direction', 'term', 'south',
                                                                               ('south',), ('north',)),))
        bad = replace(near, variant_id='bad', clean_transcript='garbled')
        report = self.evaluate([self.base, near, swap, bad])
        self.assertEqual(report.total_evaluated, 4)
        self.assertEqual(report.legacy_counts, counts(1, 2, 1))
        self.assertEqual(report.shadow_counts, counts(2, 0, 2))
        self.assertEqual(report.transition_matrix, {A: counts(1, 0, 0), R: counts(1, 0, 1), Q: counts(0, 0, 1), C: counts(0, 0, 0)})
        self.assertEqual(report.by_condition, {
            'quiet': {'legacy': counts(1, 1, 0), 'shadow': counts(1, 0, 1)},
            'street': {'legacy': counts(0, 1, 1), 'shadow': counts(1, 0, 1)}})
        self.assertEqual(report.by_phenomenon, {
            'plain_utterance': {'legacy': counts(1, 1, 1), 'shadow': counts(2, 0, 1)},
            'minimal_pair_confusion': {'legacy': counts(0, 1, 0), 'shadow': counts(0, 0, 1)}})
        self.assertEqual([(i.sample_id, i.variant_id, i.legacy_stage, i.shadow_stage, i.shadow_route,
                           i.legacy_disposition, i.shadow_disposition) for i in report.changed_items],
                         [('sample', 'near', 'final_asr', 'final_asr', 'routine', R, A),
                          ('sample', 'swap', 'final_asr', 'final_asr', 'rejected', R, Q)])
        output = self.root / 'reports' / 'comparison.json'
        report.write_report(output)
        self.assertEqual(json.loads(output.read_text()), report.to_dict())

    def test_masking_is_local_and_uses_decoded_audio(self):
        clean, final = (self.root / name for name in ('clean.wav', 'final.wav'))
        signal = [(.1, -.1)[i % 2] for i in range(16000)]
        write_wav(str(clean), AudioData(16000, tuple(signal)))
        # Orthogonal interference over 10ms only; the rest of the clip is identical.
        for i in range(160, 320):
            signal[i] += (.4, .4, -.4, -.4)[i % 4]
        write_wav(str(final), AudioData(16000, tuple(signal)))
        clip = replace(self.base, clean_audio_path=clean, final_audio_path=final,
                       critical_spans=(CriticalSpanSpec('color', 'term', 'green', ('green',)),))
        tagger = Mock(wraps=MockAcousticTaggerBackend())
        asr = MockASRBackend(REF)
        asr.transcribe = Mock(wraps=asr.transcribe)
        before = snapshot(self.root)
        for start, expected in [(.01, R), (.02, A)]:
            aligner = MockForcedAlignerBackend({REF: [WordAlignment('green', start, start + .01)]})
            report = self.evaluate([clip], aligner_backend=aligner, acoustic_tagger_backend=tagger,
                                   shadow_asr_backend=asr)
            self.assertEqual(report.transition_matrix[A][expected], 1)
            if expected == R:
                item, = report.changed_items
                self.assertEqual(item.shadow_route, 'suspect')
                self.assertAlmostEqual(item.local_span_snr_db['color'], -12.04, places=1)
        self.assertEqual([c.args for c in tagger.tag.call_args_list], [(str(final),)] * 2)
        self.assertEqual([c.args for c in asr.transcribe.call_args_list], [(str(clean),), (str(final),)] * 2)
        self.assertEqual(before, snapshot(self.root))

    def test_blind_calibration_joins_scored_variants_only(self):
        clips = [replace(self.base, variant_id=str(i), final_transcript=t)
                 for i, t in enumerate([REF, REF, NEAR, 'garbled', 'garbled', REF])]
        # Same sample_id across variants; worksheet order is not comparison order.
        sheet, key = self.root / 'worksheet.jsonl', self.root / 'key.json'
        rows, items = [], {}
        for i, (heard, intelligible) in enumerate([('wrong', True), (REF, True), ('wrong', True),
                                                    (REF, True), (REF, False), ('', None), (REF, True)]):
            opaque = f'opaque-{i}'
            items[opaque] = dict(sample_id='sample', variant_id=str(i), training_transcript=REF)
            rows.append(dict(audit_item_id=opaque, blind_transcript=heard, audio_intelligible=intelligible,
                             critical_span_recoverable=None))
        key.write_text(json.dumps({'items': items}))
        sheet.write_text('\n'.join(map(json.dumps, reversed(rows))))
        before = snapshot(self.root)
        report = self.evaluate(clips, blind_worksheet_path=sheet, answer_key_path=key)
        # Variant 2 is an erroneous extra shadow accept. Variant 3 is the
        # one intelligible, correct quarantine that shadow routes to review.
        self.assertEqual(report.blind_calibration, ShadowBlindCalibration(None, None, None, None, 1, 5, .5, 2/3, 1/3, .5))
        self.assertEqual(before, snapshot(self.root))

    def test_report_requires_explicit_overwrite(self):
        path = self.root / 'report.json'
        path.write_text('original')
        report = self.evaluate([])
        with self.assertRaises(FileExistsError):
            report.write_report(path)
        self.assertEqual(path.read_text(), 'original')
        report.write_report(path, overwrite=True)
        self.assertEqual(json.loads(path.read_text()), report.to_dict())

    def test_weighted_calibration_and_clean_only(self):
        clips, rows, items = [], [], {}
        for i, (final, heard, stratum, pop) in enumerate([
                (REF, REF, 'accepted', 90), (REF, 'wrong', 'review_required', 10),
                ('garbled', REF, 'accepted', 90), ('garbled', 'wrong', 'review_required', 10),
                (None, 'wrong', 'quarantined', 20)]):
            vid = str(i)
            clips.append(replace(self.base, variant_id=vid, final_transcript=final))
            items[vid] = dict(sample_id='sample', variant_id=vid, training_transcript=REF,
                              stratum=stratum, population_size=pop)
            rows.append(dict(audit_item_id=vid, blind_transcript=heard, audio_intelligible=True,
                             critical_span_recoverable=None))
        key, sheet = self.root / 'key.json', self.root / 'sheet.jsonl'
        key.write_text(json.dumps({'items': items}))
        def evaluate():
            sheet.write_text('\n'.join(map(json.dumps, rows)))
            return self.evaluate(clips, blind_worksheet_path=sheet, answer_key_path=key)
        report = evaluate()
        self.assertEqual(report.transition_matrix[C][C], 1)
        self.assertEqual(report.blind_calibration,
                         ShadowBlindCalibration(.1, .1, 45/70, 45/70, 1, 5, .5, .5, 1/3, 1/3))
        rows[-1].update(blind_transcript='', audio_intelligible=None)
        self.assertEqual(evaluate().blind_calibration,
                         ShadowBlindCalibration(.1, .1, None, None, 1, 4, .5, .5, .5, .5))

    def test_live_shadow_aligns_hesitation_like_production(self):
        text = 'please um deliver the package'
        span = CriticalSpanSpec('filler', 'hesitation', 'um', ('um',))
        sample = SampleSpec('sample', 'batch', 'en', 'test', 'family', 'quiet', text, text,
                            target_phenomenon=TargetPhenomenonSpec('disfluency_spoken', (span,)))
        aligner = MockForcedAlignerBackend({text: [WordAlignment('um', .03, .05)]})
        runner = PipelineRunner(self.policies['shadow_policy'], asr_backend=MockASRBackend(text),
                                aligner_backend=aligner, allow_mock_commit=True)
        result = runner.run_sample(sample)
        self.assertEqual(result.status, 'committed')
        path, = self.root.rglob('attempts/*.json')
        with patch.object(aligner, 'align', wraps=aligner.align) as live_align:
            report = ShadowGateEvaluator.evaluate_attempts([path], aligner_backend=aligner, **self.policies)
        live_align.assert_called_once_with(result.clean_audio_path, text, 'en')
        self.assertEqual(report.shadow_counts, counts(1, 0, 0))

    def test_pipeline_cache_hit_replays_masked_span(self):
        span = CriticalSpanSpec('direction', 'term', 'south', ('south',), ('north',))
        sample = SampleSpec('sample', 'batch', 'en', 'test', 'family', 'street', REF, REF,
                            target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', (span,)))
        runner = PipelineRunner(self.policies['shadow_policy'], asr_backend=MockASRBackend(REF),
                                aligner_backend=MockForcedAlignerBackend(), enable_clean_cache=True,
                                allow_mock_commit=True)
        runner.run_sample(sample)
        with patch('tts_asr_agent.pipeline.measure_local_span_snr_db', return_value={'direction': 0}):
            result = runner.run_sample(replace(sample, sample_variant_id='cached'))
        self.assertIn('clean_cache_hit', [a.stage for a in result.attempts])
        path, = self.root.rglob('attempts/cached.json')
        data = json.loads(path.read_text())
        self.assertEqual(data['critical_spans'][0]['confusable_alternatives'], ['north'])
        report = ShadowGateEvaluator.evaluate_attempts([path], **self.policies)
        self.assertEqual(report.by_condition['street']['legacy'][A], 1)
        self.assertEqual(report.by_phenomenon['minimal_pair_confusion']['shadow'][R], 1)
        changed, = report.changed_items
        self.assertEqual(changed.local_span_snr_db, {'direction': 0})

    def test_secondary_aliases_and_recorded_coverage_override_exact_transcript(self):
        audio = self.root / 'audio.wav'
        write_wav(str(audio), AudioData(16000, (.1,) * 160))
        path = self.root / 'variant.json'

        def attempt(stage, transcript, **evidence):
            return dict(stage=stage, artifact_path=str(audio), report=dict(metrics=dict(
                reference_transcript=REF, auxiliary_asr_transcript=transcript, **evidence)))

        for secondary in ('clean_asr_secondary', 'secondary_clean_asr'):
            with self.subTest(secondary=secondary):
                # The primary failed, but the effective secondary transcript passed.
                # Only the explicit truncation evidence should block final acceptance.
                attempts = [attempt('clean_asr', 'garbled'), attempt(secondary, REF),
                            attempt('final_asr', REF, local_span_snr_db={'color': 30},
                                    missing_or_truncated_span_ids=['color'])]
                path.write_text(json.dumps(dict(sample_id='sample', variant_id='variant',
                    status='review_required', clean_audio_path=str(audio), augmented_audio_path=str(audio),
                    attempts=attempts)))
                report = ShadowGateEvaluator.evaluate_attempts([path], **self.policies)
                self.assertEqual(report.transition_matrix[A][R], 1)
                self.assertEqual(report.changed_items[0].shadow_stage, 'final_asr')

    def test_attempt_exclusions_and_zero_mutation(self):
        clean, final = (self.root / name for name in ('clean.wav', 'final.wav'))
        for path in (clean, final):
            write_wav(str(path), AudioData(16000, (.1,) * 160))
        for name in ('ledger.sqlite3', 'manifest.jsonl'):
            (self.root / name).write_text('untouched sentinel')
        records = self.root / 'runs/test/attempts'
        records.mkdir(parents=True)

        def attempt(stage, path, transcript):
            return dict(stage=stage, artifact_path=str(path), report=dict(metrics=dict(
                reference_transcript=REF, auxiliary_asr_transcript=transcript)))

        c = attempt('clean_asr', clean, REF)
        f = attempt('final_asr', final, NEAR)
        record = dict(sample_id='s', variant_id='v', status='review_required', clean_audio_path=str(clean),
                      augmented_audio_path=str(final), attempts=[c, f, attempt('final_asr', clean, 'unrelated')])
        for i, data in enumerate([record, dict(record, variant_id='clean-only', augmented_audio_path=None,
                                               attempts=[attempt('clean_asr', clean, 'garbled')]),
                                  dict(status='preflight_failed'), dict(status='quarantined'),
                                  dict(record, attempts=[c]), dict(status='infra_failed')]):
            (records / f'{i}.json').write_text(json.dumps(data))
        before = snapshot(self.root)
        result = ShadowGateEvaluator.evaluate_attempts(list(records.glob('*.json')), **self.policies)
        self.assertEqual(result.total_evaluated, 2)
        self.assertEqual(result.excluded_counts, dict(preflight_failed=1, missing_audio=1,
                                                      missing_transcript=1, infra_failed=1))
        self.assertEqual(result.legacy_counts, counts(0, 1, 1))
        self.assertEqual(result.shadow_counts, counts(1, 0, 1))
        for name in ('ledger.sqlite3', 'manifest.jsonl', 'clean.wav', 'runs/test/attempts/0.json'):
            with self.assertRaises(ValueError):
                result.write_report(self.root / name)
        self.assertEqual(before, snapshot(self.root))

    def test_invalid_modes_and_unpaired_blind_inputs(self):
        for role in self.policies:
            wrong = dict(self.policies)
            wrong[role] = next(policy for name, policy in self.policies.items() if name != role)
            with self.assertRaises(ValueError):
                ShadowGateEvaluator.evaluate_clips([], **wrong)
        with self.assertRaises(ValueError):
            self.evaluate([], blind_worksheet_path=self.root / 'worksheet')
