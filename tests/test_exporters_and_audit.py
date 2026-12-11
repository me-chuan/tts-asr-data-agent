"""Exercise the training manifest and blind listening projections on disk."""
from contextlib import closing
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from tts_asr_agent import (BlindAuditKit, BlindAuditSummary, ExportReceipt, GlobalSplitRegistry,
                           LedgerIntegrityError, MockBackendPublishError, Qwen3ASRExporter,
                           SQLiteCommitLedger, SplitLeakageError, StratumAuditMetrics)
from tts_asr_agent.exporters import _Candidate, _select


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = SQLiteCommitLedger(self.root / 'ledger.db')
        self.ledger.start_run('run', 'ds', 'batch', 'plan', 'policy', 'batch', self.root)
        self.output = self.root / 'train.jsonl'

    def wav(self, name, value, frames=200, rate=16000):
        path = self.root / (name + '.wav')
        with wave.open(str(path), 'wb') as w:
            w.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            w.writeframes(struct.pack('<h', value) * frames)
        return path

    def record(self, i, kind='accepted_normal', **wav_args):
        path = self.wav(f'private-{i}', i, **wav_args)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(dataset_id='ds', split='train', run_id='run', sample_id=f'sample-{i}', variant_id=f'var-{i}',
                    spec_hash='spec', audio_path=str(path), clean_audio_path=str(path),
                    audio_sha256=digest, clean_audio_sha256=digest, acceptance_class=kind,
                    training_transcript='There are 2 sunflowers!', actual_tts_adapter='tts',
                    actual_tts_digest='tts-v1', actual_verifier_adapter='asr', actual_verifier_digest='asr-v1',
                    actual_tts_is_mock=False, actual_verifier_is_mock=False)

    def export(self, **kwargs):
        return Qwen3ASRExporter().export(self.ledger, self.output, **kwargs)

    def queue_review(self, record):
        self.ledger.register_clean_artifact(record['clean_audio_sha256'], record['sample_id'], record['variant_id'],
                                            'run', record['clean_audio_path'], 'tts', False, 'tts-v1')
        self.ledger.register_final_review(record)
        review = dict(record, review_id='review', stage='final_asr', verifier_transcript='heard', record_json=record)
        self.ledger.record_slot_outcome('ds', 'plan', None, 'review_required', review_entry=review)

    def adjudicate(self, **kwargs):
        return self.ledger.apply_adjudication('review', reviewer_type='human', blind_transcript='heard',
                                              critical_span_recoverable=True, disposition='accepted_hard', **kwargs)

    def test_production_review_transcript_is_authenticated(self):
        record = self.record(1)
        self.queue_review(record)
        record['training_transcript'] = 'altered'
        with closing(self.ledger._connect()) as db:
            db.execute('UPDATE review_queue SET training_transcript=?,record_json=?', ('altered', json.dumps(record)))
        with self.assertRaisesRegex(MockBackendPublishError, 'final_asr evidence'):
            self.adjudicate()
        self.assertEqual(self.ledger.count(), 0)
        self.assertEqual(len(self.ledger.list_pending_reviews('ds')), 1)

    def test_fresh_ledger_claims_split_without_registry_instance(self):
        record = self.record(1)
        self.queue_review(record)
        with self.assertRaisesRegex(ValueError, 'co-located in the ledger SQLite database'):
            self.adjudicate(split_registry_path=self.root / 'other.db')
        self.assertEqual(self.adjudicate()['applied_status'], 'committed_hard')
        with closing(self.ledger._connect()) as db:
            self.assertEqual(db.execute("SELECT split FROM split_identities WHERE kind='sample_id' AND key=?",
                                        (record['sample_id'],)).fetchone(), ('train',))

    def test_audit_excludes_surplus_attempt_and_no_audio_quarantine(self):
        path = self.root / 'surplus.json'
        path.write_text(json.dumps(dict(status='surplus_verified')))
        sheet, key = BlindAuditKit.build_worksheet_from_attempts([path], output_dir=self.root / 'attempts')
        self.assertEqual(read_rows(sheet), [])
        self.assertEqual(json.loads(key.read_text())['excluded_counts'], {'surplus_verified': 1})
        write_rows(self.output, [dict(status='quarantined')])
        sheet, key = BlindAuditKit.build_worksheet_from_ledger(self.ledger, quarantine_path=self.output,
                                                              output_dir=self.root / 'ledger')
        self.assertEqual(read_rows(sheet), [])
        self.assertEqual(json.loads(key.read_text())['excluded_counts'], {'missing_audio': 1})

    def test_unscored_rejection_stratum_leaves_population_rates_undefined(self):
        self.queue_review(self.record(1))
        write_rows(self.output, [dict(self.record(2), status='quarantined')])
        sheet, key = BlindAuditKit.build_worksheet_from_ledger(self.ledger, quarantine_path=self.output,
                                                              output_dir=self.root / 'audit')
        rows = read_rows(sheet)
        rows[0].update(blind_transcript='heard', audio_intelligible=True)
        write_rows(sheet, rows)
        result = BlindAuditKit.score_worksheet(sheet, key)
        self.assertIsNone(result.false_reject_rate)
        self.assertIsNone(result.population_weighted_error_rate)

    def test_schema_and_pcm(self):
        record = self.record(17)
        self.ledger.commit_variant(record)
        self.export()
        row, = read_rows(self.output)
        self.assertTrue(row['id'])
        self.assertEqual(row, dict(id=row['id'], audio=record['audio_path'], source_audio=record['audio_path'],
                                   audio_container=None, audio_byte_offset=None, audio_format='file',
                                   start_sample_16k=0, end_sample_16k=200, sample_rate=16000,
                                   channel_policy='mono_mean', preprocessing_id='tts_asr_agent_pcm16_to_f32_16k_v1',
                                   pcm_float32_sha256=hashlib.sha256(struct.pack('<f', 17/32768) * 200).hexdigest(),
                                   duration_sec=200/16000, text='language English<asr_text>There are 2 sunflowers!',
                                   prompt=''))

    def test_overlong(self):
        self.ledger.commit_variant(self.record(1, frames=30*16000 + 1))
        with self.assertRaisesRegex(ValueError, 'duration'):
            self.export()
        self.assertFalse(self.output.exists())

    def test_wrong_rate(self):
        self.ledger.commit_variant(self.record(1, rate=8000))
        with self.assertRaisesRegex(ValueError, '16000'):
            self.export()

    def test_mock_ledger(self):
        self.ledger = SQLiteCommitLedger(self.root / 'mock.db', allow_mock_commit=True)
        with self.assertRaises(MockBackendPublishError):
            self.export()

    def test_tampered_wav(self):
        record = self.record(12)
        self.ledger.commit_variant(record)
        self.wav('private-12', 13)
        with self.assertRaises(LedgerIntegrityError):
            self.export()

    def test_holdout(self):
        self.ledger.commit_variant(self.record(8))
        registry = GlobalSplitRegistry(self.root / 'registry.db')
        pcm = hashlib.sha256(struct.pack('<f', 8/32768) * 200).hexdigest()
        registry.register_identities({'pcm_float32_sha256': [pcm]}, 'test', 'holdout')
        with self.assertRaises(SplitLeakageError):
            self.export(split_registry=registry)
        self.assertFalse(self.output.exists())

    def test_mixing_and_receipt(self):
        for i in range(1, 9):
            self.ledger.commit_variant(self.record(i, 'accepted_normal' if i <= 3 else 'accepted_hard'))
        anchors = self.root / 'anchors.jsonl'
        write_rows(anchors, [dict(audio=self.wav('real', 19).name, transcript='Anchor')])
        receipt = self.export(real_anchor_jsonl=anchors, target_real_ratio=1/3,
                              max_hard_share=0.25, max_duplication_factor=2)
        rows = read_rows(self.output)
        exposures = Counter(Path(r['audio']).stem for r in rows)
        self.assertEqual(exposures['real'], 2)
        self.assertEqual(max(exposures.values()), 2)
        self.assertEqual(sum(exposures[f'private-{i}'] for i in range(4, 9)), 1)
        self.assertEqual(len({r['id'] for r in rows}), 6)
        self.assertIsInstance(receipt, ExportReceipt)
        self.assertEqual((receipt.target_real_ratio, receipt.realized_real_share, receipt.ratio_feasible),
                         (1/3, 1/3, True))
        self.assertEqual((receipt.total_rows, receipt.synth_rows, receipt.real_rows,
                          receipt.accepted_normal_rows, receipt.accepted_hard_rows), (6, 4, 2, 3, 1))
        self.assertEqual((receipt.real_share, receipt.hard_share_of_synth, receipt.max_duplication_used),
                         (1/3, 0.25, 2))
        self.assertEqual(receipt.manifest_sha256, hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(json.loads((self.output.with_suffix('.export_receipt.json')).read_text()), asdict(receipt))

    def test_select_never_undershoots_target_real_share(self):
        # 0.6/0.4 is 1.4999999999999998 in floating point; rounding the 55.5
        # anchor count down used to produce a 59.78% real share.
        def candidates(count, kind, prefix):
            return [_Candidate(row={'pcm_float32_sha256': f'{prefix}-{i}', 'duration_sec': 3.0},
                               kind=kind, parent=f'{prefix}-parent-{i}', clean_seconds=3.0)
                    for i in range(count)]
        for anchors in (54, 56):
            with self.subTest(anchors=anchors):
                synth = candidates(36, 'accepted_normal', 'synth')
                real = candidates(anchors, 'real', 'real')
                selected = _select(list(synth), list(real), .6, .25, 3, random.Random(0))
                reals = sum(candidate.kind == 'real' for candidate in selected)
                self.assertGreaterEqual(reals / len(selected), .6 - 1e-12, (reals, len(selected)))
                if anchors == 54:
                    self.assertTrue(math.isclose(reals / len(selected), .6))

    def check_blind(self, sheet, keyfile):
        self.assertEqual((sheet.name, keyfile.name), ('blind_worksheet.jsonl', 'answer_key.json'))
        self.assertEqual(keyfile.stat().st_mode & 0o077, 0)
        rows, key = read_rows(sheet), json.loads(keyfile.read_text())['items']
        self.assertEqual(set(key), {r['audit_item_id'] for r in rows})
        for r in rows:
            token = r['audit_item_id']
            self.assertRegex(token, r'^[0-9a-f]{32}$')
            path = Path(r['audio_path'])
            self.assertEqual(path, sheet.parent / 'blind_audio' / (token + '.wav'))
            self.assertEqual(path.read_bytes(), Path(key[token]['audio_path']).read_bytes())
            self.assertEqual(r, dict(audit_item_id=token, audio_path=str(path), duration_sec=200/16000,
                                     blind_transcript='', critical_span_recoverable=None,
                                     audio_intelligible=None, notes=''))
        return rows, key

    def test_ledger_audit_all_strata(self):
        for i in range(4):
            self.ledger.commit_variant(self.record(i))
        review = dict(self.record(4), verifier_transcript='private prediction', stage='final_asr',
                      review_id='review', record_json={})
        self.ledger.record_slot_outcome('ds', 'plan', None, 'review_required', review_entry=review)
        quarantine = self.root / 'quarantine.jsonl'
        write_rows(quarantine, [dict(self.record(5), status='quarantined')])
        sheet, keyfile = BlindAuditKit.build_worksheet_from_ledger(
            self.ledger, output_dir=self.root / 'audit', quarantine_path=quarantine, sample_per_stratum=2)
        rows, key = self.check_blind(sheet, keyfile)
        self.assertEqual(Counter(item['stratum'] for item in key.values()),
                         dict(accepted=2, review_required=1, quarantined=1))
        # Both accepted responses match after OpenASR normalization, but one is unintelligible.
        accepted = 0
        for row in rows:
            item = key[row['audit_item_id']]
            row.update(blind_transcript='there are two sunflowers', audio_intelligible=True)
            if item['stratum'] == 'accepted':
                row['audio_intelligible'] = bool(accepted)
                accepted += 1
            elif item['stratum'] == 'quarantined':
                row['blind_transcript'] = 'wrong'
        write_rows(sheet, rows)
        result = BlindAuditKit.score_worksheet(sheet, keyfile)
        self.assertIsInstance(result, BlindAuditSummary)
        self.assertEqual(result.strata['accepted'], StratumAuditMetrics(4, 2, 2, 1, 0.5, 0, 0))
        self.assertEqual(result.false_accept_rate, 1/2)
        self.assertEqual(result.false_reject_rate, 1/2)
        self.assertEqual(result.population_weighted_error_rate, (4/2 + 1)/6)

    def test_attempt_files_and_compounds(self):
        attempts = self.root / 'attempts'
        attempts.mkdir()
        for i, status in enumerate(('committed', 'quarantined', 'review_required')):
            path = str(self.wav(f'{status}-sunflower', i))
            metrics = dict(reference_transcript='Sunflower!', auxiliary_asr_transcript='private',
                           critical_span='sunflower')
            record = dict(sample_id=str(i), variant_id=str(i), augmented_audio_path=path, status=status,
                          attempts=[dict(stage='final_asr', artifact_path=path, report=dict(metrics=metrics))])
            (attempts / f'{i}.json').write_text(json.dumps(record))
        sheet, keyfile = BlindAuditKit.build_worksheet_from_attempts(attempts.glob('*.json'), output_dir=self.root)
        rows, key = self.check_blind(sheet, keyfile)
        self.assertEqual({v['stratum'] for v in key.values()}, {'accepted', 'review_required', 'quarantined'})
        for row in rows:
            row['blind_transcript'] = 'sun flower'
        write_rows(sheet, rows)
        with patch.dict(sys.modules, kaldialign=None):
            result = BlindAuditKit.score_worksheet(sheet, keyfile)
            self.assertFalse(result.compound_alignment)
            self.assertEqual(result.strata['accepted'].openasr_wer, 2)
        if importlib.util.find_spec('kaldialign') is not None:
            result = BlindAuditKit.score_worksheet(sheet, keyfile)
            self.assertTrue(result.compound_alignment)
            self.assertEqual(result.strata['accepted'].canonical_wer, 2)
            self.assertEqual(result.strata['accepted'].openasr_wer, 0)

    def test_missing_split_fails_closed(self):
        record = self.record(1)
        del record['split']
        self.ledger.commit_variant(record)
        with self.assertRaisesRegex(SplitLeakageError, 'valid split'):
            self.export()
        self.assertFalse(self.output.exists())

    def test_explicit_split_without_registry(self):
        self.ledger = SQLiteCommitLedger(self.root / 'mock.db', allow_mock_commit=True)
        self.ledger.start_run('run', 'ds', 'batch', 'plan', 'policy', 'batch', self.root)
        options = dict(split_registry=None, allow_mock_export=True)
        anchors = self.root / 'anchors.jsonl'
        write_rows(anchors, [dict(audio=self.wav('real', 2).name, transcript='Anchor', split='test')])
        with self.assertRaises(SplitLeakageError):
            self.export(real_anchor_jsonl=anchors, **options)
        self.ledger.commit_variant(dict(self.record(1), split='test'))
        with self.assertRaises(SplitLeakageError):
            self.export(**options)
        self.assertFalse(self.output.exists())

    def test_production_registry_and_duplication_limits(self):
        with self.assertRaises(SplitLeakageError):
            self.export(split_registry=None)
        with self.assertRaises(ValueError):
            self.export(max_duplication_factor=4)
        self.ledger.commit_variant(self.record(1))
        registry = GlobalSplitRegistry(self.ledger.db_path)
        registry.register_identities({'sample_id': ['qwen3-000000000']}, 'diag', 'diagnostics')
        with self.assertRaises(SplitLeakageError):
            self.export()
        self.assertFalse(self.output.exists())

    def test_real_anchor_integrity(self):
        anchors = self.root / 'anchors.jsonl'
        row = dict(audio=self.wav('real', 7).name, transcript='Anchor')
        digest = hashlib.sha256(struct.pack('<f', 7/32768) * 200).hexdigest()
        for field in ('pcm_float32_sha256', 'pcm_sha256'):
            with self.subTest(field=field):
                self.wav('real', 7)
                write_rows(anchors, [dict(row, **{field: digest})])
                self.export(real_anchor_jsonl=anchors)
                self.wav('real', 8)
                with self.assertRaisesRegex(LedgerIntegrityError, field):
                    self.export(real_anchor_jsonl=anchors)
        for changes in (dict(audio='missing.wav'), dict(audio=self.wav('8k', 1, rate=8000).name),
                        dict(audio=self.wav('empty', 1, frames=0).name),
                        dict(end_sample_16k=199), dict(start_sample_16k=1)):
            with self.subTest(changes=changes):
                write_rows(anchors, [dict(row, **changes)])
                with self.assertRaises(LedgerIntegrityError):
                    self.export(real_anchor_jsonl=anchors)

    def test_manifest_scoped_receipts(self):
        self.ledger.commit_variant(self.record(1))
        self.export()
        self.ledger.commit_variant(self.record(2))
        other = self.root / 'second.jsonl'
        Qwen3ASRExporter().export(self.ledger, other)
        self.assertNotEqual(self.output.read_bytes(), other.read_bytes())
        for manifest in (self.output, other):
            receipt = json.loads(manifest.with_suffix('.export_receipt.json').read_text())
            self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), receipt['manifest_sha256'])

    def test_attempt_exclusion_counts(self):
        base = self.record(1)
        records = [dict(status='infra_failed'), dict(status='clean_verified'),
                   dict(status='quarantined', error='preflight_failed'),
                   dict(base, status='review_required', training_transcript=' '), dict(base, status='accepted')]
        paths = []
        for i, record in enumerate(records):
            path = self.root / f'attempt-{i}.json'
            path.write_text(json.dumps(record))
            paths.append(path)
        sheet, key = BlindAuditKit.build_worksheet_from_attempts(paths, output_dir=self.root)
        expected = dict(infra_failed=1, clean_verified=1, missing_audio=1, missing_transcript=1)
        self.assertEqual(json.loads(key.read_text())['excluded_counts'], expected)
        summary = BlindAuditKit.score_worksheet(sheet, key)
        self.assertEqual(summary.excluded_counts, expected)
        self.assertEqual(len(read_rows(sheet)), 1)

    def test_weighted_rejections_and_unintelligible_accept(self):
        key, rows = {}, []
        for stratum, population, sample in [('accepted', 2, 2), ('review_required', 1000, 10), ('quarantined', 10, 10)]:
            for i in range(sample):
                token = f'{stratum}-{i}'
                key[token] = dict(stratum=stratum, population_size=population, training_transcript='yes')
                row = dict(audit_item_id=token, audio_intelligible=True, critical_span_recoverable=None,
                           blind_transcript='yes' if stratum == 'quarantined' else 'no')
                if stratum == 'accepted':
                    row.update(blind_transcript='', audio_intelligible=False if i == 0 else None)
                rows.append(row)
        keyfile = self.root / 'answer_key.json'
        keyfile.write_text(json.dumps(dict(items=key, excluded_counts={})))
        write_rows(self.output, rows)
        result = BlindAuditKit.score_worksheet(self.output, keyfile)
        self.assertAlmostEqual(result.false_reject_rate, 10/1010)
        self.assertEqual(result.strata['accepted'].scored_count, 1)
        self.assertEqual(result.false_accept_rate, 1)

    def test_private_presentation_seed(self):
        for i in range(10):
            self.ledger.commit_variant(self.record(i))

        def order(**kwargs):
            sheet, keyfile = BlindAuditKit.build_worksheet_from_ledger(
                self.ledger, output_dir=self.root, seed=42, sample_per_stratum=6, **kwargs)
            key = json.loads(keyfile.read_text())['items']
            return [key[row['audit_item_id']]['sample_id'] for row in read_rows(sheet)]

        with patch('tts_asr_agent.audit.secrets.randbits', side_effect=[1, 2]) as entropy:
            a, b = order(), order()
            self.assertEqual(a, order(presentation_seed=1))
            self.assertEqual(b, order(presentation_seed=2))
            self.assertEqual(entropy.call_count, 2)
        self.assertCountEqual(a, b)
        self.assertNotEqual(a, b)
