import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tts_asr_agent import (
    DiagnosticJoiner, DiagnosticSnapshot, GlobalSplitRegistry, SplitLeakageError,
    load_diagnostic_snapshot, query_confusion_pairs, query_diagnostic_slices,
    query_real_pool_inventory, save_diagnostic_snapshot,
)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = dict(reference_manifest_path=self.root / 'refs.jsonl',
                          predictions_path=self.root / 'pred.jsonl.gz',
                          acoustic_tags_path=self.root / 'tags.jsonl',
                          cluster_assignments_path=self.root / 'clusters.jsonl')
        self.rows = {key: [] for key in self.paths}
        self.example('please send fifteen boxes', 'please send fifty boxes', 0)
        self.example('please send fifteen boxes', 'please send fifty boxes', 0)
        self.example('please send fifteen boxes', 'kindly lend fifty boxes', 1, noisy=True)
        self.example('please send fifteen boxes', 'kindly lend fifty boxes', 1, noisy=True)
        self.example('please call Seattle', 'please call cattle', 2)
        self.example('please call Seattle', 'please call cattle', 2)
        self.example('please call NASA', 'please call napa', 2)
        self.example('please call tomorrow', 'please call tonight', 3)
        self.example('please call tomorrow', 'please call tomorrow', 3)
        self.example('serve ice cream', 'serve icecream', 4)
        for key, rows in self.rows.items():
            self.write(key, rows if key == 'reference_manifest_path' else reversed(rows))

    def example(self, ref, hyp, cluster, noisy=False):
        n = len(self.rows['reference_manifest_path'])
        identity = {'sample_id': f'private-id-{n}'}
        self.rows['reference_manifest_path'].append(dict(identity, dataset='calls', reference=ref,
            audio=f'/private/audio/{n}.flac', speaker_id=f'private-spk-{n}', parent_id=f'private-rec-{cluster}'))
        self.rows['predictions_path'].append(dict(identity, prediction=hyp))
        self.rows['acoustic_tags_path'].append(dict(identity, tags={
            'audio_quality': {'snr_db': 4 if noisy else 25},
            'room_acoustic': {'rt60_sec': 0.8 if noisy else 0.1}}))
        self.rows['cluster_assignments_path'].append(dict(identity, cluster=cluster))

    def write(self, key, rows):
        path = self.paths[key]
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'wt', encoding='utf-8') as out:
            for row in rows:
                out.write(json.dumps(row) + '\n')

    def build(self, **changes):
        # Synthetic offline join fixtures; registry-boundary tests supply a real registry.
        changes.setdefault('allow_unverified_split', True)
        return DiagnosticJoiner.build_snapshot(target_asr_checkpoint_id='checkpoint-01', **(self.paths | changes))

    def test_function_word_deletion_cause(self):
        rows = {key: [] for key in self.paths}
        for index in range(6):
            identity = {'sample_id': f'deletion-{index}'}
            rows['reference_manifest_path'].append(dict(
                identity, dataset='urgent2024', reference='and the team is in the room',
                audio=f'/x/{index}.flac', speaker_id=f'speaker-{index}',
                parent_id=f'recording-{index}'))
            rows['predictions_path'].append(dict(identity, prediction='team room'))
            rows['acoustic_tags_path'].append(dict(identity, tags={
                'audio_quality': {'snr_db': 25},
                'room_acoustic': {'rt60_sec': 0.1}}))
            rows['cluster_assignments_path'].append(dict(identity, cluster=2))
        for key, values in rows.items():
            self.write(key, values)
        snapshot = self.build()
        self.assertEqual(snapshot.slices[0].suspected_root_cause,
                         'unstressed_function_word_deletion')
        self.assertGreater(snapshot.slices[0].confusion_patterns[0].count, 0)

    def test_matched_controls_and_confusions(self):
        snapshot = self.build()
        slices = {s.cluster_id: s for s in query_diagnostic_slices(snapshot, snapshot.tagger_version)}
        self.assertEqual({k: s.suspected_root_cause for k, s in slices.items()}, {
            0: 'minimal_pair_or_numeric', 1: 'acoustic_degradation', 2: 'lexical_or_domain_oov',
            3: 'single_speaker_outlier', 4: 'mixed_or_moderate'})
        clean, noisy = slices[0], slices[1]
        self.assertEqual((clean.critical_error_rate, clean.ordinary_error_rate, clean.wer), (1, 0, 0.25))
        self.assertEqual(noisy.acoustic_condition, 'noisy-reverb')
        self.assertAlmostEqual(noisy.ordinary_error_rate, 2 / 3)
        self.assertEqual(slices[4].word_errors, 0)  # compound match
        pair, = query_confusion_pairs(snapshot, clean.slice_id, top_k=1)
        self.assertEqual((pair.reference_token, pair.hypothesis_token, pair.token_class), ('15', '50', 'numeric'))
        self.assertEqual((pair.count, pair.speaker_count, pair.recording_count), (2, 2, 1))
        self.assertEqual({p.token_class for p in slices[2].confusion_patterns}, {'entity', 'acronym'})
        self.assertEqual(query_diagnostic_slices(snapshot, min_support=3), (slices[2],))
        with self.assertRaises(ValueError):
            query_diagnostic_slices(snapshot, 'different_version')

    def test_fail_closed_ids(self):
        for key, rows in self.rows.items():
            for label, invalid in [('duplicate', rows + rows[:1]), ('missing', rows[1:]),
                                   ('extra', rows + [dict(rows[0], sample_id='extra')]),
                                   ('absent_id', [{k: v for k, v in rows[0].items() if k != 'sample_id'}] + rows[1:])]:
                with self.subTest(table=key, case=label):
                    self.write(key, invalid)
                    with self.assertRaisesRegex(ValueError, 'sample_id'):
                        self.build()
            self.write(key, rows)

    def test_cluster_bounds(self):
        rows = self.rows['cluster_assignments_path']
        self.write('cluster_assignments_path', [dict(rows[0], cluster=12)] + rows[1:])
        with self.assertRaisesRegex(ValueError, 'K=12'):
            self.build()

    def test_sanitized_round_trip_and_no_clobber(self):
        snapshot = self.build()
        path = self.root / 'snapshot.json'
        save_diagnostic_snapshot(snapshot, path)
        saved = path.read_text()
        for row in self.rows['reference_manifest_path']:
            for field in ('reference', 'audio', 'sample_id', 'speaker_id', 'parent_id'):
                self.assertNotIn(row[field], saved)
        for row in self.rows['predictions_path']:
            self.assertNotIn(row['prediction'], saved)
        loaded = load_diagnostic_snapshot(path)
        self.assertEqual(snapshot, loaded)
        self.assertEqual(snapshot.snapshot_id, loaded.snapshot_id)
        with self.assertRaises(FileExistsError):
            save_diagnostic_snapshot(snapshot, path, overwrite=False)
        self.assertEqual(saved, path.read_text())
        for unsafe in ('/private/file.wav', 'a verbatim sentence'):
            with self.assertRaises(ValueError):
                DiagnosticSnapshot.from_dict(dict(snapshot.to_dict(), dataset_split_id=unsafe))

    def test_reserved_names_and_alias(self):
        for name in ('test_all.jsonl', 'audit_manifest.jsonl', 'audit_small.jsonl',
                     'dev_small.jsonl', 'DEV.JSONL', 'Test_All.jsonl', 'openasr_rsi_v2/data/dev.jsonl'):
            with self.subTest(name=name), self.assertRaises(SplitLeakageError):
                self.build(reference_manifest_path=self.root / name, dataset_split_id='custom')
        alias = self.root / 'alias.jsonl'
        alias.symlink_to(self.root / 'Test_All.jsonl')
        with self.assertRaises(SplitLeakageError):
            self.build(reference_manifest_path=alias)

    def test_pinned_dev_reference(self):
        dev = self.root / 'dev.jsonl'
        content = self.paths['reference_manifest_path'].read_bytes()
        dev.write_bytes(content)
        pin = hashlib.sha256(content).hexdigest()
        joiner = DiagnosticJoiner(approved_dev_manifest_sha256=pin.upper())
        args = dict(self.paths, reference_manifest_path=dev, target_asr_checkpoint_id='base')
        for split in ('diag', 'dev_select'):
            with self.subTest(split=split):
                self.assertTrue(joiner.build_snapshot(**args, dataset_split_id=split).slices)

        # Only the pinned reference may bypass registry overlap checks, not sidecars.
        registry = GlobalSplitRegistry(self.root / 'registry.sqlite')
        registry.register_identities({'reference_audio_hash': {'held'}}, 'audit', 'sealed')
        rows = self.rows['predictions_path']
        self.write('predictions_path', [dict(rows[0], reference_audio_hash='held'), *rows[1:]])
        with self.assertRaises(SplitLeakageError):
            joiner.build_snapshot(**args, split_registry=registry)

        for name in ('audit_manifest.jsonl', 'test_all.jsonl', 'dev_small.jsonl', 'audit_small.jsonl'):
            other = self.root / name
            other.write_bytes(content)
            with self.subTest(name=name), self.assertRaises(SplitLeakageError):
                joiner.build_snapshot(**dict(args, reference_manifest_path=other), allow_unverified_split=True)
        dev.write_bytes(content + b'\n')
        with self.assertRaises(SplitLeakageError):
            joiner.build_snapshot(**args, allow_unverified_split=True)

    def test_invalid_dev_pin(self):
        for pin in ('g' * 64, 'a' * 63, True, 42):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                DiagnosticJoiner(approved_dev_manifest_sha256=pin)

    def test_registry_collision(self):
        registry = GlobalSplitRegistry(self.root / 'registry.sqlite')
        held = self.root / 'held.jsonl'
        held.write_text(json.dumps({'sample_id': 'private-id-0', 'text': 'unrelated'}) + '\n')
        registry.import_holdout_manifest(held)
        with self.assertRaises(SplitLeakageError):
            self.build(split_registry=registry)

    def test_real_inventory_filters(self):
        row = dict(domain='calls', phenomenon='numeric', cluster=1, speaker_id='alice', recording_id='a')
        pool = [row, dict(row, recording_id='b'), dict(row, domain='books'),
                dict(row, phenomenon='name'), dict(row, cluster=2)]
        self.assertEqual(query_real_pool_inventory(pool, 'calls', 'numeric', {'cluster': 1}),
                         {'sample_count': 2, 'speaker_count': 1, 'recording_count': 2})

    def test_split_verification_and_cluster_defaults(self):
        with self.assertRaisesRegex(SplitLeakageError, 'split_registry'):
            DiagnosticJoiner.build_snapshot(**self.paths, target_asr_checkpoint_id='base')
        with self.assertRaisesRegex(ValueError, 'cluster assignments'):
            self.build(cluster_assignments_path=None)
        clustered = self.build()
        unclustered = self.build(cluster_assignments_path=None, require_clusters=False)
        for snapshot, expected in ((clustered, True), (unclustered, False)):
            self.assertIs(snapshot.has_acoustic_clusters, expected)
            self.assertIs(snapshot.to_dict()['has_acoustic_clusters'], expected)
            self.assertTrue(all((s.cluster_id is not None) == expected for s in snapshot.slices))

    def test_renamed_manifest_and_contaminated_sidecar(self):
        registry = GlobalSplitRegistry(self.root / 'registry.sqlite')
        renamed = self.root / 'my_dev_copy.jsonl'
        held = self.root / 'DEV.JSONL'
        held.write_bytes(self.paths['reference_manifest_path'].read_bytes())
        registry.import_holdout_manifest(held, split='dev')
        renamed.write_bytes(held.read_bytes())
        with self.assertRaises(SplitLeakageError):
            self.build(reference_manifest_path=renamed, split_registry=registry)

        other = GlobalSplitRegistry(self.root / 'other.sqlite')
        other.register_identities({'reference_audio_hash': {'sealed-hash'}}, 'audit', 'sealed')
        self.assertTrue(self.build(split_registry=other).has_acoustic_clusters)
        rows = self.rows['predictions_path']
        self.write('predictions_path', rows[:-1] + [dict(rows[-1], reference_audio_hash='sealed-hash')])
        with self.assertRaises(SplitLeakageError):
            self.build(split_registry=other)

    def test_legacy_clustered_snapshot_infers_cluster_flag(self):
        snapshot = self.build()
        legacy = snapshot.to_dict()
        del legacy['has_acoustic_clusters']
        loaded = DiagnosticSnapshot.from_dict(legacy)
        self.assertIs(loaded.has_acoustic_clusters, True)
        self.assertEqual(loaded, snapshot)
