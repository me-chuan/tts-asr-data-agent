import json
from pathlib import Path
import sys
import tempfile
import unittest

from tts_asr_agent.diagnostics import ConfusionPattern, DiagnosticSliceSummary, DiagnosticSnapshot
from tts_asr_agent.models import DatasetPolicy, content_hash
from tts_asr_agent.prompt_planner import (
    collect_evidence, filter_loopback, finalize_prompt_plan, plan_prompt_candidates,
    spoken_number, validate_candidates,
)

SLICE = 'urgent2024:unknown-unknown:2'


def fixture_snapshot(pairs):
    slice_summary = DiagnosticSliceSummary(
        slice_id=SLICE, dataset='urgent2024', acoustic_condition='unknown-unknown', cluster_id=2,
        sample_count=169, speaker_count=169, recording_count=0, reference_words=3078,
        word_errors=431, reference_chars=12690, char_errors=1366, critical_words=259,
        critical_errors=40, ordinary_words=2819, ordinary_errors=349,
        suspected_root_cause='minimal_pair_or_numeric', confusion_patterns=tuple(pairs))
    return DiagnosticSnapshot('ckpt', 'split', 'tagger', 'v1', (slice_summary,), True)


class PromptPlannerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dev = self.root / 'dev.jsonl'
        self.dev.write_text(''.join(json.dumps(row) + '\n' for row in [
            dict(sample_id='u1', dataset='urgent2024', reference='and the team is ready for review'),
            dict(sample_id='u2', dataset='urgent2024', reference='it is the plan of the quarter'),
            dict(sample_id='u3', dataset='calls', reference='send the boxes to the office'),
        ]))
        self.pairs = [ConfusionPattern('and', '_eps', 'ordinary', 13, 12, 0),
                      ConfusionPattern('the', '_eps', 'ordinary', 12, 11, 0),
                      ConfusionPattern('15', '50', 'ordinary', 2, 2, 0)]
        self.snapshot = fixture_snapshot(self.pairs)
        self.policy = DatasetPolicy('en', 'urgent2024', str(self.root), target_sample_count=2,
                                    target_duration_range_sec=(2.0, 15.0))

    def test_evidence_collects_pairs_words_and_reference_texts(self):
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        self.assertEqual(evidence['domain'], 'urgent2024')
        self.assertEqual(evidence['target_words'], ['and', 'the', 'fifteen'])
        self.assertEqual(evidence['target_function_words'], ['and', 'the'])
        self.assertEqual(evidence['target_content_words'], ['fifteen'])
        self.assertEqual(evidence['critical_confusions'], [])
        self.assertEqual(evidence['target_phenomenon'], 'minimal_pair_confusion')
        self.assertEqual(evidence['word_range'], {'min': 10, 'max': 23, 'mean': 3078 / 169})
        self.assertEqual(len(evidence['reference_texts']), 2)
        self.assertNotIn('send the boxes', ' '.join(evidence['reference_texts']))
        self.assertEqual(evidence['slice_stats']['samples'], 169)

    def test_slice_local_examples_and_error_contexts(self):
        clusters = self.root / 'clusters.jsonl'
        clusters.write_text(''.join(json.dumps(row) + '\n' for row in [
            dict(sample_id='u1', cluster=2), dict(sample_id='u2', cluster=2),
            dict(sample_id='u3', cluster=0)]))
        predictions = self.root / 'pred.jsonl'
        predictions.write_text(''.join(json.dumps(row) + '\n' for row in [
            dict(sample_id='u1', prediction='the team is ready for review'),
            dict(sample_id='u2', prediction='it is the plan of the quarter')]))
        evidence = collect_evidence(self.snapshot, SLICE, self.dev,
                                    predictions_path=predictions,
                                    cluster_assignments_path=clusters)
        self.assertEqual(len(evidence['error_examples']), 1)
        self.assertEqual(evidence['error_examples'][0]['ref'],
                         'and the team is ready for review')
        self.assertTrue(evidence['error_contexts'])
        self.assertIn('and', evidence['error_contexts'][0])
        self.assertNotIn('send the boxes', ' '.join(evidence['reference_texts']))

    def test_near_duplicate_and_question_mark(self):
        from tts_asr_agent.prompt_planner import PromptCandidate, _parse_candidates
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        def candidate(index, text, covered=('and', 'the')):
            return PromptCandidate(f'p{index}', text, 'minimal_pair_confusion', covered, 'intent',
                                   content_hash(dict(text=text)))
        accepted, rejected = validate_candidates([
            candidate(1, 'The report is in the folder and it is ready.'),
            candidate(2, 'The report is in the folder and the team is ready.'),
        ], evidence, self.policy)
        self.assertEqual([item.text for item in accepted],
                         ['The report is in the folder and it is ready.'])
        self.assertIn('near_duplicate_utterance', rejected[0]['failures'])
        parsed = _parse_candidates(
            json.dumps({'candidates': [dict(
                text='Do you know if the train is on time or late?',
                target_phenomenon='function_word_deletion', covered_words=['the', 'or'],
                intent='question')]}),
            planner_kind='command', model='m', revision='r', prompt_hash='a' * 64,
            default_phenomenon='function_word_deletion')
        self.assertTrue(parsed[0].text.endswith('?'))
        self.assertEqual(parsed[0].target_phenomenon, 'function_word_deletion')

    def test_request_includes_style_and_avoided_openings(self):
        from tts_asr_agent.prompt_planner import _request
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        request = _request(evidence, 12, existing=['The plan is clear today.'],
                           style='polite question')
        user = json.loads(request['messages'][1]['content'])
        self.assertEqual(user['required_style'], 'polite question')
        self.assertIn('the', user['avoid_repeating_openings'])
        self.assertEqual((user['constraints']['min_words'], user['constraints']['max_words']),
                         (10, 23))
        self.assertEqual(user['constraints']['allow_question_mark'], True)
        self.assertIn('target_function_words', user)
        self.assertIn('error_contexts', user)

    def test_candidate_dict_round_trip(self):
        from tts_asr_agent.prompt_planner import PromptCandidate
        candidate = PromptCandidate('p1', 'The plan is clear and the team is ready today.',
                                    'minimal_pair_confusion', ('the', 'and'), 'intent',
                                    'a' * 64, planner_kind='rule', planner_model='m',
                                    planner_revision='r1', prompt_hash='b' * 64)
        self.assertEqual(PromptCandidate.from_dict(candidate.to_dict()), candidate)

    def test_spoken_number(self):
        self.assertEqual(spoken_number('15'), 'fifteen')
        self.assertEqual(spoken_number('50'), 'fifty')
        self.assertEqual(spoken_number('hundred'), 'hundred')

    def test_command_planner_validation_and_prompt_hash(self):
        response = json.dumps({'candidates': [
            dict(text='The revenue is strong today and the outlook looks steady now.',
                 target_phenomenon='minimal_pair_confusion', covered_words=['and', 'the'],
                 intent='retain function words'),
            dict(text='I think the margin is steady and we can share it soon.',
                 target_phenomenon='minimal_pair_confusion', covered_words=['the', 'and'],
                 intent='retain function words'),
        ]})
        config = dict(type='command', model='test-model', revision='r1',
                      command=[sys.executable, '-c', f'print({response!r})'])
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        accepted, rejected, meta = plan_prompt_candidates(evidence, config, self.policy, count=2)
        self.assertEqual([candidate.text for candidate in accepted], [
            'The revenue is strong today and the outlook looks steady now.',
            'I think the margin is steady and we can share it soon.'])
        self.assertEqual(meta['kind'], 'command')
        self.assertEqual(len(meta['prompt_hash']), 64)
        self.assertTrue(Path(meta['raw_output_path']).is_file())
        self.assertEqual(len(Path(meta['raw_output_path']).read_text().splitlines()), 1)
        self.assertTrue(all(len(candidate.sha256) == 64 for candidate in accepted))
        self.assertTrue(any(item['candidate_id'] == 'coverage' for item in rejected))

    def test_rule_validation_rejects_digits_and_duplicates(self):
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        from tts_asr_agent.prompt_planner import PromptCandidate
        def candidate(index, text, covered=('and',)):
            return PromptCandidate(f'p{index}', text, 'minimal_pair_confusion', covered, 'intent',
                                   content_hash(dict(text=text)))
        accepted, rejected = validate_candidates([
            candidate(1, 'The team is ready and the plan is clear today.'),
            candidate(2, 'The team is ready and the plan is clear today.'),
            candidate(3, 'The team is ready and the plan 15 is clear.'),
            candidate(4, 'The plan is clear.'),
        ], evidence, self.policy)
        self.assertEqual([item.text for item in accepted], ['The team is ready and the plan is clear today.'])
        failures = {item['candidate_id']: item['failures'] for item in rejected}
        self.assertIn('duplicate_utterance', failures['p2'])
        self.assertIn('digits_or_underscore', failures['p3'])

    def test_loopback_filter_and_plan_hash(self):
        evidence = collect_evidence(self.snapshot, SLICE, self.dev)
        response = json.dumps({'candidates': [
            dict(text='The revenue is strong today and the outlook looks steady now.',
                 target_phenomenon='minimal_pair_confusion', covered_words=['and', 'the'], intent='a'),
            dict(text='I think the margin is steady and we can share it soon.',
                 target_phenomenon='minimal_pair_confusion', covered_words=['the', 'and'], intent='b'),
        ]})
        config = dict(type='command', model='m', revision='r1',
                      command=[sys.executable, '-c', f'print({response!r})'])
        accepted, _, meta = plan_prompt_candidates(evidence, config, self.policy, count=2)
        records = [dict(candidate_id=accepted[0].candidate_id, word_accuracy=.99, duration_sec=3.0,
                        audio_sha256='a', asr_transcript='ok', wer=0.01, voice='v'),
                   dict(candidate_id=accepted[1].candidate_id, word_accuracy=.50, duration_sec=3.0,
                        audio_sha256='b', asr_transcript='bad', wer=0.5, voice='v')]
        kept, rejected = filter_loopback(accepted, records)
        self.assertEqual([item.candidate_id for item in kept], [accepted[0].candidate_id])
        self.assertEqual(rejected[0]['failures'], ['loopback_word_accuracy'])
        plan = finalize_prompt_plan(evidence, meta, kept, loopback=dict(status='passed'), target=1)
        self.assertEqual(len(plan.candidates), 1)
        self.assertEqual(len(plan.plan_sha256), 64)
        other = finalize_prompt_plan(evidence, meta, kept, loopback=dict(status='passed'), target=1)
        self.assertEqual(plan.plan_sha256, other.plan_sha256)


if __name__ == '__main__':
    unittest.main()
