from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tts_asr_agent.backends import MockTTSBackend
from tts_asr_agent.cli import main
from tts_asr_agent.config import load_config
from tts_asr_agent.models import (
    BatchPlan, ConditionProfile, CriticalSpanSpec, DatasetPolicy, SampleSpec,
    SemanticSpec, TargetPhenomenonSpec, to_dict,
)
from tts_asr_agent.pipeline import PipelineRunner
from tts_asr_agent.planner import plan_samples
from tts_asr_agent.preflight import prepare_sample


def span_sample(kind, written, reading, confusables=()):
    span = CriticalSpanSpec('focus', kind, written, (reading,), confusables)
    return SampleSpec('sample', 'batch', 'en', 'business', 'family', 'focus',
                      f'They said {written} today.', f'They said {reading} today.',
                      target_phenomenon=TargetPhenomenonSpec(kind, (span,)))


class PhenomenonTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.policy = DatasetPolicy('en', 'business', tmp.name)

    def prepare(self, sample):
        return prepare_sample(self.policy, sample, None, 'mock-tts', 'v1')

    def test_verified_spans(self):
        for kind, written, reading, confusables in (
            ('amount_currency', '$15', 'fifteen dollars', ()),
            ('number_date_time', '12:30', 'twelve thirty', ()),
            ('acronym_spelling', 'EPS', 'E P S', ()),
            ('domain_term_oov', 'EBITDA', 'EBITDA', ()),
            ('minimal_pair_confusion', 'fifteen percent', 'fifteen percent', ('fifty percent',)),
            ('disfluency_spoken', 'um', 'um', ()),
        ):
            with self.subTest(kind=kind):
                sample = span_sample(kind, written, reading, confusables)
                result = self.prepare(sample)
                self.assertEqual(result.report.status, 'accepted', result.report.failure_codes)
                self.assertEqual(result.text.phenomenon_type, kind)
                self.assertEqual(result.text.critical_spans, sample.target_phenomenon.critical_spans)

    def test_unexpanded_numeric_symbols(self):
        for kind, written, spoken in [('amount_currency', '$15', 'fifteen dollars'),
                                      ('number_date_time', '15%', 'fifteen percent')]:
            with self.subTest(written=written):
                sample = span_sample(kind, written, spoken)
                result = self.prepare(replace(sample, tts_input=sample.training_transcript))
                self.assertIn('unexpanded_numeric_symbol', result.report.failure_codes)

    def test_numeric_content_in_minimal_pair_requires_correct_expansion(self):
        for written, spoken, code in [('$15', 'fifty dollars', 'amount_reading_spec_mismatch'),
                                      ('12:30', 'twelve:thirty', 'unexpanded_numeric_symbol')]:
            with self.subTest(written=written):
                report = self.prepare(span_sample('minimal_pair_confusion', written, spoken)).report
                self.assertEqual(report.status, 'rejected')
                self.assertIn(code, report.failure_codes)

    def test_partial_usd_span_cannot_relabel_amount(self):
        sample = replace(span_sample('minimal_pair_confusion', '15', 'fifty dollars'),
                         training_transcript='The total is $15.', tts_input='The total is fifty dollars.')
        report = self.prepare(sample).report
        self.assertEqual(report.status, 'rejected')
        self.assertIn('critical_span_written_missing', report.failure_codes)
        self.assertIn('amount_tts_input_mismatch', report.failure_codes)

    def test_untrusted_amount_readings_and_dual_spec(self):
        sample = span_sample('amount_currency', '$15', 'fifty dollars')
        self.assertIn('amount_reading_spec_mismatch', self.prepare(sample).report.failure_codes)
        sample = span_sample('amount_currency', '$15', 'fifteen dollars')
        span, = sample.target_phenomenon.critical_spans
        bad = replace(span, accepted_spoken_forms=('fifteen dollars', 'fifty dollars'))
        self.assertIn('amount_reading_spec_mismatch', self.prepare(replace(sample,
                      target_phenomenon=replace(sample.target_phenomenon, critical_spans=(bad,)))).report.failure_codes)
        semantic = SemanticSpec('amount', {'currency': 'USD', 'amount': '50'})
        self.assertIn('amount_label_mismatch', self.prepare(replace(sample, semantic_spec=semantic)).report.failure_codes)

    def test_usd_span_does_not_authenticate_another_currency(self):
        sample = span_sample('amount_currency', '$15', 'fifteen dollars')
        sample = replace(sample, training_transcript=sample.training_transcript.replace('$', '€'))
        self.assertIn('critical_span_written_missing', self.prepare(sample).report.failure_codes)

    def test_literal_time_and_unannotated_fillers(self):
        sample = span_sample('number_date_time', '12:30', '12:30')
        self.assertIn('unexpanded_numeric_symbol', self.prepare(sample).report.failure_codes)
        sample = span_sample('domain_term_oov', 'EPS', 'EPS')
        for field in ('tts_input', 'training_transcript'):
            sample_with_um = replace(sample, **{field: 'Um, ' + getattr(sample, field)})
            self.assertIn('target_text_label_mismatch', self.prepare(sample_with_um).report.failure_codes)

    def test_value_and_wording_drift(self):
        sample = span_sample('minimal_pair_confusion', '15%', 'fifteen percent', ('fifty percent',))
        for field, value, code in (
            ('tts_input', 'They said fifty percent today.', 'critical_span_spoken_missing'),
            ('training_transcript', 'They said 50% today.', 'critical_span_written_missing'),
            ('tts_input', 'They said fifteen percent yesterday.', 'target_text_label_mismatch'),
        ):
            with self.subTest(value=value):
                result = self.prepare(replace(sample, **{field: value}))
                self.assertIn(code, result.report.failure_codes)

    def test_canonical_confusable_collision(self):
        with self.assertRaisesRegex(ValueError, 'duplicates accepted_spoken_form'):
            CriticalSpanSpec('rate', 'percent', '15%', ('fifteen percent',), ('15%',))

    def test_legacy_usd_span(self):
        sample = span_sample('amount_currency', '$15', 'fifteen dollars')
        semantic = SemanticSpec('amount', {'currency': 'USD', 'amount': '15.00'})
        result = self.prepare(replace(sample, target_phenomenon=None, semantic_spec=semantic))
        self.assertEqual(result.report.status, 'accepted')
        self.assertEqual(result.text.phenomenon_type, 'amount_currency')
        span, = result.text.critical_spans
        self.assertEqual((span.category, span.canonical_written, span.accepted_spoken_forms),
                         ('amount_currency', '$15', ('fifteen dollars',)))
        self.assertEqual(span.semantic_value, semantic.value)

    def test_language_gate_before_synthesis(self):
        with patch.object(MockTTSBackend, 'synthesize') as synthesize:
            for language in ('fr', 'zh'):
                with self.subTest(language=language):
                    sample = replace(span_sample('domain_term_oov', 'EBITDA', 'EBITDA'), language=language)
                    policy = replace(self.policy, language=language)
                    plan = BatchPlan('batch', policy.policy_version, ('focus',), (sample,))
                    result, = PipelineRunner(policy).run_batch(plan, clean_only=True)
                    self.assertEqual(result.status, 'quarantined')
                    self.assertIn('unsupported_language_capability', result.attempts[0].report.failure_codes)
            synthesize.assert_not_called()


class SpanPlannerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy('en', 'business', str(self.root / 'out'))
        self.profile = ConditionProfile('focus', 'amount-reading', entity_type='amount',
                                        target_terms=('$15',), minimal_pairs=(('fifteen dollars', 'fifty dollars'),))
        self.plan = BatchPlan('batch', self.policy.policy_version, ('focus',), (), scenario='Business meeting')
        self.planner = {'type': 'api', 'model': 'fixture', 'revision': '1'}
        self.sample = span_sample('amount_currency', '$15', 'fifteen dollars', ('fifty dollars',))
        self.span = to_dict(self.sample.target_phenomenon.critical_spans[0])
        del self.span['semantic_value']  # not part of the planner wire format
        self.row = {'training_transcript': self.sample.training_transcript, 'tts_input': self.sample.tts_input,
                    'phenomenon_type': 'amount_currency', 'critical_spans': [self.span]}

    def expand(self, *rows):
        with patch('tts_asr_agent.planner._call_chat_api', return_value=json.dumps({'samples': rows})):
            return plan_samples(replace(self.policy, target_sample_count=len(rows)), self.plan,
                                {'focus': self.profile}, MockTTSBackend(), self.planner, self.root)

    def run_cli(self, row):
        config = self.root / 'scenario.json'
        config.write_text(json.dumps({'policy': to_dict(self.policy), 'condition_profiles': [to_dict(self.profile)],
                                      'batch_plan': {'batch_id': 'batch', 'scenario': self.plan.scenario},
                                      'planner': self.planner}))
        with patch('tts_asr_agent.planner._call_chat_api', return_value=json.dumps({'samples': [row]})), \
                redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            status = main([str(config), '--plan-only'])
        return status, out.getvalue(), err.getvalue()

    def test_entity_planner_freeze_and_reload(self):
        expanded, receipt = self.expand(self.row)
        sample, = expanded.sample_specs
        self.assertEqual(sample.target_phenomenon, self.sample.target_phenomenon)
        self.assertEqual((sample.training_transcript, sample.tts_input),
                         (self.sample.training_transcript, self.sample.tts_input))
        system, user = receipt['request']['messages']
        self.assertIn('critical_spans', system['content'])
        prompt = json.loads(user['content'])
        self.assertEqual(prompt['sample_profile_order'], ['focus'])
        profile, = prompt['condition_profiles']
        self.assertEqual(profile['target_terms'], ['$15'])
        self.assertEqual(profile['minimal_pairs'], [['fifteen dollars', 'fifty dollars']])
        status, out, err = self.run_cli(self.row)
        self.assertEqual(status, 0, err)
        frozen = Path(json.loads(out)['planned_config'])
        self.assertEqual(frozen.name, 'planned_config.json')
        policy, replay, profiles = load_config(str(frozen))
        self.assertEqual((policy, replay, profiles), (self.policy, expanded, {'focus': self.profile}))

    def test_invalid_spoken_text_not_frozen(self):
        status, _, err = self.run_cli({**self.row, 'tts_input': self.row['training_transcript']})
        self.assertEqual(status, 2)
        self.assertIn('unexpanded_numeric_symbol', err)
        self.assertFalse(list(self.root.rglob('planned_config.json')))

    def test_reject_injected_fields(self):
        for field in ('noise_path', 'snr_db', 'augmentation_seed', 'speaker_id'):
            for row in ({**self.row, field: 'injected'},
                        {**self.row, 'critical_spans': [{**self.span, field: 'injected'}]}):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    self.expand(row)

    def test_entity_requires_valid_spans(self):
        for row in ({'text': 'Plain text.'}, {**self.row, 'critical_spans': []},
                    {k: v for k, v in self.row.items() if k != 'critical_spans'},
                    {**self.row, 'phenomenon_type': 'plain_utterance'},
                    {**self.row, 'critical_spans': [self.span, self.span]}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.expand(row)
        for field, empty in [('canonical_written', ' '), ('accepted_spoken_forms', [])]:
            for span in ({k: v for k, v in self.span.items() if k != field}, {**self.span, field: empty}):
                with self.subTest(span=span), self.assertRaises(ValueError):
                    self.expand({**self.row, 'critical_spans': [span]})

    def test_term_and_pair_profiles_require_on_topic_span(self):
        for terms, pairs in [(('EBITDA',), ()), ((), (('north', 'south'),))]:
            self.profile = replace(self.profile, entity_type=None, target_terms=terms, minimal_pairs=pairs)
            for spans in ([], [self.span]):
                with self.subTest(terms=terms, spans=spans), self.assertRaises(ValueError):
                    self.expand({**self.row, 'critical_spans': spans})

    def test_duplicate_normalized_label(self):
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            self.expand(self.row, {**self.row, 'training_transcript': ' THEY  SAID $15 TODAY. ',
                                   'tts_input': 'Another reading.'})
