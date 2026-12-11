from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / 'scripts/prepare_tier2_refs.py'))


def row(speaker_id, dialect, gender, **overrides):
    data = dict(speaker_id=speaker_id, _id=speaker_id, duration=5.0, dnsmos=3.5,
                gemini_res=dict(noise_level=0, naturalness=3, maybe_ai=0, language='en-US',
                                dialect=dialect, asr='hello there friend and welcome back',
                                speaker_description=f'{gender} speaker'))
    data.update(overrides)
    return data


class ReferenceSelectionTests(unittest.TestCase):
    def test_dialect_buckets(self):
        self.assertEqual(MODULE['dialect_bucket']('American English'), 'American')
        self.assertEqual(MODULE['dialect_bucket']('Standard British English'), 'British')
        self.assertEqual(MODULE['dialect_bucket']('Eastern European English'), 'European')
        self.assertEqual(MODULE['dialect_bucket']('Neutral/International English'), 'Other')

    def test_filters_and_balances_dialects_and_genders(self):
        rows = [row('a1', 'American English', 'female'),
                row('a2', 'American English', 'male'),
                row('a3', 'American English', 'male'),
                row('b1', 'British English', 'female'),
                row('b2', 'British English', 'male'),
                row('noisy', 'American English', 'female',
                    gemini_res=dict(noise_level=1, naturalness=3, maybe_ai=0, language='en-US',
                                    dialect='American English', asr='hello there friend and welcome back',
                                    speaker_description='female speaker')),
                row('quiet', 'American English', 'female', dnsmos=2.5),
                row('short', 'American English', 'female', duration=2.0),
                row('blank', 'American English', 'female',
                    gemini_res=dict(noise_level=0, naturalness=3, maybe_ai=0, language='en-US',
                                    dialect='American English', asr='hello',
                                    speaker_description='female speaker'))]
        selected = MODULE['select_refs'](rows, 4)
        identities = [MODULE['_row_identity'](entry) for entry in selected]
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(set(identities)), 4)
        self.assertNotIn('noisy', identities)
        self.assertNotIn('quiet', identities)
        self.assertNotIn('short', identities)
        self.assertNotIn('blank', identities)
        self.assertEqual({entry['gemini_res']['dialect'] for entry in selected},
                         {'American English', 'British English'})
        self.assertEqual({MODULE['gender_of'](entry) for entry in selected}, {'female', 'male'})
        self.assertEqual(identities, [MODULE['_row_identity'](entry) for entry in MODULE['select_refs'](rows, 4)])

    def test_returns_available_when_fewer_than_requested(self):
        selected = MODULE['select_refs']([row('only', 'American English', 'female')], 5)
        self.assertEqual([MODULE['_row_identity'](entry) for entry in selected], ['only'])


if __name__ == '__main__':
    unittest.main()
