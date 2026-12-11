import json
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / 'scripts/prepare_target_anchors.py'))


def row(audio, identifier, start=0, end=32000, text='language English<asr_text>hello there friend'):
    return dict(id=identifier, audio=audio, start_sample_16k=start, end_sample_16k=end, text=text)


class TargetAnchorTests(unittest.TestCase):
    def test_select_rows_filters_and_deduplicates_speakers(self):
        with tempfile.TemporaryDirectory() as directory:
            gt = Path(directory) / 'gt.jsonl'
            rows = [
                row('/x/openasr_gigaspeech_train/raws/sample/a.ark:1',
                    'id__gigaspeech__AUD0000000001_S0000001__0_32000'),
                row('/x/openasr_gigaspeech_train/raws/sample/b.ark:2',
                    'id__gigaspeech__AUD0000000001_S0000002__0_32000'),
                row('/x/openasr_gigaspeech_train/raws/sample/c.ark:3',
                    'id__gigaspeech__AUD0000000003_S0000001__0_32000', start=10),
                row('/x/openasr_gigaspeech_train/raws/sample/d.ark:4',
                    'id__gigaspeech__AUD0000000004_S0000001__0_32000', end=16000),
                row('/x/librispeech/raws/sample/LibriSpeech__x.wav',
                    'id__librispeech__AUD0000000005_S0000001__0_32000'),
                row('/x/openasr_gigaspeech_train/raws/sample/e.ark:5',
                    'id__gigaspeech__AUD0000000002_S0000001__0_48000', end=48000),
            ]
            gt.write_text(''.join(json.dumps(item) + '\n' for item in rows))
            selected = MODULE['select_rows'](gt, ('gigaspeech',), 2, max_candidates=10)
            self.assertEqual([item['_speaker'] for item in selected],
                             ['AUD0000000001', 'AUD0000000002'])
            self.assertEqual(selected[0]['_text'], 'hello there friend')
            self.assertEqual(selected[1]['_duration'], 3.0)

    def test_speaker_parsing(self):
        self.assertEqual(MODULE['speaker_of'](
            {'id': 'x__gigaspeech__AUD0000000007_S0000003__0_1', 'audio': 'a'}, 'gigaspeech'),
            'AUD0000000007')
        self.assertEqual(MODULE['speaker_of']({'id': '', 'audio': '/x/a.wav'}, 'other'), '/x/a.wav')


if __name__ == '__main__':
    unittest.main()
