from importlib.util import find_spec
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from tts_asr_agent.audio import AudioData, file_hash, mix_noise, read_wav, write_wav
from tts_asr_agent.backends import MockASRBackend
from tts_asr_agent.models import BatchPlan, DatasetPolicy, SampleSpec
from tts_asr_agent.pipeline import PipelineRunner


class AugmentationTest(unittest.TestCase):
    def test_noise_snr_uses_same_active_frames(self):
        # At 1 kHz, the signal has one active 20 ms frame and one frame of silence.
        signal = AudioData(1000, (0.2, -0.2) * 10 + (0.0,) * 20)
        seed = 17
        expected_offset = random.Random(seed).randrange(40)
        noise_values = [0.1] * 40
        for index in range(20):
            noise_values[(expected_offset + index) % 40] = 0.01
        noise = AudioData(1000, tuple(noise_values))
        mixed, offset, measured = mix_noise(signal, noise, 20, seed)
        noise_in_active_frame = [mixed.samples[index] - signal.samples[index] for index in range(20)]
        added_rms = math.sqrt(sum(sample**2 for sample in noise_in_active_frame) / 20)

        self.assertEqual(offset, expected_offset)
        self.assertAlmostEqual(20 * math.log10(0.2 / added_rms), 20.0)
        self.assertAlmostEqual(measured, 20.0)

    @unittest.skipUnless(find_spec("audiomentations"), "requires the augment extra")
    def test_pipeline_applies_rir_and_retains_attempt_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rir = root / "rir.wav"
            write_wav(str(rir), AudioData(16000, (0.9,) + (0.0,) * 319 + (0.3,)))
            policy = DatasetPolicy("en", "test", str(root / "output"))
            sample = SampleSpec(
                "sample-1", "test-batch", "en", "test", "family", "room",
                "This is a test.", "This is a test.",
                rir_id="short-room", rir_path=str(rir), rir_keep_tail=True,
            )
            plan = BatchPlan("test-batch", policy.policy_version, ("room",), (sample,))
            runner = PipelineRunner(policy, asr_backend=MockASRBackend("This is a test."), allow_mock_commit=True)
            first = runner.run_batch(plan)[0]
            second = runner.run_batch(plan)[0]

            self.assertEqual(first.status, "committed")
            self.assertEqual(second.status, "committed")
            clean = read_wav(first.clean_audio_path)
            augmented = read_wav(first.augmented_audio_path)
            self.assertEqual(len(augmented.samples), len(clean.samples) + 320)
            self.assertNotEqual(file_hash(first.clean_audio_path), file_hash(first.augmented_audio_path))
            self.assertEqual(first.augmented_audio_path, second.augmented_audio_path)
            replay_path = next(a.artifact_path for a in second.attempts if a.stage == "augment")
            self.assertNotEqual(first.augmented_audio_path, replay_path)
            self.assertEqual(file_hash(first.augmented_audio_path), file_hash(replay_path))
            report = next(attempt.report for attempt in first.attempts if attempt.stage == "augment")
            parameters = report.metrics["augmentation"]
            self.assertEqual(parameters["reverb"], "audiomentations.ApplyImpulseResponse")
            self.assertEqual(parameters["asset_hashes"]["rir_path"], file_hash(str(rir)))


if __name__ == "__main__":
    unittest.main()
