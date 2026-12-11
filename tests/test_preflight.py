from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tts_asr_agent.audio import AudioData, file_hash, write_wav
from tts_asr_agent.backends import MockTTSBackend
from tts_asr_agent.models import BatchPlan, ConditionProfile, DatasetPolicy, SampleSpec, SemanticSpec
from tts_asr_agent.pipeline import PipelineRunner
from tts_asr_agent.preflight import prepare_batch


class PreflightTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy("en", "amounts", str(self.root / "out"))
        self.sample = SampleSpec(
            "amount-15", "batch-1", "en", "amounts", "total-family", "amounts",
            "The total is $15.", "The total is fifteen dollars.",
            SemanticSpec("amount", {"currency": "USD", "amount": "15.00"}),
        )
        self.profile = ConditionProfile("amounts", "amount-reading", entity_type="amount")

    def plan(self, *samples):
        return BatchPlan("batch-1", self.policy.policy_version, ("amounts",), samples)

    def prepare(self, sample, profile=None):
        return prepare_batch(
            self.policy, self.plan(sample), {"amounts": profile or self.profile}, "mock-tts", "v1",
        )[0]

    def test_bad_inputs_do_not_call_synthesis(self):
        with patch.object(MockTTSBackend, "synthesize") as synthesize:
            runner = PipelineRunner(self.policy)
            wrong_label = replace(self.sample, training_transcript="The total is $50.")
            wrong_reading = replace(self.sample, tts_input="The total is fifty dollars.")
            wrong_context = replace(self.sample, tts_input="The deposit is fifteen dollars.")
            missing_reference = replace(self.sample, reference_audio=str(self.root / "absent.wav"))
            noisy = replace(self.profile, noise_class="background_speech", target_snr_db=10)
            conflicting_noise = replace(self.sample, snr_db=5)
            for sample, profile, expected in (
                (wrong_label, self.profile, "amount_label_mismatch"),
                (wrong_reading, self.profile, "amount_tts_input_mismatch"),
                (wrong_context, self.profile, "amount_tts_input_mismatch"),
                (missing_reference, self.profile, "reference_audio_unreadable"),
                (self.sample, noisy, "condition_noise_asset_required"),
                (conflicting_noise, noisy, "condition_snr_db_conflict"),
            ):
                with self.subTest(expected=expected, sample=sample):
                    result = runner.run_batch(
                        self.plan(sample), condition_profiles={"amounts": profile}, clean_only=True,
                    )[0]
                    self.assertEqual(result.status, "quarantined")
                    self.assertIn(expected, result.attempts[0].report.failure_codes)
            synthesize.assert_not_called()

    def test_template_renders_cents_and_punctuation(self):
        semantic = SemanticSpec(
            "amount", {"currency": "USD", "amount": "1234.01"},
            sentence_template="For {amount}, you can renew.",
        )
        result = self.prepare(replace(self.sample, semantic_spec=semantic, tts_input="", training_transcript=""))
        self.assertEqual(result.report.status, "accepted", result.report.failure_codes)
        self.assertEqual(result.text.training_transcript, "For $1,234.01, you can renew.")
        self.assertEqual(
            result.text.tts_input, "For one thousand two hundred thirty four dollars and one cent, you can renew.",
        )

    def test_profile_resolves_snr_and_hashes_assets(self):
        audio = self.root / "noise.wav"
        write_wav(str(audio), AudioData(16000, (0.1, -0.1) * 50))
        noisy = replace(self.profile, noise_class="background_speech", target_snr_db=10)
        result = self.prepare(replace(self.sample, noise_path=str(audio)), noisy)
        self.assertEqual(result.report.status, "accepted")
        self.assertEqual(result.sample.snr_db, 10)
        self.assertEqual(result.report.metrics["asset_hashes"]["noise_path"], file_hash(str(audio)))

    def test_batch_conflicts_block_before_synthesis(self):
        other = replace(self.sample, sample_id="amount-15-dev", split="dev")
        with patch.object(MockTTSBackend, "synthesize") as synthesize:
            runner = PipelineRunner(self.policy)
            with self.assertRaisesRegex(ValueError, "text_family_split_conflict"):
                runner.run_batch(self.plan(self.sample, other), clean_only=True)
            with self.assertRaisesRegex(ValueError, "duplicate_sample_variant_id"):
                runner.run_batch(self.plan(self.sample, self.sample), clean_only=True)
            synthesize.assert_not_called()

    def test_clean_only_produces_report_and_audio(self):
        with patch("tts_asr_agent.pipeline.FinalASRVerifier.verify") as recognize:
            result = PipelineRunner(self.policy).run_batch(self.plan(self.sample), clean_only=True)[0]
        recognize.assert_not_called()
        self.assertEqual(result.status, "clean_verified")
        artifact = result.attempts[1].report.metrics
        self.assertEqual(file_hash(result.clean_audio_path), artifact["content_hash"])
        run_dir = self.root / "out" / "runs" / result.run_id
        self.assertTrue((run_dir / "preflight.json").is_file())
        self.assertTrue((run_dir / "attempts" / f"{result.variant_id}.json").is_file())
        self.assertFalse((self.root / "out" / "manifest.jsonl").exists())
