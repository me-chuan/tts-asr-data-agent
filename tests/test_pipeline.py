import json
from pathlib import Path
import tempfile
import unittest

from tts_asr_agent.backends import MockASRBackend, MockTTSBackend
from tts_asr_agent.asr_normalizer import OPEN_ASR_NORMALIZER_VERSION, normalize_for_asr_scoring
from tts_asr_agent.models import BatchPlan, DatasetPolicy, SampleSpec, SemanticSpec
from tts_asr_agent.pipeline import PipelineRunner
from tts_asr_agent.verifiers import FinalASRVerifier
from tts_asr_agent.models import AudioArtifact, TextArtifact


class PipelineTest(unittest.TestCase):
    def make_sample(self, sample_id: str, transcript: str = "A short test sentence.") -> SampleSpec:
        return SampleSpec(
            sample_id=sample_id,
            batch_id="batch-test",
            language="en",
            domain="test",
            text_family_id=sample_id,
            condition_profile_id="clean",
            training_transcript=transcript,
            tts_input=transcript,
            target_duration_range_sec=(0.2, 30.0),
        )

    def test_successful_sample_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory, sample_rate=16000)
            plan = BatchPlan("batch-test", policy.policy_version, ("clean",), (self.make_sample("sample-1"),))
            result = PipelineRunner(policy, MockTTSBackend(), MockASRBackend("A short test sentence."), allow_mock_commit=True).run_batch(plan)[0]
            self.assertEqual(result.status, "committed")
            records = [json.loads(line) for line in Path(directory, "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertTrue(Path(records[0]["audio"]).exists())
            self.assertTrue(Path(records[0]["clean_audio"]).exists())

    def test_text_failure_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            sample = self.make_sample("sample-2", transcript="")
            sample = SampleSpec(**{**sample.__dict__, "tts_input": ""})
            plan = BatchPlan("batch-test", policy.policy_version, ("clean",), (sample,))
            result = PipelineRunner(policy).run_batch(plan, clean_only=True)[0]
            self.assertEqual(result.status, "quarantined")
            self.assertTrue(Path(directory, "quarantine.jsonl").exists())
            self.assertFalse(Path(directory, "manifest.jsonl").exists())

    def test_tts_failure_retries_in_same_stage(self) -> None:
        class FlakyTTS(MockTTSBackend):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def synthesize(self, text, sample, output_path, seed):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary backend failure")
                return super().synthesize(text, sample, output_path, seed)

        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory, max_attempts_per_stage={"tts": 1, "augment": 1})
            plan = BatchPlan("batch-test", policy.policy_version, ("clean",), (self.make_sample("sample-3"),))
            backend = FlakyTTS()
            result = PipelineRunner(policy, backend, MockASRBackend("A short test sentence."), allow_mock_commit=True).run_batch(plan)[0]
            self.assertEqual(result.status, "committed")
            self.assertEqual(backend.calls, 2)
            self.assertEqual(result.attempts[1].stage, "tts")
            self.assertEqual(result.attempts[1].status, "infra_failure")
            self.assertEqual(result.attempts[1].error_kind, "infra")

    def test_replaying_batch_does_not_duplicate_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            plan = BatchPlan("batch-test", policy.policy_version, ("clean",), (self.make_sample("sample-4"),))
            runner = PipelineRunner(policy, asr_backend=MockASRBackend("A short test sentence."), allow_mock_commit=True)
            first, = runner.run_batch(plan)
            replay, = runner.run_batch(plan)
            self.assertEqual((first.status, replay.status), ("committed", "committed"))
            self.assertEqual((first.commit_outcome, replay.commit_outcome), ("inserted", "already_identical"))
            self.assertNotEqual(first.run_id, replay.run_id)
            self.assertEqual(first.clean_audio_path, replay.clean_audio_path)
            self.assertEqual(first.augmented_audio_path, replay.augmented_audio_path)
            records = Path(directory, "manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)

    def test_asr_accepts_uk_us_spelling_equivalence(self) -> None:
        british_asr = MockASRBackend("The team will finalise the delivery schedule.")

        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            text = TextArtifact(
                "sample", "sample", "The team will finalize the delivery schedule.",
                "The team will finalize the delivery schedule.",
                "The team will finalize the delivery schedule.",
                "the team will finalize the delivery schedule.", None, (), "text-hash",
            )
            artifact = AudioArtifact("sample", "sample", "missing.wav", 16000, 1.0, "audio-hash", "text-hash", "test", "v1", 0, "test", "v1")
            report = FinalASRVerifier(british_asr).verify(artifact, text, policy, stage="clean_asr")
            self.assertEqual(report.status, "accepted")
            self.assertFalse(report.metrics["exact_match"])
            self.assertTrue(report.metrics["semantic_exact_match"])
            self.assertTrue(report.metrics["equivalence_applied"])
            self.assertEqual(report.metrics["transcript_equivalence_version"], OPEN_ASR_NORMALIZER_VERSION)

    def test_openasr_normalizer_handles_spelling_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_for_asr_scoring("We finalize the schedule."),
            normalize_for_asr_scoring("We finalise the schedule"),
        )

    def test_asr_critical_span_is_checked_after_normalization(self) -> None:
        wrong_amount_asr = MockASRBackend("The total is $50.")

        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            text = TextArtifact(
                "sample", "sample", "The total is $15.",
                "The total is fifteen dollars.",
                "The total is $15.",
                "the total is fifteen dollars.",
                SemanticSpec(
                    "amount", {"currency": "USD", "amount": "15.00"},
                    critical_span="fifteen dollars",
                ), (), "text-hash",
            )
            artifact = AudioArtifact("sample", "sample", "missing.wav", 16000, 1.0, "audio-hash", "text-hash", "test", "v1", 0, "test", "v1")
            report = FinalASRVerifier(wrong_amount_asr).verify(artifact, text, policy, stage="clean_asr")
            self.assertEqual(report.status, "rejected")
            self.assertFalse(report.metrics["critical_span_match"])

    def test_asr_thresholds_create_review_and_rejection_tiers(self) -> None:
        one_word_error_asr = MockASRBackend("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra wrong")

        three_word_error_asr = MockASRBackend("alpha bravo charlie delta echo foxtrot golf wrong wrong wrong")

        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            text = TextArtifact(
                "sample", "sample", "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango",
                "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango",
                "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango",
                "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango",
                None, (), "text-hash",
            )
            artifact = AudioArtifact("sample", "sample", "missing.wav", 16000, 1.0, "audio-hash", "text-hash", "test", "v1", 0, "test", "v1")
            clean_review = FinalASRVerifier(one_word_error_asr).verify(artifact, text, policy, stage="clean_asr")
            self.assertEqual(clean_review.status, "review_required")
            self.assertAlmostEqual(clean_review.metrics["canonical_word_accuracy"], 0.95)
            self.assertEqual(clean_review.metrics["minimum_word_accuracy"], 0.95)

            augmented_rejected = FinalASRVerifier(three_word_error_asr).verify(artifact, text, policy, stage="final_asr")
            self.assertEqual(augmented_rejected.status, "rejected")
            self.assertLess(augmented_rejected.metrics["canonical_word_accuracy"], 0.80)
            self.assertEqual(augmented_rejected.metrics["minimum_word_accuracy"], 0.80)

    def test_clean_below_threshold_is_quarantined_by_pipeline(self) -> None:
        low_accuracy_asr = MockASRBackend("A wrong sentence.")

        with tempfile.TemporaryDirectory() as directory:
            policy = DatasetPolicy("en", "test", directory)
            plan = BatchPlan("batch-test", policy.policy_version, ("clean",), (self.make_sample("sample-threshold"),))
            result = PipelineRunner(policy, MockTTSBackend(), low_accuracy_asr, allow_mock_commit=True).run_batch(plan)[0]
            self.assertEqual(result.status, "quarantined")
            self.assertEqual(result.acceptance_class, None)
            self.assertFalse(Path(directory, "manifest.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
