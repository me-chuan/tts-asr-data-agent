from collections import Counter
from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tts_asr_agent.audio import AudioData, write_wav
from tts_asr_agent.backends import MockTTSBackend
from tts_asr_agent.cli import main
from tts_asr_agent.config import load_config
from tts_asr_agent.models import BatchPlan, ConditionProfile, DatasetPolicy
from tts_asr_agent.planner import plan_samples
from tts_asr_agent.planner import _balance_report, _call_chat_api


class ScenarioPlannerTest(unittest.TestCase):
    def test_boolean_planner_timeout_rejected(self):
        policy = DatasetPolicy('en', 'test', '.')
        plan = BatchPlan('batch', policy.policy_version, ('clean',), (), scenario='test')
        with self.assertRaisesRegex(ValueError, 'timeout'):
            plan_samples(policy, plan, {'clean': ConditionProfile('clean', 'test')}, MockTTSBackend(),
                         {'model': 'model', 'revision': 'v1', 'timeout_sec': True}, Path('.'))

    def test_api_planner_extracts_assistant_content_without_logging_key(self):
        with TemporaryDirectory() as directory:
            key_file = Path(directory) / "ds_api"
            key_file.write_text("secret-value\n", encoding="utf-8")
            calls = []

            class Response:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return b'{"choices":[{"message":{"content":"{\\"samples\\":[{\\"text\\":\\"A meeting update.\\"}]}"}}]}'

            def fake_urlopen(request, timeout):
                calls.append((request.full_url, request.headers, request.data))
                return Response()

            with patch("tts_asr_agent.planner.urllib.request.urlopen", fake_urlopen):
                content = _call_chat_api(
                    {"messages": [{"role": "user", "content": "scenario"}]},
                    {"model": "deepseek-flash", "base_url": "https://example/v1", "api_key_file": "ds_api"},
                    Path(directory), 10,
                )
            self.assertIn("meeting", content)
            self.assertIn("secret-value", calls[0][1]["Authorization"])

    def test_freeze_and_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            config = root / "scenario.json"
            noise = root / "noise.wav"
            write_wav(str(noise), AudioData(16000, (0.1, -0.1) * 80))
            text = "The team will discuss delivery at the meeting."
            response = json.dumps({"samples": [{"text": text}]})
            command = [sys.executable, "-c", f"print({response!r})"]
            raw = {
                "policy": {"language": "en", "domain": "meeting", "output_root": str(output)},
                "batch_plan": {"batch_id": "meeting", "scenario": "Business meeting"},
                "condition_profiles": [{
                    "profile_id": "light-noise", "error_signature": "manual_scenario",
                    "noise_class": "clean", "overlap_speech": True, "target_snr_db": 20,
                }],
                "asr_backend": {"type": "mock", "default_transcript": text},
                "planner": {
                    "model": "test-model", "revision": "r1", "command": command,
                    "sample_defaults": {"noise_path": noise.name},
                },
            }
            config.write_text(json.dumps(raw), encoding="utf-8")
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main([str(config), "--plan-only", "--allow-mock-commit"]), 0)
            summary = json.loads(stdout.getvalue())
            run_dir = output / "runs" / summary["run_id"]
            frozen = run_dir / "planned_config.json"
            self.assertEqual(summary["planned_config"], str(frozen))
            receipt = json.loads((run_dir / "planner_receipt.json").read_text())
            self.assertEqual(receipt["plan_balance_report"], {
                "total_samples": 1, "by_profile": {"light-noise": 1}, "by_speaker": {"default": 1},
                "speaker_x_profile": {"default": {"light-noise": 1}},
                "profile_x_noise": {"light-noise": {"<unlabeled>": 1}},
                "crossing_checks": {"all_multi_sample_speakers_crossed": True,
                                    "all_multi_sample_noisy_profiles_use_multiple_noises": True},
            })
            _, plan, _ = load_config(str(frozen))
            self.assertEqual(plan.sample_specs[0].tts_input, text)
            self.assertEqual(plan.sample_specs[0].snr_db, 20)
            self.assertEqual(plan.sample_specs[0].noise_path, str(noise))
            self.assertTrue(plan.prompt_hash)
            self.assertEqual(main([str(frozen), "--allow-mock-commit"]), 0)
            self.assertTrue((output / "manifest.jsonl").is_file())

            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main([str(config), "--allow-mock-commit"]), 0)
            replay = json.loads(stdout.getvalue())
            replay_dir = output / "runs" / replay["run_id"]
            self.assertNotEqual(replay_dir, run_dir)
            self.assertEqual(replay["already_identical_count"], 1)
            self.assertTrue((replay_dir / "planned_config.json").is_file())
            self.assertTrue((replay_dir / "preflight.json").is_file())

            response = json.dumps({"samples": [{"text": text, "snr_db": 5, "noise_path": "other.wav"}]})
            raw["planner"]["command"] = [sys.executable, "-c", f"print({response!r})"]
            config.write_text(json.dumps(raw), encoding="utf-8")
            self.assertEqual(main([str(config), "--plan-only", "--allow-mock-commit"]), 2)
            self.assertEqual(load_config(str(frozen))[1], plan)

    def test_programmatic_pools_materialize_per_sample_conditions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference_a = root / "reference-a.wav"
            reference_b = root / "reference-b.wav"
            noise_a = root / "noise-a.wav"
            noise_b = root / "noise-b.wav"
            rir_a = root / "rir-a.wav"
            rir_b = root / "rir-b.wav"
            for path, values in (
                (reference_a, (0.1, -0.1) * 80),
                (reference_b, (0.08, -0.08) * 80),
                (noise_a, (0.02, -0.02) * 80),
                (noise_b, (0.03, -0.03) * 80),
                (rir_a, (0.0, 0.2, 0.0, 0.0)),
                (rir_b, (0.0, 0.0, 0.3, 0.0)),
            ):
                write_wav(str(path), AudioData(16000, values))
            rows = [{"text": f"The company reported strong operating results in quarter {index}."} for index in range(1, 13)]
            response = json.dumps({"samples": rows})
            command = [sys.executable, "-c", f"print({response!r})"]
            policy = DatasetPolicy("en", "earnings", str(root / "out"), target_sample_count=12, random_seed=41)
            plan = BatchPlan(
                "earnings-batch", policy.policy_version, ("light", "moderate"), (),
                scenario="earnings call",
            )
            profiles = {
                "light": ConditionProfile(
                    "light", "background", noise_class="clean", overlap_speech=True, target_snr_db_range=(12.0, 18.0),
                    rt60_sec_range=(0.1, 0.2),
                ),
                "moderate": ConditionProfile(
                    "moderate", "background", noise_class="room", target_snr_db_range=(4.0, 10.0),
                    rt60_sec_range=(0.2, 0.3),
                ),
            }
            expanded, receipt = plan_samples(
                policy, plan, profiles, MockTTSBackend(),
                {
                    "model": "test-model", "revision": "r1", "command": command,
                    "sample_pools": {
                        "references": [
                            {"speaker_id": "speaker-a", "reference_audio": str(reference_a), "reference_transcript": "Reference speaker A."},
                            {"speaker_id": "speaker-b", "reference_audio": str(reference_b), "reference_transcript": "Reference speaker B."},
                        ],
                        "noises": [
                            {"noise_id": "noise-a", "noise_path": str(noise_a)},
                            {"noise_id": "noise-b", "noise_path": str(noise_b)},
                        ],
                        "rirs": [
                            {"rir_id": "rir-a", "rir_path": str(rir_a)},
                            {"rir_id": "rir-b", "rir_path": str(rir_b)},
                        ],
                    },
                },
                root,
            )
            specs = expanded.sample_specs
            self.assertEqual(len(specs), 12)
            self.assertGreater(len({sample.condition_profile_id for sample in specs}), 1)
            self.assertGreater(len({sample.speaker_id for sample in specs}), 1)
            self.assertGreater(len({sample.noise_id for sample in specs}), 1)
            for profile in profiles:
                self.assertEqual(Counter(s.rir_id for s in specs if s.condition_profile_id == profile),
                                 {"rir-a": 3, "rir-b": 3})
            self.assertTrue(all(4.0 <= sample.snr_db <= 18.0 for sample in specs))
            self.assertTrue(all(sample.rt60_sec is not None and 0.1 <= sample.rt60_sec <= 0.3 for sample in specs))
            self.assertEqual(receipt["random_seed"], 41)
            self.assertEqual(len(receipt["materialized_conditions"]), 12)


class BalancedCrossingTest(unittest.TestCase):
    def make_plan(self, speakers, profile_ids, noises, count, seed=41):
        policy = DatasetPolicy("en", "earnings", ".", target_sample_count=count, random_seed=seed)
        plan = BatchPlan("earnings", policy.policy_version, profile_ids, (), scenario="earnings call")
        profiles = {p: (ConditionProfile(p, "test") if p == "clean" else
                        ConditionProfile(p, "test", noise_class="room", target_snr_db=10)) for p in profile_ids}
        planner = {
            "model": "model", "revision": "r1", "type": "api",
            "sample_pools": {
                "references": [{"speaker_id": f"s{i}", "reference_audio": f"s{i}.wav",
                                "reference_transcript": "Reference."} for i in range(speakers)],
                "noises": [{"noise_id": f"n{i}", "noise_path": f"n{i}.wav"} for i in range(noises)],
            },
        }
        response = json.dumps({"samples": [{"text": f"Quarter {i}."} for i in range(count)]})
        with patch("tts_asr_agent.planner._call_chat_api", return_value=response):
            expanded, receipt = plan_samples(policy, plan, profiles, MockTTSBackend(), planner, Path("."))
        return expanded.sample_specs, receipt["plan_balance_report"]

    def assert_balanced(self, counts, keys, total):
        low, remainder = divmod(total, len(keys))
        self.assertEqual(sum(counts.values()), total)
        self.assertEqual(sorted(counts[k] for k in keys),
                         [low] * (len(keys) - remainder) + [low + 1] * remainder)

    def check_case(self, speakers, profile_ids, noises, count, seed=41):
        specs, report = self.make_plan(speakers, profile_ids, noises, count, seed)
        by_speaker = Counter(s.speaker_id for s in specs)
        by_profile = Counter(s.condition_profile_id for s in specs)
        self.assert_balanced(by_speaker, [f"s{i}" for i in range(speakers)], count)
        self.assert_balanced(by_profile, profile_ids, count)
        self.assertEqual(report["total_samples"], count)
        self.assertEqual(report["by_profile"], by_profile)
        self.assertEqual(report["by_speaker"], by_speaker)
        for speaker, k in by_speaker.items():
            cells = Counter(s.condition_profile_id for s in specs if s.speaker_id == speaker)
            self.assert_balanced(cells, profile_ids, k)
            self.assertEqual(report["speaker_x_profile"][speaker], cells)
        for profile, m in by_profile.items():
            rows = [s for s in specs if s.condition_profile_id == profile]
            cells = Counter(s.noise_id or "none" for s in rows)
            self.assertEqual(report["profile_x_noise"][profile], cells)
            if profile == "clean":
                self.assertEqual(cells, {"none": m})
                self.assertTrue(all(s.noise_path is None and s.snr_db is None for s in rows))
            else:
                self.assert_balanced(cells, [f"n{i}" for i in range(noises)], m)
                self.assertTrue(all(Path(s.noise_path).stem == s.noise_id for s in rows))
        self.assertEqual(report["crossing_checks"], {"all_multi_sample_speakers_crossed": True,
                                                     "all_multi_sample_noisy_profiles_use_multiple_noises": True})
        return specs

    profiles = ("clean", "light", "medium")

    def test_earnings22_crossing_and_replay(self):
        args = (6, self.profiles, 2, 60)
        first = self.check_case(*args)
        self.assertEqual(first, self.check_case(*args))
        other = self.check_case(*args, seed=42)
        self.assertEqual([s.sample_id for s in first], [s.sample_id for s in other])
        self.assertNotEqual([s.condition_profile_id for s in first], [s.condition_profile_id for s in other])

    def test_full_coverage_is_not_floor_ceiling_balance(self):
        profile_ids = ("clean", "light")
        specs, _ = self.make_plan(1, profile_ids, 2, 8)
        noisy = next(spec for spec in specs if spec.condition_profile_id == "light")
        clean = next(spec for spec in specs if spec.condition_profile_id == "clean")
        # Both profiles (1:7) and both noises (1:6) occur, but neither crossing is balanced.
        specs = [clean, replace(noisy, noise_id="n0")] + [replace(noisy, noise_id="n1")] * 6
        profiles = {p: ConditionProfile(p, "test", noise_class=p) for p in profile_ids}
        report = _balance_report(specs, profile_ids, profiles, [{"noise_id": "n0"}, {"noise_id": "n1"}])
        self.assertEqual(report["crossing_checks"], {
            "all_multi_sample_speakers_crossed": False,
            "all_multi_sample_noisy_profiles_use_multiple_noises": False,
        })

    def test_common_factor_and_coprime(self):
        for args in [(6, self.profiles, 3, 18), (5, self.profiles, 2, 15)]:
            with self.subTest(args=args):
                self.check_case(*args)

    def test_degenerate_and_partial_cycles(self):
        for args in [(1, self.profiles, 2, 7), (4, ("light",), 2, 9), (4, self.profiles, 1, 13),
                     (1, ("light",), 1, 1), (6, self.profiles, 5, 10), (6, self.profiles, 2, 2)]:
            with self.subTest(args=args):
                self.check_case(*args)


if __name__ == "__main__":
    unittest.main()
