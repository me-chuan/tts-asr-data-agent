"""Orchestration, retries, artifact persistence, and dataset commit."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from threading import Lock, RLock
from typing import Any, TypeVar
from uuid import uuid4
import wave

from .acoustic_tagger import AcousticTaggerBackend
from .aligners import ForcedAlignerBackend, SpanAlignment, locate_critical_spans
from .audio import (augment, compute_pcm_float32_sha256, file_hash, load_rir_transform,
                    fsync_path_and_parents, measure_local_span_snr_db, read_wav, resample_linear, write_wav)
from .backends import ASRBackend, MockASRBackend, MockTTSBackend, TTSBackend, actual_identity
from .cache import CachedCleanEntry, VerifiedCleanCache, compute_clean_cache_key
from .errors import BackendInfraError, MockBackendPublishError, SplitLeakageError, TTSInfraError
from .editors import SpeechEditBackend, EditSpec, edited_sample
from .ledger import CommitOutcome, SQLiteCommitLedger
from .models import AudioArtifact, BatchPlan, ConditionProfile, DatasetPolicy, SampleSpec, StageAttempt, StageReport, TextArtifact, content_hash, to_dict, write_json
from .preflight import PreparedSample, prepare_batch, prepare_sample
from .split_registry import GlobalSplitRegistry
from .text import TextEditor
from .workers import PersistentTTSBackend
from .verifiers import CleanAudioVerifier, FinalASRVerifier


QuotaSlotMap = dict[tuple[str, str], tuple[str, str]]


def clean_gen_key(sample: SampleSpec) -> str:
    reference = Path(sample.reference_audio).expanduser() if sample.reference_audio else None
    reference_id = file_hash(str(reference)) if reference and reference.is_file() else sample.reference_audio
    return content_hash((TextEditor().edit(sample).tts_input, reference_id, sample.reference_transcript, sample.tts_backend_revision))


T = TypeVar("T")


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_dir: Path
    batch_id: str
    plan_id: str
    mode: str
    input_plan_hash: str | None = None
    consumed: bool = False
    quota_slot_map: QuotaSlotMap | None = None


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    variant_id: str
    status: str
    acceptance_class: str | None
    attempts: tuple[StageAttempt, ...]
    clean_audio_path: str | None = None
    augmented_audio_path: str | None = None
    error: str | None = None

    commit_outcome: str | None = None
    run_id: str | None = None
    clean_audio_sha256: str | None = None
    review_record: dict[str, Any] | None = None
    condition_profile_id: str | None = None
    phenomenon_type: str | None = None
    critical_spans: list[dict[str, Any]] | None = None


class DatasetCommitter:
    """Commit to the ledger first; never append to the derived manifest."""

    def __init__(self, manifest_path: Path, allow_mock_commit: bool = False,
                 approved_verifier_digests: tuple[str, ...] = ()) -> None:
        self.manifest_path = manifest_path
        db_path = manifest_path.parent / "ledger.sqlite3"
        if not db_path.exists() and manifest_path.exists() and manifest_path.stat().st_size:
            raise ValueError("legacy manifest without ledger; use a fresh output_root")
        self.ledger = SQLiteCommitLedger(db_path, allow_mock_commit, approved_verifier_digests)
        # Recover a crash between SQLite COMMIT and projection/rename.
        if self.ledger.count():
            self.ledger.export_manifest(self.manifest_path)

    def commit(self, record: dict[str, Any], *, quota_slot_key: tuple[str, str] | None = None) -> CommitOutcome:
        outcome = self.ledger.commit_variant(record, quota_slot_key=quota_slot_key)
        self.ledger.export_manifest(self.manifest_path)
        return outcome


class PipelineRunner:
    """Run a frozen BatchPlan without allowing stage code to change quotas."""

    def __init__(self, policy: DatasetPolicy, tts_backend: TTSBackend | None = None, asr_backend: ASRBackend | None = None, *, allow_mock_commit: bool = False,
                 split_registry: GlobalSplitRegistry | None = None, secondary_asr_backend: ASRBackend | None = None,
                 aligner_backend: ForcedAlignerBackend | None = None,
                 acoustic_tagger_backend: AcousticTaggerBackend | None = None,
                 edit_backend: SpeechEditBackend | None = None,
                 enable_clean_cache: bool = False) -> None:
        self.allow_mock_commit = allow_mock_commit is True
        policy.validate()
        self.policy = policy
        self.tts_backend = MockTTSBackend(policy.sample_rate) if tts_backend is None else tts_backend
        self.asr_backend = MockASRBackend() if asr_backend is None else asr_backend
        self.secondary_asr_backend = secondary_asr_backend
        self.aligner_backend = aligner_backend
        self.acoustic_tagger_backend = acoustic_tagger_backend
        self.edit_backend = edit_backend
        self._check_editor()
        self.clean_verifier = CleanAudioVerifier()
        self.asr_verifier = FinalASRVerifier(self.asr_backend)
        self.root = Path(policy.output_root).resolve()
        self._active_run_ctx: RunContext | None = None
        self._run_lock = RLock()
        self._sidecar_lock = Lock()
        self.last_run_dir: Path | None = None
        self.last_run_id: str | None = None
        self.last_summary: dict[str, Any] = {}
        self.manifest_path = self.root / "manifest.jsonl"
        self.quarantine_path = self.root / "quarantine.jsonl"
        self.review_path = self.root / "review_required.jsonl"
        self.committer = DatasetCommitter(self.manifest_path, allow_mock_commit, policy.approved_verifier_digests)

        self.clean_cache = VerifiedCleanCache(self.root) if enable_clean_cache else None
        self.split_registry = split_registry if split_registry is not None else GlobalSplitRegistry(self.committer.ledger.db_path)

    def _check_editor(self) -> dict | None:
        backend = self.edit_backend
        if backend is None:
            return
        meta = backend.runtime_metadata()
        if not self.allow_mock_commit and (getattr(backend, "is_mock", True) is not False
                                           or meta.get("is_mock") is not False):
            raise MockBackendPublishError("cannot publish with mock editor")
        approved = self.policy.approved_editor_digests
        if approved:
            if meta.get("command_digest", meta.get("digest")) not in approved:
                raise MockBackendPublishError("editor digest is not approved")
        return meta

    def _require_publishable_backends(self) -> None:
        if not self.allow_mock_commit and any(
            getattr(backend, "is_mock", True) is not False for backend in (
                self.tts_backend, self.asr_backend, self.secondary_asr_backend, self.aligner_backend,
                self.acoustic_tagger_backend, self.edit_backend) if backend is not None
        ):
            raise MockBackendPublishError("cannot publish with mock or unattested backends; --allow-mock-commit is test-only")

        approved = self.policy.approved_verifier_digests
        if not self.allow_mock_commit and approved and any(
            backend.runtime_metadata().get("digest") not in approved
            for backend in (self.asr_backend, self.secondary_asr_backend) if backend is not None
        ):
            raise MockBackendPublishError("verifier digest is not approved")

        self._check_editor()

        for role, backend, digests in (("aligner", self.aligner_backend, self.policy.approved_aligner_digests),
                                       ("tagger", self.acoustic_tagger_backend, self.policy.approved_tagger_digests)):
            if not self.allow_mock_commit and digests and (
                backend is None or backend.runtime_metadata().get("digest") not in digests
            ):
                raise MockBackendPublishError(f"{role} digest is not approved")

    @contextmanager
    def run_context(self, batch_id: str, plan_id: str, mode: str, run_id: str | None = None, *,
                    quota_slot_map: QuotaSlotMap | None = None):
        run_id = uuid4().hex if run_id is None else run_id
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", run_id):
            raise ValueError(f"invalid run_id: {run_id!r}")
        directory = self.root / "runs" / run_id
        ctx = RunContext(run_id, directory, batch_id, plan_id, mode,
                         quota_slot_map=None if quota_slot_map is None else dict(quota_slot_map))
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("runner already has an active run")
        try:
            if self._active_run_ctx is not None:
                raise RuntimeError("runner already has an active run")
            directory.mkdir(parents=True, exist_ok=False)
            ledger = self.committer.ledger
            ledger.start_run(run_id, self.policy.dataset_id, batch_id, plan_id, content_hash(self.policy), mode, directory)
            self._active_run_ctx = ctx
            self.last_run_dir, self.last_run_id = directory, run_id
            self.last_summary = {}
            try:
                for name in ("clean", "augmented", "attempts"):
                    (directory / name).mkdir()
                yield directory
            except BaseException:
                ledger.finish_run(run_id, "failed")
                raise
            else:
                ledger.finish_run(run_id, "finished")
            finally:
                self._active_run_ctx = None
        finally:
            self._run_lock.release()

    def _fresh_context(self) -> RunContext:
        ctx = self._active_run_ctx
        if ctx is None or ctx.consumed:
            raise RuntimeError("an active, unused run context is required")
        return ctx

    def update_run_plan(self, plan: BatchPlan, input_plan_hash: str) -> None:
        with self._run_lock:
            ctx = self._fresh_context()
            plan_id = content_hash(plan)
            self.committer.ledger.update_run_plan(ctx.run_id, plan_id=plan_id,
                                                  policy_hash=content_hash(self.policy), input_plan_hash=input_plan_hash)
            self._active_run_ctx = replace(ctx, plan_id=plan_id, input_plan_hash=input_plan_hash)

    def _consume_context(self, batch_id: str, mode: str) -> RunContext:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("run context belongs to another thread")
        try:
            ctx = self._fresh_context()
            if (batch_id, mode) != (ctx.batch_id, ctx.mode):
                raise RuntimeError("batch or mode does not match the active run context")
            self._active_run_ctx = replace(ctx, consumed=True)
            return self._active_run_ctx
        finally:
            self._run_lock.release()

    def run_batch(
        self,
        plan: BatchPlan,
        *,
        condition_profiles: dict[str, ConditionProfile] | None = None,
        clean_only: bool = False,
        run_id: str | None = None,
        quota_slot_map: QuotaSlotMap | None = None,
        max_workers: int = 1,
    ) -> list[SampleResult]:
        mode = "clean_only" if clean_only else "batch"
        with self.run_context(plan.batch_id, content_hash(plan), mode, run_id, quota_slot_map=quota_slot_map):
            return self.execute_batch(plan, condition_profiles, mode, max_workers=max_workers)

    def execute_batch(self, plan: BatchPlan, condition_profiles: dict[str, ConditionProfile] | None,
                      mode: str, *, max_workers: int = 1) -> list[SampleResult]:
        """Execute within a fresh run_context (shared with CLI planning)."""
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        run_ctx = self._consume_context(plan.batch_id, mode)
        if mode not in ("batch", "clean_only", "plan_only", "preflight"):
            raise ValueError(f"unknown batch mode: {mode}")
        clean_only = mode == "clean_only"
        if mode == "batch":
            self._require_publishable_backends()
        prepared = prepare_batch(
            self.policy, plan, condition_profiles, self.tts_backend.backend_id,
            self.tts_backend.backend_revision, split_registry=self.split_registry,
        )
        self._write_preflight(run_ctx, prepared)
        if mode in ("plan_only", "preflight"):
            self._summarize(run_ctx, [], planned=len(prepared))
            return []
        if not clean_only and any(item.sample.rir_path and item.report.status == "accepted" for item in prepared):
            load_rir_transform()
        results = []
        try:
            if max_workers == 1:
                for item in prepared:
                    results.append(self._run_prepared(run_ctx, item, clean_only))
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(self._run_prepared, run_ctx, item, clean_only) for item in prepared]
                # All tasks have finished. Keep plan order even in the failure summary.
                results.extend(f.result() for f in futures if f.exception() is None)
                for future in futures:
                    future.result()  # propagate any unexpected stage exception
        except BaseException:
            # Record completed work without treating unprocessed samples as delivered.
            self._summarize(run_ctx, results, planned=len(prepared), status="failed")
            self.committer.ledger.export_manifest(self.manifest_path)
            raise
        self._summarize(run_ctx, results)
        return results

    def _write_preflight(self, run_ctx: RunContext, prepared: tuple[PreparedSample, ...]) -> None:
        report = {"run_id": run_ctx.run_id, "batch_id": run_ctx.batch_id,
                  "policy_version": self.policy.policy_version, "samples": prepared}
        write_json(str(run_ctx.run_dir / "preflight.json"), report)

    def _summarize(self, run_ctx: RunContext, results: list[SampleResult], *, planned: int | None = None,
                   status: str = "finished") -> None:
        summary = {
            "status": status,
            "batch_id": run_ctx.batch_id,
            "run_id": run_ctx.run_id,
            "run_dir": str(run_ctx.run_dir),
            "plan_id": run_ctx.plan_id,
            "input_plan_hash": run_ctx.input_plan_hash,
            "inserted_count": sum(r.commit_outcome == "inserted" for r in results),
            "already_identical_count": sum(r.commit_outcome == "already_identical" for r in results),
            "conflict_count": sum(r.commit_outcome == "conflict" for r in results),
            "unique_committed_count": self.committer.ledger.count(self.policy.dataset_id),
            "policy_version": self.policy.policy_version,
            "planned": len(results) if planned is None else planned,
            "committed": sum(result.status == "committed" for result in results),
            "clean_verified": sum(result.status == "clean_verified" for result in results),
            "infra_failed": sum(result.status == "infra_failed" for result in results),
            "quarantined": sum(result.status == "quarantined" for result in results),
            "review_required": sum(result.status == "review_required" for result in results),
            "results": [to_dict(result) for result in results],
        }
        write_json(str(run_ctx.run_dir / "batch_summary.json"), summary)
        self._append_jsonl(self.root / "batch_summaries.jsonl", summary)
        self.last_summary = summary

    def run_sample(self, sample: SampleSpec) -> SampleResult:
        plan = BatchPlan(sample.batch_id, self.policy.policy_version, (sample.condition_profile_id,), (sample,))
        return self.run_batch(plan)[0]

    def resume_from_clean(
        self,
        sample: SampleSpec,
        clean_path: str,
        *,
        condition_profiles: dict[str, ConditionProfile] | None = None,
        run_id: str | None = None,
        quota_slot_map: QuotaSlotMap | None = None,
    ) -> SampleResult:
        """Continue a sample after an existing, immutable clean artifact.

        This path re-runs preflight and clean-ASR verification, then starts at
        augmentation. It never invokes the TTS backend or overwrites the
        supplied clean file.
        """
        with self.run_context(sample.batch_id, content_hash(sample), "resume_from_clean", run_id,
                              quota_slot_map=quota_slot_map):
            run_ctx = self._consume_context(sample.batch_id, "resume_from_clean")
            if condition_profiles is not None and sample.condition_profile_id not in condition_profiles:
                raise ValueError(f"unknown condition profile: {sample.condition_profile_id}")
            self._require_publishable_backends()
            profile = condition_profiles.get(sample.condition_profile_id) if condition_profiles else None
            item = prepare_sample(
                self.policy, sample, profile, self.tts_backend.backend_id, self.tts_backend.backend_revision,
                split_registry=self.split_registry,
            )
            self._write_preflight(run_ctx, (item,))
            result = self._resume_prepared(run_ctx, item, clean_path)
            self._summarize(run_ctx, [result])
            return result

    def run_edit_branch(self, parent_sample: SampleSpec, parent_clean_path: Path | str, edit_spec: EditSpec, *,
                        new_variant_id: str, condition_profiles: Sequence[ConditionProfile] | None = None
                        ) -> SampleResult | list[SampleResult]:
        """Edit one authenticated clean parent once, then fan out verified audio by condition."""
        if self.edit_backend is None:
            raise ValueError("edit_backend is required")
        self._require_publishable_backends()
        parent_variant_id = (parent_sample.sample_id if parent_sample.sample_variant_id is None
                             else parent_sample.sample_variant_id)
        if not all(isinstance(value, str) and value.strip() for value in
                   (parent_sample.sample_id, parent_variant_id, parent_sample.text_family_id)):
            raise ValueError("complete parent clean artifact identity required")
        if not isinstance(new_variant_id, str) or not new_variant_id.strip() or new_variant_id == parent_variant_id:
            raise ValueError("invalid or colliding new_variant_id")
        spoken = edit_spec.replacement_spoken or ""
        invalid_spoken = any(ch.isdigit() for ch in spoken) or re.search(r"[$%€£¥:/@#&+=]", spoken)
        # Invalid surfaces are preflight failures even if they could not be spliced.
        child = (replace(parent_sample, sample_variant_id=new_variant_id) if invalid_spoken else
                 edited_sample(parent_sample, edit_spec, new_variant_id))
        profiles = [None] if condition_profiles is None else list(condition_profiles)
        if not profiles or len({p.profile_id for p in profiles if p}) != sum(p is not None for p in profiles):
            raise ValueError("expected distinct condition profiles")
        items = []
        for profile in profiles:
            profile_id = profile.profile_id if profile else child.condition_profile_id
            variant = new_variant_id if len(profiles) == 1 else f"{new_variant_id}__{profile_id}"
            sample = replace(child, sample_variant_id=variant, condition_profile_id=profile_id)
            item = prepare_sample(self.policy, sample, profile, self.tts_backend.backend_id,
                                  self.tts_backend.backend_revision, split_registry=self.split_registry)
            if invalid_spoken:
                item = replace(item, report=replace(item.report, status="rejected",
                               failure_codes=(*item.report.failure_codes, "unexpanded_numeric_symbol")))
            items.append(item)
        with self.run_context(child.batch_id, content_hash((child, edit_spec, profiles)), "edit_branch"):
            ctx = self._consume_context(child.batch_id, "edit_branch")
            self._write_preflight(ctx, tuple(items))
            results = self._edit_prepared(ctx, items, parent_sample, Path(parent_clean_path), edit_spec)
            self._summarize(ctx, results)
            return results[0] if len(results) == 1 else results

    def _edit_prepared(self, ctx, items, parent, source, spec):
        if not source.is_file():
            raise ValueError("parent clean audio is missing")
        # Hash and edit a private snapshot, not a mutable caller-owned path.
        snapshot = ctx.run_dir / "parent.wav"
        shutil.copyfile(source, snapshot)
        parent_hash = file_hash(str(snapshot))
        mode = snapshot.stat().st_mode & 0o777
        snapshot.chmod(0o444)
        try:
            return self._edit_snapshot(ctx, items, parent, snapshot, parent_hash, spec)
        finally:
            snapshot.chmod(mode)
            snapshot.unlink()

    def _edit_snapshot(self, ctx, items, parent, snapshot, parent_hash, spec):
        ledger = self.committer.ledger
        producer = ledger.authenticate_clean_artifact(parent_hash, sample_id=parent.sample_id,
            variant_id=parent.variant_id, text_family_id=parent.text_family_id, require_verified=True)
        if producer is None or (not self.allow_mock_commit and producer["actual_tts_is_mock"] is not False):
            raise MockBackendPublishError("parent clean artifact is unauthenticated")
        if producer.get("clean_gen_key") and clean_gen_key(parent) != producer["clean_gen_key"]:
            raise ValueError("parent clean generation key mismatch")
        conflicts = self.split_registry.check_identities({"pcm_float32_sha256": [compute_pcm_float32_sha256(snapshot)]}, parent.split)
        if conflicts:
            raise SplitLeakageError(conflicts)
        valid = []
        results = {}
        for i in items:
            if i.report.status == "accepted" and i.text is not None:
                valid.append(i)
            else:
                results[i.sample.variant_id] = self._finish(ctx, i, "quarantined", None,
                    [StageAttempt("preflight", 1, i.report.status, i.report)], error="edit_child_preflight_failed")
        if valid:
            for result in self._edit_valid(ctx, valid, parent, snapshot, parent_hash, spec, producer):
                results[result.variant_id] = result
        return [results[i.sample.variant_id] for i in items]

    def _edit_valid(self, ctx, items, parent, snapshot, parent_hash, spec, producer):
        ledger = self.committer.ledger
        item = items[0]
        attempts = []

        def finish(status, reason, remaining=items):
            return [self._finish(ctx, i, status, None, [StageAttempt("preflight", 1, i.report.status, i.report), *attempts],
                                 error=reason) for i in remaining]

        path = ctx.run_dir / "clean" / "edited.wav"
        seed = self.policy.random_seed + parent.augmentation_seed
        identity = {k: producer[k] for k in ("actual_tts_adapter", "actual_tts_digest", "actual_tts_is_mock")}
        def next_number(stage):
            return 1 + sum(a.stage == stage for a in attempts)

        def edit():
            self._check_editor()
            number = next_number("speech_edit")
            attempt_input = ctx.run_dir / f"edit-input-{number}.wav"
            try:
                path.unlink(missing_ok=True)
                shutil.copyfile(snapshot, attempt_input)
                if file_hash(str(attempt_input)) != parent_hash:
                    raise BackendInfraError("parent snapshot hash mismatch")
                try:
                    provenance = self.edit_backend.edit(clean_audio_path=attempt_input,
                        source_transcript=TextEditor().edit(parent).training_transcript,
                        edit_spec=spec, output_path=path, seed=seed)
                    editor = self._check_editor()
                    if not self.allow_mock_commit and provenance.get("is_mock", False) is not False:
                        raise MockBackendPublishError("mock edit result")
                finally:
                    if file_hash(str(snapshot)) != parent_hash:
                        raise BackendInfraError("parent snapshot hash mismatch")
                audio = read_wav(str(path))
                artifact = AudioArtifact(item.sample.sample_id, item.sample.variant_id, str(path), audio.sample_rate,
                    audio.duration_sec, file_hash(str(path)), parent_hash, "speech-edit", "v1", number,
                    "speech-editor", "v1", identity)
                return artifact, editor, provenance
            except Exception:
                path.unlink(missing_ok=True)
                raise
            finally:
                attempt_input.unlink(missing_ok=True)

        def check_integrity(artifact):
            try:
                if file_hash(str(path)) == artifact.content_hash:
                    return
                reason = "edited child hash mismatch"
            except OSError as error:
                reason = str(error)
            failure = StageReport("edit_integrity", "infra_failure", failure_codes=("child_integrity_failed",))
            attempts.append(StageAttempt(failure.stage, next_number(failure.stage), failure.status, failure,
                                         str(path), error_kind="infra"))
            raise BackendInfraError(reason)

        try:
            artifact, editor, provenance = self._backend_call("speech_edit", attempts, edit)
            success = StageReport("speech_edit", "accepted", input_hashes=(parent_hash,))
            attempts.append(StageAttempt("speech_edit", artifact.attempt, success.status, success, str(path)))
            metadata = {"parent_sample_id": parent.sample_id, "parent_variant_id": parent.variant_id,
                        "source_family_id": parent.text_family_id, "edit_spec": spec.to_dict(), "seed": seed,
                        "editor": editor, "result": provenance}
            report = self._verify_edit_axis1(item, artifact, attempts, spec)
            check_integrity(artifact)
        except BackendInfraError as error:
            return finish("infra_failed", str(error))
        except (OSError, ValueError, EOFError, wave.Error) as error:
            return finish("quarantined", f"edited_audio_invalid:{error}")
        if report.status != "accepted":
            return finish("quarantined", "axis1_clean_reverification_failed")
        self._require_publishable_backends()
        self._claim_artifacts(ctx, item, artifact)
        fsync_path_and_parents(path, self.root)
        results = []
        for i in items:
            sample = i.sample
            clean = replace(artifact, variant_id=sample.variant_id)
            try:
                check_integrity(clean)
            except BackendInfraError as error:
                return results + finish("infra_failed", str(error), items[len(results):])
            ledger.register_clean_artifact(clean.content_hash, sample.sample_id, sample.variant_id, ctx.run_id,
                                           str(path), **identity, clean_gen_key=clean_gen_key(sample),
                                           text_family_id=sample.text_family_id, axis1_verified=1,
                                           parent_clean_audio_sha256=parent_hash, edit_provenance_json=json.dumps(metadata))
            try:
                check_integrity(clean)
            except BackendInfraError as error:
                return results + finish("infra_failed", str(error), items[len(results):])
            results.append(self._complete_clean(ctx, i, clean, [StageAttempt("preflight", 1, "accepted", i.report),
                                                                 *attempts], report))
        return results

    def _verify_edit_axis1(self, item, artifact, attempts, spec):
        # Use the span-aware verifier and tempo limits even for legacy datasets.
        policy = replace(self.policy, gate_mode="asymmetric_v4", clean_asr_min_word_accuracy=1.0)
        signal = self._backend_call("clean_audio", attempts, lambda: self.clean_verifier.verify(
            artifact, policy, item.sample.target_duration_range_sec, text=item.text))
        attempts.append(StageAttempt("clean_audio", 1 + sum(a.stage == "clean_audio" for a in attempts), signal.status, signal, artifact.path))
        if signal.status != "accepted":
            return signal
        report = self._backend_call("clean_asr", attempts, lambda: self.asr_verifier.verify(
            artifact, item.text, policy, "clean_asr"))
        # OpenASR normalization can elide fillers. Also demand the full written or
        # spoken word sequence so a dropped surrounding word cannot be hidden.
        def words(text):
            return re.findall(r"[\w']+", text.casefold())
        exact = words(report.metrics["auxiliary_asr_transcript"]) in (
            words(item.text.tts_input), words(item.text.training_transcript))
        failures = [] if exact else ["edited_word_sequence_mismatch"]
        if spec.edit_type == "content_changing":
            span = next(s for s in item.text.critical_spans if s.span_id == spec.target_span_id)
            meta = span.semantic_value
            heard = words(report.metrics["auxiliary_asr_transcript"])
            new = words(spec.replacement_spoken)
            old = [words(form) for form in meta["old_target_surfaces"]]
            # Match context on BOTH sides. A replacement heard elsewhere in the
            # sentence (or the verifier accepting the written alias) isn't proof.
            matched = False
            for reference, offset, surface in (
                (item.text.tts_input, meta["spoken_start"], spec.replacement_spoken),
                (item.text.training_transcript, meta["written_start"], spec.replacement_written),
            ):
                before = words(reference[:offset])
                after = words(reference[offset + len(surface):])
                window = heard[len(before):len(heard) - len(after)]
                if new and heard == before + window + after and window == new and window not in old:
                    matched = True
                    break
            if not matched:
                failures.append("edited_spoken_target_mismatch")
        report = replace(report, status="rejected" if failures else report.status,
                         metrics={**report.metrics, "target_span_id": spec.target_span_id, "whole_transcript_exact": exact},
                         failure_codes=report.failure_codes + tuple(failures))
        attempts.append(StageAttempt("clean_asr", 1 + sum(a.stage == "clean_asr" for a in attempts), report.status, report, artifact.path))
        return report

    def _resume_prepared(self, run_ctx: RunContext, item: PreparedSample, clean_path: str) -> SampleResult:
        sample = item.sample
        attempts = [StageAttempt("preflight", 1, item.report.status, item.report)]
        if item.report.status != "accepted" or item.text is None:
            return self._finish(run_ctx, item, "quarantined", None, attempts, error="preflight_failed")
        path = run_ctx.run_dir / "clean" / f"{sample.variant_id}.wav"

        def load_clean():
            source = Path(clean_path).expanduser().resolve()
            shutil.copyfile(source, path)
            audio = read_wav(str(path))
            pcm = compute_pcm_float32_sha256(path)
            conflicts = self.split_registry.check_identities({"pcm_float32_sha256": [pcm]}, sample.split)
            if conflicts:
                raise SplitLeakageError(conflicts)
            audio_hash = file_hash(str(path))
            ledger = self.committer.ledger
            producer = ledger.get_clean_artifact(audio_hash, sample_id=sample.sample_id, variant_id=sample.variant_id)
            if producer and producer.get('clean_gen_key') and producer['clean_gen_key'] != clean_gen_key(sample):
                raise ValueError('clean generation key mismatch')
            if producer is None and ledger.get_clean_artifact(audio_hash) is not None:
                raise MockBackendPublishError("registered clean audio belongs to another sample or variant")
            if producer is None and self.allow_mock_commit:
                producer = json.loads(source.with_suffix(".provenance.json").read_text(encoding="utf-8"))
                if not isinstance(producer, dict) or producer.get("content_hash") != audio_hash:
                    raise ValueError("clean audio provenance hash mismatch")
            if producer is None or (not self.allow_mock_commit and producer.get("actual_tts_is_mock") is not False):
                raise MockBackendPublishError("cannot resume mock or unattested clean audio for publication")
            identity = {f"actual_tts_{field}": producer.get(f"actual_tts_{field}")
                        for field in ("adapter", "digest", "is_mock")}
            if (not isinstance(identity["actual_tts_is_mock"], bool) or
                    not all(isinstance(identity[key], str) and identity[key].strip()
                            for key in ("actual_tts_adapter", "actual_tts_digest"))):
                if self.allow_mock_commit:
                    raise ValueError("incomplete clean audio provenance")
                raise MockBackendPublishError("incomplete clean audio provenance")
            write_json(str(path.with_suffix(".provenance.json")), {"content_hash": audio_hash, **identity})
            return AudioArtifact(
                sample.sample_id, sample.variant_id, str(path), audio.sample_rate,
                audio.duration_sec, audio_hash, item.text.input_hash,
                sample.tts_backend_id, sample.tts_backend_revision, 0,
                "tts-generator", "resume-v1", {"resumed": True, **identity},
            )

        try:
            artifact = self._backend_call("clean_audio", attempts, load_clean)
            clean_report = self._verify_signal("clean_audio", artifact, sample, attempts, item.text)
        except BackendInfraError as error:
            return self._finish(run_ctx, item, "infra_failed", None, attempts, error=str(error))
        except SplitLeakageError:
            raise
        except (ValueError, EOFError, wave.Error) as error:
            return self._finish(run_ctx, item, "quarantined", None, attempts, error=f"clean_audio_resume_error:{type(error).__name__}")
        attempts.append(StageAttempt("clean_audio", 0, clean_report.status, clean_report, str(path)))
        if clean_report.status != "accepted":
            return self._finish(run_ctx, item, "quarantined", None, attempts, str(path), error="clean_audio_verification_failed")
        return self._complete_clean(run_ctx, item, artifact, attempts)

    def _run_prepared(self, run_ctx: RunContext, item: PreparedSample, clean_only: bool) -> SampleResult:
        sample, text, report = item.sample, item.text, item.report
        attempts = [StageAttempt("preflight", 1, report.status, report)]
        if report.status != "accepted" or text is None:
            return self._finish(run_ctx, item, "quarantined", None, attempts, error="preflight_failed")
        synthesis_sample = sample
        if sample.reference_audio:
            refs = run_ctx.run_dir / "refs"
            refs.mkdir(exist_ok=True)
            snapshot = refs / f"{sample.variant_id}.wav"
            with open(sample.reference_audio, "rb") as source, snapshot.open("xb") as dest:
                shutil.copyfileobj(source, dest)
            if file_hash(str(snapshot)) != report.metrics["asset_hashes"]["reference_audio"]:
                raise SplitLeakageError("reference_audio_hash changed since preflight")
            snapshot.chmod(0o444)
            synthesis_sample = replace(sample, reference_audio=str(snapshot))
        try:
            clean_artifact, clean_report = self._synthesize_and_verify(
                run_ctx, synthesis_sample, text, attempts, cache=None if clean_only else self.clean_cache,
                reference_hash=report.metrics["asset_hashes"].get("reference_audio"))
        except BackendInfraError as error:
            return self._finish(run_ctx, item, "infra_failed", None, attempts, error=str(error))
        if clean_artifact is None or clean_report is None or (
            clean_report.status != "accepted" and clean_report.stage != "clean_asr"
        ):
            return self._finish(run_ctx, item, "quarantined", None, attempts, error="clean_audio_verification_failed")
        if clean_only and clean_report.status == "accepted":
            self.committer.ledger.mark_clean_artifact_verified(clean_artifact.content_hash,
                sample_id=sample.sample_id, variant_id=sample.variant_id)
            self._claim_artifacts(run_ctx, item, clean_artifact)
            return self._finish(run_ctx, item, "clean_verified", None, attempts, clean_artifact.path,
                                clean_audio_sha256=clean_artifact.content_hash)
        return self._complete_clean(run_ctx, item, clean_artifact, attempts,
                                    clean_report if clean_report.stage == "clean_asr" else None)

    def _backend_call(self, stage: str, attempts: list[StageAttempt], call: Callable[[], T]) -> T:
        """Retry only infrastructure failures; the outer quality loop is independent."""
        failures = sum(a.stage == stage and a.error_kind == "infra" for a in attempts)
        while True:
            try:
                return call()
            except (BackendInfraError, OSError, subprocess.SubprocessError) as error:
                code = error.code if isinstance(error, BackendInfraError) else type(error).__name__
                report = StageReport(stage, "infra_failure", failure_codes=(code,))
                number = 1 + sum(a.stage == stage for a in attempts)
                attempts.append(StageAttempt(stage, number, report.status, report, error_kind="infra"))
                failures += 1
                if failures >= self.policy.max_infra_attempts:
                    raise BackendInfraError(f"{stage}:{code}: {error}") from error

    def _verify_signal(self, stage: str, artifact: AudioArtifact, sample: SampleSpec,
                       attempts: list[StageAttempt], text: TextArtifact | None = None) -> StageReport:
        kwargs = {"text": text} if self.policy.gate_mode == "asymmetric_v4" and text else {}
        return self._backend_call(stage, attempts, lambda: self.clean_verifier.verify(
            artifact, self.policy, sample.target_duration_range_sec, **kwargs))

    def _verify_clean_asr(self, artifact: AudioArtifact, text: TextArtifact, attempts: list[StageAttempt]) -> StageReport:
        primary = self._verify_asr("clean_asr", artifact, text, attempts)
        if (self.policy.gate_mode == "asymmetric_v4" and primary.status == "review_required"
                and self.secondary_asr_backend is not None and not primary.metrics["confusable_hits"]):
            return self._verify_asr("clean_asr_secondary", artifact, text, attempts,
                                    verifier=FinalASRVerifier(self.secondary_asr_backend))
        return primary

    def _verify_asr(self, stage: str, artifact: AudioArtifact, text: TextArtifact, attempts: list[StageAttempt],
                    verifier: FinalASRVerifier | None = None, **kwargs) -> StageReport:
        gate = "clean_asr" if stage == "clean_asr_secondary" else stage
        report = self._backend_call(stage, attempts, lambda: (verifier or self.asr_verifier).verify(
            artifact, text, self.policy, gate, **kwargs))
        number = 1 + sum(a.stage == stage for a in attempts)
        attempts.append(StageAttempt(stage, number, report.status, report, artifact.path,
                                     None if report.status == "accepted" else "quality"))
        return report

    def _claim_artifacts(self, run_ctx: RunContext, item: PreparedSample, *artifacts: AudioArtifact) -> None:
        pcm = [*item.identities.get("pcm_float32_sha256", ()),
               *(compute_pcm_float32_sha256(Path(a.path)) for a in artifacts)]
        self.split_registry.register_identities({**item.identities, "pcm_float32_sha256": pcm},
                                                item.sample.split, run_ctx.run_id)

    def _complete_clean(self, run_ctx: RunContext, item: PreparedSample, clean: AudioArtifact, attempts: list[StageAttempt],
                        clean_report: StageReport | None = None) -> SampleResult:
        sample, text = item.sample, item.text
        assert text is not None
        augmented = None
        try:
            report = clean_report or self._verify_clean_asr(clean, text, attempts)
            if report.status == "accepted":
                # Resume in mock-only mode may use an external sidecar rather than a ledger row.
                if (run_ctx.mode != "edit_branch" and self.committer.ledger.get_clean_artifact(
                        clean.content_hash, sample_id=sample.sample_id, variant_id=sample.variant_id) is not None):
                    self.committer.ledger.mark_clean_artifact_verified(clean.content_hash,
                        sample_id=sample.sample_id, variant_id=sample.variant_id)
                asymmetric = self.policy.gate_mode == "asymmetric_v4"
                evidence = {}
                spans = []
                if asymmetric and self.aligner_backend is not None and text.critical_spans:
                    words = self._backend_call("forced_aligner", attempts, lambda: self.aligner_backend.align(
                        clean.path, text.tts_input, sample.language))
                    metadata = self.aligner_backend.runtime_metadata()
                    evidence.update(actual_aligner_adapter=metadata["adapter"], actual_aligner_digest=metadata["digest"])
                    spans = locate_critical_spans(words, text.critical_spans, sample.language, text.phenomenon_type)
                augmented, signal = self._augment_and_verify(run_ctx, sample, clean, attempts, spans)
                if augmented is None or signal is None or signal.status != "accepted":
                    return self._finish(run_ctx, item, "quarantined", None, attempts, clean.path, error="augmentation_verification_failed",
                                        clean_audio_sha256=clean.content_hash)
                if asymmetric:
                    if self.aligner_backend is not None:
                        evidence.update(local_span_snr_db=signal.metrics.get("local_span_snr_db", {}),
                                        expected_span_ids=[span.span_id for span in text.critical_spans],
                                        missing_or_truncated_span_ids=signal.metrics.get("missing_or_truncated_span_ids", []))
                    if self.acoustic_tagger_backend is not None:
                        evidence["acoustic_tag"] = self._backend_call("acoustic_tagger", attempts,
                            lambda: self.acoustic_tagger_backend.tag(augmented.path))
                report = self._verify_asr("final_asr", augmented, text, attempts, **evidence)
        except BackendInfraError as error:
            return self._finish(run_ctx, item, "infra_failed", None, attempts, clean.path,
                                augmented.path if augmented else None, error=str(error), clean_audio_sha256=clean.content_hash)
        if report.status != "accepted":
            review = report.status == "review_required"
            review_record = None
            if review and augmented is not None:
                self._claim_artifacts(run_ctx, item, clean, augmented)
                review_record = self._build_manifest_record(run_ctx, sample, text, clean, augmented, attempts,
                                                            "review_required")
                review_record["split_identities"] = item.identities
                self.committer.ledger.register_final_review(review_record)
            gate = "final" if augmented else "clean"
            return self._finish(run_ctx, item, "review_required" if review else "quarantined", "review_required" if review else None,
                                attempts, clean.path, augmented.path if augmented else None, error=f"{gate}_transcript_gate_failed",
                                clean_audio_sha256=clean.content_hash, review_record=review_record)
        assert augmented is not None
        # Claim before publication: concurrent writers must not publish a losing split.
        self._claim_artifacts(run_ctx, item, clean, augmented)
        self._require_publishable_backends()
        record = self._build_manifest_record(run_ctx, sample, text, clean, augmented, attempts)
        if run_ctx.quota_slot_map is None:
            outcome = self.committer.commit(record)
        else:
            slot_key = run_ctx.quota_slot_map[(sample.sample_id, sample.variant_id)]
            outcome = self.committer.commit(record, quota_slot_key=slot_key)
        if outcome.status == "SLOT_ALREADY_FILLED":
            return self._finish(run_ctx, item, "surplus_verified", None, attempts, clean.path, augmented.path,
                                commit_outcome="slot_already_filled", clean_audio_sha256=clean.content_hash)
        if outcome.status == "CONFLICT":
            return self._finish(run_ctx, item, "commit_conflict", None, attempts, clean.path, augmented.path,
                                error=outcome.reason, commit_outcome="conflict", clean_audio_sha256=clean.content_hash)
        canonical = outcome.canonical_record
        return self._finish(run_ctx, item, "committed", canonical["acceptance_class"], attempts,
                            canonical["clean_audio_path"], canonical["audio_path"], commit_outcome=outcome.status.lower(),
                            clean_audio_sha256=canonical["clean_audio_sha256"])

    def _clean_cache_key(self, sample: SampleSpec, text: TextArtifact, reference_hash: str | None,
                        seed: int, tts: dict, verifier: dict, secondary: dict | None) -> str:
        policy = self.policy
        return compute_clean_cache_key(
            tts_adapter=tts["actual_tts_adapter"], tts_digest=tts["actual_tts_digest"], tts_input=text.tts_input,
            reference_audio_sha256=reference_hash, reference_transcript=sample.reference_transcript,
            language=sample.language, seed=seed, gate_mode=policy.gate_mode,
            clean_gate_version=policy.acceptance_policy_version,
            verifier_adapter=verifier["actual_verifier_adapter"], verifier_digest=verifier["actual_verifier_digest"],
            clean_asr_min_accuracy=policy.clean_asr_min_word_accuracy,
            asymmetric_routine_min_accuracy=policy.asymmetric_routine_min_accuracy,
            min_words_per_sec=policy.min_words_per_sec, max_words_per_sec=policy.max_words_per_sec,
            critical_spans=text.critical_spans, sample_rate=policy.sample_rate, min_rms=policy.min_rms,
            max_clipping_ratio=policy.max_clipping_ratio, max_silence_ratio=policy.max_silence_ratio,
            target_duration_range_sec=sample.target_duration_range_sec or policy.target_duration_range_sec,
            extra_inputs={"phenomenon_type": text.phenomenon_type, "training_transcript": text.training_transcript, "semantic_spec": text.semantic_spec,
                          "speaker_id": sample.speaker_id, "speaking_rate": sample.speaking_rate,
                          "tts_revision": sample.tts_backend_revision, "verifier_language": policy.language,
                          "signal_version": self.clean_verifier.module_version, "asr_version": self.asr_verifier.module_version,
                          "equivalence_version": policy.transcript_equivalence_version, "secondary": secondary,
                          "tts_mock": tts["actual_tts_is_mock"], "verifier_mock": verifier["actual_verifier_is_mock"]})

    def _restore_cached_clean(self, entry: CachedCleanEntry, run_ctx: RunContext, sample: SampleSpec,
                              text: TextArtifact, path: Path, attempts: list[StageAttempt]) -> AudioArtifact | None:
        try:
            shutil.copyfile(entry.cached_audio_path, path)
        except FileNotFoundError:
            return None
        if file_hash(str(path)) != entry.clean_audio_sha256:
            path.unlink()
            return None
        fsync_path_and_parents(path, self.root)
        identity = dict(actual_tts_adapter=entry.actual_tts_adapter, actual_tts_digest=entry.actual_tts_digest,
                        actual_tts_is_mock=entry.actual_tts_is_mock)
        self.committer.ledger.register_clean_artifact(entry.clean_audio_sha256, sample.sample_id, sample.variant_id,
            run_ctx.run_id, str(path), clean_gen_key=clean_gen_key(sample), text_family_id=sample.text_family_id, axis1_verified=1, **identity)
        write_json(str(path.with_suffix(".provenance.json")), {"content_hash": entry.clean_audio_sha256, **identity})
        metrics = {"cache_hit": True, "clean_cache_key": entry.clean_cache_key, "clean_audio_sha256": entry.clean_audio_sha256,
                   "clean_signal_metrics": entry.clean_signal_metrics, "clean_asr_metrics": entry.clean_asr_metrics, **identity}
        report = StageReport("clean_cache_hit", "accepted", metrics=metrics)
        attempts.append(StageAttempt(report.stage, 1, report.status, report, str(path)))
        return AudioArtifact(sample.sample_id, sample.variant_id, str(path), entry.sample_rate, entry.duration_sec,
                             entry.clean_audio_sha256, text.input_hash, sample.tts_backend_id, sample.tts_backend_revision,
                             0, "tts-generator", "v1", identity)

    def _synthesize_and_verify(self, run_ctx: RunContext, sample: SampleSpec, text: TextArtifact,
                               attempts: list[StageAttempt], *, cache: VerifiedCleanCache | None,
                               reference_hash: str | None) -> tuple[AudioArtifact | None, StageReport | None]:
        max_attempts = self.policy.max_attempts_per_stage.get("tts", 1)
        last_artifact: AudioArtifact | None = None
        last_report: StageReport | None = None
        sample_dir = Path(tempfile.mkdtemp(prefix=f"{sample.variant_id}-", dir=run_ctx.run_dir / "clean"))
        for quality_attempt in range(max_attempts):
            seed = self.policy.random_seed + sample.augmentation_seed + quality_attempt

            reuse = cache is not None
            if reuse:
                tts_meta = getattr(self.tts_backend, "runtime_metadata", dict)()
                asr_meta = getattr(self.asr_backend, "runtime_metadata", dict)()
                tts = actual_identity(self.tts_backend, "tts", tts_meta)
                primary = actual_identity(self.asr_backend, "verifier", asr_meta)
                reuse = tts_meta.get("cacheable", True) and asr_meta.get("cacheable", True)
                secondary = None
                if self.secondary_asr_backend and self.policy.gate_mode == "asymmetric_v4":
                    meta = getattr(self.secondary_asr_backend, "runtime_metadata", dict)()
                    secondary = actual_identity(self.secondary_asr_backend, "verifier", meta)
                    reuse = reuse and meta.get("cacheable", True)
            if reuse:
                key = self._clean_cache_key(sample, text, reference_hash, seed, tts, primary, secondary)
                entry = cache.get(key, allow_mock_commit=self.allow_mock_commit,
                                  approved_verifier_digests=self.policy.approved_verifier_digests)
                if entry is not None:
                    artifact = self._restore_cached_clean(entry, run_ctx, sample, text, sample_dir / "cached.wav", attempts)
                    if artifact is not None:
                        return artifact, StageReport("clean_asr", "accepted", metrics=entry.clean_asr_metrics)

            def generate() -> AudioArtifact:
                attempt = 1 + sum(a.stage == "tts" for a in attempts)
                path = str(sample_dir / f"attempt-{attempt}.wav")
                identity = actual_identity(self.tts_backend, "tts")
                try:
                    options = ({"sample_rate": self.policy.sample_rate} if isinstance(self.tts_backend, PersistentTTSBackend) else {})
                    parameters = self.tts_backend.synthesize(text, sample, path, seed, **options)
                except BackendInfraError:
                    raise
                except RuntimeError as error:
                    # Older TTS adapters signal transient service errors this way.
                    raise TTSInfraError(str(error)) from error
                generated = read_wav(path)
                if generated.sample_rate != self.policy.sample_rate:
                    parameters = {**parameters, "source_sample_rate": generated.sample_rate,
                                  "resampled_to": self.policy.sample_rate}
                    generated = resample_linear(generated, self.policy.sample_rate)
                    write_wav(path, generated)
                return AudioArtifact(
                    sample.sample_id, sample.variant_id, path, self.policy.sample_rate, generated.duration_sec,
                    file_hash(path), text.input_hash, self.tts_backend.backend_id, self.tts_backend.backend_revision,
                    attempt, "tts-generator", "v1", {**parameters, **identity},
                )

            try:
                artifact = self._backend_call("tts", attempts, generate)
            except (ValueError, EOFError, wave.Error) as error:
                # A returned but malformed audio file is a failed quality attempt.
                attempt = 1 + sum(a.stage == "tts" for a in attempts)
                report = StageReport("tts", "retryable_failure", failure_codes=(f"tts_output_error:{type(error).__name__}",), module_id="tts-generator", module_version="v1")
                attempts.append(StageAttempt("tts", attempt, report.status, report, str(sample_dir / f"attempt-{attempt}.wav"), "quality"))
                last_report = report
                continue
            path, attempt = Path(artifact.path), artifact.attempt
            identity = {k: v for k, v in artifact.parameters.items() if k.startswith("actual_tts_")}
            generation_report = StageReport(
                "tts", "accepted", metrics={**to_dict(artifact), **identity},
                input_hashes=(text.input_hash,), module_id=artifact.module_id,
                module_version=artifact.module_version,
            )
            attempts.append(StageAttempt("tts", attempt, generation_report.status, generation_report, str(path)))
            self.committer.ledger.register_clean_artifact(artifact.content_hash, sample.sample_id, sample.variant_id,
                                                          run_ctx.run_id, str(path), clean_gen_key=clean_gen_key(sample), text_family_id=sample.text_family_id, **identity)
            report = self._verify_signal("clean_audio", artifact, sample, attempts, text)
            number = 1 + sum(a.stage == "clean_audio" for a in attempts)
            attempts.append(StageAttempt("clean_audio", number, report.status, report, str(path),
                                         None if report.status == "accepted" else "quality"))
            last_artifact, last_report = artifact, report
            if report.status == "accepted":
                signal_metrics = report.metrics
                if self.policy.gate_mode == "asymmetric_v4" or cache is not None:
                    report = self._verify_clean_asr(artifact, text, attempts)
                    last_report = report
                    if report.status != "accepted":
                        if self.policy.gate_mode == "asymmetric_v4":
                            continue
                        return artifact, report
                    if reuse:
                        verified_by = {k: v for k, v in report.metrics.items() if k.startswith(("actual_verifier_", "actual_aligner_", "actual_tagger_"))}
                        # Do not publish under a lookup identity that changed during execution.
                        expected = secondary if attempts[-1].stage == "clean_asr_secondary" else primary
                        if identity == tts and verified_by == expected:
                            cache.put(key, artifact.path, clean_audio_sha256=artifact.content_hash,
                                      duration_sec=artifact.duration_sec, sample_rate=artifact.sample_rate,
                                      clean_signal_metrics=signal_metrics, clean_asr_metrics=report.metrics,
                                      **identity, **verified_by)
                write_json(str(path.with_suffix(".provenance.json")), {"content_hash": artifact.content_hash, **identity})
                return artifact, report
        return last_artifact, last_report

    def _augment_and_verify(self, run_ctx: RunContext, sample: SampleSpec, clean: AudioArtifact, attempts: list[StageAttempt],
                            spans: list[SpanAlignment]) -> tuple[AudioArtifact | None, StageReport | None]:
        max_attempts = self.policy.max_attempts_per_stage.get("augment", 1)

        def setup():
            source = read_wav(clean.path)
            noise = read_wav(sample.noise_path) if sample.noise_path else None
            if noise is not None and noise.sample_rate != source.sample_rate:
                noise = resample_linear(noise, source.sample_rate)
            asset_hashes = {
                field: file_hash(path)
                for field, path in (("noise_path", sample.noise_path), ("rir_path", sample.rir_path))
                if path is not None
            }
            input_hashes = (clean.content_hash, *asset_hashes.values())
            sample_dir = Path(tempfile.mkdtemp(prefix=f"{sample.variant_id}-", dir=run_ctx.run_dir / "augmented"))
            return source, noise, asset_hashes, input_hashes, sample_dir

        source, noise, asset_hashes, input_hashes, sample_dir = self._backend_call("augment", attempts, setup)
        last_artifact: AudioArtifact | None = None
        last_report: StageReport | None = None
        for attempt in range(1, max_attempts + 1):
            output = sample_dir / f"attempt-{attempt}.wav"
            def transform():
                augmented, parameters = augment(
                    source, noise, sample.snr_db, sample.rt60_sec, sample.augmentation_seed + attempt - 1,
                    rir_path=sample.rir_path, rir_keep_tail=sample.rir_keep_tail,
                )
                write_wav(str(output), augmented)
                return augmented, parameters, file_hash(str(output))

            try:
                augmented, parameters, digest = self._backend_call("augment", attempts, transform)
            except BackendInfraError:
                raise
            except Exception as error:
                report = StageReport(
                    "augment", "retryable_failure",
                    failure_codes=(f"augmentation_error:{type(error).__name__}",),
                    input_hashes=input_hashes, module_id="augmentation-engine", module_version="v2",
                )
                attempts.append(StageAttempt("augment", attempt, report.status, report))
                last_report = report
                continue
            parameters.update(noise_path=sample.noise_path, noise_id=sample.noise_id, rir_id=sample.rir_id)
            artifact = AudioArtifact(
                sample.sample_id, sample.variant_id, str(output), augmented.sample_rate, augmented.duration_sec,
                digest, clean.content_hash, "augmentation-engine", "v2", attempt,
                "augmentation-engine", "v2", {**parameters, "asset_hashes": asset_hashes},
            )
            signal_report = self._verify_signal("augment", artifact, sample, attempts)
            failures = signal_report.failure_codes
            if sample.snr_db is not None:
                measured = parameters["measured_snr_db"]
                if not isinstance(measured, (int, float)):
                    failures += ("snr_measurement_missing",)
                elif abs(measured - sample.snr_db) > self.policy.expected_snr_tolerance_db:
                    failures += ("snr_out_of_tolerance",)
            metrics = {**signal_report.metrics, "augmentation": artifact.parameters}
            if spans and not failures and signal_report.status == "accepted":
                snrs = self._backend_call("augment", attempts, lambda: measure_local_span_snr_db(clean.path, artifact.path, spans))
                metrics["missing_or_truncated_span_ids"] = [span.span_id for span in spans if snrs.get(span.span_id) is None]
                snrs = {sid: value for sid, value in snrs.items() if value is not None}
                metrics["local_span_snr_db"] = snrs
                if attempt < max_attempts and any(snr < self.policy.min_critical_span_snr_db for snr in snrs.values()):
                    failures += ("local_span_masked",)
            report = replace(
                signal_report,
                stage="augment",
                status="rejected" if failures else signal_report.status,
                input_hashes=input_hashes,
                metrics=metrics,
                failure_codes=failures,
            )
            attempts.append(StageAttempt("augment", attempt, report.status, report, str(output)))
            last_artifact, last_report = artifact, report
            if report.status == "accepted":
                return artifact, report
        return last_artifact, last_report

    def _build_manifest_record(self, run_ctx: RunContext, sample: SampleSpec, text: TextArtifact,
                               clean: AudioArtifact, augmented: AudioArtifact, attempts: list[StageAttempt],
                               acceptance_class: str = "accepted_normal") -> dict[str, Any]:
        final_metrics = next(a.report.metrics for a in reversed(attempts) if a.stage == "final_asr")
        return {
            **{k: v for k, v in clean.parameters.items() if k.startswith("actual_tts_")},
            **{k: v for k, v in final_metrics.items() if k.startswith(("actual_verifier_", "actual_aligner_", "actual_tagger_"))},
            "sample_id": sample.sample_id,
            "sample_variant_id": sample.variant_id,
            "dataset_id": self.policy.dataset_id,
            "variant_id": sample.variant_id,
            "spec_hash": content_hash(sample),
            "run_id": run_ctx.run_id,
            "audio_path": augmented.path,
            "clean_audio_path": clean.path,
            "audio_sha256": augmented.content_hash,
            "clean_audio_sha256": clean.content_hash,
            "acceptance_class": acceptance_class,
            "batch_id": sample.batch_id,
            "split": sample.split,
            "audio": augmented.path,
            "clean_audio": clean.path,
            "duration_sec": augmented.duration_sec,
            "training_transcript": text.training_transcript,
            "text_hash": text.input_hash,
            "clean_audio_hash": clean.content_hash,
            "audio_hash": augmented.content_hash,
            "parent_clean_id": clean.content_hash,
            "speaker_id": sample.speaker_id,
            "condition_profile_id": sample.condition_profile_id,
            "noise_id": sample.noise_id,
            "snr_db": sample.snr_db,
            "rt60_sec": sample.rt60_sec,
            "attempts": [to_dict(attempt) for attempt in attempts],
            "status": acceptance_class,
            "manifest_version": "manifest-v1",
        }

    def _finish(self, run_ctx: RunContext, item: PreparedSample, status: str, acceptance_class: str | None, attempts: list[StageAttempt], clean_audio_path: str | None = None, augmented_audio_path: str | None = None, error: str | None = None, commit_outcome: str | None = None, *, clean_audio_sha256: str | None = None,
                review_record: dict[str, Any] | None = None) -> SampleResult:
        sample = item.sample
        target = item.text or sample.target_phenomenon
        result = SampleResult(sample.sample_id, sample.variant_id, status, acceptance_class, tuple(attempts), clean_audio_path, augmented_audio_path, error, commit_outcome, run_ctx.run_id,
                              clean_audio_sha256=clean_audio_sha256, review_record=review_record,
                              condition_profile_id=sample.condition_profile_id,
                              phenomenon_type=target.phenomenon_type if target else "plain_utterance",
                              critical_spans=[to_dict(span) for span in target.critical_spans] if target else [])
        attempt_path = run_ctx.run_dir / "attempts" / f"{sample.variant_id}.json"
        with attempt_path.open("w", encoding="utf-8") as handle:
            json.dump(to_dict(result), handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
        if status == "infra_failed":
            self._append_jsonl(self.root / "infra_failures.jsonl", to_dict(result))
        elif status in ("quarantined", "commit_conflict"):
            self._append_jsonl(self.quarantine_path, to_dict(result))
        elif status == "review_required":
            self._append_jsonl(self.review_path, to_dict(result))
        return result

    def _append_jsonl(self, path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._sidecar_lock, path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n")
            handle.flush()
