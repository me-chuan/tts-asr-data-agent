"""Transactional source of truth for deliveries; the JSONL manifest is a view."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any
from uuid import uuid4

from .audio import file_hash, fsync_path_and_parents
from .split_registry import GlobalSplitRegistry, committed_identities
from .errors import LedgerIntegrityError, MockBackendPublishError


@dataclass(frozen=True)
class CommitOutcome:
    status: str
    canonical_record: dict[str, Any]
    reason: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class SQLiteCommitLedger:
    def __init__(self, db_path: Path, allow_mock_commit: bool = False,
                 approved_verifier_digests: tuple[str, ...] = ()) -> None:
        self.db_path = Path(db_path)
        self._allow_mock_commit = allow_mock_commit is True
        self.approved_verifier_digests = tuple(approved_verifier_digests)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            # Two initializers racing to switch journal modes can get SQLITE_BUSY
            # even with a busy handler (read-to-write lock upgrade).
            deadline = time.monotonic() + 30
            while True:
                try:
                    mode, = db.execute("PRAGMA journal_mode=WAL").fetchone()
                    if mode != "wal":
                        raise RuntimeError("ledger requires SQLite WAL mode")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            with self._transaction(db):
                GlobalSplitRegistry.initialize_identities(db)
                db.execute("""CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY NOT NULL, dataset_id TEXT NOT NULL, batch_id TEXT NOT NULL,
                    plan_id TEXT NOT NULL, policy_hash TEXT NOT NULL, mode TEXT NOT NULL,
                    run_dir TEXT NOT NULL, created_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS committed_records (
                    dataset_id TEXT NOT NULL, sample_id TEXT NOT NULL, variant_id TEXT NOT NULL,
                    spec_hash TEXT NOT NULL, audio_path TEXT NOT NULL, audio_sha256 TEXT NOT NULL,
                    clean_audio_path TEXT NOT NULL, clean_audio_sha256 TEXT NOT NULL,
                    training_transcript TEXT NOT NULL, acceptance_class TEXT NOT NULL,
                    run_id TEXT NOT NULL REFERENCES runs(run_id), record_json TEXT NOT NULL,
                    committed_at TEXT NOT NULL, UNIQUE(dataset_id, sample_id, variant_id))""")

                db.execute("""CREATE TABLE IF NOT EXISTS quota_slots (
                    dataset_id TEXT NOT NULL, plan_id TEXT NOT NULL, quota_slot_id TEXT NOT NULL,
                    cell_key TEXT NOT NULL, condition_profile_id TEXT NOT NULL, speaker_id TEXT NOT NULL,
                    phenomenon_type TEXT NOT NULL, status TEXT NOT NULL, committed_sample_id TEXT,
                    committed_variant_id TEXT, committed_content_hash TEXT, last_clean_audio_path TEXT,
                    last_clean_audio_sha256 TEXT, attempts_quality INTEGER NOT NULL DEFAULT 0,
                    attempts_infra INTEGER NOT NULL DEFAULT 0, max_attempts_budget INTEGER NOT NULL DEFAULT 3,
                    last_failure_code TEXT, updated_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_id, plan_id, quota_slot_id))""")
                columns = {c[1] for c in db.execute("PRAGMA table_info(quota_slots)")}
                for col in ("clean_source_sample_id", "clean_source_variant_id", "clean_gen_key"):
                    if col not in columns:
                        db.execute(f"ALTER TABLE quota_slots ADD COLUMN {col} TEXT")
                db.execute("""CREATE TABLE IF NOT EXISTS review_queue (
                    review_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, plan_id TEXT NOT NULL,
                    quota_slot_id TEXT, sample_id TEXT NOT NULL, variant_id TEXT NOT NULL, run_id TEXT NOT NULL,
                    stage TEXT NOT NULL, audio_path TEXT NOT NULL, clean_audio_path TEXT NOT NULL,
                    training_transcript TEXT NOT NULL, verifier_transcript TEXT NOT NULL, spec_hash TEXT NOT NULL,
                    record_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, resolved_at TEXT)""")
                db.execute("""CREATE TABLE IF NOT EXISTS adjudications (
                    adjudication_id TEXT PRIMARY KEY, review_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
                    plan_id TEXT NOT NULL, quota_slot_id TEXT, sample_id TEXT NOT NULL, variant_id TEXT NOT NULL,
                    reviewer_type TEXT NOT NULL, blind_transcript TEXT NOT NULL, critical_span_recoverable INTEGER NOT NULL,
                    disposition TEXT NOT NULL, applied_status TEXT NOT NULL, notes TEXT NOT NULL, resolved_at TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS ledger_meta (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
                requested = "test_mock" if self.allow_mock_commit else "production"
                db.execute("INSERT INTO ledger_meta VALUES ('ledger_mode', ?) ON CONFLICT(key) DO NOTHING",
                           (requested,))
                stored, = db.execute("SELECT value FROM ledger_meta WHERE key='ledger_mode'").fetchone()
                if stored != requested:
                    raise MockBackendPublishError(f"cannot open {stored} ledger in {requested} mode")
                if not self.allow_mock_commit:
                    for row, in db.execute("SELECT record_json FROM committed_records"):
                        self._check_provenance(json.loads(row))
                if "input_plan_hash" not in {col[1] for col in db.execute("PRAGMA table_info(runs)")}:
                    db.execute("ALTER TABLE runs ADD COLUMN input_plan_hash TEXT")
                pk = [col[1] for col in db.execute("PRAGMA table_info(clean_artifacts)") if col[5]]
                migrate = pk == ["clean_audio_sha256"]
                if migrate:
                    db.execute("ALTER TABLE clean_artifacts RENAME TO clean_artifacts_legacy")
                db.execute("""CREATE TABLE IF NOT EXISTS clean_artifacts (
                    clean_audio_sha256 TEXT NOT NULL, sample_id TEXT NOT NULL, variant_id TEXT NOT NULL,
                    run_id TEXT NOT NULL, clean_audio_path TEXT NOT NULL, actual_tts_adapter TEXT NOT NULL,
                    actual_tts_is_mock INTEGER NOT NULL, actual_tts_digest TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (clean_audio_sha256, sample_id, variant_id))""")
                if migrate:
                    db.execute("INSERT INTO clean_artifacts SELECT * FROM clean_artifacts_legacy")
                    db.execute("DROP TABLE clean_artifacts_legacy")

                if "clean_gen_key" not in {c[1] for c in db.execute("PRAGMA table_info(clean_artifacts)")}:
                    db.execute("ALTER TABLE clean_artifacts ADD COLUMN clean_gen_key TEXT")
                columns = {c[1] for c in db.execute("PRAGMA table_info(clean_artifacts)")}
                if "axis1_verified" not in columns:
                    db.execute("ALTER TABLE clean_artifacts ADD COLUMN axis1_verified INTEGER")
                for column in ("parent_clean_audio_sha256", "edit_provenance_json", "text_family_id"):
                    if column not in columns:
                        db.execute(f"ALTER TABLE clean_artifacts ADD COLUMN {column} TEXT")
                db.execute("""CREATE TABLE IF NOT EXISTS verified_review_evidence (
                    augmented_audio_sha256 TEXT NOT NULL, sample_id TEXT NOT NULL, variant_id TEXT NOT NULL,
                    run_id TEXT NOT NULL, stage TEXT NOT NULL, clean_audio_sha256 TEXT NOT NULL,
                    actual_verifier_adapter TEXT NOT NULL, actual_verifier_is_mock INTEGER NOT NULL,
                    actual_verifier_digest TEXT NOT NULL, spec_hash TEXT NOT NULL, created_at TEXT NOT NULL,
                    training_transcript TEXT NOT NULL,
                    PRIMARY KEY (augmented_audio_sha256, sample_id, variant_id))""")

                if 'training_transcript' not in {c[1] for c in db.execute('PRAGMA table_info(verified_review_evidence)')}:
                    # Legacy evidence has no authenticated transcript. Never backfill from the queue.
                    db.execute("ALTER TABLE verified_review_evidence ADD COLUMN training_transcript TEXT NOT NULL DEFAULT ''")

    def register_final_review(self, record):
        with closing(self._connect()) as db, self._transaction(db):
            db.execute("""INSERT OR REPLACE INTO verified_review_evidence VALUES
                (:audio_sha256,:sample_id,:variant_id,:run_id,'final_asr',:clean_audio_sha256,
                 :actual_verifier_adapter,:actual_verifier_is_mock,:actual_verifier_digest,:spec_hash,:created_at,:training_transcript)""",
                       {**record, "created_at": _now()})

    @property
    def allow_mock_commit(self) -> bool:
        return self._allow_mock_commit

    def _mock_allowed(self, db: sqlite3.Connection) -> bool:
        mode = db.execute("SELECT value FROM ledger_meta WHERE key='ledger_mode'").fetchone()
        return mode is not None and mode[0] == "test_mock" and self._allow_mock_commit

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, isolation_level=None, timeout=30)
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    @contextmanager
    def _transaction(db):
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def start_run(self, run_id: str, dataset_id: str, batch_id: str, plan_id: str,
                  policy_hash: str, mode: str, run_dir: Path) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            db.execute("""INSERT INTO runs (run_id,dataset_id,batch_id,plan_id,policy_hash,mode,run_dir,created_at,status)
                          VALUES (?,?,?,?,?,?,?,?,'running')""",
                       (run_id, dataset_id, batch_id, plan_id, policy_hash, mode, str(run_dir), _now()))

    def update_run_plan(self, run_id: str, *, plan_id: str, policy_hash: str,
                        input_plan_hash: str | None = None) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            updated = db.execute("UPDATE runs SET plan_id=?, policy_hash=?, input_plan_hash=? WHERE run_id=?",
                                 (plan_id, policy_hash, input_plan_hash, run_id))
            if updated.rowcount != 1:
                raise ValueError(f"unknown run: {run_id}")

    def register_clean_artifact(self, clean_audio_sha256: str, sample_id: str, variant_id: str,
                                run_id: str, clean_audio_path: str, actual_tts_adapter: str,
                                actual_tts_is_mock: bool, actual_tts_digest: str, clean_gen_key: str | None = None, *,
                                parent_clean_audio_sha256: str | None = None, edit_provenance_json: str | None = None,
                                text_family_id: str | None = None, axis1_verified: int = 0) -> None:
        self._check_backend(actual_tts_adapter, actual_tts_digest, actual_tts_is_mock, "tts")
        with closing(self._connect()) as db, self._transaction(db):
            if axis1_verified not in (0, 1):
                raise ValueError("invalid axis1_verified flag")
            inserted = db.execute("""INSERT INTO clean_artifacts
                (clean_audio_sha256, sample_id, variant_id, run_id, clean_audio_path, actual_tts_adapter,
                 actual_tts_is_mock, actual_tts_digest, created_at, clean_gen_key, parent_clean_audio_sha256, edit_provenance_json,
                  text_family_id, axis1_verified)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(clean_audio_sha256, sample_id, variant_id) DO NOTHING""",
                       (clean_audio_sha256, sample_id, variant_id, run_id, str(clean_audio_path),
                        actual_tts_adapter, actual_tts_is_mock, actual_tts_digest, _now(), clean_gen_key,
                        parent_clean_audio_sha256, edit_provenance_json, text_family_id, axis1_verified))
            if not inserted.rowcount:
                key = clean_audio_sha256, sample_id, variant_id
                existing = db.execute("""SELECT clean_gen_key,parent_clean_audio_sha256,edit_provenance_json,text_family_id,
                    actual_tts_adapter,actual_tts_digest,actual_tts_is_mock
                    FROM clean_artifacts WHERE clean_audio_sha256=? AND sample_id=? AND variant_id=?""", key).fetchone()
                if existing != (clean_gen_key, parent_clean_audio_sha256, edit_provenance_json, text_family_id,
                                actual_tts_adapter, actual_tts_digest, actual_tts_is_mock):
                    raise LedgerIntegrityError('conflicting clean artifact lineage')
                if axis1_verified:
                    db.execute("""UPDATE clean_artifacts SET axis1_verified=1
                        WHERE clean_audio_sha256=? AND sample_id=? AND variant_id=?""", key)

    def mark_clean_artifact_verified(self, clean_audio_sha256: str, *, sample_id: str, variant_id: str) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            updated = db.execute("""UPDATE clean_artifacts SET axis1_verified=1
                WHERE clean_audio_sha256=? AND sample_id=? AND variant_id=?""", (clean_audio_sha256, sample_id, variant_id))
            if not updated.rowcount:
                raise LedgerIntegrityError('cannot verify unknown clean artifact')

    def authenticate_clean_artifact(self, clean_audio_sha256: str, *, sample_id: str, variant_id: str,
                                    text_family_id: str | None = None, require_verified: bool = True) -> dict[str, Any] | None:
        if not all(isinstance(k, str) and k.strip() for k in (clean_audio_sha256, sample_id, variant_id)):
            raise ValueError('complete clean artifact identity required')
        row = self.get_clean_artifact(clean_audio_sha256, sample_id=sample_id, variant_id=variant_id)
        if row and ((row['text_family_id'] != text_family_id)
                    or (require_verified and row['axis1_verified'] != 1)):
            return None
        return row

    def derive_clean_artifact_binding(self, clean_audio_sha256: str, *, source_sample_id: str,
                                      source_variant_id: str, target_sample_id: str, target_variant_id: str,
                                      run_id: str) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            def producer(sample_id, variant_id):
                return db.execute("""SELECT clean_audio_path, actual_tts_adapter, actual_tts_is_mock,
                    actual_tts_digest, clean_gen_key, parent_clean_audio_sha256, edit_provenance_json, text_family_id, axis1_verified FROM clean_artifacts WHERE clean_audio_sha256=? AND sample_id=?
                    AND variant_id=?""", (clean_audio_sha256, sample_id, variant_id)).fetchone()

            source = producer(source_sample_id, source_variant_id)
            if source is None:
                raise MockBackendPublishError("unregistered clean parent")
            existing = producer(target_sample_id, target_variant_id)
            if existing is not None:
                if existing[1:] != source[1:]:
                    raise MockBackendPublishError("conflicting clean producer")
                return
            db.execute("""INSERT INTO clean_artifacts (clean_audio_sha256,sample_id,variant_id,run_id,
                       clean_audio_path,actual_tts_adapter,actual_tts_is_mock,actual_tts_digest,created_at,
                       clean_gen_key,parent_clean_audio_sha256,edit_provenance_json,text_family_id,axis1_verified) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (clean_audio_sha256, target_sample_id, target_variant_id, run_id, *source[:4], _now(), *source[4:]))

    def get_clean_artifact(self, clean_audio_sha256: str, *, sample_id: str | None = None,
                           variant_id: str | None = None) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            query = "SELECT * FROM clean_artifacts WHERE clean_audio_sha256=?"
            params = [clean_audio_sha256]
            if sample_id is not None:
                query += " AND sample_id=?"
                params.append(sample_id)
            if variant_id is not None:
                query += " AND variant_id=?"
                params.append(variant_id)
            row = db.execute(query, params).fetchone()
            if row is None:
                return None
            return {**row, "actual_tts_is_mock": bool(row["actual_tts_is_mock"])}

    def finish_run(self, run_id: str, status: str) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            db.execute("UPDATE runs SET finished_at=?, status=? WHERE run_id=?", (_now(), status, run_id))

    @staticmethod
    def _check_backend(adapter: Any, digest: Any, is_mock: Any, backend: str) -> None:
        if (not isinstance(adapter, str) or not adapter.strip() or not isinstance(digest, str)
                or not digest.strip() or not isinstance(is_mock, bool)):
            raise MockBackendPublishError(f"incomplete {backend} backend provenance")

    def _check_provenance(self, record: dict, approved_verifier_digests: tuple[str, ...] = (), *,
                          mock_allowed: bool = False) -> None:
        if not isinstance(record, dict):
            raise MockBackendPublishError("backend provenance requires a record object")
        for backend in ("tts", "verifier"):
            self._check_backend(record.get(f"actual_{backend}_adapter"), record.get(f"actual_{backend}_digest"),
                                record.get(f"actual_{backend}_is_mock"), backend)
        if mock_allowed:
            return
        if record["actual_tts_is_mock"] or record["actual_verifier_is_mock"]:
            raise MockBackendPublishError("cannot publish mock backend record")
        for allowlist in (self.approved_verifier_digests, approved_verifier_digests):
            if allowlist and record["actual_verifier_digest"] not in allowlist:
                raise MockBackendPublishError("verifier digest is not approved")

    @staticmethod
    def _check_files(record: dict) -> None:
        for prefix in ("audio", "clean_audio"):
            path = record[f"{prefix}_path"]
            try:
                digest = file_hash(path)
            except OSError as exc:
                raise LedgerIntegrityError(f"cannot read {prefix}: {path}") from exc
            if digest != record[f"{prefix}_sha256"]:
                raise LedgerIntegrityError(f"{prefix} SHA-256 mismatch: {path}")

    def _verify_delivery(self, db, record, approved_verifier_digests) -> bool:
        mock_allowed = self._mock_allowed(db)
        self._check_provenance(record, approved_verifier_digests, mock_allowed=mock_allowed)
        self._check_files(record)
        for field in ("audio_path", "clean_audio_path"):
            try:
                fsync_path_and_parents(Path(record[field]), self.db_path.parent)
            except OSError as exc:
                raise LedgerIntegrityError(f"cannot persist {field}: {record[field]}") from exc
        return mock_allowed

    def commit_variant(self, record: dict[str, Any], approved_verifier_digests: tuple[str, ...] = (),
                       quota_slot_key: tuple[str, str] | None = None) -> CommitOutcome:
        with closing(self._connect()) as db, self._transaction(db):
            mock_allowed = self._verify_delivery(db, record, approved_verifier_digests)
            key = (record["dataset_id"], record["sample_id"], record["variant_id"])
            if quota_slot_key is not None:
                slot_key = (key[0], *quota_slot_key)
                slot = db.execute("""SELECT status, committed_sample_id, committed_variant_id FROM quota_slots
                    WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?""", slot_key).fetchone()
                if slot is None:
                    raise ValueError(f"unknown quota slot: {slot_key}")
                if slot[0] == 'committed':
                    winner, = db.execute("""SELECT record_json FROM committed_records WHERE
                        dataset_id=? AND sample_id=? AND variant_id=?""", (key[0], *slot[1:])).fetchone()
                    return CommitOutcome("SLOT_ALREADY_FILLED", json.loads(winner), "quota slot already committed")
            row = db.execute("""SELECT record_json FROM committed_records
                                WHERE dataset_id=? AND sample_id=? AND variant_id=?""", key).fetchone()
            if row:
                canonical = json.loads(row[0])
                # Compare delivery data, representing storage locations by their verified hashes.
                volatile = {"run_id", "audio", "clean_audio", "attempts", "committed_at", "clean_provenance_path"}
                def payload(row):
                    return {k: row[k[:-5] + "_sha256"] if k in ("audio_path", "clean_audio_path") else v
                            for k, v in row.items() if k not in volatile}

                incoming, stored = payload(record), payload(canonical)
                differences = sorted(k for k in incoming.keys() | stored.keys()
                                     if k not in incoming or k not in stored or
                                     json.dumps(incoming[k], sort_keys=True) != json.dumps(stored[k], sort_keys=True))
                if differences:
                    return CommitOutcome("CONFLICT", canonical, "different " + ", ".join(differences))
                self._check_provenance(canonical, approved_verifier_digests, mock_allowed=mock_allowed)
                self._check_files(canonical)
                outcome = CommitOutcome("ALREADY_IDENTICAL", canonical)
            else:
                self._insert_record(db, record)
                outcome = CommitOutcome("INSERTED", record)
            if quota_slot_key is not None:
                db.execute("""UPDATE quota_slots SET status='committed', committed_sample_id=?, committed_variant_id=?,
                    committed_content_hash=?, attempts_quality=attempts_quality+1, last_failure_code=NULL, updated_at=?
                    WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?""",
                           (*key[1:], record['audio_sha256'], _now(), *slot_key))
            return outcome

    @staticmethod
    def _insert_record(db, record):
        db.execute("""INSERT INTO committed_records
            (dataset_id,sample_id,variant_id,spec_hash,audio_path,audio_sha256,clean_audio_path,
             clean_audio_sha256,training_transcript,acceptance_class,run_id,record_json,committed_at)
            VALUES (:dataset_id,:sample_id,:variant_id,:spec_hash,:audio_path,:audio_sha256,:clean_audio_path,
             :clean_audio_sha256,:training_transcript,:acceptance_class,:run_id,:record_json,:committed_at)""",
                   {**record, "record_json": json.dumps(record, sort_keys=True), "committed_at": _now()})

    def count(self, dataset_id: str | None = None) -> int:
        with closing(self._connect()) as db:
            if dataset_id is None:
                return db.execute("SELECT count(*) FROM committed_records").fetchone()[0]
            return db.execute("SELECT count(*) FROM committed_records WHERE dataset_id=?", (dataset_id,)).fetchone()[0]

    def export_manifest(self, manifest_path: Path, approved_verifier_digests: tuple[str, ...] = ()) -> int:
        # A read transaction alone would allow a slow exporter to replace a
        # newer projection. Hold the SQLite writer lock through the rename.
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, self._transaction(db):
            mock_allowed = self._mock_allowed(db)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest_path.parent,
                                                 delete=False) as handle:
                    tmp = Path(handle.name)
                    count = 0
                    for row, in db.execute("""SELECT record_json FROM committed_records
                            ORDER BY committed_at, dataset_id, sample_id, variant_id"""):
                        record = json.loads(row)
                        self._check_provenance(record, approved_verifier_digests, mock_allowed=mock_allowed)
                        self._check_files(record)
                        handle.write(row + "\n")
                        count += 1
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, manifest_path)
                fsync_path_and_parents(manifest_path, self.db_path.parent)
                return count
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    def init_quota_slots(self, slots: list[dict[str, Any]]) -> int:
        with closing(self._connect()) as db, self._transaction(db):
            count = 0
            for slot in slots:
                values = {"status": "open", "max_attempts_budget": 3, **slot, "updated_at": _now()}
                inserted = db.execute("""INSERT OR IGNORE INTO quota_slots
                    (dataset_id,plan_id,quota_slot_id,cell_key,condition_profile_id,speaker_id,
                     phenomenon_type,status,max_attempts_budget,updated_at) VALUES
                    (:dataset_id,:plan_id,:quota_slot_id,:cell_key,:condition_profile_id,:speaker_id,
                     :phenomenon_type,:status,:max_attempts_budget,:updated_at)""", values)
                count += inserted.rowcount
            return count

    def _list_rows(self, query, dataset_id, plan_id, order):
        params = [dataset_id]
        if plan_id is not None:
            query += " AND plan_id=?"
            params.append(plan_id)
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(query + " ORDER BY " + order, params)]

    def list_quota_slots(self, dataset_id: str, plan_id: str) -> list[dict[str, Any]]:
        return self._list_rows("SELECT * FROM quota_slots WHERE dataset_id=?", dataset_id, plan_id, "quota_slot_id")

    def list_pending_reviews(self, dataset_id: str, plan_id: str | None = None) -> list[dict[str, Any]]:
        return self._list_rows("SELECT * FROM review_queue WHERE dataset_id=? AND status='pending'",
                               dataset_id, plan_id, "created_at, review_id")

    def list_adjudications(self, dataset_id: str, plan_id: str | None = None) -> list[dict[str, Any]]:
        return self._list_rows("SELECT * FROM adjudications WHERE dataset_id=?", dataset_id, plan_id,
                               "resolved_at, adjudication_id")

    def record_slot_outcome(self, dataset_id: str, plan_id: str, quota_slot_id: str | None, status: str, *,
                            attempts_quality: int = 0, attempts_infra: int = 0, committed_sample_id: str | None = None,
                            committed_variant_id: str | None = None, committed_content_hash: str | None = None,
                            last_clean_audio_path: str | None = None, last_clean_audio_sha256: str | None = None,
                            clean_source_sample_id: str | None = None, clean_source_variant_id: str | None = None,
                            clean_gen_key: str | None = None, last_failure_code: str | None = None, review_entry: dict[str, Any] | None = None) -> None:
        """Add attempt deltas and optionally enqueue a review in the same transaction."""
        if min(attempts_quality, attempts_infra) < 0:
            raise ValueError("attempt deltas cannot be negative")
        if (last_clean_audio_path is None) != (last_clean_audio_sha256 is None):
            raise ValueError("clean artifact requires both path and digest")
        with closing(self._connect()) as db, self._transaction(db):
            key = dataset_id, plan_id, quota_slot_id
            if quota_slot_id is not None:
                updated = db.execute("""UPDATE quota_slots SET status=?, attempts_quality=attempts_quality+?,
                    attempts_infra=attempts_infra+?, committed_sample_id=?, committed_variant_id=?,
                    committed_content_hash=?, last_clean_audio_path=coalesce(?,last_clean_audio_path),
                    last_clean_audio_sha256=coalesce(?,last_clean_audio_sha256), clean_source_sample_id=coalesce(?,clean_source_sample_id),
                    clean_source_variant_id=coalesce(?,clean_source_variant_id),
                     clean_gen_key=CASE WHEN ? IS NULL THEN clean_gen_key ELSE ? END, last_failure_code=?, updated_at=?
                    WHERE dataset_id=? AND plan_id=? AND quota_slot_id=? AND status!='committed'""",
                    (status, attempts_quality, attempts_infra, committed_sample_id, committed_variant_id,
                     committed_content_hash, last_clean_audio_path, last_clean_audio_sha256, clean_source_sample_id, clean_source_variant_id,
                      last_clean_audio_path, clean_gen_key, last_failure_code,
                     _now(), *key))
                if updated.rowcount != 1:
                    if not db.execute("SELECT 1 FROM quota_slots WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?",
                                      key).fetchone():
                        raise ValueError(f"unknown quota slot: {key}")
                    # Another writer filled the slot during this attempt. Never reopen it.
            if review_entry is not None:
                entry = {**review_entry, "dataset_id": dataset_id, "plan_id": plan_id, "quota_slot_id": quota_slot_id,
                         "created_at": _now()}
                if isinstance(entry["record_json"], dict):
                    entry["record_json"] = json.dumps(entry["record_json"], sort_keys=True)
                db.execute("""INSERT INTO review_queue (review_id,dataset_id,plan_id,quota_slot_id,sample_id,
                    variant_id,run_id,stage,audio_path,clean_audio_path,training_transcript,verifier_transcript,
                    spec_hash,record_json,status,created_at) VALUES (:review_id,:dataset_id,:plan_id,:quota_slot_id,
                    :sample_id,:variant_id,:run_id,:stage,:audio_path,:clean_audio_path,:training_transcript,
                    :verifier_transcript,:spec_hash,:record_json,'pending',:created_at)""", entry)

    def mark_slots_status(self, dataset_id: str, plan_id: str, quota_slot_ids: list[str], status: str,
                          failure_code: str | None = None) -> None:
        with closing(self._connect()) as db, self._transaction(db):
            db.executemany("""UPDATE quota_slots SET status=?,last_failure_code=coalesce(?, last_failure_code),updated_at=?
                WHERE dataset_id=? AND plan_id=? AND quota_slot_id=? AND status!='committed'""",
                ((status, failure_code, _now(), dataset_id, plan_id, slot) for slot in quota_slot_ids))

    def apply_adjudication(self, review_id: str, *, reviewer_type: str, blind_transcript: str,
                           critical_span_recoverable: bool, disposition: str, notes: str = "",
                           split_registry_path: Path | None = None, manifest_path: Path | None = None,
                           approved_verifier_digests: tuple[str, ...] = ()) -> dict[str, Any]:
        if disposition not in ("accepted_hard", "regen_aug", "rejected", "quarantined"):
            raise ValueError(f"unknown disposition: {disposition}")
        if disposition == 'accepted_hard' and (critical_span_recoverable is not True or
                not isinstance(blind_transcript, str) or not blind_transcript.strip()):
            raise ValueError('accepted_hard requires recoverable critical span and nonblank blind transcript')
        if split_registry_path is not None and Path(split_registry_path).resolve() != self.db_path.resolve():
            raise ValueError("Atomic adjudication requires split_registry co-located in the ledger SQLite database")
        with closing(self._connect()) as db:
            with self._transaction(db):
                db.row_factory = sqlite3.Row
                review = db.execute("SELECT * FROM review_queue WHERE review_id=? AND status='pending'",
                                    (review_id,)).fetchone()
                if review is None:
                    raise ValueError(f"unknown or resolved review: {review_id}")
                key = review['dataset_id'], review['plan_id'], review['quota_slot_id']
                slot = db.execute("SELECT * FROM quota_slots WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?",
                                  key).fetchone()
                if slot is None and key[2] is not None:
                    raise ValueError(f"unknown quota slot: {key}")
                filled = slot is not None and slot['status'] == 'committed'
                applied = disposition
                if disposition == 'accepted_hard':
                    applied = 'surplus_verified' if filled else 'committed_hard'
                elif disposition == 'regen_aug':
                    applied = 'regen_scheduled'
                evidence = {k: review[k] for k in ('review_id', 'dataset_id', 'plan_id', 'quota_slot_id',
                                                    'sample_id', 'variant_id')}
                evidence.update(adjudication_id=uuid4().hex, reviewer_type=reviewer_type, blind_transcript=blind_transcript,
                                critical_span_recoverable=critical_span_recoverable, disposition=disposition,
                                applied_status=applied, notes=notes, resolved_at=_now())
                if disposition == 'accepted_hard':
                    record = json.loads(review['record_json'])
                    if review['stage'] != 'final_asr' or not record:
                        raise ValueError('accepted_hard requires final_asr evidence')
                    for field in ('dataset_id', 'sample_id', 'variant_id', 'run_id', 'spec_hash',
                                  'audio_path', 'clean_audio_path', 'training_transcript'):
                        if record.get(field) != review[field]:
                            raise ValueError(f"review payload mismatch: {field}")
                    if not self._verify_delivery(db, record, approved_verifier_digests):
                        clean = db.execute("""SELECT 1 FROM clean_artifacts WHERE clean_audio_sha256=:clean_audio_sha256
                            AND sample_id=:sample_id AND variant_id=:variant_id AND actual_tts_is_mock=0
                            AND actual_tts_adapter=:actual_tts_adapter AND actual_tts_digest=:actual_tts_digest""", record)
                        if not clean.fetchone():
                            raise MockBackendPublishError("missing trusted clean producer evidence")
                        verified = db.execute("""SELECT 1 FROM verified_review_evidence WHERE augmented_audio_sha256=:audio_sha256
                            AND sample_id=:sample_id AND variant_id=:variant_id AND stage='final_asr' AND run_id=:run_id
                            AND actual_verifier_is_mock=0 AND actual_verifier_adapter=:actual_verifier_adapter
                            AND actual_verifier_digest=:actual_verifier_digest AND clean_audio_sha256=:clean_audio_sha256
                            AND spec_hash=:spec_hash AND training_transcript=:training_transcript
                            AND training_transcript != ''""", record)
                        if not verified.fetchone():
                            raise MockBackendPublishError("missing trusted final_asr evidence")
                    if not filled:
                        ids = committed_identities(record, self.db_path.parent)
                        GlobalSplitRegistry.claim_in_transaction(db, ids, record['split'], review_id)
                        record.update(acceptance_class='accepted_hard', status='accepted_hard', adjudication=evidence)
                        self._insert_record(db, record)
                        db.execute("""UPDATE quota_slots SET status='committed', committed_sample_id=?,
                            committed_variant_id=?, committed_content_hash=?, updated_at=?, last_failure_code=NULL
                            WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?""",
                            (record['sample_id'], record['variant_id'], record['audio_sha256'], evidence['resolved_at'], *key))
                elif slot is not None and not filled:
                    status = ('open' if disposition == 'regen_aug' or slot['attempts_quality'] < slot['max_attempts_budget']
                              else 'deficit_unmet')
                    db.execute("""UPDATE quota_slots SET status=?,last_failure_code=?,updated_at=?
                        WHERE dataset_id=? AND plan_id=? AND quota_slot_id=?""", (status, disposition, evidence['resolved_at'], *key))
                db.execute("""INSERT INTO adjudications (adjudication_id,review_id,dataset_id,plan_id,quota_slot_id,
                    sample_id,variant_id,reviewer_type,blind_transcript,critical_span_recoverable,disposition,
                    applied_status,notes,resolved_at) VALUES (:adjudication_id,:review_id,:dataset_id,:plan_id,
                    :quota_slot_id,:sample_id,:variant_id,:reviewer_type,:blind_transcript,:critical_span_recoverable,
                    :disposition,:applied_status,:notes,:resolved_at)""", evidence)
                db.execute("UPDATE review_queue SET status='resolved',resolved_at=? WHERE review_id=?",
                           (evidence['resolved_at'], review_id))
        # SQLite is authoritative; export via the same locked atomic rename as normal commits.
        if applied == 'committed_hard':
            self.export_manifest(manifest_path or self.db_path.with_name('manifest.jsonl'), approved_verifier_digests)
        return evidence
