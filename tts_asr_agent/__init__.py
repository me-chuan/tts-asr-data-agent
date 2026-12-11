"""A deterministic, auditable TTS data generation pipeline."""

from .editors import EditSpec, SpeechEditBackend, CommandSpeechEditBackend, MockSpeechEditBackend
from .cache import (CachedCleanEntry, VerifiedCleanCache, compute_clean_cache_key,
                    compute_speaker_conditioning_cache_key)
from .aligners import (
    WordAlignment,
    SpanAlignment,
    ForcedAlignerBackend,
    CommandForcedAlignerBackend,
    MockForcedAlignerBackend,
    locate_critical_spans,
)
from .acoustic_tagger import (
    AcousticTagReport,
    AcousticTaggerBackend,
    CommandAcousticTaggerBackend,
    MockAcousticTaggerBackend,
)
from .errors import ASRCommandError, ASRTimeoutError, BackendInfraError, LedgerIntegrityError, MockBackendPublishError, TTSInfraError
from .ledger import CommitOutcome, SQLiteCommitLedger
from .models import (
    BatchPlan,
    ConditionProfile,
    CriticalSpanSpec,
    TargetPhenomenonSpec,
    DatasetPolicy,
    SampleSpec,
    SemanticSpec,
)
from .workers import PersistentASRBackend, PersistentTTSBackend, PersistentWorkerPool
from .pipeline import PipelineRunner
from .split_registry import GlobalSplitRegistry, SplitConflict
from .errors import SplitLeakageError

from .controller import AdjudicationOutcome, BatchDeliveryController, CellDeliverySummary, DeliveryReport, EscalationMemo

from .audit import BlindAuditKit, BlindAuditSummary, StratumAuditMetrics
from .exporters import ExportReceipt, Qwen3ASRExporter

from .shadow import ShadowBlindCalibration, ShadowClip, ShadowClipComparison, ShadowComparisonReport, ShadowGateEvaluator

from .diagnostics import (
    ConfusionPattern,
    DiagnosticJoiner,
    DiagnosticSliceSummary,
    DiagnosticSnapshot,
    query_confusion_pairs,
    query_diagnostic_slices,
    query_real_pool_inventory,
    save_diagnostic_snapshot,
    load_diagnostic_snapshot,
    collect_slice_examples,
)

from .experiment import (
    HypothesisSpec,
    RoundRecord,
    GuardrailPolicy,
    GuardrailVerdict,
    PromotionOutcome,
    ExperimentLedger,
    RoundPlanGuardrail,
    DeterministicRuleScheduler,
    BoundedLLMRoundScheduler,
    evaluate_promotion,
    query_experiment_ledger,
)

from .handoffs import (
    HANDOFF_STAGES, HOOK_ACTIONS, HOOK_MODES, HandoffDecision, HandoffPolicy,
    HandoffRejectedError, HandoffReport, ReportWriterHandoffHook, TierHandoffHook, build_handoff_report,
)

from .rsi_bridge import (
    OFFICIAL_SURE_DEV74K_SHA256,
    BatchExportBundle,
    ExperimentOrchestrator,
    OpenASREvalReport,
    OpenASREvalRunner,
    OrchestratedRoundResult,
    Qwen3TrainRunner,
    TrainRunResult,
    assert_eval_manifest_allowed,
    score_openasr_predictions,
)

__all__ = [
    "HANDOFF_STAGES", "HOOK_ACTIONS", "HOOK_MODES", "HandoffDecision", "HandoffPolicy",
    "HandoffRejectedError", "HandoffReport", "ReportWriterHandoffHook", "TierHandoffHook", "build_handoff_report",
    "EditSpec", "SpeechEditBackend", "CommandSpeechEditBackend", "MockSpeechEditBackend",
    "score_openasr_predictions",
    "assert_eval_manifest_allowed",
    "OFFICIAL_SURE_DEV74K_SHA256",
    "TrainRunResult",
    "Qwen3TrainRunner",
    "OrchestratedRoundResult",
    "OpenASREvalRunner",
    "OpenASREvalReport",
    "ExperimentOrchestrator",
    "BatchExportBundle",
    "HypothesisSpec",
    "RoundRecord",
    "GuardrailPolicy",
    "GuardrailVerdict",
    "PromotionOutcome",
    "ExperimentLedger",
    "RoundPlanGuardrail",
    "DeterministicRuleScheduler",
    "BoundedLLMRoundScheduler",
    "evaluate_promotion",
    "query_experiment_ledger",
    "ConfusionPattern",
    "DiagnosticJoiner",
    "DiagnosticSliceSummary",
    "DiagnosticSnapshot",
    "query_confusion_pairs",
    "query_diagnostic_slices",
    "query_real_pool_inventory",
    "save_diagnostic_snapshot",
    "load_diagnostic_snapshot",
    "collect_slice_examples",
    "PersistentASRBackend",
    "PersistentTTSBackend",
    "PersistentWorkerPool",
    "CachedCleanEntry",
    "VerifiedCleanCache",
    "compute_clean_cache_key",
    "compute_speaker_conditioning_cache_key",
    "ShadowClip",
    "ShadowClipComparison",
    "ShadowBlindCalibration",
    "ShadowComparisonReport",
    "ShadowGateEvaluator",
    "WordAlignment",
    "SpanAlignment",
    "ForcedAlignerBackend",
    "CommandForcedAlignerBackend",
    "MockForcedAlignerBackend",
    "locate_critical_spans",
    "AcousticTagReport",
    "AcousticTaggerBackend",
    "CommandAcousticTaggerBackend",
    "MockAcousticTaggerBackend",
    "BlindAuditKit",
    "BlindAuditSummary",
    "StratumAuditMetrics",
    "ExportReceipt",
    "Qwen3ASRExporter",
    "AdjudicationOutcome",
    "BatchDeliveryController",
    "CellDeliverySummary",
    "DeliveryReport",
    "EscalationMemo",
    "GlobalSplitRegistry",
    "SplitConflict",
    "SplitLeakageError",
    "ASRCommandError",
    "ASRTimeoutError",
    "BackendInfraError",
    "LedgerIntegrityError",
    "MockBackendPublishError",
    "TTSInfraError",
    "BatchPlan",
    "CommitOutcome",
    "SQLiteCommitLedger",
    "ConditionProfile",
    "CriticalSpanSpec",
    "TargetPhenomenonSpec",
    "DatasetPolicy",
    "PipelineRunner",
    "SampleSpec",
    "SemanticSpec",
]
