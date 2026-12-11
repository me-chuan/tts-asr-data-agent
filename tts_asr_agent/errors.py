"""Publish-boundary violations and retryable backend infrastructure failures."""


class MockBackendPublishError(RuntimeError):
    """Production publication requires explicitly non-mock runtime provenance."""


class LedgerIntegrityError(RuntimeError):
    """The commit ledger or its artifacts failed an integrity check."""


class BackendInfraError(RuntimeError):
    code = "backend_infra_error"

    def __init__(self, message: str = "", *, stage: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        if code is not None:
            self.code = code


class ASRTimeoutError(BackendInfraError):
    code = "asr_timeout"


class ASRCommandError(BackendInfraError):
    code = "asr_command_error"


class TTSInfraError(BackendInfraError):
    code = "tts_infra_error"


class SplitLeakageError(ValueError):
    """An identity would cross a dataset split boundary."""
