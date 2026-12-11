"""Acoustic tagger adapters. Command wrappers emit one JSON object per WAV."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .aligners import _finite, _JsonCommandBackend
from .models import content_hash


@dataclass(frozen=True)
class AcousticTagReport:
    snr_db: float | None
    rt60_sec: float | None
    c50_db: float | None
    dnsmos_ovrl: float | None
    cluster_id: int | None
    cluster_distance: float | None
    raw_tags: dict[str, Any]
    actual_tagger_adapter: str
    actual_tagger_is_mock: bool
    actual_tagger_digest: str


class AcousticTaggerBackend(Protocol):
    is_mock: bool

    def runtime_metadata(self) -> dict[str, Any]: ...

    def tag(self, audio_path: str) -> AcousticTagReport: ...


def _report(payload: dict[str, Any], metadata: dict[str, Any]) -> AcousticTagReport:
    def optional_number(name: str) -> float | None:
        value = payload.get(name)
        return None if value is None else _finite(value, name)

    raw_tags = payload.get("raw_tags", {})
    if not isinstance(raw_tags, dict):
        raise ValueError("raw_tags must be an object")
    cluster = payload.get("cluster_id")
    if cluster is not None and type(cluster) is not int:
        raise ValueError("cluster_id must be an integer or null")
    # Identity always comes from the executing adapter, never its stdout.
    return AcousticTagReport(
        snr_db=optional_number("snr_db"), rt60_sec=optional_number("rt60_sec"),
        c50_db=optional_number("c50_db"), dnsmos_ovrl=optional_number("dnsmos_ovrl"),
        cluster_id=cluster, cluster_distance=optional_number("cluster_distance"),
        raw_tags=dict(raw_tags), actual_tagger_adapter=metadata["adapter"],
        actual_tagger_is_mock=metadata["is_mock"], actual_tagger_digest=metadata["digest"],
    )


class CommandAcousticTaggerBackend(_JsonCommandBackend):
    stage = "acoustic_tagger"

    def tag(self, audio_path: str) -> AcousticTagReport:
        metadata = self.runtime_metadata()
        return self._run(lambda payload: _report(payload, metadata), audio_path)


class MockAcousticTaggerBackend:
    """Test fixture with optional reports or JSON payloads keyed by WAV path."""
    is_mock = True

    def __init__(self, responses: Mapping[str, AcousticTagReport | dict[str, Any]] | None = None) -> None:
        self.responses = dict(responses or {})

    def runtime_metadata(self) -> dict[str, Any]:
        return {"adapter": type(self).__name__, "is_mock": True, "digest": content_hash("mock-acoustic-tagger-v1")}

    def tag(self, audio_path: str) -> AcousticTagReport:
        response = self.responses.get(audio_path, {})
        metadata = self.runtime_metadata()
        if isinstance(response, AcousticTagReport):
            return replace(response, actual_tagger_adapter=metadata["adapter"], actual_tagger_is_mock=True,
                           actual_tagger_digest=metadata["digest"])
        return _report(response, metadata)
