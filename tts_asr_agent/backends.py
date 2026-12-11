"""Backend contracts and deterministic reference implementations.

Replace ``MockTTSBackend`` and ``MockASRBackend`` with adapters around a
deployed TTS service and an independent ASR service. The pipeline only relies
on the methods defined here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import errno
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Protocol
from uuid import uuid4

from .audio import AudioData, file_hash, write_wav
from .errors import ASRCommandError, ASRTimeoutError, TTSInfraError
from .models import SampleSpec, TextArtifact, content_hash


class TTSBackend(Protocol):
    backend_id: str
    backend_revision: str
    is_mock: bool

    def runtime_metadata(self) -> dict[str, Any]:
        ...

    def synthesize(self, text: TextArtifact, sample: SampleSpec, output_path: str, seed: int) -> dict[str, object]:
        ...


class ASRBackend(Protocol):
    backend_id: str
    backend_revision: str
    is_mock: bool

    def runtime_metadata(self) -> dict[str, Any]:
        ...

    def transcribe(self, audio_path: str, *, language: str = "en") -> str:
        ...


def actual_identity(backend: TTSBackend | ASRBackend, role: str, metadata: dict | None = None) -> dict[str, Any]:
    """Snapshot executed identity, including legacy custom adapters (mock unless attested)."""
    if metadata is None:
        metadata = getattr(backend, "runtime_metadata", dict)()
    adapter = metadata.get("adapter", type(backend).__name__)
    digest = metadata.get("digest") or content_hash([adapter, backend.backend_id, backend.backend_revision])
    if isinstance(backend, MockASRBackend) and backend._script_digest is not None:
        # A fresh scripted verifier must replay identically in the ledger. Its
        # instance-specific cache identity is deliberately not its provenance.
        digest = content_hash([backend._script_digest, backend.default_transcript])
    return {
        f"actual_{role}_adapter": adapter,
        f"actual_{role}_is_mock": getattr(backend, "is_mock", True) is not False or metadata.get("is_mock", False) is not False,
        f"actual_{role}_digest": digest,
    }


class MockTTSBackend:
    is_mock = True
    backend_id = "mock-tts"
    backend_revision = "v1"

    def runtime_metadata(self) -> dict[str, Any]:
        return {"adapter": type(self).__name__, "is_mock": self.is_mock,
                "digest": content_hash(["mock-tts-v1", self.sample_rate]), "cacheable": True, "sample_rate": self.sample_rate}

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def synthesize(self, text: TextArtifact, sample: SampleSpec, output_path: str, seed: int) -> dict[str, object]:
        words = text.tts_input.split()
        speed = sample.speaking_rate or 1.0
        samples: list[float] = []
        for word_index, word in enumerate(words):
            duration = max(0.055, min(0.45, 0.095 + len(word) * 0.018)) / speed
            count = max(1, int(duration * self.sample_rate))
            digest = hashlib.sha256(f"{seed}:{word_index}:{word}".encode("utf-8")).digest()
            frequency = 150.0 + digest[0] * 1.8
            for index in range(count):
                envelope = min(1.0, index / max(1, int(self.sample_rate * 0.012)), (count - index) / max(1, int(self.sample_rate * 0.018)))
                samples.append(0.17 * envelope * math.sin(2.0 * math.pi * frequency * index / self.sample_rate))
            samples.extend([0.0] * max(1, int(self.sample_rate * 0.025 / speed)))
        if not samples:
            raise ValueError("cannot synthesize empty text")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        write_wav(output_path, AudioData(self.sample_rate, tuple(samples)))
        return {"seed": seed, "word_count": len(words), "sample_rate": self.sample_rate, "backend": self.backend_id}


class MockASRBackend:
    is_mock = True
    backend_id = "mock-asr"
    backend_revision = "v1"

    def __init__(self, default_transcript: str = "", responses: Sequence[str] | Mapping[str, str] |
                 Callable[[str], str] | None = None) -> None:
        if not isinstance(default_transcript, str):
            raise ValueError("default_transcript must be a string")
        self.default_transcript = default_transcript
        self._callback = responses if callable(responses) else None
        self._script_digest = None
        self._sequence = None
        self._mapping = None
        if responses is not None and self._callback is None:
            if isinstance(responses, Mapping) and all(isinstance(k, str) and isinstance(v, str)
                                                      for k, v in responses.items()):
                self._mapping = dict(responses)
            elif isinstance(responses, Sequence) and not isinstance(responses, (str, bytes)) and all(
                    isinstance(r, str) for r in responses):
                script = tuple(responses)
                self._script_digest = content_hash(["mock-asr-script-v1", script])
                self._sequence = iter(script)
            else:
                raise ValueError("responses must contain string transcripts")
        self._dynamic_digest = (content_hash(["mock-asr-v1", uuid4().hex])
                                if self._callback is not None or self._sequence is not None else None)

    def runtime_metadata(self) -> dict[str, Any]:
        digest = self._dynamic_digest or content_hash(["mock-asr-v1", self.default_transcript,
            sorted(self._mapping.items()) if self._mapping is not None else None])
        return {"adapter": type(self).__name__, "is_mock": self.is_mock, "digest": digest,
                "cacheable": self._dynamic_digest is None}

    def transcribe(self, audio_path: str, *, language: str = "en") -> str:
        if self._callback is not None:
            return self._callback(audio_path)
        if self._sequence is not None:
            return next(self._sequence, self.default_transcript)
        if self._mapping is not None:
            return self._mapping.get(audio_path, self.default_transcript)
        return self.default_transcript


def _is_inline_command(command: list[str]) -> bool:
    while command and Path(command[0]).name == "env":
        command = command[1:]
        while command:
            option, *rest = command
            if option == "--":
                command = rest
                break
            if option == "--ignore-environment" or option.startswith(("--unset=", "--chdir=")):
                command = rest
                continue
            if option in {"--unset", "--chdir"}:
                command = rest[1:]
                continue
            if option.startswith("--split-string="):
                split_string = option.partition("=")[2]
            elif option.startswith("-"):
                # A value-taking flag consumes the rest of its bundle or the next token.
                flags = option[1:].lstrip("i0v")
                if not flags and option != "-":
                    command = rest
                    continue
                if not flags or flags[0] not in "uCS":
                    return True
                value = flags[1:]
                if not value:
                    if not rest:
                        return True
                    value, *rest = rest
                if flags[0] != "S":
                    command = rest
                    continue
                split_string = value
            else:
                break
            # GNU env -S supports expansions, escapes and comments unlike shlex.
            # Restrict splitting to simple quoted tokens we can classify reliably.
            if any(char in split_string for char in ("$", "\\", "#", "\v", "\f")):
                return True
            try:
                command = shlex.split(split_string) + rest
            except ValueError:
                return True
        # env recognizes a lone '-' even after '--', and assignment names
        # need not be shell identifiers.
        if command and command[0] == "-":
            return True
        while command and "=" in command[0]:
            command = command[1:]
    if not command:
        return True
    executable = Path(command[0]).name
    if executable in {"echo", "printf"}:
        return True
    python = bool(re.fullmatch(r"(python|pypy)(\d+(\.\d+)*)?", executable))
    if not python and not re.fullmatch(r"sh|dash|ash|bash\d*|zsh\d*|ksh\d*|mksh|pdksh|csh|tcsh|fish", executable):
        return False
    args = iter(command[1:])
    for arg in args:
        if arg in ({"-W", "-X"} if python else {"-o", "+o", "-O", "--rcfile", "--init-file"}):
            next(args, None)
        elif not arg.startswith("-") or arg in {"-", "--", "-m"}:
            break  # Later arguments belong to the script or module.
        elif python and arg.startswith(("-W", "-X")):
            continue
        elif not arg.startswith("--") and "c" in arg[1:]:
            return True
    return False


class CommandASRBackend:
    """Adapter hook for a command that writes one transcript to stdout.

    The command receives the audio path as its final argument. It is kept
    deliberately small so deployments can wrap Whisper, Paraformer, or an
    internal service without changing the workflow.
    """

    @property
    def is_mock(self) -> bool:
        return _is_inline_command(self.command)

    backend_id = "command-asr"
    backend_revision = "v1"

    def __init__(self, command: list[str], timeout_sec: float = 120.0,
                 env: Mapping[str, str] | None = None) -> None:
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError("ASR command must be a nonempty list of tokens")
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)) or not 0 < timeout_sec < math.inf:
            raise ValueError("ASR timeout_sec must be finite and positive")
        if env is not None and (not isinstance(env, Mapping) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in env.items())):
            raise ValueError("ASR env must map strings to strings")
        self.timeout_sec = timeout_sec
        self.env = dict(env or {})
        self.command = [str(Path(command[0]).expanduser()) if command[0].startswith("~") else command[0], *command[1:]]

    def runtime_metadata(self) -> dict[str, Any]:
        files = {}
        for index, token in enumerate(self.command):
            path = Path((shutil.which(token) or token) if index == 0 else token)
            try:
                if path.is_file():
                    files[str(index)] = file_hash(str(path))
            except OSError as error:
                # Inline scripts and other non-path arguments can exceed NAME_MAX.
                if error.errno != errno.ENAMETOOLONG:
                    raise
        return {"adapter": type(self).__name__, "is_mock": self.is_mock,
                "digest": content_hash([self.command, files, sorted(self.env.items())]),
                "file_digests": files, "env": dict(sorted(self.env.items())),
                "timeout_sec": self.timeout_sec}

    def transcribe(self, audio_path: str, *, language: str = "en") -> str:
        try:
            result = subprocess.run([*self.command, audio_path], check=True, stdout=subprocess.PIPE,
                                    text=True, timeout=self.timeout_sec,
                                    env={**os.environ, **self.env} if self.env else None)
        except subprocess.TimeoutExpired as error:
            raise ASRTimeoutError(f"ASR exceeded {self.timeout_sec}s") from error
        except subprocess.CalledProcessError as error:
            raise ASRCommandError(f"ASR exited with status {error.returncode}") from error
        except (OSError, UnicodeError) as error:
            raise ASRCommandError(f"ASR command failed: {error}") from error
        return result.stdout.strip()


class DotsTTSBackend:
    """Invoke the local dots.tts synthesis CLI with a pinned checkpoint."""

    is_mock = False
    backend_id = "dots-tts"

    def __init__(
        self,
        repo_path: str,
        revision: str,
        checkpoint: str = "models/dots.tts-base",
        max_generate_length: int = 500,
        num_steps: int | None = None,
        timeout_sec: float = 600,
    ) -> None:
        self.repo = Path(repo_path).resolve()
        self.launcher = self.repo / "run.sh"
        self.checkpoint = (self.repo / checkpoint).resolve()
        if not self.launcher.is_file():
            raise ValueError(f"dots_tts_launcher_missing: {self.launcher}")
        if not (self.checkpoint / "config.json").is_file() or not (
            (self.checkpoint / "model.safetensors").is_file()
            or (self.checkpoint / "model.safetensors.index.json").is_file()
        ):
            raise ValueError(f"dots_tts_checkpoint_missing: {self.checkpoint}")
        if not revision.strip() or type(max_generate_length) is not int or max_generate_length < 1:
            raise ValueError("dots_tts_revision_or_max_generate_length_invalid")
        if num_steps is not None and (type(num_steps) is not int or num_steps < 1):
            raise ValueError("dots_tts_num_steps_invalid")
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)) or not 0 < timeout_sec < math.inf:
            raise ValueError("dots_tts_timeout_invalid")
        self.backend_revision = revision
        self.max_generate_length = max_generate_length
        self.num_steps = num_steps
        self.timeout_sec = timeout_sec

    def runtime_metadata(self) -> dict[str, Any]:
        # Stat weights rather than reading their (potentially multi-GB) contents.
        manifest = []
        for path in sorted(self.checkpoint.rglob("*")):
            if path.is_file():
                stat = path.stat()
                manifest.append((str(path.relative_to(self.checkpoint)), stat.st_size, stat.st_mtime_ns))
        identity = {"repo_path": str(self.repo), "revision": self.backend_revision,
                    "checkpoint": str(self.checkpoint), "manifest_digest": content_hash(manifest),
                    "config_digest": file_hash(str(self.checkpoint / "config.json")),
                    "launcher_digest": file_hash(str(self.launcher)),
                    "max_generate_length": self.max_generate_length, "num_steps": self.num_steps}
        return {"adapter": type(self).__name__, "is_mock": self.is_mock, "digest": content_hash(identity), **identity}

    def synthesize(self, text: TextArtifact, sample: SampleSpec, output_path: str, seed: int) -> dict[str, object]:
        seed %= 2**32
        command = [
            str(self.launcher), "base", "--require-gpu",
            "--model-name-or-path", str(self.checkpoint),
            f"--text={text.tts_input}", "--output", str(Path(output_path).resolve()),
            "--language", sample.language, "--seed", str(seed),
            "--max-generate-length", str(self.max_generate_length),
        ]
        if self.num_steps is not None:
            command.extend(["--num-steps", str(self.num_steps)])
        if sample.reference_audio:
            command.extend(["--prompt-audio", sample.reference_audio])
        if sample.reference_transcript:
            command.append(f"--prompt-text={sample.reference_transcript}")
        try:
            subprocess.run(command, cwd=self.repo, check=True, timeout=self.timeout_sec)
        except (subprocess.SubprocessError, OSError) as error:
            raise TTSInfraError(f"dots.tts command failed: {type(error).__name__}") from error
        return {
            "seed": seed,
            "model_path": str(self.checkpoint),
            "model_revision": self.backend_revision,
            "max_generate_length": self.max_generate_length,
            "num_steps": self.num_steps,
        }


class InProcessDotsTTSBackend:
    """Reuse one dots.tts runtime across samples instead of one CLI process each.

    The subprocess adapter pays a full checkpoint load (minutes) per utterance.
    This adapter loads the model once and keeps it warm for the whole batch,
    which is what makes short diagnostic batches practical on a single GPU.
    """

    is_mock = False
    backend_id = "dots-tts"

    def __init__(
        self,
        repo_path: str,
        revision: str,
        checkpoint: str = "models/dots.tts-base",
        max_generate_length: int = 220,
        num_steps: int | None = 10,
        precision: str = "bfloat16",
        speaker_scale: float = 1.5,
        require_gpu: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.repo = Path(repo_path).resolve()
        self.checkpoint = (self.repo / checkpoint).resolve()
        if not (self.checkpoint / "config.json").is_file() or not (
            (self.checkpoint / "model.safetensors").is_file()
            or (self.checkpoint / "model.safetensors.index.json").is_file()
        ):
            raise ValueError(f"dots_tts_checkpoint_missing: {self.checkpoint}")
        if not revision.strip() or type(max_generate_length) is not int or max_generate_length < 1:
            raise ValueError("dots_tts_revision_or_max_generate_length_invalid")
        if num_steps is not None and (type(num_steps) is not int or num_steps < 1):
            raise ValueError("dots_tts_num_steps_invalid")
        if not isinstance(precision, str) or not precision.strip():
            raise ValueError("dots_tts_precision_invalid")
        if isinstance(speaker_scale, bool) or not isinstance(speaker_scale, (int, float)) or speaker_scale <= 0:
            raise ValueError("dots_tts_speaker_scale_invalid")
        self.backend_revision = revision
        self.max_generate_length = max_generate_length
        self.num_steps = num_steps
        self.precision = precision
        self.speaker_scale = float(speaker_scale)
        self.require_gpu = require_gpu
        self.progress = progress
        self._runtime = None

    def _report(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)

    def _load_runtime(self):
        from dots_tts.runtime import DotsTtsRuntime

        return DotsTtsRuntime.from_pretrained(
            str(self.checkpoint),
            precision=self.precision,
            max_generate_length=self.max_generate_length,
        )

    def ensure_runtime(self):
        if self._runtime is None:
            started = time.monotonic()
            self._report(f"[tier2] loading dots.tts runtime from {self.checkpoint}")
            self._runtime = self._load_runtime()
            if self.require_gpu and getattr(self._runtime.device, "type", None) != "cuda":
                raise TTSInfraError("dots.tts runtime did not initialize on a GPU")
            self._report(f"[tier2] dots.tts runtime ready in {time.monotonic() - started:.1f}s")
        return self._runtime

    def runtime_metadata(self) -> dict[str, Any]:
        # Stat weights rather than reading their (potentially multi-GB) contents.
        manifest = []
        for path in sorted(self.checkpoint.rglob("*")):
            if path.is_file():
                stat = path.stat()
                manifest.append((str(path.relative_to(self.checkpoint)), stat.st_size, stat.st_mtime_ns))
        identity = {"repo_path": str(self.repo), "revision": self.backend_revision,
                    "checkpoint": str(self.checkpoint), "manifest_digest": content_hash(manifest),
                    "config_digest": file_hash(str(self.checkpoint / "config.json")),
                    "max_generate_length": self.max_generate_length, "num_steps": self.num_steps,
                    "precision": self.precision, "speaker_scale": self.speaker_scale,
                    "in_process": True}
        return {"adapter": type(self).__name__, "is_mock": self.is_mock, "digest": content_hash(identity), **identity}

    def synthesize(self, text: TextArtifact, sample: SampleSpec, output_path: str, seed: int) -> dict[str, object]:
        seed %= 2**32
        started = time.monotonic()
        try:
            import soundfile as sf
            from dots_tts.utils.util import seed_everything

            runtime = self.ensure_runtime()
            seed_everything(seed)
            result = runtime.generate(
                text=text.tts_input,
                prompt_audio_path=sample.reference_audio,
                prompt_text=sample.reference_transcript,
                language=sample.language,
                num_steps=self.num_steps,
                speaker_scale=self.speaker_scale,
            )
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output.resolve()), result["audio"].float().cpu().squeeze().numpy(), result["sample_rate"])
        except TTSInfraError:
            raise
        except Exception as error:
            raise TTSInfraError(f"dots.tts in-process synthesis failed: {type(error).__name__}: {error}") from error
        audio = result["audio"]
        self._report(f"[tier2] synthesized {sample.sample_id} in {time.monotonic() - started:.1f}s "
                     f"({audio.shape[-1] / result['sample_rate']:.2f}s audio, {self.max_generate_length} max patches)")
        return {
            "seed": seed,
            "model_path": str(self.checkpoint),
            "model_revision": self.backend_revision,
            "max_generate_length": self.max_generate_length,
            "num_steps": self.num_steps,
            "in_process": True,
        }

    def close(self) -> None:
        self._runtime = None
