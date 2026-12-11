"""Optional, single-step clean speech editing adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import wave
from typing import Any, Protocol, runtime_checkable

from .audio import file_hash
from .backends import _is_inline_command
from .errors import BackendInfraError
from .models import SampleSpec, TargetPhenomenonSpec, canonical_span_text, content_hash
from .text import TextEditor


@dataclass(frozen=True)
class EditSpec:
    edit_type: str
    operation: str
    target_span_id: str | None = None
    replacement_written: str | None = None
    replacement_spoken: str | None = None
    instruction: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.edit_type not in ('content_changing', 'content_preserving'):
            raise ValueError('unknown edit_type')
        required = ['operation']
        if self.edit_type == 'content_changing':
            if self.replacement_spoken is None:
                object.__setattr__(self, 'replacement_spoken', self.replacement_written)
            required += ['target_span_id', 'replacement_written', 'replacement_spoken']
        for name in required:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a nonblank string')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _splice(text, forms, replacement):
    matches = {(m.start(), m.start() + len(form)) for form in forms for m in re.finditer(
        rf"(?=(?<!\w){re.escape(form)}(?!\w))", text, re.IGNORECASE)}
    if len(matches) != 1:
        raise ValueError('edit target must have one unambiguous occurrence')
    start, end = matches.pop()
    return text[:start] + replacement + text[end:], start


def edited_sample(parent: SampleSpec, spec: EditSpec, variant: str) -> SampleSpec:
    child = replace(parent, sample_id='edit-' + content_hash((parent.sample_id, parent.variant_id, variant)),
                    sample_variant_id=variant)
    if spec.edit_type == 'content_preserving':
        return child
    text = TextEditor().edit(parent)
    span = next((s for s in text.critical_spans if s.span_id == spec.target_span_id), None)
    if span is None:
        raise ValueError('unknown edit target_span_id')
    spoken, written = spec.replacement_spoken, spec.replacement_written
    label, written_start = _splice(text.training_transcript, [span.canonical_written], written)
    prompt, spoken_start = _splice(text.tts_input, span.accepted_spoken_forms, spoken)
    def key(form):
        return canonical_span_text(form, parent.language) or form.casefold().strip()
    old_keys = {key(f) for f in (*span.accepted_spoken_forms, span.canonical_written)}
    if key(spoken) in old_keys or key(written) in old_keys:
        raise ValueError("content changing edit must change both written and spoken surfaces")
    alternatives = (*span.confusable_alternatives, *span.accepted_spoken_forms, span.canonical_written)
    updated = replace(span, canonical_written=written, accepted_spoken_forms=(spoken,),
                      semantic_value={"old_target_surfaces": tuple(dict.fromkeys((*span.accepted_spoken_forms, span.canonical_written))),
                                      "spoken_start": spoken_start, "written_start": written_start},
                      confusable_alternatives=tuple(dict.fromkeys(f for f in alternatives if key(f) != key(spoken))),
                      language=parent.language)
    target = parent.target_phenomenon or TargetPhenomenonSpec(text.phenomenon_type, text.critical_spans)
    return replace(child, semantic_spec=None, training_transcript=label, tts_input=prompt,
                   target_phenomenon=replace(target, critical_spans=tuple(
                       updated if s.span_id == span.span_id else s for s in target.critical_spans)))


@runtime_checkable
class SpeechEditBackend(Protocol):
    is_mock: bool

    def runtime_metadata(self) -> dict[str, Any]: ...

    def edit(self, *, clean_audio_path: Path, source_transcript: str, edit_spec: EditSpec,
             output_path: Path, seed: int = 0) -> dict[str, Any]: ...


class CommandSpeechEditBackend:
    is_mock = False

    def __init__(self, command: list[str], timeout_sec: float = 120.0, extra_env: dict[str, str] | None = None):
        if not isinstance(command, list) or not command or not all(isinstance(t, str) and t.strip() for t in command):
            raise ValueError('command must be a nonempty list of tokens')
        if type(timeout_sec) not in (float, int) or not 0 < timeout_sec < math.inf:
            raise ValueError('timeout_sec must be finite and positive')
        self.extra_env = dict(extra_env or {})
        exe = shutil.which(os.path.expanduser(command[0]), path=self.extra_env.get('PATH'))
        if any(c in command[0] for c in "{}") or exe is None:
            raise ValueError('editor executable must be a fixed executable path')
        args = list(command[1:])
        executable = Path(exe).resolve()
        if executable.name == 'env':
            raise ValueError('use an explicit editor executable instead of env')
        launcher = (r'(?:python|pypy)[0-9.]*|(?:ba|da|z|k|c|tc|a)?sh|fish|perl|ruby|node|awk|gawk|lua|php|Rscript|'
                    r'env|uv|poetry|conda|micromamba')
        if any(re.fullmatch(launcher, name) for name in (executable.name, Path(exe).name)):
            # Only allow interpreter switches that do not consume a script argument.
            script_index = next((i for i, arg in enumerate(args) if arg not in ('-u', '-I', '-B', '-E', '--')), None)
            if script_index is None:
                raise ValueError('editor script path required')
            script = Path(args[script_index]).expanduser()
            if any(c in str(script) for c in '{}') or not script.is_file():
                raise ValueError('editor script must be a fixed file')
            args[script_index] = str(script.resolve())
        self.command = (str(executable), *args)
        if _is_inline_command(list(self.command)):
            raise ValueError('inline editor command is not permitted')
        self.timeout_sec = timeout_sec

    def runtime_metadata(self) -> dict[str, Any]:
        files = {str(i): file_hash(t) for i, t in enumerate(self.command) if Path(t).is_file()}
        digest = content_hash([self.command, files, self.extra_env] if self.extra_env else [self.command, files])
        return dict(backend='command_speech_edit', adapter=type(self).__name__, is_mock=False,
                    command=list(self.command), command_digest=digest, digest=digest, executable_sha256=files.get('0'),
                    script_sha256=next((v for k, v in files.items() if k != '0'), None))

    def edit(self, *, clean_audio_path: Path, source_transcript: str, edit_spec: EditSpec,
             output_path: Path, seed: int = 0) -> dict[str, Any]:
        values = dict(clean_audio=str(clean_audio_path), source_transcript=source_transcript,
                      edit_spec_json=json.dumps(edit_spec.to_dict()), output_path=str(output_path), seed=str(seed))
        pattern = re.compile(r'\{(' + '|'.join(values) + r')\}')
        if any(pattern.search(t) for t in self.command):
            args = [pattern.sub(lambda m: values[m[1]], t) for t in self.command]
        else:
            args = [*self.command, *(arg for k, v in values.items() for arg in ('--' + k.replace('_', '-'), v))]
        blocked = {"BASH_ENV", "ENV", "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "LUA_INIT", "CDPATH", "IFS",
                   "GCONV_PATH", "LD_AUDIT", "LD_PRELOAD", "LD_LIBRARY_PATH",
                   "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
                   "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME"}
        inherited = {k: v for k, v in os.environ.items() if k not in blocked}
        env = {**inherited, **self.extra_env, **{'EDIT_' + k.upper().removeprefix('EDIT_'): v for k, v in values.items()}}
        if output_path.resolve() == clean_audio_path.resolve():
            raise ValueError('editor output must differ from input')
        try:
            output_path.unlink(missing_ok=True)
            subprocess.run(args, check=True, timeout=self.timeout_sec, env=env)
            if not output_path.is_file() or not output_path.stat().st_size:
                raise BackendInfraError('editor produced no audio')
            with output_path.open('rb') as stream, wave.open(stream, 'rb') as wav:
                if min(wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) <= 0:
                    raise BackendInfraError('invalid editor WAV dimensions', stage='speech_edit')
                # wave leaves the stream at the start of the data payload, but
                # rounds its declared chunk length down when computing nframes.
                stream.seek(-4, os.SEEK_CUR)
                data_size = int.from_bytes(stream.read(4), 'little')
                if data_size != wav.getnframes() * wav.getnchannels() * wav.getsampwidth():
                    raise BackendInfraError('partial editor WAV frame', stage='speech_edit')
                wav.setpos(wav.getnframes() - 1)
                if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
                    raise BackendInfraError('truncated editor WAV', stage='speech_edit')
            return self.runtime_metadata()
        except (OSError, EOFError, wave.Error, subprocess.SubprocessError) as error:
            raise BackendInfraError(str(error), stage='speech_edit') from error


class MockSpeechEditBackend:
    is_mock = True

    def __init__(self, transform_fn=None):
        self.transform_fn = transform_fn

    def runtime_metadata(self) -> dict[str, Any]:
        return dict(backend='mock_speech_edit', adapter=type(self).__name__, is_mock=True,
                    digest=content_hash('mock_speech_edit-v1'))

    def edit(self, *, clean_audio_path: Path, source_transcript: str, edit_spec: EditSpec,
             output_path: Path, seed: int = 0) -> dict[str, Any]:
        if self.transform_fn is None:
            shutil.copyfile(clean_audio_path, output_path)
        else:
            self.transform_fn(clean_audio_path, output_path, edit_spec, seed)
        return {**self.runtime_metadata(), 'seed': seed, 'operation': edit_spec.operation}
