"""PCM16 helpers and offline audio augmentation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
import struct
from typing import TYPE_CHECKING
import wave

if TYPE_CHECKING:
    from .aligners import SpanAlignment


@dataclass(frozen=True)
class AudioData:
    sample_rate: int
    samples: tuple[float, ...]

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate


def read_wav(path: str) -> AudioData:
    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        if sample_width != 2:
            raise ValueError(f"only PCM16 WAV is supported, got {sample_width * 8}-bit")
        raw = handle.readframes(frame_count)
        if len(raw) != frame_count * channels * sample_width:
            raise ValueError("truncated PCM data")
    values = struct.unpack("<{}h".format(len(raw) // 2), raw)
    if channels == 1:
        samples = tuple(value / 32768.0 for value in values)
    else:
        samples = tuple(
            sum(values[index : index + channels]) / (channels * 32768.0)
            for index in range(0, len(values), channels)
        )
    return AudioData(sample_rate, samples)


def write_wav(path: str, audio: AudioData) -> None:
    if audio.sample_rate <= 0 or not audio.samples:
        raise ValueError("audio must contain samples and a positive sample rate")
    frames = bytearray()
    for sample in audio.samples:
        clipped = max(-1.0, min(1.0, sample))
        frames.extend(struct.pack("<h", int(round(clipped * 32767.0))))
    with open(path, "wb") as output:
        with wave.open(output, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(audio.sample_rate)
            handle.writeframes(frames)
        output.flush()
        os.fsync(output.fileno())


def fsync_path_and_parents(path: Path, stop_at: Path | None = None) -> None:
    """Persist file contents, then each directory through stop_at (or the filesystem root)."""
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    stop_at = stop_at.absolute() if stop_at is not None else None
    for parent in path.absolute().parents:
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if parent == stop_at:
            break


def resample_linear(audio: AudioData, target_rate: int) -> AudioData:
    """Resample PCM data for the training contract without extra dependencies."""
    if audio.sample_rate == target_rate:
        return audio
    if target_rate <= 0:
        raise ValueError("target_rate must be positive")
    if not audio.samples:
        return AudioData(target_rate, ())
    output_length = max(1, round(len(audio.samples) * target_rate / audio.sample_rate))
    scale = audio.sample_rate / target_rate
    output = []
    for index in range(output_length):
        source_position = index * scale
        left = min(len(audio.samples) - 1, int(source_position))
        right = min(len(audio.samples) - 1, left + 1)
        fraction = source_position - left
        output.append(audio.samples[left] * (1.0 - fraction) + audio.samples[right] * fraction)
    return AudioData(target_rate, tuple(output))


def file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audio_metrics(audio: AudioData, min_rms: float = 0.005) -> dict[str, float]:
    if not audio.samples:
        return {"duration_sec": 0.0, "rms": 0.0, "peak_dbfs": -120.0, "clipping_ratio": 0.0, "silence_ratio": 1.0}
    square_mean = sum(sample * sample for sample in audio.samples) / len(audio.samples)
    rms = math.sqrt(square_mean)
    peak = max(abs(sample) for sample in audio.samples)
    clipped = sum(1 for sample in audio.samples if abs(sample) >= 0.999)
    silent = sum(1 for sample in audio.samples if abs(sample) < min_rms)
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-6))
    return {
        "duration_sec": audio.duration_sec,
        "rms": rms,
        "peak_dbfs": peak_dbfs,
        "clipping_ratio": clipped / len(audio.samples),
        "silence_ratio": silent / len(audio.samples),
    }


def _rms(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def mix_noise(audio: AudioData, noise: AudioData, snr_db: float, seed: int) -> tuple[AudioData, int, float]:
    if audio.sample_rate != noise.sample_rate:
        raise ValueError("audio and noise sample rates must match")
    if not noise.samples:
        raise ValueError("noise is empty")
    rng = random.Random(seed)
    offset = rng.randrange(len(noise.samples))
    noise_values = tuple(noise.samples[(offset + index) % len(noise.samples)] for index in range(len(audio.samples)))
    frame_size = max(1, round(audio.sample_rate * 0.02))
    active_speech = []
    active_noise = []
    for start in range(0, len(audio.samples), frame_size):
        end = start + frame_size
        frame = audio.samples[start:end]
        if _rms(frame) >= 0.005:
            active_speech.extend(frame)
            active_noise.extend(noise_values[start:end])
    signal_rms = _rms(active_speech)
    noise_rms = _rms(active_noise)
    if signal_rms == 0.0 or noise_rms == 0.0:
        raise ValueError("cannot calculate SNR for silent signal or noise")
    desired_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    scale = desired_noise_rms / noise_rms
    scaled_noise = tuple(noise_sample * scale for noise_sample in noise_values)
    mixed = tuple(signal + added for signal, added in zip(audio.samples, scaled_noise))
    peak = max(map(abs, mixed))
    if peak > 0.98:
        gain = 0.98 / peak
        mixed = tuple(sample * gain for sample in mixed)
    # Common gain preserves this ratio through summation, before PCM quantization.
    added_rms = _rms([sample * scale for sample in active_noise])
    measured = 20.0 * math.log10(signal_rms / added_rms)
    return AudioData(audio.sample_rate, mixed), offset, measured


def apply_reverb(audio: AudioData, rt60_sec: float | None, seed: int) -> AudioData:
    if not rt60_sec or rt60_sec <= 0:
        return audio
    delay = max(1, int(audio.sample_rate * min(rt60_sec, 1.5) * 0.18))
    tail = min(len(audio.samples), int(audio.sample_rate * min(rt60_sec, 1.5)))
    output = list(audio.samples) + [0.0] * tail
    rng = random.Random(seed)
    for index, sample in enumerate(audio.samples):
        for multiplier, gain in ((1, 0.32), (2, 0.16), (3, 0.08)):
            target = index + delay * multiplier
            if target < len(output):
                jitter = 0.97 + rng.random() * 0.06
                output[target] += sample * gain * jitter
    return AudioData(audio.sample_rate, tuple(max(-1.0, min(1.0, sample)) for sample in output))


def load_rir_transform():
    try:
        from audiomentations import ApplyImpulseResponse
    except ImportError as error:
        raise ValueError("RIR augmentation requires the augment extra. Install with pip install '.[augment]'.") from error
    return ApplyImpulseResponse


def augment(
    audio: AudioData,
    noise: AudioData | None,
    snr_db: float | None,
    rt60_sec: float | None,
    seed: int,
    *,
    rir_path: str | None = None,
    rir_keep_tail: bool = False,
) -> tuple[AudioData, dict[str, str | float | int | bool | None]]:
    parameters = {
        "seed": seed,
        "rt60_sec": rt60_sec,
        "reverb": "delay" if rt60_sec else "none",
        "target_snr_db": snr_db,
        "measured_snr_db": None,
        "noise_offset": None,
    }
    if rir_path:
        apply_ir = load_rir_transform()
        import numpy as np

        transform = apply_ir(ir_path=rir_path, p=1.0, leave_length_unchanged=not rir_keep_tail)
        samples = transform(np.asarray(audio.samples, dtype=np.float32), audio.sample_rate)
        reverberated = AudioData(audio.sample_rate, tuple(map(float, samples)))
        parameters.update(
            reverb="audiomentations.ApplyImpulseResponse",
            audiomentations_version=version("audiomentations"),
            rir_path=rir_path,
            rir_keep_tail=rir_keep_tail,
        )
    else:
        reverberated = apply_reverb(audio, rt60_sec, seed)
    if noise is None or snr_db is None:
        return reverberated, parameters
    mixed, offset, measured_snr = mix_noise(reverberated, noise, snr_db, seed)
    parameters.update(
        noise_offset=offset, measured_snr_db=measured_snr, snr_measurement="active_20ms_frames_pre_pcm",
    )
    return mixed, parameters


def compute_pcm_float32_sha256(wav_path: str | Path, *, require_16k: bool = True) -> str:
    """Hash the mono 16 kHz waveform, independent of its WAV container."""
    audio = read_wav(str(wav_path))
    if require_16k and audio.sample_rate != 16000:
        raise ValueError(f"expected 16000 Hz, got {audio.sample_rate} Hz")
    samples = audio.samples
    if audio.sample_rate != 16000:
        try:
            import soxr
            import numpy as np
        except ImportError as exc:
            raise ValueError("non-16 kHz PCM identity requires soxr HQ") from exc
        samples = soxr.resample(np.asarray(samples, dtype=np.float32), audio.sample_rate, 16000, quality="HQ")
    digest = hashlib.sha256()
    for offset in range(0, len(samples), 16384):
        chunk = samples[offset:offset + 16384]
        digest.update(struct.pack(f"<{len(chunk)}f", *chunk))
    return digest.hexdigest()


def measure_local_span_snr_db(clean_wav_path: str | Path, augmented_wav_path: str | Path,
                              spans: Sequence[SpanAlignment]) -> dict[str, float | None]:
    """Measure post-decode SI-SNR; None means the requested window is not covered."""
    clean = read_wav(str(clean_wav_path))
    augmented = read_wav(str(augmented_wav_path))
    if clean.sample_rate != augmented.sample_rate:
        raise ValueError("clean and augmented sample rates must match")
    length = min(len(clean.samples), len(augmented.samples))
    rate = clean.sample_rate
    result = {}
    for span in spans:
        if not span.matched:
            result[span.span_id] = None
            continue
        start = math.ceil(span.start_sec * rate)
        end = math.ceil(span.end_sec * rate)
        if start < 0 or end > length or end <= start:
            result[span.span_id] = None
            continue
        reference = clean.samples[start:end]
        observed = augmented.samples[start:end]
        energy = sum(x * x for x in reference)
        dot = sum(x * y for x, y in zip(reference, observed))
        alpha = dot / energy if energy else 0.0
        noise = sum((y - alpha * x) ** 2 for x, y in zip(reference, observed))
        ratio = alpha ** 2 * energy / max(noise, 1e-12)
        result[span.span_id] = 10 * math.log10(min(1e6, max(1e-3, ratio)))
    return result
