from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf


SAMPLE_RATE = 16_000
MIN_FINAL_CHUNK_SECONDS = 0.5
CHUNK_SEPARATOR = "\n\n\n\n"
TranscribeFn = Callable[[str, str], str]


@dataclass
class LiveChunkResult:
    id: int
    path: Path
    filename: str
    start_seconds: float
    duration_seconds: float
    size_bytes: int
    transcript: str = ""
    status: str = "pending"
    error: str | None = None


@dataclass
class LiveSessionSnapshot:
    is_recording: bool
    is_stopping: bool
    is_complete: bool
    elapsed_seconds: float
    total_samples: int
    level: float
    chunks: list[LiveChunkResult]
    assembled_transcript: str
    error: str | None = None


@dataclass
class LiveSession:
    output_dir: Path
    chunk_seconds: int
    overlap_seconds: int
    language: str
    transcribe_fn: TranscribeFn
    device: int | None = None
    sample_rate: int = SAMPLE_RATE
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.overlap_seconds >= self.chunk_seconds:
            raise ValueError("Overlap seconds must be lower than chunk length in seconds.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._stopping = False
        self._complete = False
        self._started_at: float | None = None
        self._total_samples = 0
        self._buffer_origin_sample = 0
        self._next_start_sample = 0
        self._next_chunk_id = 1
        self._level = 0.0
        self._error: str | None = None
        self._chunks: dict[int, LiveChunkResult] = {}
        self._pending_paths: list[LiveChunkResult] = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-asr")
        self._futures: dict[int, Future[str]] = {}

        self._chunk_samples = int(self.chunk_seconds * self.sample_rate)
        self._overlap_samples = int(self.overlap_seconds * self.sample_rate)
        self._step_samples = max(1, self._chunk_samples - self._overlap_samples)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_complete(self) -> bool:
        return self._complete

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._reset_buffers()
            self._recording = True
            self._stopping = False
            self._complete = False
            self._started_at = time.time()
            self._error = None

            try:
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    device=self.device,
                    callback=self._audio_callback,
                    blocksize=0,
                )
                self._stream.start()
            except Exception as error:
                self._recording = False
                self._stream = None
                self._error = (
                    "Could not open the microphone. Grant mic access to Terminal/Cursor "
                    f"in macOS Settings → Privacy & Security → Microphone. Details: {error}"
                )
                raise RuntimeError(self._error) from error

    def stop(self, wait: bool = True) -> None:
        with self._lock:
            if not self._recording and not self._stopping:
                if not self._complete:
                    self._complete = True
                return
            self._stopping = True
            self._recording = False

            stream = self._stream
            self._stream = None

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        with self._lock:
            self._emit_ready_chunks(final=True)

        if wait:
            self.wait_until_idle()

        with self._lock:
            self._stopping = False
            self._complete = True

    def wait_until_idle(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            self.poll()
            with self._lock:
                pending_futures = [future for future in self._futures.values() if not future.done()]
                pending_paths = len(self._pending_paths)
                recording = self._recording
            if not pending_futures and pending_paths == 0 and not recording:
                return
            if deadline is not None and time.time() >= deadline:
                return
            time.sleep(0.2)

    def poll(self) -> LiveSessionSnapshot:
        with self._lock:
            if self._recording:
                self._emit_ready_chunks(final=False)
            self._launch_pending_transcriptions()
            self._collect_finished_transcriptions()
            return self._snapshot_unlocked()

    def retry_chunk(self, chunk_id: int) -> None:
        with self._lock:
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                return
            if chunk_id in self._futures and not self._futures[chunk_id].done():
                return
            chunk.status = "pending"
            chunk.error = None
            chunk.transcript = ""
            self._pending_paths.append(chunk)

    def update_chunk_transcript(self, chunk_id: int, transcript: str) -> None:
        with self._lock:
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                return
            chunk.transcript = transcript
            if transcript.strip():
                chunk.status = "done"
                chunk.error = None
            elif chunk.status != "error":
                chunk.status = "pending"

    def assembled_transcript(self) -> str:
        with self._lock:
            return assemble_live_transcript(list(self._chunks.values()))

    def shutdown(self) -> None:
        try:
            self.stop(wait=False)
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _reset_buffers(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._total_samples = 0
        self._buffer_origin_sample = 0
        self._next_start_sample = 0
        self._next_chunk_id = 1
        self._level = 0.0
        self._chunks = {}
        self._pending_paths = []
        self._futures = {}

    def _audio_callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        del frames, time_info
        if status:
            # Over/underflow notices are non-fatal for this use case.
            pass
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        with self._lock:
            if not self._recording:
                return
            self._buffer = np.concatenate([self._buffer, mono])
            self._total_samples = int(self._buffer.shape[0])
            self._level = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
            self._emit_ready_chunks(final=False)

    def _emit_ready_chunks(self, *, final: bool) -> None:
        while True:
            start = self._next_start_sample
            available = self._total_samples - start
            if available <= 0:
                break

            if available >= self._chunk_samples:
                length = self._chunk_samples
            elif final and available > self._overlap_samples and available >= int(
                MIN_FINAL_CHUNK_SECONDS * self.sample_rate
            ):
                length = available
            elif final and self._next_chunk_id == 1 and available >= int(
                MIN_FINAL_CHUNK_SECONDS * self.sample_rate
            ):
                # Short session with no full chunk yet — still transcribe what we have.
                length = available
            else:
                break

            audio = self._buffer[start : start + length]
            chunk = self._write_chunk(audio=audio, start_sample=self._buffer_origin_sample + start)
            self._chunks[chunk.id] = chunk
            self._pending_paths.append(chunk)
            self._next_start_sample = start + (
                length if final and length < self._chunk_samples else self._step_samples
            )
            self._trim_buffer()
            if length < self._chunk_samples:
                break

    def _trim_buffer(self) -> None:
        keep_from = max(0, self._next_start_sample - self._overlap_samples)
        if keep_from <= 0:
            return
        self._buffer = self._buffer[keep_from:]
        self._next_start_sample -= keep_from
        self._buffer_origin_sample += keep_from
        self._total_samples = int(self._buffer.shape[0])

    def _write_chunk(self, *, audio: np.ndarray, start_sample: int) -> LiveChunkResult:
        chunk_id = self._next_chunk_id
        self._next_chunk_id += 1
        filename = f"live_chunk_{chunk_id:04d}.wav"
        path = self.output_dir / filename
        sf.write(path, audio, self.sample_rate, subtype="PCM_16")
        return LiveChunkResult(
            id=chunk_id,
            path=path,
            filename=filename,
            start_seconds=start_sample / self.sample_rate,
            duration_seconds=len(audio) / self.sample_rate,
            size_bytes=path.stat().st_size,
            status="pending",
        )

    def _launch_pending_transcriptions(self) -> None:
        to_launch = list(self._pending_paths)
        self._pending_paths = []
        for chunk in to_launch:
            existing = self._futures.get(chunk.id)
            if existing is not None and not existing.done():
                continue
            chunk.status = "running"
            chunk.error = None
            self._futures[chunk.id] = self._executor.submit(
                self.transcribe_fn,
                str(chunk.path),
                self.language,
            )

    def _collect_finished_transcriptions(self) -> None:
        finished_ids: list[int] = []
        for chunk_id, future in self._futures.items():
            if not future.done():
                continue
            finished_ids.append(chunk_id)
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            try:
                text = future.result()
                chunk.transcript = (text or "").strip()
                chunk.status = "done"
                chunk.error = None
            except Exception as error:
                chunk.status = "error"
                chunk.error = str(error)
        for chunk_id in finished_ids:
            self._futures.pop(chunk_id, None)

    def _snapshot_unlocked(self) -> LiveSessionSnapshot:
        elapsed = 0.0
        if self._started_at is not None:
            elapsed = max(0.0, time.time() - self._started_at)
        chunks = [self._chunks[key] for key in sorted(self._chunks)]
        return LiveSessionSnapshot(
            is_recording=self._recording,
            is_stopping=self._stopping,
            is_complete=self._complete,
            elapsed_seconds=elapsed,
            total_samples=self._total_samples,
            level=self._level,
            chunks=chunks,
            assembled_transcript=assemble_live_transcript(chunks),
            error=self._error,
        )


def assemble_live_transcript(chunks: list[LiveChunkResult]) -> str:
    parts = [
        chunk.transcript.strip()
        for chunk in sorted(chunks, key=lambda item: item.id)
        if chunk.transcript and chunk.transcript.strip()
    ]
    return CHUNK_SEPARATOR.join(parts)


def list_input_devices() -> list[tuple[int, str]]:
    devices: list[tuple[int, str]] = []
    for index, device in enumerate(sd.query_devices()):
        if int(device.get("max_input_channels", 0)) > 0:
            name = str(device.get("name", f"Device {index}"))
            devices.append((index, name))
    return devices


def default_input_device_index() -> int | None:
    try:
        default = sd.default.device
        if isinstance(default, (list, tuple)):
            return int(default[0]) if default[0] is not None else None
        return int(default) if default is not None else None
    except Exception:
        return None
