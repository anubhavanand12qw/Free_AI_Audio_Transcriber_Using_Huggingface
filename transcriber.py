from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from gradio_client import Client, handle_file


HF_SPACE_ID = "hysts/cohere-transcribe-03-2026"
DEFAULT_LANGUAGE = "English"
MAX_SPACE_AUDIO_BYTES = 24 * 1024 * 1024
DEFAULT_CHUNK_MINUTES = 5
DEFAULT_CHUNK_SECONDS = DEFAULT_CHUNK_MINUTES * 60
DEFAULT_OVERLAP_SECONDS = 10
DEFAULT_CHUNK_AUDIO_BITRATE = "96k"
DEFAULT_REPETITION_RETRY_ENABLED = True
DEFAULT_REPETITION_REPAIR_ENABLED = True
REPEATED_WORD_RUN_THRESHOLD = 16
REPEATED_PHRASE_RUN_THRESHOLD = 7
DOMINANT_WORD_MIN_COUNT = 50
DOMINANT_WORD_RATIO_THRESHOLD = 0.35
REPAIR_KEEP_REPEATED_WORDS = 3
PROJECT_DIR = Path(__file__).resolve().parent
ProgressCallback = Callable[[str, int, int, str], None]

SUPPORTED_LANGUAGES = {
    "English": "en",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Spanish": "es",
    "Portuguese": "pt",
    "Greek": "el",
    "Dutch": "nl",
    "Polish": "pl",
    "Chinese (Mandarin)": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Vietnamese": "vi",
    "Arabic": "ar",
}

LANGUAGE_CODE_TO_NAME = {
    code: name for name, code in SUPPORTED_LANGUAGES.items()
}

SUPPORTED_AUDIO_EXTENSIONS = {
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".wav",
    ".webm",
}


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    chunk_count: int
    used_chunking: bool
    source_size_bytes: int
    duration_seconds: float | None
    quality_warnings: tuple[str, ...] = ()
    retry_count: int = 0
    repaired_chunk_count: int = 0


@dataclass(frozen=True)
class AudioChunk:
    index: int
    path: Path
    start_seconds: float
    duration_seconds: float
    size_bytes: int

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds


@dataclass(frozen=True)
class RepetitionIssue:
    kind: str
    repeated_text: str
    count: int
    threshold: int


@dataclass(frozen=True)
class ChunkProcessingResult:
    text: str
    warnings: tuple[str, ...]
    retry_count: int
    repaired: bool


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


def get_hf_token() -> str:
    load_dotenv(PROJECT_DIR / ".env")

    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_API_KEY")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
    )
    if not token:
        raise RuntimeError(
            "Hugging Face API key is missing. Add one of these to .env:\n"
            "  HF_TOKEN=hf_...\n"
            "  HUGGINGFACE_API_KEY=hf_..."
        )

    return token


def get_gradio_client() -> Client:
    return Client(HF_SPACE_ID, token=get_hf_token())


def resolve_language(language: str | None) -> str:
    if not language:
        return DEFAULT_LANGUAGE

    normalized = language.strip()
    if normalized in SUPPORTED_LANGUAGES:
        return normalized

    code = normalized.casefold()
    if code in LANGUAGE_CODE_TO_NAME:
        return LANGUAGE_CODE_TO_NAME[code]

    supported = ", ".join(SUPPORTED_LANGUAGES)
    raise ValueError(
        f"Unsupported language: {language!r}. "
        f"Use a language name or ISO code from: {supported}"
    )


def bytes_to_mb(size_bytes: int) -> float:
    return size_bytes / (1024 * 1024)


def validate_audio_file(audio_path: Path) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if not audio_path.is_file():
        raise ValueError(f"Path is not a file: {audio_path}")

    if audio_path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format: {audio_path.suffix or '<none>'}. "
            f"Supported formats: {supported}"
        )


def ensure_ffmpeg_available() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError(
            "Long audio transcription requires FFmpeg and FFprobe. "
            "Install FFmpeg first, then try again. On macOS: brew install ffmpeg"
        )


def run_audio_command(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        command_text = " ".join(command)
        error_text = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"Audio command failed: {command_text}\n{error_text}")

    return completed.stdout.strip()


def get_audio_duration_seconds(audio_path: Path) -> float | None:
    if not shutil.which("ffprobe"):
        return None

    try:
        output = run_audio_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ]
        )
    except RuntimeError:
        return None

    try:
        duration = float(output)
    except ValueError:
        return None

    return duration if duration > 0 else None


def should_chunk_audio(
    audio_path: Path,
    duration_seconds: float | None,
    chunk_seconds: int,
    force_chunking: bool,
) -> bool:
    if force_chunking:
        return True

    if audio_path.stat().st_size > MAX_SPACE_AUDIO_BYTES:
        return True

    return bool(duration_seconds and duration_seconds > chunk_seconds)


def create_audio_chunks(
    audio_path: Path,
    output_dir: Path,
    *,
    chunk_seconds: int,
    overlap_seconds: int,
    audio_bitrate: str,
    progress_callback: ProgressCallback | None = None,
) -> list[AudioChunk]:
    ensure_ffmpeg_available()
    output_dir.mkdir(parents=True, exist_ok=True)

    duration_seconds = get_audio_duration_seconds(audio_path)
    if not duration_seconds:
        raise RuntimeError("Could not read audio duration with FFprobe.")

    if overlap_seconds >= chunk_seconds:
        raise ValueError("Overlap seconds must be lower than chunk length in seconds.")

    step_seconds = max(1, chunk_seconds - overlap_seconds)
    total_chunks = max(1, math.ceil(max(duration_seconds - overlap_seconds, 1) / step_seconds))
    chunks: list[AudioChunk] = []

    for chunk_index in range(total_chunks):
        start_seconds = chunk_index * step_seconds
        remaining_seconds = duration_seconds - start_seconds
        if remaining_seconds <= 0:
            break

        current_chunk_seconds = min(chunk_seconds, remaining_seconds)
        chunk_path = output_dir / f"chunk_{chunk_index + 1:04d}.m4a"

        if progress_callback:
            progress_callback(
                "splitting",
                chunk_index + 1,
                total_chunks,
                f"Preparing chunk {chunk_index + 1} of {total_chunks}",
            )

        run_audio_command(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_seconds:.3f}",
                "-t",
                f"{current_chunk_seconds:.3f}",
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "aac",
                "-b:a",
                audio_bitrate,
                str(chunk_path),
            ]
        )

        chunk_size = chunk_path.stat().st_size
        if chunk_size > MAX_SPACE_AUDIO_BYTES:
            raise RuntimeError(
                "A prepared chunk is still too large for the Hugging Face Space "
                f"({bytes_to_mb(chunk_size):.1f} MB). Reduce chunk length or bitrate."
            )

        chunks.append(
            AudioChunk(
                index=chunk_index + 1,
                path=chunk_path,
                start_seconds=start_seconds,
                duration_seconds=current_chunk_seconds,
                size_bytes=chunk_size,
            )
        )

    if not chunks:
        raise RuntimeError("No audio chunks were created.")

    return chunks


def extract_transcript_text(transcription: object) -> str:
    if isinstance(transcription, str):
        return transcription.strip()

    if isinstance(transcription, (list, tuple)) and transcription:
        return extract_transcript_text(transcription[0])

    text = getattr(transcription, "text", None)
    if isinstance(text, str):
        return text.strip()

    if isinstance(transcription, dict) and isinstance(transcription.get("text"), str):
        return transcription["text"].strip()

    return str(transcription).strip()


def normalized_words(text: str) -> list[str]:
    words = re.findall(r"\S+", text)
    return [re.sub(r"^\W+|\W+$", "", word).casefold() for word in words]


def transcript_words_with_spans(text: str) -> list[tuple[str, int, int]]:
    words: list[tuple[str, int, int]] = []
    for match in re.finditer(r"\b[\w']+\b", text):
        normalized = match.group(0).casefold()
        if normalized:
            words.append((normalized, match.start(), match.end()))

    return words


def detect_repetition_issues(text: str) -> list[RepetitionIssue]:
    words = [word for word, _, _ in transcript_words_with_spans(text)]
    issues: list[RepetitionIssue] = []

    if not words:
        return issues

    run_word = words[0]
    run_count = 1
    for word in words[1:]:
        if word == run_word:
            run_count += 1
            continue

        if run_count >= REPEATED_WORD_RUN_THRESHOLD:
            issues.append(
                RepetitionIssue(
                    kind="repeated_word_run",
                    repeated_text=run_word,
                    count=run_count,
                    threshold=REPEATED_WORD_RUN_THRESHOLD,
                )
            )

        run_word = word
        run_count = 1

    if run_count >= REPEATED_WORD_RUN_THRESHOLD:
        issues.append(
            RepetitionIssue(
                kind="repeated_word_run",
                repeated_text=run_word,
                count=run_count,
                threshold=REPEATED_WORD_RUN_THRESHOLD,
            )
        )

    word_counts = Counter(words)
    dominant_word, dominant_count = word_counts.most_common(1)[0]
    dominant_ratio = dominant_count / len(words)
    if (
        dominant_count >= DOMINANT_WORD_MIN_COUNT
        and dominant_ratio >= DOMINANT_WORD_RATIO_THRESHOLD
    ):
        issues.append(
            RepetitionIssue(
                kind="dominant_word",
                repeated_text=dominant_word,
                count=dominant_count,
                threshold=DOMINANT_WORD_MIN_COUNT,
            )
        )

    for phrase_length in range(2, 7):
        index = 0
        while index + phrase_length * REPEATED_PHRASE_RUN_THRESHOLD <= len(words):
            phrase = words[index : index + phrase_length]
            if not all(phrase):
                index += 1
                continue

            count = 1
            next_index = index + phrase_length
            while words[next_index : next_index + phrase_length] == phrase:
                count += 1
                next_index += phrase_length

            if count >= REPEATED_PHRASE_RUN_THRESHOLD:
                issues.append(
                    RepetitionIssue(
                        kind="repeated_phrase_run",
                        repeated_text=" ".join(phrase),
                        count=count,
                        threshold=REPEATED_PHRASE_RUN_THRESHOLD,
                    )
                )
                index = next_index
                continue

            index += 1

    return issues


def repetition_score(text: str) -> int:
    score = 0
    for issue in detect_repetition_issues(text):
        score += max(1, issue.count - issue.threshold + 1)
    return score


def format_repetition_issue(issue: RepetitionIssue) -> str:
    return (
        f"{issue.kind}: '{issue.repeated_text}' repeated {issue.count} times "
        f"(threshold {issue.threshold})"
    )


def format_repetition_issues(issues: list[RepetitionIssue]) -> str:
    return "; ".join(format_repetition_issue(issue) for issue in issues)


def collapse_repetition_loops(
    text: str,
    *,
    threshold: int = REPEATED_WORD_RUN_THRESHOLD,
    keep_count: int = REPAIR_KEEP_REPEATED_WORDS,
) -> str:
    words = transcript_words_with_spans(text)
    if not words:
        return text

    repairs: list[tuple[int, int, str]] = []
    index = 0
    while index < len(words):
        word = words[index][0]
        end_index = index + 1
        while end_index < len(words) and words[end_index][0] == word:
            end_index += 1

        run_count = end_index - index
        if run_count >= threshold:
            start_char = words[index][1]
            end_char = words[end_index - 1][2]
            while end_char < len(text) and text[end_char] in " \t\r\n.,!?;:":
                end_char += 1

            keep_end_word_index = min(index + keep_count, end_index) - 1
            keep_end_char = words[keep_end_word_index][2]
            while keep_end_char < len(text) and text[keep_end_char] in " \t\r\n.,!?;:":
                keep_end_char += 1

            replacement = text[start_char:keep_end_char].strip()
            repairs.append((start_char, end_char, replacement + " "))

        index = end_index

    if not repairs:
        return text

    repaired_parts: list[str] = []
    cursor = 0
    for start, end, replacement in repairs:
        repaired_parts.append(text[cursor:start])
        repaired_parts.append(replacement)
        cursor = end
    repaired_parts.append(text[cursor:])

    return re.sub(r"[ \t]{2,}", " ", "".join(repaired_parts)).strip()


def remove_overlapping_prefix(
    existing_text: str,
    next_text: str,
    *,
    min_overlap_words: int = 5,
    max_overlap_words: int = 100,
) -> str:
    existing_matches = list(re.finditer(r"\S+", existing_text))
    next_matches = list(re.finditer(r"\S+", next_text))

    if len(existing_matches) < min_overlap_words or len(next_matches) < min_overlap_words:
        return next_text

    existing_words = normalized_words(existing_text)
    next_words = normalized_words(next_text)
    max_size = min(max_overlap_words, len(existing_words), len(next_words))

    for size in range(max_size, min_overlap_words - 1, -1):
        if existing_words[-size:] == next_words[:size]:
            cut_position = next_matches[size - 1].end()
            return next_text[cut_position:].lstrip()

    return next_text


def stitch_transcripts(chunk_transcripts: list[str]) -> str:
    merged = ""
    for chunk_text in chunk_transcripts:
        cleaned_chunk = chunk_text.strip()
        if not cleaned_chunk:
            continue

        if not merged:
            merged = cleaned_chunk
            continue

        cleaned_chunk = remove_overlapping_prefix(merged, cleaned_chunk)
        if cleaned_chunk:
            separator = "" if merged.endswith(("\n", " ")) else " "
            merged = f"{merged}{separator}{cleaned_chunk}"

    return merged.strip()


def choose_better_transcript(current_text: str, candidate_text: str) -> str:
    current_score = repetition_score(current_text)
    candidate_score = repetition_score(candidate_text)

    if candidate_score < current_score:
        return candidate_text

    if candidate_score == current_score and len(candidate_text) > len(current_text):
        return candidate_text

    return current_text


def transcribe_single_audio_file(
    audio_path: str | Path,
    *,
    language: str | None = DEFAULT_LANGUAGE,
    client: Client | None = None,
) -> str:
    path = Path(audio_path).expanduser().resolve()
    validate_audio_file(path)

    resolved_language = resolve_language(language)
    gradio_client = client or get_gradio_client()

    transcription = gradio_client.predict(
        handle_file(str(path)),
        resolved_language,
        api_name="/transcribe",
    )

    return extract_transcript_text(transcription)


def split_and_transcribe_suspicious_chunk(
    chunk_path: Path,
    *,
    language: str | None,
    client: Client,
    audio_bitrate: str,
) -> str | None:
    duration_seconds = get_audio_duration_seconds(chunk_path)
    if not duration_seconds or duration_seconds <= 180:
        return None

    subchunk_seconds = max(120, min(300, int(duration_seconds / 3)))
    subchunk_overlap_seconds = 5

    with tempfile.TemporaryDirectory(prefix="hf_audio_subchunks_") as temp_dir:
        subchunks = create_audio_chunks(
            chunk_path,
            Path(temp_dir),
            chunk_seconds=subchunk_seconds,
            overlap_seconds=subchunk_overlap_seconds,
            audio_bitrate=audio_bitrate,
        )

        subchunk_transcripts: list[str] = []
        for subchunk in subchunks:
            subchunk_text = transcribe_single_audio_file(
                subchunk.path,
                language=language,
                client=client,
            )

            subchunk_issues = detect_repetition_issues(subchunk_text)
            if subchunk_issues:
                retry_text = transcribe_single_audio_file(
                    subchunk.path,
                    language=language,
                    client=client,
                )
                subchunk_text = choose_better_transcript(subchunk_text, retry_text)

            subchunk_transcripts.append(subchunk_text)

    return stitch_transcripts(subchunk_transcripts)


def transcribe_with_repetition_guard(
    audio_path: Path,
    *,
    language: str | None,
    client: Client,
    chunk_label: str,
    chunk_audio_bitrate: str,
    retry_on_repetition: bool,
    repair_repetition_loops: bool,
    allow_subchunk_retry: bool,
    progress_callback: ProgressCallback | None = None,
    progress_current: int = 1,
    progress_total: int = 1,
) -> ChunkProcessingResult:
    warnings: list[str] = []
    retry_count = 0
    repaired = False

    chunk_text = transcribe_single_audio_file(
        audio_path,
        language=language,
        client=client,
    )

    issues = detect_repetition_issues(chunk_text)
    if issues:
        issue_text = format_repetition_issues(issues)
        warnings.append(f"{chunk_label}: suspicious repetition detected: {issue_text}")

    if issues and retry_on_repetition:
        if progress_callback:
            progress_callback(
                "quality",
                progress_current,
                progress_total,
                f"{chunk_label}: repetition detected, retrying chunk",
            )

        retry_text = transcribe_single_audio_file(
            audio_path,
            language=language,
            client=client,
        )
        retry_count += 1

        retry_issues = detect_repetition_issues(retry_text)
        if retry_issues:
            warnings.append(
                f"{chunk_label}: retry still had repetition: "
                f"{format_repetition_issues(retry_issues)}"
            )
        else:
            warnings.append(f"{chunk_label}: retry cleared the repetition warning")

        chunk_text = choose_better_transcript(chunk_text, retry_text)
        issues = detect_repetition_issues(chunk_text)

        if issues and allow_subchunk_retry:
            if progress_callback:
                progress_callback(
                    "quality",
                    progress_current,
                    progress_total,
                    f"{chunk_label}: retry still suspicious, trying smaller subchunks",
                )

            subchunk_text = split_and_transcribe_suspicious_chunk(
                audio_path,
                language=language,
                client=client,
                audio_bitrate=chunk_audio_bitrate,
            )
            if subchunk_text:
                retry_count += 1
                chunk_text = choose_better_transcript(chunk_text, subchunk_text)
                issues = detect_repetition_issues(chunk_text)
                if issues:
                    warnings.append(
                        f"{chunk_label}: smaller subchunks still had repetition: "
                        f"{format_repetition_issues(issues)}"
                    )
                else:
                    warnings.append(
                        f"{chunk_label}: smaller subchunks cleared the repetition warning"
                    )

    if issues and repair_repetition_loops:
        repaired_text = collapse_repetition_loops(chunk_text)
        if repaired_text != chunk_text:
            chunk_text = repaired_text
            repaired = True
            warnings.append(
                f"{chunk_label}: collapsed unresolved repeated-word loop after retry"
            )

    return ChunkProcessingResult(
        text=chunk_text,
        warnings=tuple(warnings),
        retry_count=retry_count,
        repaired=repaired,
    )


def transcribe_audio_file_detailed(
    audio_path: str | Path,
    *,
    language: str | None = DEFAULT_LANGUAGE,
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: int = DEFAULT_OVERLAP_SECONDS,
    chunk_audio_bitrate: str = DEFAULT_CHUNK_AUDIO_BITRATE,
    force_chunking: bool = False,
    retry_on_repetition: bool = DEFAULT_REPETITION_RETRY_ENABLED,
    repair_repetition_loops: bool = DEFAULT_REPETITION_REPAIR_ENABLED,
    progress_callback: ProgressCallback | None = None,
) -> TranscriptionResult:
    path = Path(audio_path).expanduser().resolve()
    validate_audio_file(path)
    resolved_language = resolve_language(language)

    if overlap_seconds >= chunk_seconds:
        raise ValueError("Overlap seconds must be lower than chunk seconds.")

    duration_seconds = get_audio_duration_seconds(path)
    source_size_bytes = path.stat().st_size
    quality_warnings: list[str] = []
    retry_count = 0
    repaired_chunk_count = 0
    client = get_gradio_client()

    if not should_chunk_audio(path, duration_seconds, chunk_seconds, force_chunking):
        if progress_callback:
            progress_callback("transcribing", 1, 1, "Transcribing audio")

        result = transcribe_with_repetition_guard(
            path,
            language=resolved_language,
            client=client,
            chunk_label="audio",
            chunk_audio_bitrate=chunk_audio_bitrate,
            retry_on_repetition=retry_on_repetition,
            repair_repetition_loops=repair_repetition_loops,
            allow_subchunk_retry=True,
            progress_callback=progress_callback,
        )
        return TranscriptionResult(
            text=result.text,
            chunk_count=1,
            used_chunking=False,
            source_size_bytes=source_size_bytes,
            duration_seconds=duration_seconds,
            quality_warnings=result.warnings,
            retry_count=result.retry_count,
            repaired_chunk_count=1 if result.repaired else 0,
        )

    with tempfile.TemporaryDirectory(prefix="hf_audio_chunks_") as temp_dir:
        prepared_chunks = create_audio_chunks(
            path,
            Path(temp_dir),
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            audio_bitrate=chunk_audio_bitrate,
            progress_callback=progress_callback,
        )

        chunk_transcripts: list[str] = []
        for index, prepared_chunk in enumerate(prepared_chunks, start=1):
            if progress_callback:
                progress_callback(
                    "transcribing",
                    index,
                    len(prepared_chunks),
                    f"Transcribing chunk {index} of {len(prepared_chunks)}",
                )

            chunk_result = transcribe_with_repetition_guard(
                prepared_chunk.path,
                language=resolved_language,
                client=client,
                chunk_label=f"chunk {index} of {len(prepared_chunks)}",
                chunk_audio_bitrate=chunk_audio_bitrate,
                retry_on_repetition=retry_on_repetition,
                repair_repetition_loops=repair_repetition_loops,
                allow_subchunk_retry=True,
                progress_callback=progress_callback,
                progress_current=index,
                progress_total=len(prepared_chunks),
            )
            retry_count += chunk_result.retry_count
            repaired_chunk_count += 1 if chunk_result.repaired else 0
            quality_warnings.extend(chunk_result.warnings)
            chunk_transcripts.append(chunk_result.text)

    text = stitch_transcripts(chunk_transcripts)
    return TranscriptionResult(
        text=text,
        chunk_count=len(chunk_transcripts),
        used_chunking=True,
        source_size_bytes=source_size_bytes,
        duration_seconds=duration_seconds,
        quality_warnings=tuple(quality_warnings),
        retry_count=retry_count,
        repaired_chunk_count=repaired_chunk_count,
    )


def transcribe_audio_file(
    audio_path: str | Path,
    *,
    language: str | None = DEFAULT_LANGUAGE,
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: int = DEFAULT_OVERLAP_SECONDS,
    chunk_audio_bitrate: str = DEFAULT_CHUNK_AUDIO_BITRATE,
    force_chunking: bool = False,
    retry_on_repetition: bool = DEFAULT_REPETITION_RETRY_ENABLED,
    repair_repetition_loops: bool = DEFAULT_REPETITION_REPAIR_ENABLED,
    progress_callback: ProgressCallback | None = None,
) -> str:
    result = transcribe_audio_file_detailed(
        audio_path,
        language=language,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        chunk_audio_bitrate=chunk_audio_bitrate,
        force_chunking=force_chunking,
        retry_on_repetition=retry_on_repetition,
        repair_repetition_loops=repair_repetition_loops,
        progress_callback=progress_callback,
    )
    return result.text
