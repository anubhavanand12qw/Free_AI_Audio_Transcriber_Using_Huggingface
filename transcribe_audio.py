from __future__ import annotations

import argparse
from pathlib import Path

from transcriber import (
    DEFAULT_CHUNK_AUDIO_BITRATE,
    DEFAULT_CHUNK_SECONDS,
    DEFAULT_LANGUAGE,
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_REPETITION_REPAIR_ENABLED,
    DEFAULT_REPETITION_RETRY_ENABLED,
    HF_SPACE_ID,
    SUPPORTED_LANGUAGES,
    transcribe_audio_file_detailed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Transcribe an audio file with Hugging Face Space {HF_SPACE_ID} "
            "and print the raw transcript."
        )
    )
    parser.add_argument("audio_file", help="Path to the audio file to transcribe.")
    parser.add_argument(
        "-o",
        "--output",
        help="Optional .txt file path where the transcript should be saved.",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help=(
            "Language name or ISO code. Supported names: "
            f"{', '.join(SUPPORTED_LANGUAGES)}. Default: {DEFAULT_LANGUAGE}"
        ),
    )
    parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=DEFAULT_CHUNK_SECONDS // 60,
        help="Chunk length in minutes for long recordings.",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=int,
        default=DEFAULT_OVERLAP_SECONDS,
        help="Seconds of overlap between adjacent chunks.",
    )
    parser.add_argument(
        "--chunk-bitrate",
        default=DEFAULT_CHUNK_AUDIO_BITRATE,
        help=f"Audio bitrate for prepared chunks. Default: {DEFAULT_CHUNK_AUDIO_BITRATE}",
    )
    parser.add_argument(
        "--force-chunking",
        action="store_true",
        help="Chunk the audio even when the original file is small enough for one request.",
    )
    parser.add_argument(
        "--no-repetition-retry",
        action="store_true",
        default=not DEFAULT_REPETITION_RETRY_ENABLED,
        help="Disable automatic retry when abnormal repeated text is detected.",
    )
    parser.add_argument(
        "--no-repetition-repair",
        action="store_true",
        default=not DEFAULT_REPETITION_REPAIR_ENABLED,
        help="Disable collapsing unresolved repeated-word loops after retry.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    def progress_callback(stage: str, current: int, total: int, message: str) -> None:
        print(f"[{stage}] {current}/{total} {message}")

    result = transcribe_audio_file_detailed(
        args.audio_file,
        language=args.language,
        chunk_seconds=args.chunk_minutes * 60,
        overlap_seconds=args.overlap_seconds,
        chunk_audio_bitrate=args.chunk_bitrate,
        force_chunking=args.force_chunking,
        retry_on_repetition=not args.no_repetition_retry,
        repair_repetition_loops=not args.no_repetition_repair,
        progress_callback=progress_callback,
    )

    transcript = result.text
    print(transcript)
    print(
        f"\nProcessed {result.chunk_count} chunk(s). "
        f"Chunking used: {'yes' if result.used_chunking else 'no'}. "
        f"Quality retries: {result.retry_count}. "
        f"Repaired chunks: {result.repaired_chunk_count}."
    )
    if result.quality_warnings:
        print("\nQuality guard report:")
        for warning in result.quality_warnings:
            print(f"- {warning}")

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.write_text(transcript + "\n", encoding="utf-8")
        print(f"\nSaved transcript to: {output_path}")


if __name__ == "__main__":
    main()
