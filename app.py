from __future__ import annotations

import importlib
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import streamlit as st

import live_recorder as live_recorder_module
import transcriber as transcriber_module


transcriber = importlib.reload(transcriber_module)
live_recorder = importlib.reload(live_recorder_module)

DEFAULT_CHUNK_AUDIO_BITRATE = transcriber.DEFAULT_CHUNK_AUDIO_BITRATE
DEFAULT_CHUNK_MINUTES = transcriber.DEFAULT_CHUNK_MINUTES
DEFAULT_LANGUAGE = transcriber.DEFAULT_LANGUAGE
DEFAULT_OVERLAP_SECONDS = transcriber.DEFAULT_OVERLAP_SECONDS
HF_SPACE_ID = transcriber.HF_SPACE_ID
SUPPORTED_AUDIO_EXTENSIONS = transcriber.SUPPORTED_AUDIO_EXTENSIONS
SUPPORTED_LANGUAGES = list(transcriber.SUPPORTED_LANGUAGES)
bytes_to_mb = transcriber.bytes_to_mb
create_audio_chunks = transcriber.create_audio_chunks
format_timestamp = transcriber.format_timestamp
get_audio_duration_seconds = transcriber.get_audio_duration_seconds
stitch_transcripts = transcriber.stitch_transcripts
transcribe_single_audio_file = transcriber.transcribe_single_audio_file

CHUNK_SEPARATOR = live_recorder.CHUNK_SEPARATOR
LiveSession = live_recorder.LiveSession
default_input_device_index = live_recorder.default_input_device_index
list_input_devices = live_recorder.list_input_devices


st.set_page_config(
    page_title="Free AI Audio Transcriber",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
      }
      .hero {
        background: linear-gradient(135deg, #0b1f2a 0%, #123447 58%, #0f766e 125%);
        border-radius: 18px;
        padding: 1.55rem 1.75rem;
        color: #f8fafc;
        margin-bottom: 1.1rem;
        border: 1px solid rgba(255,255,255,0.08);
      }
      .hero h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        letter-spacing: -0.02em;
      }
      .hero p {
        margin: 0.45rem 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
        max-width: 52rem;
        line-height: 1.45;
      }
      .metric-strip {
        display: flex;
        gap: 0.7rem;
        flex-wrap: wrap;
        margin: 0.35rem 0 1rem;
      }
      .metric-pill {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 999px;
        padding: 0.38rem 0.8rem;
        font-size: 0.84rem;
        color: #334155;
      }
      .metric-pill strong { color: #0f172a; }
      .chunk-title {
        font-weight: 700;
        color: #0f172a;
        font-size: 1.02rem;
        margin-bottom: 0.15rem;
      }
      .chunk-meta {
        color: #64748b;
        font-size: 0.86rem;
        margin-bottom: 0.85rem;
      }
      .status-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
      }
      .status-pending { background: #f1f5f9; color: #475569; }
      .status-done { background: #dcfce7; color: #166534; }
      .status-error { background: #fee2e2; color: #991b1b; }
      .status-running { background: #e0f2fe; color: #075985; }
      .section-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin: 0.35rem 0 0.75rem;
      }
      .stitch-panel {
        background: #0b1f2a;
        color: #f8fafc;
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        margin: 0.25rem 0 0.9rem;
      }
      .stitch-panel h3 {
        margin: 0 0 0.3rem;
        font-size: 1.1rem;
      }
      .stitch-panel p {
        margin: 0;
        color: #94a3b8;
        font-size: 0.9rem;
      }
      .live-dot {
        display: inline-block;
        width: 0.55rem;
        height: 0.55rem;
        border-radius: 999px;
        background: #ef4444;
        margin-right: 0.4rem;
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55);
        animation: pulse 1.4s infinite;
      }
      @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.45); }
        70% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
      }
      div[data-testid="stSidebar"] {
        background: #f8fafc;
        border-right: 1px solid #e2e8f0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def transcript_key(chunk_id: int) -> str:
    return f"transcript_{chunk_id}"


def live_transcript_key(chunk_id: int) -> str:
    return f"live_transcript_{chunk_id}"


def init_session() -> None:
    defaults = {
        "work_dir": None,
        "source_name": None,
        "source_signature": None,
        "source_duration": None,
        "chunks": [],
        "language": DEFAULT_LANGUAGE,
        "stitched_text": None,
        "busy_chunk_id": None,
        "live_session": None,
        "live_work_dir": None,
        "live_ui_chunks": [],
        "live_assembled": "",
        "live_complete": False,
        "live_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_transcript_widgets(prefix: str = "transcript_") -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(prefix):
            del st.session_state[key]


def reset_workspace() -> None:
    work_dir = st.session_state.get("work_dir")
    if work_dir and Path(work_dir).exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    clear_transcript_widgets("transcript_")
    st.session_state.work_dir = None
    st.session_state.source_name = None
    st.session_state.source_signature = None
    st.session_state.source_duration = None
    st.session_state.chunks = []
    st.session_state.stitched_text = None
    st.session_state.busy_chunk_id = None


def reset_live_workspace() -> None:
    session: LiveSession | None = st.session_state.get("live_session")
    if session is not None:
        session.shutdown()
    work_dir = st.session_state.get("live_work_dir")
    if work_dir and Path(work_dir).exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    clear_transcript_widgets("live_transcript_")
    st.session_state.live_session = None
    st.session_state.live_work_dir = None
    st.session_state.live_ui_chunks = []
    st.session_state.live_assembled = ""
    st.session_state.live_complete = False
    st.session_state.live_error = None


def status_badge(status: str) -> str:
    label = {
        "pending": "Pending",
        "done": "Ready",
        "error": "Error",
        "running": "Transcribing",
    }.get(status, status.title())
    return f'<span class="status-badge status-{status}">{label}</span>'


def chunk_completion_counts(chunks: list[dict]) -> tuple[int, int, int]:
    done = sum(1 for chunk in chunks if chunk["status"] == "done" and chunk["transcript"].strip())
    errors = sum(1 for chunk in chunks if chunk["status"] == "error")
    pending = len(chunks) - done - errors
    return done, pending, errors


def sync_chunk_from_widget(chunk: dict, *, prefix: str = "transcript_") -> None:
    key = f"{prefix}{chunk['id']}"
    if key in st.session_state:
        chunk["transcript"] = st.session_state[key]
    if chunk["transcript"].strip() and chunk["status"] != "error":
        chunk["status"] = "done"
    elif chunk["status"] == "done" and not chunk["transcript"].strip():
        chunk["status"] = "pending"


def ensure_work_dir() -> Path:
    if not st.session_state.work_dir or not Path(st.session_state.work_dir).exists():
        st.session_state.work_dir = tempfile.mkdtemp(prefix="cohere_audio_studio_")
    return Path(st.session_state.work_dir)


def ensure_live_work_dir() -> Path:
    if not st.session_state.live_work_dir or not Path(st.session_state.live_work_dir).exists():
        st.session_state.live_work_dir = tempfile.mkdtemp(prefix="cohere_live_mic_")
    return Path(st.session_state.live_work_dir)


def save_uploaded_source(uploaded_file) -> Path:
    work_dir = Path(st.session_state.work_dir)
    source_dir = work_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix or ".audio"
    source_path = source_dir / f"source{suffix}"
    source_path.write_bytes(uploaded_file.getbuffer())
    return source_path


def split_source_audio(
    uploaded_file,
    *,
    chunk_minutes: int,
    overlap_seconds: int,
    chunk_audio_bitrate: str,
) -> None:
    ensure_work_dir()
    work_dir = Path(st.session_state.work_dir)
    chunks_dir = work_dir / "chunks"
    if chunks_dir.exists():
        shutil.rmtree(chunks_dir, ignore_errors=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    source_path = save_uploaded_source(uploaded_file)
    duration = get_audio_duration_seconds(source_path)

    progress = st.progress(0)
    status = st.empty()

    def update_progress(stage: str, current: int, total: int, message: str) -> None:
        progress.progress(min(int((current / max(total, 1)) * 100), 100))
        status.write(message)

    prepared = create_audio_chunks(
        source_path,
        chunks_dir,
        chunk_seconds=chunk_minutes * 60,
        overlap_seconds=overlap_seconds,
        audio_bitrate=chunk_audio_bitrate,
        progress_callback=update_progress,
    )

    clear_transcript_widgets("transcript_")
    st.session_state.source_name = uploaded_file.name
    st.session_state.source_signature = f"{uploaded_file.name}:{uploaded_file.size}"
    st.session_state.source_duration = duration
    st.session_state.stitched_text = None
    st.session_state.chunks = [
        {
            "id": chunk.index,
            "path": str(chunk.path),
            "filename": chunk.filename,
            "start_seconds": chunk.start_seconds,
            "duration_seconds": chunk.duration_seconds,
            "size_bytes": chunk.size_bytes,
            "transcript": "",
            "status": "pending",
            "error": None,
        }
        for chunk in prepared
    ]
    for chunk in st.session_state.chunks:
        st.session_state[transcript_key(chunk["id"])] = ""

    progress.progress(100)
    status.write(f"Prepared {len(prepared)} chunk(s).")


def transcribe_chunk(chunk_id: int, language: str) -> None:
    chunks = st.session_state.chunks
    target = next((chunk for chunk in chunks if chunk["id"] == chunk_id), None)
    if target is None:
        return

    target["status"] = "running"
    target["error"] = None
    st.session_state.busy_chunk_id = chunk_id

    try:
        text = transcribe_single_audio_file(target["path"], language=language)
        target["transcript"] = text
        target["status"] = "done"
        target["error"] = None
        st.session_state[transcript_key(chunk_id)] = text
        st.session_state.stitched_text = None
    except Exception as error:
        target["status"] = "error"
        target["error"] = str(error)
    finally:
        st.session_state.busy_chunk_id = None


def live_transcribe_fn(path: str, language: str) -> str:
    return transcribe_single_audio_file(path, language=language)


def sync_live_session_to_ui() -> None:
    session: LiveSession | None = st.session_state.live_session
    if session is None:
        return

    snapshot = session.poll()
    existing = {
        chunk["id"]: chunk
        for chunk in st.session_state.live_ui_chunks
    }
    ui_chunks: list[dict] = []
    for chunk in snapshot.chunks:
        previous = existing.get(chunk.id, {})
        widget_key = live_transcript_key(chunk.id)
        if chunk.status == "done" and chunk.transcript:
            # Fresh model output replaces the widget value.
            if previous.get("status") != "done" or previous.get("transcript") != chunk.transcript:
                st.session_state[widget_key] = chunk.transcript
            transcript = st.session_state.get(widget_key, chunk.transcript)
        elif widget_key in st.session_state and previous:
            transcript = st.session_state[widget_key]
        else:
            transcript = chunk.transcript
            st.session_state[widget_key] = transcript

        ui_chunks.append(
            {
                "id": chunk.id,
                "path": str(chunk.path),
                "filename": chunk.filename,
                "start_seconds": chunk.start_seconds,
                "duration_seconds": chunk.duration_seconds,
                "size_bytes": chunk.size_bytes,
                "transcript": transcript,
                "status": chunk.status if chunk.status != "done" or transcript.strip() else "pending",
                "error": chunk.error,
            }
        )

    st.session_state.live_ui_chunks = ui_chunks
    st.session_state.live_assembled = assemble_live_transcript_from_ui(ui_chunks)
    st.session_state.live_complete = snapshot.is_complete
    st.session_state.live_error = snapshot.error


def assemble_live_transcript_from_ui(chunks: list[dict]) -> str:
    parts = [
        chunk["transcript"].strip()
        for chunk in sorted(chunks, key=lambda item: item["id"])
        if chunk.get("transcript", "").strip()
    ]
    return CHUNK_SEPARATOR.join(parts)


def start_live_session(
    *,
    language: str,
    chunk_minutes: int,
    overlap_seconds: int,
    device: int | None,
) -> None:
    reset_live_workspace()
    work_dir = ensure_live_work_dir()
    chunks_dir = work_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    session = LiveSession(
        output_dir=chunks_dir,
        chunk_seconds=chunk_minutes * 60,
        overlap_seconds=overlap_seconds,
        language=language,
        transcribe_fn=live_transcribe_fn,
        device=device,
    )
    session.start()
    st.session_state.live_session = session
    st.session_state.live_complete = False
    st.session_state.live_error = None


def stop_live_session() -> None:
    session: LiveSession | None = st.session_state.live_session
    if session is None:
        return
    with st.spinner("Stopping recording and finishing remaining transcriptions..."):
        session.stop(wait=True)
    sync_live_session_to_ui()


def render_file_studio() -> None:
    with st.sidebar:
        st.markdown("### File studio setup")
        uploaded_file = st.file_uploader(
            "Source audio",
            type=[extension.lstrip(".") for extension in sorted(SUPPORTED_AUDIO_EXTENSIONS)],
            help="Upload the full recording. It will be split into timed chunks for review.",
            key="file_uploader",
        )

        if uploaded_file is not None:
            signature = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.source_signature and st.session_state.source_signature != signature:
                st.warning("A different file was selected. Split again to refresh chunks.")
            st.caption(f"{uploaded_file.name} · {bytes_to_mb(uploaded_file.size):.1f} MB")

        language = st.selectbox(
            "Language",
            SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(
                st.session_state.language
                if st.session_state.language in SUPPORTED_LANGUAGES
                else DEFAULT_LANGUAGE
            ),
            key="file_language",
        )
        st.session_state.language = language

        st.markdown("### Split settings")
        chunk_minutes = st.slider(
            "Chunk length (minutes)",
            min_value=1,
            max_value=20,
            value=DEFAULT_CHUNK_MINUTES,
            help="Each chunk is cut by time, not by file size. Minimum is 1 minute.",
            key="file_chunk_minutes",
        )
        max_overlap = max(0, min(30, chunk_minutes * 60 - 1))
        default_overlap = min(DEFAULT_OVERLAP_SECONDS, max_overlap) if max_overlap else 0
        overlap_seconds = st.slider(
            "Chunk overlap (seconds)",
            min_value=0,
            max_value=max_overlap if max_overlap > 0 else 1,
            value=default_overlap,
            help="Shared audio between adjacent chunks to reduce cut-off words.",
            disabled=max_overlap == 0,
            key="file_overlap_seconds",
        )
        chunk_audio_bitrate = st.selectbox(
            "Chunk bitrate",
            ["96k", "128k", "64k"],
            index=["96k", "128k", "64k"].index(DEFAULT_CHUNK_AUDIO_BITRATE),
            key="file_bitrate",
        )

        split_col, reset_col = st.columns(2)
        with split_col:
            split_clicked = st.button(
                "Split audio",
                type="primary",
                use_container_width=True,
                disabled=uploaded_file is None,
                key="file_split",
            )
        with reset_col:
            if st.button("Reset", use_container_width=True, key="file_reset"):
                reset_workspace()
                st.rerun()

    if split_clicked:
        if uploaded_file is None:
            st.error("Upload an audio file first.")
        else:
            try:
                with st.spinner("Splitting audio into timed chunks..."):
                    split_source_audio(
                        uploaded_file,
                        chunk_minutes=chunk_minutes,
                        overlap_seconds=overlap_seconds,
                        chunk_audio_bitrate=chunk_audio_bitrate,
                    )
                st.success(f"Created {len(st.session_state.chunks)} chunk(s).")
            except Exception as error:
                st.error(str(error))

    chunks = st.session_state.chunks
    if not chunks:
        st.info(
            "Upload a recording in the sidebar, set **Chunk length (minutes)** "
            "(minimum 1), then press **Split audio** to begin review."
        )
        return

    for chunk in chunks:
        sync_chunk_from_widget(chunk)

    done_count, pending_count, error_count = chunk_completion_counts(chunks)
    duration = st.session_state.source_duration
    duration_label = format_timestamp(duration) if duration else "unknown"

    st.markdown(
        f"""
        <div class="metric-strip">
          <div class="metric-pill"><strong>Source</strong> {st.session_state.source_name}</div>
          <div class="metric-pill"><strong>Duration</strong> {duration_label}</div>
          <div class="metric-pill"><strong>Chunks</strong> {len(chunks)}</div>
          <div class="metric-pill"><strong>Ready</strong> {done_count}</div>
          <div class="metric-pill"><strong>Pending</strong> {pending_count}</div>
          <div class="metric-pill"><strong>Errors</strong> {error_count}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_left, action_right = st.columns([1, 1.4])
    with action_left:
        if st.button(
            "Transcribe all pending",
            type="primary",
            use_container_width=True,
            disabled=pending_count + error_count == 0,
            key="file_transcribe_all",
        ):
            progress = st.progress(0)
            status = st.empty()
            targets = [
                chunk
                for chunk in chunks
                if chunk["status"] in {"pending", "error"} or not chunk["transcript"].strip()
            ]
            for index, chunk in enumerate(targets, start=1):
                status.write(f"Transcribing chunk {chunk['id']} ({index}/{len(targets)})")
                transcribe_chunk(chunk["id"], language)
                progress.progress(int((index / max(len(targets), 1)) * 100))
            status.write("Batch transcription finished.")
            st.rerun()

    with action_right:
        st.caption(
            "Review each chunk below. Play audio, edit text, retry individual segments, "
            "then stitch once everything looks correct."
        )

    st.markdown('<div class="section-label">Chunk review</div>', unsafe_allow_html=True)

    for chunk in chunks:
        start_label = format_timestamp(chunk["start_seconds"])
        end_label = format_timestamp(chunk["start_seconds"] + chunk["duration_seconds"])
        size_label = f"{bytes_to_mb(chunk['size_bytes']):.1f} MB"

        with st.container(border=True):
            header_left, header_right = st.columns([4, 1])
            with header_left:
                st.markdown(
                    f"""
                    <div class="chunk-title">Chunk {chunk['id']:02d}</div>
                    <div class="chunk-meta">{start_label} → {end_label} · {size_label} · {chunk['filename']}</div>
                    """,
                    unsafe_allow_html=True,
                )
            with header_right:
                st.markdown(status_badge(chunk["status"]), unsafe_allow_html=True)

            audio_col, transcript_col = st.columns([1.05, 1.35], gap="large")
            with audio_col:
                st.caption("Audio")
                audio_path = Path(chunk["path"])
                st.audio(str(audio_path), format="audio/mp4")
                st.download_button(
                    "Download chunk audio",
                    data=audio_path.read_bytes(),
                    file_name=chunk["filename"],
                    mime="audio/mp4",
                    key=f"download_audio_{chunk['id']}",
                    use_container_width=True,
                )
                if st.button(
                    "Retry transcription",
                    key=f"retry_{chunk['id']}",
                    use_container_width=True,
                    disabled=st.session_state.busy_chunk_id is not None,
                ):
                    with st.spinner(f"Transcribing chunk {chunk['id']}..."):
                        transcribe_chunk(chunk["id"], language)
                    st.rerun()
                if chunk["error"]:
                    st.error(chunk["error"])

            with transcript_col:
                st.caption("Transcript")
                key = transcript_key(chunk["id"])
                if key not in st.session_state:
                    st.session_state[key] = chunk["transcript"]
                st.text_area(
                    f"Transcript for chunk {chunk['id']}",
                    height=180,
                    key=key,
                    label_visibility="collapsed",
                    placeholder="Transcript appears here after transcription. Edit before stitching.",
                )
                sync_chunk_from_widget(chunk)

    done_count, _, _ = chunk_completion_counts(chunks)
    all_ready = (
        len(chunks) > 0
        and done_count == len(chunks)
        and all(chunk["transcript"].strip() for chunk in chunks)
    )

    st.markdown("---")
    st.markdown(
        """
        <div class="stitch-panel">
          <h3>Final stitch</h3>
          <p>
            When every chunk transcript looks correct, stitch them into one document.
            Overlapping repeated text at chunk boundaries is removed automatically.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stitch_col, download_col = st.columns([1, 1])
    with stitch_col:
        if st.button(
            "Stitch final transcript",
            type="primary",
            use_container_width=True,
            disabled=not all_ready,
            key="file_stitch",
        ):
            ordered = [chunk["transcript"] for chunk in sorted(chunks, key=lambda item: item["id"])]
            st.session_state.stitched_text = stitch_transcripts(ordered)
            st.success("Final transcript stitched.")

    if not all_ready:
        st.caption("Stitch stays disabled until every chunk has a non-empty transcript.")

    if st.session_state.stitched_text:
        st.markdown('<div class="section-label">Final transcript</div>', unsafe_allow_html=True)
        st.text_area(
            "Final transcript",
            value=st.session_state.stitched_text,
            height=320,
            key="final_transcript_view",
        )
        stem = Path(st.session_state.source_name or "audio").stem
        with download_col:
            st.download_button(
                "Download final transcript",
                data=st.session_state.stitched_text,
                file_name=f"{stem}_transcript.txt",
                mime="text/plain",
                use_container_width=True,
                key="file_download_final",
            )


def render_live_studio() -> None:
    with st.sidebar:
        st.markdown("### Live mic setup")
        language = st.selectbox(
            "Language",
            SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(
                st.session_state.language
                if st.session_state.language in SUPPORTED_LANGUAGES
                else DEFAULT_LANGUAGE
            ),
            key="live_language",
        )
        st.session_state.language = language

        live_chunk_minutes = st.slider(
            "Live chunk length (minutes)",
            min_value=1,
            max_value=10,
            value=1,
            help="While recording, every N minutes of audio is cut, transcribed, and appended.",
            key="live_chunk_minutes",
        )
        max_overlap = max(0, min(30, live_chunk_minutes * 60 - 1))
        live_overlap = st.slider(
            "Live overlap (seconds)",
            min_value=0,
            max_value=max_overlap if max_overlap > 0 else 1,
            value=min(DEFAULT_OVERLAP_SECONDS, max_overlap) if max_overlap else 0,
            help="Extra shared audio between consecutive live chunks.",
            disabled=max_overlap == 0,
            key="live_overlap_seconds",
        )

        devices = list_input_devices()
        device_labels = [f"{index}: {name}" for index, name in devices] or ["No input device found"]
        default_device = default_input_device_index()
        default_index = 0
        if default_device is not None:
            for position, (index, _name) in enumerate(devices):
                if index == default_device:
                    default_index = position
                    break
        selected_device_label = st.selectbox(
            "Microphone",
            device_labels,
            index=min(default_index, max(len(device_labels) - 1, 0)),
            key="live_device",
        )
        selected_device = None
        if devices:
            selected_device = int(selected_device_label.split(":", 1)[0])

        st.caption(
            "Grant microphone access to Terminal or your IDE in macOS "
            "Settings → Privacy & Security → Microphone."
        )

    session: LiveSession | None = st.session_state.live_session
    is_recording = bool(session and session.is_recording)

    controls = st.columns([1, 1, 1, 2])
    with controls[0]:
        start_clicked = st.button(
            "Start recording",
            type="primary",
            use_container_width=True,
            disabled=is_recording or not devices,
            key="live_start",
        )
    with controls[1]:
        stop_clicked = st.button(
            "Stop recording",
            use_container_width=True,
            disabled=not is_recording,
            key="live_stop",
        )
    with controls[2]:
        if st.button("Reset live session", use_container_width=True, key="live_reset"):
            reset_live_workspace()
            st.rerun()

    if start_clicked:
        try:
            start_live_session(
                language=language,
                chunk_minutes=live_chunk_minutes,
                overlap_seconds=live_overlap,
                device=selected_device,
            )
            st.success("Live recording started.")
            st.rerun()
        except Exception as error:
            st.error(str(error))

    if stop_clicked:
        stop_live_session()
        st.success("Recording stopped. All captured audio has been queued/finished for transcription.")
        st.rerun()

    @st.fragment(run_every=timedelta(seconds=2) if is_recording else None)
    def live_monitor() -> None:
        sync_live_session_to_ui()
        active: LiveSession | None = st.session_state.live_session
        snapshot = active.poll() if active is not None else None
        chunks = st.session_state.live_ui_chunks
        done_count, pending_count, error_count = chunk_completion_counts(chunks)

        if snapshot and snapshot.is_recording:
            level_pct = min(int(snapshot.level * 400), 100)
            st.markdown(
                f"""
                <div class="metric-strip">
                  <div class="metric-pill"><span class="live-dot"></span><strong>Live</strong> recording</div>
                  <div class="metric-pill"><strong>Elapsed</strong> {format_timestamp(snapshot.elapsed_seconds)}</div>
                  <div class="metric-pill"><strong>Chunks</strong> {len(chunks)}</div>
                  <div class="metric-pill"><strong>Ready</strong> {done_count}</div>
                  <div class="metric-pill"><strong>Pending</strong> {pending_count}</div>
                  <div class="metric-pill"><strong>Errors</strong> {error_count}</div>
                  <div class="metric-pill"><strong>Input level</strong> {level_pct}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(level_pct / 100.0, text="Microphone input level")
        elif chunks:
            state_label = "Complete" if st.session_state.live_complete else "Idle"
            st.markdown(
                f"""
                <div class="metric-strip">
                  <div class="metric-pill"><strong>Status</strong> {state_label}</div>
                  <div class="metric-pill"><strong>Chunks</strong> {len(chunks)}</div>
                  <div class="metric-pill"><strong>Ready</strong> {done_count}</div>
                  <div class="metric-pill"><strong>Pending</strong> {pending_count}</div>
                  <div class="metric-pill"><strong>Errors</strong> {error_count}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(
                "Choose chunk length and overlap, then press **Start recording**. "
                "Every completed live chunk is transcribed automatically and appended below "
                "with blank-line separators."
            )

        if st.session_state.live_error:
            st.error(st.session_state.live_error)

        st.markdown('<div class="section-label">Live transcript</div>', unsafe_allow_html=True)
        st.text_area(
            "Assembled live transcript",
            value=st.session_state.live_assembled,
            height=260,
            disabled=True,
            help="Chunks are separated by blank lines so splits stay visible. Edit individual chunks below to change this.",
        )

        can_download = (
            st.session_state.live_complete
            and bool(st.session_state.live_assembled.strip())
            and pending_count == 0
            and error_count == 0
        )
        st.download_button(
            "Download live transcript",
            data=st.session_state.live_assembled or "",
            file_name="live_transcript.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not can_download,
            key="live_download",
        )
        if st.session_state.live_complete and not can_download:
            st.caption(
                "Download unlocks after stop, once every chunk has finished transcription "
                "with no errors. Use Retry on failed chunks first."
            )

        if not chunks:
            return

        st.markdown('<div class="section-label">Live chunk review</div>', unsafe_allow_html=True)
        for chunk in chunks:
            start_label = format_timestamp(chunk["start_seconds"])
            end_label = format_timestamp(chunk["start_seconds"] + chunk["duration_seconds"])
            size_label = f"{bytes_to_mb(chunk['size_bytes']):.1f} MB"
            with st.container(border=True):
                header_left, header_right = st.columns([4, 1])
                with header_left:
                    st.markdown(
                        f"""
                        <div class="chunk-title">Live chunk {chunk['id']:02d}</div>
                        <div class="chunk-meta">{start_label} → {end_label} · {size_label}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                with header_right:
                    st.markdown(status_badge(chunk["status"]), unsafe_allow_html=True)

                audio_col, transcript_col = st.columns([1.05, 1.35], gap="large")
                with audio_col:
                    audio_path = Path(chunk["path"])
                    if audio_path.exists():
                        st.audio(str(audio_path), format="audio/wav")
                        st.download_button(
                            "Download chunk audio",
                            data=audio_path.read_bytes(),
                            file_name=chunk["filename"],
                            mime="audio/wav",
                            key=f"live_download_audio_{chunk['id']}",
                            use_container_width=True,
                        )
                    retry_disabled = (
                        active is None
                        or (active.is_recording and chunk["status"] == "running")
                    )
                    if st.button(
                        "Retry transcription",
                        key=f"live_retry_{chunk['id']}",
                        use_container_width=True,
                        disabled=retry_disabled,
                    ):
                        if active is not None:
                            active.retry_chunk(chunk["id"])
                            sync_live_session_to_ui()
                            st.rerun()
                    if chunk["error"]:
                        st.error(chunk["error"])

                with transcript_col:
                    key = live_transcript_key(chunk["id"])
                    if key not in st.session_state:
                        st.session_state[key] = chunk["transcript"]
                    st.text_area(
                        f"Live transcript {chunk['id']}",
                        height=160,
                        key=key,
                        label_visibility="collapsed",
                        placeholder="Live chunk transcript",
                    )
                    sync_chunk_from_widget(chunk, prefix="live_transcript_")
                    if active is not None:
                        active.update_chunk_transcript(chunk["id"], chunk["transcript"])
                    st.session_state.live_assembled = assemble_live_transcript_from_ui(
                        st.session_state.live_ui_chunks
                    )

    live_monitor()


init_session()

st.markdown(
    f"""
    <div class="hero">
      <h1>Free AI Audio Transcriber</h1>
      <p>
        File studio for uploaded recordings, plus live MacBook mic capture with timed
        chunk transcription via Hugging Face Space <strong>{HF_SPACE_ID}</strong>.
        Review, retry, then download only when the session is complete.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

file_tab, live_tab = st.tabs(["File Studio", "Live Mic"])

with file_tab:
    render_file_studio()

with live_tab:
    render_live_studio()
