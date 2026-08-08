# Free AI Audio Transcriber (Hugging Face)

Transcribe audio with the Hugging Face Space
[hysts/cohere-transcribe-03-2026](https://huggingface.co/spaces/hysts/cohere-transcribe-03-2026)
using your Hugging Face API token from `.env`.

The Streamlit app has two modes:

- **File Studio** — upload a recording, split into timed chunks, review/retry, then stitch
- **Live Mic** — continuous MacBook microphone capture with timed live chunk transcription

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

File Studio long recordings require FFmpeg:

```bash
brew install ffmpeg
```

Copy the example env file and add your Hugging Face token:

```bash
cp .env.example .env
```

```bash
HF_TOKEN=hf_your-token-here
```

Create a token at https://huggingface.co/settings/tokens

For **Live Mic**, grant microphone access to Terminal or your IDE in macOS
**Settings → Privacy & Security → Microphone**.

## Streamlit UI

```bash
streamlit run app.py
```

### File Studio

1. Upload audio and set **Chunk length (minutes)** — minimum 1 minute.
2. Press **Split audio** to create reviewable chunks.
3. Play / download each chunk, then **Transcribe all pending** or **Retry** per chunk.
4. Edit any transcript text as needed.
5. Press **Stitch final transcript** only when every chunk looks correct.

### Live Mic

1. Open the **Live Mic** tab.
2. Choose language, live chunk length (minutes), overlap (seconds), and microphone.
3. Press **Start recording** — audio is captured continuously from the Mac mic.
4. Every completed chunk window is transcribed automatically and appended to the live
   transcript, with blank-line separators between chunks.
5. Review each live chunk: play audio, edit text, or **Retry transcription** (replaces
   that chunk in-place and rebuilds the assembled transcript).
6. Press **Stop recording** — any remaining audio is flushed and transcribed so nothing
   is left pending.
7. When the session is complete and all chunks succeeded, **Download live transcript**.

## Command Line

```bash
python transcribe_audio.py "/path/to/audio.mp3" --output transcript.txt
```

With language selection:

```bash
python transcribe_audio.py "/path/to/audio.mp3" --language English --output transcript.txt
```

Language can be a display name (`English`, `French`, ...) or an ISO code (`en`, `fr`, ...).

Supported file extensions: `flac`, `m4a`, `mp3`, `mp4`, `mpeg`, `mpga`, `ogg`, `wav`, `webm`.

Supported languages: English, French, German, Italian, Spanish, Portuguese, Greek,
Dutch, Polish, Chinese (Mandarin), Japanese, Korean, Vietnamese, Arabic.

## Notes

- Uses Cohere Transcribe via the Gradio Space API (`gradio_client`).
- Live Mic records locally with `sounddevice` at 16 kHz mono to match the model.
- The Space accepts files up to ~25 MB; File Studio chunks larger/longer audio automatically.
- No AI transcription system can guarantee 100% accuracy for every recording.
