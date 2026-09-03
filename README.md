# parakeet-transcribe

Fast, **fully local** speech-to-text on Apple Silicon. A thin CLI around
**NVIDIA Parakeet TDT 0.6B** (`parakeet-mlx`) — free, offline, faster-than-realtime.
No API key, no quota, no GPU rental.

Point it at a file, a folder, or a URL and get clean `txt` / `srt` / `json`
back with word- and segment-level timestamps.

## Quick start

```bash
# 1. Clone and set up the venv
git clone https://github.com/Steve-CortesPineda/parakeet-transcribe.git
cd parakeet-transcribe
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Install system dependencies (macOS / Homebrew)
brew install ffmpeg yt-dlp

# 3. (Optional) put pk on your PATH
ln -s "$PWD/pk" ~/bin/pk
```

> **Apple Silicon required.** The MLX backend (`mlx`, `mlx-metal`) only runs
> on Apple M-series chips.

## Usage

```bash
pk <file|dir|URL> [--out DIR] [--v3] [--formats txt,srt,json] [--keep-audio]

pk video.mp4                 # → out/video.txt, .srt, .json
pk "https://youtu.be/XXXX"   # downloads audio (yt-dlp) → transcribes
pk ./episodes/               # every media file in a folder
pk clip.wav --v3             # multilingual (25 EU languages)
```

Each input prints one JSON line on stdout
(`{input, title, artifacts, chars, words, preview}`) so it pipes cleanly into
other tools; a full `out/_last_run.json` is written too.

## Models

| Flag | Model | Use |
|------|-------|-----|
| _(default)_ | `mlx-community/parakeet-tdt-0.6b-v2` | English, best WER (6.05%) |
| `--v3` | `mlx-community/parakeet-tdt-0.6b-v3` | Multilingual, 25 EU langs |

Override with `--model <hf-id>`. First run downloads the model (~1.2 GB) to the
Hugging Face cache; instant after that.

## How it works

1. URL → `yt-dlp` bestaudio · file/dir → used directly (audio **or** video)
2. `ffmpeg` → 16 kHz mono PCM wav (what Parakeet expects)
3. `parakeet-mlx` → `txt` / `srt` / `vtt` / `json` (word + segment timestamps)

## STT daemon

`stt_daemon.py` runs a persistent HTTP server (port 3212) that keeps the model
resident in memory, eliminating cold-load latency for repeated calls:

```bash
.venv/bin/python stt_daemon.py
# POST /stt  (raw audio bytes) → {"text": "...", "ms": 812}
# GET  /health                 → {"ok": true, "ready": true, ...}
```

## Use cases

- Caption videos (`.srt`) for accessibility, watch-time, and SEO
- Turn long videos into searchable transcripts
- Batch-transcribe a folder of episodes into research notes
- Fully-offline voice dictation → text
- Transcribe earnings calls, press conferences, or interviews

## License

MIT for this wrapper code (see `LICENSE`).
The Parakeet model weights are licensed under **CC-BY-4.0** by NVIDIA.
