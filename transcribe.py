#!/usr/bin/env python3
"""
parakeet-transcribe — local speech-to-text for the Avanti pipeline.

Wraps NVIDIA Parakeet TDT 0.6B (via parakeet-mlx) on Apple Silicon.
Free, local, faster-than-realtime. CC-BY-4.0 model (OK for monetized channels).

Input  : local audio/video file(s), a directory, OR a YouTube/web URL
Output : <out>/<name>.txt  + .srt  + .json (word/segment timestamps)
Stdout : one JSON object per input (machine-readable for the pipeline / AVA)

Examples
    python transcribe.py video.mp4
    python transcribe.py "https://youtu.be/XXXX" --formats txt,srt
    python transcribe.py ./episodes/ --out ./out
    python transcribe.py clip.wav --v3            # multilingual (25 EU langs)

Models
    v2 (default) mlx-community/parakeet-tdt-0.6b-v2   English, best WER (6.05%)
    v3           mlx-community/parakeet-tdt-0.6b-v3   multilingual
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

V2 = "mlx-community/parakeet-tdt-0.6b-v2"
V3 = "mlx-community/parakeet-tdt-0.6b-v3"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts"}
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS


def _which(name: str) -> str:
    # Prefer a console script that lives in the same venv as this interpreter
    # (we run the venv python directly, so its bin/ is not on $PATH).
    sibling = Path(sys.executable).parent / name
    if sibling.exists():
        return str(sibling)
    p = shutil.which(name)
    if not p:
        sys.exit(f"error: required tool '{name}' not found on PATH")
    return p


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def fetch_url_audio(url: str, workdir: Path) -> tuple[Path, str]:
    """Download bestaudio with yt-dlp; return (raw_audio_path, title)."""
    ytdlp = _which("yt-dlp")
    title = url
    try:
        title = _run([ytdlp, "--get-title", "--no-warnings", url]).stdout.strip() or url
    except subprocess.CalledProcessError:
        pass
    out_tmpl = str(workdir / "dl.%(ext)s")
    _run([ytdlp, "-f", "bestaudio/best", "--no-playlist", "-o", out_tmpl, url])
    files = [p for p in workdir.iterdir() if p.stem == "dl"]
    if not files:
        sys.exit(f"error: yt-dlp produced no audio for {url}")
    return files[0], title


def normalize_to_wav(src: Path, dst: Path) -> Path:
    """ffmpeg -> 16 kHz mono PCM wav (what Parakeet expects)."""
    ffmpeg = _which("ffmpeg")
    _run([ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000",
          "-c:a", "pcm_s16le", str(dst)])
    return dst


def slugify(name: str) -> str:
    keep = "-_.() "
    s = "".join(c if c.isalnum() or c in keep else "_" for c in name).strip()
    s = "_".join(s.split())
    return (s or "audio")[:120]


def transcribe_wav(wav: Path, name: str, model: str, formats: list[str],
                   out_dir: Path, decoding: str) -> dict:
    """Call the parakeet-mlx CLI; return paths to produced artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Always generate everything once, then keep what was asked for.
    cli = _which("parakeet-mlx")
    work = out_dir / ".pk_tmp"
    work.mkdir(exist_ok=True)
    staged = work / f"{name}.wav"
    shutil.copy2(wav, staged)
    _run([cli, str(staged), "--model", model, "--output-dir", str(work),
          "--output-format", "all", "--decoding", decoding,
          "--output-template", "{filename}"])

    artifacts: dict[str, str] = {}
    text = ""
    for ext in ("txt", "srt", "vtt", "json"):
        produced = work / f"{name}.{ext}"
        if not produced.exists():
            continue
        if ext == "txt":
            text = produced.read_text(errors="replace").strip()
        if ext in formats or "all" in formats:
            final = out_dir / f"{name}.{ext}"
            shutil.move(str(produced), str(final))
            artifacts[ext] = str(final)
    shutil.rmtree(work, ignore_errors=True)
    return {"artifacts": artifacts, "text": text}


def gather_inputs(args_inputs: list[str]) -> list[str]:
    items: list[str] = []
    for raw in args_inputs:
        if is_url(raw):
            items.append(raw)
            continue
        p = Path(raw)
        if p.is_dir():
            items += [str(c) for c in sorted(p.iterdir())
                      if c.suffix.lower() in MEDIA_EXTS]
        elif p.exists():
            items.append(str(p))
        else:
            print(json.dumps({"input": raw, "ok": False,
                              "error": "not found"}), flush=True)
    return items


def process_one(item: str, model: str, formats: list[str], out_dir: Path,
                decoding: str, keep_audio: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="parakeet_") as td:
        work = Path(td)
        if is_url(item):
            raw, title = fetch_url_audio(item, work)
            name = slugify(title)
        else:
            raw = Path(item)
            title = raw.name
            name = slugify(raw.stem)
        wav = normalize_to_wav(raw, work / f"{name}.16k.wav")
        res = transcribe_wav(wav, name, model, formats, out_dir, decoding)
        if keep_audio:
            kept = out_dir / f"{name}.16k.wav"
            shutil.copy2(wav, kept)
            res["artifacts"]["wav"] = str(kept)
    preview = (res["text"][:280] + "…") if len(res["text"]) > 280 else res["text"]
    return {
        "input": item,
        "title": title,
        "name": name,
        "ok": True,
        "model": model,
        "chars": len(res["text"]),
        "words": len(res["text"].split()),
        "artifacts": res["artifacts"],
        "preview": preview,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Parakeet transcription")
    ap.add_argument("inputs", nargs="+", help="file(s), dir, or URL")
    ap.add_argument("--out", default="./out", help="output directory")
    ap.add_argument("--model", default=None, help="HF model id (overrides --v3)")
    ap.add_argument("--v3", action="store_true", help="use multilingual v3")
    ap.add_argument("--formats", default="txt,srt,json",
                    help="comma list: txt,srt,vtt,json or 'all'")
    ap.add_argument("--decoding", default="greedy", choices=["greedy", "beam"])
    ap.add_argument("--keep-audio", action="store_true",
                    help="also save the normalized 16k wav")
    args = ap.parse_args()

    model = args.model or (V3 if args.v3 else V2)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    out_dir = Path(args.out).expanduser().resolve()

    items = gather_inputs(args.inputs)
    if not items:
        sys.exit("error: no valid inputs")

    rc = 0
    summary = []
    for item in items:
        try:
            r = process_one(item, model, formats, out_dir, args.decoding,
                            args.keep_audio)
        except subprocess.CalledProcessError as e:
            r = {"input": item, "ok": False,
                 "error": (e.stderr or str(e))[-400:]}
            rc = 1
        except Exception as e:  # noqa: BLE001
            r = {"input": item, "ok": False, "error": str(e)}
            rc = 1
        print(json.dumps(r, ensure_ascii=False), flush=True)
        summary.append(r)

    (out_dir / "_last_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
