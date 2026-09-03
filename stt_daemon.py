#!/usr/bin/env python3
"""
stt_daemon — persistent Parakeet TDT 0.6B STT server (localhost:3212).

Holds the model resident in memory so /ava/stt and vanta-talk don't pay a
cold model-load per utterance (audit 2026-07-02: every STT call reloaded the
0.6B model from disk → multi-second tax). Mirrors the :3211 MLX pattern.

  POST /stt   body = raw audio bytes (any ffmpeg-decodable container)
              → {"text": "...", "ms": 812}
  GET  /health → {"ok": true, "ready": bool, "model": "..."}

ffmpeg-transcodes the incoming blob to 16k mono wav in a temp file, then runs
the resident model. Bounded to one inference at a time (MLX is not reentrant).
"""
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v2"
PORT = int(os.environ.get("STT_PORT", "3212"))
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

# parakeet_mlx.transcribe() shells out to `ffmpeg` on PATH internally; under a
# LaunchAgent the PATH is bare, so ensure homebrew is reachable (audit fix).
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", "")

# MLX GPU streams are thread-local — the model must be loaded AND run on the
# same single thread. So all inference happens on one dedicated worker; HTTP
# handlers submit jobs and block on a per-job Event (audit fix: was crashing
# with "no Stream(gpu,0) in current thread" under ThreadingHTTPServer).
_model = None
_load_err = None
_ready = threading.Event()
_jobs: "queue.Queue" = queue.Queue()


def _decode_to_wav(raw: bytes, wav: str):
    src = wav + ".in"
    with open(src, "wb") as f:
        f.write(raw)
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", wav],
        check=True, timeout=30,
    )
    os.unlink(src)


def _worker():
    global _model, _load_err
    try:
        import parakeet_mlx
        _model = parakeet_mlx.from_pretrained(MODEL_ID)
    except Exception as e:  # noqa: BLE001
        _load_err = str(e)
    _ready.set()
    while True:
        wav, holder, done = _jobs.get()
        try:
            result = _model.transcribe(wav)
            holder["text"] = (getattr(result, "text", "") or "").strip()
        except Exception as e:  # noqa: BLE001
            holder["error"] = str(e)
        finally:
            done.set()


def _transcribe(raw: bytes) -> str:
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "in.wav")
        _decode_to_wav(raw, wav)
        holder, done = {}, threading.Event()
        _jobs.put((wav, holder, done))
        if not done.wait(timeout=90):
            raise RuntimeError("inference timeout")
        if "error" in holder:
            raise RuntimeError(holder["error"])
        return holder.get("text", "")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._json(200, {"ok": _load_err is None, "ready": _model is not None,
                             "model": MODEL_ID, "error": _load_err})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/stt"):
            self._json(404, {"error": "not found"}); return
        if _model is None:
            self._json(503, {"error": f"model not ready: {_load_err or 'still loading'}"}); return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n else b""
            if not raw:
                self._json(400, {"error": "empty audio"}); return
            t0 = time.time()
            text = _transcribe(raw)
            self._json(200, {"text": text, "ms": int((time.time() - t0) * 1000)})
        except subprocess.CalledProcessError:
            self._json(400, {"error": "audio decode failed"})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)})


if __name__ == "__main__":
    threading.Thread(target=_worker, daemon=True).start()  # loads model + serves inference
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[stt-daemon] listening on http://127.0.0.1:{PORT} (model {MODEL_ID})", flush=True)
    srv.serve_forever()
