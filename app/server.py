"""Localhost demo server for the climate-stance classifier (stdlib http.server, no extra deps).

Run:  k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 app/server.py --run-dir runs/<run_id>
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import yaml

from stance.normalize import clean_text, detect_script
from stance.predict import load_run, predict_proba, resolve_device

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
FINAL_TEST = ROOT / "ml_pipeline" / "final_test.json"
MAX_CHARS = 5000
CLAIM = "Climate change and global warming is a serious concern."


def resolve_path(p: str | Path) -> Path:
    """Absolute path as given, else relative to cwd if it exists, else relative to the project root."""
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (ROOT / p).resolve()


def default_run_dir() -> str | None:
    """winner.run_dir from ml_pipeline/final_test.json, or None if absent/unreadable."""
    try:
        return json.loads(FINAL_TEST.read_text(encoding="utf-8"))["winner"]["run_dir"]
    except (OSError, KeyError, TypeError, ValueError):
        return None


class Predictor:
    """Model loaded once; predict() is serialized with a lock (one CPU model, many threads)."""

    def __init__(self, run_dir: Path, device: str) -> None:
        cfg = yaml.safe_load((run_dir / "train_config.yaml").read_text(encoding="utf-8")) or {}
        self.device = resolve_device(device)
        self.model, self.tokenizer, self.labels = load_run(run_dir, self.device)
        self.max_len = int(cfg.get("max_len_infer", 128))
        self.batch_size = int(cfg.get("eval_batch_size", 32))
        self.info = {
            "model_name": cfg.get("model_name", "unknown"),
            "run_id": run_dir.name,
            "labels": list(self.labels),
            "train_langs": list(cfg.get("train_langs") or []),
            "device": str(self.device),
            "claim": CLAIM,
        }
        self._lock = threading.Lock()

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        with self._lock:
            probs = predict_proba(self.model, self.tokenizer, [cleaned], max_len=self.max_len,
                                  batch_size=self.batch_size, device=self.device)[0]
        return {
            "label": self.labels[int(probs.argmax())],
            "probs": {lab: round(float(p), 4) for lab, p in zip(self.labels, probs)},
            "script": detect_script(cleaned),
        }


def make_handler(predictor: Predictor):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(200, predictor.info)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/api/predict":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"error": "body must be JSON: {\"text\": \"...\"}"})
                return
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not text.strip():
                self._json(400, {"error": "text is empty"})
                return
            if len(text) > MAX_CHARS:
                self._json(400, {"error": f"text longer than {MAX_CHARS} characters"})
                return
            self._json(200, predictor.predict(text))

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Climate-stance demo server")
    default_run = default_run_dir()
    ap.add_argument("--run-dir", default=default_run, required=default_run is None,
                    help="run directory with the HF checkpoint (default: winner in final_test.json)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cpu", help="cpu (default), cuda, or auto")
    args = ap.parse_args()

    run_dir = resolve_path(args.run_dir)
    if not (run_dir / "config.json").exists():
        ap.error(f"no checkpoint (config.json) in {run_dir}")
    torch.set_grad_enabled(False)
    print(f"Loading {run_dir.name} on {args.device} ...", flush=True)
    predictor = Predictor(run_dir, args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(predictor))
    print(f"Serving on http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
