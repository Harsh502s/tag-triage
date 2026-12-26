"""Load the ONNX model directory and turn one question into a tagging decision."""

import json
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import config

FILES = ("model.onnx", "tokenizer.json", "serving.json")


def model_dir() -> Path:
    """MODEL_DIR if set, else artifacts/serving."""
    return Path(os.environ.get("MODEL_DIR") or config.ARTIFACTS / "serving")


def fetch(directory: Path, url: str | None) -> None:
    """Download any missing model file from <url>/<name>."""
    if not url:
        return
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = directory / name
        if not target.exists():
            part = directory / (name + ".part")
            urllib.request.urlretrieve(f"{url.rstrip('/')}/{name}", part)
            part.replace(target)


def session(path: Path, threads: int = 1) -> ort.InferenceSession:
    """CPU session tuned for low memory (Render free has 512 MB); 0 threads means all."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Tagger:
    """Calibrated multi-label predictions with per-tag auto thresholds."""

    def __init__(self, directory: Path):
        cfg = json.loads((directory / "serving.json").read_text(encoding="utf-8"))
        self.tags: list[str] = cfg["tags"]
        self.a = np.asarray(cfg["a"], dtype=np.float64)
        self.b = np.asarray(cfg["b"], dtype=np.float64)
        self.thresholds = np.asarray(cfg["thresholds"], dtype=np.float64)
        self.reference: dict = cfg["reference"]
        if self.thresholds.shape != (len(self.tags),):
            raise ValueError("serving.json needs one threshold per tag")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=cfg["max_length"])
        self.session = session(directory / "model.onnx")
        # One inference at a time keeps peak memory flat under concurrent requests.
        self.lock = threading.Lock()

    def predict(self, text: str) -> dict:
        """Tag one question; text is title, blank line, body."""
        enc = self.tokenizer.encode(text)
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        with self.lock:
            logits = self.session.run(["logits"], feed)[0][0]
        z = np.clip(self.a * logits + self.b, -50, 50)
        p = 1 / (1 + np.exp(-z))
        order = np.argsort(-p, kind="stable")
        tags = [self.tags[i] for i in order if p[i] >= self.thresholds[i]]
        return {
            "tags": tags,
            "suggestions": [{"tag": self.tags[i], "p": round(float(p[i]), 4)} for i in order[:5]],
            "confidence": round(float(p.max()), 4),
            "decision": "auto" if tags else "review",
        }
