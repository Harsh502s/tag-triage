"""Phase 6: export artifacts/transformer to int8 ONNX and measure it.

``python -m tagtriage.export`` writes model.onnx, tokenizer.json and export.json to
artifacts/serving, the int8 model's val and test logits to artifacts/scores_int8.npz, and
numbers to reports/06_serving.json. Then ``python -m tagtriage.autonomy`` fits calibration
and thresholds on those logits and writes serving.json.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import config, report, serving

SAMPLES = 100


def export(source: Path, target: Path, max_length: int, texts: list[str]) -> dict:
    """Write the int8 model and tokenizer; return sizes and drift from the torch model."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class Logits(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, attn_implementation="eager", dtype=torch.float32
    )
    wrapped = Logits(model.eval()).eval()
    target.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(target / "tokenizer.json"))

    example = tokenizer(["a short question", "another one here"], padding=True, return_tensors="pt")
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model_fp32.onnx"
        torch.onnx.export(
            wrapped,
            (example["input_ids"], example["attention_mask"]),
            str(full),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        # reduce_range: without it, int8 sums saturate on CPUs lacking VNNI and scores differ by host
        quantize_dynamic(
            full, target / "model.onnx", weight_type=QuantType.QInt8, reduce_range=True
        )
        full_mb = full.stat().st_size / 1e6

        small = serving.session(target / "model.onnx")
        diffs = []
        for text in texts[:20]:
            enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            with torch.no_grad():
                want = wrapped(enc["input_ids"], enc["attention_mask"]).numpy()
            feed = {k: enc[k].numpy() for k in ("input_ids", "attention_mask")}
            diffs.append(np.abs(small.run(["logits"], feed)[0] - want))

    return {
        "fp32_onnx_mb": round(full_mb, 2),
        "int8_onnx_mb": round((target / "model.onnx").stat().st_size / 1e6, 2),
        "tokenizer_mb": round((target / "tokenizer.json").stat().st_size / 1e6, 2),
        "int8_logit_abs_diff_mean": round(float(np.mean(np.concatenate(diffs))), 4),
        "int8_logit_abs_diff_max": round(float(np.max(np.concatenate(diffs))), 4),
    }


def score(directory: Path, max_length: int) -> int:
    """Save int8 logits for val and test, tokenized one by one as the API does."""
    from tokenizers import Tokenizer

    paths = {name: config.PROCESSED / f"{name}.parquet" for name in ("val", "test")}
    if not all(p.exists() for p in paths.values()):
        return 0
    import pandas as pd

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=max_length)
    model = serving.session(directory / "model.onnx", threads=0)
    scores = {}
    for name, path in paths.items():
        rows = []
        for text in pd.read_parquet(path, columns=["text"])["text"]:
            enc = tokenizer.encode(text)
            feed = {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            }
            rows.append(model.run(["logits"], feed)[0][0])
        scores[name] = np.stack(rows)
    np.savez_compressed(config.ARTIFACTS / "scores_int8.npz", **scores)
    return sum(len(v) for v in scores.values())


def measure(directory: Path, max_length: int, texts: list[str]) -> dict:
    """RSS and latency of the serving stack; run in a fresh process so torch is not counted."""
    import psutil
    from tokenizers import Tokenizer

    from . import api  # noqa: F401  (count the web stack in memory too)

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=max_length)
    model = serving.session(directory / "model.onnx")

    def run(text: str) -> float:
        start = time.perf_counter()
        enc = tokenizer.encode(text)
        model.run(
            ["logits"],
            {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            },
        )
        return (time.perf_counter() - start) * 1000

    run(texts[0])  # warm-up
    times = [run(t) for t in texts]
    longest = [run(" ".join(["data"] * max_length * 2)) for _ in range(10)]
    memory = psutil.Process().memory_info()
    return {
        "rss_mb": round(memory.rss / 1e6, 1),
        "peak_rss_mb": round(getattr(memory, "peak_wset", memory.rss) / 1e6, 1),
        "latency_ms_p50": round(float(np.percentile(times, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(times, 95)), 2),
        "latency_ms_max_length_p50": round(float(np.median(longest)), 2),
        "latency_samples": len(times),
        "threads": 1,
    }


def sample_texts() -> tuple[list[str], str]:
    """Validation questions if the data is built, else a placeholder."""
    path = config.PROCESSED / "val.parquet"
    if not path.exists():
        return ["How do I train a classifier in Python?"] * SAMPLES, "placeholder"
    import pandas as pd

    val = pd.read_parquet(path)
    return val["text"].sample(min(SAMPLES, len(val)), random_state=config.SEED).tolist(), "val"


def main(argv: list[str] | None = None) -> None:
    """Export, measure in a subprocess, write reports/06_serving.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=config.ARTIFACTS / "transformer")
    parser.add_argument("--target", type=Path, default=serving.model_dir())
    parser.add_argument("--max-length", type=int, help="default: MAX_LEN used in training")
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.measure:
        texts = json.loads(sys.stdin.read())
        print(json.dumps(measure(args.target, args.max_length, texts)))
        return

    if args.max_length is None:
        from .transformer import MAX_LEN

        args.max_length = MAX_LEN
    texts, origin = sample_texts()
    sizes = export(args.source, args.target, args.max_length, texts)
    meta = json.dumps({"max_length": args.max_length})
    (args.target / "export.json").write_text(meta, encoding="utf-8")
    scored = score(args.target, args.max_length)
    child = subprocess.run(
        [sys.executable, "-m", "tagtriage.export", "--measure"]
        + ["--target", str(args.target), "--max-length", str(args.max_length)],
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        check=True,
    )
    report.write(
        "06_serving",
        {
            "max_length": args.max_length,
            "latency_text_source": origin,
            "platform": sys.platform,
            "rows_scored": scored,
            **sizes,
            **json.loads(child.stdout.strip().splitlines()[-1]),
        },
    )


if __name__ == "__main__":
    main()
