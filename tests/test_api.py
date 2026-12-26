import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
onnx = pytest.importorskip("onnx")

from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from tagtriage.api import create_app
from tagtriage.monitor import Monitor
from tagtriage.review import ReviewStore

WORDS = ["[UNK]", "python", "keras", "never"]


def write_fake_model(path):
    """logits = sum over tokens of a per-word row, minus 2."""
    weights = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [0, 0, 20]], dtype=np.float32)
    constants = [
        numpy_helper.from_array(weights, "w"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "last"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "seq"),
        numpy_helper.from_array(np.array(2, dtype=np.float32), "bias"),
    ]
    nodes = [
        helper.make_node("Gather", ["w", "input_ids"], ["rows"]),
        helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "last"], ["mask3"]),
        helper.make_node("Mul", ["rows", "mask3"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "seq"], ["total"], keepdims=0),
        helper.make_node("Sub", ["total", "bias"], ["logits"]),
    ]
    value = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "fake",
        [value(n, TensorProto.INT64, ["batch", "seq"]) for n in ("input_ids", "attention_mask")],
        [value("logits", TensorProto.FLOAT, ["batch", 3])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path / "model.onnx")

    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))

    (path / "serving.json").write_text(
        json.dumps(
            {
                "tags": ["python", "keras", "never-auto"],
                "a": 1.0,
                "b": [0.0, 0.0, 0.0],
                "thresholds": [0.5, 0.5, 1.01],
                "max_length": 16,
                "reference": {"mean_confidence": 0.9, "review_rate": 0.2},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("MODEL_URL", "REVIEW_TOKEN", "RATE_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    write_fake_model(tmp_path)
    with TestClient(create_app(tmp_path, tmp_path / "review.db")) as c:
        yield c


def ask(client, title, body="some text"):
    return client.post("/tag", json={"title": title, "body": body})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "tags": 3}


def test_confident_question_is_tagged_and_not_queued(client):
    out = ask(client, "Python question").json()
    assert out["decision"] == "auto"
    assert out["tags"] == ["python"]
    assert out["confidence"] == pytest.approx(1 / (1 + np.exp(-4)), abs=1e-4)
    assert next(s["tag"] for s in out["suggestions"]) == "python"
    assert client.get("/review/items").json()["items"] == []


def test_body_is_part_of_the_input_and_truncation_applies(client):
    assert ask(client, "a", "keras").json()["tags"] == ["keras"]
    assert ask(client, "a", "word " * 40 + "keras").json()["decision"] == "review"


def test_threshold_above_one_never_auto(client):
    out = ask(client, "never").json()
    assert out["confidence"] > 0.99
    assert out["decision"] == "review"
    assert out["tags"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"title": "t"},
        {"title": "  ", "body": "b"},
        {"title": "t" * 301, "body": "b"},
        {"title": "t", "body": "b" * 30_001},
        {"title": "t", "body": 5},
    ],
)
def test_invalid_input(client, payload):
    assert client.post("/tag", json=payload).status_code == 422


def test_lone_surrogate_is_rejected(client):
    response = client.post(
        "/tag",
        content=b'{"title": "\\ud800", "body": "b"}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_oversized_and_unsized_requests(client):
    assert ask(client, "t", "b" * 250_000).status_code == 413
    assert client.post("/tag", content=iter([b"{}"])).status_code == 411


def test_review_and_correct(client):
    ask(client, "<img src=x onerror=alert(1)>")
    data = client.get("/review/items").json()
    item = data["items"][0]
    assert item["title"] == "<img src=x onerror=alert(1)>"
    url = f"/review/{item['id']}"
    assert client.post(url, json={"tags": ["<script>"]}).status_code == 422
    assert client.post(url, json={"tags": ["python"] * 6}).status_code == 422
    assert client.post(url, json={"tags": ["keras"]}).status_code == 200
    assert client.post(url, json={"tags": ["python"]}).status_code == 404
    assert client.post(f"/review/{2**70}", json={"tags": []}).status_code == 404
    assert client.get("/review/items").json()["items"] == []


def test_review_token(client, monkeypatch):
    ask(client, "hello")
    monkeypatch.setenv("REVIEW_TOKEN", "s3cret")
    assert client.post("/review/1", json={"tags": []}).status_code == 401
    ok = client.post("/review/1", json={"tags": []}, headers={"X-Review-Token": "s3cret"})
    assert ok.status_code == 200


def test_rate_limit(client):
    client.app.state.limit = 2
    assert [ask(client, "x").status_code for _ in range(3)] == [200, 200, 429]
    assert client.get("/health").status_code == 200


def test_page_is_served_with_csp(client):
    page = client.get("/review")
    assert "Tag review" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    script = client.get("/static/review.js")
    assert script.status_code == 200
    assert "innerHTML" not in script.text


def test_stats_flags_a_shift(client):
    assert client.get("/stats").json()["shifted"] is False
    client.app.state.limit = 1000
    for _ in range(50):
        ask(client, "unrelated")
    stats = client.get("/stats").json()
    assert stats["n"] == 50
    assert stats["review_rate"] == 1.0
    assert stats["shifted"] is True


def test_monitor_window_and_minimum():
    monitor = Monitor({"mean_confidence": 0.8, "review_rate": 0.0}, window=3, min_n=3)
    monitor.add(0.1, "review")
    monitor.add(0.8, "auto")
    assert monitor.stats()["shifted"] is False
    monitor.add(0.8, "auto")
    monitor.add(0.8, "auto")
    assert monitor.stats() | {"reference": None} == {
        "n": 3,
        "window": 3,
        "min_n": 3,
        "reference": None,
        "mean_confidence": 0.8,
        "review_rate": 0.0,
        "shifted": False,
    }


def test_review_store_is_bounded(tmp_path):
    store = ReviewStore(tmp_path / "r.db", max_items=3)
    for i in range(5):
        store.add(str(i), "b" * 9000, [], 0.1)
    items = store.pending()
    assert [x["title"] for x in items] == ["4", "3", "2"]
    assert len(items[0]["body"]) == 5000
    store.close()


def test_export_tiny_model(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tagtriage import config, export

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "data", "python", "question"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    source = tmp_path / "transformer"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(source)
    transformers.DistilBertForSequenceClassification(
        transformers.DistilBertConfig(
            vocab_size=len(words), dim=32, n_layers=1, n_heads=2, hidden_dim=64, num_labels=3
        )
    ).save_pretrained(source)
    for name in ("REPORTS", "ARTIFACTS", "PROCESSED"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    config.ARTIFACTS.mkdir()
    config.PROCESSED.mkdir()
    for name, rows in (("val", 3), ("test", 2)):
        frame = pd.DataFrame({"text": ["a data question " * (i + 1) for i in range(rows)]})
        frame.to_parquet(config.PROCESSED / f"{name}.parquet")

    target = tmp_path / "serving"
    export.main(["--source", str(source), "--target", str(target), "--max-length", "32"])

    out = json.loads((tmp_path / "reports" / "06_serving.json").read_text(encoding="utf-8"))
    assert out["rss_mb"] > 0 and out["latency_ms_p50"] > 0 and out["int8_onnx_mb"] > 0
    session = export.serving.session(target / "model.onnx")
    ids = np.ones((2, 7), dtype=np.int64)  # other batch and length than the export example
    assert session.run(["logits"], {"input_ids": ids, "attention_mask": ids})[0].shape == (2, 3)
    assert not (target / "serving.json").exists()
    assert json.loads((target / "export.json").read_text()) == {"max_length": 32}
    scores = np.load(config.ARTIFACTS / "scores_int8.npz")
    assert scores["val"].shape == (3, 3) and scores["test"].shape == (2, 3)
    assert out["rows_scored"] == 5
