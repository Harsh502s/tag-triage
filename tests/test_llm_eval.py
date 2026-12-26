"""Phase 4 with a fake client: no network, no keys."""

import json
import urllib.error
from email.message import Message

import numpy as np
import pandas as pd
import pytest

from tagtriage import config, llm_eval

TOKENS = {"input": 10, "output": 5, "total": 15}


def runner(tmp_path, client, **kwargs):
    waits = []
    r = llm_eval.Runner(
        "fake",
        "m",
        client,
        tmp_path / "cache",
        tmp_path / "log.jsonl",
        sleep=waits.append,
        **kwargs,
    )
    return r, waits


def http_error(code, retry_after=None):
    headers = Message()
    if retry_after:
        headers["retry-after"] = retry_after
    return urllib.error.HTTPError("u", code, "m", headers, None)


def failing(*errors):
    queue = list(errors)

    def client(system, prompt):
        if queue:
            raise queue.pop(0)
        return "{}", TOKENS

    return client


def test_reply_is_cached_and_logged(tmp_path):
    r, _ = runner(tmp_path, failing())
    first = r.complete("s", "p")
    assert r.complete("s", "p") == first
    assert r.api_calls == 1
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("error", [http_error(400), http_error(429), http_error(429, "3600")])
def test_client_and_quota_errors_are_not_retried(tmp_path, error):
    r, waits = runner(tmp_path, failing(error))
    with pytest.raises(llm_eval.ProviderStop):
        r.complete("s", "p")
    assert r.api_calls == 1
    assert not waits


def test_short_retry_after_is_honoured(tmp_path):
    r, waits = runner(tmp_path, failing(http_error(429, "2")))
    r.complete("s", "p")
    assert r.api_calls == 2
    assert waits == [3.0]


def test_server_errors_back_off_and_are_capped(tmp_path):
    r, waits = runner(tmp_path, failing(*[http_error(503)] * 5))
    with pytest.raises(llm_eval.ProviderStop):
        r.complete("s", "p")
    assert r.api_calls == llm_eval.ATTEMPTS
    assert waits == [10, 20]


def test_parse_reply_keeps_only_shortlisted_tags():
    text = 'Sure: {"1": ["b", "nope", "a", "b"], "3": "a"}'
    assert llm_eval.parse_reply(text, [["a", "b"]] * 3) == [["b", "a"], None, None]
    assert llm_eval.parse_reply("garbage", [["a"]]) == [None]
    assert llm_eval.parse_reply('{\n  1: ["a"]\n}', [["a"]]) == [["a"]]


def test_set_metrics():
    y = np.array([[1, 1, 0], [0, 0, 1]], dtype=np.int8)
    pred = np.array([[1, 0, 0], [1, 0, 1]], dtype=np.int8)
    out = llm_eval.set_metrics(y, [[0], [0, 2]], pred)
    assert out["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["p@1"] == 0.5


def test_main_end_to_end_then_resumes_from_cache(tmp_path, monkeypatch):
    vocab = [f"t{i:02d}" for i in range(60)]
    rng = np.random.default_rng(0)
    tags = [[vocab[i]] for i in rng.integers(0, 60, 40)]
    part = pd.DataFrame({"text": [f"q{i}" for i in range(40)], "tags": tags})
    monkeypatch.setattr(llm_eval, "load", lambda name: (part, vocab))
    monkeypatch.setattr(llm_eval, "SAMPLE", 40)
    monkeypatch.setattr(llm_eval, "INTERVAL_S", {})
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    for name in ("linear", "knn", "transformer"):
        np.savez(
            tmp_path / f"scores_{name}.npz", val=rng.random((40, 60)), test=rng.random((40, 60))
        )

    def client(system, prompt):
        blocks = prompt.split("Candidate tags: ")[1:]
        answer = {str(i): [b.split(",")[0]] for i, b in enumerate(blocks, 1)}
        return json.dumps(answer), TOKENS

    def read():
        return json.loads((tmp_path / "reports" / "04_llm.json").read_text())

    clients = {"fake": ("m", client)}
    llm_eval.main(["--max-calls", "1"], clients)
    assert read()["llm"]["fake"]["rows_scored"] == 10
    llm_eval.main([], clients)
    out = read()["llm"]["fake"]
    assert (out["complete"], out["calls"], out["api_attempts_this_run"]) == (True, 4, 3)
    assert out["tokens"]["total"] == 60
    assert set(read()["same_rows"]) == {"tfidf_linear", "transformer"}
