"""Fill the results block of README.md from reports/."""

import json

from . import config

START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {
    "tfidf_linear": "TF-IDF + logistic regression",
    "knn_vote": "Nearest-neighbour vote",
    "transformer": "DistilBERT + asymmetric loss",
    "int8_served": "Same, int8 ONNX (served)",
}


def _load(name: str) -> dict:
    return json.loads((config.REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render() -> str:
    """Markdown for the results block."""
    data, base, tf = _load("01_data"), _load("02_baselines"), _load("03_transformer")
    llm, auto, serve = _load("04_llm"), _load("05_autonomy"), _load("06_serving")
    served = auto["models"]["int8_served"]
    test, ci = served["test"], served["test_ci95"]
    split = data["split_rows"]

    lines = [
        (
            f"**The served model auto-tags {_pct(test['coverage'])} of test questions at "
            f"{_pct(test['precision'])} precision** (95% interval: coverage "
            f"{_pct(ci['coverage'][0])} to {_pct(ci['coverage'][1])}, precision "
            f"{_pct(ci['precision'][0])} to {_pct(ci['precision'][1])}). "
            "The rest goes to review."
        ),
        "",
        (
            f"Data: {data['rows']:,} questions ({split['train']:,} train, {split['val']:,} "
            f"validation, {split['test']:,} test), {data['tags_predicted']} tags with at least "
            f"{data['min_train_examples']} training examples."
        ),
        "",
        "### Tagging quality (test set)",
        "",
        "| Model | P@1 | P@3 | PSP@3 | Micro-F1 | Macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    rows = {name: m["test"] for name, m in base["models"].items()}
    rows["transformer"] = tf["runs"][tf["chosen"]]["test"]
    for name, m in rows.items():
        lines.append(
            f"| {NAMES[name]} | {m['p@1']:.3f} | {m['p@3']:.3f} | {m['psp@3']:.3f} "
            f"| {m['micro_f1']:.3f} | {m['macro_f1']:.3f} |"
        )

    lines += [
        "",
        "### Autonomy (test set)",
        "",
        (
            "Thresholds are chosen on validation only. The last column picks the cut-off on the "
            "test set itself, so it is an upper reference and not something a deployed system gets."
        ),
        "",
        "| Model | Coverage | Precision | Coverage at 90%, cut-off read off test |",
        "|---|---|---|---|",
    ]
    for name, m in auto["models"].items():
        lines.append(
            f"| {NAMES[name]} | {_pct(m['test']['coverage'])} | {_pct(m['test']['precision'])} "
            f"| {_pct(m['test_read_off_90']['coverage'])} |"
        )
    lines += [
        "",
        f"An auto-tagged question gets {test['tags_per_auto_question']:.2f} tags on average.",
        "",
        "![precision against coverage](reports/05_precision_coverage.png)",
        "",
        "### LLM comparison (same test questions)",
        "",
        (
            f"The LLM picks from a {llm['shortlist']['size']}-tag shortlist "
            f"(recall {_pct(llm['shortlist']['sample_recall'])}) and reads the first "
            f"{llm['max_chars_per_question']:,} characters of each question."
        ),
        "",
        "| Model | Questions | Precision | Recall | Micro-F1 | Seconds per 10 | Tokens |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in llm["llm"].values():
        q = m["quality"]
        partial = "" if m["complete"] else " (partial, quota)"
        lines.append(
            f"| {m['model']}{partial} | {m['rows_scored']} | {q['precision']:.3f} "
            f"| {q['recall']:.3f} | {q['micro_f1']:.3f} "
            f"| {m['latency_s_per_call']['mean']:.2f} | {m['tokens']['total']:,} |"
        )
    for name, q in llm["same_rows"].items():
        lines.append(
            f"| {NAMES[name]} | {llm['sample']['rows']} | {q['precision']:.3f} "
            f"| {q['recall']:.3f} | {q['micro_f1']:.3f} | - | 0 |"
        )

    lines += [
        "",
        "### Served model",
        "",
        (
            f"int8 ONNX, {serve['int8_onnx_mb']:.0f} MB, {serve['rss_mb']:.0f} MB resident memory, "
            f"median {serve['latency_ms_p50']:.0f} ms per question on one thread "
            "(measured on a laptop, not on Render)."
        ),
    ]
    return "\n".join(lines)


def fill(text: str) -> str:
    """Replace whatever sits between the markers."""
    head, rest = text.split(START)
    tail = rest.split(END)[1]
    return f"{head}{START}\n{render()}\n{END}{tail}"


def main() -> None:
    """Rewrite README.md in place."""
    path = config.ROOT / "README.md"
    path.write_text(fill(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
