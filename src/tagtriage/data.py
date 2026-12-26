"""Phase 1: fetch, validate, dedupe and split the scraped questions."""

import ast
import hashlib
import urllib.request
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config, report


def fetch() -> None:
    """Download the raw CSV once and check it is the expected file."""
    if not config.RAW.exists():
        config.RAW.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.SOURCE_URL, config.RAW)
    digest = hashlib.sha256(config.RAW.read_bytes()).hexdigest()
    if digest != config.SOURCE_SHA256:
        raise ValueError(f"unexpected raw data: sha256 {digest}")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (text, tags) rows that meet the contract, plus counts of dropped rows."""
    missing = {"Head", "Body", "Tags"} - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = raw.dropna(subset=["Head", "Body", "Tags"])
    dropped = {"missing_value": len(raw) - len(df)}

    df = pd.DataFrame(
        {
            "title": df["Head"].str.strip(),
            "body": df["Body"].str.strip(),
            "tags": df["Tags"].map(lambda s: sorted(set(ast.literal_eval(s)))),
        }
    )
    ok = df["title"].ne("") & df["body"].ne("") & df["tags"].map(len).between(1, config.MAX_TAGS)
    dropped["contract"] = int((~ok).sum())
    df = df[ok]

    df["text"] = df["title"] + "\n\n" + df["body"]
    key = df["text"].str.lower().str.split().str.join(" ")
    dup = key.duplicated()
    dropped["duplicate"] = int(dup.sum())
    return df[~dup].reset_index(drop=True), dropped


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Fixed 80/10/10 split, stratified on each question's rarest tag."""
    counts = Counter(t for tags in df["tags"] for t in tags)
    strata = df["tags"].map(lambda tags: min(tags, key=lambda t: (counts[t], t)))
    sizes = strata.map(strata.value_counts())
    strata = strata.where(sizes >= 20, "_rare")
    train, rest = train_test_split(df, test_size=0.2, random_state=config.SEED, stratify=strata)
    val, test = train_test_split(
        rest, test_size=0.5, random_state=config.SEED, stratify=strata.loc[rest.index]
    )
    return {"train": train, "val": val, "test": test}


def vocabulary(train: pd.DataFrame, min_count: int = config.MIN_TRAIN) -> list[str]:
    """Tags with at least min_count training questions, chosen from train only."""
    counts = Counter(t for tags in train["tags"] for t in tags)
    return sorted(t for t, n in counts.items() if n >= min_count)


def load(name: str) -> tuple[pd.DataFrame, list[str]]:
    """Read a saved split and the tag vocabulary."""
    df = pd.read_parquet(config.PROCESSED / f"{name}.parquet")
    df["tags"] = df["tags"].map(list)
    vocab = (config.PROCESSED / "vocab.txt").read_text(encoding="utf-8").split()
    return df, vocab


def main() -> None:
    """Build data/processed and reports/01_data.json."""
    fetch()
    raw = pd.read_csv(config.RAW)
    df, dropped = clean(raw)
    splits = split(df)
    vocab = vocabulary(splits["train"])

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(config.PROCESSED / f"{name}.parquet", index=False)
    (config.PROCESSED / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")

    known = set(vocab)
    report.write(
        "01_data",
        {
            "source_commit": config.SOURCE_COMMIT,
            "raw_rows": len(raw),
            "dropped": dropped,
            "rows": len(df),
            "split_rows": {k: len(v) for k, v in splits.items()},
            "distinct_tags": len({t for tags in df["tags"] for t in tags}),
            "min_train_examples": config.MIN_TRAIN,
            "tags_predicted": len(vocab),
            "tag_instances_covered": round(
                sum(t in known for tags in df["tags"] for t in tags)
                / sum(len(tags) for tags in df["tags"]),
                4,
            ),
            "rows_without_predicted_tag": {
                k: int(sum(not known.intersection(t) for t in v["tags"])) for k, v in splits.items()
            },
        },
    )


if __name__ == "__main__":
    main()
