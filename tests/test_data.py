import pandas as pd
import pytest

from tagtriage.data import clean, split, vocabulary


def raw(rows):
    return pd.DataFrame(rows, columns=["Head", "Body", "Tags"])


def test_clean_enforces_contract_and_dedupes():
    df, dropped = clean(
        raw(
            [
                ["T", "Body text", "['r']"],
                ["t", "body   text", "['r']"],
                ["T2", " ", "['r']"],
                ["T3", "b", "['a','b','c','d','e','f']"],
                [None, "b", "['r']"],
            ]
        )
    )
    assert len(df) == 1
    assert dropped == {"missing_value": 1, "contract": 2, "duplicate": 1}


def test_clean_rejects_missing_column():
    with pytest.raises(ValueError):
        clean(pd.DataFrame({"Head": ["x"]}))


def test_split_is_fixed_and_disjoint():
    df = pd.DataFrame({"tags": [["a"], ["b"]] * 100})
    first, second = split(df), split(df)
    ids = [set(first[k].index) for k in ("train", "val", "test")]
    assert [len(i) for i in ids] == [160, 20, 20]
    assert set().union(*ids) == set(df.index)
    assert set(first["test"].index) == set(second["test"].index)


def test_vocabulary_uses_min_count():
    assert vocabulary(pd.DataFrame({"tags": [["a", "b"], ["a"]]}), min_count=2) == ["a"]
