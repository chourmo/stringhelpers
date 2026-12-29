"""Tests of concatenate_similar, drop_prefix and similarity."""

import pandas as pd
import pytest

import stringhelpers as sh


def frame(left: list, right: list) -> pd.DataFrame:
    return pd.DataFrame({"g": left, "d": right}, dtype="string[pyarrow]")


def values(s: pd.Series) -> list:
    return [None if pd.isna(x) else x for x in s]


# -------------------------------------------------------------------------------------
# concatenate_similar


@pytest.mark.parametrize("prefix", [None, ["Rue", "Avenue"]])
def test_similar_names_unified(prefix):
    df = frame(
        ["Rue de la Gare", "rue de la gare"], ["rue de la gare", "Rue de la Gare"]
    )
    # the name with the best score (upper case letters) is kept, on both rows
    assert values(sh.concatenate_similar(df, "g", "d", prefix=prefix)) == [
        "Rue de la Gare",
        "Rue de la Gare",
    ]


@pytest.mark.parametrize("prefix", [None, ["Rue", "Avenue"]])
def test_identical_missing_and_different(prefix):
    df = frame(
        ["Rue des Lilas", None, "Avenue Foch", None],
        ["Rue des Lilas", "Impasse Bleue", "Rue Victor Hugo", None],
    )
    assert values(sh.concatenate_similar(df, "g", "d", prefix=prefix)) == [
        "Rue des Lilas",
        "Impasse Bleue",
        "Avenue Foch / Rue Victor Hugo",
        None,
    ]


def test_accents_preferred():
    df = frame(["Place de l'Eglise"], ["Place de l'Église"])
    assert values(sh.concatenate_similar(df, "g", "d")) == ["Place de l'Église"]


def test_separator_and_index():
    df = frame(["Avenue Foch"], ["Rue Victor Hugo"])
    df.index = [42]
    res = sh.concatenate_similar(df, "g", "d", separator="|")
    assert res.index.tolist() == [42]
    assert values(res) == ["Avenue Foch | Rue Victor Hugo"]


def test_not_string_columns():
    df = pd.DataFrame({"g": [1], "d": [2]})
    with pytest.raises(TypeError):
        sh.concatenate_similar(df, "g", "d")


# -------------------------------------------------------------------------------------
# drop_prefix and similarity


def test_drop_prefix():
    s = pd.Series(
        ["Rue des Lilas", "avenue Foch", "Place Bellecour"], dtype="string[pyarrow]"
    )
    assert values(sh.drop_prefix(s, ["Rue", "Avenue"])) == [
        "des Lilas",
        "Foch",
        "Place Bellecour",
    ]


def test_similarity():
    df = frame(["Rue A", "abc", None], ["rue a", "xyz", "Rue B"])
    ratio = sh.similarity(df, "g", "d")
    # same text but case, and a missing value: 1.0
    assert ratio.tolist()[0] == 1.0
    assert ratio.tolist()[1] == 0.0
    assert ratio.tolist()[2] == 1.0
