import re
from difflib import SequenceMatcher as SM

import pandas as pd
import pandasgraph as pg
import pyarrow as pa
import pyarrow.compute as pc
from pandas.api.types import is_string_dtype


def similarity_map(df, col1, col2):
    """Create a similarity map between two columns of strings, returning a dataframe with integer ids and components"""
    values = pd.concat([df[col1], df[col2]], ignore_index=True)
    mapper, values = pd.factorize(values)
    mapper = pd.Series(values).reset_index(name="id")

    compare = pd.merge(
        df[[col1, col2]],
        mapper.rename(columns={"index": "from"}),
        left_on=col1,
        right_on="id",
        how="left",
    )
    compare = pd.merge(
        compare,
        mapper.rename(columns={"index": "to"}),
        left_on=col2,
        right_on="id",
        how="left",
    )

    compare = compare.drop(columns=["id_x", "id_y"])

    components = pg.PandasGraph(compare["from"], compare["to"]).components()

    mapper = pd.merge(
        mapper,
        components.to_frame("group"),
        left_index=True,
        right_index=True,
    )
    return mapper.sort_values("group").set_index("id", append=False)["group"]


def _upper_count(s: pd.Series) -> pd.Series:
    """Count the number of uppercase letters in a string series"""
    return s.str.count("[A-Z]")


def _diacritic_count(s: pd.Series) -> pd.Series:
    """Count the number of diacritic letters in a string series"""
    return s.str.count("[À-ž]")


def _special_count(s: pd.Series) -> pd.Series:
    """Count the number of special characters in a string series"""
    return s.str.count(r"[!-\/:-@[-`{-~]")


def match_score(df, upper_weight=3, diacritic_weight=4, special_weight=2):
    """Create a score for string matching based on length, number of uppercase letters and diacritics"""
    diacritics = _diacritic_count(df) * diacritic_weight
    length = df.str.len()
    upper = _upper_count(df) * upper_weight
    special = _special_count(df) * special_weight
    return length + upper + diacritics + special


def similarity(df, text: str, to_match: str) -> pd.Series:
    """Compute similarity ratio two columns in a dataframe"""

    mask = (df[text].notna()) & (df[to_match].notna())
    lower_mask = (df[text].str.lower()) != (df[to_match].str.lower())
    to_compare = df.loc[(mask) & (lower_mask), [text, to_match]]

    # 1.0 when a value is missing or strings only differ by case
    ratio = pd.Series(1.0, index=df.index, dtype="float64")
    ratio.loc[to_compare.index] = [
        SM(None, a, b).ratio() for a, b in zip(to_compare[text], to_compare[to_match])
    ]
    return ratio


def drop_prefix(
    df: pd.Series,
    prefix: list[str],
    capitalize: bool = True,
    strip_first_space: bool = False,
) -> pd.Series:
    """Drop a prefix from a pandas Series of strings"""

    s = pa.array(df, from_pandas=True)
    pat = pattern_from_list(prefix, capitalize=capitalize)

    array = pc.split_pattern_regex(s, pat, max_splits=1)
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    res = array.to_pandas(types_mapper=pd.ArrowDtype)
    res.index = df.index

    suffix = res.loc[res.list.len() > 1].list[1]
    suffix = suffix.str[1:]
    suffix = suffix.reindex(res.index)

    # if prefix is not found, return original string
    suffix = suffix.fillna(df)

    if strip_first_space:
        suffix = suffix.str.strip()
    return suffix


def pattern_from_list(strings: list[str], capitalize=False) -> str:
    """Create a regex pattern from a list of strings, sorted by length in descending order.
    This is useful for matching prefixes in a string."""
    if not isinstance(strings, list):
        raise TypeError("strings must be a list of strings")

    if capitalize:
        escaped = [re.escape(p) for p in sorted(strings, key=len, reverse=True)]
        lower = [re.escape(p.lower()) for p in sorted(strings, key=len, reverse=True)]
        escaped.extend(lower)
        escaped = list(set(escaped))
        escaped.sort(key=len, reverse=True)
    else:
        escaped = [re.escape(p) for p in sorted(strings, key=len, reverse=True)]
    return rf"^({'|'.join(escaped)})"


def concatenate_similar(
    df: pd.DataFrame,
    col1: str,
    col2: str,
    separator: str = "/",
    prefix: list[str] | None = None,
    threshold: float = 0.8,
    upper_weight: float = 3,
    diacritic_weight: float = 4,
    special_weight: float = 2,
):
    """Return a unified string, if strings are equal or one is None, return the other value, if strings are similar return the one with best score, else concatenate strings with separator

    Args:
        - df: Dataframe with two columns to compare
        - col1: first column to compare
        - col2: second column to compare
        - separator: separator to use if strings are not similar
        - prefix: optional list of prefixes to drop before comparing strings
        - threshold: similarity threshold to consider strings as similar (based on SequenceMatcher ratio)
        - upper_weight: weight for upper case letters in similarity score
        - diacritic_weight: weight for diacritic letters in similarity score
        - special_weight: weight for special characters in similarity score

    Returns:
        - a pd.Series with the unified string"""

    if not is_string_dtype(df[col1]) or not is_string_dtype(df[col2]):
        raise TypeError("Both columns must be of string type")

    res = df.loc[
        (df[col1] != df[col2]) & (df[col1].notna()) & (df[col2].notna()),
        [col1, col2],
    ].copy()

    if prefix is not None:
        res["_col1_pfx"] = drop_prefix(res[col1], prefix, True)
        res["_col2_pfx"] = drop_prefix(res[col2], prefix, True)
        _col1, _col2 = "_col1_pfx", "_col2_pfx"

    else:
        _col1, _col2 = col1, col2

    res["ratio"] = similarity(res, _col1, _col2)
    res = res.loc[res["ratio"].between(threshold, 1.0, inclusive="both")]
    res = res.sort_values("ratio", ascending=False)

    # group names by group (similar names are in the same group) and add a score
    if res.empty:
        mapper = pd.DataFrame({"id": pd.Series(dtype=df[col1].dtype), "group": pd.Series(dtype="int64")})
    else:
        mapper = similarity_map(res, _col1, _col2).reset_index()

    # copy full name to mapper
    if prefix is not None:
        subset = res[[_col1, col1]].drop_duplicates(subset=_col1)
        mapper = pd.merge(mapper, subset, left_on="id", right_on=_col1, how="left")
        subset = res[[_col2, col2]].drop_duplicates(subset=_col2)
        mapper = pd.merge(mapper, subset, left_on="id", right_on=_col2, how="left")

        mapper["_name"] = mapper[col1]
        mapper.loc[mapper["_name"].isna(), "_name"] = mapper[col2]
        mapper = mapper[["id", "group", "_name"]].copy()
    else:
        # without prefix, the compared strings are the full names
        mapper["_name"] = mapper["id"]

    mapper["score"] = match_score(
        mapper["id"],
        upper_weight=upper_weight,
        diacritic_weight=diacritic_weight,
        special_weight=special_weight,
    )
    mapper = mapper.sort_values(["group", "score"], ascending=False)

    mapper.loc[mapper["group"] == mapper["group"].shift(1), "_name"] = pd.NA
    mapper["_name"] = mapper["_name"].ffill()

    res = pd.merge(
        res.reset_index(names="_id"),
        mapper[["id", "_name"]],
        left_on=_col1,
        right_on="id",
        how="left",
    )

    res = res.set_index("_id")

    result = df[[col1, col2]].copy()
    result.loc[result[col1] == result[col2], "_name"] = result[col1]
    result.loc[(result[col1].isna()) & (result[col2].notna()), "_name"] = result[col2]
    result.loc[(result[col1].notna()) & (result[col2].isna()), "_name"] = result[col1]

    result.loc[result.index.isin(res.index), "_name"] = res["_name"]

    # concatenate columns if not similar or identical
    mask = (result["_name"].isna()) & (result[col1].notna()) & (result[col2].notna())
    _sep = " " + separator + " "
    result.loc[mask, "_name"] = result.loc[mask, col1] + _sep + result.loc[mask, col2]

    return result["_name"]
