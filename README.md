# stringhelpers

Helpers to compare and merge columns of names with pandas, such as two spellings
of the same street.

```python
import pandas as pd
import stringhelpers as sh

df = pd.DataFrame(
    {
        "a": ["Rue de la Gare", "Avenue Foch", "Rue Haute", None],
        "b": ["rue de la gare", "Bd Foch Nord", "Rue Haute", "Impasse X"],
    }
)

sh.concatenate_similar(df, "a", "b").tolist()
# ['Rue de la Gare', 'Avenue Foch / Bd Foch Nord', 'Rue Haute', 'Impasse X']

sh.similarity(df, "a", "b").round(2).tolist()
# [1.0, 0.43, 1.0, 1.0]

sh.drop_prefix(df["b"].dropna(), ["Rue", "Impasse"]).tolist()
# ['de la gare', 'Bd Foch Nord', 'Haute', 'X']
```

- `concatenate_similar(df, col1, col2)`: one name per row. Equal or missing
  values give the other one; similar names (`threshold`, 0.8 by default) give
  the one with the best score (length, capitals, accents); different names are
  joined with `separator`. `prefix` drops prefixes before comparing.
- `similarity(df, col1, col2)`: ratio of `difflib.SequenceMatcher` by row, 1
  when a value is missing or the strings only differ by case.
- `drop_prefix(series, prefix)`: removes the first matching prefix and the
  character after it. With `capitalize=True` (default) the lower case form of
  each prefix is matched too.

## Installation

Published on the `https://prefix.dev/urbandev` conda channel.
