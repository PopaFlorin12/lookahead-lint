# lookahead-lint

Finds time-series features that use the future, by cutting the future off and checking what changes.

![Accuracy on random walks: 50% with honest features and purged folds, 61% with shuffled folds, 81% with a centered average, 84% with both mistakes](docs/random_walk.png)

A random walk cannot be predicted, so an honest model scores about 50%. The same model reaches 81% when one rolling average is centered by mistake. On real prices that would look like a great strategy.

| Setup | Mean accuracy | Range over 20 random walks |
|---|---|---|
| Honest features, purged folds | 49.6% | 42.5% to 55.9% |
| Honest features, shuffled folds | 61.3% | 57.6% to 65.3% |
| Centered average, purged folds | 80.6% | 77.8% to 84.5% |
| Centered average, shuffled folds | 84.1% | 81.9% to 87.0% |

Reproduce it with `python examples/random_walk.py` (about one minute, no GPU).

## Use it in a test

```python
from lookahead import assert_no_lookahead

def test_features_are_causal():
    assert_no_lookahead(build_features, sample_data)
```

`build_features` takes a DataFrame sorted by time and returns a DataFrame of features. A failure names the column and the row:

```
LookaheadError: 1 feature(s) use the future:
  to_average: at 2026-01-01 12:55:00 the value is 0.00095 with the future present and nan with the
  future removed (reaches 24 rows before the cut)
```

## How it works

A feature at row *t* may depend only on rows up to *t*. The check keeps the first *k* rows and recomputes the features twice: once with the later rows removed, and once with them replaced by random rows. The first *k* results must not change. It repeats this at several cut points.

Replacing the future matters because some functions behave differently when data simply ends, which hides the leak.

It treats the function as a black box, so it also finds global normalisation, backward fill, interpolation, group maxima, and filters that depend on later rows.

## Folds for labels that look ahead

If the label is "return over the next 20 rows", the last 20 training rows already contain test prices. `PurgedSplit` drops them and never trains on the future. It works as a scikit-learn `cv`:

```python
from lookahead import PurgedSplit

cross_val_score(model, X, y, cv=PurgedSplit(n_splits=5, horizon=20))
```

## Limitations

- An empty result means no leak was found at the tested cuts, not a proof. A leak that appears only on rare rows needs more `cuts`.
- It checks features, not the raw data. A price that was corrected after the fact looks normal here.
- The function must be deterministic, and it runs 2 × `cuts` + 2 times, so use a sample of the data.
- `PurgedSplit` counts rows, not time, so the horizon must be a fixed number of rows.

## Develop

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest
```

Built with [Claude Code](https://claude.com/claude-code). MIT license.
