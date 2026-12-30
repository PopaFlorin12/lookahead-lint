"""Compare features computed on all the data with features computed as if the future had not happened yet.

A feature at row t may only depend on rows 0..t. So for a cut after row t, the rows up to t must come out the
same whether the later rows are present, missing or replaced by other values. Any difference is a leak.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

FeatureFunction = Callable[[pd.DataFrame], pd.DataFrame]


class LookaheadError(AssertionError):
    """At least one feature uses rows that come after it."""


@dataclass(frozen=True)
class Leak:
    column: str
    row: object  # index label of the first wrong row found
    with_future: object
    without_future: object
    rows_back: int  # how far before the cut the difference reaches; 0 means only the newest known row
    method: str  # "removed" or "scrambled"

    def __str__(self) -> str:
        return (f"{self.column}: at {self.row} the value is {self.with_future} with the future present and "
                f"{self.without_future} with the future {self.method} (reaches {self.rows_back} rows before the cut)")


def _scramble_future(data: pd.DataFrame, cut: int, rng: np.random.Generator) -> pd.DataFrame:
    """Same shape and index, but every row after the cut is replaced by a random row, with numbers rescaled."""
    future = data.iloc[rng.integers(0, len(data), len(data) - cut)].copy()
    for name in future.select_dtypes("number").columns:
        if not pd.api.types.is_bool_dtype(future[name]):
            future[name] = future[name].astype(float) * rng.uniform(0.5, 2.0, len(future))
    future.index = data.index[cut:]
    changed = pd.concat([data.iloc[:cut], future])
    changed.index = data.index
    return changed


def _differs(full: pd.Series, limited: pd.Series, rtol: float, atol: float) -> np.ndarray:
    both_missing = full.isna().to_numpy() & limited.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(full) and pd.api.types.is_numeric_dtype(limited):
        same = np.isclose(full.to_numpy(float, na_value=np.nan), limited.to_numpy(float, na_value=np.nan),
                          rtol=rtol, atol=atol)
    else:
        same = full.astype(object).to_numpy() == limited.astype(object).to_numpy()
    return ~(same | both_missing)


def _compute(features: FeatureFunction, data: pd.DataFrame) -> pd.DataFrame:
    result = features(data.copy())
    if isinstance(result, pd.Series):
        result = result.to_frame(result.name or "feature")
    if not isinstance(result, pd.DataFrame):
        raise TypeError(f"the feature function returned {type(result).__name__}, expected a DataFrame")
    if not result.columns.is_unique:
        raise ValueError("the feature function returned duplicate column names")
    return result


def find_lookahead(
    features: FeatureFunction,
    data: pd.DataFrame,
    *,
    cuts: int | Iterable[int] = 8,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    seed: int = 0,
) -> list[Leak]:
    """Return one Leak per leaking column, the one that reaches furthest back. An empty list means none was found.

    `data` must be sorted by a unique time index. `cuts` is how many places to cut at, or the exact row counts to
    keep. The function must be deterministic. Rows it drops (for example with dropna) are compared by index label.
    """
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("data needs a unique index sorted by time")
    if len(data) < 10:
        raise ValueError("data needs at least 10 rows")
    if isinstance(cuts, int):
        if cuts < 1:
            raise ValueError("cuts must be at least 1")
        cuts = np.unique(np.linspace(len(data) * 0.4, len(data) - 1, cuts).astype(int))
    cuts = [int(c) for c in cuts]
    if not cuts or not all(0 < c < len(data) for c in cuts):
        raise ValueError("every cut must keep at least one row and remove at least one")

    full = _compute(features, data)
    if not full.index.isin(data.index).all():
        raise ValueError("the feature index must come from the data index")
    pd.testing.assert_frame_equal(full, _compute(features, data), obj="two runs on the same data")
    rng = np.random.default_rng(seed)
    worst: dict[str, Leak] = {}
    for cut in cuts:
        known = data.index[:cut]
        for method, limited_data in (("removed", data.iloc[:cut]), ("scrambled", _scramble_future(data, cut, rng))):
            limited = _compute(features, limited_data)
            for column in full.columns.union(limited.columns, sort=False):
                missing = pd.Series(np.nan, index=known, dtype=object)
                a = full[column].reindex(known) if column in full else missing
                b = limited[column].reindex(known) if column in limited else missing
                wrong = np.flatnonzero(_differs(a, b, rtol, atol))
                if not wrong.size:
                    continue
                back = cut - 1 - int(wrong[0])
                if str(column) not in worst or back > worst[str(column)].rows_back:
                    worst[str(column)] = Leak(str(column), known[wrong[0]], a.iloc[wrong[0]], b.iloc[wrong[0]],
                                              back, method)
    return sorted(worst.values(), key=lambda leak: -leak.rows_back)


def assert_no_lookahead(features: FeatureFunction, data: pd.DataFrame, **options) -> None:
    """For a test suite: raise LookaheadError that names every leaking column."""
    leaks = find_lookahead(features, data, **options)
    if leaks:
        raise LookaheadError(f"{len(leaks)} feature(s) use the future:\n" + "\n".join(f"  {leak}" for leak in leaks))
