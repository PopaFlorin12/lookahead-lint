"""Cross-validation for labels that look ahead."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise

import numpy as np


class PurgedSplit:
    """Walk-forward folds that leave out the training rows whose label is only known inside the test fold.

    With a label such as "return over the next 20 rows", the last 20 training rows already contain test prices.
    Works wherever scikit-learn accepts a `cv` object.
    """

    def __init__(self, n_splits: int = 5, *, horizon: int) -> None:
        if n_splits < 1 or horizon < 0:
            raise ValueError("n_splits must be at least 1 and horizon at least 0")
        self.n_splits, self.horizon = n_splits, horizon

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rows = len(X)
        edges = np.linspace(0, rows, self.n_splits + 2).astype(int)
        if edges[1] - self.horizon < 1 or len(np.unique(edges)) != len(edges):
            raise ValueError(f"{rows} rows are too few for {self.n_splits} folds and a horizon of {self.horizon}")
        for start, stop in pairwise(edges[1:]):
            yield np.arange(0, start - self.horizon), np.arange(start, stop)
