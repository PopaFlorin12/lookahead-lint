import numpy as np
import pytest

from lookahead import PurgedSplit


def test_no_training_label_reaches_into_the_test_fold():
    horizon = 20
    folds = list(PurgedSplit(4, horizon=horizon).split(np.zeros(1000)))
    assert len(folds) == 4
    for train, test in folds:
        assert train[-1] + horizon < test[0]
    assert np.array_equal(np.concatenate([test for _, test in folds]), np.arange(200, 1000))


def test_works_as_a_scikit_learn_splitter():
    linear = pytest.importorskip("sklearn.linear_model")
    from sklearn.model_selection import cross_val_score

    X = np.random.default_rng(0).normal(size=(300, 2))
    assert cross_val_score(linear.LinearRegression(), X, X[:, 0], cv=PurgedSplit(3, horizon=5)).min() > 0.99


def test_too_few_rows():
    with pytest.raises(ValueError, match="too few"):
        list(PurgedSplit(5, horizon=50).split(np.zeros(100)))
