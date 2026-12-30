import numpy as np
import pandas as pd
import pytest

from lookahead import LookaheadError, assert_no_lookahead, find_lookahead

INDEX = pd.date_range("2026-01-01", periods=300, freq="min")


@pytest.fixture
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({"close": 100 + rng.normal(size=300).cumsum(), "volume": rng.integers(1, 90, 300),
                         "side": rng.choice(["buy", "sell"], 300)}, index=INDEX)


def frame(function):
    return lambda d: pd.DataFrame({"x": function(d)}, index=d.index)


CAUSAL = {
    "lag": lambda d: d.close.shift(1),
    "rolling mean": lambda d: d.close.rolling(20).mean(),
    "ewm": lambda d: d.close.ewm(span=10).mean(),
    "expanding z-score": lambda d: (d.close - d.close.expanding().mean()) / d.close.expanding().std(),
    "forward fill": lambda d: d.close.where(d.volume > 40).ffill(),
    "text": lambda d: d.side.shift(1),
    "time of day": lambda d: d.index.minute,
}
LEAKY = {
    "negative shift": lambda d: d.close.shift(-1),
    "centered rolling": lambda d: d.close.rolling(5, center=True).mean(),
    "global z-score": lambda d: (d.close - d.close.mean()) / d.close.std(),
    "backward fill": lambda d: d.close.where(d.volume > 40).bfill(),
    "interpolation": lambda d: d.close.where(d.volume > 40).interpolate(),
    "global rank": lambda d: d.close.rank(pct=True),
    "daily max": lambda d: d.close.groupby(d.index.floor("60min")).transform("max"),
    "text from the future": lambda d: d.side.shift(-1),
    "missing only at the end": lambda d: d.close.shift(-3).isna(),
}


@pytest.mark.parametrize("name", CAUSAL)
def test_causal_features_pass(prices, name):
    assert find_lookahead(frame(CAUSAL[name]), prices) == []


@pytest.mark.parametrize("name", LEAKY)
def test_leaky_features_are_found(prices, name):
    assert [leak.column for leak in find_lookahead(frame(LEAKY[name]), prices)] == ["x"]


def test_reports_how_far_back_a_leak_reaches(prices):
    assert find_lookahead(frame(lambda d: d.close.shift(-7)), prices)[0].rows_back == 6


def test_only_the_leaking_column_is_named(prices):
    def features(d):
        return pd.DataFrame({"good": d.close.diff(), "bad": d.close.shift(-1)})

    with pytest.raises(LookaheadError, match="bad") as error:
        assert_no_lookahead(features, prices)
    assert "good" not in str(error.value)
    assert_no_lookahead(lambda d: features(d)[["good"]], prices)


def test_a_filter_that_depends_on_the_future_is_found(prices):
    assert find_lookahead(lambda d: d[["close"]][d.close > d.close.median()], prices)


def test_dropped_warm_up_rows_are_fine(prices):
    assert find_lookahead(lambda d: d[["close"]].rolling(10).mean().dropna(), prices) == []


def test_scrambling_finds_a_leak_that_removal_hides(prices):
    """The feature protects itself when the next row is missing, so cutting the data alone would not show it."""
    leaks = find_lookahead(frame(lambda d: d.close.shift(-1).where(d.index < INDEX[250]).fillna(0)), prices, cuts=[100])
    assert leaks

    def shy(d):
        return pd.DataFrame({"x": d.close.shift(-1) if len(d) == 300 else d.close.shift(-1).ffill()})

    assert find_lookahead(shy, prices, cuts=[100])


def test_input_is_not_modified(prices):
    before = prices.copy()

    def rude(d):
        d["close"] = 0.0
        return d[["close"]]

    find_lookahead(rude, prices)
    pd.testing.assert_frame_equal(prices, before)


def test_random_functions_are_refused(prices):
    rng = np.random.default_rng()
    with pytest.raises(AssertionError, match="two runs"):
        find_lookahead(frame(lambda d: rng.normal(size=len(d))), prices)


@pytest.mark.parametrize("bad", [
    lambda d: d.iloc[::-1], lambda d: pd.concat([d, d]).sort_index(), lambda d: d.iloc[:5],
])
def test_unusable_data_is_refused(prices, bad):
    with pytest.raises(ValueError):
        find_lookahead(frame(lambda d: d.close), bad(prices))


@pytest.mark.parametrize("cuts", [0, [], [0], [300]])
def test_unusable_cuts_are_refused(prices, cuts):
    with pytest.raises(ValueError):
        find_lookahead(frame(lambda d: d.close), prices, cuts=cuts)
