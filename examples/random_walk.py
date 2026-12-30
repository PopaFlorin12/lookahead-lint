"""Four ways to "predict" a random walk. There is nothing to predict, so an honest score is about 50%.

Run: python examples/random_walk.py   (writes docs/random_walk.png and prints the table)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score

from lookahead import PurgedSplit, find_lookahead

ROWS, HORIZON, WALKS = 2000, 20, 20


def prices(seed: int) -> pd.DataFrame:
    steps = np.random.default_rng(seed).normal(0, 0.001, ROWS)
    return pd.DataFrame({"close": 100 * np.exp(steps.cumsum())}, index=pd.date_range("2026-01-01", periods=ROWS, freq="min"))


def honest(data: pd.DataFrame) -> pd.DataFrame:
    close = data.close
    return pd.DataFrame({
        "return_1": close.pct_change(),
        "return_20": close.pct_change(20),
        "volatility": close.pct_change().rolling(20).std(),
        "to_average": close / close.rolling(50).mean() - 1,
    })


def centered(data: pd.DataFrame) -> pd.DataFrame:
    """One easy mistake: center=True makes the average include the next 25 rows."""
    return honest(data).assign(to_average=data.close / data.close.rolling(51, center=True).mean() - 1)


def score(features, seed: int, cv) -> float:
    data = prices(seed)
    future = data.close.shift(-HORIZON) / data.close - 1
    table = features(data).assign(up=(future > 0).astype(int))[future.notna()].dropna()
    model = RandomForestClassifier(60, min_samples_leaf=5, random_state=0, n_jobs=4)
    return cross_val_score(model, table.drop(columns="up"), table.up, cv=cv).mean()


def main() -> None:
    purged, shuffled = PurgedSplit(4, horizon=HORIZON), KFold(5, shuffle=True, random_state=0)
    setups = {
        "Honest features,\npurged folds": (honest, purged),
        "Honest features,\nshuffled folds": (honest, shuffled),
        "Centered average,\npurged folds": (centered, purged),
        "Centered average,\nshuffled folds": (centered, shuffled),
    }
    results = {name: np.array([score(f, s, cv) for s in range(WALKS)]) for name, (f, cv) in setups.items()}
    print(f"| Setup | Mean accuracy | Range over {WALKS} random walks |\n|---|---|---|")
    for name, values in results.items():
        print(f"| {name.replace(chr(10), ' ')} | {values.mean():.1%} | {values.min():.1%} to {values.max():.1%} |")
    print("\nhonest features:", find_lookahead(honest, prices(0)) or "no leak found")
    print("centered average:", *find_lookahead(centered, prices(0)))

    figure, axes = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for x, values in enumerate(results.values()):
        axes.bar(x, values.mean() * 100, width=0.6, color="#4C8C7B" if x == 0 else "#C8553D")
        axes.plot(np.full(WALKS, x) + np.linspace(-0.2, 0.2, WALKS), values * 100, ".", color="black", alpha=0.45, ms=5)
        axes.text(x, 3, f"{values.mean():.0%}", ha="center", color="white", weight="bold", size=14)
    axes.axhline(50, color="black", lw=1, ls="--")
    axes.set(xticks=range(len(results)), xticklabels=results, ylim=(0, 100), ylabel="Accuracy, %",
             title="Predicting a random walk: anything above 50% is a leak")
    axes.spines[["top", "right"]].set_visible(False)
    target = Path(__file__).parents[1] / "docs" / "random_walk.png"
    target.parent.mkdir(exist_ok=True)
    figure.savefig(target, dpi=160)


if __name__ == "__main__":
    main()
