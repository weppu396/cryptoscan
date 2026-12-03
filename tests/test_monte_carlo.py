import numpy as np
import pandas as pd
import pytest
from strategy.monte_carlo import simulate


def history(n=350):
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .004, n)))
    op = np.r_[close[0], close[:-1]]
    high = np.maximum(op, close) * 1.002
    low = np.minimum(op, close) * .998
    return pd.DataFrame({'open':op,'high':high,'low':low,'close':close},
                        index=pd.date_range('2026-01-01', periods=n, freq='5min', tz='UTC'))


def test_deterministic_probabilities_and_costs():
    a = simulate(history(), 'long', 100, 98, 104, simulations=200, seed=42)
    b = simulate(history(), 'long', 100, 98, 104, simulations=200, seed=42)
    assert a == b
    assert a.target_pct + a.stop_pct + a.neither_pct == pytest.approx(100)
    assert a.p05_net_r <= a.median_net_r <= a.p95_net_r


def test_short_and_insufficient_history():
    assert simulate(history(), 'short', 100, 102, 96, simulations=200).simulations == 200
    with pytest.raises(ValueError, match='Insufficient'):
        simulate(history(100), 'long', 100, 98, 104, simulations=200)


def test_wrong_side_and_bounds():
    with pytest.raises(ValueError):
        simulate(history(), 'long', 100, 102, 104, simulations=200)
    with pytest.raises(ValueError):
        simulate(history(), 'long', 100, 98, 104, simulations=10001)
