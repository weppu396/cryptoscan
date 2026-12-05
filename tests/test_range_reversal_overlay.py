"""Range Reversal chart overlay: strategy isolation and signal-time safety."""
import pandas as pd
import plotly.graph_objects as go

from chart import add_range_reversal_overlay


def _candles():
    idx = pd.date_range("2026-01-01", periods=50, freq="5min", tz="UTC")
    return pd.DataFrame({"high": [110.0] * 50, "low": [90.0] * 50}, index=idx)


def test_range_overlay_uses_only_35_preceding_candles():
    df = _candles()
    signal_ts = df.index[40]
    df.loc[df.index[40:], "high"] = 999.0
    df.loc[df.index[40:], "low"] = 1.0
    fig = go.Figure()
    assert add_range_reversal_overlay(fig, df, signal_ts)
    assert len(fig.layout.shapes) == 2
    assert {float(s.y0) for s in fig.layout.shapes} == {90.0, 110.0}
    assert all(s.line.dash == "dot" for s in fig.layout.shapes)
    assert all(s.x0 == df.index[5] for s in fig.layout.shapes)


def test_range_overlay_requires_full_prior_history():
    df = _candles()
    fig = go.Figure()
    assert not add_range_reversal_overlay(fig, df, df.index[20])
    assert len(fig.layout.shapes) == 0


def test_range_overlay_rejects_flat_invalid_range():
    df = _candles()
    df["low"] = df["high"]
    fig = go.Figure()
    assert not add_range_reversal_overlay(fig, df, df.index[40])
