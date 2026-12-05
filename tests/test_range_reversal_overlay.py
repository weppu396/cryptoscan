"""Range Reversal geometry, overlay and lookahead regression tests."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from chart import add_range_reversal_overlay
from strategy.range_geometry import detect_range


def _candles(slope=0.0):
    idx = pd.date_range("2026-01-01", periods=55, freq="5min", tz="UTC")
    x = np.arange(55, dtype=float)
    wave = 5*np.sin(2*np.pi*x/10)
    center = slope*x
    return pd.DataFrame({"high": 105+wave+center, "low": 95+wave+center}, index=idx)


def _fig(df):
    fig = go.Figure()
    fig.update_layout(xaxis=dict(range=[df.index[40], df.index[53]]),
                      yaxis=dict(range=[97, 103], autorange=False))
    return fig


def test_horizontal_confirmed_channel_draws_two_lines():
    df = _candles()
    fig = _fig(df)
    assert add_range_reversal_overlay(fig, df, df.index[40])
    assert len(fig.data) == 2
    assert all(t.line.dash == "dot" for t in fig.data)
    assert fig.layout.yaxis.range[0] < min(t.y[0] for t in fig.data)
    assert fig.layout.yaxis.range[1] > max(t.y[-1] for t in fig.data)


def test_slanted_parallel_channel():
    df = _candles(slope=.08)
    channel = detect_range(df.iloc[5:40])
    assert channel is not None
    assert channel[1] > channel[0]
    assert channel[3] > channel[2]
    fig = _fig(df)
    assert add_range_reversal_overlay(fig, df, df.index[40])
    assert all(t.y[-1] > t.y[0] for t in fig.data)


def test_future_candles_do_not_change_signal_geometry():
    df = _candles()
    baseline = detect_range(df.iloc[5:40])
    df.loc[df.index[40]:, "high"] = 999
    df.loc[df.index[40]:, "low"] = 1
    assert detect_range(df.iloc[5:40]) == baseline
    fig = _fig(df)
    assert add_range_reversal_overlay(fig, df, df.index[40])


def test_insufficient_history_draws_nothing():
    df = _candles()
    fig = _fig(df)
    assert not add_range_reversal_overlay(fig, df, df.index[20])
    assert len(fig.data) == 0


def test_flat_or_nonoscillating_prices_rejected():
    df = _candles()
    df["high"] = 110
    df["low"] = 90
    assert detect_range(df.iloc[5:40]) is None
    fig = _fig(df)
    assert not add_range_reversal_overlay(fig, df, df.index[40])
