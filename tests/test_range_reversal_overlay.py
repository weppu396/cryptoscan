"""Range Reversal overlay regression tests."""
import pandas as pd
import plotly.graph_objects as go
from chart import add_range_reversal_overlay


def _candles():
    idx = pd.date_range("2026-01-01", periods=50, freq="5min", tz="UTC")
    return pd.DataFrame({"high": [110.0] * 50, "low": [90.0] * 50}, index=idx)


def _fig(df):
    fig = go.Figure()
    fig.update_layout(xaxis=dict(range=[df.index[42], df.index[-1] + pd.Timedelta(minutes=20)]),
                      yaxis=dict(range=[94, 106], autorange=False))
    return fig


def test_both_boundaries_visible_despite_fixed_axes():
    df = _candles()
    signal_ts = df.index[40]
    df.loc[df.index[40]:, "high"] = 999.0
    df.loc[df.index[40]:, "low"] = 1.0
    fig = _fig(df)
    assert add_range_reversal_overlay(fig, df, signal_ts)
    assert len(fig.data) == 2
    assert {float(t.y[0]) for t in fig.data} == {90.0, 110.0}
    assert all(t.line.dash == "dot" for t in fig.data)
    assert fig.layout.yaxis.range[0] < 90.0
    assert fig.layout.yaxis.range[1] > 110.0
    assert {a.text.split()[1] for a in fig.layout.annotations} == {"HIGH", "LOW"}


def test_requires_full_pre_signal_history():
    df = _candles()
    fig = _fig(df)
    assert not add_range_reversal_overlay(fig, df, df.index[20])
    assert len(fig.data) == 0


def test_invalid_range_draws_nothing():
    df = _candles()
    df["low"] = df["high"]
    fig = _fig(df)
    assert not add_range_reversal_overlay(fig, df, df.index[40])
