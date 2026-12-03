import pandas as pd
import plotly.graph_objects as go
from chart_axes import add_independent_axis_controls, _scaled_dates, _scaled_numeric


def test_native_axis_controls_are_independent_and_uncluttered():
    fig = go.Figure()
    add_independent_axis_controls(fig, [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-11")], [100, 200])
    assert not fig.layout.updatemenus
    assert fig.layout.dragmode == "pan"
    assert fig.layout.xaxis.fixedrange is False
    assert fig.layout.yaxis.fixedrange is False


def test_axis_range_helpers_expand_and_contract():
    assert _scaled_numeric(100, 200, 0.5) == [125, 175]
    assert _scaled_numeric(100, 200, 2.0) == [50, 250]
    start, end = _scaled_dates(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-11"), 0.5)
    assert pd.Timestamp(end) - pd.Timestamp(start) == pd.Timedelta(days=5)
