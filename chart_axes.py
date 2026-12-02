"""Independent price/time axis navigation for Plotly candlestick charts.

Plotly allows axis-specific drag zoom on the axis tick-label region. These
buttons provide accessible explicit X-only and Y-only zoom operations too.
All loaded candles remain in the underlying trace; only the viewport changes.
"""
import pandas as pd


def _scaled_numeric(lo, hi, factor):
    middle = (float(lo) + float(hi)) / 2
    half = max((float(hi) - float(lo)) / 2, abs(middle) * 1e-9, 1e-9)
    return [middle - half * factor, middle + half * factor]


def _scaled_dates(lo, hi, factor):
    start, end = pd.Timestamp(lo), pd.Timestamp(hi)
    middle = start + (end - start) / 2
    half = (end - start) / 2 * factor
    return [(middle - half).isoformat(), (middle + half).isoformat()]


def add_independent_axis_controls(fig, x_range, y_range, history=None):
    """Add independent time/price zoom buttons; keep pan and axis drag enabled.

    Buttons calculate from the initial view, while direct axis dragging gives
    continuous interactive control. Plotly's modebar also provides box zoom.
    """
    # Keep the chart uncluttered. Native Plotly axis dragging, scroll zoom,
    # box zoom and panning remain available without custom zoom buttons.
    fig.update_layout(
        dragmode="pan",
        xaxis_fixedrange=False,
        yaxis_fixedrange=False,
        updatemenus=[],
    )
    return fig


def add_channel_boundaries(fig, channel):
    """Draw the saved HTF channel over the visible portion of the setup chart."""
    import plotly.graph_objects as go

    start, end = channel["start"], channel["end"]
    x0, x1 = (pd.Timestamp(x) for x in fig.layout.xaxis.range)
    left = max(start, x0)
    if end <= left:
        return ()
    fraction = (left - start) / (end - start)
    levels = []
    for side, color in (("upper", "#c4a4ff"), ("lower", "#66d9c9")):
        initial, final = channel[side]
        visible_start = initial + (final - initial) * fraction
        name = f"HTF channel {side}"
        fig.add_trace(go.Scatter(
            x=[left, end], y=[visible_start, final], mode="lines", name=name,
            showlegend=True, line=dict(color=color, width=2.5),
            hovertemplate=f"{name} · %{{y:,.9g}}<extra></extra>",
        ))
        levels.extend((visible_start, final))
    # Only annotate timestamps/prices saved by the signal engine; never infer pivots.
    for key, label in (("anchor_a", "Channel anchor 1"),
                       ("anchor_b", "Channel anchor 2")):
        anchor = channel.get(key)
        if anchor and anchor.get("time") is not None:
            fig.add_trace(go.Scatter(
                x=[anchor["time"]], y=[anchor["price"]], mode="markers+text",
                text=[label], textposition="top center", name=label,
                marker=dict(size=9, color="#e8c67a"), showlegend=False,
                hovertemplate=f"{label}: %{{y:,.9g}}<extra></extra>"))
    if channel.get("confirmation_time") is not None:
        fig.add_annotation(x=channel["confirmation_time"],
                           y=channel["confirmation_price"],
                           text="Channel retest confirmed", showarrow=True,
                           arrowhead=2, ax=0, ay=-42,
                           bgcolor="rgba(15,17,22,0.85)",
                           font=dict(size=10, color="#e9edf5"))
    fig.update_layout(showlegend=True)
    fig.update_xaxes(range=[x0, max(x1, end)])
    return tuple(levels)
