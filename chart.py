"""chart.py - renderer shim. One frame per layer, then defers to chart2.

The HTF frame feeds EXTERNAL only and the LTF frame feeds INTERNAL only, so an
opposing higher and lower timeframe can coexist on one chart. `cfg` is the
second positional argument; `plan` may use "sl" or "stop".
"""

import chart2
import core.structure2 as s2
from core.models import Layer, StructureFrame
from core.tfs import CHART_TFS

DEFAULT = "30m"


def st_selectbox(key: str, index: int = 0, default: str = DEFAULT) -> str:
    idx = index if 0 <= index < len(CHART_TFS) else CHART_TFS.index(DEFAULT)
    import streamlit as st
    return st.selectbox("Chart timeframe", CHART_TFS, index=idx, key=key,
                        help="Display only. Structure uses the auto pair.")


def legend_md() -> str:
    return """
**Reading the map**

- Yellow lines: higher-timeframe structure, anchored at the source pivot wick.
- Blue lines: lower-timeframe structure, same anchoring. The two run independently.
- `BOS` continues that layer's trend. A dashed `CHoCH` marks a close through its protected swing. BOS lines are solid, including levels labeled historical. Open circles mark matching swing wicks. Diamonds mark confirmation. On a finer chart they sit at the source candle’s close time.
- Recent swing labels use `HH`, `HL`, `LH`, and `LL`. Use the LTF display to see
  its swing labels.
- Supply uses the last green candle before a downward impulse. Demand uses
  the last red candle before an upward impulse. Each timeframe shows one zone
  in its trend direction, ranked by estimated volume inside the zone. It shows its
  timeframe and price band below the plot. Contains POC means that layer’s
  volume profile POC is inside the zone. Red beside the entry is stop risk, and green
  beside the entry is the target area.
- The right-side volume bars estimate up-candle volume in green and down-candle
  volume in red. Wider bars show HTF and narrower bars show LTF.
- Drag to pan, scroll or drag a box to zoom, double-click to reset. X and Y zoom
  independently. Fit history shows the full loaded range.
"""


def _layer_frame(df, cfg, tf):
    if df is None or not len(df):
        return None
    try:
        return s2.run(df, "", tf, cfg)
    except Exception:
        return None


def merge_frames(ext_df, int_df, cfg, htf_tf: str, ltf_tf: str) -> StructureFrame:
    """One frame, two independent sources. External never leaks into internal."""
    frame = StructureFrame()
    ext = _layer_frame(ext_df, cfg, htf_tf)
    inn = _layer_frame(int_df, cfg, ltf_tf)
    for f, layer in ((ext, Layer.EXTERNAL), (inn, Layer.INTERNAL)):
        if f is None:
            continue
        frame.events.extend(e for e in f.events if e.layer == layer)
        frame.swings.extend(s for s in f.swings if s.layer == layer)
        frame.state[layer.value] = f.state.get(layer.value, [])
    base = inn or ext
    if base is not None:
        frame.ranging = list(base.ranging)
    frame.events.sort(key=lambda e: (e.confirm_idx, e.layer.value))
    return frame


def add_range_reversal_overlay(fig, signal_df, signal_ts, lookback=35):
    """Show signal-time 35-bar boundaries in the visible price-chart viewport.

    Uses only candles preceding the trigger (same 35-bar window as scan_seven).
    Extends the historical levels to the right for context, not as new signals.
    """
    import pandas as pd
    import numpy as np
    import plotly.graph_objects as go

    if signal_df is None or signal_ts is None or len(signal_df) < lookback + 1:
        return False
    frame = signal_df.sort_index()
    stamp = pd.Timestamp(signal_ts)
    try:
        if frame.index.tz is not None and stamp.tzinfo is None:
            stamp = stamp.tz_localize(frame.index.tz)
        elif frame.index.tz is None and stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        elif frame.index.tz is not None and stamp.tzinfo is not None:
            stamp = stamp.tz_convert(frame.index.tz)
        previous = frame.loc[frame.index < stamp].tail(lookback)
    except (TypeError, ValueError):
        return False
    if len(previous) != lookback:
        return False
    upper = float(previous["high"].max())
    lower = float(previous["low"].min())
    if not (np.isfinite(upper) and np.isfinite(lower) and upper > lower):
        return False

    # chart2 fixes both axes to a short recent window; the old shape coordinates
    # were frequently outside that window, leaving just one clipped label.
    x_range = fig.layout.xaxis.range
    if not x_range or len(x_range) != 2:
        return False
    left, right = pd.Timestamp(x_range[0]), pd.Timestamp(x_range[1])
    for name, price, color in (
        ("RANGE HIGH", upper, "#ef6b73"),
        ("RANGE LOW", lower, "#22c55e"),
    ):
        # A Scatter line is drawn on the primary price axis, not on the AVP gutter.
        fig.add_trace(go.Scatter(
            x=[left, right], y=[price, price], mode="lines",
            line=dict(color=color, width=2, dash="dot"),
            name=name, showlegend=False, hovertemplate=f"{name}: %{{y:.6g}}<extra></extra>",
        ))
        fig.add_annotation(x=0.985, xref="paper", y=price, yref="y",
                           text=f"{name} {price:,.6g}", showarrow=False,
                           xanchor="right", yanchor="middle",
                           font=dict(color=color, size=11),
                           bgcolor="rgba(15,17,22,0.85)")
    # Ensure BOTH boundaries remain visible even when chart2's fixed y-range
    # is centered on current candles far from the historical signal.
    yr = fig.layout.yaxis.range
    if yr and len(yr) == 2:
        lo = min(float(yr[0]), lower)
        hi = max(float(yr[1]), upper)
        pad = max((hi - lo) * 0.035, max(abs(hi), 1.0) * 1e-5)
        fig.update_yaxes(range=[lo - pad, hi + pad], autorange=False)
    return True


def build(df, cfg, direction, plan=None, chart_tf=None, analysis_df=None,
          htf_df=None, ltf_df=None, pair=None, bars=chart2.DEFAULT_BARS, symbol=None,
          strategy=None, signal_ts=None):
    adf = analysis_df if analysis_df is not None else df
    htf_tf, ltf_tf = pair if pair else ("30m", "3m")
    frame = merge_frames(htf_df, ltf_df, cfg, htf_tf, ltf_tf)
    frames = {}
    if htf_df is not None and len(htf_df):
        frames[Layer.EXTERNAL] = htf_df
    if ltf_df is not None and len(ltf_df):
        frames[Layer.INTERNAL] = ltf_df
    p = None
    if plan:
        p = {"entry": plan.get("entry"),
             "stop": plan.get("stop", plan.get("sl")),
             "tp1": plan.get("tp1"), "tp2": plan.get("tp2"),
             "bos_level": plan.get("bos_level"), "bos_time": plan.get("bos_time")}
    fig = chart2.build(df, frame, direction, p, mode="analysis", bars=bars,
                       chart_tf=chart_tf, analysis_df=adf, htf_df=htf_df,
                       ltf_df=ltf_df, pair=pair, cfg=cfg, frames=frames, symbol=symbol)
    if strategy == "Range Reversal":
        add_range_reversal_overlay(fig, ltf_df, signal_ts)
    return fig
