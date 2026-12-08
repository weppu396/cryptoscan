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
    """Draw confirmed horizontal/slanted channel only for Range Reversal."""
    import pandas as pd
    import plotly.graph_objects as go
    from strategy.range_geometry import detect_range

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
    geometry = detect_range(previous)
    if geometry is None:
        return False
    xr = fig.layout.xaxis.range
    if not xr or len(xr) != 2:
        return False
    left, right = pd.Timestamp(xr[0]), pd.Timestamp(xr[1])
    # Convert bar-index slope into time slope; chart may be 3m, 5m or 30m.
    step = (previous.index[-1] - previous.index[0]) / (len(previous)-1)
    if step <= pd.Timedelta(0):
        return False
    origin = previous.index[0]
    def price_at(start, end, at):
        bar = (at - origin) / step
        return start + (end-start)*float(bar)/(len(previous)-1)

    y_values = []
    for name, start, end, color in (
        ("RANGE HIGH", geometry[0], geometry[1], "#ef6b73"),
        ("RANGE LOW", geometry[2], geometry[3], "#22c55e"),
    ):
        yl, yr = price_at(start, end, left), price_at(start, end, right)
        # Do not extend slopes indefinitely: visible-only projection is
        # explanatory, while actual detection remains frozen at signal time.
        fig.add_trace(go.Scatter(
            x=[left, right], y=[yl, yr], mode="lines",
            line=dict(color=color, width=2, dash="dot"),
            name=name, showlegend=False,
            hovertemplate=f"{name}: %{{y:.6g}}<extra></extra>"))
        y_values.extend([yl, yr])
        fig.add_annotation(x=0.985, xref="paper", y=yr, yref="y",
                           text=f"{name} {yr:,.6g}", showarrow=False,
                           xanchor="right", yanchor="middle",
                           font=dict(color=color, size=11),
                           bgcolor="rgba(15,17,22,0.85)")
    yrange = fig.layout.yaxis.range
    if yrange and len(yrange) == 2:
        lo = min(float(yrange[0]), *y_values)
        hi = max(float(yrange[1]), *y_values)
        pad = max((hi-lo)*.035, max(abs(hi), 1)*1e-5)
        fig.update_yaxes(range=[lo-pad, hi+pad], autorange=False)
    return True



def add_hybrid_structure_overlay(fig, df, cfg, direction, plan=None):
    """Annotate only confirmed, visible pivots and confirmed structural breaks.

    Educational overlay: does not alter trade signals, stops, or targets.
    """
    from core.structure import find_swings, build_structure
    import pandas as pd
    if df is None or len(df) < 30:
        return fig
    # The final candle may still be forming; never confirm a pivot from it.
    closed = df.iloc[:-1]
    if len(closed) < 25:
        return fig
    left = max(2, int(cfg.structure.swing_left))
    right = max(2, int(cfg.structure.swing_right))
    swings = find_swings(closed, left, right)
    recent = swings[-14:]
    previous = {}
    for pivot in swings:
        typ = pivot["type"]
        old = previous.get(typ)
        previous[typ] = pivot["price"]
        # The first swing of each type has no prior pivot to compare against.
        if old is None or pivot not in recent:
            continue
        label = ("HH" if pivot["price"] > old else "LH") if typ == "H" else ("HL" if pivot["price"] > old else "LL")
        x = closed.index[pivot["idx"]]
        fig.add_annotation(x=x, y=pivot["price"], text=label, showarrow=True,
                           arrowhead=0, ax=0, ay=-23 if typ == "H" else 23,
                           font=dict(color="#f6d55c" if typ == "H" else "#78c5ff", size=11),
                           bgcolor="rgba(13,23,40,.85)", borderpad=2)
    # Continuation reference: confirmed higher lows for longs, lower highs for shorts.
    # Extrapolate the observed slope to the last candle; do not fabricate pivots.
    import plotly.graph_objects as go
    trend_type = "L" if direction in ("long", "bull", "up") else "H"
    candidates = [p for p in swings if p["type"] == trend_type]
    if len(candidates) >= 2:
        p1, p2 = candidates[-2:]
        valid = p2["price"] > p1["price"] if trend_type == "L" else p2["price"] < p1["price"]
        if valid and p2["idx"] > p1["idx"]:
            x1, x2 = closed.index[p1["idx"]], closed.index[p2["idx"]]
            end_time = df.index[-1]
            span = (x2 - x1).total_seconds()
            projection = (end_time - x2).total_seconds()
            if span > 0 and projection >= 0:
                end_price = p2["price"] + (p2["price"] - p1["price"]) * projection / span
                fig.add_trace(go.Scatter(
                    x=[x1, x2, end_time],
                    y=[p1["price"], p2["price"], end_price],
                    mode="lines",
                    name="HL support trendline" if trend_type == "L" else "LH resistance trendline",
                    line=dict(color="#38bdf8" if trend_type == "L" else "#f59e0b", width=2),
                    hovertemplate="Projected trendline: %{y:.6g}<extra></extra>",
                    showlegend=False))
    structure = build_structure(closed, cfg.structure)
    events = [("bos_up", "BOS ↑", "#f6d55c"), ("bos_dn", "BOS ↓", "#f6d55c"),
              ("choch_up", "CHoCH ↑", "#ab8cff"), ("choch_dn", "CHoCH ↓", "#ab8cff")]
    count = 0
    for key, label, color in events:
        for x in structure.index[structure[key].fillna(False)][-4:]:
            price = float(closed.loc[x, "close"])
            fig.add_annotation(x=x, y=price, text=label, showarrow=True,
                               ax=0, ay=30 if "up" in key else -30,
                               arrowhead=1, font=dict(size=10, color=color),
                               bgcolor="rgba(13,23,40,.88)")
            count += 1
    return fig


def build(df, cfg, direction, plan=None, chart_tf=None, analysis_df=None,
          htf_df=None, ltf_df=None, pair=None, bars=chart2.DEFAULT_BARS, symbol=None,
          strategy=None, signal_ts=None, poc_zones_only=False,
          distinct_volume_colors=False):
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
                       ltf_df=ltf_df, pair=pair, cfg=cfg, frames=frames, symbol=symbol,
                       poc_zones_only=poc_zones_only,
                       distinct_volume_colors=distinct_volume_colors)
    # Strategy-specific overlays are independent of the exchange live quote.
    # Plot only observed data; never invent a BOS, pivot or trendline.
    import plotly.graph_objects as go
    if strategy:
        fig.add_annotation(
            x=0.01, y=1.035, xref="paper", yref="paper",
            text=f"<b>{strategy}</b> · {str(direction).upper()} · HTF {htf_tf} / LTF {ltf_tf}",
            showarrow=False, xanchor="left",
            font=dict(size=11, color="#e2e8f0"),
            bgcolor="rgba(15,23,42,0.86)", borderpad=4)
    if strategy and any(word in str(strategy).lower() for word in ("trend", "pullback", "continuation", "ema")):
        closes = df["close"].astype(float)
        for period, color in ((20, "#38bdf8"), (50, "#f59e0b")):
            if len(closes) >= period:
                ema = closes.ewm(span=period, adjust=False, min_periods=period).mean()
                fig.add_trace(go.Scatter(
                    x=df.index, y=ema, mode="lines", name=f"EMA {period}",
                    line=dict(color=color, width=1.7),
                    hovertemplate=f"EMA {period}: %{{y:.6g}}<extra></extra>",
                    showlegend=False))
    if strategy == "Range Reversal":
        add_range_reversal_overlay(fig, ltf_df, signal_ts)
    if strategy is not None:
        add_hybrid_structure_overlay(fig, df, cfg, direction, plan)
    return fig
