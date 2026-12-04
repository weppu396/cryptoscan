"""live.py - one second tape. Display only; the strategy never reads it.

A venue ticker is polled once per second inside a fragment and appended to a
bounded session buffer. The buffer is seeded from real 1s candles where the
venue serves them, and simply starts empty where it does not, so nothing is
invented. Streamlit re-runs only the fragment, so the rest of the page keeps
its state.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import json
from plotly.utils import PlotlyJSONEncoder

_live_chart = components.declare_component('persistent_live_chart', path=str(Path(__file__).parent / 'live_chart_component'))

MAX_POINTS = 240
WINDOW = 90
UP, DN, BG = "#16c784", "#ea3943", "#0f1116"


def _tape(sym):
    return st.session_state.setdefault(f"tape::{sym}", [])


def _seed(ex, sym, flag):
    if st.session_state.get(flag) or _tape(sym):
        return
    st.session_state[flag] = True
    try:
        rows = ex.fetch_ohlcv(sym, "1s", limit=120)
    except Exception:
        rows = []
    tape = _tape(sym)
    for r in rows or []:
        try:
            tape.append((pd.Timestamp(int(r[0]), unit="ms", tz="UTC"),
                         float(r[4])))
        except Exception:
            continue
    del tape[:-MAX_POINTS]


def _price(ex, sym):
    try:
        t = ex.fetch_ticker(sym) or {}
    except Exception:
        return None
    for k in ("last", "close", "bid", "ask"):
        try:
            if t.get(k):
                return float(t[k])
        except Exception:
            continue
    return None


def _figure(view, side, chart_type="ticks", exchange_bars=None):
    if chart_type == "candles":
        # Real observed ticker prices only; no synthetic intra-second movement.
        frame = pd.DataFrame(view, columns=["time", "price"]).set_index("time")
        bars = frame["price"].resample("1s").ohlc().dropna()
        if exchange_bars is not None and not exchange_bars.empty:
            # Prefer exchange-provided 1s OHLC. Never manufacture a candle body.
            bars = exchange_bars.combine_first(bars).sort_index().tail(WINDOW)
        if bars.empty:
            return None
        xs = list(bars.index)
        lo, hi = float(bars["low"].min()), float(bars["high"].max())
        pad = (hi - lo) * 0.15 or max(abs(hi), 1.0) * 0.0005
        fig = go.Figure(go.Candlestick(
            x=xs, open=bars["open"], high=bars["high"],
            low=bars["low"], close=bars["close"],
            increasing_line_color=UP, decreasing_line_color=DN,
            increasing_fillcolor=UP, decreasing_fillcolor=DN))
        # Visual-only marker for flat OHLC bars; prices remain unchanged.
        flat = bars[(bars["open"] == bars["close"]) &
                    (bars["high"] == bars["low"]) &
                    (bars["open"] == bars["high"])]
        if not flat.empty:
            prev_close = bars["close"].shift(1)
            flat_colors = [
                UP if pd.isna(prev_close.loc[t]) or row["close"] >= prev_close.loc[t] else DN
                for t, row in flat.iterrows()
            ]
            fig.add_trace(go.Scatter(
                x=list(flat.index), y=list(flat["close"]),
                mode="markers",
                marker=dict(symbol="line-ew", size=10, color=flat_colors,
                            line=dict(width=3, color=flat_colors)),
                showlegend=False, hoverinfo="skip",
            ))
        fig.update_layout(
            height=300, template="plotly_dark", paper_bgcolor=BG,
            plot_bgcolor=BG, showlegend=False, dragmode="pan",
            margin=dict(l=12, r=72, t=8, b=38), uirevision="live-candles",
            xaxis=dict(type="date", showgrid=False, tickformat="%H:%M:%S",
                       nticks=6, rangeslider=dict(visible=False),
                       range=[xs[0], xs[-1] + pd.Timedelta(seconds=4)],
                       autorange=False, fixedrange=False),
            yaxis=dict(range=[lo - pad, hi + pad], autorange=False,
                       side="right", gridcolor="#1b1f28",
                       tickformat=",.6g", fixedrange=False))
        return fig
    xs = [p[0] for p in view]
    ys = [p[1] for p in view]
    col = UP if side == "long" else DN
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.15 or max(abs(hi), 1.0) * 0.0005
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="lines",
        line=dict(color=col, width=1.6, shape="hv"),
        fill="tozeroy",
        fillcolor="rgba(22,199,132,0.07)" if side == "long"
        else "rgba(234,57,67,0.07)",
        hovertemplate="%{x|%H:%M:%S}  %{y:,.6g}<extra></extra>"))
    fig.add_annotation(x=xs[-1], y=ys[-1], text=f" {ys[-1]:,.6g} ",
                       showarrow=False, xanchor="left",
                       font=dict(size=10, color=col),
                       bgcolor="rgba(15,17,22,0.7)")
    fig.update_layout(height=260, template="plotly_dark", paper_bgcolor=BG,
                      plot_bgcolor=BG, showlegend=False, dragmode="pan",
                      margin=dict(l=58, r=56, t=8, b=18), uirevision="live",
                      xaxis=dict(type="date", showgrid=False,
                                 tickformat="%H:%M:%S", nticks=6,
                                 range=[xs[0], xs[-1] + pd.Timedelta(seconds=4)],
                                 autorange=False, fixedrange=False),
                      yaxis=dict(range=[lo - pad, hi + pad], autorange=False,
                                 side="left", gridcolor="#1b1f28",
                                 tickformat=",.6g", fixedrange=False))
    return fig


def _exchange_candles(ex, sym):
    """Use actual 1-second OHLC when the venue supports it; otherwise return None."""
    try:
        if not ex.has.get("fetchOHLCV"):
            return None
        if "1s" not in (getattr(ex, "timeframes", None) or {}):
            return None
        rows = ex.fetch_ohlcv(sym, timeframe="1s", limit=WINDOW + 10)
        if not rows:
            return None
        frame = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume"])
        frame.index = pd.to_datetime(frame["ms"], unit="ms", utc=True)
        return frame[["open", "high", "low", "close"]].astype(float).sort_index()
    except Exception:
        return None


def _trade_candles(ex, sym):
    """Build real one-second OHLC from individual exchange trades, when available."""
    if not (getattr(ex, "has", {}) or {}).get("fetchTrades"):
        return None
    try:
        rows = ex.fetch_trades(sym, limit=500) or []
        observations = []
        for trade in rows:
            ms, price = trade.get("timestamp"), trade.get("price")
            if ms is None or price is None:
                continue
            observations.append((int(ms), float(price)))
        if not observations:
            return None
        # Merge overlapping REST snapshots by timestamp/price; keep a rolling window.
        key = f"trade_observations::{getattr(ex, 'id', 'exchange')}::{sym}"
        cache = st.session_state.setdefault(key, {})
        for ms, price in observations:
            cache[(ms, price)] = price
        newest = max(ms for ms, _ in cache)
        cutoff = newest - (WINDOW + 10) * 1000
        for k in list(cache):
            if k[0] < cutoff:
                del cache[k]
        frame = pd.DataFrame([(ms, price) for (ms, price) in cache],
                             columns=["ms", "price"])
        frame.index = pd.to_datetime(frame["ms"], unit="ms", utc=True)
        return frame["price"].resample("1s").ohlc().dropna()
    except Exception:
        return None


def _body(ex, sym, side, flag, chart_type="ticks"):
    _seed(ex, sym, flag)
    px = _price(ex, sym)
    now = pd.Timestamp.now(tz="UTC")
    tape = _tape(sym)
    if px:
        tape.append((now, px))
    del tape[:-MAX_POINTS]
    if not tape:
        st.caption(f"live tape · waiting for ticks · {now:%H:%M:%S} UTC")
        return
    cutoff = now - pd.Timedelta(seconds=WINDOW)
    view = [p for p in tape if p[0] >= cutoff] or tape[-2:]
    first = view[0][1]
    chg = (view[-1][1] / first - 1) * 100 if first else 0.0
    exchange_bars = _exchange_candles(ex, sym) if chart_type == "candles" else None
    trade_bars = None
    if chart_type == "candles" and (exchange_bars is None or exchange_bars.empty):
        trade_bars = _trade_candles(ex, sym)
        if trade_bars is not None and not trade_bars.empty:
            exchange_bars = trade_bars
    fig = _figure(view, side, chart_type, exchange_bars)
    if fig is None:
        return
    market_key = f"{getattr(ex, 'id', 'exchange')}:{sym}"
    fig.update_layout(uirevision=market_key, xaxis_autorange=False, yaxis_autorange=False)
    _live_chart(spec=json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder),
                config={"scrollZoom": True, "displaylogo": False, "responsive": True},
                ray_key="cryptoscan:rays:" + sym,
                height=int(fig.layout.height or 300) + 10,
                key=f"persistent-live:{flag}:{market_key}:{chart_type}")
    source = ("exchange OHLC" if exchange_bars is not None and trade_bars is None
              else "exchange trades OHLC" if trade_bars is not None
              else "sampled ticker (flat 1s bars possible)")
    st.caption(f"{source} · live {'1s candles' if chart_type == 'candles' else '1s tape'} · {view[-1][1]:,.6g} · {chg:+.3f}% over {WINDOW}s · "
               f"{len(view)} ticker samples · {now:%H:%M:%S} UTC · REST polled every 5s, "
               f"not a websocket. Display only.")


def render(ex, sym, side="long", flag="live_seeded", chart_type="ticks"):
    if hasattr(st, "fragment"):
        st.fragment(run_every="5s")(_body)(ex, sym, side, flag, chart_type)
    else:
        _body(ex, sym, side, flag, chart_type)
