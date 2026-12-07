from dataclasses import replace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import chart2
from config import CFG
from core.models import Label, Layer
from core.structure2 import run
from strategy import reversal


def test_setups_renders_one_card_for_one_symbol():
    app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from types import SimpleNamespace
from unittest.mock import patch
import board
import plotly.graph_objects as go
from config import CFG

setup = SimpleNamespace(
    symbol="BTC/USDT", direction="long", pattern="bos_retest", ts=pd.Timestamp("2026-01-01"),
    entry=100, stop=98, tp1=104, tp2=106,
    rr1=2, rr2=3, weighted_rr=2.5, reasons=[],
    meta={"status": "ACTIONABLE", "r": {"grade": "A", "confidence": 90,
          "positives": [], "negatives": []}},
)
st.session_state["board"] = [setup, setup]
st.session_state["board_diag"] = {
    "scanned_at": pd.Timestamp.now(tz="UTC").isoformat(),
    "ltf": "5m", "venue": "test", "universe": 25, "loaded": 0,
    "err": 0, "raw": 0, "kept": 0, "stale": 0, "below_grade": 0,
    "mtf_skip": 0, "vol_skip": 0, "no_anchor": 0,
}
candles = pd.DataFrame({"close": [100, 101, 102]})
with (
    patch.object(board, "_auto_pair", return_value=("30m", "5m", {})),
    patch.object(board.chart, "build", return_value=go.Figure(go.Scatter(y=[1, 2]))),
):
    board.render(None, lambda *a: CFG, lambda *a: (SimpleNamespace(id="test"), "test"),
             lambda *a: (candles, setup.symbol), lambda x: x, lambda *a: None,
             None, "test", 25, 0, "5m", 2, 3, 1, 1000, 12, None,
             True, False, False, False)
""").run()
    assert not app.exception
    assert len(app.get("iframe")) == 1  # custom axis-drag chart; infographic uses native image
    assert not any("chart error" in caption.value for caption in app.caption)
    for label in ("Alert me", "Log to paper"):
        buttons = [button for button in app.button if button.label == label]
        assert len(buttons) == len({button.key for button in buttons}) == 1
    selectors = [widget for widget in app.selectbox if widget.label == "Chart timeframe"]
    assert len(selectors) == len({widget.key for widget in selectors}) == 1


def test_one_hour_uses_only_complete_15_minute_groups():
    index = pd.date_range("2026-01-01 00:15", periods=9, freq="15min", tz="UTC")
    base = pd.DataFrame({key: range(9) for key in ("open", "high", "low", "close", "volume")},
                        index=index)

    hourly = reversal._frame({"15m": base}, "1h")

    assert list(hourly.index) == [index[3]]
    assert hourly.iloc[0][["open", "high", "close"]].tolist() == [3, 6, 6]


@pytest.mark.parametrize("side, sign", [("bull", 1), ("bear", -1)])
def test_break_candle_and_wick_anchor_are_separate(side, sign):
    prices = [7, 10, 8, 11, 14, 11, 13, 11, 13.5, 11, 15, 17, 15, 18]
    prices = [30 + sign * price for price in prices]
    index = pd.date_range("2026-01-01", periods=len(prices), freq="5min", tz="UTC")
    df = pd.DataFrame({"open": prices, "high": [p + .1 for p in prices],
                       "low": [p - .1 for p in prices], "close": prices, "volume": 1},
                      index=index)
    cfg = replace(CFG, struct=replace(CFG.struct, int_left=1, int_right=1,
                                      invalidate_bars=0))
    frame = run(df, "TEST", "5m", cfg)
    events = [event for event in frame.events
              if event.layer == Layer.INTERNAL and event.direction == side]
    assert [event.label for event in events] == [Label.BOS_INIT, Label.BOS, Label.BOS]
    assert [event.swing_idx for event in events] == [1, 4, 11]
    assert [event.break_idx for event in events] == [3, 10, 13]
    assert [event.confirm_idx for event in events] == [3, 10, 13]

    figure = chart2.build(df, frame, "long", layers={"breaks"}, cfg=cfg,
                          frames={Layer.INTERNAL: df})
    lines = [line for line in figure.layout.shapes
             if line.line.color == chart2.LTF_LINE]
    assert {pd.Timestamp(line.x0) for line in lines} == {index[4], index[11]}
    wicks = df.high if side == "bull" else df.low
    assert {line.y0 for line in lines} == {wicks.iloc[4], wicks.iloc[11]}


def test_close_through_protected_higher_low_turns_bullish_layer_bearish():
    from tests.fixtures import price_series

    df = price_series([100, 97, 103, 100, 105, 102, 108, 105, 110, 104])
    cfg = replace(CFG, struct=replace(CFG.struct, int_left=1, int_right=1,
                                      invalidate_bars=0))
    f = run(df, "TEST", "5m", cfg)
    internal = [event for event in f.events if event.layer == Layer.INTERNAL]
    assert [event.label for event in internal] == [Label.BOS_INIT, Label.BOS, Label.BOS, Label.CHoCH]
    shift = internal[-1]
    assert shift.swing_idx == 7
    assert shift.confirm_idx == 9
    assert shift.direction == "bear"
    assert shift.level == df.low.iloc[7]
    assert df.close.iloc[9] > df.low.iloc[3]

    fig = chart2.build(df, f, "short", layers={"breaks"}, cfg=cfg,
                       frames={Layer.INTERNAL: df})
    lines = [s for s in fig.layout.shapes if s.line.color == chart2.LTF_LINE]
    assert {line.line.dash for line in lines} == {"solid", "dash"}
    choch = next(line for line in lines if line.line.dash == "dash")
    assert choch.x0 == df.index[7].tz_localize('UTC')
    assert any("historical" in a.text for a in fig.layout.annotations)
    assert any(trace.x[0] == df.index[9].tz_localize('UTC')
               for trace in fig.data if trace.type == 'scatter')
    assert any("BEAR CHoCH" in a.text for a in fig.layout.annotations)


@pytest.mark.parametrize("side,stop,tp1,tp2", [
    ("long", 96, 103, 106),
    ("short", 104, 97, 94),
])
def test_trade_boxes_and_trend_aligned_zones_render(side, stop, tp1, tp2):
    from core.models import StructureFrame

    df = opposing_candles()
    structure = StructureFrame(state={Layer.EXTERNAL.value: ["down"] * len(df),
                                      Layer.INTERNAL.value: ["up"] * len(df)})
    fig = chart2.build(df, structure, side,
                       plan={"entry": 100, "stop": stop, "tp1": tp1, "tp2": tp2},
                       htf_df=df, ltf_df=df, cfg=CFG, layers={"zones", "plan"})
    boxes = {s.name: s for s in fig.layout.shapes if s.type == "rect"}
    assert boxes["HTF 30m supply"].fillcolor == chart2.SUPPLY_FILL
    assert boxes["LTF 3m demand"].fillcolor == chart2.DEMAND_FILL
    assert "HTF 30m demand" not in boxes
    assert "LTF 3m supply" not in boxes
    risk, reward = boxes["Stop-loss risk"], boxes["Take-profit reward"]
    assert [risk.y0, risk.y1] == sorted((100, stop))
    assert [reward.y0, reward.y1] == sorted((100, tp2))
    assert risk.line.color == chart2.DN
    assert reward.line.color == chart2.UP
    plan = next(a for a in fig.layout.annotations if "TP1 " in a.text)
    assert plan.xref == plan.yref == "paper"
    assert plan.text.count("<br>") == 3
    assert "Entry 100" in plan.text and f"TP2 {tp2}" in plan.text
    assert risk.x0 == reward.x0 > df.index[-1].tz_localize("UTC")
    assert risk.x1 == reward.x1 < fig.layout.xaxis.range[1]
    assert all(s.x1 < risk.x0 for name, s in boxes.items()
               if name.endswith(("supply", "demand")))
    assert len([a for a in fig.layout.annotations if "Supply " in a.text]) == 1
    assert not fig.layout.updatemenus  # native drag/scroll navigation, no overlay buttons
    assert fig.layout.xaxis.fixedrange is False
    assert fig.layout.yaxis.fixedrange is False


@pytest.mark.parametrize("sign,side", [(1, "bull"), (-1, "bear")])
def test_breakout_candle_can_be_the_next_confirmed_swing(sign, side):
    from tests.fixtures import price_series

    df = price_series([100 + sign * offset for offset in (0, 5, 2, 6, 4, 8)])
    cfg = replace(CFG, struct=replace(CFG.struct, int_left=1, int_right=1,
                                      invalidate_bars=0))
    events = [event for event in run(df, "TEST", "5m", cfg).events
              if event.layer == Layer.INTERNAL and event.direction == side]
    assert [(e.label, e.swing_idx, e.confirm_idx) for e in events] == [
        (Label.BOS_INIT, 1, 3), (Label.BOS, 3, 5),
    ]


def test_finer_chart_marks_source_close_and_matching_wick():
    from tests.fixtures import price_series

    source = price_series([100, 105, 102, 106, 104, 108])
    source.index = pd.date_range("2026-01-01", periods=len(source), freq="30min", tz="UTC")
    display = price_series([100] * 60)
    display.index = pd.date_range(source.index[0], periods=60, freq="3min", tz="UTC")
    fine_wick = source.index[3] + pd.Timedelta(minutes=12)
    display.loc[fine_wick, "high"] = source.high.iloc[3]
    cfg = replace(CFG, struct=replace(CFG.struct, ext_left=1, ext_right=1,
                                      invalidate_bars=0))
    frame = run(source, "TEST", "30m", cfg)
    fig = chart2.build(display, frame, "long", layers={"breaks"}, cfg=cfg,
                       frames={Layer.EXTERNAL: source}, chart_tf="3m")
    bos_line = next(s for s in fig.layout.shapes if s.line.color == chart2.HTF_LINE
                    and s.y0 == source.high.iloc[3])
    assert bos_line.x0 == fine_wick
    assert any(t.x[0] == source.index[5] + pd.Timedelta(minutes=30)
               for t in fig.data if t.type == "scatter" and "BULL BOS " in t.hovertemplate)
    assert any("HTF 30m bullish" in a.text for a in fig.layout.annotations)


def test_zone_poc_tag_uses_the_matching_timeframe(monkeypatch):
    from core.models import StructureFrame
    from tests.fixtures import price_series

    df = price_series([100] * 40)
    zone = {"side": "supply", "low": 105, "high": 107, "ts": df.index[5].tz_localize("UTC")}
    monkeypatch.setattr(chart2, "chart_zones", lambda *a, **k: [zone])
    monkeypatch.setattr(chart2, "_profile", lambda *a: {"poc": 106 if a[-1] == "htf" else 102})
    structure = StructureFrame(state={layer.value: ["down"] * len(df) for layer in Layer})
    figure = chart2.build(df, structure, "short", htf_df=df, ltf_df=df,
                          layers={"vp", "zones"})
    htf, ltf = (annotation.text for annotation in figure.layout.annotations
                if "Supply " in annotation.text)
    assert "contains POC" in htf and "POC 106" in htf
    assert "contains POC" not in ltf and "POC 102" in ltf
    assert len([s for s in figure.layout.shapes if s.name and s.name.endswith("supply")]) == 2


def test_overlapping_structure_lines_keep_yellow_visible():
    from tests.fixtures import price_series

    df = price_series([100, 105, 102, 106, 104, 108])
    struct = replace(CFG.struct, ext_left=1, ext_right=1, int_left=1, int_right=1,
                     invalidate_bars=0)
    cfg = replace(CFG, struct=struct)
    figure = chart2.build(df, run(df, "TEST", "1h", cfg), "long", cfg=cfg,
                          layers={"breaks"}, frames={layer: df for layer in Layer})
    matches = [shape for shape in figure.layout.shapes if shape.y0 == df.high.iloc[3]]
    assert [shape.line.color for shape in matches] == [chart2.HTF_LINE, chart2.LTF_LINE]
    assert all(shape.line.dash == "solid" for shape in matches)
    assert matches[0].line.width >= matches[1].line.width + 2
    badge = next(a for a in figure.layout.annotations if a.name == "htf-structure-endpoint")
    assert badge.x == matches[0].x1 and badge.y == matches[0].y0
    assert "HTF 1h BULL BOS" in badge.text
    assert badge.font.color == chart2.HTF_LINE


def test_directional_volume_components_reconcile_to_original_total():
    import numpy as np
    from core.volume import profile_histogram
    from tests.fixtures import price_series

    df = price_series([100.0] * 24)
    df.iloc[:6, df.columns.get_loc("open")] = 99.8
    df.iloc[6:18, df.columns.get_loc("open")] = 100.2
    profile = profile_histogram(df)
    np.testing.assert_allclose(profile["hist"], profile["up"] + profile["down"])
    assert profile["up"].sum() == pytest.approx(0.375)
    assert profile["down"].sum() == pytest.approx(0.625)


def opposing_candles():
    from tests.fixtures import price_series

    df = price_series([100.0] * 60)
    df.iloc[35:37, :4] = [[103, 105, 102, 104], [104, 104.5, 99, 100]]
    df.iloc[45:47, :4] = [[97, 98, 95, 96], [96, 101, 95.5, 100]]
    return df


def test_zones_use_full_range_of_last_opposing_candle():
    from core.structure_map import chart_zones

    df = opposing_candles()
    zones = {zone["side"]: zone for trend in ("up", "down")
             for zone in chart_zones(df, CFG, trend=trend)}
    assert (zones["supply"]["low"], zones["supply"]["high"], zones["supply"]["ts"]) == (
        102, 105, df.index[35])
    assert (zones["demand"]["low"], zones["demand"]["high"], zones["demand"]["ts"]) == (
        95, 98, df.index[45])
    assert not chart_zones(df.iloc[:36], CFG, trend="down")
    df.iloc[-1, :4] = [106, 107, 105, 106]
    assert not chart_zones(df, CFG, trend="down")


def test_limit_execution_waits_for_trade_through_and_expires():
    from backtest.engine import run as simulate

    df = opposing_candles().iloc[:5].copy()
    df.iloc[1:4, :4] = [[101, 105, 100, 101], [101, 105, 99.8, 101], [101, 105, 100, 101]]
    order = {0: {"dir": "long", "limit": 100, "stop": 97, "tp1": 103, "tp2": 104}}
    cfg = replace(CFG, structure=replace(CFG.structure, max_wait_bars=1))
    curve, trades = simulate(df, order, cfg)
    assert trades.empty and curve.attrs["orders_placed"] == 1
    cfg = replace(cfg, structure=replace(cfg.structure, max_wait_bars=2))
    curve, trades = simulate(df, order, cfg)
    assert curve.attrs["orders_filled"] == 1
    assert trades.iloc[0]["entry"] == 100
    assert trades.iloc[0]["entry_ts"] == df.index[2]
    assert trades.iloc[0]["exit_ts"] == df.index[3]


def test_zone_history_is_unchanged_by_future_candles():
    from core.indicators import compute_all
    from core.levels import zones_by_bar
    from core.structure import find_swings

    df = opposing_candles()
    cfg = replace(CFG.structure, min_zone_touches=1)

    def snapshot(frame):
        swings = find_swings(frame, CFG.structure.swing_left, CFG.structure.swing_right)
        return zones_by_bar(frame, swings, compute_all(frame, CFG)["atr"], cfg)(38)

    assert snapshot(df) == snapshot(df.iloc[:39])
    assert snapshot(df)[0]


def test_zone_ranks_volume_over_recency_on_same_timeframe():
    import numpy as np
    from core.structure_map import chart_zones

    df = opposing_candles()
    df.iloc[30:33, :4] = [[108, 110, 107, 109], [112, 115, 111, 114], [114, 114.5, 99, 100]]
    centers = np.arange(95.0, 117.0)
    hist = np.zeros(len(centers))
    hist[centers == 113] = 0.8
    hist[centers == 104] = 0.2
    zones = chart_zones(df, CFG, trend="down", profile={"centers": centers, "hist": hist})
    assert len(zones) == 1
    assert zones[0]["ts"] == df.index[31]  # last green candle, immediately before the impulse
    assert zones[0]["profile_share"] == pytest.approx(0.8)
    assert not chart_zones(df, CFG, trend="unclear")


def test_initial_chart_fits_both_bos_levels_and_old_source_wicks():
    from core.models import StructureEvent, StructureFrame
    from tests.fixtures import price_series

    df = price_series([100.0] * 240)
    df.index = pd.date_range("2026-01-01", periods=len(df), freq="1h", tz="UTC")
    events = [
        StructureEvent("htf", "TEST", "1h", Layer.EXTERNAL, Label.BOS, "bear",
                       130, 30, 40, 40, None, "down"),
        StructureEvent("ltf", "TEST", "5m", Layer.INTERNAL, Label.BOS, "bull",
                       98, 220, 222, 222, None, "up"),
    ]
    frame = StructureFrame(events=events)
    fig = chart2.build(df, frame, "long", cfg=CFG, pair=("1h", "5m"),
                       chart_tf="1H", layers={"breaks"}, frames={layer: df for layer in Layer})
    badges = {a.name: a for a in fig.layout.annotations if a.name}
    assert badges["htf-structure-endpoint"].y == 130
    assert badges["ltf-structure-endpoint"].y == 98
    assert fig.layout.xaxis.range[0] < df.index[30]
    assert fig.layout.yaxis.range[0] < 98 < 130 < fig.layout.yaxis.range[1]


def test_hybrid_overlay_first_swing_has_no_previous_price():
    """Regression: the first high/low must not compare a float to None."""
    import numpy as np
    import plotly.graph_objects as go
    from chart import add_hybrid_structure_overlay

    idx = pd.date_range("2026-01-01", periods=60, freq="5min", tz="UTC")
    close = 100 + np.sin(np.arange(60) / 3) * 5
    df = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": np.ones(60),
    }, index=idx)
    fig = go.Figure()
    result = add_hybrid_structure_overlay(fig, df, CFG, "long")
    assert result is fig
    assert any(a.text in {"HH", "HL", "LH", "LL"} for a in fig.layout.annotations)
