"""Manual research candidates with price-derived targets and closed-bar evidence."""
import math

import numpy as np
import pandas as pd

from core.candles import quality
from core.indicators import compute_all
from core.models import Layer
from core.opportunities import assess, ACTIVE
from core.structure import build_structure, find_swings
from core.structure2 import run
from core.tfs import chart_minutes
from strategy.setups import Setup, scan_bos_retest

PAIRS = (("30m", "3m"), ("1h", "5m"), ("4h", "30m"))


def _channel(df, swings, direction, atr, timestamp):
    """Two trend-side anchors and two independently confirmed far-side touches."""
    long = direction == "long"
    base = [s for s in swings if s["type"] == ("L" if long else "H")]
    opposite = [s for s in swings if s["type"] == ("H" if long else "L")]
    if len(base) < 2:
        return None
    a, b = base[-2:]
    slope = (b["price"] - a["price"]) / (b["idx"] - a["idx"])
    if (slope <= 0 if long else slope >= 0):
        return None
    opposite = [s for s in opposite if s["idx"] >= a["idx"]]
    if len(opposite) < 2:
        return None
    offsets = [(s["price"] - a["price"] - slope * (s["idx"] - a["idx"])) for s in opposite]
    edge = max(offsets) if long else min(offsets)
    if abs(edge) < atr or (edge <= 0 if long else edge >= 0):
        return None
    if sum(abs(value - edge) <= 0.35 * atr for value in offsets) < 2:
        return None
    base_line = a["price"] + slope * (np.arange(a["idx"], len(df)) - a["idx"])
    closes = df["close"].to_numpy()[a["idx"]:]
    if ((closes < base_line + min(0, edge) - 0.25 * atr)
            | (closes > base_line + max(0, edge) + 0.25 * atr)).any():
        return None
    step = df.index.to_series().diff().median()
    projected = a["price"] + slope * ((timestamp - df.index[a["idx"]]) / step)
    return projected, projected + edge, df.index[a["idx"]], df.index[b["idx"]], a["price"], b["price"]


def _net_rr(setup, cfg, target):
    friction = (cfg.costs.fee_bps + cfg.costs.slip_bps) / 10_000.0
    loss = setup.risk + (setup.entry + setup.stop) * friction
    return (abs(target - setup.entry) - (setup.entry + target) * friction) / loss


def signal_window(htf, ltf):
    """Swing signals may be revalidated for eight closed 30m candles."""
    bars = 8 if htf == "4h" else 4
    return bars * pd.Timedelta(minutes=chart_minutes(ltf))


def _structure_targets(levels, minimum_separation):
    """Keep the nearest exit. Prefer a distinct second target area."""
    if len(levels) < 2:
        return levels, []
    second = next((i for i in range(1, len(levels))
                   if abs(levels[i] - levels[0]) >= minimum_separation), 1)
    return [levels[0], levels[second]], levels[1:second]


def scan_pair(symbol, high, low, cfg, htf, ltf, now):
    if high is None or low is None or len(high) < 60:
        return []
    step = pd.Timedelta(minutes=chart_minutes(ltf))
    closed = low.loc[low.index + step <= now]
    window = signal_window(htf, ltf)
    if len(closed) < 60 or now - (closed.index[-1] + step) >= step:
        return []

    high_step = pd.Timedelta(minutes=chart_minutes(htf))
    latest_high = high.loc[high.index + high_step <= now]
    if len(latest_high) < 60 or now - (latest_high.index[-1] + high_step) >= 2 * high_step:
        return []
    state = run(latest_high, symbol, htf, cfg).state_at(Layer.EXTERNAL, len(latest_high) - 1)
    direction = {"up": "long", "down": "short"}.get(state)
    if direction is None:
        return []

    accepted = []
    for offset in range(int(window / step)):
        prefix = closed.iloc[:len(closed) - offset]
        if now - (prefix.index[-1] + step) >= window:
            break
        signal_now = prefix.index[-1] + step
        options = _scan_closed_pair(symbol, high, prefix, cfg, htf, ltf, signal_now)
        if htf == "4h":
            pullback = confirmed_swing_pullback(symbol, high, prefix, cfg, signal_now)
            if pullback is not None:
                options.append(pullback)
        for setup in options:
            status, reason = assess(setup, closed, max_age_bars=int(window / step) - 1, now=now,
                                    timeframe_seconds=step.total_seconds())
            if setup.direction == direction and status in ACTIVE:
                setup.meta.update(status=status, status_reason=reason)
                accepted.append(setup)
    return accepted



def diagnose_candle_failure(high, low, cfg, htf, ltf, now):
    """Read-only breakdown of why the latest LTF candle scored below 60."""
    try:
        h_step = pd.Timedelta(minutes=chart_minutes(htf))
        l_step = pd.Timedelta(minutes=chart_minutes(ltf))
        low = low.loc[low.index + l_step <= now]
        ts = low.index[-1]
        high = high.loc[high.index + h_step <= ts + l_step]
        bias = run(high, "", htf, cfg).state_at(Layer.EXTERNAL, len(high) - 1)
        if bias not in ("up", "down"):
            return "CANDLE_CONTEXT_UNAVAILABLE"
        direction = "long" if bias == "up" else "short"
        atr = float(compute_all(low, cfg)["atr"].iat[-1])
        if not math.isfinite(atr) or atr <= 0:
            return "CANDLE_ATR_INVALID"
        candle, score = quality(low, len(low) - 1, atr, direction)
        if score >= 60:
            return "CANDLE_NOW_PASSES"
        o, h, l, close = (float(low[k].iat[-1]) for k in ("open", "high", "low", "close"))
        span = h - l
        if span < 0.25 * atr:
            return "CANDLE_RANGE_BELOW_0_25_ATR"
        if (close <= o if direction == "long" else close >= o):
            return "CANDLE_OPPOSITE_OR_FLAT_BODY"
        body_ratio = abs(close - o) / span if span > 0 else 0
        if body_ratio < 0.7:
            return "CANDLE_DIRECTION_OK_BUT_PATTERN_NOT_CONFIRMED"
        return "CANDLE_STRONG_BODY_BUT_PATTERN_NOT_CONFIRMED"
    except Exception as error:
        return "CANDLE_DIAGNOSTIC_ERROR_" + type(error).__name__



def diagnose_pattern_conditions(high, low, cfg, htf, ltf, now):
    """Read-only pattern reasons from the same checkpoint rows as CSV export.

    The per-pattern condition checks live in diagnose_pattern_rows, so the
    dashboard and CSV cannot silently disagree about a candle's failure.
    """
    rows = diagnose_pattern_rows("", high, low, cfg, htf, ltf, now)
    if rows:
        return {row["Pattern"] + "__" + row["Failed Condition"]: 1 for row in rows}
    # A missing row is not necessarily a passing pattern: report context
    # separately rather than fabricating a failure reason.
    return {"NO_FAILED_PATTERN_ROWS": 1}

def diagnose_pattern_rows(symbol, high, low, cfg, htf, ltf, now):
    """Per-pattern, per-market read-only evidence for the latest closed candle."""
    try:
        h_step = pd.Timedelta(minutes=chart_minutes(htf))
        l_step = pd.Timedelta(minutes=chart_minutes(ltf))
        low = low.loc[low.index + l_step <= now]
        if len(low) < 3:
            return []
        ts = low.index[-1]
        high = high.loc[high.index + h_step <= ts + l_step]
        if len(high) < 60:
            return []
        bias = run(high, "", htf, cfg).state_at(Layer.EXTERNAL, len(high) - 1)
        if bias not in ("up", "down"):
            return []
        direction = "long" if bias == "up" else "short"
        atr = float(compute_all(low, cfg)["atr"].iat[-1])
        if not math.isfinite(atr) or atr <= 0:
            return []
        _, score = quality(low, len(low) - 1, atr, direction)
        if score >= 60:
            return []
        o, h, l, c = (float(low[k].iat[-1]) for k in ("open", "high", "low", "close"))
        po, pc = (float(low[k].iat[-2]) for k in ("open", "close"))
        span, body = h - l, abs(c - o)
        if span < 0.25 * atr or span <= 0:
            return []
        # Hammer and pin can pass regardless of candle body direction.
        ratio = body / span
        upper, lower = h - max(o, c), min(o, c) - l
        wick = lower if direction == "long" else upper
        bullish = direction == "long"
        checks = {
            "ENGULFING": [
                ("BODY_DIRECTION_INVALID", c > o if bullish else c < o),
                ("PREVIOUS_CANDLE_NOT_OPPOSITE", pc < po if bullish else pc > po),
                ("BODY_DOES_NOT_ENGULF", c >= po and o <= pc if bullish else c <= po and o >= pc),
                ("BODY_RATIO_BELOW_0_55", ratio >= 0.55)],
            "HAMMER_OR_SHOOTING_STAR": [
                ("REJECTION_WICK_BELOW_2X_BODY", wick >= 2 * body),
                ("REJECTION_WICK_BELOW_0_5_ATR", wick >= 0.5 * atr),
                ("BODY_RATIO_ABOVE_0_35", ratio <= 0.35),
                ("CLOSE_LOCATION_INVALID", c > l + 0.6 * span if bullish else c < h - 0.6 * span)],
            "PIN": [
                ("BODY_RATIO_ABOVE_0_25", ratio <= 0.25),
                ("REJECTION_WICK_BELOW_0_6_RANGE", wick >= 0.6 * span)],
            "MARUBOZU": [
                ("BODY_DIRECTION_INVALID", c > o if bullish else c < o),
                ("BODY_RATIO_BELOW_0_70", ratio >= 0.7),
                ("CLOSE_NOT_NEAR_EXTREME", c >= h - 0.15 * span if bullish else c <= l + 0.15 * span)],
        }
        base = {"Coin": symbol, "HTF": htf, "LTF": ltf,
                "Candle UTC": (ts + l_step).isoformat(),
                "Side": direction, "Score": score,
                "Open": o, "High": h, "Low": l, "Close": c,
                "Prev Open": po, "Prev Close": pc, "ATR": atr,
                "Body / Range": round(ratio, 4),
                "Rejection Wick / Body": round(wick / body, 4) if body else None,
                "Rejection Wick / ATR": round(wick / atr, 4),
                "Rejection Wick / Range": round(wick / span, 4)}
        return [dict(base, Pattern=name,
                     **{"Failed Condition": next((label for label, ok in tests if not ok),
                                                "ALL_CHECKS_PASS")})
                for name, tests in checks.items()]
    except Exception:
        return []


def diagnose_pair(high, low, cfg, htf, ltf, now):
    """Read-only checkpoint diagnosis; does not change trading decisions."""
    try:
        if high is None or low is None or len(high) < 60 or len(low) < 60:
            return "INSUFFICIENT_HISTORY"
        h_step = pd.Timedelta(minutes=chart_minutes(htf))
        l_step = pd.Timedelta(minutes=chart_minutes(ltf))
        low = low.loc[low.index + l_step <= now]
        if len(low) < 60:
            return "LTF_HISTORY_SHORT"
        ts = low.index[-1]
        high = high.loc[high.index + h_step <= ts + l_step]
        if len(high) < 60:
            return "HTF_HISTORY_SHORT"
        if ts + l_step - (high.index[-1] + h_step) >= 2 * h_step:
            return "HTF_DATA_STALE"
        structure = run(high, "", htf, cfg)
        bias = structure.state_at(Layer.EXTERNAL, len(high) - 1)
        if bias not in ("up", "down"):
            return "NO_HTF_TREND"
        direction = "long" if bias == "up" else "short"
        ind = compute_all(low, cfg)
        atr = float(ind["atr"].iat[-1])
        h_atr = float(compute_all(high, cfg)["atr"].iat[-1])
        if not all(math.isfinite(v) and v > 0 for v in (atr, h_atr)):
            return "ATR_INVALID"
        _, points = quality(low, len(low) - 1, atr, direction)
        if points < 60:
            return "CANDLE_SCORE_BELOW_60"
        # Diagnose the strategy gates without changing signal generation.
        sign = 1 if direction == "long" else -1
        entry = float(low["close"].iat[-1])
        swings = find_swings(high, cfg.struct.ext_left, cfg.struct.ext_right)
        swing_targets = sorted({s["price"] for s in swings
                                if s["type"] == ("H" if sign == 1 else "L")
                                and sign * (s["price"] - entry) > 0},
                               reverse=sign < 0)
        bos_options = []
        if named_confirmation and len(swing_targets) >= 2:
            history = pd.Series(structure.state[Layer.EXTERNAL.value],
                                index=high.index + h_step)
            aligned = history.reindex(low.index + l_step, method="ffill").fillna("unclear").to_numpy()
            bos_options = [s for s in scan_bos_retest(
                "", low, aligned, ind, build_structure(low, cfg.structure),
                [], [], cfg) if s.ts == ts and s.direction == direction]
        channel = _channel(high, swings, direction, h_atr, ts + l_step)
        channel_retest = False
        channel_targets = False
        if channel and named_confirmation:
            near, far, *_ = channel
            wick = float(low["low"].iat[-1] if sign == 1 else low["high"].iat[-1])
            previous_edge = float(low["high"].iat[-2] if sign == 1 else low["low"].iat[-2])
            channel_retest = (abs(wick - near) <= 0.35 * h_atr
                              and sign * (entry - near) > 0
                              and sign * (entry - previous_edge) > 0)
            if channel_retest:
                mid = (near + far) / 2.0
                targets = {p for p in [mid, far, *swing_targets]
                           if 0 < sign * (p - entry) <= sign * (far - entry)}
                channel_targets = len(targets) >= 2
        if not bos_options and not channel_retest:
            if len(swing_targets) < 2:
                return "INSUFFICIENT_OPPOSING_SWING_TARGETS_AND_NO_CHANNEL_RETEST"
            return "NO_BOS_OR_CHANNEL_RETEST_CONFIRMATION"
        if not bos_options and not channel_targets:
            return "CHANNEL_RETEST_WITHOUT_TWO_TARGETS"
        # The final strategy can still reject an option on stop distance,
        # assessment status or net reward. Report this as a combined gate.
        return "STRATEGY_OPTION_FAILED_FINAL_RISK_OR_STATUS"

    except Exception as error:
        return "DIAGNOSTIC_ERROR_" + type(error).__name__


def _scan_closed_pair(symbol, high, low, cfg, htf, ltf, now):
    if high is None or low is None or len(high) < 60 or len(low) < 60:
        return []
    h_step = pd.Timedelta(minutes=chart_minutes(htf))
    l_step = pd.Timedelta(minutes=chart_minutes(ltf))
    low = low.loc[low.index + l_step <= now]
    if len(low) < 60:
        return []
    ts = low.index[-1]
    high = high.loc[high.index + h_step <= ts + l_step]
    if len(high) < 60 or ts + l_step - (high.index[-1] + h_step) >= 2 * h_step:
        return []
    structure = run(high, symbol, htf, cfg)
    bias = structure.state_at(Layer.EXTERNAL, len(high) - 1)
    if bias not in ("up", "down"):
        return []
    direction = "long" if bias == "up" else "short"
    sign = 1 if direction == "long" else -1
    ind = compute_all(low, cfg)
    atr = float(ind["atr"].iat[-1])
    h_atr = float(compute_all(high, cfg)["atr"].iat[-1])
    if not all(math.isfinite(v) and v > 0 for v in (atr, h_atr)):
        return []
    candle, points = quality(low, len(low) - 1, atr, direction)
    # Swing continuation need not form a named single-candle pattern.
    # Require directional close beyond the previous wick, meaningful body
    # and at least average volume. Strategy and risk gates still apply.
    structural_confirmation = False
    if points < 60 and htf == "4h":
        o, h, l, c = (float(low[k].iat[-1]) for k in ("open", "high", "low", "close"))
        edge = float(low["high"].iat[-2] if sign == 1 else low["low"].iat[-2])
        ratio = float(ind["vol_ratio"].iat[-1])
        structural_confirmation = (
            h - l >= 0.5 * atr and sign * (c - o) >= 0.3 * atr
            and abs(c - o) >= 0.5 * (h - l)
            and sign * (c - edge) > 0
            and math.isfinite(ratio) and ratio >= 1.0)
        if structural_confirmation:
            candle = "Directional wick-break + volume (alternative confirmation)"
    named_confirmation = points >= 60 or structural_confirmation
    entry = float(low["close"].iat[-1])
    swings = find_swings(high, cfg.struct.ext_left, cfg.struct.ext_right)
    swing_targets = sorted({s["price"] for s in swings
                            if s["type"] == ("H" if sign == 1 else "L")
                            and sign * (s["price"] - entry) > 0}, reverse=sign < 0)

    def price(value):
        return f"{value:,.9g}"

    body = low.iloc[-1]
    vol_ratio = float(ind["vol_ratio"].iat[-1])
    close_stamp = ts + l_step
    options = []
    if len(swing_targets) >= 2:
        history = pd.Series(structure.state[Layer.EXTERNAL.value], index=high.index + h_step)
        aligned = history.reindex(low.index + l_step, method="ffill").fillna("unclear").to_numpy()
        for setup in scan_bos_retest(symbol, low, aligned, ind,
                                     build_structure(low, cfg.structure), [], [], cfg):
            if setup.ts != ts or setup.direction != direction:
                continue
            targets, intervening = _structure_targets(swing_targets, 0.5 * h_atr if htf == "4h" else 0)
            setup.tp1, setup.tp2 = targets
            setup.rr = setup.rr2
            setup.meta["strategy"] = "BOS Retest"
            events = [e for e in structure.live(len(high) - 1, Layer.EXTERNAL)
                      if e.label.value == "BOS" and e.direction == ("bull" if sign == 1 else "bear")]
            if events:
                event = max(events, key=lambda e: e.confirm_idx)
                setup.meta.update(htf_bos_level=float(event.level),
                                  htf_bos_time=high.index[event.swing_idx])
            breakout = setup.meta.get("breakout_time")
            if breakout in low.index:
                bi = low.index.get_loc(breakout)
                prior = low.iloc[max(0, bi - 20):bi]
                opposite = prior[prior["close"] < prior["open"]] if sign == 1 else prior[prior["close"] > prior["open"]]
                if not opposite.empty and sign * (float(low["close"].iat[bi]) - float(opposite["close"].iat[-1])) >= atr:
                    z = opposite.iloc[-1]
                    setup.meta.update(zone_time=opposite.index[-1],
                                      zone_low=float(z["low"]), zone_high=float(z["high"]))
                ratios = []
                for i in (bi, len(low) - 1):
                    baseline = low["volume"].iloc[max(0, i - 20):i]
                    mean = float(baseline.mean()) if len(baseline) == 20 else float("nan")
                    v = float(low["volume"].iat[i])
                    ratios.append(v / mean if math.isfinite(mean) and mean > 0 and math.isfinite(v) and v > 0 else None)
                setup.meta.update(breakout_volume_ratio=ratios[0], retest_volume_ratio=ratios[1],
                                  volume_status=("UNAVAILABLE" if None in ratios else
                                                 "PASS" if ratios[0] >= 1.0 and ratios[1] >= 1.0 else "FAIL"))
            setup.meta["retest_verified"] = bool(breakout is not None and breakout < ts and
                                                  sign * (entry - setup.meta["bos_level"]) > 0 and (points >= 60 or structural_confirmation))
            setup.meta["evidence_confirmed"] = bool(setup.meta.get("htf_bos_level") is not None
                and setup.meta.get("zone_low") is not None and setup.meta.get("volume_status") == "PASS"
                and setup.meta["retest_verified"])

            setup.reasons.extend([
                f"Closed retest entry {price(entry)} after reclaiming BOS wick {price(setup.meta['bos_level'])}.",
                f"Stop {price(setup.stop)} beyond the retest extreme or BOS buffer, whichever is farther, plus {cfg.risk.stop_buffer_atr:g} LTF ATR.",
                f"TP1 {price(setup.tp1)} and TP2 {price(setup.tp2)} are confirmed {htf} opposing swing prices.",
            ])
            if intervening:
                setup.reasons.append("TP2 requires clearing nearby swing levels at "
                                     + ", ".join(price(level) for level in intervening) + ".")
            options.append(setup)

    channel = _channel(high, swings, direction, h_atr, close_stamp)
    if channel:
        near, far, a_time, b_time, a_price, b_price = channel
        wick = float(body["low"] if sign == 1 else body["high"])
        previous_edge = float(low["high"].iat[-2] if sign == 1 else low["low"].iat[-2])
        if (abs(wick - near) <= 0.35 * h_atr and sign * (entry - near) > 0
                and sign * (entry - previous_edge) > 0):
            stop = (min(near, wick) if sign == 1 else max(near, wick)) - sign * cfg.risk.stop_buffer_atr * atr
            mid = (near + far) / 2.0
            # Nearby opposing swings can cap the channel projection.
            targets = sorted({p for p in [mid, far, *swing_targets]
                              if 0 < sign * (p - entry) <= sign * (far - entry)}, reverse=sign < 0)
            if len(targets) >= 2:
                targets, intervening = _structure_targets(targets, 0.5 * h_atr if htf == "4h" else 0)
                setup = Setup(symbol, direction, "Trend Channel Retest", ts, entry, stop,
                              targets[0], targets[1], atr, 0.0, 0.0,
                              [f"{htf} trend-side anchors {price(a_price)} ({a_time:%d %b %H:%M}) and {price(b_price)} ({b_time:%d %b %H:%M}) UTC. Two confirmed touches on the far side.",
                               f"Projected near boundary {price(near)}, midpoint {price(mid)}, far boundary {price(far)} at confirmation.",
                               f"Retest wick {price(wick)} reached the boundary tolerance, then closed through the prior {ltf} wick at {price(previous_edge)}.",
                               f"Stop {price(stop)} beyond both the channel line and retest wick, plus {cfg.risk.stop_buffer_atr:g} LTF ATR.",
                               *[f"TP{i} {price(p)} · " + ("channel midpoint" if p == mid else "opposite channel boundary" if p == far else f"confirmed {htf} opposing swing")
                                 for i, p in enumerate(targets[:2], 1)]],
                              {"strategy": "Trend Channel Retest",
                               "channel": {
                                   "start": a_time, "end": close_stamp,
                                   "anchor_a": {"time": a_time, "price": a_price},
                                   "anchor_b": {"time": b_time, "price": b_price},
                                   "confirmation_time": ts,
                                   "confirmation_price": entry,
                                   "retest_wick": wick,
                                   "lower": (a_price + min(0, far - near), min(near, far)),
                                   "upper": (a_price + max(0, far - near), max(near, far)),
                               }})
                if intervening:
                    setup.reasons.append("TP2 requires clearing nearer levels at "
                                         + ", ".join(price(level) for level in intervening) + ".")
                setup.rr = setup.rr2
                options.append(setup)

    # Additional swing strategies use only completed candles and the same
    # HTF direction, candle-quality and final risk gates as existing options.
    if len(low) >= 220:
        from strategy.multistrategy import scan_seven
        history = pd.Series(structure.state[Layer.EXTERNAL.value], index=high.index + h_step)
        aligned = history.reindex(low.index + l_step, method="ffill").fillna("unclear")
        allowed = {"Trend Pullback", "EMA Reclaim", "Liquidity Sweep",
                   "Momentum Breakout", "Volatility Squeeze"}
        for candidate in scan_seven(symbol, low, aligned, ind,
                                    build_structure(low, cfg.structure), [], [], cfg, recent=1, extra_targets=swing_targets):
            if candidate.ts != ts or candidate.direction != direction or candidate.meta.get("strategy", candidate.pattern) not in allowed:
                continue
            # Each strategy has its own trigger; require directional body and volume independently.
            if sign * (entry - float(body["open"])) < 0.2 * atr or not math.isfinite(vol_ratio) or vol_ratio < 1.0:
                continue
            # Keep the nearest structural obstacle as TP1. A farther confirmed
            # HTF pivot may supply TP2; never invent a target.
            levels = sorted({candidate.tp1, candidate.tp2, *swing_targets},
                            key=lambda p: sign * (p - candidate.entry))
            risk = candidate.risk
            if risk <= 0 or sign * (levels[0] - candidate.entry) < 1.5 * risk:
                continue
            target = next((p for p in levels[1:]
                           if sign * (p - candidate.entry) >= 3.0 * risk
                           and sign * (p - levels[0]) >= 0.25 * atr), None)
            if target is None:
                continue
            candidate.tp1, candidate.tp2 = levels[0], target
            candidate.rr = candidate.rr2
            candidate.meta.update(strategy=candidate.meta.get("strategy", candidate.pattern),
                                  target_basis="confirmed HTF/LTF swing levels",
                                  evidence_confirmed=False)
            candidate.reasons.append("Research candidate: verify structure, zone and volume manually.")
            options.append(candidate)

    accepted = []
    for setup in options:
        if not cfg.risk.min_stop_atr <= setup.stop_atr <= cfg.risk.max_stop_atr:
            continue
        status, reason = assess(setup, low, max_age_bars=0,
                                now=now, timeframe_seconds=l_step.total_seconds())
        net1, net2 = (_net_rr(setup, cfg, target) for target in (setup.tp1, setup.tp2))
        if status not in ACTIVE or net1 < 1.0 or setup.rr1 < 1.5 or setup.rr2 < 3.0:
            continue
        setup.meta.update(htf=htf, ltf=ltf, status=status, status_reason=reason,
                          net_tp1=net1, net_tp2=net2, net_weighted=(net1 + net2) / 2,
                          candle=candle, candle_score=points, structural_confirmation=structural_confirmation, confirmed_at=close_stamp)
        setup.reasons.insert(0, f"{htf} {bias} structure · {ltf} {candle} ({points}/100), confirmed {close_stamp:%d %b %H:%M} UTC. O {price(body['open'])} / H {price(body['high'])} / L {price(body['low'])} / C {price(body['close'])}. Volume {vol_ratio:.2f}× baseline.")
        accepted.append(setup)
    return accepted


def shortlist(candidates):
    """Return up to six plans, prioritizing swing and allowing one per coin."""
    best = sorted(candidates, key=lambda s: (-s.meta["net_tp2"], -s.meta["net_weighted"],
                                            -s.meta["candle_score"], s.symbol))
    chosen, used = [], set()
    for swing in (True, False):
        limit = 6 - len(chosen)
        if limit == 0:
            break
        count = 0
        for setup in best:
            coin = setup.symbol.split("/")[0]
            if (setup.meta["htf"] == "4h") != swing or coin in used:
                continue
            chosen.append(setup)
            used.add(coin)
            count += 1
            if count == limit:
                break
    return chosen


def swing_watch(symbol, high, low, cfg, now):
    """Hypothetical pullback plans, never executable signals."""
    if high is None or low is None:
        return None
    high = high.loc[high.index + pd.Timedelta(hours=4) <= now]
    low = low.loc[low.index + pd.Timedelta(minutes=30) <= now]
    if len(high) < 60 or len(low) < 60:
        return None
    if now - high.index[-1] >= pd.Timedelta(hours=8) or now - low.index[-1] >= pd.Timedelta(hours=1):
        return None
    bias = run(high, symbol, "4h", cfg).state_at(Layer.EXTERNAL, len(high)-1)
    if bias not in ("up", "down"):
        return None
    sign = 1 if bias == "up" else -1
    ind = compute_all(low, cfg)
    atr = float(ind["atr"].iat[-1])
    current = float(low["close"].iat[-1])
    if not math.isfinite(atr) or atr <= 0 or not math.isfinite(current):
        return None
    pivots = find_swings(low, cfg.structure.swing_left, cfg.structure.swing_right)
    hp = find_swings(high, cfg.struct.ext_left, cfg.struct.ext_right)
    supports = [p for p in pivots if p["confirmed_at"] <= len(low)-1
                and p["idx"] >= len(low)-48 and p["type"] == ("L" if sign == 1 else "H")]
    targets = [float(p["price"]) for p in hp if p["confirmed_at"] <= len(high)-1
               and p["type"] == ("H" if sign == 1 else "L")]
    targets += [float(p["price"]) for p in pivots if p["confirmed_at"] <= len(low)-1
                and p["type"] == ("H" if sign == 1 else "L")]
    plans = []
    for p in supports:
        level = float(p["price"])
        entry = level + sign * 0.5 * atr
        stop = level - sign * cfg.risk.stop_buffer_atr * atr
        risk = sign * (entry-stop)
        if risk <= 0 or stop <= 0 or entry <= 0 or not 0 <= sign*(current-entry) <= 3*atr:
            continue
        if not cfg.risk.min_stop_atr <= risk/atr <= cfg.risk.max_stop_atr:
            continue
        after = low.iloc[p["confirmed_at"]+1:]
        if (after["low"] <= stop).any() if sign == 1 else (after["high"] >= stop).any():
            continue
        levels = sorted({v for v in targets if v > 0 and sign*(v-entry)>0}, key=lambda v: sign*(v-entry))
        if not levels or sign*(levels[0]-entry)<1.5*risk:
            continue
        tp2 = next((v for v in levels[1:] if sign*(v-entry)>=3*risk and sign*(v-levels[0])>=0.25*atr), None)
        if tp2 is None or sign*(levels[0]-current)<=0:
            continue
        plans.append({"Coin":symbol,"Side":"LONG" if sign==1 else "SHORT",
                      "Strategy":"Potential swing pullback","Current":current,"Entry":entry,"SL":stop,
                      "TP1":levels[0],"TP2":tp2,"TP1 R":round(sign*(levels[0]-entry)/risk,2),
                      "TP2 R":round(sign*(tp2-entry)/risk,2),
                      "Pending":"Pullback to entry area + fresh 30m rejection and volume",
                      "Status":"WATCH ONLY"})
    return max(plans,key=lambda p:p["TP2 R"],default=None)


def confirmed_swing_pullback(symbol, high, low, cfg, now):
    """Reconstruct a watch plan before the trigger, then validate the closed rejection."""
    if len(low) < 62:
        return None
    ts = low.index[-1]
    plan = swing_watch(symbol, high, low.iloc[:-1], cfg, ts)
    if plan is None:
        return None
    direction = plan["Side"].lower()
    sign = 1 if direction == "long" else -1
    ind = compute_all(low, cfg)
    atr = float(ind["atr"].iat[-1])
    ratio = float(ind["vol_ratio"].iat[-1])
    o, h, l, c = (float(low[k].iat[-1]) for k in ("open", "high", "low", "close"))
    if not all(math.isfinite(v) for v in (atr, ratio, o, h, l, c)) or atr <= 0:
        return None
    wick = l if sign == 1 else h
    edge = float(low["high" if sign == 1 else "low"].iat[-2])
    if not (sign*(wick-plan["Entry"]) <= 0.15*atr
            and sign*(wick-plan["SL"]) > 0
            and sign*(c-plan["Entry"]) >= 0
            and sign*(c-o) >= 0.2*atr
            and ratio >= 1.0):
        return None
    candle, points = quality(low, len(low)-1, atr, direction)
    if points < 60 and sign*(c-edge) <= 0:
        return None
    stop = plan["SL"]
    risk = sign*(c-stop)
    if risk <= 0 or not cfg.risk.min_stop_atr <= risk/atr <= cfg.risk.max_stop_atr:
        return None
    if sign*(plan["TP1"]-c) < 1.5*risk or sign*(plan["TP2"]-c) < 3*risk:
        return None
    if sign*(plan["TP1"]-(h if sign == 1 else l)) <= 0:
        return None
    setup = Setup(symbol, direction, "Swing Pivot Pullback", ts, c, stop,
                  plan["TP1"], plan["TP2"], atr, 0.0, 0.0,
                  ["Prior closed-bar watch plan reached; directional rejection with average or higher volume.",
                   "Entry repriced at confirmation close; original structural stop and targets retained.",
                   "Manual chart verification required."],
                  {"strategy":"Swing Pivot Pullback","htf":"4h","ltf":"30m",
                   "candle":candle,"candle_score":points,"confirmed_at":now,
                   "evidence_confirmed":False,"target_basis":"prior confirmed swing pivots"})
    setup.rr = setup.rr2
    net1, net2 = (_net_rr(setup,cfg,t) for t in (setup.tp1,setup.tp2))
    if net1 < 1.0:
        return None
    setup.meta.update(net_tp1=net1,net_tp2=net2,net_weighted=(net1+net2)/2)
    return setup
