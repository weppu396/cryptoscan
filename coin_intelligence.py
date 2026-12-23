"""Transparent directional confluence scores for Coin Intelligence.

These are heuristic evidence scores, NOT calibrated probabilities or win rates.
Each side is scored independently; long and short scores do not need to sum to 100.
"""
from __future__ import annotations


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def score_direction(factors: list[tuple[str, str, float, float | None]]) -> dict:
    """Score directional evidence.

    factors are (key, label, weight, value), where value is -1..+1.
    Missing values are excluded from the denominator, never treated as bearish.
    """
    available = [(k, label, float(weight), _clip(value))
                 for k, label, weight, value in factors if value is not None]
    total_weight = sum(item[2] for item in available)
    if not available or total_weight <= 0:
        return {"score": 50, "coverage": 0, "details": [],
                "description": "Insufficient evidence"}
    weighted = sum(weight * value for _, _, weight, value in available) / total_weight
    score = round(max(0.0, min(100.0, 50.0 + 50.0 * weighted)))
    details = [
        {"factor": label, "impact": round(value * weight / total_weight * 50, 1),
         "reading": ("supports" if value > 0.15 else
                     "opposes" if value < -0.15 else "neutral")}
        for _, label, weight, value in available
    ]
    coverage = round(total_weight)
    if score >= 75:
        description = "Strong directional confluence"
    elif score >= 60:
        description = "Moderate directional confluence"
    elif score <= 25:
        description = "Very weak directional confluence"
    elif score <= 40:
        description = "Weak directional confluence"
    else:
        description = "Mixed directional evidence"
    return {"score": score, "coverage": coverage, "details": details,
            "description": description}


def _trend_value(state: str, side: str) -> float | None:
    if state in ("up", "down"):
        return 1.0 if state == ("up" if side == "long" else "down") else -1.0
    return 0.0 if state == "range" else None


def analyze_sides(*, bias: str, external: str, internal: str,
                  events: list, bar_index: int, candle_quality: dict,
                  zone_distance_atr: dict, in_zone: dict,
                  avwap_score: dict, volume_ratio: float | None,
                  candle_direction: str | None, close: float,
                  ema_fast: float | None, ema_slow: float | None,
                  rsi: float | None, adx: float | None) -> dict:
    """Return independent long/short evidence scores from closed-candle inputs."""
    result = {}
    for side in ("long", "short"):
        want = "up" if side == "long" else "down"
        bias_v = (1.0 if bias == want else -1.0) if bias in ("up", "down") else None
        event_v = 0.0
        recent = [e for e in events if getattr(e, "confirm_idx", -10_000) <= bar_index
                  and bar_index - getattr(e, "confirm_idx", -10_000) <= 20]
        if recent:
            event_v = 1.0 if recent[-1].direction == ("bull" if side == "long" else "bear") else -1.0
        q = candle_quality.get(side)
        candle_v = None if q is None else _clip((float(q) - 50.0) / 50.0)
        dist = zone_distance_atr.get(side)
        zone_v = (None if dist is None else
                  (1.0 if in_zone.get(side) else
                   0.5 if dist <= 1.0 else 0.15 if dist <= 2.0 else -0.35))
        av = avwap_score.get(side)
        av_v = None if av is None else _clip((float(av) - 50.0) / 50.0)
        vol_v = None
        if volume_ratio is not None and candle_direction in ("up", "down"):
            aligned = candle_direction == want
            if volume_ratio >= 1.5:
                vol_v = 1.0 if aligned else -0.8
            elif volume_ratio >= 1.1:
                vol_v = 0.5 if aligned else -0.4
            elif volume_ratio < 0.8:
                vol_v = -0.25
            else:
                vol_v = 0.0
        ema_v = None
        if ema_fast is not None and ema_slow is not None:
            if close > ema_fast > ema_slow:
                ema_v = 1.0 if side == "long" else -1.0
            elif close < ema_fast < ema_slow:
                ema_v = 1.0 if side == "short" else -1.0
            else:
                ema_v = 0.0
        rsi_v = None
        if rsi is not None:
            if side == "long":
                rsi_v = 1.0 if 50 <= rsi <= 68 else 0.35 if 42 <= rsi < 50 else -0.7 if rsi > 75 else -0.35 if rsi < 35 else 0.0
            else:
                rsi_v = 1.0 if 32 <= rsi <= 50 else 0.35 if 50 < rsi <= 58 else -0.7 if rsi < 25 else -0.35 if rsi > 65 else 0.0
        adx_v = None if adx is None else (0.35 if adx >= 22 else 0.0)
        factors = [
            ("htf", "Higher-timeframe bias", 16, bias_v),
            ("external", "External structure", 12, _trend_value(external, side)),
            ("internal", "Internal structure", 10, _trend_value(internal, side)),
            ("break", "Recent BOS / CHoCH", 10, event_v),
            ("candle", "Confirmation candle", 10, candle_v),
            ("zone", "Supply / demand proximity", 10, zone_v),
            ("avwap", "Anchored VWAP context", 8, av_v),
            ("volume", "Relative volume + candle direction", 8, vol_v),
            ("ema", "EMA alignment", 8, ema_v),
            ("rsi", "RSI momentum", 5, rsi_v),
            ("adx", "Trend strength", 3, adx_v),
        ]
        result[side] = score_direction(factors)
    return result
