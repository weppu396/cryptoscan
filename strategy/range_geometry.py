"""Confirmed, non-repainting geometry for the Classic Range Reversal strategy.

A range needs at least two distinct confirmed highs and lows, reasonably
parallel boundaries, and contained price action. No future bars are read.
"""
import numpy as np


def detect_range(window, *, pivot_span=2, min_touches=2):
    """Return (upper_start, upper_end, lower_start, lower_end) or None.

    window contains only CLOSED candles before the candidate trigger.
    Coordinates are relative to its first bar, and may be extrapolated
    to the trigger. A mildly rising/falling channel is allowed.
    """
    if window is None or len(window) < 20:
        return None
    highs = window["high"].to_numpy(dtype=float)
    lows = window["low"].to_numpy(dtype=float)
    n = len(highs)
    if not (np.isfinite(highs).all() and np.isfinite(lows).all()):
        return None
    width = float(np.max(highs) - np.min(lows))
    if width <= 0:
        return None
    # Right-side confirmation is strictly within the historical window.
    tops = [i for i in range(pivot_span, n-pivot_span)
            if highs[i] >= max(highs[i-pivot_span:i]) and
            highs[i] > max(highs[i+1:i+pivot_span+1])]
    bots = [i for i in range(pivot_span, n-pivot_span)
            if lows[i] <= min(lows[i-pivot_span:i]) and
            lows[i] < min(lows[i+1:i+pivot_span+1])]
    if len(tops) < min_touches or len(bots) < min_touches:
        return None
    # Prefer most recent confirmed contacts, avoiding ancient pivots.
    tops, bots = tops[-6:], bots[-6:]
    if tops[-1] - tops[0] < 5 or bots[-1] - bots[0] < 5:
        return None
    top_slope, top_base = np.polyfit(tops, highs[tops], 1)
    bot_slope, bot_base = np.polyfit(bots, lows[bots], 1)
    if not np.isfinite([top_slope, top_base, bot_slope, bot_base]).all():
        return None
    # Slopes must be near-parallel and modest relative to channel height.
    mid_x = (n-1)/2
    gap = (top_base + top_slope*mid_x) - (bot_base + bot_slope*mid_x)
    if gap <= width * .12:
        return None
    if abs(top_slope-bot_slope)*(n-1) > gap*.35:
        return None
    if max(abs(top_slope), abs(bot_slope))*(n-1) > gap*.85:
        return None
    x = np.arange(n)
    top_line = top_base + top_slope*x
    bot_line = bot_base + bot_slope*x
    # Reject lines cutting through a substantial part of the candles.
    tolerance = max(width*.045, gap*.09)
    if np.mean(highs > top_line + tolerance) > .16:
        return None
    if np.mean(lows < bot_line - tolerance) > .16:
        return None
    if np.any(top_line <= bot_line):
        return None
    return (float(top_base), float(top_base+top_slope*(n-1)),
            float(bot_base), float(bot_base+bot_slope*(n-1)))
