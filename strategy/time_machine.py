"""Optional, deterministic historical trade replay. No trading or scanner side effects.

Replay a fixed entry/stop/target over closed OHLC candles. This is an
outcome diagnostic, not a predictive probability or a replacement for
walk-forward strategy backtesting.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ReplayResult:
    status: str
    bars: int
    gross_r: float
    net_r: float
    exit_price: float
    reason: str


def replay_trade(bars, direction, entry, stop, target, *, fee_bps=5.0,
                 slippage_bps=2.0, max_bars=96):
    """Evaluate bars AFTER signal. Same-bar stop/target is conservatively a stop.

    Assumes entry at the given price before the first supplied bar; the caller
    must explicitly establish that entry was achievable. The first row is
    therefore an outcome bar, never the signal bar. Fees are round-trip,
    slippage is charged on both entry and exit.
    """
    vals = (entry, stop, target, fee_bps, slippage_bps)
    if not all(math.isfinite(float(x)) for x in vals):
        raise ValueError("Non-finite trade inputs")
    if direction not in ("long", "short"):
        raise ValueError("Invalid direction")
    if not (0 <= fee_bps <= 100 and 0 <= slippage_bps <= 100):
        raise ValueError("Invalid execution costs")
    sign = 1 if direction == "long" else -1
    risk = sign * (entry - stop)
    if entry <= 0 or risk <= 0 or sign * (target - entry) <= 0:
        raise ValueError("Invalid entry/stop/target geometry")
    if max_bars < 1:
        raise ValueError("max_bars must be positive")
    if bars is None or len(bars) == 0:
        return ReplayResult("NO_DATA", 0, 0.0, 0.0, entry, "No future candles")
    result = None
    last_close = entry
    for count, (_, bar) in enumerate(bars.iloc[:max_bars].iterrows(), 1):
        hi, lo, close = (float(bar[x]) for x in ("high", "low", "close"))
        if not all(math.isfinite(x) for x in (hi, lo, close)) or lo <= 0 or lo > hi or not lo <= close <= hi:
            raise ValueError("Invalid OHLC bar")
        last_close = close
        hit_stop = lo <= stop if sign == 1 else hi >= stop
        hit_target = hi >= target if sign == 1 else lo <= target
        if hit_stop:
            result = ("STOP", count, stop, "Stop touched; stop wins ambiguous bar")
            break
        if hit_target:
            result = ("TARGET", count, target, "Target touched")
            break
    if result is None:
        result = ("TIMEOUT", min(len(bars), max_bars), last_close, "Horizon expired")
    status, count, exit_price, reason = result
    gross = sign * (exit_price - entry) / risk
    costs = (entry + exit_price) * (fee_bps + slippage_bps) / 10000.0 / risk
    return ReplayResult(status, count, gross, gross - costs, exit_price, reason)
