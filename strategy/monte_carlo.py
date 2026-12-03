"""Opt-in research-only crypto Monte Carlo. Never used for live signal selection.

Samples contiguous closed-candle return blocks to retain some volatility
clustering. Results are conditional scenarios, NOT calibrated probabilities.
"""
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class MonteCarloResult:
    target_pct: float
    stop_pct: float
    neither_pct: float
    mean_net_r: float
    median_net_r: float
    p05_net_r: float
    p95_net_r: float
    simulations: int
    seed: int
    source_bars: int


def simulate(bars, direction, entry, stop, target, *, simulations=10000,
             horizon=48, block_size=6, seed=19, fee_bps=5.0,
             slippage_bps=2.0, min_history=240):
    """Run on chronological CLOSED OHLCV candles strictly before the signal.

    Caller must supply only pre-signal history. Block bootstrap samples
    consecutive normalized OHLC movements; both-hit candles count as STOP.
    A fill at the exact stop is assumed and can understate gap risk.
    """
    if direction not in ('long', 'short'):
        raise ValueError('Invalid direction')
    if not 100 <= simulations <= 10000 or not 1 <= horizon <= 288:
        raise ValueError('Unsupported simulation size')
    if not 1 <= block_size <= 48 or min_history < 100:
        raise ValueError('Invalid bootstrap configuration')
    if not all(math.isfinite(float(v)) for v in
               (entry, stop, target, fee_bps, slippage_bps)):
        raise ValueError('Non-finite input')
    if entry <= 0 or not 0 <= fee_bps <= 100 or not 0 <= slippage_bps <= 100:
        raise ValueError('Invalid prices or costs')
    sign = 1 if direction == 'long' else -1
    risk = sign * (entry - stop)
    if risk <= 0 or sign * (target - entry) <= 0:
        raise ValueError('Stop/target on wrong side')
    if bars is None or len(bars) < max(min_history, block_size + 2):
        raise ValueError('Insufficient closed pre-signal history')
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError('History must be ordered and unique')
    rows = []
    for i in range(1, len(bars)):
        prev = float(bars['close'].iloc[i - 1])
        row = bars.iloc[i]
        o, h, l, c = (float(row[k]) for k in ('open', 'high', 'low', 'close'))
        if not all(math.isfinite(v) and v > 0 for v in (prev, o, h, l, c)):
            raise ValueError('Invalid OHLC data')
        if l > min(o, c) or h < max(o, c):
            raise ValueError('Inconsistent OHLC data')
        rows.append((o / prev, h / prev, l / prev, c / prev))
    if len(rows) < block_size:
        raise ValueError('Insufficient bootstrap blocks')
    rng = random.Random(seed)
    outcomes = {'TARGET': 0, 'STOP': 0, 'NEITHER': 0}
    net_values = []
    cost_rate = (fee_bps + slippage_bps) / 10000.0
    max_start = len(rows) - block_size
    for _ in range(simulations):
        price = float(entry)
        status = 'NEITHER'
        exit_price = price
        used = 0
        while used < horizon and status == 'NEITHER':
            start = rng.randint(0, max_start)
            for o, h, l, c in rows[start:start + min(block_size, horizon - used)]:
                high, low = price * h, price * l
                used += 1
                if (low <= stop if sign == 1 else high >= stop):
                    status, exit_price = 'STOP', stop
                    break
                if (high >= target if sign == 1 else low <= target):
                    status, exit_price = 'TARGET', target
                    break
                price *= c
                exit_price = price
        outcomes[status] += 1
        net_values.append((sign * (exit_price - entry) -
                           (entry + exit_price) * cost_rate) / risk)
    net_values.sort()
    def quantile(p):
        pos = p * (len(net_values) - 1)
        a = int(pos)
        return net_values[a] + (net_values[min(a + 1, len(net_values)-1)] -
                                net_values[a]) * (pos - a)
    return MonteCarloResult(
        100 * outcomes['TARGET'] / simulations,
        100 * outcomes['STOP'] / simulations,
        100 * outcomes['NEITHER'] / simulations,
        sum(net_values) / simulations, quantile(.5), quantile(.05),
        quantile(.95), simulations, seed, len(bars))
