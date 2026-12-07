"""Seven explainable, closed-candle strategy candidates.

Rules are transparent hypotheses, NOT proven edges. All rolling extrema use
shift(1); the caller must pass only completed OHLCV candles.
"""
import numpy as np
import pandas as pd
from strategy.setups import Setup, scan_bos_retest
from core.structure import find_swings

STRATEGIES = (
    "BOS Retest", "Trend Pullback", "Momentum Breakout",
    "Range Reversal", "Liquidity Sweep", "EMA Reclaim",
    "Volatility Squeeze",
)


def _candidate(sym, df, ind, cfg, i, direction, pattern, reason, *, stop=None, quality=65):
    entry = float(df['close'].iloc[i]); a = float(ind['atr'].iloc[i])
    if not np.isfinite(a) or a <= 0 or entry <= 0:
        return None
    if stop is None:
        stop = float(df['low'].iloc[i]) - cfg.risk.stop_buffer_atr*a if direction == 'long' else float(df['high'].iloc[i]) + cfg.risk.stop_buffer_atr*a
    risk = (entry-stop) if direction == 'long' else (stop-entry)
    if not (np.isfinite(risk) and cfg.risk.min_stop_atr*a <= risk <= cfg.risk.max_stop_atr*a):
        return None
    tp1_r = max(1.5, min(float(cfg.risk.min_rr), 2.0))
    tp2_r = min(float(cfg.risk.max_tp_r), max(float(cfg.risk.min_rr), 3.0))
    if tp2_r < tp1_r:
        return None
    sign = 1 if direction == 'long' else -1
    return Setup(sym, direction, pattern, df.index[i], entry, float(stop),
                 entry + sign*tp1_r*risk, entry + sign*tp2_r*risk, a,
                 tp2_r, 0.0, [reason, 'closed-candle confirmation', 'ATR-based invalidation'],
                 {'candle_q': quality, 'strategy': pattern, 'confirmation': reason})


def scan_seven(sym, df, hb, ind, st, zu, zd, cfg, recent=3, *, zones_at=None, extra_targets=(), diagnostics=None, htf_pivots=()):
    """Return deduplicated candidates for the latest `recent` closed bars."""
    def count(reason):
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1
    if df is None or len(df) < 220:
        count("Insufficient indicator history")
        return []
    df = df.sort_index()
    close = df['close'].astype(float); high = df['high'].astype(float)
    low = df['low'].astype(float); vol = df['volume'].astype(float)
    ef = ind['ema_fast']; es = ind['ema_slow']; adx = ind['adx']; rsi = ind['rsi']
    atr = ind['atr']; vr = ind['vol_ratio']
    upper = high.rolling(20).max().shift(1)
    lower = low.rolling(20).min().shift(1)
    range_hi = high.rolling(35).max().shift(1)
    range_lo = low.rolling(35).min().shift(1)
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    width = 4*std / mid.replace(0, np.nan)
    squeeze = width.rolling(80).quantile(0.20).shift(1)
    hb = pd.Series(list(hb), index=df.index).fillna('unclear')
    out = []
    for s in scan_bos_retest(sym, df, hb.to_numpy(), ind, st, zu, zd, cfg, zones_at=zones_at):
        if s.ts >= df.index[max(0, len(df)-recent)]:
            s.meta['strategy'] = 'BOS Retest'
            out.append(s)
    for i in range(max(210, len(df)-max(1, int(recent))), len(df)):
        if not all(np.isfinite(float(v.iloc[i])) for v in (close, ef, es, adx, rsi, atr, vr, upper, lower, range_hi, range_lo, width)):
            continue
        a=float(atr.iloc[i]); p=float(close.iloc[i]); v=float(vr.iloc[i]); bias=str(hb.iloc[i]); trend=float(adx.iloc[i]); rs=float(rsi.iloc[i]);
        if a<=0: continue
        up = ef.iloc[i]>es.iloc[i] and bias!='down'
        down = ef.iloc[i]<es.iloc[i] and bias!='up'
        for direction in ('long','short'):
            sign=1 if direction=='long' else -1
            good = up if sign==1 else down
            # Trend pullback: previous bar touched fast EMA; this one closes back with trend.
            if good and trend>=20 and ((low.iloc[i-1]<=ef.iloc[i-1] and p>ef.iloc[i] and p>close.iloc[i-1]) if sign==1 else (high.iloc[i-1]>=ef.iloc[i-1] and p<ef.iloc[i] and p<close.iloc[i-1])):
                out.append(_candidate(sym,df,ind,cfg,i,direction,'Trend Pullback','EMA50 pullback and trend continuation',stop=(min(low.iloc[i-1],low.iloc[i])-0.25*a if sign==1 else max(high.iloc[i-1],high.iloc[i])+0.25*a)))
            # Momentum breakout: prior 20-bar boundary, volume and ADX.
            if good and trend>=22 and (p>upper.iloc[i] if sign==1 else p<lower.iloc[i]):
                out.append(_candidate(sym,df,ind,cfg,i,direction,'Momentum Breakout','20-bar breakout; volume is a quality confluence',stop=(upper.iloc[i]-a if sign==1 else lower.iloc[i]+a)))
            # Range reversal: weak trend, wick tests prior range boundary, closes back inside.
            if trend<22 and (low.iloc[i]<range_lo.iloc[i] and p>range_lo.iloc[i] and rs<48 if sign==1 else high.iloc[i]>range_hi.iloc[i] and p<range_hi.iloc[i] and rs>52):
                from strategy.range_geometry import detect_range
                # A historical 35-bar extreme alone is not proof of a range.
                # Require two confirmed touches on each reasonably parallel edge.
                channel = detect_range(df.iloc[i-35:i])
                if channel is not None:
                    out.append(_candidate(sym,df,ind,cfg,i,direction,'Range Reversal','Confirmed range/channel rejection in low ADX'))
            # Liquidity sweep: prior 20-bar extreme swept, reclaimed on close.
            if bias != ('down' if sign==1 else 'up') and (low.iloc[i]<lower.iloc[i]-0.05*a and p>lower.iloc[i] if sign==1 else high.iloc[i]>upper.iloc[i]+0.05*a and p<upper.iloc[i]):
                out.append(_candidate(sym,df,ind,cfg,i,direction,'Liquidity Sweep','Prior swing extreme swept and reclaimed'))
            # EMA reclaim: candle crosses EMA50 in the direction of EMA200 trend.
            if good and (close.iloc[i-1]<=ef.iloc[i-1] and p>ef.iloc[i] and rs>=50 if sign==1 else close.iloc[i-1]>=ef.iloc[i-1] and p<ef.iloc[i] and rs<=50):
                out.append(_candidate(sym,df,ind,cfg,i,direction,'EMA Reclaim','EMA50 close reclaim with EMA200 alignment'))
            # Volatility squeeze: prior narrow Bollinger width, current expansion.
            if good and np.isfinite(squeeze.iloc[i]) and width.iloc[i-1]<=squeeze.iloc[i] and (p>upper.iloc[i] if sign==1 else p<lower.iloc[i]):
                out.append(_candidate(sym,df,ind,cfg,i,direction,'Volatility Squeeze','Low-volatility compression and breakout; volume is a quality confluence'))
    # Targets are actual opposing pivots known at the signal, never fabricated R multiples.
    swings = find_swings(df, cfg.structure.swing_left, cfg.structure.swing_right)
    valid = []
    for s in out:
        count("Detected strategy trigger")
        if s is None or not np.isfinite(s.entry) or not np.isfinite(s.stop):
            count("Invalid stop or entry")
            continue
        i = df.index.get_loc(s.ts)
        sign = 1 if s.direction == 'long' else -1
        risk = sign * (s.entry - s.stop)
        if risk <= 0:
            continue
        levels = sorted({float(p['price']) for p in swings
                         if p['confirmed_at'] <= i and p['idx'] >= i - cfg.structure.zone_lookback
                         and p['type'] == ('H' if sign == 1 else 'L')
                         and sign * (float(p['price']) - s.entry) > 0},
                        key=lambda p: sign * (p - s.entry))
        # Extra targets are supplied only for a single closed signal bar.
        if recent == 1 and i == len(df) - 1:
            levels = sorted(set(levels).union(float(p) for p in extra_targets
                            if np.isfinite(p) and sign * (p - s.entry) > 0),
                            key=lambda p: sign * (p - s.entry))
        if htf_pivots:
            levels = sorted(set(levels).union(float(p[1]) for p in htf_pivots if p[0] <= s.ts and p[2] == ("H" if sign == 1 else "L") and sign*(p[1]-s.entry)>0), key=lambda p: sign*(p-s.entry))
        # Classic board only: distinguish already-cleared historical pivots
        # from unbroken obstacles. Never skip an intact obstacle to inflate R.
        if diagnostics is not None:
            active = set()
            for p in swings:
                k = p["confirmed_at"]
                price = float(p["price"])
                if k > i or p["idx"] < i - cfg.structure.zone_lookback or p["type"] != ("H" if sign == 1 else "L"):
                    continue
                if sign*(price-s.entry) <= 0:
                    continue
                closes = close.iloc[k:i+1]
                if not (sign*(closes-price)>0).any():
                    active.add(price)
            # HTF levels also remain obstacles unless a later closed LTF bar
            # has decisively crossed them; do not infer clearance outside history.
            for stamp, price, kind in htf_pivots:
                if stamp > s.ts or kind != ("H" if sign == 1 else "L") or sign*(price-s.entry)<=0:
                    continue
                if stamp < df.index[0] or not (sign*(close.loc[stamp:s.ts]-price)>0).any():
                    active.add(float(price))
            count("Cleared historical pivot levels removed") if len(active)<len(levels) else None
            levels = sorted(active,key=lambda p: sign*(p-s.entry))
        if not levels:
            count("No remaining structural target")
            continue
        if sign * (levels[0] - s.entry) / risk < 1.5:
            count("No structural TP1 at 1.5R before nearest obstacle")
            continue
        tp1 = levels[0]
        # One confirmed reachable structural target is enough for a candidate.
        # A second target is optional; never invent an R-multiple target.
        required_r = float(cfg.risk.min_rr)
        tp2 = next((p for p in levels[1:] if sign * (p - s.entry) / risk >= required_r
                    and sign * (p - tp1) >= 0.25 * s.atr), None)
        if tp2 is None:
            if sign * (tp1 - s.entry) / risk < required_r:
                count("No structural target at required R")
                continue
            tp2 = tp1
            s.meta['single_target'] = True
            count("Single confirmed structural target")
        s.tp1, s.tp2 = tp1, tp2
        s.rr = sign * (tp2 - s.entry) / risk
        s.meta['target_basis'] = 'confirmed opposing swing levels'
        s.meta['hybrid_family'] = ('Trend Continuation Hybrid' if s.pattern in
            ('BOS Retest', 'Trend Pullback', 'Momentum Breakout', 'EMA Reclaim', 'Volatility Squeeze')
            else 'Zone Reversal + Liquidity Sweep Hybrid')
        s.reasons.append('Structural targets; intervening levels may impede TP2')
        count("Structural targets passed")
        valid.append(s)
    return valid
