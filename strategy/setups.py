"""strategy/setups.py - break-of-structure retest.

A break arms a pending retest of the level that broke. The HTF must not be
against the trade; a `range` or `unclear` HTF no longer kills the setup, which
is where most longs and shorts were being lost. Two pendings may be live at
once so a fresh break is not swallowed by an older one.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from core.candles import quality as candle_quality

MAX_PENDING = 2


@dataclass
class Setup:
    symbol: str
    direction: str
    pattern: str
    ts: pd.Timestamp
    entry: float
    stop: float
    tp1: float
    tp2: float
    atr: float
    rr: float
    score: float
    reasons: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def stop_atr(self) -> float:
        return abs(self.entry - self.stop) / self.atr

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def rr1(self) -> float:
        r = self.risk
        return abs(self.tp1 - self.entry) / r if r else 0.0

    @property
    def rr2(self) -> float:
        r = self.risk
        return abs(self.tp2 - self.entry) / r if r else 0.0

    @property
    def weighted_rr(self) -> float:
        """Expected R on a 50/50 partial exit. rr2 alone is never banked."""
        return 0.5 * self.rr1 + 0.5 * self.rr2


def _against(bias: str, direction: str) -> bool:
    return (direction == "long" and bias == "down") or \
           (direction == "short" and bias == "up")


def scan_bos_retest(sym, ltf, htf_b, ind, st, zones_up, zones_dn, cfg, *, zones_at=None):
    htf_b = np.asarray(htf_b)
    setups = []
    n = len(ltf)
    pends = []
    high_indices = st.get("active_high_idx")
    low_indices = st.get("active_low_idx")
    o, h, l, c = (ltf[x].values for x in ("open", "high", "low", "close"))
    tol_mult = cfg.structure.zone_tol_atr
    cap = cfg.risk.max_tp_r
    wait = max(1, int(cfg.structure.max_wait_bars))

    for t in range(n):
        bias = htf_b[t]

        if st["bos_up"].iat[t] and bias != "down":
            lvl = st["active_high"].iat[t]
            if not np.isnan(lvl):
                pends.append({"dir": "long", "level": float(lvl),
                              "expiry": t + wait, "created": t, "used": False,
                              "pivot": int(high_indices.iat[t]) if high_indices is not None else t})
        elif st["bos_dn"].iat[t] and bias != "up":
            lvl = st["active_low"].iat[t]
            if not np.isnan(lvl):
                pends.append({"dir": "short", "level": float(lvl),
                              "expiry": t + wait, "created": t, "used": False,
                              "pivot": int(low_indices.iat[t]) if low_indices is not None else t})

        pends = [p for p in pends if t <= p["expiry"] and not p["used"]][-MAX_PENDING:]
        if not pends:
            continue

        a = float(ind["atr"].iat[t])
        if not np.isfinite(a) or a <= 0:
            continue
        tol = tol_mult * a
        rng = float(h[t] - l[t])
        if rng <= 0:
            continue

        for pend in pends:
            if t <= pend["created"]:
                continue  # A breakout candle cannot also be its later retest.
            if _against(bias, pend["dir"]):
                pend["used"] = True
                continue
            lvl = pend["level"]
            if pend["dir"] == "long":
                touched = l[t] <= lvl + tol and h[t] >= lvl - tol
                if not touched:
                    continue
                cname, cq = candle_quality(ltf, t, a, "long")
                reject = c[t] > lvl and cq >= 60
                if not (reject or not cfg.structure.require_rejection_candle):
                    continue
                entry = float(c[t])
                stop = min(float(l[t]), lvl - tol) - cfg.risk.stop_buffer_atr * a
                risk = entry - stop
                if risk <= 0:
                    pend["used"] = True
                    continue
                tp1 = entry + 1.5 * risk
                known_up = zones_at(t)[0] if zones_at else zones_up
                nxt = [z for z in known_up if z["mid"] > entry + 0.5 * risk]
                raw_tp2 = max(entry + 3.0 * risk,
                              min(nxt, key=lambda z: z["mid"])["mid"] if nxt else 0.0)
                tp2 = min(raw_tp2, entry + cap * risk)
                setups.append(Setup(
                    sym, "long", "BOS_retest_long", ltf.index[t], entry, stop,
                    tp1, tp2, a, (tp2 - entry) / risk, 0.0,
                    ["HTF not against", f"bullish BOS above {lvl:,.6g}",
                     f"retest held with {cname or 'rejection'} ({cq})",
                     f"stop beyond swing + {cfg.risk.stop_buffer_atr} ATR"],
                    {"candle": cname, "candle_q": cq, "htf": str(bias),
                     "bos_level": lvl, "bos_time": ltf.index[pend["pivot"]] if pend["pivot"] >= 0 else None,
                     "breakout_time": ltf.index[pend["created"]], "retest_time": ltf.index[t]}))
                pend["used"] = True
            else:
                touched = h[t] >= lvl - tol and l[t] <= lvl + tol
                if not touched:
                    continue
                cname, cq = candle_quality(ltf, t, a, "short")
                reject = c[t] < lvl and cq >= 60
                if not (reject or not cfg.structure.require_rejection_candle):
                    continue
                entry = float(c[t])
                stop = max(float(h[t]), lvl + tol) + cfg.risk.stop_buffer_atr * a
                risk = stop - entry
                if risk <= 0:
                    pend["used"] = True
                    continue
                tp1 = entry - 1.5 * risk
                known_down = zones_at(t)[1] if zones_at else zones_dn
                nxt = [z for z in known_down if z["mid"] < entry - 0.5 * risk]
                raw_tp2 = min(entry - 3.0 * risk,
                              max(nxt, key=lambda z: z["mid"])["mid"] if nxt else 1e18)
                tp2 = max(raw_tp2, entry - cap * risk)
                setups.append(Setup(
                    sym, "short", "BOS_retest_short", ltf.index[t], entry, stop,
                    tp1, tp2, a, (entry - tp2) / risk, 0.0,
                    ["HTF not against", f"bearish BOS below {lvl:,.6g}",
                     f"retest rejected with {cname or 'rejection'} ({cq})",
                     f"stop beyond swing + {cfg.risk.stop_buffer_atr} ATR"],
                    {"candle": cname, "candle_q": cq, "htf": str(bias),
                     "bos_level": lvl, "bos_time": ltf.index[pend["pivot"]] if pend["pivot"] >= 0 else None,
                     "breakout_time": ltf.index[pend["created"]], "retest_time": ltf.index[t]}))
                pend["used"] = True

    return setups
