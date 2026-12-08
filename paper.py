"""paper.py - forward test. Same tickets, no money."""
import json
import os
import tempfile
import pathlib
import uuid

import pandas as pd
from filelock import FileLock

BOOK = pathlib.Path(os.environ.get("CRYPTOSCAN_STATE_DIR", "./state")) / "paper.json"


def _load() -> list:
    return json.loads(BOOK.read_text()) if BOOK.exists() else []


def _save(rows: list) -> None:
    BOOK.parent.mkdir(exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="paper-", suffix=".tmp", dir=BOOK.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, BOOK)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _lock():
    BOOK.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(f"{BOOK}.lock", timeout=5)


def open_trade(symbol, direction, entry, stop, tp1, tp2, qty, equity, reason="",
               *, signal=None):
    plan = {"symbol": symbol, "dir": direction, "entry": entry,
            "stop": stop, "tp1": tp1, "tp2": tp2}
    signal = list(signal) if signal is not None else None
    with _lock():
        rows = _load()
        for row in rows:
            if signal is not None and row.get("signal") == signal:
                return False
            if row["state"] == "OPEN" and all(row.get(k) == v for k, v in plan.items()):
                if signal is None or row.get("signal") is None or row["signal"][0] == signal[0]:
                    return False
        rows.append({"id": uuid.uuid4().hex[:8], **plan, "signal": signal,
                     "qty": qty, "equity0": equity, "reason": reason,
                     "ts": pd.Timestamp.utcnow().isoformat(), "state": "OPEN",
                     "exit": None, "r": None})
        _save(rows)
    return True


def close_trade(tid, price, tag):
    with _lock():
        rows = _load()
        for r in rows:
            if r["id"] == tid and r["state"] == "OPEN":
                sign = 1 if r["dir"] == "long" else -1
                risk = abs(r["entry"] - r["stop"]) or 1e-9
                r["exit"], r["state"], r["tag"] = price, "CLOSED", tag
                r["r"] = round((price - r["entry"]) * sign / risk, 3)
                _save(rows)
                return


def book() -> list:
    return _load()


def open_rows() -> list:
    return [r for r in _load() if r["state"] == "OPEN"]


def stats() -> dict:
    done = [r for r in _load() if r["state"] == "CLOSED" and r["r"] is not None]
    if not done:
        return {"n": 0}
    rs = [r["r"] for r in done]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    gl = abs(sum(losses))
    return {"n": len(rs), "win_rate": round(len(wins) / len(rs) * 100, 1),
            "avg_r": round(sum(rs) / len(rs), 3),
            "pf": round(sum(wins) / gl, 2) if gl else None,
            "best": max(rs), "worst": min(rs),
            "expectancy": round(sum(rs) / len(rs), 3)}


def gate() -> tuple[bool, str]:
    """Promotion gate. 30 trades minimum, profit factor at least 1.0."""
    s = stats()
    if s["n"] < 30:
        return False, f"{s['n']}/30 trades — keep going"
    if (s.get("pf") or 0) < 1.0:
        return False, f"profit factor {s.get('pf')} under 1.0"
    if (s.get("avg_r") or 0) <= 0:
        return False, f"expectancy {s.get('avg_r')}R is not positive"
    return True, "cleared — eligible for live at 0.25% risk"


def forward_check(load_candles, *, venue=None):
    """Evaluate forward tests on demand using CLOSED 1m OHLCV only.

    This is not a background service. Ambiguous same-bar outcomes remain
    unresolved rather than pretending to know intrabar execution order.
    """
    from datetime import datetime, timezone
    updates = []
    with _lock():
        rows = _load()
        for row in rows:
            if row.get("kind") != "FORWARD" or row.get("state") != "OPEN":
                continue
            try:
                df = load_candles(row["symbol"])
                if df is None or len(df) < 2:
                    updates.append((row["symbol"], "NO_DATA"))
                    continue
                df = df.sort_index().iloc[:-1]  # never use forming candle
                start = pd.Timestamp(row["ts"])
                start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
                idx = pd.to_datetime(df.index, utc=True)
                df = df.loc[idx > start]
                # Preserve the cursor so each closed candle is processed once.
                cursor = row.get("last_checked")
                if cursor:
                    c = pd.Timestamp(cursor)
                    c = c.tz_localize("UTC") if c.tzinfo is None else c.tz_convert("UTC")
                    df = df.loc[pd.to_datetime(df.index, utc=True) > c]
                if df.empty:
                    updates.append((row["symbol"], row.get("phase", "WAIT_ENTRY")))
                    continue
                side = 1 if row["dir"] == "long" else -1
                entry, stop, target = (float(row[k]) for k in ("entry", "stop", "tp2"))
                phase = row.get("phase", "WAIT_ENTRY")
                for ts, candle in df.iterrows():
                    hi, lo = float(candle["high"]), float(candle["low"])
                    row["last_checked"] = pd.Timestamp(ts).isoformat()
                    if phase == "WAIT_ENTRY":
                        if lo <= entry <= hi:
                            phase = "ACTIVE"
                            row["activated_at"] = pd.Timestamp(ts).isoformat()
                        elif (side == 1 and lo <= stop) or (side == -1 and hi >= stop):
                            # Entry never reached; stop-side movement alone isn't a fill.
                            continue
                        else:
                            continue
                    hit_stop = lo <= stop if side == 1 else hi >= stop
                    hit_target = hi >= target if side == 1 else lo <= target
                    if hit_stop and hit_target:
                        phase = "AMBIGUOUS"
                        row["state"] = "REVIEW"
                        row["tag"] = "Both stop and TP2 touched in one candle; execution order unknown"
                        break
                    if hit_stop or hit_target:
                        row["state"] = "CLOSED"
                        row["exit"] = stop if hit_stop else target
                        row["tag"] = "SL" if hit_stop else "TP2"
                        row["r"] = round((row["exit"] - entry) * side / abs(entry - stop), 3)
                        phase = row["tag"]
                        break
                row["phase"] = phase
                updates.append((row["symbol"], phase))
            except Exception as error:
                updates.append((row["symbol"], "ERROR: " + type(error).__name__))
        _save(rows)
    return updates


def start_forward(symbol, direction, entry, stop, tp1, tp2, strategy, venue, signal):
    """Lock an immutable signal plan without placing any order."""
    if not all(isinstance(x, (int, float)) and __import__("math").isfinite(x) for x in (entry, stop, tp1, tp2)):
        raise ValueError("Invalid plan levels")
    if entry == stop or (direction == "long" and not stop < entry < tp2) or (direction == "short" and not stop > entry > tp2):
        raise ValueError("Invalid stop/target ordering")
    with _lock():
        rows = _load()
        signal_id = str(signal)
        if any(r.get("kind") == "FORWARD" and r.get("signal_id") == signal_id for r in rows):
            return False
        rows.append({"id": uuid.uuid4().hex[:8], "kind": "FORWARD",
                     "symbol": symbol, "dir": direction, "entry": float(entry),
                     "stop": float(stop), "tp1": float(tp1), "tp2": float(tp2),
                     "strategy": strategy, "venue": venue, "signal_id": signal_id,
                     "ts": pd.Timestamp.utcnow().isoformat(), "state": "OPEN",
                     "phase": "WAIT_ENTRY", "last_checked": None,
                     "exit": None, "r": None, "qty": 0, "equity0": 0})
        _save(rows)
    return True
