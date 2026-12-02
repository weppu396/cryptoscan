"""Standalone live stop watcher. Run as a persistent worker, NOT inside Streamlit.
Requires: pip install ccxt (ccxt.pro included in recent ccxt distributions).
Signals are registered in a shared SQLite database by the application.
This process must run on an always-on host with persistent storage.
"""
import asyncio
import json
import os
import sqlite3
import time
from datetime import datetime, timezone

import ccxt.async_support as ccxt_async
try:
    import ccxt.pro as ccxt_pro
except ImportError:
    ccxt_pro = None

DB = os.environ.get("CRYPTOSCAN_SIGNALS_DB", "signals.sqlite3")
EXCHANGE = os.environ.get("CRYPTOSCAN_MONITOR_EXCHANGE", "bingx")
STALE_SECONDS = 15


def connect():
    db = sqlite3.connect(DB, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS signals (
        id TEXT PRIMARY KEY, exchange TEXT NOT NULL, symbol TEXT NOT NULL,
        direction TEXT NOT NULL CHECK(direction IN ('long','short')),
        stop REAL NOT NULL, confirmed_ms INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'MONITORING',
        hit_ms INTEGER, hit_price REAL, updated_ms INTEGER NOT NULL)""")
    db.commit()
    return db


def register(db, signal_id, exchange, symbol, direction, stop, confirmed_ms):
    """Immutable signal ID: never reactivate an invalidated signal."""
    if direction not in ("long", "short") or stop <= 0:
        raise ValueError("Invalid stop signal")
    db.execute("""INSERT OR IGNORE INTO signals
        (id,exchange,symbol,direction,stop,confirmed_ms,updated_ms)
        VALUES (?,?,?,?,?,?,?)""",
        (signal_id,exchange,symbol,direction,float(stop),int(confirmed_ms),int(time.time()*1000)))
    db.commit()


def invalidate(db, signal_id, price, when_ms):
    db.execute("""UPDATE signals SET status='SL_HIT',hit_ms=?,hit_price=?,updated_ms=?
        WHERE id=? AND status='MONITORING'""",
        (int(when_ms),float(price),int(time.time()*1000),signal_id))
    db.commit()


def active(db):
    return db.execute("""SELECT id,symbol,direction,stop,confirmed_ms FROM signals
        WHERE exchange=? AND status='MONITORING'""",(EXCHANGE,)).fetchall()


def breached(direction, stop, price):
    return price >= stop if direction == "short" else price <= stop


async def backfill(exchange, db, signal):
    sid,symbol,direction,stop,confirmed_ms = signal
    since = confirmed_ms
    now = int(time.time()*1000)
    # Fail closed if historical continuity cannot be established.
    while since < now:
        candles = await exchange.fetch_ohlcv(symbol, "1m", since=since, limit=500)
        if not candles or candles[0][0] > since + 60000:
            return False
        for row in candles:
            ts,_,high,low,_,_ = row
            if ts + 60000 <= confirmed_ms:
                continue
            price = high if direction == "short" else low
            if breached(direction,stop,price):
                invalidate(db,sid,price,ts)
                return True
        next_since = candles[-1][0]+60000
        if next_since <= since:
            return False
        since = next_since
        if len(candles) < 500:
            break
    return True


async def watch_symbol(exchange, db, symbol):
    while True:
        try:
            trades = await exchange.watch_trades(symbol)
            for trade in trades:
                price, ts = trade.get("price"), trade.get("timestamp")
                if price is None or ts is None:
                    continue
                for sid,sym,direction,stop,confirmed in active(db):
                    if sym == symbol and ts >= confirmed and breached(direction,stop,float(price)):
                        invalidate(db,sid,float(price),ts)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            print(f"{symbol}: stream interrupted: {error}",flush=True)
            await asyncio.sleep(3)
            # Reconcile all missed trades using candles before resuming.
            for signal in active(db):
                if signal[1] == symbol:
                    ok = await backfill(exchange,db,signal)
                    if not ok:
                        db.execute("UPDATE signals SET status='DATA_STALE' WHERE id=? AND status='MONITORING'",(signal[0],))
                        db.commit()


async def main():
    if ccxt_pro is None:
        raise RuntimeError("ccxt.pro unavailable; install a compatible ccxt version")
    db=connect()
    cls=getattr(ccxt_pro,EXCHANGE)
    exchange=cls({"enableRateLimit":True,"options":{"defaultType":"swap"}})
    try:
        await exchange.load_markets()
        for signal in active(db):
            ok=await backfill(exchange,db,signal)
            if not ok:
                db.execute("UPDATE signals SET status='DATA_STALE' WHERE id=?",(signal[0],))
                db.commit()
        symbols=sorted({row[1] for row in active(db)})
        if not symbols:
            print("No registered signals. Restart worker after signals are registered.",flush=True)
            return
        await asyncio.gather(*(watch_symbol(exchange,db,s) for s in symbols))
    finally:
        await exchange.close()
        db.close()


if __name__=="__main__":
    asyncio.run(main())
