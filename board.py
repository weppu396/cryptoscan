"""board.py - the setups board. Ranked cards, charted, with the reasoning shown."""
from dataclasses import replace

import streamlit as st
import axis_drag_chart
import pandas as pd
import math

import chart
import hybrid_guide
import paper
import ui
from core.tfs import CHART_TFS, chart_minutes, data_tf
from strategy import reversal
from strategy.risk import plan_rr

from strategy.selection import best_live_per_market, signal_key
DEFAULT_CTF = "30m"


def _live_monitor(rows, venue, cfg, proxy, resolve_fn, notify):
    """Simple session-only alert panel; no duplicate chart."""
    import math
    st.subheader("Price alerts")
    if not rows:
        return
    choices = {w["symbol"]: w for w in rows}
    sym = st.selectbox("Monitor market", list(choices), key="live_market")
    level = st.number_input("Alert price", min_value=0.0, value=float(choices[sym]["entry"]), format="%.8f", key=f"live_level:{sym}")
    direction = st.selectbox("Alert condition", ["Cross below", "Cross above"], key="live_direction")
    alerts = st.session_state.setdefault("live_price_alerts", {})
    if st.button("Set alert", key="live_arm", disabled=level <= 0):
        alerts[(venue, sym)] = {"level": level, "direction": direction, "previous": None, "state": "armed"}
    @st.fragment(run_every=5)
    def tick():
        a = alerts.get((venue, sym))
        if not a:
            return
        if a["state"] == "armed":
            try:
                key = f"live_exchange:{venue}:{proxy}"
                if key not in st.session_state:
                    ex, actual = resolve_fn(cfg, venue, proxy)
                    if actual != venue:
                        raise RuntimeError("Requested venue unavailable")
                    st.session_state[key] = ex
                ticker = st.session_state[key].fetch_ticker(sym)
                price = float(ticker["last"])
                stamp = ticker.get("timestamp")
                if stamp is not None and abs(pd.Timestamp.now(tz="UTC").timestamp()*1000 - stamp) > 30000:
                    raise ValueError("Stale ticker")
                if not math.isfinite(price) or price <= 0:
                    raise ValueError("Invalid price")
                prev = a["previous"]
                if prev is not None and (prev >= a["level"] > price if a["direction"] == "Cross below" else prev <= a["level"] < price):
                    a["state"] = "sending"
                    ok, msg = notify(f"CryptoScan {venue} {sym}: {a['direction']} {a['level']}; observed {price}. Review chart.")
                    a["state"] = "sent" if ok else "delivery failed"
                    a["message"] = str(msg)
                a["previous"] = price
            except Exception:
                a["previous"] = None
                if a["state"] == "sending":
                    a["state"] = "delivery uncertain"
                st.caption("Alert feed unavailable; waiting for fresh data.")
        st.caption(f"Alert {a['state']}: {sym} {a['direction']} {a['level']} · {a.get('message', '')}")
    tick()


def _auto_pair(load_fn, ex, sym, cfg):
    """Load the same timeframe pair used to generate the setup."""
    key = f"pair:{ex.id}:{sym}:{cfg.scan.htf}:{cfg.scan.ltf}"
    cached = st.session_state.get(key)
    if cached:
        return cached[0], cached[1], cached[2]
    frames = {}
    for tf in dict.fromkeys((cfg.scan.htf, cfg.scan.ltf)):
        try:
            d, _u = load_fn(ex, sym, tf, 1200, 200)
        except Exception:
            d = None
        if d is not None and len(d) > 2:
            frames[tf] = d.iloc[:-1]
    htf, ltf = cfg.scan.htf, cfg.scan.ltf
    st.session_state[key] = (htf, ltf, frames)
    return htf, ltf, frames


def _card(card_key, s, r, sm, venue, top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity,
          exch, proxy, cfg_fn, resolve_fn, load_fn, order_card, notify):
    conf = r["confidence"]
    df = None  # Chart loading can fail; optional replay must remain harmless.
    scan_tf = s.meta.get("ltf") or ltf
    with st.expander(f"{r['grade']} · {s.symbol} · {s.direction.upper()} · "
                     f"{hybrid_guide.family(s.meta.get('strategy') or s.pattern)} · "
                     f"{s.meta.get('status')} · conf {conf:.0f}/100"):
        st.caption(f"Setup scan **{s.meta.get('htf') or '—'} HTF / {scan_tf} LTF**")
        st.caption("Forward-test THIS setup without placing a real order:")
        if st.button("▶ Start Forward Test (no real order)", key=f"{card_key}:forward"):
            try:
                started = paper.start_forward(
                    s.symbol, s.direction, s.entry, s.stop, s.tp1, s.tp2,
                    hybrid_guide.family(s.meta.get("strategy") or s.pattern),
                    venue, repr(signal_key(venue, s)))
                if started:
                    st.success("Forward test saved: levels locked. Use Check Forward Tests to evaluate closed candles.")
                else:
                    st.info("This signal is already being tracked.")
            except (OSError, ValueError) as error:
                st.error(f"Forward test not saved: {error}")

        st.caption(f"Underlying pattern: {s.meta.get('strategy') or s.pattern}")
        hybrid_guide.render_guide(s.meta.get('strategy') or s.pattern)
        try:
            cfg = cfg_fn(exch, top, min_vol, ltf, min_rr, max_stop_atr,
                         risk_pct, equity)
            ex, actual_venue = resolve_fn(cfg, venue, proxy)
            if actual_venue != venue:
                raise RuntimeError(f"{venue} candles are unavailable")
            scan_htf = s.meta.get("htf")
            htf = scan_htf if scan_htf in ("30m", "1h") else cfg.scan.htf
            trigger = scan_tf if scan_tf in ("3m", "5m") else cfg.scan.ltf
            chart_cfg = replace(cfg, scan=replace(cfg.scan, htf=htf, ltf=trigger))
            htf, trig, frames = _auto_pair(load_fn, ex, s.symbol, chart_cfg)
            pair = (htf, trig)
            st.caption(f"Chart structure **{htf} HTF / {trig} LTF**")
            ctf = st.selectbox("Chart timeframe", CHART_TFS,
                               index=CHART_TFS.index(DEFAULT_CTF),
                               key=f"{card_key}:timeframe",
                               help="Display only. Structure uses the pair above.")
            df, _u = load_fn(ex, s.symbol, data_tf(ctf), 1500)
            if df is None:
                st.caption("chart: not enough candles")
            else:
                htf_df = reversal._frame(frames, htf)
                ltf_df = frames.get(trig)
                cdf = ltf_df if ltf_df is not None else df.iloc[:-1]
                plan = {"entry": s.entry, "sl": s.stop, "tp1": s.tp1,
                        "tp2": s.tp2, "bos_level": s.meta.get("bos_level"),
                        "bos_time": s.meta.get("bos_time")}
                # Keep the chart iframe mounted while a user draws rays/zones.
                # A 5-second fragment rerun destroys an in-progress pointer drag.
                @st.fragment
                def live_chart():
                    # Preserve the full initial history; merge recent exchange candles.
                    history_key = f"{card_key}:history:{ctf}"
                    history = st.session_state.get(history_key, df)
                    fresh = False
                    try:
                        bars = ex.fetch_ohlcv(s.symbol, timeframe=data_tf(ctf), limit=10)
                        patch = pd.DataFrame(bars, columns=["ts", "open", "high", "low", "close", "volume"])
                        patch.index = pd.to_datetime(patch.pop("ts"), unit="ms", utc=True)
                        if history.index.tz is None:
                            patch.index = patch.index.tz_localize(None)
                        else:
                            patch.index = patch.index.tz_convert(history.index.tz)
                        stamp = pd.Timestamp(patch.index[-1])
                        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
                        age = (pd.Timestamp.now(tz="UTC") - stamp).total_seconds()
                        if not 0 <= age < chart_minutes(data_tf(ctf))*60 + 15:
                            raise ValueError("Stale candles")
                        history = pd.concat([history, patch]).sort_index()
                        history = history[~history.index.duplicated(keep="last")].tail(3000)
                        st.session_state[history_key] = history
                        fresh = True
                    except Exception:
                        st.caption("Live candle feed unavailable; displaying last snapshot.")
                    fig = chart.build(history, cfg, s.direction, plan,
                                      chart_tf=ctf, analysis_df=cdf, htf_df=htf_df,
                                      ltf_df=ltf_df, pair=pair, symbol=s.symbol,
                                      strategy=s.meta.get("strategy") or s.pattern, signal_ts=s.ts)
                    price = float(history["close"].iloc[-1])
                    try:
                        ticker = ex.fetch_ticker(s.symbol)
                        quote = float(ticker["last"])
                        stamp = ticker.get("timestamp")
                        now = pd.Timestamp.now(tz="UTC")
                        if not math.isfinite(quote) or quote <= 0:
                            raise ValueError("Invalid ticker")
                        if stamp is not None and abs(now.timestamp()*1000 - stamp) > 30000:
                            raise ValueError("Stale ticker")
                        price = quote
                        fresh = True
                        st.caption(f"Chart snapshot · {now:%H:%M:%S} UTC · live price status shown inside chart")
                    except Exception:
                        fresh = False
                        st.caption("STALE · ticker unavailable; showing candle close.")
                    fig.add_hline(y=price, line_color="#22b8cf", line_dash="dot",
                                  annotation_text=f"Snapshot {price:.6g}", annotation_position="top right")
                    alert = st.session_state.get("live_price_alerts", {}).get((venue, s.symbol))
                    if alert and alert["state"] == "armed":
                        fig.add_hline(y=alert["level"], line_color="orange", annotation_text="Alert")
                    fig.update_layout(uirevision=f"{card_key}:{ctf}")
                    axis_drag_chart.plotly_chart(fig, use_container_width=True,
                                               key=f"{card_key}:chart:{ctf}",
                                               live_symbol=s.symbol,
                                               config={"scrollZoom": True, "displaylogo": False})
                live_chart()
                if st.button("Refresh chart candles", key=f"{card_key}:refresh_chart:{ctf}"):
                    live_chart()
                with st.expander("How to read this chart"):
                    st.markdown(chart.legend_md())
        except Exception as e:
            st.caption(f"chart error: {type(e).__name__}: {e}")

        # Optional historical outcome check: never changes setup selection or orders.
        # This is NOT a Monte Carlo probability or a backtest of the strategy.
        with st.expander("Time Machine · post-signal replay (research)"):
            st.caption("Observed outcome only; assumes entry was filled at the "
                       "planned price. Same-bar stop/target resolves to stop. "
                       "Not a trading recommendation or win probability.")
            try:
                from strategy.time_machine import replay_trade
                if df is None or not hasattr(df, "index"):
                    st.info("Historical candles unavailable.")
                else:
                    closed = df.sort_index().iloc[:-1]
                    future = closed.loc[closed.index > s.ts]
                    if future.empty:
                        st.info("No completed candles after this signal yet.")
                    else:
                        outcome = replay_trade(future, s.direction, s.entry,
                                               s.stop, s.tp2, max_bars=96)
                        st.write(f"**{outcome.status}** · {outcome.bars} bars · "
                                 f"{outcome.net_r:+.2f}R estimated net "
                                 "(illustrative fees and slippage)")
                        st.caption(outcome.reason)
            except (ValueError, TypeError, KeyError) as exc:
                st.caption(f"Replay unavailable: {exc}")

        with st.expander("Time Machine · 10,000 scenario simulations (research)"):
            st.caption("Optional on-demand simulation, not a calibrated prediction. "
                       "Uses only closed candles before the setup; does not alter signals.")
            mc_key = f"mc:{venue}:{s.symbol}:{s.ts}:{s.entry}:{s.stop}:{s.tp2}"
            if st.button("Run 10,000 simulations", key=f"{card_key}:mc"):
                try:
                    from strategy.monte_carlo import simulate
                    if df is None:
                        st.warning("Historical candles unavailable.")
                    else:
                        pre_signal = df.sort_index().iloc[:-1]
                        pre_signal = pre_signal.loc[pre_signal.index < s.ts]
                        with st.spinner("Simulating closed-candle scenarios..."):
                            result = simulate(pre_signal, s.direction, s.entry,
                                              s.stop, s.tp2)
                        st.session_state[mc_key] = result
                except (ValueError, TypeError, KeyError) as exc:
                    st.warning(f"Simulation unavailable: {exc}")
            result = st.session_state.get(mc_key)
            if result is not None:
                st.write(f"**Target first:** {result.target_pct:.1f}% · "
                         f"**Stop first:** {result.stop_pct:.1f}% · "
                         f"**Neither:** {result.neither_pct:.1f}%")
                st.write(f"**Mean net R:** {result.mean_net_r:+.2f} · "
                         f"**Median:** {result.median_net_r:+.2f} · "
                         f"**5–95% range:** {result.p05_net_r:+.2f} to "
                         f"{result.p95_net_r:+.2f}R")
                st.caption(f"{result.simulations:,} scenarios · seed {result.seed} · "
                           f"{result.source_bars} pre-signal bars. "
                           "Scenarios are dependent on historical sampling; "
                           "not real win probabilities.")

        rr = plan_rr(s.entry, s.stop, s.tp1, s.tp2, 0.5)

        st.write(f"**Logic** {' · '.join(s.reasons) or '—'}")
        if sm.get("flags"):
            st.write("**Supporting** " + " · ".join(sm["flags"]))
        if sm.get("warnings"):
            st.write("**Against** " + " · ".join(sm["warnings"]))
        st.write(f"**Entry** {s.entry:,.6g} · **Stop** {s.stop:,.6g} · "
                 f"**TP1** {s.tp1:,.6g} ({rr['rr1']:.2f}R) · "
                 f"**TP2** {s.tp2:,.6g} ({rr['rr2']:.2f}R) · "
                 f"weighted {rr['weighted']:.2f}R")
        for p in r["positives"]:
            st.write(f"- {p}")
        for n in r["negatives"]:
            st.write(f"- {n}")
        av = s.meta.get("avwap", {})
        av_txt = (f"{av.get('dist', 0):+.2f} ATR" if av.get("usable", True)
                  else "n/a")
        st.write(f"**AVWAP** {av_txt} · **in value area** "
                 f"{'yes' if s.meta.get('in_value') else 'no'} · **candle** "
                 f"{s.meta.get('candle') or '—'} ({s.meta.get('candle_q', 0)})")

        order_card({"qty": s.meta.get("qty", 0), "entry": s.entry, "sl": s.stop,
                    "tp1": s.tp1, "tp2": s.tp2,
                    "size_usd": s.meta.get("risk_cash", 0),
                    "rr1": rr["rr1"], "rr2": rr["rr2"],
                    "weighted_rr": rr["weighted"]},
                   s.symbol, s.direction, scan_tf)

        c1, c2 = st.columns(2)
        key = signal_key(venue, s)
        sent = st.session_state.setdefault("board_alerts_sent", {})
        already_sent = key in sent
        if c1.button("Alert sent" if already_sent else "Alert me",
                     key=f"{card_key}:alert", disabled=already_sent):
            ok, msg = notify(f"{r['grade']} {s.symbol} {s.direction} "
                             f"entry {s.entry:,.6g} stop {s.stop:,.6g}")
            if ok:
                sent[key] = None
                if len(sent) > 500:
                    sent.pop(next(iter(sent)))
                st.success(msg)
            else:
                st.error(msg)
        if c2.button("Log to paper", key=f"{card_key}:paper"):
            try:
                opened = paper.open_trade(
                    s.symbol, s.direction, s.entry, s.stop, s.tp1, s.tp2,
                    s.meta.get("qty", 0), equity,
                    " · ".join(sm.get("flags", [])[:3]), signal=key)
            except (OSError, ValueError):
                st.error("Paper book could not be updated. Try again.")
            else:
                if opened:
                    st.success("Paper trade opened.")
                else:
                    st.info("This setup is already in your paper book.")


def render(scan_fn, cfg_fn, resolve_fn, load_fn, norm_fn, order_card, notify,
           exch, top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity,
           recent, proxy, relax, need_smc, need_mtf, need_vol):
    ui.section("Setups board", "Ranked, charted, with the reasoning shown.")
    st.caption("Each market shows its highest-ranked eligible setup from the "
               "last scan. Build the board to refresh prices. "
               "Charts are capped at 6 to stay inside rate limits.")

    g1, g2 = st.columns(2)
    b_top = g1.slider("Universe size", 10, 100, 100, step=5, key="b_top")
    b_grade = g2.select_slider("Minimum grade", ["D", "C", "B", "A", "A+"],
                               value="C", key="b_grade")

    settings = (exch, b_top, min_vol, ltf, min_rr, max_stop_atr, risk_pct,
                equity, recent, b_grade, proxy, relax, need_smc, need_mtf, need_vol)
    if st.button("Build board", type="primary"):
        for key in ("board", "board_diag", "board_settings"):
            st.session_state.pop(key, None)
        try:
            with st.spinner("Scanning and grading..."):
                # Explicit rebuild must bypass the cached scan snapshot.
                clear_scan = getattr(scan_fn, "clear", None)
                if callable(clear_scan):
                    clear_scan()
                found, diag = scan_fn(exch, b_top, min_vol, ltf, min_rr,
                                      max_stop_atr, risk_pct, equity, recent,
                                      b_grade, exch, proxy, relax, need_smc,
                                      False, need_mtf, need_vol)
            st.session_state["board"] = found
            st.session_state["board_diag"] = diag
            st.session_state["board_settings"] = settings
            for k in [k for k in st.session_state if k.startswith("pair")]:
                st.session_state.pop(k, None)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.exception(e)

    if st.session_state.get("board_settings", settings) != settings:
        st.info("Settings changed. Build the board to refresh the setups.")
        return

    bd = st.session_state.get("board_diag")
    board = best_live_per_market(st.session_state.get("board", []))
    if bd and bd.get("scanned_at"):
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(bd["scanned_at"])
        if age >= pd.Timedelta(minutes=chart_minutes(bd["ltf"])):
            st.warning("Scan snapshot expired. Rebuild before execution; live monitoring may continue.")
    if bd:
        if bd.get("scanned_at"):
            st.caption(f"Scan completed (UTC): {bd['scanned_at']}")
        st.caption(f"venue {bd['venue']} · universe {bd['universe']} · loaded "
                   f"{bd['loaded']} · failed {bd['err']} · raw {bd['raw']} · "
                   f"kept {bd['kept']} · stale {bd['stale']} · live "
                   f"{len(board)} markets · alternate setups "
                   f"{bd.get('alternate_setups', 0)} · extended {bd.get('extended', 0)} · "
                   f"invalid {bd.get('invalid', 0)} · below grade "
                   f"{bd['below_grade']} · mtf {bd['mtf_skip']} · volume "
                   f"{bd['vol_skip']} · no anchor {bd['no_anchor']} · scan "
                   f"{bd.get('ltf', '5m')} · HTF {bd.get('htf', '1h')} · "
                   f"freshness {bd.get('recent', 12)}h")
        if "fresh_raw" in bd:
            st.caption(f"Recent ready-window candles: {bd['fresh_raw']} structural signals · "
                       f"{bd['fresh_kept']} passed risk filters · {len(board)} actionable markets. "
                       f"Historical signals are audit-only. Stale markets: {bd['stale_markets']}.")
            if bd.get("scan_errors"):
                with st.expander("Market scan errors"):
                    st.dataframe(pd.DataFrame(bd["scan_errors"]), hide_index=True)
        if bd["universe"] < b_top:
            st.info(f"{bd['universe']} of {b_top} requested markets qualify at "
                    f"the selected ${min_vol/1e6:g}M volume floor and listing filters.")
        if bd["loaded"] and not bd["raw"]:
            st.info("No structurally eligible signals in this scan. Wait for a new closed-candle confirmation; do not relax risk gates to force entries.")
        if bd["loaded"] and bd["err"] >= bd["loaded"]:
            st.warning("Most symbols failed — rate limiting. Lower universe size "
                       "or choose a venue manually.")
        if bd["kept"] and not (bd.get("actionable", 0) + bd.get("better", 0)):
            st.warning("No current entry passed the opportunity gate. See rejection reasons below.")
        if bd["stale"] > bd["kept"]:
            st.caption(f"{bd['stale']} setups fell outside the {bd['recent']}h "
                       f"freshness window. Raise it to see more.")

    if bd:
        with st.expander("Classic strategy and risk gate audit", expanded=not bool(board)):
            for title, key in (("Strategy / target checks", "target_gate_counts"), ("Risk / regime checks", "risk_gate_counts")):
                st.write(title)
                st.dataframe(pd.DataFrame(list(bd.get(key, {}).items()), columns=["Checkpoint", "Count"]), hide_index=True)
            st.caption(f"HTF history unavailable: {bd.get('htf_unavailable', 0)} markets. SMC rejected: {bd.get('smc_skip', 0)}. Ready age: {bd.get('ready_age_bars', 2)} bars after signal.")
        with st.expander("Rejection reasons", expanded=not bool(board)):
            reasons = bd.get("rejection_reasons", {})
            if reasons:
                st.dataframe(pd.DataFrame([{"reason": k, "count": v} for k, v in sorted(reasons.items(), key=lambda x: -x[1])]), hide_index=True)
            else:
                st.caption("No opportunity-gate rejections recorded.")
        if bd.get("rejection_details"):
            with st.expander("Current signal rejections — timestamps and levels"):
                st.dataframe(pd.DataFrame(bd["rejection_details"]), hide_index=True, use_container_width=True)
        if bd.get("historical_details"):
            with st.expander(f"Historical signals — expired, audit only ({len(bd['historical_details'])})"):
                st.caption("These signals are outside the configured ready entry window. Never trade them without a new confirmation.")
                st.dataframe(pd.DataFrame(bd["historical_details"]), hide_index=True, use_container_width=True)
        st.subheader("Watchlist — WAIT for pullback")
        st.caption("Monitoring only. Closed-candle snapshot; rebuild and reconfirm before any entry. No order controls.")
        if bd.get("watchlist"):
            rows = []
            for w in bd["watchlist"]:
                rr = plan_rr(w["entry"], w["stop"], w["tp1"], w["tp2"], 0.5)
                rows.append({"Coin": w["symbol"], "Side": w["side"], "Grade": w["grade"],
                             "Hybrid": hybrid_guide.family(w.get("strategy", "")),
                             "Pattern": w.get("strategy", "Rescan required"),
                             "Entry": w["entry"], "Last close": w["last_close"],
                             "SL": w["stop"],
                             "TP1": f"{w['tp1']:,.6g} ({rr['rr1']:.2f}R)",
                             "TP2": f"{w['tp2']:,.6g} ({rr['rr2']:.2f}R)",
                             "Weighted R:R": f"{rr['weighted']:.2f}R",
                             "Setup Explanation": w.get("explanation", "Rescan required"),
                             "Status": w["reason"] + " — " + w.get("wait_reason", "")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.markdown("**Forward-test a specific WAIT setup**")
            st.caption("Each button saves only that coin's current watchlist plan. WAIT signals are observation-only.")
            for idx, w in enumerate(bd["watchlist"]):
                label = f"▶ Forward Test · {w['symbol']} · {w['side'].upper()} · {hybrid_guide.family(w.get('strategy', ''))}"
                if st.button(label, key=f"watch_forward:{idx}:{w['symbol']}", use_container_width=True):
                    try:
                        identity = repr((bd.get("venue", exch), w["symbol"], w["side"],
                                         w["entry"], w["stop"], w["tp2"], bd.get("scanned_at")))
                        created = paper.start_forward(
                            w["symbol"], w["side"], w["entry"], w["stop"],
                            w["tp1"], w["tp2"], hybrid_guide.family(w.get("strategy", "")),
                            bd.get("venue", exch), identity)
                        if created:
                            st.success(f"{w['symbol']} forward test saved. Open Forward Tests and click Check Forward Tests to evaluate.")
                        else:
                            st.info(f"{w['symbol']} from this scan is already tracked.")
                    except (OSError, ValueError) as error:
                        st.error(f"Could not start {w['symbol']}: {error}")

            st.caption("Select a watchlist coin to open its full interactive chart. Watchlist is WAIT-only, not an entry signal.")
            watch_symbols = [w["symbol"] for w in bd["watchlist"]]
            chosen_symbol = st.selectbox("Watchlist chart coin", watch_symbols, key="watch_chart_coin")
            show_watch_chart = st.toggle("Show interactive watchlist chart", key="watch_chart_enabled")
            if show_watch_chart:
                w = next(item for item in bd["watchlist"] if item["symbol"] == chosen_symbol)
                ctf = st.selectbox("Watchlist chart timeframe", CHART_TFS,
                                   index=CHART_TFS.index(DEFAULT_CTF),
                                   key="watch_chart_timeframe")
                try:
                    cfg = cfg_fn(exch, b_top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity)
                    venue_name = bd.get("venue", exch)
                    ex, actual = resolve_fn(cfg, venue_name, proxy)
                    if actual != venue_name:
                        raise RuntimeError("Original watchlist exchange unavailable")
                    htf, trig, frames = _auto_pair(load_fn, ex, chosen_symbol, cfg)
                    history, _ = load_fn(ex, chosen_symbol, data_tf(ctf), 1500)
                    if history is None or len(history) < 30:
                        st.warning("Not enough candles to display this watchlist chart.")
                    else:
                        htf_df = reversal._frame(frames, htf)
                        ltf_df = frames.get(trig)
                        plan = {"entry": w["entry"], "sl": w["stop"],
                                "tp1": w["tp1"], "tp2": w["tp2"]}
                        fig = chart.build(history, cfg, w["side"], plan,
                                          chart_tf=ctf,
                                          analysis_df=ltf_df if ltf_df is not None else history.iloc[:-1],
                                          htf_df=htf_df, ltf_df=ltf_df,
                                          pair=(htf, trig), symbol=chosen_symbol,
                                          strategy=w.get("strategy"))
                        fig.update_layout(uirevision=f"watch:{venue_name}:{chosen_symbol}:{ctf}")
                        st.caption(f"WAIT · {hybrid_guide.family(w.get('strategy', ''))} · HTF {htf} / LTF {trig} · {w.get('wait_reason', '')}")
                        axis_drag_chart.plotly_chart(
                            fig, use_container_width=True,
                            key=f"watch:{venue_name}:{chosen_symbol}:chart:{ctf}",
                            live_symbol=chosen_symbol,
                            config={"scrollZoom": True, "displaylogo": False})
                        with st.expander("How to read this chart"):
                            st.markdown(chart.legend_md())
                        st.info("Watchlist levels are from the last scan. Rebuild and reconfirm before considering a trade.")
                except Exception as error:
                    st.warning(f"Watchlist chart unavailable: {type(error).__name__}: {error}")

        else:
            st.info("No eligible extended candidates.")
    if bd:
        monitor_rows = [{"symbol": s.symbol, "entry": s.entry, "stop": s.stop,
                         "tp1": s.tp1, "tp2": s.tp2} for s in board]
        monitor_rows.extend(bd.get("watchlist", []))
        _live_monitor(monitor_rows, bd.get("venue", exch),
                      cfg_fn(exch, b_top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity),
                      proxy, resolve_fn, notify)
    # Lightweight closed-candle decision gate. Chart rendering is untouched.
    st.subheader("20-second decision")
    scan_fresh = False
    if bd and bd.get("scanned_at"):
        try:
            age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(bd["scanned_at"])
            scan_fresh = pd.Timedelta(0) <= age < pd.Timedelta(
                minutes=chart_minutes(bd.get("ltf", "5m")))
        except (TypeError, ValueError, KeyError):
            pass
    if not scan_fresh:
        st.warning("WAIT — scan expired or unavailable. Rebuild board.")
    elif not board:
        st.info("WAIT — no eligible candidate.")
    else:
        rows = []
        try:
            decision_cfg = cfg_fn(exch, b_top, min_vol, ltf, min_rr,
                                  max_stop_atr, risk_pct, equity)
            decision_ex, decision_venue = resolve_fn(decision_cfg, bd["venue"], proxy)
            if decision_venue != bd["venue"]:
                raise ValueError("Exchange mismatch")
        except Exception:
            decision_ex = None
        for s in board[:6]:
            decision, reason, last = "WAIT", "Fresh candles unavailable", None
            risk = abs(s.entry - s.stop)
            side = s.direction.lower()
            if risk <= 0 or not math.isfinite(risk) or not all(
                math.isfinite(float(v)) and float(v) > 0
                for v in (s.entry, s.stop, s.tp1, s.tp2)
            ):
                decision, reason = "INVALID", "Invalid price or stop"
            elif (side == "short" and not (s.stop > s.entry > s.tp1 > s.tp2)) or (
                    side == "long" and not (s.stop < s.entry < s.tp1 < s.tp2)):
                decision, reason = "INVALID", "Incorrect stop/target ordering"
            elif decision_ex is not None:
                try:
                    tf = s.meta.get("ltf") or bd.get("ltf", "5m")
                    if tf not in ("3m", "5m"):
                        raise ValueError("Unsupported trigger timeframe")
                    bars = decision_ex.fetch_ohlcv(s.symbol, timeframe=tf, limit=25)
                    if len(bars) < 7:
                        raise ValueError("Insufficient candles")
                    now_ms = pd.Timestamp.now(tz="UTC").timestamp() * 1000
                    interval_ms = chart_minutes(tf) * 60000
                    closed = [b for b in bars if b[0] + interval_ms <= now_ms]
                    if len(closed) < 6 or now_ms - (closed[-1][0] + interval_ms) > interval_ms + 30000:
                        raise ValueError("Stale closed candles")
                    last = float(closed[-1][4])
                    signal_ts = pd.Timestamp(s.ts)
                    signal_ts = signal_ts.tz_localize("UTC") if signal_ts.tzinfo is None else signal_ts.tz_convert("UTC")
                    signal_ms = signal_ts.timestamp() * 1000
                    after = [b for b in closed if b[0] > signal_ms]
                    stop_hit = any((b[2] >= s.stop if side == "short" else b[3] <= s.stop) for b in after)
                    target_hit = any((b[3] <= s.tp2 if side == "short" else b[2] >= s.tp2) for b in after)
                    # The protective stop must clear recent confirmed price extremes.
                    recent = [b for b in closed if b[0] <= signal_ms][-5:]
                    bad_stop = bool(recent) and (
                        s.stop <= max(b[2] for b in recent) if side == "short"
                        else s.stop >= min(b[3] for b in recent))
                    if stop_hit or target_hit:
                        decision, reason = "INVALID", "Stop/TP2 reached after signal"
                    elif bad_stop:
                        decision, reason = "WAIT", "Stop inside recent 5-candle range"
                    elif (last > s.stop if side == "short" else last < s.stop):
                        decision, reason = "INVALID", "Price beyond stop"
                    elif abs(last - s.entry) > 0.5 * risk:
                        decision, reason = "WAIT", "Price away from planned entry"
                    elif s.meta.get("status") != "ACTIONABLE":
                        decision, reason = "WAIT", "Entry confirmation pending"
                    else:
                        decision, reason = "READY", "Closed-candle checks passed; review before order"
                except Exception:
                    decision, reason = "WAIT", "Fresh exchange data unavailable"
            rows.append({
                "Decision": decision, "Market": s.symbol,
                "Side": side.upper(), "Hybrid": hybrid_guide.family(s.meta.get("strategy") or s.pattern),
                 "Pattern": s.meta.get("strategy") or s.pattern,
                "Last close": last, "Entry": s.entry, "SL": s.stop,
                "TP1": s.tp1, "TP2": s.tp2,
                "R to TP2": round(s.rr2, 2), "Reason": reason,
            })
        st.caption("READY is a rules-based check, not a win probability. Rescan before execution; prices can move.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if not scan_fresh:
        st.info("Previous candidates are hidden until the next fresh scan.")
        return

    st.subheader("Ready candidates — verify before execution")
    if not board:
        st.info("No actionable candidates in this scan.")
        return

    st.dataframe(pd.DataFrame([{
        "grade": s.meta["r"]["grade"],
        "conf": round(s.meta["r"]["confidence"]),
        "symbol": s.symbol, "side": s.direction,
        "strategy": hybrid_guide.family(s.meta.get("strategy") or s.pattern),
         "pattern": s.meta.get("strategy") or s.pattern or "Unspecified",
        "candle": s.meta.get("candle") or "—",
        "smc": s.meta.get("smc", {}).get("score", 0),
        "status": s.meta.get("status"),
        "entry": f"{s.entry:,.6g}", "stop": f"{s.stop:,.6g}",
        "tp1": f"{s.tp1:,.6g} ({s.rr1:.2f}R)",
        "tp2": f"{s.tp2:,.6g} ({s.rr2:.2f}R)",
        "weighted": round(s.weighted_rr, 2),
    } for s in board]), hide_index=True, use_container_width=True)

    with st.expander("📊 Forward Tests · Results & Check (start tests inside each setup)", expanded=False):
        st.caption("Plans are locked at start. Checks use closed 1-minute candles on demand; no background tracking or orders. A missed history window cannot be reconstructed.")
        if st.button("Check Forward Tests", key="board_forward_check"):
            try:
                cfg = cfg_fn(exch, b_top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity)
                venue_name = (bd or {}).get("venue", exch)
                ex, actual = resolve_fn(cfg, venue_name, proxy)
                if actual != venue_name:
                    st.warning("Selected venue unavailable; results not checked.")
                else:
                    def _forward_load(symbol):
                        candles, _ = load_fn(ex, symbol, "1m", 1000, 10)
                        return candles
                    results = paper.forward_check(_forward_load, venue=venue_name)
                    st.info(f"Checked {len(results)} open forward tests. Same-candle ambiguity requires manual review.")
            except Exception as error:
                st.error(f"Forward test check failed: {type(error).__name__}")
        tickets = [r for r in paper.book() if r.get("kind") == "FORWARD"]
        if tickets:
            st.dataframe(pd.DataFrame([{
                "Coin": r["symbol"], "Strategy": r.get("strategy"),
                "Side": r["dir"], "Entry": r["entry"], "SL": r["stop"],
                "TP2": r["tp2"], "State": r["state"],
                "Phase": r.get("phase"), "R": r.get("r"),
                "Venue": r.get("venue"),
            } for r in tickets[-100:]]), hide_index=True, use_container_width=True)
        else:
            st.caption("No forward tests yet. Open a setup and click Start Forward Test.")

    st.divider()
    for index, s in enumerate(board[:6]):
        card_key = f"setup:{s.symbol}:{s.direction}:{s.ts}:{index}"
        _card(card_key, s, norm_fn(s.meta.get("r")), s.meta.get("smc", {}) or {},
              (bd or {}).get("venue", exch), b_top, min_vol, ltf, min_rr, max_stop_atr, risk_pct, equity,
              exch, proxy, cfg_fn, resolve_fn, load_fn, order_card, notify)
