import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from universe import universe_picker, save_validation, load_validation, short
from watchlist_store import load_lists, save_lists

st.set_page_config(page_title="Horizon Validation", layout="wide")
st.markdown("## 🧪 Horizon Validation")
st.caption("Tests the Opportunities page rules on each stock's own history – same entries, "
           "stops, T1/T2, exits and charges – so you know which stocks each rule works on.")

CATS = ["⚡ Swing", "📅 Short-term", "📆 Positional"]
MAX_HOLD = {"⚡ Swing": 10, "📅 Short-term": 20, "📆 Positional": 63}
TRADE_VALUE = 100000
WARMUP = 260
TCOLS = ["Category", "Symbol", "Signal date", "Entry date", "Exit date", "Entry ₹",
         "Avg exit ₹", "Days", "Exit reason", "Net %", "Year", "Nifty up"]
RCOLS = ["Category", "Symbol", "Net %", "Nifty up"]
VERDICTS = ["✅ Proven", "🟡 Promising", "🟠 Marginal", "❌ Avoid"]

# =====================================================================
# 1. SETTINGS (universe shared with Opportunities)
# =====================================================================
mode, label, symbols = universe_picker()

st.sidebar.header("Test settings")
years = st.sidebar.slider("Years to test", 3, 5, 5)
min_price = st.sidebar.number_input("Min price (₹)", 0, 5000, 50, 10)
min_value = st.sidebar.number_input("Min avg daily traded value (₹ Cr)", 0.0, 500.0, 5.0, 1.0)

st.sidebar.header("Per-stock verdict")
min_trades = st.sidebar.slider("Min trades to be 'Proven'", 3, 20, 8)
min_pf = st.sidebar.slider("Min profit factor", 1.0, 3.0, 1.5, 0.1)


# =====================================================================
# 2. HELPERS
# =====================================================================
def naive(ix):
    ix = pd.to_datetime(ix)
    if ix.tz is not None:
        ix = ix.tz_localize(None)
    return ix.normalize()


def charges(bp, sp, q, extra_order):
    bv, sv = bp * q, sp * q
    to = bv + sv
    br = 40.0 + (20.0 if extra_order else 0.0)
    exch, sebi = 0.0000297 * to, 0.000001 * to
    return br + 0.001 * to + 0.00015 * bv + exch + sebi + 0.18 * (br + exch + sebi) + 15.0


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def nifty_close(start):
    n = yf.download("^NSEI", start=start, auto_adjust=True, progress=False,
                    multi_level_index=False)
    s = n["Close"].dropna()
    s.index = naive(s.index)
    return s


# =====================================================================
# 3. DAILY SIGNALS (same conditions as the Opportunities page)
# =====================================================================
def prepare(d, nifty, min_price, min_value):
    d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    d.index = naive(d.index)
    o, h, l, c = d["Open"], d["High"], d["Low"], d["Close"]
    v = d["Volume"].fillna(0)

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + ag / al)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()

    value20 = (c * v).rolling(20).mean() / 1e7
    chg1 = c.pct_change()
    vr = v / v.shift(1).rolling(20).mean()
    hi20 = h.shift(1).rolling(20).max()
    hi52 = h.rolling(252).max()
    cpos = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    r63, r126 = c / c.shift(63) - 1, c / c.shift(126) - 1
    n63 = (nifty / nifty.shift(63) - 1).reindex(d.index).ffill()
    rs63 = (r63 - n63) * 100
    n_up = ((nifty > nifty.rolling(200).mean()).astype(float)
            .reindex(d.index).ffill().fillna(0) > 0.5)

    liquid = (c >= min_price) & (value20 >= min_value)
    sig = {
        "⚡ Swing": (liquid & (chg1 >= 0.02) & (vr >= 1.5) & (c > ema20)
                    & rsi.between(55, 78) & ((c >= hi20) | (cpos >= 0.75))),
        "📅 Short-term": (liquid & (c > sma50) & (ema20 > ema50) & (sma50 > sma200)
                         & ((c / ema20 - 1).abs() <= 0.03) & rsi.between(40, 62)
                         & (hist > hist.shift(1)) & (chg1 > 0)),
        "📆 Positional": (liquid & (c > sma50) & (sma50 > sma200)
                         & (sma200 > sma200.shift(21)) & (rs63 > 0) & (r126 > 0)
                         & (c >= 0.85 * hi52) & rsi.between(50, 72)),
    }

    per = d.index.to_period("W")
    week_end = np.append(np.asarray(per[1:] != per[:-1]), True)

    return {"dates": d.index,
            "o": o.to_numpy(float), "h": h.to_numpy(float),
            "l": l.to_numpy(float), "c": c.to_numpy(float),
            "atr": atr.to_numpy(float), "ema50": ema50.to_numpy(float),
            "sma50": sma50.to_numpy(float), "low10": l.rolling(10).min().to_numpy(float),
            "week_end": week_end, "liquid": liquid.to_numpy(bool),
            "n_up": n_up.to_numpy(bool),
            "sig": {k: s.to_numpy(bool) for k, s in sig.items()}}


# =====================================================================
# 4. TRADE SIMULATOR – half at T1 (stop moves to entry), rest at T2
# =====================================================================
def simulate(cat, A, start, sym):
    o, h, l, c, atr = A["o"], A["h"], A["l"], A["c"], A["atr"]
    ema50_arr, sma50_arr, week_end = A["ema50"], A["sma50"], A["week_end"]
    sig, n, out = A["sig"][cat], len(c), []
    i = start
    while i < n - 1:
        if (not sig[i]) or np.isnan(atr[i]) or atr[i] <= 0:
            i += 1
            continue
        ci, at = c[i], atr[i]

        if cat == "⚡ Swing":
            stop = max(l[i] - 0.1 * at, ci - 1.5 * at)
            stop = min(stop, ci - 0.75 * at)
            k1, k2, hi_r = 1.5, 2.5, ci + 0.5 * at
        elif cat == "📅 Short-term":
            stop = max(min(A["low10"][i] - 0.1 * at, ci - 1.5 * at), ci - 2.5 * at)
            k1, k2, hi_r = 2.0, 3.0, ci + 0.25 * at
        else:
            stop = min(ci - 2 * at, max(ci - 3.5 * at, sma50_arr[i] * 0.97))
            k1, k2, hi_r = 2.0, 3.5, None
        risk = ci - stop
        t1, t2 = ci + k1 * risk, ci + k2 * risk

        e, ep = None, None
        if cat == "⚡ Swing":
            if o[i + 1] <= hi_r:
                e, ep = i + 1, o[i + 1]
        elif cat == "📅 Short-term":
            for j in range(i + 1, min(i + 4, n)):
                if o[j] <= hi_r:
                    e, ep = j, o[j]
                    break
                if l[j] <= hi_r:
                    e, ep = j, hi_r
                    break
        else:
            e, ep = i + 1, o[i + 1]

        if e is None or ep <= stop or ep >= t1:
            i += 1
            continue

        stop_cur, rem, t1_hit, realized, reason = stop, 1.0, False, 0.0, None
        last = min(e + MAX_HOLD[cat] - 1, n - 1)
        x = e
        for x in range(e, last + 1):
            ox, hx, lx, cx = o[x], h[x], l[x], c[x]
            ema50_now = ema50_arr[x]
            sma50_now = sma50_arr[x]
            weekly_close = bool(week_end[x])

            if x > e:
                if ox <= stop_cur:
                    realized += rem * ox
                    rem = 0.0
                    reason = "T1 then stop at entry" if t1_hit else "Stop (gap)"
                    break
                if ox >= t2:
                    realized += rem * ox
                    rem = 0.0
                    reason = "T2"
                    break
            if lx <= stop_cur:
                realized += rem * stop_cur
                rem = 0.0
                reason = "T1 then stop at entry" if t1_hit else "Stop-loss"
                break
            if (not t1_hit) and hx >= t1:
                realized += 0.5 * t1
                rem, t1_hit = 0.5, True
                stop_cur = max(stop_cur, ep)
            if hx >= t2:
                realized += rem * t2
                rem = 0.0
                reason = "T2"
                break
            if cat == "📅 Short-term" and cx < ema50_now:
                realized += rem * cx
                rem = 0.0
                reason = "Close below EMA50"
                break
            if cat == "📆 Positional" and weekly_close and cx < sma50_now:
                realized += rem * cx
                rem = 0.0
                reason = "Weekly close below 50-DMA"
                break

        if rem > 0:
            realized += rem * c[x]
            reason = "T1 then time exit" if t1_hit else "Time exit"

        q = int(TRADE_VALUE // ep)
        if q > 0:
            net = ((realized - ep) * q - charges(ep, realized, q, t1_hit)) / (ep * q) * 100
            out.append({"Category": cat, "Symbol": sym,
                        "Signal date": A["dates"][i].date(),
                        "Entry date": A["dates"][e].date(),
                        "Exit date": A["dates"][x].date(),
                        "Entry ₹": round(ep, 2), "Avg exit ₹": round(realized, 2),
                        "Days": x - e + 1, "Exit reason": reason,
                        "Net %": round(net, 3), "Year": A["dates"][e].year,
                        "Nifty up": bool(A["n_up"][i])})
        i = x + 1
    return out


# =====================================================================
# 5. RANDOM BENCHMARK – same stock, same holding days
# =====================================================================
def random_entries(cat, A, start, trades, rng, sym):
    if not trades:
        return []
    o, c, n = A["o"], A["c"], len(A["c"])
    cand = np.where(A["liquid"][start:n - 1])[0] + start
    if len(cand) == 0:
        return []
    holds = [t["Days"] for t in trades]
    out = []
    for r in rng.choice(cand, size=max(len(trades), 30)):
        e = int(r) + 1
        x = min(e + int(rng.choice(holds)) - 1, n - 1)
        ep, xp = o[e], c[x]
        q = int(TRADE_VALUE // ep) if ep > 0 else 0
        if q == 0:
            continue
        net = ((xp - ep) * q - charges(ep, xp, q, False)) / (ep * q) * 100
        out.append({"Category": cat, "Symbol": sym, "Net %": net,
                    "Nifty up": bool(A["n_up"][int(r)])})
    return out


# =====================================================================
# 6. RUN ONE BATCH (cached 12 hours)
# =====================================================================
@st.cache_data(ttl=12 * 3600, show_spinner=False)
def run_chunk(chunk, start_str, years, min_price, min_value):
    nifty = nifty_close(start_str)
    data = yf.download(list(chunk), start=start_str, group_by="ticker", auto_adjust=True,
                       progress=False, threads=True)
    rng = np.random.default_rng(42)
    trades, rand, failed = [], [], 0
    for t in chunk:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.get_level_values(0):
                    failed += 1
                    continue
                d = data[t]
            else:
                d = data
            d = d.dropna(how="all")
            if len(d) < WARMUP + 120:
                failed += 1
                continue
            A = prepare(d, nifty, min_price, min_value)
            cutoff = A["dates"][-1] - pd.DateOffset(years=years)
            start = max(WARMUP, int(A["dates"].searchsorted(cutoff)))
            sym = short(t)
            for cat in CATS:
                tr = simulate(cat, A, start, sym)
                trades.extend(tr)
                rand.extend(random_entries(cat, A, start, tr, rng, sym))
        except Exception:
            failed += 1
    return trades, rand, failed


# =====================================================================
# 7. METRICS & PER-STOCK VERDICT
# =====================================================================
def metrics(df):
    if df.empty:
        return {"Trades": 0, "Win rate %": None, "Avg net %": None, "Profit factor": None,
                "Total net %": 0.0, "Max DD (% pts)": None, "Avg days": None}
    r = df.sort_values("Exit date")["Net %"]
    w, ls = r[r > 0], r[r <= 0]
    pf = w.sum() / abs(ls.sum()) if ls.sum() != 0 else 99.0
    cum = r.cumsum()
    return {"Trades": len(r), "Win rate %": round(len(w) / len(r) * 100, 1),
            "Avg net %": round(r.mean(), 2), "Profit factor": round(pf, 2),
            "Total net %": round(r.sum(), 1),
            "Max DD (% pts)": round((cum - cum.cummax()).min(), 1),
            "Avg days": round(df["Days"].mean(), 1)}


def per_stock(t, r, cat):
    rows = []
    for sym, g in t.groupby("Symbol"):
        m = metrics(g)
        rr = r[r["Symbol"] == sym]["Net %"]
        rand_avg = float(rr.mean()) if len(rr) else np.nan
        pf, avg = m["Profit factor"], m["Avg net %"]
        beats = (not np.isnan(rand_avg)) and avg > rand_avg
        if m["Trades"] >= min_trades and pf >= min_pf and beats and avg > 0:
            v = "✅ Proven"
        elif pf >= min_pf and avg > 0:
            v = "🟡 Promising"
        elif pf >= 1.0:
            v = "🟠 Marginal"
        else:
            v = "❌ Avoid"
        if v == "🟡 Promising":
            note = "few trades" if m["Trades"] < min_trades else "not above random"
        elif v == "✅ Proven":
            note = f"beats random by {avg - rand_avg:+.2f}%"
        else:
            note = ""
        rows.append({"Category": cat, "Symbol": sym, "Stock verdict": v, "Note": note,
                     "Trades": m["Trades"], "Win rate %": m["Win rate %"],
                     "Avg net %": avg, "Random avg %": None if np.isnan(rand_avg)
                     else round(rand_avg, 2),
                     "Profit factor": min(pf, 99.0), "Total net %": m["Total net %"],
                     "Max DD (% pts)": m["Max DD (% pts)"], "Avg days": m["Avg days"],
                     "Last trade": str(g["Exit date"].max())})
    return pd.DataFrame(rows)


TABLE_CFG = {
    "Stock verdict": st.column_config.TextColumn("Verdict"),
    "Win rate %": st.column_config.ProgressColumn("Win rate", min_value=0, max_value=100,
                                                  format="%.0f%%"),
    "Avg net %": st.column_config.NumberColumn("Avg / trade", format="%+.2f%%"),
    "Random avg %": st.column_config.NumberColumn("Random avg", format="%+.2f%%"),
    "Profit factor": st.column_config.NumberColumn("Profit factor", format="%.2f"),
    "Total net %": st.column_config.NumberColumn("Total", format="%+.1f%%"),
    "Max DD (% pts)": st.column_config.NumberColumn("Max DD", format="%.1f"),
    "Avg days": st.column_config.NumberColumn("Avg days", format="%.1f"),
}
SHOW = ["Symbol", "Stock verdict", "Note", "Trades", "Win rate %", "Avg net %",
        "Random avg %", "Profit factor", "Total net %", "Max DD (% pts)", "Avg days",
        "Last trade"]

# =====================================================================
# 8. RUN
# =====================================================================
with st.container(border=True):
    a, b = st.columns([3, 1])
    a.markdown(f"**Universe:** {label} · **{len(symbols)}** stocks · last {years} years · "
               "₹1 lakh per trade · charges included")
    if len(symbols) > 600:
        a.caption("⏱️ Entire market: about 20–40 minutes. Run every ~3 months – results "
                  "are saved permanently and shown below in the meantime.")
    elif len(symbols) > 200:
        a.caption("⏱️ About 5–15 minutes. Results are saved permanently.")
    run = b.button("▶ Run validation", type="primary", disabled=not symbols,
                   use_container_width=True)

if run:
    start_str = (pd.Timestamp.today() - pd.DateOffset(years=years + 1)).strftime("%Y-%m-%d")
    chunks = [symbols[i:i + 100] for i in range(0, len(symbols), 100)]
    all_t, all_r, failed = [], [], 0
    bar = st.progress(0.0)
    for k, ch in enumerate(chunks, 1):
        bar.progress((k - 1) / len(chunks), text=f"Testing batch {k}/{len(chunks)}")
        try:
            t_, r_, f_ = run_chunk(ch, start_str, years, float(min_price), float(min_value))
        except Exception:
            failed += len(ch)
            continue
        all_t.extend(t_)
        all_r.extend(r_)
        failed += f_
    bar.empty()
    T_ = pd.DataFrame(all_t, columns=TCOLS)
    R_ = pd.DataFrame(all_r, columns=RCOLS)
    ps_all = [per_stock(T_[T_["Category"] == c], R_[R_["Category"] == c], c) for c in CATS]
    ps_all = [p for p in ps_all if not p.empty]
    ALL_ = pd.concat(ps_all, ignore_index=True) if ps_all else pd.DataFrame()
    meta = {"time": pd.Timestamp.now().strftime("%d-%b-%Y %H:%M"), "universe": label}
    st.session_state["hv"] = {"T": T_, "failed": failed, "n": len(symbols),
                              "label": label, "years": years, "time": meta["time"]}
    if not ALL_.empty:
        save_validation(ALL_, meta)            # full per-stock table saved permanently

# =====================================================================
# 9. LOAD RESULTS – fresh run in this session, otherwise the saved copy
# =====================================================================
saved_df, saved_meta = load_validation()
H = st.session_state.get("hv")
T = H["T"] if H else None                      # trade-level detail only after a live run

if saved_df is None or saved_df.empty:
    st.info("No saved validation yet. Choose a universe and click **▶ Run validation**.")
    st.stop()

ALL = saved_df.copy()
for c in ["Note", "Win rate %", "Random avg %", "Total net %", "Max DD (% pts)",
          "Avg days", "Last trade"]:
    if c not in ALL.columns:
        ALL[c] = None                           # older saves had fewer columns
ALL["Symbol"] = ALL["Symbol"].astype(str)
PS = {cat: ALL[ALL["Category"] == cat] for cat in CATS}

source = ("this session's run" if H else "saved results")
proven = ALL[ALL["Stock verdict"] == "✅ Proven"]
multi = proven.groupby("Symbol")["Category"].apply(list)
multi = multi[multi.apply(len) >= 2]

with st.container(border=True):
    st.markdown(f"**📊 Results** · {saved_meta.get('universe', '?')} · run "
                f"{saved_meta.get('time', '?')} · showing {source} · 🔗 linked to Opportunities")
    k = st.columns(5)
    k[0].metric("Stocks tested", int(ALL["Symbol"].nunique()))
    for col, cat in zip(k[1:4], CATS):
        col.metric(f"{cat} proven", int((PS[cat]["Stock verdict"] == "✅ Proven").sum()))
    k[4].metric("⭐ Proven in 2+ horizons", len(multi))

tabs = st.tabs([f"{c} ({int((PS[c]['Stock verdict'] == '✅ Proven').sum())})" for c in CATS]
               + [f"⭐ Multi-horizon leaders ({len(multi)})"])

for cat, tab in zip(CATS, tabs[:3]):
    with tab:
        ps = PS[cat]
        if ps.empty:
            st.info("No results for this category.")
            continue

        cnt = ps["Stock verdict"].value_counts()
        f1, f2 = st.columns([3, 2])
        choice = f1.radio("Show", VERDICTS + ["All"], horizontal=True, key=f"f_{cat}",
                          format_func=lambda x: x if x == "All" else f"{x} ({int(cnt.get(x, 0))})")
        search = f2.text_input("Search symbol", key=f"s_{cat}", placeholder="e.g. HAL",
                               label_visibility="collapsed")
        view = ps if choice == "All" else ps[ps["Stock verdict"] == choice]
        if search:
            view = view[view["Symbol"].str.contains(search.strip().upper(), regex=False)]
        view = view.sort_values(["Profit factor", "Trades"], ascending=False)

        if view.empty:
            st.info("No stocks match.")
        else:
            st.dataframe(view[[c for c in SHOW if c in view.columns]], hide_index=True,
                         use_container_width=True, column_config=TABLE_CFG,
                         height=min(38 + 35 * len(view), 560))

        b1, b2, _ = st.columns([2, 2, 3])
        prov = ps[ps["Stock verdict"] == "✅ Proven"]["Symbol"].tolist()
        wl_name = "Proven – " + cat.split(" ", 1)[1]
        if b1.button(f"⭐ Save {len(prov)} proven to '{wl_name}'", key=f"save_{cat}",
                     disabled=not prov, use_container_width=True):
            lists = load_lists()
            lists[wl_name] = [s + ".NS" for s in prov]
            save_lists(lists)
            st.session_state["watchlists"] = lists
            st.toast(f"Saved {len(prov)} stocks to '{wl_name}'")
        if b2.button("🎯 Open Opportunities", key=f"opp_{cat}", use_container_width=True):
            st.switch_page("pages/6_Opportunities.py")

        st.caption(f"✅ Proven = enough trades, good profit factor, positive after charges, and "
                   "better than random entries in the same stock. Use a stop-loss on every trade.")

        # Trade-level detail exists only right after a run (not stored, to keep files small)
        if T is None:
            st.caption("ℹ️ Trade-by-trade history and charts appear only right after a run in "
                       "this session. The verdicts above are the saved results.")
            continue
        t = T[T["Category"] == cat]
        with st.expander("🔎 Trade history for one stock"):
            one = st.selectbox("Stock", sorted(ps["Symbol"].tolist()), key=f"one_{cat}")
            st.dataframe(t[t["Symbol"] == one].sort_values("Entry date").drop(
                columns=["Category"]), hide_index=True, use_container_width=True)
        with st.expander("📈 Category overview – all stocks combined"):
            m = metrics(t)
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Trades", m["Trades"])
            o2.metric("Profit factor", m["Profit factor"])
            o3.metric("Avg / trade", "—" if m["Avg net %"] is None else f"{m['Avg net %']:+.2f}%")
            o4.metric("Win rate", "—" if m["Win rate %"] is None else f"{m['Win rate %']:.0f}%")
            if not t.empty:
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.markdown("**By market mood**")
                    st.dataframe(pd.DataFrame({"Nifty uptrend": metrics(t[t["Nifty up"]]),
                                               "Nifty downtrend": metrics(t[~t["Nifty up"]])}).T,
                                 use_container_width=True)
                with c2:
                    st.markdown("**How trades ended**")
                    ex = (t["Exit reason"].value_counts(normalize=True) * 100).round(1)
                    st.dataframe(ex.rename("% of trades").to_frame(), use_container_width=True)
                ts = t.sort_values("Exit date")
                fig = go.Figure(go.Scatter(x=pd.to_datetime(ts["Exit date"]),
                                           y=ts["Net %"].cumsum(), mode="lines"))
                fig.update_layout(height=300, margin=dict(t=20, b=20),
                                  yaxis_title="Cumulative net %")
                st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    if multi.empty:
        st.info("No stock is proven in more than one horizon yet.")
    else:
        rows = []
        for sym, cats in multi.items():
            r = {"Symbol": sym, "Proven in": " · ".join(cats), "Horizons": len(cats)}
            for cat in CATS:
                hit = PS[cat][PS[cat]["Symbol"] == sym]
                r[f"{cat} PF"] = float(hit["Profit factor"].iloc[0]) if len(hit) else None
            rows.append(r)
        lead = pd.DataFrame(rows).sort_values("Horizons", ascending=False)
        st.dataframe(lead, hide_index=True, use_container_width=True,
                     column_config={f"{c} PF": st.column_config.NumberColumn(format="%.2f")
                                    for c in CATS})
        st.caption("Stocks that responded well to more than one rule – the most reliable "
                   "candidates when they appear on the Opportunities page.")

st.download_button("⬇ Download per-stock results (CSV)",
                   ALL.to_csv(index=False).encode("utf-8-sig"),
                   "horizon_per_stock.csv", "text/csv")
if H and H.get("failed"):
    st.caption(f"{H['failed']} symbols skipped (no Yahoo data or under ~1.5 years of history).")
st.caption("Uses today's stock list, so delisted companies are missing (survivorship bias). "
           "Past results do not guarantee future results. Educational tool only.")
