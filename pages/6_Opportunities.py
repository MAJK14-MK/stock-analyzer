import io
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from indices import INDEX_FILES, get_index
from watchlist_store import load_lists

st.set_page_config(page_title="Opportunities", layout="wide")
st.title("🎯 Market Opportunities")
st.caption("⚡ Swing momentum (2–10 days) · 📅 Short-term pullback (1–4 weeks) · "
           "📆 Positional trend (1–3 months)")

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


# =====================================================================
# 1. UNIVERSE – entire NSE market by default
# =====================================================================
@st.cache_data(ttl=86400, show_spinner="Loading NSE stock list...")
def all_nse_symbols():
    try:
        r = requests.get("https://archives.nseindia.com/content/equities/EQUITY_L.csv",
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = df.columns.str.strip()
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
        return sorted(df["SYMBOL"].astype(str).str.strip().unique())
    except Exception:
        n500 = get_index("Nifty 500")           # fallback if NSE blocks the download
        return sorted(n500["Symbol"].astype(str).str.strip().unique()) if not n500.empty else []


st.sidebar.header("Universe")
mode = st.sidebar.radio("Scan", ["Entire NSE market", "Nifty 500",
                                 "Selected indices", "My watchlists"])
base = []
if mode == "Entire NSE market":
    base = all_nse_symbols()
elif mode == "Nifty 500":
    d0 = get_index("Nifty 500")
    base = list(d0["Symbol"].astype(str).str.strip()) if not d0.empty else []
elif mode == "Selected indices":
    picks = st.sidebar.multiselect("Indices", list(INDEX_FILES), default=["Nifty Midcap 150"])
    for p in picks:
        d0 = get_index(p)
        if not d0.empty:
            base += list(d0["Symbol"].astype(str).str.strip())
else:
    wl = load_lists()
    wl.update(st.session_state.get("watchlists", {}))
    picks = st.sidebar.multiselect("Watchlists", list(wl), default=list(wl)[:1])
    for p in picks:
        base += wl[p]

symbols = tuple(dict.fromkeys(
    s.strip().upper() + ("" if s.strip().upper().endswith((".NS", ".BO")) else ".NS")
    for s in base if str(s).strip()))

st.sidebar.header("Liquidity filter")
min_price = st.sidebar.number_input("Min price (₹)", 0, 5000, 50, 10)
min_value = st.sidebar.number_input("Min avg daily traded value (₹ Cr)", 0.0, 500.0, 5.0, 1.0)

st.sidebar.header("Position sizing")
capital = st.sidebar.number_input("Capital (₹)", 10000, 100000000, 100000, 10000)
risk_pct = st.sidebar.slider("Risk per trade (%)", 0.25, 3.0, 1.0, 0.25)
top_n = st.sidebar.slider("Show top N per category", 10, 100, 25, 5)


# =====================================================================
# 2. DATA
# =====================================================================
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def download_chunk(chunk):
    return yf.download(list(chunk), period="2y", group_by="ticker", auto_adjust=True,
                       progress=False, threads=True)


def pick(data, t):
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        return data[t] if t in data.columns.get_level_values(0) else None
    return data


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def nifty_stats():
    try:
        n = yf.download("^NSEI", period="2y", auto_adjust=True, progress=False,
                        multi_level_index=False)
        c = n["Close"].dropna()
        return {"r63": float(c.iloc[-1] / c.iloc[-64] - 1),
                "r126": float(c.iloc[-1] / c.iloc[-127] - 1),
                "close": float(c.iloc[-1]),
                "above50": bool(c.iloc[-1] > c.ewm(span=50, adjust=False).mean().iloc[-1]),
                "above200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1])}
    except Exception:
        return {"r63": 0.0, "r126": 0.0, "close": None, "above50": True, "above200": True}


# =====================================================================
# 3. ANALYSIS
# =====================================================================
def rsi14(c):
    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def clip100(x):
    return int(round(max(0.0, min(100.0, x))))


def plan(close, stop, k1, k2):
    risk = close - stop
    if risk <= 0:
        return None
    qty = int(min((capital * risk_pct / 100) // risk, capital // close))
    return {"Stop ₹": round(stop, 2), "T1 ₹": round(close + k1 * risk, 2),
            "T2 ₹": round(close + k2 * risk, 2), "R:R T2": f"1 : {k2}",
            "Risk %": round(risk / close * 100, 1), "Qty": qty}


def analyze(sym, d, n63):
    d = d.dropna(subset=["Close"])
    if len(d) < 260:
        return None
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    close = float(c.iloc[-1])
    value_cr = float((c * v).tail(20).mean()) / 1e7
    if close < min_price or value_cr < min_value:
        return None

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    rsi = float(rsi14(c).iloc[-1])
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])

    e20, e50 = float(ema20.iloc[-1]), float(ema50.iloc[-1])
    s50, s200 = float(sma50.iloc[-1]), float(sma200.iloc[-1])
    low_today = float(l.iloc[-1])
    chg1 = close / float(c.iloc[-2]) - 1
    vol_ratio = float(v.iloc[-1]) / max(float(v.iloc[-21:-1].mean()), 1.0)
    hi20 = float(h.iloc[-21:-1].max())
    hi52 = float(h.tail(252).max())
    rng = float(h.iloc[-1]) - low_today
    close_pos = (close - low_today) / rng if rng > 0 else 0.5
    r63 = close / float(c.iloc[-64]) - 1
    r126 = close / float(c.iloc[-127]) - 1
    rs63 = (r63 - n63) * 100

    base_row = {"Symbol": sym.replace(".NS", "").replace(".BO", ""),
                "Code": sym,
                "Close ₹": round(close, 2), "Chg %": round(chg1 * 100, 2),
                "Vol × avg": round(vol_ratio, 2), "Value ₹Cr": round(value_cr, 1),
                "RSI": round(rsi, 1), "RS vs Nifty 3M %": round(rs63, 1),
                "From 52w high %": round((close / hi52 - 1) * 100, 1)}
    rows = []

    # ---- ⚡ Swing momentum (2–10 days): stock moving today ----
    breakout = close >= hi20
    if (chg1 >= 0.02 and vol_ratio >= 1.5 and close > e20 and 55 <= rsi <= 78
            and (breakout or close_pos >= 0.75)):
        stop = max(low_today - 0.1 * atr, close - 1.5 * atr)
        stop = min(stop, close - 0.75 * atr)                 # avoid a too-tight stop
        p = plan(close, stop, 1.5, 2.5)
        if p:
            strength = (min(vol_ratio, 4) / 4 * 30 + min(chg1 / 0.06, 1) * 30
                        + close_pos * 20 + (20 if breakout else 0))
            why = (f"+{chg1 * 100:.1f}% on {vol_ratio:.1f}× volume; "
                   + ("20-day breakout" if breakout else "closed near day high"))
            rows.append({**base_row, "Horizon": "⚡ Swing", "Strength": clip100(strength),
                         "Entry range ₹": f"{close - 0.25 * atr:,.1f} – {close + 0.5 * atr:,.1f}",
                         **p, "Hold": "2–10 days", "Why": why})

    # ---- 📅 Short-term pullback (1–4 weeks): dip to EMA20 in an uptrend ----
    dist20 = close / e20 - 1
    if (close > s50 and e20 > e50 and s50 > s200 and abs(dist20) <= 0.03
            and 40 <= rsi <= 62 and hist.iloc[-1] > hist.iloc[-2] and chg1 > 0):
        low10 = float(l.tail(10).min())
        stop = max(min(low10 - 0.1 * atr, close - 1.5 * atr), close - 2.5 * atr)
        p = plan(close, stop, 2, 3)
        if p:
            strength = (40 * (1 - abs(dist20) / 0.03) + 30 * min(max(rs63, 0) / 15, 1)
                        + 30 * min(max(r63, 0) / 0.25, 1))
            why = f"Uptrend pullback to EMA20 ({dist20 * 100:+.1f}%), momentum turning up"
            rows.append({**base_row, "Horizon": "📅 Short-term", "Strength": clip100(strength),
                         "Entry range ₹": f"{max(close - 0.5 * atr, low10):,.1f} – {close + 0.25 * atr:,.1f}",
                         **p, "Hold": "1–4 weeks", "Why": why})

    # ---- 📆 Positional trend (1–3 months): market leaders ----
    if (close > s50 > s200 and s200 > float(sma200.iloc[-21]) and rs63 > 0 and r126 > 0
            and close >= 0.85 * hi52 and 50 <= rsi <= 72):
        stop = min(close - 2 * atr, max(close - 3.5 * atr, s50 * 0.97))
        p = plan(close, stop, 2, 3.5)
        if p:
            strength = (40 * min(rs63 / 20, 1) + 30 * (close / hi52 - 0.85) / 0.15
                        + 30 * min(r126 / 0.4, 1))
            lo = min(close, max(e20, close - atr))
            why = f"{r126 * 100:+.0f}% in 6 months; beating Nifty by {rs63:.0f} pts (3M)"
            rows.append({**base_row, "Horizon": "📆 Positional", "Strength": clip100(strength),
                         "Entry range ₹": f"{lo:,.1f} – {close + 0.25 * atr:,.1f}",
                         **p, "Hold": "1–3 months", "Why": why})

    return rows, close > s50


# =====================================================================
# 4. RUN
# =====================================================================
st.caption(f"{len(symbols)} stocks in universe")
if len(symbols) > 600:
    st.info("Large universe: first run takes about 5–10 minutes (results are cached for 6 hours).")

if st.button("▶ Find opportunities", type="primary", disabled=not symbols):
    ns = nifty_stats()
    rows, breadth, failed = [], [], 0
    chunks = [symbols[i:i + 100] for i in range(0, len(symbols), 100)]
    bar = st.progress(0.0)
    for k, ch in enumerate(chunks, 1):
        bar.progress(k / len(chunks), text=f"Analysing batch {k}/{len(chunks)} "
                                           f"({len(symbols)} stocks)")
        try:
            data = download_chunk(ch)
        except Exception:
            failed += len(ch)
            continue
        for t in ch:
            try:
                d = pick(data, t)
                if d is None:
                    failed += 1
                    continue
                out = analyze(t, d, ns["r63"])
                if out is None:
                    continue
                r, above = out
                breadth.append(above)
                rows.extend(r)
            except Exception:
                failed += 1
    bar.empty()
    st.session_state["opp"] = {
        "rows": pd.DataFrame(rows), "nifty": ns, "liquid": len(breadth),
        "breadth": float(np.mean(breadth) * 100) if breadth else None,
        "failed": failed, "universe": len(symbols),
        "time": pd.Timestamp.now().strftime("%d-%b-%Y %H:%M")}

# =====================================================================
# 5. RESULTS
# =====================================================================
if "opp" not in st.session_state:
    st.info("Choose a universe in the sidebar and click **▶ Find opportunities**.")
    st.stop()

R = st.session_state["opp"]
res, ns = R["rows"], R["nifty"]

st.subheader("🌡️ Market mood")
if ns["above50"] and ns["above200"]:
    trend = "🟢 Uptrend"
elif not ns["above50"] and not ns["above200"]:
    trend = "🔴 Downtrend"
else:
    trend = "🟡 Mixed"
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Universe", R["universe"])
m2.metric("Liquid stocks analysed", R["liquid"])
m3.metric("Breadth (% above 50-DMA)", "—" if R["breadth"] is None else f"{R['breadth']:.0f}%")
m4.metric("Nifty trend", trend)
m5.metric("Opportunities", len(res))
st.caption(f"Last run: {R['time']}")

if (R["breadth"] is not None and R["breadth"] < 40) or not ns["above50"]:
    st.warning("⚠️ Weak market: fewer setups work. Reduce position size, prefer "
               "Positional leaders, and be selective with Swing momentum trades.")

if res.empty:
    st.info("No stocks matched today. This is normal on weak or quiet days.")
    st.stop()

COLS = ["Symbol", "Strength", "Close ₹", "Chg %", "Entry range ₹", "Stop ₹", "T1 ₹", "T2 ₹",
        "R:R T2", "Risk %", "Qty", "Hold", "Vol × avg", "Value ₹Cr", "RSI",
        "RS vs Nifty 3M %", "From 52w high %", "Why"]
CFG = {"Strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=100,
                                                   format="%d")}
GUIDE = {
    "⚡ Swing": "Buy next morning inside the entry range. Skip if it opens above the range. "
               "Book part at T1, trail the stop to entry, exit the rest at T2 or within 10 days.",
    "📅 Short-term": "Buy inside the entry range over the next 1–3 days. Move the stop to entry "
                    "once T1 is hit. Exit if the stock closes below EMA50.",
    "📆 Positional": "Buy in the entry range or on a dip towards EMA20. Review weekly. "
                    "Exit on a weekly close below the 50-day average or at T2.",
}

labels = ["⚡ Swing", "📅 Short-term", "📆 Positional"]
counts = [int((res["Horizon"] == h).sum()) for h in labels]
tabs = st.tabs([f"⚡ Swing momentum ({counts[0]})", f"📅 Short-term pullback ({counts[1]})",
                f"📆 Positional trend ({counts[2]})", "📋 All"])

for i, tab in enumerate(tabs):
    with tab:
        if i < 3:
            h = labels[i]
            st.caption(GUIDE[h])
            v = res[res["Horizon"] == h].sort_values("Strength", ascending=False).head(top_n)
            cols = COLS
        else:
            v = res.sort_values(["Horizon", "Strength"], ascending=[True, False])
            cols = ["Horizon"] + COLS
        if v.empty:
            st.info("No stocks in this category today.")
            continue
        v = v.reset_index(drop=True)
        ev = st.dataframe(v[cols], hide_index=True, use_container_width=True,
                          column_config=CFG, on_select="rerun",
                          selection_mode="single-row", key=f"opp_tab_{i}")
        if ev.selection.rows:
            sel = v.iloc[ev.selection.rows[0]]
            if st.button(f"📈 Open {sel['Symbol']} in Analyzer", key=f"open_{i}"):
                st.session_state["selected_symbol"] = sel["Code"]
                st.switch_page("app.py")

st.download_button("⬇ Download all opportunities (CSV)",
                   res.drop(columns="Code").to_csv(index=False).encode("utf-8"),
                   "opportunities.csv", "text/csv")
if R["failed"]:
    st.caption(f"{R['failed']} symbols had no Yahoo data and were skipped.")
st.info("A stock can appear in more than one category. Rules-based screening only – "
        "check the Analyzer and Fundamentals before acting. Educational tool, not advice.")