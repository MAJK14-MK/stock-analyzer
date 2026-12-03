import io
import re

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from universe import universe_picker, load_validation, short
from pick_store import save_picks

st.set_page_config(page_title="Opportunities", layout="wide")
st.markdown("## 🎯 Market Opportunities")
st.caption("⚡ Swing momentum (2–10 days) · 📅 Short-term pullback (1–4 weeks) · "
           "📆 Positional trend (1–3 months)")

# =====================================================================
# 1. SETTINGS (universe shared with Horizon Validation)
# =====================================================================
mode, label, symbols = universe_picker()

st.sidebar.header("Liquidity filter")
min_price = st.sidebar.number_input("Min price (₹)", 0, 5000, 50, 10)
min_value = st.sidebar.number_input("Min avg daily traded value (₹ Cr)", 0.0, 500.0, 5.0, 1.0)

st.sidebar.header("Position sizing")
capital = st.sidebar.number_input("Capital (₹)", 10000, 100000000, 100000, 10000)
risk_pct = st.sidebar.slider("Risk per trade (%)", 0.25, 3.0, 1.0, 0.25)
top_n = st.sidebar.slider("Show top N per category", 10, 100, 25, 5)

st.sidebar.header("Validation link")
only_proven = st.sidebar.checkbox("Show only stocks ✅ Proven for that horizon", False)

st.sidebar.header("Pick Tracker")
auto_save = st.sidebar.checkbox("Auto-save picks after each scan", True)

vdf, vmeta = load_validation()
vmap = {}
if vdf is not None and not vdf.empty:
    vmap = {(str(s), c): v for s, c, v in
            zip(vdf["Symbol"], vdf["Category"], vdf["Stock verdict"])}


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
                "above50": bool(c.iloc[-1] > c.ewm(span=50, adjust=False).mean().iloc[-1]),
                "above200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1])}
    except Exception:
        return {"r63": 0.0, "above50": True, "above200": True}


# =====================================================================
# 3. ANALYSIS (Horizon Validation tests these same rules)
# =====================================================================
def rsi14(c):
    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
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
    atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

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

    base_row = {"Symbol": short(sym), "Code": sym,
                "Close ₹": round(close, 2), "Chg %": round(chg1 * 100, 2),
                "Vol × avg": round(vol_ratio, 2), "Value ₹Cr": round(value_cr, 1),
                "RSI": round(rsi, 1), "RS vs Nifty 3M %": round(rs63, 1),
                "From 52w high %": round((close / hi52 - 1) * 100, 1)}
    rows = []

    breakout = close >= hi20
    if (chg1 >= 0.02 and vol_ratio >= 1.5 and close > e20 and 55 <= rsi <= 78
            and (breakout or close_pos >= 0.75)):
        stop = max(low_today - 0.1 * atr, close - 1.5 * atr)
        stop = min(stop, close - 0.75 * atr)
        p = plan(close, stop, 1.5, 2.5)
        if p:
            strength = (min(vol_ratio, 4) / 4 * 30 + min(chg1 / 0.06, 1) * 30
                        + close_pos * 20 + (20 if breakout else 0))
            why = (f"+{chg1 * 100:.1f}% on {vol_ratio:.1f}× volume; "
                   + ("20-day breakout" if breakout else "closed near day high"))
            rows.append({**base_row, "Horizon": "⚡ Swing", "Strength": clip100(strength),
                         "Entry range ₹": f"{close - 0.25 * atr:,.1f} – {close + 0.5 * atr:,.1f}",
                         **p, "Hold": "2–10 days", "Why": why})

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
with st.container(border=True):
    a, b = st.columns([3, 1])
    a.markdown(f"**Universe:** {label} · **{len(symbols)}** stocks")
    if vmap:
        a.caption(f"🔗 Validation linked – Horizon Validation run on {vmeta.get('time', '?')} "
                  f"({vmeta.get('universe', '?')})")
    else:
        a.caption("🔗 No validation results yet – run Horizon Validation to fill the "
                  "'Validated' column.")
    run = b.button("▶ Find opportunities", type="primary", disabled=not symbols,
                   use_container_width=True)
if len(symbols) > 600:
    st.info("Large universe: the first scan takes about 5–10 minutes. Prices are reused for "
            "6 hours so a second scan the same evening is fast. Picks are saved separately.")

if run:
    ns = nifty_stats()
    rows, breadth, failed = [], [], 0
    chunks = [symbols[i:i + 100] for i in range(0, len(symbols), 100)]
    bar = st.progress(0.0)
    for k, ch in enumerate(chunks, 1):
        bar.progress(k / len(chunks), text=f"Analysing batch {k}/{len(chunks)}")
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
    res_new = pd.DataFrame(rows)
    if not res_new.empty:
        res_new["Validated"] = [vmap.get((s, h), "— not tested")
                                for s, h in zip(res_new["Symbol"], res_new["Horizon"])]
    st.session_state["opp"] = {
        "rows": res_new, "nifty": ns, "liquid": len(breadth),
        "breadth": float(np.mean(breadth) * 100) if breadth else None,
        "failed": failed, "universe": len(symbols), "label": label,
        "time": pd.Timestamp.now().strftime("%d-%b-%Y %H:%M"), "saved": False}
    if auto_save and not res_new.empty:
        ok, msg = save_picks(res_new, label)
        st.session_state["opp"]["saved"] = ok
        (st.toast if ok else st.warning)(("💾 " if ok else "") + msg)

# =====================================================================
# 5. RESULTS
# =====================================================================
if "opp" not in st.session_state:
    st.info("Choose a universe in the sidebar and click **▶ Find opportunities**.")
    st.stop()

R = st.session_state["opp"]
res, ns = R["rows"].copy(), R["nifty"]

if ns["above50"] and ns["above200"]:
    trend = "🟢 Up"
elif not ns["above50"] and not ns["above200"]:
    trend = "🔴 Down"
else:
    trend = "🟡 Mixed"

with st.container(border=True):
    st.markdown(f"**🌡️ Market mood** · {R['label']} · last run {R['time']}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Universe", R["universe"])
    m2.metric("Liquid stocks", R["liquid"])
    m3.metric("Above 50-DMA", "—" if R["breadth"] is None else f"{R['breadth']:.0f}%")
    m4.metric("Nifty trend", trend)
    m5.metric("Opportunities", len(res))

if (R["breadth"] is not None and R["breadth"] < 40) or not ns["above50"]:
    st.warning("⚠️ Weak market: fewer setups work. Reduce size, prefer Positional leaders.")

if res.empty:
    st.info("No stocks matched today. This is normal on weak or quiet days.")
    st.stop()

if "Validated" not in res.columns:
    res["Validated"] = "— not tested"
if only_proven:
    res = res[res["Validated"] == "✅ Proven"]

s1, s2 = st.columns([3, 1])
s1.caption("💾 Today's picks are saved to the Pick Tracker." if R.get("saved")
           else "Picks not saved yet for this scan.")
if s2.button("💾 Save today's picks", use_container_width=True, disabled=R.get("saved", False)):
    ok, msg = save_picks(R["rows"], R["label"])
    st.session_state["opp"]["saved"] = ok
    (st.success if ok else st.warning)(msg)

COLS = ["Symbol", "Validated", "Strength", "Close ₹", "Chg %", "Entry range ₹", "Stop ₹",
        "T1 ₹", "T2 ₹", "R:R T2", "Risk %", "Qty", "Vol × avg", "Value ₹Cr", "RSI",
        "RS vs Nifty 3M %", "From 52w high %", "Why"]
CFG = {"Strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=100,
                                                   format="%d"),
       "Chg %": st.column_config.NumberColumn(format="%+.2f%%")}
GUIDE = {
    "⚡ Swing": "Buy next morning inside the entry range; skip if it opens above. Book half at "
               "T1, move stop to entry, exit the rest at T2 or within 10 days.",
    "📅 Short-term": "Buy inside the entry range over 1–3 days. Move stop to entry at T1. "
                    "Exit on a close below EMA50.",
    "📆 Positional": "Buy in the range or on a dip to EMA20. Review weekly. Exit on a weekly "
                    "close below the 50-day average or at T2.",
}

labels = ["⚡ Swing", "📅 Short-term", "📆 Positional"]
counts = [int((res["Horizon"] == h).sum()) for h in labels]
tabs = st.tabs([f"⚡ Swing ({counts[0]})", f"📅 Short-term ({counts[1]})",
                f"📆 Positional ({counts[2]})"])

for i, tab in enumerate(tabs):
    with tab:
        h = labels[i]
        st.caption(GUIDE[h])
        v = res[res["Horizon"] == h].copy()
        if v.empty:
            st.info("No stocks in this category today.")
            continue
        v["_p"] = (v["Validated"] == "✅ Proven").astype(int)
        v = v.sort_values(["_p", "Strength"], ascending=False).head(top_n).reset_index(drop=True)
        ev = st.dataframe(v[COLS], hide_index=True, use_container_width=True,
                          column_config=CFG, on_select="rerun",
                          selection_mode="single-row", key=f"opp_tab_{i}")
        if ev.selection.rows:
            sel = v.iloc[ev.selection.rows[0]]
            if st.button(f"📈 Open {sel['Symbol']} in Analyzer", key=f"open_{i}"):
                st.session_state["selected_symbol"] = sel["Code"]
                st.switch_page("analyzer.py")


# =====================================================================
# 6. CLEAN EXPORT (opens correctly in Excel)
# =====================================================================
def plain(x):
    x = (str(x).replace("₹", "Rs").replace("–", "-").replace("—", "-")
         .replace("×", "x").replace("✅", "Proven"))
    x = re.sub(r"[^\x00-\x7F]+", "", x)                # drop emojis / special symbols
    return re.sub(r"\s+", " ", x).strip()


def clean_export(df):
    out = df.drop(columns=[c for c in ["Code", "_p"] if c in df.columns]).copy()
    out.columns = [plain(c) for c in out.columns]
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(plain)
    if "R:R T2" in out.columns:                         # '1 : 2.5' -> 2.5 (Excel read it as time)
        out = out.rename(columns={"R:R T2": "Reward to risk (T2)"})
        out["Reward to risk (T2)"] = pd.to_numeric(
            out["Reward to risk (T2)"].str.replace("1 :", "", regex=False).str.strip(),
            errors="coerce")
    if "Validated" in out.columns:
        out["Validated"] = out["Validated"].replace({"Proven Proven": "Proven",
                                                     "Proven": "Proven", "- not tested":
                                                     "Not tested"})
    return out


export = clean_export(res)
stamp = pd.Timestamp.now().strftime("%Y-%m-%d")
d1, d2 = st.columns(2)
try:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        export.to_excel(xw, index=False, sheet_name="Opportunities")
        ws = xw.sheets["Opportunities"]
        for col in ws.columns:                          # auto column width
            width = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(width + 2, 45)
        ws.freeze_panes = "B2"
    d1.download_button("⬇ Download opportunities (Excel)", buf.getvalue(),
                       f"opportunities_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True, type="primary")
except Exception:
    d1.caption("Excel export needs 'openpyxl' in requirements.txt.")
d2.download_button("⬇ Download opportunities (CSV)",
                   export.to_csv(index=False).encode("utf-8-sig"),
                   f"opportunities_{stamp}.csv", "text/csv", use_container_width=True)
st.caption("✅ Proven stocks are listed first in each tab. Educational tool, not advice.")
