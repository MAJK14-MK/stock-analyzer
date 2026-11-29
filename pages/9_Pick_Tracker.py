import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from pick_store import load_all_picks, list_pick_files
from universe import short

st.set_page_config(page_title="Pick Tracker", layout="wide")
st.markdown("## 📒 Pick Tracker")
st.caption("Follows every saved Opportunities pick forward in real prices – did it enter, "
           "hit T1, T2, the stop, or is it still open? This is the live test of your rules.")

CATS = ["⚡ Swing", "📅 Short-term", "📆 Positional"]
MAX_HOLD = {"⚡ Swing": 10, "📅 Short-term": 20, "📆 Positional": 63}
ENTRY_DAYS = {"⚡ Swing": 1, "📅 Short-term": 3, "📆 Positional": 3}


def parse_range(txt):
    try:
        lo, hi = str(txt).replace(",", "").split("–")
        return float(lo), float(hi)
    except Exception:
        return None, None


@st.cache_data(ttl=3 * 3600, show_spinner="Downloading prices for saved picks...")
def prices(codes, start):
    return yf.download(list(codes), start=start, group_by="ticker", auto_adjust=True,
                       progress=False, threads=True)


def series_for(data, code):
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        if code not in data.columns.get_level_values(0):
            return None
        d = data[code]
    else:
        d = data
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize(None) if idx.tz is not None else idx
    return d


def evaluate(p, d):
    """Applies the same plan shown on Opportunities: enter inside the range, half at T1
    (stop moves to entry), rest at T2, stop-loss, time limit."""
    out = {"Status": "⏳ Waiting", "Entry date": None, "Entry ₹": None, "Exit date": None,
           "Exit ₹": None, "Result %": None, "Days": None, "Last ₹": None}
    if d is None:
        out["Status"] = "❔ No data"
        return out
    after = d[d.index > pd.Timestamp(p["Pick date"])]
    if after.empty:
        return out
    out["Last ₹"] = round(float(after["Close"].iloc[-1]), 2)
    cat = p["Horizon"]
    _, hi_r = parse_range(p["Entry range ₹"])
    stop, t1, t2 = float(p["Stop ₹"]), float(p["T1 ₹"]), float(p["T2 ₹"])

    e, ep = None, None
    for k in range(min(ENTRY_DAYS.get(cat, 1), len(after))):
        o, lo = float(after["Open"].iloc[k]), float(after["Low"].iloc[k])
        if hi_r is None or o <= hi_r:
            e, ep = k, o
            break
        if lo <= hi_r:
            e, ep = k, hi_r
            break
    if e is None:
        if len(after) >= ENTRY_DAYS.get(cat, 1):
            out["Status"] = "⛔ Not entered (gapped above range)"
        return out
    if ep <= stop:
        out["Status"] = "⛔ Not entered (opened below stop)"
        return out

    out["Entry date"], out["Entry ₹"] = after.index[e].date(), round(ep, 2)
    stop_cur, rem, t1_hit, realized, status = stop, 1.0, False, 0.0, None
    last = min(e + MAX_HOLD.get(cat, 20) - 1, len(after) - 1)
    x = e
    for x in range(e, last + 1):
        ox = float(after["Open"].iloc[x])
        hx = float(after["High"].iloc[x])
        lx = float(after["Low"].iloc[x])
        if x > e and ox <= stop_cur:
            realized += rem * ox
            rem, status = 0.0, ("🟡 T1 then stopped at entry" if t1_hit else "🔴 Stopped out")
            break
        if lx <= stop_cur:
            realized += rem * stop_cur
            rem, status = 0.0, ("🟡 T1 then stopped at entry" if t1_hit else "🔴 Stopped out")
            break
        if (not t1_hit) and hx >= t1:
            realized += 0.5 * t1
            rem, t1_hit = 0.5, True
            stop_cur = max(stop_cur, ep)
        if hx >= t2:
            realized += rem * t2
            rem, status = 0.0, "🟢 Hit T2"
            break

    days = x - e + 1
    if rem > 0:
        if days >= MAX_HOLD.get(cat, 20):
            realized += rem * float(after["Close"].iloc[x])
            status = "🟢 T1 then time exit" if t1_hit else "⚪ Time exit"
        else:
            cur = float(after["Close"].iloc[-1])
            unreal = ((realized + rem * cur) - ep) / ep * 100
            out.update({"Status": "🔵 Open (T1 hit)" if t1_hit else "🔵 Open",
                        "Result %": round(unreal, 2), "Days": days})
            return out
    out.update({"Status": status, "Exit date": after.index[x].date(),
                "Exit ₹": round(realized, 2),
                "Result %": round((realized - ep) / ep * 100, 2), "Days": days})
    return out


# =====================================================================
# LOAD
# =====================================================================
picks = load_all_picks()
files = list_pick_files()
if picks.empty:
    st.info("No saved picks yet. Run **Opportunities** – picks are saved automatically after "
            "each scan (or use **💾 Save today's picks**).")
    st.stop()

picks["Pick date"] = pd.to_datetime(picks["Pick date"]).dt.strftime("%Y-%m-%d")
picks = picks.drop_duplicates(["Pick date", "Horizon", "Symbol"], keep="last")
if "Code" not in picks.columns or picks["Code"].isna().any():
    picks["Code"] = picks.get("Code", pd.Series(index=picks.index)).fillna(
        picks["Symbol"].astype(str) + ".NS")
if "Validated" not in picks.columns:
    picks["Validated"] = "— not tested"

# ---------- Filters ----------
st.sidebar.header("Filters")
dates = sorted(picks["Pick date"].unique())
d_from, d_to = st.sidebar.select_slider("Pick dates", options=dates,
                                        value=(dates[0], dates[-1]))
hz = st.sidebar.multiselect("Horizon", CATS, default=CATS)
proven_only = st.sidebar.checkbox("Only ✅ Proven picks", False)
top_only = st.sidebar.slider("Only top N per horizon per day (by Strength)", 5, 100, 25, 5)

f = picks[(picks["Pick date"] >= d_from) & (picks["Pick date"] <= d_to)
          & picks["Horizon"].isin(hz)].copy()
if proven_only:
    f = f[f["Validated"] == "✅ Proven"]
f = (f.sort_values("Strength", ascending=False)
      .groupby(["Pick date", "Horizon"]).head(top_only))

with st.container(border=True):
    a, b = st.columns([3, 1])
    a.markdown(f"**{len(files)}** days saved · **{len(f)}** picks in view · "
               f"{d_from} → {d_to}")
    a.caption("Tracking uses the plan saved on the pick day – no hindsight.")
    go_btn = b.button("🔄 Update outcomes", type="primary", use_container_width=True)

if not go_btn and "pt" not in st.session_state:
    st.info("Click **🔄 Update outcomes** to check every pick against prices since its date.")
    st.stop()

if go_btn:
    codes = tuple(sorted(f["Code"].unique()))
    start = (pd.Timestamp(f["Pick date"].min()) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    data = prices(codes, start) if codes else None
    rows = []
    for _, p in f.iterrows():
        rows.append({**p.to_dict(), **evaluate(p, series_for(data, p["Code"]))})
    st.session_state["pt"] = pd.DataFrame(rows)

T = st.session_state["pt"]
T = T[T["Pick date"].isin(f["Pick date"]) & T["Horizon"].isin(hz)]
if proven_only:
    T = T[T["Validated"] == "✅ Proven"]

closed = T[T["Exit date"].notna()]
opened = T[T["Status"].astype(str).str.startswith("🔵")]
entered = pd.concat([closed, opened])


def stats(df):
    r = df["Result %"].dropna()
    if r.empty:
        return {"Trades": 0, "Win rate %": None, "Avg %": None, "Profit factor": None}
    w, l = r[r > 0].sum(), abs(r[r <= 0].sum())
    return {"Trades": len(r), "Win rate %": round((r > 0).mean() * 100, 1),
            "Avg %": round(r.mean(), 2), "Profit factor": round(w / l, 2) if l else None}


# =====================================================================
# SUMMARY
# =====================================================================
s = stats(closed)
k = st.columns(6)
k[0].metric("Picks", len(T))
k[1].metric("Entered", len(entered))
k[2].metric("Closed", s["Trades"])
k[3].metric("Win rate", "—" if s["Win rate %"] is None else f"{s['Win rate %']:.0f}%")
k[4].metric("Avg / closed trade", "—" if s["Avg %"] is None else f"{s['Avg %']:+.2f}%")
k[5].metric("Open now", len(opened))
st.caption("Results are % per trade before charges (about 0.25–0.35% round-trip for delivery).")

if s["Trades"] < 30:
    st.info(f"Only {s['Trades']} closed trades so far – keep saving picks. Judge the rules "
            "after about 50–100 closed trades.")

t1, t2, t3, t4 = st.tabs(["📊 Scorecard", "🔵 Open trades", "📋 All picks", "📈 Equity"])

with t1:
    rows = []
    for cat in CATS:
        for lab, sub in [("✅ Proven", closed[closed["Validated"] == "✅ Proven"]),
                         ("Not proven", closed[closed["Validated"] != "✅ Proven"])]:
            c = sub[sub["Horizon"] == cat]
            rows.append({"Horizon": cat, "Group": lab, **stats(c)})
    st.markdown("**Closed trades by horizon – Proven vs not proven**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"Avg %": st.column_config.NumberColumn(format="%+.2f%%")})
    st.caption("The key question: do ✅ Proven picks beat the rest? If yes over 50+ trades, "
               "trade only Proven picks.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**How picks ended**")
        st.dataframe((T["Status"].value_counts(normalize=True) * 100).round(1)
                     .rename("% of picks").to_frame(), use_container_width=True)
    with c2:
        st.markdown("**Entry rate by horizon**")
        er = T.groupby("Horizon").apply(
            lambda g: round((~g["Status"].astype(str).str.startswith(("⛔", "⏳", "❔"))).mean()
                            * 100, 1)).rename("% entered")
        st.dataframe(er.to_frame(), use_container_width=True)
        st.caption("A low entry rate means most picks gap up next morning – consider "
                   "buying earlier or widening the entry range.")

COLS = ["Pick date", "Horizon", "Symbol", "Validated", "Strength", "Status", "Entry date",
        "Entry ₹", "Stop ₹", "T1 ₹", "T2 ₹", "Exit date", "Exit ₹", "Last ₹", "Result %", "Days"]
CFG = {"Result %": st.column_config.NumberColumn(format="%+.2f%%")}

with t2:
    if opened.empty:
        st.info("No open trades.")
    else:
        st.dataframe(opened[[c for c in COLS if c in opened.columns]]
                     .sort_values("Pick date", ascending=False),
                     hide_index=True, use_container_width=True, column_config=CFG)

with t3:
    st.dataframe(T[[c for c in COLS if c in T.columns]].sort_values("Pick date", ascending=False),
                 hide_index=True, use_container_width=True, column_config=CFG)
    st.download_button("⬇ Download (CSV)", T.to_csv(index=False).encode("utf-8"),
                       "pick_tracker.csv", "text/csv")

with t4:
    if closed.empty:
        st.info("No closed trades yet.")
    else:
        fig = go.Figure()
        for cat in CATS:
            c = closed[closed["Horizon"] == cat].sort_values("Exit date")
            if not c.empty:
                fig.add_trace(go.Scatter(x=pd.to_datetime(c["Exit date"]),
                                         y=c["Result %"].cumsum(), mode="lines", name=cat))
        fig.update_layout(height=400, yaxis_title="Cumulative % (sum of trades)",
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)

st.caption("Educational tool only – not investment advice.")
