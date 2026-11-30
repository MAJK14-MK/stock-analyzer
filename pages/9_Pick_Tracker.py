import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from pick_store import load_all_picks, list_pick_files

st.set_page_config(page_title="Pick Tracker", layout="wide")
st.markdown("## 📒 Pick Tracker")
st.caption("Follows every saved Opportunities pick forward in real prices – did it enter, "
           "hit T1, T2, the stop, or is it still open? This is the live test of your rules.")

CATS = ["⚡ Swing", "📅 Short-term", "📆 Positional"]
MAX_HOLD = {"⚡ Swing": 10, "📅 Short-term": 20, "📆 Positional": 63}
ENTRY_DAYS = {"⚡ Swing": 1, "📅 Short-term": 3, "📆 Positional": 3}


# =====================================================================
# 1. HELPERS
# =====================================================================
def parse_range(txt):
    try:
        lo, hi = str(txt).replace(",", "").split("–")
        return float(lo), float(hi)
    except Exception:
        return None, None


@st.cache_data(ttl=3 * 3600, show_spinner="Checking saved picks against latest prices...")
def prices(codes, start):
    if not codes:
        return None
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
    """Same plan as Opportunities: enter inside the range, half at T1 (stop moves to
    entry), rest at T2, stop-loss, time limit."""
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


def stats(df):
    r = df["Result %"].dropna()
    if r.empty:
        return {"Trades": 0, "Win rate %": None, "Avg %": None, "Profit factor": None}
    w, l = r[r > 0].sum(), abs(r[r <= 0].sum())
    return {"Trades": len(r), "Win rate %": round((r > 0).mean() * 100, 1),
            "Avg %": round(r.mean(), 2), "Profit factor": round(w / l, 2) if l else None}


# =====================================================================
# 2. LOAD SAVED PICKS
# =====================================================================
picks = load_all_picks()
files = list_pick_files()
if picks.empty:
    st.info("No saved picks yet. Run **Opportunities** – picks are saved automatically after "
            "each scan (or use **💾 Save today's picks**).")
    st.stop()

picks["Pick date"] = pd.to_datetime(picks["Pick date"]).dt.strftime("%Y-%m-%d")
picks = picks.drop_duplicates(["Pick date", "Horizon", "Symbol"], keep="last")
if "Code" not in picks.columns:
    picks["Code"] = None
picks["Code"] = picks["Code"].fillna(picks["Symbol"].astype(str) + ".NS")
if "Validated" not in picks.columns:
    picks["Validated"] = "— not tested"
picks["Validated"] = picks["Validated"].fillna("— not tested")
picks["Strength"] = pd.to_numeric(picks.get("Strength"), errors="coerce").fillna(0)

# ---------- Filters ----------
st.sidebar.header("Filters")
dates = sorted(picks["Pick date"].unique())
if len(dates) > 1:
    d_from, d_to = st.sidebar.select_slider("Pick dates", options=dates,
                                            value=(dates[0], dates[-1]))
else:
    d_from = d_to = dates[0]
    st.sidebar.caption(f"Pick date: {dates[0]}")
hz = st.sidebar.multiselect("Horizon", CATS, default=CATS)
proven_only = st.sidebar.checkbox("Only ✅ Proven picks", False)
top_only = st.sidebar.slider("Only top N per horizon per day (by Strength)", 5, 100, 25, 5)

f = picks[(picks["Pick date"] >= d_from) & (picks["Pick date"] <= d_to)
          & picks["Horizon"].isin(hz)].copy()
if proven_only:
    f = f[f["Validated"] == "✅ Proven"]
f = (f.sort_values("Strength", ascending=False)
      .groupby(["Pick date", "Horizon"]).head(top_only))

# =====================================================================
# 3. OUTCOMES – calculated automatically (prices cached 3 hours)
# =====================================================================
with st.container(border=True):
    a, b = st.columns([3, 1])
    a.markdown(f"**{len(files)}** days saved · **{len(f)}** picks in view · "
               f"{d_from} → {d_to}")
    a.caption("Outcomes update automatically on opening (prices refreshed every 3 hours). "
              "Tracking uses the plan saved on the pick day – no hindsight.")
    if b.button("🔄 Refresh prices now", use_container_width=True):
        prices.clear()
        st.rerun()

if f.empty:
    st.info("No picks match the filters.")
    st.stop()

codes = tuple(sorted(f["Code"].astype(str).unique()))
start = (pd.Timestamp(f["Pick date"].min()) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
try:
    data = prices(codes, start)
except Exception:
    data = None
    st.warning("Could not download prices right now – try **🔄 Refresh prices now** later.")

T = pd.DataFrame([{**p.to_dict(), **evaluate(p, series_for(data, p["Code"]))}
                  for _, p in f.iterrows()])

closed = T[T["Exit date"].notna()]
opened = T[T["Status"].astype(str).str.startswith("🔵")]
waiting = T[T["Status"].astype(str).str.startswith("⏳")]
entered = pd.concat([closed, opened])

if len(waiting) == len(T):
    st.info(f"All {len(T)} picks are **⏳ Waiting** – they were picked on {d_to}, so results "
            "start after the next trading day. Come back in a day or two; outcomes will "
            "appear here automatically.")

# =====================================================================
# 4. SUMMARY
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

if 0 < s["Trades"] < 30:
    st.info(f"Only {s['Trades']} closed trades so far – judge the rules after about "
            "50–100 closed trades.")

COLS = ["Pick date", "Horizon", "Symbol", "Validated", "Strength", "Status", "Entry date",
        "Entry ₹", "Stop ₹", "T1 ₹", "T2 ₹", "Exit date", "Exit ₹", "Last ₹", "Result %", "Days"]
CFG = {"Result %": st.column_config.NumberColumn(format="%+.2f%%"),
       "Strength": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")}

t1, t2, t3, t4 = st.tabs(["📋 All picks", "🔵 Open trades", "📊 Scorecard", "📈 Equity"])

with t1:
    st.dataframe(T[[c for c in COLS if c in T.columns]]
                 .sort_values(["Pick date", "Strength"], ascending=[False, False]),
                 hide_index=True, use_container_width=True, column_config=CFG)
    st.download_button("⬇ Download (CSV)", T.to_csv(index=False).encode("utf-8-sig"),
                       "pick_tracker.csv", "text/csv")

with t2:
    if opened.empty:
        st.info("No open trades.")
    else:
        st.dataframe(opened[[c for c in COLS if c in opened.columns]]
                     .sort_values("Pick date", ascending=False),
                     hide_index=True, use_container_width=True, column_config=CFG)

with t3:
    if closed.empty:
        st.info("The scorecard fills in once picks start closing (hit T2, stop or time limit).")
    else:
        rows = []
        for cat in CATS:
            for lab, sub in [("✅ Proven", closed[closed["Validated"] == "✅ Proven"]),
                             ("Not proven", closed[closed["Validated"] != "✅ Proven"])]:
                rows.append({"Horizon": cat, "Group": lab, **stats(sub[sub["Horizon"] == cat])})
        st.markdown("**Closed trades by horizon – Proven vs not proven**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"Avg %": st.column_config.NumberColumn(format="%+.2f%%")})
        st.caption("Key question: do ✅ Proven picks beat the rest? If yes over 50+ trades, "
                   "trade only Proven picks.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**How picks ended**")
        st.dataframe((T["Status"].value_counts(normalize=True) * 100).round(1)
                     .rename("% of picks").to_frame(), use_container_width=True)
    with c2:
        st.markdown("**Entry rate by horizon**")
        decided = T[~T["Status"].astype(str).str.startswith(("⏳", "❔"))]
        if decided.empty:
            st.caption("Available after the next trading day.")
        else:
            er = decided.groupby("Horizon")["Status"].apply(
                lambda s_: round((~s_.astype(str).str.startswith("⛔")).mean() * 100, 1))
            st.dataframe(er.rename("% entered").to_frame(), use_container_width=True)
            st.caption("Low entry rate = most picks gap up next morning.")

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
