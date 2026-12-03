import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from watchlist_store import load_lists, save_lists, storage_mode

try:
    from streamlit_sortables import sort_items
    HAS_DRAG = True
except Exception:
    HAS_DRAG = False

try:
    from universe import load_validation
except Exception:
    load_validation = None

st.set_page_config(page_title="Watchlist", layout="wide")

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
NA = (None, None, None, None)
UP, DOWN = "#26a69a", "#ef5350"

st.markdown("""
<style>
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stHorizontalBlock"] {gap: 0.4rem;}
div[data-testid="stVerticalBlockBorderWrapper"] .stButton button {padding: 0.1rem 0.4rem; min-height: 1.9rem;}
div[data-testid="stVerticalBlockBorderWrapper"] p {margin-bottom: 0;}
</style>""", unsafe_allow_html=True)

# =====================================================================
# 1. DATA – groups, stock master list, prices
# =====================================================================
if "watchlists" not in st.session_state:
    st.session_state["watchlists"] = load_lists()
lists = st.session_state["watchlists"]


@st.cache_data(ttl=86400, show_spinner="Loading stock list...")
def load_master():
    frames = []
    try:
        r = requests.get("https://archives.nseindia.com/content/equities/EQUITY_L.csv",
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        n = pd.read_csv(io.StringIO(r.text))
        n.columns = n.columns.str.strip()
        sym = n["SYMBOL"].astype(str).str.strip()
        frames.append(pd.DataFrame({"Code": sym + ".NS", "Short": sym,
                                    "Company": n["NAME OF COMPANY"].astype(str), "Exch": "NSE"}))
    except Exception:
        pass
    if os.path.exists("data/bse_list.csv"):
        b = pd.read_csv("data/bse_list.csv", dtype=str)
        code = b["SCRIP_CD"].astype(str).str.strip()
        short = b["scrip_id"].fillna(code) if "scrip_id" in b.columns else code
        name = b["Scrip_Name"] if "Scrip_Name" in b.columns else short
        frames.append(pd.DataFrame({"Code": code + ".BO", "Short": short.str.strip(),
                                    "Company": name.astype(str), "Exch": "BSE"}))
    if not frames:
        return pd.DataFrame(columns=["Code", "Short", "Company", "Exch", "Label"])
    m = pd.concat(frames, ignore_index=True).drop_duplicates("Code")
    m["Label"] = m["Short"] + "  ·  " + m["Company"] + "  ·  " + m["Exch"]
    return m


master = load_master()
short_name = dict(zip(master["Code"], master["Short"]))
company = dict(zip(master["Code"], master["Company"]))


def nm(code):
    return short_name.get(code, code.replace(".NS", "").replace(".BO", ""))


def exch_of(code):
    return "BSE" if code.endswith(".BO") else ("INDEX" if code.startswith("^") else "NSE")


def fetch(cs):
    res = {}
    if not cs:
        return res
    d = yf.download(list(cs), period="5d", group_by="ticker", auto_adjust=False,
                    progress=False, threads=True)
    for c in cs:
        try:
            x = d[c] if isinstance(d.columns, pd.MultiIndex) else d
            cl = x["Close"].dropna()
            if len(cl) < 2:
                continue
            ltp, prev = float(cl.iloc[-1]), float(cl.iloc[-2])
            res[c] = (ltp, ltp - prev, (ltp / prev - 1) * 100)
        except Exception:
            pass
    return res


@st.cache_data(ttl=60, show_spinner=False)
def quotes(codes):
    """{code: (LTP, change, change %, Yahoo code actually used)} – BSE codes fall back to NSE."""
    got = fetch(tuple(codes))
    out = {c: got[c] + (c,) for c in codes if c in got}
    alt = {}
    for c in codes:
        if c in out or c.startswith("^"):
            continue
        name = str(short_name.get(c, c.split(".")[0])).strip().upper()
        alt[c] = [x for x in (name + ".BO", name + ".NS") if x != c]
    got2 = fetch(tuple(dict.fromkeys(x for v in alt.values() for x in v)))
    for c, options in alt.items():
        for o in options:
            if o in got2:
                out[c] = got2[o] + (o,)
                break
    return out


@st.cache_data(ttl=900, show_spinner=False)
def history(code):
    d = yf.download(code, period="5y", interval="1d", auto_adjust=False, progress=False,
                    multi_level_index=False)
    if d is None or d.empty:
        return pd.DataFrame()
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize(None) if idx.tz is not None else idx
    return d


# =====================================================================
# 2. INDEX STRIP
# =====================================================================
idx = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK"}
iq = quotes(tuple(idx.values()))
top = st.columns([1, 1, 1, 0.6])
for col, (name, code) in zip(top, idx.items()):
    ltp, chg, pct, _ = iq.get(code, NA)
    if ltp is None:
        col.metric(name, "—")
    else:
        col.metric(name, f"{ltp:,.2f}", f"{chg:+,.2f} ({pct:+.2f}%)")
if top[-1].button("🔄 Refresh", use_container_width=True):
    quotes.clear()
    history.clear()
    st.rerun()

left, right = st.columns([2, 3], gap="medium")

# =====================================================================
# 3. LEFT – watchlist
# =====================================================================
with left:
    names = list(lists.keys())
    cur = st.session_state.get("wl_group")
    if cur not in names:
        cur = names[0]

    g1, g2, g3, g4 = st.columns([4, 1, 1, 1])
    cur = g1.selectbox("Watchlist", names, index=names.index(cur),
                       format_func=lambda n: f"{n} ({len(lists[n])})",
                       label_visibility="collapsed")
    st.session_state["wl_group"] = cur

    with g2.popover("＋", help="New group"):
        new_name = st.text_input("New group name", key="new_grp")
        if st.button("Create", key="create_grp"):
            n = new_name.strip()
            if n and n not in lists:
                lists[n] = []
                save_lists(lists)
                st.session_state["wl_group"] = n
                st.rerun()
            else:
                st.error("Enter a new, unique name.")

    with g3.popover("✏️", help="Rename group"):
        st.caption(f"Renaming: **{cur}**")
        ren = st.text_input("New name", value=cur, key=f"ren_grp_{cur}")
        if st.button("Save name", key=f"save_ren_{cur}"):
            r = ren.strip()
            if not r or r == cur:
                st.warning("Type a new name first.")
            elif r in lists:
                st.error(f"'{r}' already exists.")
            else:
                st.session_state["watchlists"] = {(r if k == cur else k): v
                                                  for k, v in lists.items()}
                save_lists(st.session_state["watchlists"])
                st.session_state["wl_group"] = r
                st.rerun()

    with g4.popover("🗑️", help="Delete group"):
        st.write(f"Delete **{cur}**?")
        if st.button("Yes, delete", key=f"del_grp_{cur}", disabled=len(lists) == 1):
            del lists[cur]
            save_lists(lists)
            st.session_state["wl_group"] = None
            st.rerun()

    codes = lists[cur]

    # ---------- Search & add ----------
    s1, s2 = st.columns([5, 1])
    pick = s1.selectbox("Search", master["Label"].tolist(), index=None,
                        placeholder="🔍 Search eg: infy, tata steel, 500325",
                        label_visibility="collapsed")
    if s2.button("＋", type="primary", disabled=pick is None, use_container_width=True,
                 help="Add to this watchlist"):
        code = master.loc[master["Label"] == pick, "Code"].iloc[0]
        if code in codes:
            st.toast(f"{nm(code)} is already in {cur}")
        else:
            codes.append(code)
            save_lists(lists)
            st.session_state["wl_chart"] = code
            st.toast(f"Added {nm(code)}")
            st.rerun()

    h1, h2 = st.columns([3, 2])
    sort = h1.selectbox("Sort", ["My order", "% change ↓", "% change ↑", "Name A–Z"],
                        label_visibility="collapsed")
    reorder = h2.toggle("↕️ Reorder", key=f"reorder_{cur}")

    if not codes:
        st.info("This watchlist is empty – search above and click **＋**.")
    elif reorder:
        # ---------- Reorder mode ----------
        if HAS_DRAG:
            st.caption("Drag a stock to its new place – saved as soon as you drop it.")
            labels = [f"{i}. {nm(c)}" for i, c in enumerate(codes, 1)]
            back = dict(zip(labels, codes))
            new_labels = sort_items(labels, direction="vertical",
                                    key=f"drag_{cur}_{'|'.join(codes)}")
            if new_labels and new_labels != labels:
                lists[cur] = [back[x] for x in new_labels]
                save_lists(lists)
                st.rerun()
        else:
            chosen = st.session_state.get("wl_mv")
            if chosen not in codes:
                chosen = codes[-1]
            pos = codes.index(chosen)
            new_choice = st.selectbox("Stock to move", codes, index=pos,
                                      format_func=lambda c: f"{codes.index(c) + 1}. {nm(c)}",
                                      key=f"mvsel_{cur}_{'|'.join(codes)}")
            if new_choice != chosen:
                st.session_state["wl_mv"] = new_choice
                st.rerun()

            def move_to(p):
                lst = lists[cur]
                lst.remove(chosen)
                lst.insert(max(0, min(p, len(lst))), chosen)
                save_lists(lists)
                st.session_state["wl_mv"] = chosen
                st.rerun()

            b = st.columns(4)
            if b[0].button("⏫", use_container_width=True, disabled=pos == 0, help="Top"):
                move_to(0)
            if b[1].button("⬆", use_container_width=True, disabled=pos == 0, help="Up"):
                move_to(pos - 1)
            if b[2].button("⬇", use_container_width=True, disabled=pos == len(codes) - 1,
                           help="Down"):
                move_to(pos + 1)
            if b[3].button("⏬", use_container_width=True, disabled=pos == len(codes) - 1,
                           help="Bottom"):
                move_to(len(codes))
            st.dataframe(pd.DataFrame({"#": range(1, len(codes) + 1),
                                       "Symbol": [("👉 " if c == chosen else "") + nm(c)
                                                  for c in codes]}),
                         hide_index=True, use_container_width=True,
                         height=min(38 + 35 * len(codes), 520))
            st.caption("Install `streamlit-sortables` to drag instead.")
    else:
        # ---------- Watchlist rows ----------
        q = quotes(tuple(codes))
        rows = []
        for c in codes:
            ltp, chg, pct, src = q.get(c, NA)
            rows.append({"code": c, "ltp": ltp, "chg": chg, "pct": pct, "src": src or c})
        view = pd.DataFrame(rows)
        if sort == "% change ↓":
            view = view.sort_values("pct", ascending=False, na_position="last")
        elif sort == "% change ↑":
            view = view.sort_values("pct", ascending=True, na_position="last")
        elif sort == "Name A–Z":
            view = view.assign(n=view["code"].map(nm)).sort_values("n")

        sel = st.session_state.get("wl_chart")
        if sel not in codes:
            sel = codes[0]
            st.session_state["wl_chart"] = sel

        st.caption(f"**{cur}** · {len(codes)} stocks · click a name or 📈 for the chart")
        with st.container(height=560, border=True):
            for _, r in view.iterrows():
                c = r["code"]
                up = r["chg"] is not None and not pd.isna(r["chg"]) and r["chg"] >= 0
                colr = "green" if up else "red"
                has = r["ltp"] is not None and not pd.isna(r["ltp"])
                k1, k2, k3, k4, k5 = st.columns([3.2, 1.3, 1.4, 1.7, 0.8],
                                                vertical_alignment="center")
                label = ("▶ " if c == sel else "") + nm(c)
                if k1.button(label, key=f"nm_{cur}_{c}", type="tertiary",
                             help=f"{company.get(c, nm(c))} · {exch_of(c)}"):
                    st.session_state["wl_chart"] = c
                    st.rerun()
                if has:
                    k2.markdown(f":gray[{r['chg']:+,.2f}]")
                    k3.markdown(f":{colr}[{r['pct']:+.2f}%]")
                    k4.markdown(f":{colr}[**{'▲' if up else '▼'} {r['ltp']:,.2f}**]")
                else:
                    k3.markdown(":gray[—]")
                if k5.button("📈", key=f"ch_{cur}_{c}", help="Show chart"):
                    st.session_state["wl_chart"] = c
                    st.rerun()

    c1, c2 = st.columns(2)
    if c1.button(f"📊 Scan '{cur}'", use_container_width=True):
        st.session_state["scan_list"] = cur
        st.switch_page("pages/1_Scanner.py")
    with c2.popover("💾 Backup", use_container_width=True):
        st.download_button("⬇ Download (JSON)", json.dumps(lists, indent=2),
                           "watchlists.json", "application/json")
        up_file = st.file_uploader("⬆ Restore", type="json")
        if up_file is not None and st.button("Restore"):
            st.session_state["watchlists"] = json.load(up_file)
            save_lists(st.session_state["watchlists"])
            st.rerun()
    st.caption(f"💾 Saved to: **{storage_mode()}**")


# =====================================================================
# 4. RIGHT – chart of the selected stock
# =====================================================================
def indicators(d):
    d = d.copy()
    c = d["Close"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["SMA200"] = c.rolling(200).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["BB_Up"], d["BB_Low"] = mid + 2 * sd, mid - 2 * sd
    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + ag / al)
    d["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["Hist"] = d["MACD"] - d["Signal"]
    return d


with right:
    codes = lists.get(st.session_state.get("wl_group"), [])
    sel = st.session_state.get("wl_chart")
    if not codes or sel not in codes:
        st.info("Add a stock to the watchlist to see its chart here.")
        st.stop()

    q1 = quotes((sel,))
    src = q1.get(sel, NA)[3] or sel
    raw = history(src)
    if raw.empty:
        st.warning(f"No chart data from Yahoo for {nm(sel)}. Try adding its NSE version.")
        st.stop()

    t1, t2, t3 = st.columns([2.2, 2, 2.4])
    rng = t1.radio("Range", ["1M", "3M", "6M", "1Y", "2Y", "5Y"], index=3, horizontal=True,
                   label_visibility="collapsed")
    tf = t2.radio("Candles", ["Daily", "Weekly"], horizontal=True,
                  label_visibility="collapsed")
    ind = t3.multiselect("Indicators", ["EMA 20", "EMA 50", "SMA 200", "Bollinger",
                                        "Volume", "MACD", "RSI"],
                         default=["EMA 20", "EMA 50", "Volume", "MACD"],
                         label_visibility="collapsed", placeholder="Indicators")

    d = raw
    if tf == "Weekly":
        d = raw.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                       "Close": "last", "Volume": "sum"}).dropna()
    d = indicators(d)
    days = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "5Y": 1830}[rng]
    v = d[d.index >= d.index[-1] - pd.Timedelta(days=days)]

    last, prev = d.iloc[-1], d.iloc[-2]
    chg = float(last["Close"] - prev["Close"])
    pct = chg / float(prev["Close"]) * 100
    clr = UP if chg >= 0 else DOWN
    st.markdown(
        f"<div style='font-size:1.25rem;font-weight:700'>{nm(sel)} "
        f"<span style='font-size:0.85rem;color:#6b7280;font-weight:400'>"
        f"{company.get(sel, '')} · {exch_of(sel)} · {tf}</span></div>"
        f"<div style='font-size:0.9rem'>"
        f"O <b>{last['Open']:,.2f}</b> &nbsp; H <b>{last['High']:,.2f}</b> &nbsp; "
        f"L <b>{last['Low']:,.2f}</b> &nbsp; C <b style='color:{clr}'>{last['Close']:,.2f}</b>"
        f" &nbsp; <span style='color:{clr}'>{chg:+,.2f} ({pct:+.2f}%)</span></div>",
        unsafe_allow_html=True)

    extra = [x for x in ["Volume", "MACD", "RSI"] if x in ind]
    heights = [0.62] + [0.38 / len(extra)] * len(extra) if extra else [1.0]
    fig = make_subplots(rows=1 + len(extra), cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, row_heights=heights)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"],
                                 close=v["Close"], name=nm(sel),
                                 increasing_line_color=UP, increasing_fillcolor=UP,
                                 decreasing_line_color=DOWN, decreasing_fillcolor=DOWN),
                  row=1, col=1)
    for key, col_, color in [("EMA 20", "EMA20", "#f59e0b"), ("EMA 50", "EMA50", "#3b82f6"),
                             ("SMA 200", "SMA200", "#111827")]:
        if key in ind:
            fig.add_trace(go.Scatter(x=v.index, y=v[col_], name=key,
                                     line=dict(color=color, width=1.3)), row=1, col=1)
    if "Bollinger" in ind:
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_Up"], name="BB upper",
                                 line=dict(color="#9ca3af", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_Low"], name="BB lower",
                                 line=dict(color="#9ca3af", width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(156,163,175,0.08)"),
                      row=1, col=1)

    r = 2
    for x in extra:
        if x == "Volume":
            vc = [UP if c_ >= o_ else DOWN for o_, c_ in zip(v["Open"], v["Close"])]
            fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=vc, opacity=0.6,
                                 name="Volume", showlegend=False), row=r, col=1)
            fig.update_yaxes(title_text="Vol", row=r, col=1)
        elif x == "MACD":
            hc = [UP if h_ >= 0 else DOWN for h_ in v["Hist"]]
            fig.add_trace(go.Bar(x=v.index, y=v["Hist"], marker_color=hc, opacity=0.6,
                                 showlegend=False, name="Hist"), row=r, col=1)
            fig.add_trace(go.Scatter(x=v.index, y=v["MACD"], name="MACD",
                                     line=dict(color="#3b82f6", width=1.2)), row=r, col=1)
            fig.add_trace(go.Scatter(x=v.index, y=v["Signal"], name="Signal",
                                     line=dict(color="#f97316", width=1.2)), row=r, col=1)
            fig.update_yaxes(title_text="MACD", row=r, col=1)
        elif x == "RSI":
            fig.add_trace(go.Scatter(x=v.index, y=v["RSI"], name="RSI",
                                     line=dict(color="#8b5cf6", width=1.2)), row=r, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color=DOWN, row=r, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color=UP, row=r, col=1)
            fig.update_yaxes(title_text="RSI", range=[0, 100], row=r, col=1)
        r += 1

    fig.add_hline(y=float(last["Close"]), line_dash="dot", line_color=clr, row=1, col=1)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_rangeslider_visible=False, hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0), plot_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", side="right")
    if tf == "Daily":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # ---------- Key parameters ----------
    yr = d[d.index >= d.index[-1] - pd.Timedelta(days=366)]
    close = float(last["Close"])
    hi52, lo52 = float(yr["High"].max()), float(yr["Low"].min())
    rsi = float(last["RSI"])
    e20, e50 = float(last["EMA20"]), float(last["EMA50"])
    trend = ("🟢 Up" if close > e20 > e50 else "🔴 Down" if close < e20 < e50 else "🟡 Sideways")
    macd_v = "🟢 Bullish" if last["MACD"] > last["Signal"] else "🔴 Bearish"
    vol_ratio = float(raw["Volume"].iloc[-1]) / max(float(raw["Volume"].tail(21).iloc[:-1].mean()), 1)

    m = st.columns(6)
    m[0].metric("52W high", f"{hi52:,.2f}", f"{(close / hi52 - 1) * 100:.1f}%")
    m[1].metric("52W low", f"{lo52:,.2f}", f"{(close / lo52 - 1) * 100:+.1f}%")
    m[2].metric("RSI (14)", f"{rsi:.0f}",
                "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral",
                delta_color="off")
    m[3].metric("Trend", trend)
    m[4].metric("MACD", macd_v)
    m[5].metric("Volume × avg", f"{vol_ratio:.1f}×")

    if load_validation:
        try:
            vdf, vmeta = load_validation()
            if vdf is not None and not vdf.empty:
                rows_v = vdf[vdf["Symbol"].astype(str) == nm(sel)]
                if not rows_v.empty:
                    txt = " · ".join(f"{a}: {b}" for a, b in
                                     zip(rows_v["Category"], rows_v["Stock verdict"]))
                    st.caption(f"🧪 Validation ({vmeta.get('time', '')}): {txt}")
        except Exception:
            pass

    a1, a2, a3, a4 = st.columns(4)
    if a1.button("📈 Full analysis", use_container_width=True):
        st.session_state["selected_symbol"] = sel
        st.switch_page("analyzer.py")
    if a2.button("🏦 Fundamentals", use_container_width=True):
        st.session_state["selected_symbol"] = sel
        st.switch_page("pages/3_Fundamentals.py")
    others = [n for n in lists if n != st.session_state.get("wl_group")]
    with a3.popover("📋 Copy to", use_container_width=True, disabled=not others):
        tgt = st.selectbox("Group", others or ["—"], key="copy_tgt")
        if st.button("Copy", key="copy_btn") and others:
            if sel not in lists[tgt]:
                lists[tgt].append(sel)
                save_lists(lists)
            st.toast(f"Copied {nm(sel)} to {tgt}")
    if a4.button("🗑️ Remove", use_container_width=True):
        g = st.session_state.get("wl_group")
        lists[g] = [c for c in lists[g] if c != sel]
        save_lists(lists)
        st.session_state["wl_chart"] = None
        st.rerun()
    st.caption("Yahoo prices – may be delayed. Educational tool, not advice.")
