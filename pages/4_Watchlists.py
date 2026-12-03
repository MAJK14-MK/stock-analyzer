import io
import json
import os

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

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
NA = (None, None, None, None)
UP, DOWN, GREY = "#16a34a", "#dc2626", "#6b7280"
C_UP, C_DOWN = "#26a69a", "#ef5350"

# =====================================================================
# 1. DATA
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
label_to_code = dict(zip(master["Label"], master["Code"]))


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
# 2. COMPACT INDEX STRIP
# =====================================================================
idx = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK"}
iq = quotes(tuple(idx.values()))
parts = []
for name, code in idx.items():
    ltp, chg, pct, _ = iq.get(code, NA)
    if ltp is None:
        parts.append(f"<span><b>{name}</b> —</span>")
    else:
        c = UP if chg >= 0 else DOWN
        arrow = "▲" if chg >= 0 else "▼"
        parts.append(f"<span><b>{name}</b>&nbsp; {ltp:,.2f} "
                     f"<span style='color:{c}'>{arrow} {chg:+,.2f} ({pct:+.2f}%)</span></span>")
bar, ref = st.columns([12, 1], vertical_alignment="center")
bar.markdown("<div style='display:flex;gap:2.2rem;font-size:0.86rem;padding:0.35rem 0.8rem;"
             "background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px'>"
             + "".join(parts) + "</div>", unsafe_allow_html=True)
if ref.button("🔄", help="Refresh prices", use_container_width=True):
    quotes.clear()
    history.clear()
    st.rerun()

left, right = st.columns([1.3, 2.3], gap="small")

# =====================================================================
# 3. LEFT – WATCHLIST
# =====================================================================
with left:
    names = list(lists.keys())
    cur = st.session_state.get("wl_group")
    if cur not in names:
        cur = names[0]

    g1, g2 = st.columns([4, 1.3], vertical_alignment="center")
    cur = g1.selectbox("Watchlist", names, index=names.index(cur),
                       format_func=lambda n: f"{n}  ({len(lists[n])})",
                       label_visibility="collapsed")
    st.session_state["wl_group"] = cur

    with g2.popover("⚙", help="New / rename / delete / backup", use_container_width=True):
        tab_n, tab_r, tab_d, tab_b = st.tabs(["New", "Rename", "Delete", "Backup"])
        with tab_n:
            new_name = st.text_input("Group name", key="new_grp")
            if st.button("Create", key="create_grp"):
                n = new_name.strip()
                if n and n not in lists:
                    lists[n] = []
                    save_lists(lists)
                    st.session_state["wl_group"] = n
                    st.rerun()
                else:
                    st.error("Enter a new, unique name.")
        with tab_r:
            ren = st.text_input(f"Rename '{cur}' to", value=cur, key=f"ren_{cur}")
            if st.button("Save", key=f"ren_btn_{cur}"):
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
        with tab_d:
            st.write(f"Delete **{cur}**?")
            if st.button("Yes, delete", key=f"del_{cur}", disabled=len(lists) == 1):
                del lists[cur]
                save_lists(lists)
                st.session_state["wl_group"] = None
                st.rerun()
        with tab_b:
            st.download_button("⬇ Download", json.dumps(lists, indent=2),
                               "watchlists.json", "application/json")
            up_file = st.file_uploader("Restore", type="json")
            if up_file is not None and st.button("Restore"):
                st.session_state["watchlists"] = json.load(up_file)
                save_lists(st.session_state["watchlists"])
                st.rerun()
            st.caption(f"Saved to: {storage_mode()}")

    codes = lists[cur]

    # ---------- Search: picking a stock adds it straight away ----------
    def _add_stock():
        lab = st.session_state.get("wl_search")
        if not lab:
            return
        code = label_to_code.get(lab)
        grp = st.session_state["watchlists"][st.session_state["wl_group"]]
        if code and code not in grp:
            grp.append(code)
            save_lists(st.session_state["watchlists"])
            st.session_state["wl_chart"] = code
            st.toast(f"Added {nm(code)}")
        st.session_state["wl_search"] = None

    st.selectbox("Search", master["Label"].tolist(), index=None, key="wl_search",
                 on_change=_add_stock, placeholder="🔍 Search & add: infy, tata steel, 500325",
                 label_visibility="collapsed")

    s1, s2 = st.columns([3, 2], vertical_alignment="center")
    sort = s1.selectbox("Sort", ["My order", "% change ↓", "% change ↑", "Name A–Z"],
                        label_visibility="collapsed")
    reorder = s2.toggle("Reorder", key=f"reorder_{cur}")

    if not codes:
        st.info("Empty – search above to add stocks.")
    elif reorder:
        if HAS_DRAG:
            st.caption("Drag to reorder – saved when you drop.")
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
            new_choice = st.selectbox("Stock", codes, index=pos, label_visibility="collapsed",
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
            if b[0].button("⏫", use_container_width=True, disabled=pos == 0):
                move_to(0)
            if b[1].button("⬆", use_container_width=True, disabled=pos == 0):
                move_to(pos - 1)
            if b[2].button("⬇", use_container_width=True, disabled=pos == len(codes) - 1):
                move_to(pos + 1)
            if b[3].button("⏬", use_container_width=True, disabled=pos == len(codes) - 1):
                move_to(len(codes))
            st.dataframe(pd.DataFrame({"#": range(1, len(codes) + 1),
                                       "Symbol": [("👉 " if c == chosen else "") + nm(c)
                                                  for c in codes]}),
                         hide_index=True, use_container_width=True,
                         height=min(38 + 35 * len(codes), 480))
    else:
        # ---------- Compact watchlist table (click a row = show chart) ----------
        q = quotes(tuple(codes))
        rows = []
        for c in codes:
            ltp, chg, pct, src = q.get(c, NA)
            rows.append({"Code": c,
                         "Symbol": nm(c) + (" ·B" if c.endswith(".BO") else ""),
                         "Chg": float("nan") if chg is None else chg,
                         "Chg %": float("nan") if pct is None else pct,
                         "LTP": float("nan") if ltp is None else ltp})
        view = pd.DataFrame(rows)
        if sort == "% change ↓":
            view = view.sort_values("Chg %", ascending=False, na_position="last")
        elif sort == "% change ↑":
            view = view.sort_values("Chg %", ascending=True, na_position="last")
        elif sort == "Name A–Z":
            view = view.sort_values("Symbol")
        view = view.reset_index(drop=True)

        sel = st.session_state.get("wl_chart")
        if sel not in codes:
            sel = codes[0]
            st.session_state["wl_chart"] = sel

        def style_row(r):
            if pd.isna(r["Chg"]):
                return [f"color:{GREY}"] * len(r)
            c = UP if r["Chg"] >= 0 else DOWN
            bold = "font-weight:600;" if r.name == view.index[view["Code"] == sel][0] else ""
            return [f"color:{c};{bold}" if k != "Chg" else f"color:{GREY}" for k in r.index]

        shown = view.drop(columns="Code")
        styled = (shown.style.apply(style_row, axis=1)
                  .format({"Chg": "{:+,.2f}", "Chg %": "{:+.2f}%", "LTP": "{:,.2f}"},
                          na_rep="—"))
        ev = st.dataframe(
            styled, hide_index=True, use_container_width=True,
            height=min(38 + 35 * len(view), 560),
            on_select="rerun", selection_mode="single-row", key=f"wl_tbl_{cur}_{sort}",
            column_config={"Symbol": st.column_config.TextColumn("Symbol", width=105),
                           "Chg": st.column_config.Column("Chg", width=62),
                           "Chg %": st.column_config.Column("%", width=62),
                           "LTP": st.column_config.Column("LTP", width=78)})
        if ev.selection.rows:
            picked = view.loc[ev.selection.rows[0], "Code"]
            if picked != sel:
                st.session_state["wl_chart"] = picked
                st.rerun()
        st.caption(f"{len(codes)} stocks · click a row to see its chart")

# =====================================================================
# 4. RIGHT – CHART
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


def chip(label, value, color="#111827"):
    return (f"<span style='background:#f8fafc;border:1px solid #e5e7eb;border-radius:6px;"
            f"padding:2px 8px;margin-right:6px;font-size:0.8rem;white-space:nowrap'>"
            f"<span style='color:{GREY}'>{label}</span> "
            f"<b style='color:{color}'>{value}</b></span>")


with right:
    codes = lists.get(st.session_state.get("wl_group"), [])
    sel = st.session_state.get("wl_chart")
    if not codes or sel not in codes:
        st.info("Add a stock to the watchlist to see its chart here.")
        st.stop()

    src = quotes((sel,)).get(sel, NA)[3] or sel
    raw = history(src)
    if raw.empty:
        st.warning(f"No chart data from Yahoo for {nm(sel)}. Try its NSE version.")
        st.stop()

    # ---------- Toolbar ----------
    t1, t2, t3 = st.columns([2.3, 1.2, 3.2], vertical_alignment="center")
    rng = t1.segmented_control("Range", ["1M", "3M", "6M", "1Y", "2Y", "5Y"], default="1Y",
                               label_visibility="collapsed", key="wl_rng") or "1Y"
    tf = t2.segmented_control("TF", ["D", "W"], default="D", label_visibility="collapsed",
                              key="wl_tf",
                              format_func=lambda x: "Daily" if x == "D" else "Weekly") or "D"
    ind = t3.pills("Indicators", ["EMA20", "EMA50", "SMA200", "BB", "Vol", "MACD", "RSI"],
                   selection_mode="multi", default=["EMA20", "EMA50", "Vol", "MACD"],
                   label_visibility="collapsed", key="wl_ind") or []

    d = raw
    if tf == "W":
        d = raw.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                       "Close": "last", "Volume": "sum"}).dropna()
    d = indicators(d)
    days = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "5Y": 1830}[rng]
    v = d[d.index >= d.index[-1] - pd.Timedelta(days=days)]

    last, prev = d.iloc[-1], d.iloc[-2]
    chg = float(last["Close"] - prev["Close"])
    pct = chg / float(prev["Close"]) * 100
    clr = C_UP if chg >= 0 else C_DOWN
    st.markdown(
        f"<div style='display:flex;align-items:baseline;gap:0.8rem;flex-wrap:wrap'>"
        f"<span style='font-size:1.05rem;font-weight:700'>{nm(sel)}</span>"
        f"<span style='font-size:0.78rem;color:{GREY}'>{company.get(sel, '')} · {exch_of(sel)}"
        f" · {'Daily' if tf == 'D' else 'Weekly'}</span>"
        f"<span style='font-size:0.82rem'>O <b>{last['Open']:,.2f}</b> H <b>{last['High']:,.2f}"
        f"</b> L <b>{last['Low']:,.2f}</b> C <b style='color:{clr}'>{last['Close']:,.2f}</b>"
        f" <span style='color:{clr}'>{chg:+,.2f} ({pct:+.2f}%)</span></span></div>",
        unsafe_allow_html=True)

    # ---------- Chart ----------
    extra = [x for x in ["Vol", "MACD", "RSI"] if x in ind]
    heights = [0.64] + [0.36 / len(extra)] * len(extra) if extra else [1.0]
    fig = make_subplots(rows=1 + len(extra), cols=1, shared_xaxes=True,
                        vertical_spacing=0.02, row_heights=heights)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"],
                                 close=v["Close"], name=nm(sel), showlegend=False,
                                 increasing_line_color=C_UP, increasing_fillcolor=C_UP,
                                 decreasing_line_color=C_DOWN, decreasing_fillcolor=C_DOWN),
                  row=1, col=1)
    for key, col_, color in [("EMA20", "EMA20", "#f59e0b"), ("EMA50", "EMA50", "#3b82f6"),
                             ("SMA200", "SMA200", "#111827")]:
        if key in ind:
            fig.add_trace(go.Scatter(x=v.index, y=v[col_], name=key,
                                     line=dict(color=color, width=1.2)), row=1, col=1)
    if "BB" in ind:
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_Up"], name="BB",
                                 line=dict(color="#9ca3af", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=v.index, y=v["BB_Low"], showlegend=False,
                                 line=dict(color="#9ca3af", width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(156,163,175,0.08)"),
                      row=1, col=1)
    r = 2
    for x in extra:
        if x == "Vol":
            vc = [C_UP if c_ >= o_ else C_DOWN for o_, c_ in zip(v["Open"], v["Close"])]
            fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=vc, opacity=0.55,
                                 showlegend=False, name="Volume"), row=r, col=1)
        elif x == "MACD":
            hc = [C_UP if h_ >= 0 else C_DOWN for h_ in v["Hist"]]
            fig.add_trace(go.Bar(x=v.index, y=v["Hist"], marker_color=hc, opacity=0.55,
                                 showlegend=False, name="Hist"), row=r, col=1)
            fig.add_trace(go.Scatter(x=v.index, y=v["MACD"], showlegend=False, name="MACD",
                                     line=dict(color="#3b82f6", width=1.1)), row=r, col=1)
            fig.add_trace(go.Scatter(x=v.index, y=v["Signal"], showlegend=False, name="Signal",
                                     line=dict(color="#f97316", width=1.1)), row=r, col=1)
        elif x == "RSI":
            fig.add_trace(go.Scatter(x=v.index, y=v["RSI"], showlegend=False, name="RSI",
                                     line=dict(color="#8b5cf6", width=1.1)), row=r, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color=C_DOWN, line_width=1, row=r, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color=C_UP, line_width=1, row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)
        fig.add_annotation(text={"Vol": "Volume", "MACD": "MACD 12 26 9", "RSI": "RSI 14"}[x],
                           xref="paper", yref=f"y{r} domain", x=0.005, y=0.98,
                           showarrow=False, font=dict(size=10, color=GREY),
                           xanchor="left", yanchor="top")
        r += 1

    fig.add_hline(y=float(last["Close"]), line_dash="dot", line_color=clr, line_width=1,
                  row=1, col=1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=4, b=0),
                      xaxis_rangeslider_visible=False, hovermode="x unified",
                      legend=dict(orientation="h", y=1.0, x=0.01, yanchor="top",
                                  font=dict(size=10), bgcolor="rgba(255,255,255,0.6)"),
                      plot_bgcolor="white", font=dict(size=10))
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", side="right")
    if tf == "D":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    # ---------- Key parameters as compact chips ----------
    yr = d[d.index >= d.index[-1] - pd.Timedelta(days=366)]
    close = float(last["Close"])
    hi52, lo52 = float(yr["High"].max()), float(yr["Low"].min())
    rsi = float(last["RSI"])
    e20, e50 = float(last["EMA20"]), float(last["EMA50"])
    if close > e20 > e50:
        trend, tc = "Up", UP
    elif close < e20 < e50:
        trend, tc = "Down", DOWN
    else:
        trend, tc = "Sideways", "#ca8a04"
    bull = last["MACD"] > last["Signal"]
    vol_ratio = float(raw["Volume"].iloc[-1]) / max(float(raw["Volume"].tail(21).iloc[:-1].mean()), 1)
    chips = (chip("52W H", f"{hi52:,.2f} ({(close / hi52 - 1) * 100:.1f}%)")
             + chip("52W L", f"{lo52:,.2f} ({(close / lo52 - 1) * 100:+.1f}%)")
             + chip("RSI", f"{rsi:.0f}", DOWN if rsi > 70 else UP if rsi < 30 else "#111827")
             + chip("Trend", trend, tc)
             + chip("MACD", "Bullish" if bull else "Bearish", UP if bull else DOWN)
             + chip("Vol×avg", f"{vol_ratio:.1f}×", UP if vol_ratio >= 1.5 else "#111827"))
    if load_validation:
        try:
            vdf, _ = load_validation()
            if vdf is not None and not vdf.empty:
                rv = vdf[vdf["Symbol"].astype(str) == nm(sel)]
                for a, b in zip(rv["Category"], rv["Stock verdict"]):
                    if str(b).startswith("✅"):
                        chips += chip(a, "Proven", UP)
        except Exception:
            pass
    st.markdown(f"<div style='line-height:2'>{chips}</div>", unsafe_allow_html=True)

    # ---------- Actions ----------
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
