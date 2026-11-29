"""Shared stock universe + validation results for the Opportunities and
Horizon Validation pages, so both pages always analyse the same stocks."""
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from indices import INDEX_FILES, get_index
from watchlist_store import load_lists

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
MODES = ["Entire NSE market", "Nifty 500", "Selected indices", "My watchlists"]
RESULTS = Path(__file__).resolve().parent / "data" / "horizon_results.csv"


def norm(s):
    """'tcs' -> 'TCS.NS'; keeps .NS / .BO / ^index codes as they are."""
    s = str(s).strip().upper()
    if not s or s == "NAN":
        return None
    if s.startswith("^") or s.endswith((".NS", ".BO")):
        return s
    return s + ".NS"


def short(code):
    return str(code).replace(".NS", "").replace(".BO", "")


@st.cache_data(ttl=86400, show_spinner="Loading NSE stock list...")
def all_nse_symbols():
    try:
        r = requests.get("https://archives.nseindia.com/content/equities/EQUITY_L.csv",
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = df.columns.str.strip()
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
        return sorted(df["SYMBOL"].astype(str).str.strip().unique().tolist())
    except Exception:
        n = get_index("Nifty 500")              # fallback if NSE blocks the download
        return sorted(n["Symbol"].astype(str).str.strip().unique().tolist()) if not n.empty else []


def universe_picker():
    """Sidebar selector shared by both pages. The choice is remembered across pages."""
    st.sidebar.header("🌐 Universe")
    saved = st.session_state.get("univ_mode", "Nifty 500")
    mode = st.sidebar.radio("Stocks to analyse", MODES,
                            index=MODES.index(saved) if saved in MODES else 1)
    st.session_state["univ_mode"] = mode

    raw, label = [], mode
    if mode == "Entire NSE market":
        raw = all_nse_symbols()
    elif mode == "Nifty 500":
        d = get_index("Nifty 500")
        raw = d["Symbol"].tolist() if not d.empty else []
    elif mode == "Selected indices":
        opts = list(INDEX_FILES)
        prev = [p for p in st.session_state.get("univ_idx", ["Nifty Midcap 150"]) if p in opts]
        picks = st.sidebar.multiselect("Indices", opts, default=prev)
        st.session_state["univ_idx"] = picks
        for p in picks:
            d = get_index(p)
            if not d.empty:
                raw += d["Symbol"].tolist()
        label = ", ".join(picks) if picks else "No index selected"
    else:
        wl = load_lists()
        wl.update(st.session_state.get("watchlists", {}))
        opts = list(wl)
        prev = [p for p in st.session_state.get("univ_wl", opts[:1]) if p in opts]
        picks = st.sidebar.multiselect("Watchlists", opts, default=prev)
        st.session_state["univ_wl"] = picks
        for p in picks:
            raw += wl[p]
        label = ", ".join(picks) if picks else "No watchlist selected"

    symbols = tuple(dict.fromkeys(x for x in (norm(s) for s in raw) if x))
    st.sidebar.caption(f"**{len(symbols)}** unique stocks · same list on Opportunities "
                       "and Horizon Validation")
    return mode, label, symbols


# ---------- Validation results shared between the pages ----------
def save_validation(df, meta):
    st.session_state["hv_results"] = (df, meta)
    try:
        RESULTS.parent.mkdir(exist_ok=True)
        df.assign(**{"Run time": meta.get("time", ""),
                     "Universe": meta.get("universe", "")}).to_csv(RESULTS, index=False)
    except Exception:
        pass                                     # cloud disk may be read-only


def load_validation():
    if "hv_results" in st.session_state:
        return st.session_state["hv_results"]
    if RESULTS.exists():
        try:
            df = pd.read_csv(RESULTS, dtype={"Symbol": str})
            meta = ({"time": str(df["Run time"].iloc[0]), "universe": str(df["Universe"].iloc[0])}
                    if len(df) else {})
            return df, meta
        except Exception:
            pass
    return None, {}
