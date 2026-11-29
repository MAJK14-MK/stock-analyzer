"""Shared stock universe + permanently stored validation results.

Used by Opportunities, Horizon Validation and Validation History so all pages
analyse the same stocks and read the same saved verdicts."""
import base64
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from indices import INDEX_FILES, get_index
from watchlist_store import load_lists

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
MODES = ["Entire NSE market", "Nifty 500", "Selected indices", "My watchlists"]
ROOT = Path(__file__).resolve().parent
LATEST = ROOT / "data" / "horizon_results.csv"
HIST_DIR = ROOT / "data" / "validation_history"
GH_LATEST = "data/horizon_results.csv"
GH_HIST = "data/validation_history"
STALE_DAYS = 90


# =====================================================================
# Universe
# =====================================================================
def norm(s):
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
        n = get_index("Nifty 500")
        return sorted(n["Symbol"].astype(str).str.strip().unique().tolist()) if not n.empty else []


def universe_picker():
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
    st.sidebar.caption(f"**{len(symbols)}** unique stocks · same list on all analysis pages")
    validation_status_sidebar()
    return mode, label, symbols


# =====================================================================
# GitHub file helpers (same token/branch as the watchlists)
# =====================================================================
def _gh():
    try:
        s = st.secrets
        return s["GITHUB_TOKEN"], s["GITHUB_REPO"], s.get("GITHUB_BRANCH", "watchlists-data")
    except Exception:
        return None


def _hdr(token):
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}


def _gh_put(path, text, message):
    cfg = _gh()
    if not cfg:
        return False
    token, repo, branch = cfg
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    try:
        cur = requests.get(url, params={"ref": branch}, headers=_hdr(token), timeout=15)
        body = {"message": message, "branch": branch,
                "content": base64.b64encode(text.encode("utf-8")).decode()}
        if cur.status_code == 200:
            body["sha"] = cur.json().get("sha")
        r = requests.put(url, json=body, headers=_hdr(token), timeout=30)
        return r.status_code in (200, 201)
    except Exception:
        return False


def _gh_get(path):
    cfg = _gh()
    if not cfg:
        return None
    token, repo, branch = cfg
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    try:
        r = requests.get(url, params={"ref": branch}, headers=_hdr(token), timeout=20)
        if r.status_code != 200:
            return None
        j = r.json()
        if j.get("content"):
            return base64.b64decode(j["content"]).decode("utf-8")
        if j.get("download_url"):                       # large files
            return requests.get(j["download_url"], headers=_hdr(token), timeout=30).text
    except Exception:
        pass
    return None


def _gh_list(folder):
    cfg = _gh()
    if not cfg:
        return []
    token, repo, branch = cfg
    url = f"https://api.github.com/repos/{repo}/contents/{folder}"
    try:
        r = requests.get(url, params={"ref": branch}, headers=_hdr(token), timeout=15)
        if r.status_code == 200:
            return [x["name"] for x in r.json() if x["name"].endswith(".csv")]
    except Exception:
        pass
    return []


# =====================================================================
# Save / load validation results
# =====================================================================
def save_validation(df, meta):
    """Saves latest + dated history copy, locally and on GitHub."""
    df = df.copy()
    df["Run time"] = meta.get("time", "")
    df["Universe"] = meta.get("universe", "")
    st.session_state["hv_results"] = (df, meta)
    key = ("hv_saved", meta.get("time"))
    if st.session_state.get(key):                       # save once per run, not every rerun
        return
    text = df.to_csv(index=False)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    hist_name = f"horizon_{stamp}.csv"
    try:
        LATEST.parent.mkdir(exist_ok=True)
        HIST_DIR.mkdir(parents=True, exist_ok=True)
        LATEST.write_text(text, encoding="utf-8")
        (HIST_DIR / hist_name).write_text(text, encoding="utf-8")
    except Exception:
        pass
    ok1 = _gh_put(GH_LATEST, text, f"Validation results {stamp}")
    ok2 = _gh_put(f"{GH_HIST}/{hist_name}", text, f"Validation history {stamp}")
    st.session_state[key] = True
    load_validation.clear()
    list_history.clear()
    if _gh():
        if ok1 and ok2:
            st.toast("💾 Validation results saved to GitHub")
        else:
            st.warning("Results saved locally, but saving to GitHub failed.")


def _meta(df):
    if df is None or df.empty or "Run time" not in df.columns:
        return {}
    return {"time": str(df["Run time"].iloc[0]), "universe": str(df["Universe"].iloc[0])}


@st.cache_data(ttl=600, show_spinner=False)
def _load_latest_cached():
    text = _gh_get(GH_LATEST)
    if text:
        try:
            return pd.read_csv(io.StringIO(text), dtype={"Symbol": str})
        except Exception:
            pass
    if LATEST.exists():
        try:
            return pd.read_csv(LATEST, dtype={"Symbol": str})
        except Exception:
            pass
    return None


def load_validation():
    if "hv_results" in st.session_state:
        return st.session_state["hv_results"]
    df = _load_latest_cached()
    return df, _meta(df)


load_validation.clear = _load_latest_cached.clear


@st.cache_data(ttl=600, show_spinner=False)
def list_history():
    names = set(_gh_list(GH_HIST))
    if HIST_DIR.exists():
        names |= {p.name for p in HIST_DIR.glob("horizon_*.csv")}
    return sorted(names, reverse=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_history(name):
    p = HIST_DIR / name
    if p.exists():
        return pd.read_csv(p, dtype={"Symbol": str})
    text = _gh_get(f"{GH_HIST}/{name}")
    return pd.read_csv(io.StringIO(text), dtype={"Symbol": str}) if text else None


def validation_age_days():
    _, meta = load_validation()
    try:
        t = datetime.strptime(meta["time"], "%d-%b-%Y %H:%M")
        return (datetime.now() - t).days, meta
    except Exception:
        return None, meta


def validation_status_sidebar():
    age, meta = validation_age_days()
    st.sidebar.header("🧪 Validation status")
    if age is None:
        st.sidebar.caption("No saved validation yet – run Horizon Validation once.")
    elif age > STALE_DAYS:
        st.sidebar.warning(f"Last run {age} days ago ({meta.get('universe')}). "
                           "Re-run Horizon Validation – it is due.")
    else:
        st.sidebar.caption(f"✅ Last run {age} days ago on {meta.get('universe')} · "
                           f"next due in {STALE_DAYS - age} days")
