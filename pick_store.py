"""Stores each day's Opportunities picks permanently (local + GitHub)."""
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from universe import gh_enabled, gh_get, gh_list, gh_put

ROOT = Path(__file__).resolve().parent
PICK_DIR = ROOT / "data" / "picks"
GH_PICKS = "data/picks"
KEEP = ["Pick date", "Horizon", "Symbol", "Code", "Validated", "Strength", "Close ₹",
        "Entry range ₹", "Stop ₹", "T1 ₹", "T2 ₹", "Risk %", "Hold", "Universe"]


def save_picks(df, universe_label):
    """One file per day: data/picks/picks_YYYY-MM-DD.csv (re-running the same day overwrites it)."""
    if df is None or df.empty:
        return False, "No picks to save."
    day = datetime.now().strftime("%Y-%m-%d")
    d = df.copy()
    d["Pick date"] = day
    d["Universe"] = universe_label
    d = d[[c for c in KEEP if c in d.columns]]
    text = d.to_csv(index=False)
    name = f"picks_{day}.csv"
    try:
        PICK_DIR.mkdir(parents=True, exist_ok=True)
        (PICK_DIR / name).write_text(text, encoding="utf-8")
    except Exception:
        pass
    ok = gh_put(f"{GH_PICKS}/{name}", text, f"Picks {day}") if gh_enabled() else True
    list_pick_files.clear()
    load_all_picks.clear()
    if gh_enabled() and not ok:
        return False, "Saved locally, but saving to GitHub failed."
    return True, f"Saved {len(d)} picks for {day}."


@st.cache_data(ttl=600, show_spinner=False)
def list_pick_files():
    names = set(gh_list(GH_PICKS))
    if PICK_DIR.exists():
        names |= {p.name for p in PICK_DIR.glob("picks_*.csv")}
    return sorted(names)


@st.cache_data(ttl=600, show_spinner="Loading saved picks...")
def load_all_picks():
    frames = []
    for name in list_pick_files():
        p = PICK_DIR / name
        try:
            if p.exists():
                frames.append(pd.read_csv(p, dtype={"Symbol": str}))
            else:
                text = gh_get(f"{GH_PICKS}/{name}")
                if text:
                    frames.append(pd.read_csv(io.StringIO(text), dtype={"Symbol": str}))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=KEEP)
    return pd.concat(frames, ignore_index=True)
