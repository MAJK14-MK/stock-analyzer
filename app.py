"""App entry point – builds the top menu bar and runs the selected page.

The old Analyzer code now lives in analyzer.py (renamed from app.py)."""
import streamlit as st

st.set_page_config(page_title="Stock Analyzer", page_icon="📈", layout="wide")

pages = {
    "Trade": [
        st.Page("pages/4_Watchlists.py", title="Watchlist", icon="⭐", default=True),
        st.Page("pages/6_Opportunities.py", title="Opportunities", icon="🎯"),
        st.Page("analyzer.py", title="Analyzer", icon="📈"),
        st.Page("pages/1_Scanner.py", title="Scanner", icon="🔎"),
    ],
    "Research": [
        st.Page("pages/3_Fundamentals.py", title="Fundamentals", icon="🏦"),
        st.Page("pages/2_Symbol_Finder.py", title="Symbol Finder", icon="🔤"),
    ],
    "Validate & Track": [
        st.Page("pages/7_Horizon_Validation.py", title="Horizon Validation", icon="🧪"),
        st.Page("pages/8_Validation_History.py", title="Validation History", icon="🗂️"),
        st.Page("pages/9_Pick_Tracker.py", title="Pick Tracker", icon="📒"),
        st.Page("pages/5_Signal_Validation.py", title="Signal Validation", icon="🔬"),
    ],
}

try:
    nav = st.navigation(pages, position="top")      # menu bar across the top
except TypeError:
    nav = st.navigation(pages)                       # older Streamlit: sidebar menu
nav.run()
