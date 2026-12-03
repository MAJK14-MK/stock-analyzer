"""App entry point – top menu bar + compact look for every page.
The Analyzer code lives in analyzer.py."""
import streamlit as st

st.set_page_config(page_title="Stock Analyzer", page_icon="📈", layout="wide")

# ---------- Compact, consistent look for all pages ----------
st.markdown("""
<style>
/* less empty space at the top and sides */
.block-container {padding-top: 3.6rem !important; padding-bottom: 1rem !important;
                  padding-left: 1.6rem !important; padding-right: 1.6rem !important;
                  max-width: 100% !important;}
/* smaller base font */
html, body, [data-testid="stAppViewContainer"] {font-size: 14px;}
h1 {font-size: 1.5rem !important;} h2 {font-size: 1.3rem !important;}
h3 {font-size: 1.1rem !important;} h4 {font-size: 1rem !important;}
/* tighter spacing between elements */
[data-testid="stVerticalBlock"] {gap: 0.55rem;}
/* compact metrics */
[data-testid="stMetricValue"] {font-size: 1.25rem !important;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem !important;}
[data-testid="stMetricDelta"] {font-size: 0.75rem !important;}
/* compact buttons and inputs */
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button {
    min-height: 2rem; padding: 0.15rem 0.7rem; font-size: 0.85rem;}
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
    min-height: 2rem; font-size: 0.85rem;}
.stCaption, [data-testid="stCaptionContainer"] {font-size: 0.78rem;}
</style>
""", unsafe_allow_html=True)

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
    nav = st.navigation(pages, position="top")
except TypeError:
    nav = st.navigation(pages)
nav.run()
