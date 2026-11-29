import pandas as pd
import streamlit as st
from universe import load_validation, list_history, load_history, validation_age_days, STALE_DAYS

st.set_page_config(page_title="Validation History", layout="wide")
st.markdown("## 🗂️ Validation History")
st.caption("Saved Horizon Validation results – view the latest verdicts without re-running, "
           "and compare runs to see which stocks stay proven over time.")

CATS = ["⚡ Swing", "📅 Short-term", "📆 Positional"]

df, meta = load_validation()
age, _ = validation_age_days()

if df is None or df.empty:
    st.info("No saved validation yet. Run **Horizon Validation** once – results are then "
            "stored permanently here.")
    st.stop()

# ---------- Status ----------
with st.container(border=True):
    c = st.columns(4)
    c[0].metric("Last run", meta.get("time", "—"))
    c[1].metric("Universe", meta.get("universe", "—"))
    c[2].metric("Age", "—" if age is None else f"{age} days")
    c[3].metric("Next run due", "Now" if age is not None and age > STALE_DAYS
                else ("—" if age is None else f"in {STALE_DAYS - age} days"))
    if age is not None and age > STALE_DAYS:
        st.warning("Results are older than 90 days – re-run Horizon Validation.")

# ---------- Latest verdicts ----------
st.markdown("### ✅ Latest verdicts")
f1, f2, f3 = st.columns([2, 2, 2])
cat = f1.selectbox("Horizon", ["All"] + CATS)
verdict = f2.selectbox("Verdict", ["✅ Proven", "🟡 Promising", "🟠 Marginal", "❌ Avoid", "All"])
search = f3.text_input("Search symbol", placeholder="e.g. HAL")

v = df.copy()
if cat != "All":
    v = v[v["Category"] == cat]
if verdict != "All":
    v = v[v["Stock verdict"] == verdict]
if search:
    v = v[v["Symbol"].str.contains(search.strip().upper(), regex=False, na=False)]
cols = [x for x in ["Category", "Symbol", "Stock verdict", "Trades", "Profit factor",
                    "Avg net %"] if x in v.columns]
st.dataframe(v[cols].sort_values(cols[:1] + (["Profit factor"] if "Profit factor" in cols else []),
                                 ascending=[True] + ([False] if "Profit factor" in cols else [])),
             hide_index=True, use_container_width=True,
             column_config={"Profit factor": st.column_config.NumberColumn(format="%.2f"),
                            "Avg net %": st.column_config.NumberColumn(format="%+.2f%%")},
             height=min(38 + 35 * max(len(v), 1), 500))

# ---------- Compare runs ----------
st.markdown("### 🔄 Compare two runs")
hist = list_history()
if len(hist) < 2:
    st.info("Comparison appears after your second saved run (e.g. next quarter).")
else:
    def nice(n):
        return n.replace("horizon_", "").replace(".csv", "").replace("_", " ")

    h1, h2, h3 = st.columns([2, 2, 2])
    new_name = h1.selectbox("Newer run", hist, index=0, format_func=nice)
    old_name = h2.selectbox("Older run", hist, index=1, format_func=nice)
    ccat = h3.selectbox("Horizon ", CATS)
    new, old = load_history(new_name), load_history(old_name)
    if new is None or old is None:
        st.error("Could not load one of the runs.")
    else:
        def proven(d):
            return set(d[(d["Category"] == ccat) & (d["Stock verdict"] == "✅ Proven")]["Symbol"])

        pn, po = proven(new), proven(old)
        stay, gained, lost = sorted(pn & po), sorted(pn - po), sorted(po - pn)
        m = st.columns(3)
        m[0].metric("🟢 Proven in both", len(stay))
        m[1].metric("🆕 Newly proven", len(gained))
        m[2].metric("🔻 No longer proven", len(lost))
        t1, t2, t3 = st.tabs([f"🟢 Consistent ({len(stay)})", f"🆕 New ({len(gained)})",
                              f"🔻 Dropped ({len(lost)})"])
        for tab, items, txt in [(t1, stay, "Most reliable – proven in both runs."),
                                (t2, gained, "Recently started working – watch closely."),
                                (t3, lost, "Rule stopped working – consider removing from "
                                           "your Proven watchlist.")]:
            with tab:
                st.caption(txt)
                st.dataframe(pd.DataFrame({"Symbol": items}), hide_index=True,
                             use_container_width=True) if items else st.info("None.")

st.download_button("⬇ Download latest verdicts (CSV)", df.to_csv(index=False).encode("utf-8"),
                   "latest_validation.csv", "text/csv")
