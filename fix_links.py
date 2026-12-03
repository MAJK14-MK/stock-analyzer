"""One-time helper: after renaming app.py -> analyzer.py, point every
'Open in Analyzer' button to the new file. Run once:  python fix_links.py"""
from pathlib import Path

changed = []
for f in list(Path("pages").glob("*.py")) + [Path("analyzer.py")]:
    if not f.exists():
        continue
    text = f.read_text(encoding="utf-8")
    new = (text.replace('st.switch_page("app.py")', 'st.switch_page("analyzer.py")')
               .replace("st.switch_page('app.py')", "st.switch_page('analyzer.py')"))
    if new != text:
        f.write_text(new, encoding="utf-8")
        changed.append(f.name)

print("Updated:", ", ".join(changed) if changed else "nothing to change")
