from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Server Anomaly Detection", layout="wide")

pages = [
    st.Page("views/data.py", title="Data", default=True),
    st.Page("views/explore.py", title="Explore"),
    st.Page("views/compare.py", title="Compare"),
    st.Page("views/predictions.py", title="Predictions"),
    st.Page("views/final.py", title="Final"),
    st.Page("views/learn.py", title="Learning"),
    st.Page("views/registry.py", title="Registry"),
]

st.navigation(pages).run()