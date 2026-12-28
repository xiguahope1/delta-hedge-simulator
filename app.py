"""Serve the interactive client-side demo."""
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html


st.set_page_config(page_title="Delta Hedge Simulator", layout="wide")
st.title("Delta Hedge Simulator")
st.write("Compare a short option’s terminal P&L across hedge schedules on matched simulated paths.")
html(Path(__file__).with_name("live.html").read_text(encoding="utf-8"),
     height=950, scrolling=True)
st.caption("Browser results use a separate seeded shock generator from the Python CLI.")
