"""
app.py — Streamlit entrypoint for the AI Blog Writer.

Run with:
    streamlit run app.py
"""
import streamlit as st

from ui.styles import CSS
from ui.sidebar import render_sidebar
from ui.pages import setup_page, review_page, generating_page, done_page, error_page

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Blog Writer",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CSS, unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
_DEFAULTS = {
    "stage":     "setup",          # setup | running | review | generating | done | error
    "workflow":  None,
    "thread_id": "blog-session-1",
    "plan":      None,
    "final_md":  None,
    "error_msg": None,
    "log":       [],
}
for key, val in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar (always rendered) ──────────────────────────────────────────────────
api_keys = render_sidebar()

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# ✍️ Advanced AI Blog Writer")
st.markdown("Generate long-form, research-backed blog posts with AI-generated images using LangGraph.")
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ── Stage router ───────────────────────────────────────────────────────────────
stage = st.session_state.stage

if stage in ("setup", "running"):
    setup_page.render(api_keys)

elif stage == "review":
    review_page.render()

elif stage == "generating":
    generating_page.render()

elif stage == "done":
    done_page.render()

elif stage == "error":
    error_page.render()
