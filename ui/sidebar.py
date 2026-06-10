"""
ui/sidebar.py
Sidebar: API key inputs, pipeline progress tracker, activity log, reset button.
"""
import streamlit as st


PIPELINE_STEPS = [
    ("router",      "Route topic"),
    ("research",    "Web research"),
    ("orchestrate", "Plan outline"),
    ("review",      "Human review"),
    ("write",       "Write sections"),
    ("images",      "Add images"),
]

_STAGE_STEP_MAP = {
    "setup": -1, "running": 1, "review": 3,
    "generating": 4, "done": 6, "error": -1,
}


def render_sidebar() -> dict:
    """Render the full sidebar. Returns a dict with the entered API keys."""
    with st.sidebar:
        st.markdown("## ✍️ AI Blog Writer")
        st.markdown("*LangGraph · Groq · Tavily · Gemini*")
        st.markdown("---")

        st.markdown("### 🔑 API Keys")
        keys = {
            "groq":    st.text_input("Groq API Key",   type="password", placeholder="gsk_…"),
            "groq_2":  st.text_input("Groq API Key 2", type="password", placeholder="gsk_… (for llm2)"),
            "tavily":  st.text_input("Tavily API Key",  type="password", placeholder="tvly-…"),
            "google":  st.text_input("Google API Key",  type="password", placeholder="AIza… (optional, for images)"),
        }

        st.markdown("---")
        st.markdown("### 📋 Pipeline Steps")

        current_step = _STAGE_STEP_MAP.get(st.session_state.stage, -1)
        for i, (_, label) in enumerate(PIPELINE_STEPS):
            cls  = "done" if i < current_step else ("active" if i == current_step else "")
            icon = "✅" if i < current_step else ("🔄" if i == current_step else "⬜")
            st.markdown(
                f'<div class="progress-step {cls}">'
                f'<div class="progress-dot {cls}"></div>{icon} {label}</div>',
                unsafe_allow_html=True,
            )

        if st.session_state.log:
            st.markdown("---")
            st.markdown("### 📝 Activity Log")
            for entry in st.session_state.log[-8:]:
                st.caption(entry)

        st.markdown("---")
        if st.button("🔄 Reset / Start Over", use_container_width=True):
            _reset_state()
            st.rerun()

    return keys


def _reset_state():
    defaults = {
        "stage": "setup", "workflow": None, "plan": None,
        "final_md": None, "error_msg": None, "log": [],
    }
    for k, v in defaults.items():
        st.session_state[k] = v
