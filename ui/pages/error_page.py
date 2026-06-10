"""
ui/pages/error_page.py
Error stage — displays the error and offers a retry.
"""
import streamlit as st


def render():
    st.error("❌ An error occurred during the pipeline run.")
    st.markdown("**Error details:**")
    st.code(st.session_state.error_msg or "Unknown error", language="text")

    st.markdown("**Common fixes:**")
    st.markdown("""
- Double-check your API keys in the sidebar
- Ensure `GROQ_API_KEY` and `GROQ_API_KEY_2` are valid
- Make sure all required packages are installed (`pip install -r requirements.txt`)
- For image generation, verify `GOOGLE_API_KEY` is set
""")

    if st.button("🔄 Try Again", type="primary"):
        st.session_state.stage     = "setup"
        st.session_state.error_msg = None
        st.rerun()
