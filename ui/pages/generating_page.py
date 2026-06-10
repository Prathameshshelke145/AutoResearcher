"""
ui/pages/generating_page.py
Step 3 — resumes the LangGraph workflow after human review.
"""
import streamlit as st


def render():
    st.markdown('<div class="step-badge">⚙️ Step 3 — Writing Blog Sections</div>', unsafe_allow_html=True)

    with st.spinner("✍️ Writing all sections in parallel, then adding images… This may take 1–3 minutes."):
        try:
            workflow  = st.session_state.workflow
            plan_data = st.session_state.plan
            config    = {"configurable": {"thread_id": st.session_state.thread_id}}

            workflow.update_state(config, plan_data, as_node="human_review")
            result = workflow.invoke(None, config=config)

            st.session_state.final_md = result.get("final", "")
            st.session_state.stage    = "done"
            st.session_state.log.append("✅ Blog fully generated!")

        except Exception as e:
            st.session_state.error_msg = str(e)
            st.session_state.stage     = "error"
            st.session_state.log.append(f"❌ Error during generation: {e}")

    st.rerun()
