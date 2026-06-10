"""
ui/pages/setup_page.py
Step 1 — configure and launch the blog generation pipeline.
"""
import os
import streamlit as st
from graph import build_workflow


def render(api_keys: dict):
    st.markdown('<div class="step-badge">📝 Step 1 — Configure Your Blog</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        blog_title = st.text_input(
            "Blog Topic / Title",
            placeholder="e.g. AI Agents: From Theory to Practice",
            help="Seed topic — the AI plans a full structured blog around it.",
        )
    with col2:
        st.markdown("**Pipeline Info**")
        st.markdown("""
        <div class="info-card">
            <h4>What happens</h4>
            <p>Route → Research → Plan → Review → Write → Images</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**Models Used**")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="info-card"><h4>Router + Planner</h4><p>qwen/qwen3-32b</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="info-card"><h4>Section Writer</h4><p>llama-4-scout-17b</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="info-card"><h4>Image Gen</h4><p>Gemini 2.5 Flash</p></div>', unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    ready = bool(blog_title and api_keys["groq"] and api_keys["groq_2"] and api_keys["tavily"])
    if not ready:
        st.info("👈 Fill in the API keys in the sidebar and enter a blog topic above to get started.")

    if st.button("🚀 Generate Blog Outline", disabled=not ready, type="primary", use_container_width=True):
        _set_env(api_keys)
        st.session_state.stage = "running"
        st.session_state.log = []
        _add_log(f"🚀 Started pipeline for: {blog_title}")

        with st.spinner("🔄 Running pipeline: routing → research → planning…"):
            try:
                workflow = build_workflow()
                st.session_state.workflow = workflow
                _add_log("✅ Workflow compiled")

                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                workflow.invoke({"title": blog_title}, config=config)
                snapshot = workflow.get_state(config)

                if snapshot.interrupts:
                    plan_data = snapshot.interrupts[0].value.get("plan", {})
                    st.session_state.plan  = plan_data
                    st.session_state.stage = "review"
                    _add_log(f"⏸️ Outline ready — {len(plan_data.get('blog_tasks', []))} sections to review")
                else:
                    st.session_state.final_md = "Pipeline finished without interruption."
                    st.session_state.stage    = "done"
                    _add_log("✅ Done (no review needed)")

            except Exception as e:
                st.session_state.error_msg = str(e)
                st.session_state.stage     = "error"
                _add_log(f"❌ Error: {e}")

        st.rerun()


def _set_env(keys: dict):
    os.environ["GROQ_API_KEY"]   = keys["groq"]
    os.environ["GROQ_API_KEY_2"] = keys["groq_2"]
    os.environ["TAVILY_API_KEY"] = keys["tavily"]
    if keys["google"]:
        os.environ["GOOGLE_API_KEY"] = keys["google"]


def _add_log(msg: str):
    st.session_state.log.append(msg)
