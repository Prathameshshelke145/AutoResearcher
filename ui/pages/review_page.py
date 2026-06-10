"""
ui/pages/review_page.py
Step 2 — human review & edit of the AI-generated blog outline.
"""
import copy
import streamlit as st


def render():
    plan_data = st.session_state.plan

    st.markdown('<div class="step-badge">🔍 Step 2 — Review & Edit Outline</div>', unsafe_allow_html=True)
    st.markdown("Review the AI-generated blog plan. Edit any section before writing begins.")

    # Meta info row
    col1, col2, col3, col4 = st.columns(4)
    col1.markdown(f'<div class="info-card"><h4>Blog Title</h4><p>{plan_data.get("blog_title","")}</p></div>', unsafe_allow_html=True)
    col2.markdown(f'<div class="info-card"><h4>Audience</h4><p>{plan_data.get("blog_audience","")}</p></div>', unsafe_allow_html=True)
    col3.markdown(f'<div class="info-card"><h4>Tone</h4><p>{plan_data.get("blog_tone","")}</p></div>', unsafe_allow_html=True)
    col4.markdown(f'<div class="info-card"><h4>Kind</h4><p>{plan_data.get("blog_kind","")}</p></div>', unsafe_allow_html=True)

    st.markdown("**Constraints:**  " + "  ·  ".join(plan_data.get("constraints", [])))
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("### 📑 Sections")

    edited_plan = copy.deepcopy(plan_data)
    tasks = edited_plan.get("blog_tasks", [])

    for i, t in enumerate(tasks):
        with st.expander(f"**Section {t['id']}: {t['title']}**", expanded=(i == 0)):
            c1, c2 = st.columns([3, 1])
            with c1:
                tasks[i]["title"] = st.text_input("Title", value=t["title"], key=f"title_{i}")
            with c2:
                tasks[i]["target_words"] = st.number_input(
                    "Target Words", value=t["target_words"],
                    min_value=50, max_value=600, step=10, key=f"words_{i}",
                )
            tasks[i]["goal"] = st.text_area("Goal", value=t["goal"], height=70, key=f"goal_{i}")

            st.markdown("**Bullets** (one per line)")
            bullets_raw = st.text_area(
                "Bullets", value="\n".join(t["bullets"]),
                height=100, key=f"bullets_{i}", label_visibility="collapsed",
            )
            tasks[i]["bullets"] = [b.strip() for b in bullets_raw.strip().splitlines() if b.strip()]

            ca, cb, cc = st.columns(3)
            tasks[i]["requires_search"]    = ca.checkbox("🔍 Requires Search",    value=t["requires_search"],    key=f"search_{i}")
            tasks[i]["requires_citations"] = cb.checkbox("📎 Requires Citations", value=t["requires_citations"], key=f"cite_{i}")
            tasks[i]["requires_code"]      = cc.checkbox("💻 Requires Code",      value=t["requires_code"],      key=f"code_{i}")

            tags_str = st.text_input("Tags (comma-separated)", value=", ".join(t.get("tags", [])), key=f"tags_{i}")
            tasks[i]["tags"] = [x.strip() for x in tags_str.split(",") if x.strip()]

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("✅ Approve & Generate Blog", type="primary", use_container_width=True):
            st.session_state.plan  = edited_plan
            st.session_state.stage = "generating"
            st.session_state.log.append("✅ Plan approved — starting section writing")
            st.rerun()
    with col_btn2:
        if st.button("🔄 Regenerate Outline", use_container_width=True):
            st.session_state.stage    = "setup"
            st.session_state.plan     = None
            st.session_state.workflow = None
            st.session_state.log.append("🔄 Regenerating outline")
            st.rerun()
