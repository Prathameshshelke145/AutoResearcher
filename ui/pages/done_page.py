"""
ui/pages/done_page.py
Final stage — preview and download the generated blog.
"""
import streamlit as st


def render():
    plan_data = st.session_state.plan or {}
    final_md  = st.session_state.final_md or ""

    st.markdown('<div class="step-badge">🎉 Done — Your Blog is Ready!</div>', unsafe_allow_html=True)

    word_count    = len(final_md.split())
    section_count = final_md.count("\n## ")
    image_count   = final_md.count("![")

    col1, col2, col3 = st.columns(3)
    col1.metric("📝 Total Words",  f"{word_count:,}")
    col2.metric("📑 Sections",     section_count)
    col3.metric("🖼️ Images",       image_count)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["👁️ Preview", "📄 Raw Markdown"])
    with tab1:
        st.markdown(final_md)
    with tab2:
        st.code(final_md, language="markdown")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    safe_title = plan_data.get("blog_title", "blog").replace(" ", "_").replace("/", "-")
    st.download_button(
        label="⬇️ Download Markdown",
        data=final_md,
        file_name=f"{safe_title}.md",      # fixed: was .docx
        mime="text/markdown",
        use_container_width=True,
        type="primary",
    )
