"""
ui/styles.py
Custom CSS injected into the Streamlit app.
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Fira+Code:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] .stTextArea textarea {
    background: #1e293b !important;
    border: 1px solid #475569 !important;
    color: #f1f5f9 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stTextInput input:focus,
section[data-testid="stSidebar"] .stTextArea textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.3) !important;
}

/* Main area */
.main .block-container { padding-top: 2rem; max-width: 1100px; }

/* Step badge */
.step-badge {
    display: inline-flex; align-items: center; gap: 8px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white; padding: 6px 14px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.5px;
    margin-bottom: 1rem;
}

/* Cards */
.info-card {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.info-card h4 { margin: 0 0 4px 0; font-size: 0.85rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.info-card p  { margin: 0; font-size: 1rem; color: #1e293b; font-weight: 500; }

/* Status chips */
.chip {
    display: inline-block; padding: 2px 10px;
    border-radius: 999px; font-size: 0.72rem; font-weight: 600;
    margin-right: 4px;
}
.chip-green  { background: #dcfce7; color: #166534; }
.chip-blue   { background: #dbeafe; color: #1e40af; }
.chip-orange { background: #ffedd5; color: #9a3412; }
.chip-purple { background: #ede9fe; color: #6d28d9; }
.chip-gray   { background: #f1f5f9; color: #475569; }

/* Output box */
.output-box {
    background: #0f172a; color: #e2e8f0;
    border-radius: 12px; padding: 1.5rem;
    font-family: 'Fira Code', monospace; font-size: 0.85rem;
    line-height: 1.7; max-height: 600px; overflow-y: auto;
    border: 1px solid #334155;
}

/* Progress steps */
.progress-step {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0; font-size: 0.9rem; color: #475569;
}
.progress-step.done   { color: #16a34a; }
.progress-step.active { color: #6366f1; font-weight: 600; }
.progress-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: #cbd5e1; flex-shrink: 0;
}
.progress-dot.done   { background: #16a34a; }
.progress-dot.active { background: #6366f1; animation: pulse 1.2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* Divider */
.section-divider { border: none; border-top: 1px solid #e2e8f0; margin: 1.5rem 0; }

/* Buttons override */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
</style>
"""
