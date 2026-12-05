"""Streamlit entrypoint for AI Engineering Playground."""

from pathlib import Path
import sys

# Ensure project root is importable when invoked as `streamlit run frontend/app.py`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from frontend.api_client import BackendAPIError, check_health
from frontend.views import chunking, embeddings, mini_rag, semantic_search, tokenization

st.set_page_config(
    page_title="AI Engineering Playground",
    page_icon="🧪",
    layout="wide",
)

st.html(
    """<style>
html {
    font-size: 20px !important;
}
[data-testid="stApp"] [data-testid="stMainBlockContainer"] {
    max-width: 1480px !important;
    padding: 4.5rem 2.5rem 3rem 2.5rem !important;
}
[data-testid="stApp"] h1 {
    font-size: 42px !important;
    line-height: 1.25 !important;
}
[data-testid="stApp"] h2 {
    font-size: 34px !important;
    line-height: 1.3 !important;
}
[data-testid="stApp"] h3 {
    font-size: 26px !important;
    line-height: 1.35 !important;
}
[data-testid="stApp"] [data-testid="stMarkdownContainer"] p,
[data-testid="stApp"] [data-testid="stMarkdownContainer"] li,
[data-testid="stApp"] [data-testid="stAlert"] p {
    font-size: 20px !important;
    line-height: 1.65 !important;
}
[data-testid="stApp"] [data-testid="stCaptionContainer"] p {
    font-size: 17px !important;
    line-height: 1.5 !important;
}
[data-testid="stApp"] [data-testid="stWidgetLabel"] p {
    font-size: 19px !important;
    font-weight: 600 !important;
}
[data-testid="stApp"] textarea,
[data-testid="stApp"] input,
[data-testid="stApp"] [data-baseweb="select"] * {
    font-size: 19px !important;
    line-height: 1.5 !important;
}
[data-testid="stApp"] [data-testid="stBaseButton-primary"] p,
[data-testid="stApp"] [data-testid="stBaseButton-secondary"] p {
    font-size: 18px !important;
}
[data-testid="stApp"] button[data-baseweb="tab"] p {
    font-size: 20px !important;
    font-weight: 600 !important;
}
[data-testid="stApp"] [data-testid="stExpander"] summary p {
    font-size: 19px !important;
    font-weight: 600 !important;
}
[data-testid="stApp"] [data-testid="stMetricLabel"] p {
    font-size: 18px !important;
}
[data-testid="stApp"] [data-testid="stMetricValue"] {
    font-size: 40px !important;
}
[data-testid="stApp"] pre,
[data-testid="stApp"] code,
[data-testid="stApp"] [data-testid="stCode"] * {
    font-size: 17px !important;
    line-height: 1.55 !important;
}
[data-testid="stApp"] [data-testid="stSidebar"] {
    min-width: 330px !important;
}
[data-testid="stApp"] [data-testid="stSidebar"] h1 {
    font-size: 30px !important;
}
[data-testid="stApp"] [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    font-size: 19px !important;
}
[data-testid="stApp"] [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-size: 16px !important;
}
.pg-table-wrap {
    overflow: auto;
    border: 1px solid rgba(128, 128, 128, 0.3);
    border-radius: 8px;
    margin: 0.5rem 0 1.25rem 0;
}
.pg-table-wrap table {
    width: 100%;
    border-collapse: collapse;
    font-size: 18px !important;
    line-height: 1.5 !important;
}
.pg-table-wrap th,
.pg-table-wrap td {
    padding: 10px 14px !important;
    text-align: left !important;
    border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    vertical-align: top;
}
.pg-table-wrap thead th {
    position: sticky;
    top: 0;
    font-weight: 700;
    background: rgba(128, 128, 128, 0.16);
    backdrop-filter: blur(4px);
}
</style>"""
)

st.sidebar.title("AI Engineering Playground")
st.sidebar.caption("Hands-on LLM Engineering Lab")

try:
    health = check_health()
    st.sidebar.success(f"Backend: Online (v{health.get('version', '0.1.0')})")
except BackendAPIError as exc:
    st.sidebar.error("Backend: Offline")
    st.sidebar.caption(str(exc))

MODULES = [
    "1. Tokenization Explorer",
    "2. Embedding Explorer",
    "3. Semantic Search",
    "4. Chunking Explorer",
    "5. Mini RAG",
]

selected_module = st.sidebar.radio("Learning Modules", MODULES, index=0)

if selected_module == "1. Tokenization Explorer":
    tokenization.render()
elif selected_module == "2. Embedding Explorer":
    embeddings.render()
elif selected_module == "3. Semantic Search":
    semantic_search.render()
elif selected_module == "4. Chunking Explorer":
    chunking.render()
elif selected_module == "5. Mini RAG":
    mini_rag.render()
