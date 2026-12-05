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

st.markdown(
    """
    <style>
    /* Increase overall UI typography and spacing for comfortable reading */
    html, body, [class*="css"] {
        font-size: 18px !important;
    }
    .block-container {
        padding-top: 2rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1400px;
    }
    h1 { font-size: 2.3rem !important; }
    h2 { font-size: 1.8rem !important; }
    h3 { font-size: 1.4rem !important; }
    p, li, .stMarkdown, .stAlert p {
        font-size: 1.08rem !important;
        line-height: 1.65 !important;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        font-size: 0.96rem !important;
    }
    /* Inputs, buttons, tabs, and sidebar */
    textarea, input, select, .stSelectbox div[data-baseweb="select"] {
        font-size: 1.05rem !important;
    }
    .stButton > button {
        font-size: 1.02rem !important;
        padding: 0.5rem 1rem !important;
    }
    button[data-baseweb="tab"] p {
        font-size: 1.08rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 1rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
    }
    pre, code {
        font-size: 0.98rem !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 290px !important;
    }
    section[data-testid="stSidebar"] label p {
        font-size: 1.06rem !important;
        padding: 0.15rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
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
