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
