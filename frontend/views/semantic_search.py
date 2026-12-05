"""Streamlit view for Module 3: Semantic Search."""

from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    ingest_kb_documents,
    list_kb_documents,
    reset_kb_documents,
    search_kb,
)
from frontend.ui_helpers import render_table

_PRESET_QUERIES: dict[str, str] = {
    "Stateless Login (Synonym Test)": (
        "How do I verify user logins without keeping session state in RAM?"
    ),
    "Prevent Traffic Spikes": (
        "How do I stop sudden bursts of requests from crashing my backend?"
    ),
    "Slow SQL Queries": (
        "Why do lookups get slow when a table grows to millions of records?"
    ),
    "Reduce LLM Hallucinations": (
        "How can a chatbot answer with cited facts from company docs?"
    ),
}


def _render_result_cards(results: list[dict[str, Any]], mode: str) -> None:
    """Render ranked retrieval cards for semantic or keyword search."""
    if not results:
        if mode == "keyword":
            st.warning(
                "0 keyword matches found. Lexical TF-IDF requires overlapping words and "
                "misses synonyms or paraphrases."
            )
        else:
            st.info("No documents available in the knowledge base.")
        return

    for item in results:
        header = f"#{item['rank']} [{item['doc_id']}] {item['title']} — Score: {item['score']:.4f}"
        with st.container(border=True):
            st.markdown(f"**{header}**")
            st.caption(f"Category: `{item['category']}`")
            st.write(item["content"])
            if mode == "keyword":
                terms = ", ".join(item.get("matched_terms", [])) or "none"
                st.caption(f"Matched keywords: `{terms}`")


def _render_search_tab() -> None:
    st.subheader("Natural Language Search: Semantic vs. Keyword")

    if "search_query_input" not in st.session_state:
        st.session_state["search_query_input"] = _PRESET_QUERIES[
            "Stateless Login (Synonym Test)"
        ]

    cols = st.columns(len(_PRESET_QUERIES))
    for col, (label, preset_q) in zip(cols, _PRESET_QUERIES.items()):
        if col.button(label, use_container_width=True):
            st.session_state["search_query_input"] = preset_q

    q_col, k_col = st.columns([4, 1])
    query = q_col.text_input(
        "Natural language query",
        key="search_query_input",
        placeholder="Ask a question in plain English...",
    )
    top_k = k_col.slider("Top-K", min_value=1, max_value=10, value=4)

    if st.button("Search Knowledge Base", type="primary"):
        try:
            with st.spinner("Embedding query & ranking documents..."):
                res = search_kb(query=query, top_k=top_k)
            st.session_state["search_last_result"] = res
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    res = st.session_state.get("search_last_result")
    if not res:
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed Docs", res["total_documents"])
    m2.metric("Semantic Hits", len(res["semantic_results"]))
    m3.metric("Keyword Hits", len(res["keyword_results"]))
    m4.metric("Overlap in Top-K", len(res["overlap_ids"]))

    st.caption(
        f"Overlap IDs: `{res['overlap_ids']}` | "
        f"Found only by Semantic: `{res['semantic_only_ids']}` | "
        f"Found only by Keyword: `{res['keyword_only_ids']}`"
    )

    sem_col, kw_col = st.columns(2)
    with sem_col:
        st.markdown("### Semantic Search (Vector Cosine Similarity)")
        _render_result_cards(res["semantic_results"], mode="semantic")

    with kw_col:
        st.markdown("### Keyword Search (TF-IDF Lexical)")
        _render_result_cards(res["keyword_results"], mode="keyword")


def _render_kb_tab() -> None:
    st.subheader("Knowledge Base & Custom Document Ingestion")

    with st.form("ingest_doc_form"):
        st.markdown("**Add a Custom Document to the In-Memory Vector Store**")
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Document Title", placeholder="e.g., PostgreSQL Connection Pooling")
        category = c2.text_input("Category", value="Custom")
        content = st.text_area(
            "Document Content",
            height=100,
            placeholder="Write a concise technical paragraph to embed and index...",
        )
        submitted = st.form_submit_button("Ingest & Embed Document", type="primary")

    if submitted:
        try:
            resp = ingest_kb_documents(
                [{"title": title, "category": category, "content": content}]
            )
            st.success(
                f"Ingested {resp['ingested_count']} document(s). "
                f"Total indexed: {resp['total_documents']} ({resp['dimensions']}D vectors)."
            )
        except BackendAPIError as exc:
            st.error(str(exc))

    if st.button("Reset to Default 18 Sample Documents"):
        try:
            resp = reset_kb_documents()
            st.info(f"Knowledge base reset to {resp['total_documents']} default documents.")
        except BackendAPIError as exc:
            st.error(str(exc))

    try:
        docs = list_kb_documents()
        st.markdown(f"**Currently Indexed Documents ({len(docs)})**")
        df = pd.DataFrame(docs)[["doc_id", "category", "title", "content"]]
        render_table(df)
    except BackendAPIError as exc:
        st.error(str(exc))


def _render_learn_tab() -> None:
    st.subheader("Underlying AI Engineering Concepts: Semantic Search")

    st.markdown(
        """
For a Spring Boot engineer, **Semantic Search** replaces SQL `LIKE '%term%'` or pure keyword indexes
with a vector index where queries and documents are compared by **meaning** in 384-D space.

1. **What happens internally?**
   - **Ingestion time:** Each document is embedded (`all-MiniLM-L6-v2`) into a `384`-D unit vector and stored alongside its text/metadata in an in-memory NumPy matrix `(N, 384)`.
   - **Query time:** The user's natural language question is embedded with the *same* model, cosine similarity is computed against all `N` document vectors, and the top `K` highest-scoring documents are returned.
2. **Why is this component required?**
   - Users rarely type the exact terminology used in internal documentation (e.g., *"keep logins safe without server RAM"* vs *"Stateless Authentication with JWT"*).
3. **What is the input?**
   - A natural language query string, a `top_k` integer, and the indexed corpus of document embeddings.
4. **What is the output?**
   - Top-K ranked documents ordered by descending cosine similarity score (`-1.0` to `1.0`).
5. **What happens if we remove this component?**
   - You rely purely on lexical matching (TF-IDF / SQL `LIKE`). Synonym-rich or conceptual questions return 0 results or miss the best match.
6. **Where is this used in real-world AI applications?**
   - Enterprise knowledge-base search, customer support deflection, code search, and the **R (Retrieval)** step in every RAG architecture.
        """
    )

    st.divider()
    st.subheader("Interactive Experiment: Why Semantic Beats Keyword on Synonyms")
    exp_queries = [
        (
            "Experiment 1: Paraphrase with zero exact technical acronyms",
            "How do I keep user logins safe without storing session state in server memory?",
            "Keyword search may miss 'JWT' if 'JWT' isn't in the query, whereas Semantic Search ranks `Stateless Authentication with JWT` #1.",
        ),
        (
            "Experiment 2: Conceptual symptom instead of algorithm name",
            "What pattern stops cascading failures when a downstream microservice hangs?",
            "Semantic Search connects 'cascading failures' and 'downstream hangs' to `Circuit Breaker Pattern for Resilience`.",
        ),
    ]

    for idx, (title, q, takeaway) in enumerate(exp_queries):
        with st.expander(title, expanded=(idx == 0)):
            st.code(q, language="text")
            if st.button(f"Run Experiment {idx + 1}", key=f"search_exp_btn_{idx}"):
                try:
                    st.session_state[f"search_exp_res_{idx}"] = search_kb(q, top_k=3)
                except BackendAPIError as exc:
                    st.error(str(exc))

            res = st.session_state.get(f"search_exp_res_{idx}")
            if res:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Semantic Top-3**")
                    for item in res["semantic_results"]:
                        st.markdown(f"- #{item['rank']} `{item['doc_id']}` **{item['title']}** (`{item['score']:.4f}`)")
                with c2:
                    st.markdown("**Keyword (TF-IDF) Top-3**")
                    if not res["keyword_results"]:
                        st.markdown("- *0 keyword matches*")
                    for item in res["keyword_results"]:
                        st.markdown(f"- #{item['rank']} `{item['doc_id']}` **{item['title']}** (`{item['score']:.4f}`)")
                st.caption(f"Takeaway: {takeaway}")


def render() -> None:
    """Render Module 3: Semantic Search."""
    st.header("Module 3: Semantic Search")
    st.write(
        "Query an 18+ document engineering knowledge base using natural language, inspect Top-K "
        "cosine similarity scores, ingest custom documents, and compare against TF-IDF keyword search."
    )

    tab_search, tab_kb, tab_learn = st.tabs(
        [
            "1. Search & Compare",
            "2. Knowledge Base & Ingestion",
            "3. Learn & Experiment",
        ]
    )

    with tab_search:
        _render_search_tab()
    with tab_kb:
        _render_kb_tab()
    with tab_learn:
        _render_learn_tab()
