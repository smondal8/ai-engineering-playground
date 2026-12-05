"""Streamlit view for Module 4: Chunking Explorer."""

from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    compare_chunk_sizes,
    split_chunks,
    upload_document_for_chunking,
)

_SAMPLE_LONG_DOCUMENT = """\
# Microservice Architecture & AI Retrieval Runbook

## 1. Authentication & Gateway Security
All external HTTP traffic enters through the API Gateway, which validates short-lived JWT Bearer tokens signed with RS256. Gateway rate limiting applies a token-bucket policy of 100 requests per second per client ID, returning HTTP 429 Too Many Requests with a Retry-After header during traffic spikes. Downstream Spring Boot services extract user roles from the verified security context without maintaining sticky sessions in server RAM.

## 2. Database Performance & Caching
Primary transactional records reside in PostgreSQL. When tables exceed 10 million rows, unindexed WHERE clauses trigger sequential scans and spike p99 latency above 800 milliseconds. Adding composite B-Tree indexes on (tenant_id, created_at) keeps read queries under 12 milliseconds. Hot read endpoints also use Redis in a cache-aside pattern with a 300-second TTL so database CPU stays below 40 percent under peak load.

## 3. Why RAG Systems Chunk Long Documents
Embedding models like all-MiniLM-L6-v2 have a strict input token window (256-512 tokens) and produce a single fixed-length 384-dimensional vector per passage. If you embed an entire 30-page PDF as one vector, distinct topics average together and dilute retrieval precision. Splitting the document into smaller overlapping chunks preserves local context at boundaries while allowing vector search to pinpoint the exact paragraph answering a user's question.

## 4. Observability & Incident Recovery
Every microservice emits structured JSON logs containing an OpenTelemetry trace_id and span_id. Kubernetes readiness probes wait until ML models and database connection pools finish warming up before routing live traffic, while circuit breakers open after five consecutive downstream timeouts to prevent cascading thread-pool exhaustion.
"""


def _render_document_loader() -> str:
    """Allow user to upload a TXT/PDF file or edit the sample document."""
    if "chunk_doc_text" not in st.session_state:
        st.session_state["chunk_doc_text"] = _SAMPLE_LONG_DOCUMENT

    up_col, btn_col = st.columns([3, 1])
    uploaded = up_col.file_uploader(
        "Upload a TXT, MD, or PDF document",
        type=["txt", "md", "pdf"],
        key="chunk_file_uploader",
    )
    if btn_col.button("Load Built-in Sample Doc", use_container_width=True):
        st.session_state["chunk_doc_text"] = _SAMPLE_LONG_DOCUMENT
        st.session_state.pop("chunk_uploaded_meta", None)

    if uploaded is not None:
        file_key = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("chunk_last_file_key") != file_key:
            try:
                extracted = upload_document_for_chunking(uploaded.name, uploaded.getvalue())
                st.session_state["chunk_doc_text"] = extracted["text"]
                st.session_state["chunk_uploaded_meta"] = extracted
                st.session_state["chunk_last_file_key"] = file_key
                st.success(
                    f"Extracted {extracted['token_count']} tokens ({extracted['page_count']} page(s)) "
                    f"from `{extracted['filename']}`."
                )
            except BackendAPIError as exc:
                st.error(str(exc))

    meta = st.session_state.get("chunk_uploaded_meta")
    if meta:
        st.caption(
            f"Loaded file: `{meta['filename']}` ({meta['file_type'].upper()}) | "
            f"Pages: {meta['page_count']} | Characters: {meta['char_count']:,} | "
            f"Tokens: {meta['token_count']:,}"
        )

    return st.text_area(
        "Document text to chunk",
        key="chunk_doc_text",
        height=200,
    )


def _render_split_tab(doc_text: str) -> None:
    st.subheader("Split Document, Inspect Boundaries & Embed Chunks")

    c1, c2, c3 = st.columns([2, 2, 1])
    chunk_size = c1.slider("Chunk Size (tokens)", min_value=20, max_value=400, value=90, step=10)
    max_overlap = max(0, chunk_size - 10)
    chunk_overlap = c2.slider(
        "Chunk Overlap (tokens)",
        min_value=0,
        max_value=max_overlap,
        value=min(20, max_overlap),
        step=5,
    )
    gen_emb = c3.checkbox("Embed chunks", value=True)

    if st.button("Split & Embed Document", type="primary"):
        try:
            with st.spinner("Chunking document and generating embeddings..."):
                res = split_chunks(
                    text=doc_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    generate_chunk_embeddings=gen_emb,
                )
            st.session_state["chunk_last_split"] = res
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    res = st.session_state.get("chunk_last_split")
    if not res:
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Chunks", res["total_chunks"])
    m2.metric("Total Doc Tokens", res["total_tokens"])
    m3.metric("Total Characters", res["total_chars"])
    m4.metric(
        "Embedding Dims",
        res["embedding_dimensions"] if res["embedding_dimensions"] else "Skipped",
    )

    summary_df = pd.DataFrame(
        [
            {
                "Chunk": ch["chunk_id"],
                "Tokens": ch["token_count"],
                "Chars": ch["char_count"],
                "Token Range": f"[{ch['start_token']}..{ch['end_token']})",
                "Char Boundary": f"[{ch['start_char']}..{ch['end_char']})",
                "Overlap Tokens": ch["overlap_tokens"],
                "First 5 Emb Values": (
                    ", ".join(f"{v:.4f}" for v in ch["first_5_embedding_values"])
                    if ch["first_5_embedding_values"]
                    else "n/a"
                ),
            }
            for ch in res["chunks"]
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Chunk": [ch["chunk_id"] for ch in res["chunks"]],
            "Tokens": [ch["token_count"] for ch in res["chunks"]],
        }
    ).set_index("Chunk")
    st.bar_chart(chart_df)

    st.markdown("**Chunk Boundaries & Overlap Inspection**")
    for ch in res["chunks"]:
        title = (
            f"{ch['chunk_id']} | {ch['token_count']} tokens | "
            f"Chars [{ch['start_char']}..{ch['end_char']})"
        )
        with st.expander(title, expanded=(ch["chunk_index"] <= 2)):
            if ch["overlap_preview"]:
                st.info(
                    f"**Overlapping prefix ({ch['overlap_tokens']} tokens shared with previous chunk):** "
                    f"`{ch['overlap_preview']}`"
                )
            st.write(ch["text"])


def _render_compare_tab(doc_text: str) -> None:
    st.subheader("Compare Retrieval Results Across Chunk Sizes")
    st.caption(
        "Test how chunk granularity (e.g., 40 vs. 100 vs. 220 tokens) changes total chunks, "
        "cosine similarity scores, and whether the retrieved passage stays focused or diluted."
    )

    query = st.text_input(
        "Retrieval query to test across chunk sizes",
        value="What B-Tree index and TTL settings improve database and cache latency?",
        key="chunk_compare_query",
    )
    c1, c2, c3, c4 = st.columns(4)
    size_small = c1.number_input("Small size (tokens)", min_value=20, max_value=400, value=40, step=10)
    size_med = c2.number_input("Medium size (tokens)", min_value=20, max_value=400, value=100, step=10)
    size_large = c3.number_input("Large size (tokens)", min_value=20, max_value=500, value=220, step=20)
    top_k = c4.slider("Top-K", min_value=1, max_value=5, value=2, key="chunk_compare_topk")

    if st.button("Compare Chunk Sizes", type="primary"):
        try:
            with st.spinner("Chunking, embedding, and searching each configuration..."):
                comp = compare_chunk_sizes(
                    text=doc_text,
                    query=query,
                    chunk_sizes=[int(size_small), int(size_med), int(size_large)],
                    overlap_ratio=0.2,
                    top_k=top_k,
                )
            st.session_state["chunk_last_compare"] = comp
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    comp = st.session_state.get("chunk_last_compare")
    if not comp:
        return

    metrics_df = pd.DataFrame(
        [
            {
                "Chunk Size (tokens)": item["chunk_size"],
                "Overlap (tokens)": item["chunk_overlap"],
                "Total Chunks": item["total_chunks"],
                "Avg Tokens / Chunk": item["avg_tokens_per_chunk"],
                "Top Cosine Score": item["top_score"],
            }
            for item in comp["comparisons"]
        ]
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    cols = st.columns(len(comp["comparisons"]))
    for col, item in zip(cols, comp["comparisons"]):
        with col:
            st.markdown(
                f"### Size {item['chunk_size']} tok ({item['total_chunks']} chunks)"
            )
            for hit in item["hits"]:
                with st.container(border=True):
                    st.markdown(
                        f"**#{hit['rank']} {hit['chunk_id']}** — Score `{hit['score']:.4f}` "
                        f"({hit['token_count']} tok)"
                    )
                    st.caption(f"Chars [{hit['start_char']}..{hit['end_char']})")
                    st.write(hit["text"])


def _render_learn_tab(doc_text: str) -> None:
    st.subheader("Underlying AI Engineering Concepts: Document Chunking")

    st.markdown(
        """
### Smaller Chunks vs. Larger Chunks Trade-offs
| Dimension | Smaller Chunks (e.g., 40–100 tokens) | Larger Chunks (e.g., 250–500 tokens) |
| :--- | :--- | :--- |
| **Embedding Focus** | High precision—each vector represents one specific fact | Lower specificity—unrelated sentences average together |
| **Context Completeness** | May cut off surrounding rationale, prerequisites, or code context | Preserves full narrative, multi-step explanations, and tables |
| **Index Size & Cost** | More chunks stored in vector DB; more top-K slots needed | Fewer chunks stored; each retrieved chunk consumes more LLM context tokens |

**Why Overlap Matters:** If an answer spans the end of Chunk 1 and start of Chunk 2, a `15–25%` token overlap duplicates the boundary sentences so neither chunk loses the complete thought.

---

### Six-Point Engineering Breakdown
1. **What happens internally?** Raw file bytes (TXT/PDF) are decoded into text, tokenized with `tiktoken`, and sliced with a sliding window `(step = chunk_size - chunk_overlap)` before each chunk is embedded into a `384`-D vector.
2. **Why is this component required?** Embedding models have strict token limits (e.g., 256–512 tokens) and lose accuracy when forced to compress an entire multi-page PDF into one vector.
3. **What is the input?** A raw document (`.txt`/`.pdf`) plus `chunk_size` and `chunk_overlap` hyperparameters.
4. **What is the output?** Ordered chunks with character/token boundary metadata, token counts, and dense embeddings.
5. **What happens if we remove this component?** Long documents exceed model token limits (silent truncation drops the end of the PDF!) or retrieve huge noisy sections that bloat LLM prompt cost.
6. **Where is this used in real-world AI applications?** Every document ingestion pipeline for RAG (LangChain/LlamaIndex splitters, enterprise Confluence/PDF indexing).
        """
    )

    st.divider()
    st.subheader("Interactive Experiment: Observe Dilution vs. Fragmentation")
    if st.button("Run Chunk Size Comparison Experiment (40 vs 120 vs 260 tokens)"):
        try:
            comp = compare_chunk_sizes(
                text=doc_text,
                query="Why does embedding a whole 30-page PDF hurt retrieval precision?",
                chunk_sizes=[40, 120, 260],
                overlap_ratio=0.2,
                top_k=2,
            )
            st.session_state["chunk_exp_res"] = comp
        except BackendAPIError as exc:
            st.error(str(exc))

    exp = st.session_state.get("chunk_exp_res")
    if exp:
        for item in exp["comparisons"]:
            top_hit = item["hits"][0] if item["hits"] else None
            if top_hit:
                st.markdown(
                    f"- **Chunk Size {item['chunk_size']} tokens** ({item['total_chunks']} chunks) → "
                    f"Top Score: `{item['top_score']:.4f}` (`{top_hit['chunk_id']}`, {top_hit['token_count']} tok)"
                )
        st.caption(
            "Takeaway: Notice how the smaller/medium focused chunks typically score higher cosine similarity "
            "on a targeted question than an oversized chunk that mixes multiple topics."
        )


def render() -> None:
    """Render Module 4: Chunking Explorer."""
    st.header("Module 4: Chunking Explorer")
    st.write(
        "Upload TXT or PDF documents, split them with configurable token chunk size and overlap, "
        "inspect boundaries and chunk embeddings, and compare retrieval across chunk sizes."
    )

    doc_text = _render_document_loader()

    tab_split, tab_compare, tab_learn = st.tabs(
        [
            "1. Split & Inspect Chunks",
            "2. Compare Chunk Sizes",
            "3. Learn & Experiment",
        ]
    )

    with tab_split:
        _render_split_tab(doc_text)
    with tab_compare:
        _render_compare_tab(doc_text)
    with tab_learn:
        _render_learn_tab(doc_text)
