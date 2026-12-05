"""Streamlit view for Module 5: Mini RAG Application."""

from typing import Any

import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    get_rag_status,
    run_rag_query,
    upload_document_for_chunking,
)

_PRESET_QUESTIONS: dict[str, str] = {
    "Stateless Auth & Tokens": (
        "How do backend APIs verify user identity without storing session state on the server?"
    ),
    "Database & Cache Scaling": (
        "How do B-Tree indexes and Redis cache-aside work together to reduce query latency?"
    ),
    "Out-of-Scope Test": (
        "What is the best recipe for sourdough pizza dough?"
    ),
}


def _render_pipeline_trace(res: dict[str, Any]) -> None:
    """Render every stage of the RAG pipeline cleanly."""
    st.markdown("### Pipeline Trace")
    st.caption(
        "User Question → Tokenization → Query Embedding → Vector Search → "
        "Top-K Chunks → Context Construction → LLM Prompt → Generated Answer"
    )

    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            tok = res["tokenization"]
            st.markdown(f"**Step 1: Tokenization (`{tok['encoding_name']}`)**")
            st.metric("Question Token Count", tok["token_count"])
            st.code(str(tok["token_ids"]), language="json")

    with s2:
        with st.container(border=True):
            emb = res["query_embedding"]
            st.markdown(f"**Step 2: Query Embedding (`{emb['model_name']}`)**")
            st.metric("Vector Dimensions", emb["dimensions"])
            st.code(", ".join(f"{v:.4f}" for v in emb["first_10_values"]), language="text")

    st.markdown("**Step 3 & 4: Vector Similarity Search & Top-K Retrieved Chunks**")
    chunks = res["retrieved_chunks"]
    if not chunks:
        st.warning("No chunks passed the minimum similarity threshold.")
    else:
        for ch in chunks:
            with st.container(border=True):
                st.markdown(
                    f"**#{ch['rank']} [{ch['source_id']}] {ch['title']}** — "
                    f"Similarity: `{ch['score']:.4f}` | Tokens: `{ch['token_count']}`"
                )
                st.caption(f"Category / Span: `{ch['category']}`")
                st.write(ch["content"])

    st.markdown("**Step 5 & 6: Constructed Context & Final LLM Prompt**")
    st.metric("Total Prompt Token Count", res["prompt_token_count"])
    with st.expander("View Retrieved Context Block", expanded=False):
        st.code(res["constructed_context"], language="text")
    with st.expander("View Complete Final Prompt Sent to LLM", expanded=True):
        st.code(res["final_prompt_text"], language="text")

    st.markdown("**Step 7: Generated Answer & Source References**")
    status = res["llm_status"]
    if status == "generated" and res.get("generated_answer"):
        st.success(res["generated_answer"])
    elif status == "not_configured":
        st.info(
            "No `LLM_API_KEY` is configured in the backend environment. "
            "Retrieval, context construction, and the final LLM prompt above were computed normally "
            "without calling an external LLM."
        )
    else:
        st.error(res.get("llm_error") or "LLM generation failed.")

    if res.get("source_references"):
        st.markdown("**Candidate Source References:**")
        for ref in res["source_references"]:
            st.markdown(f"- `{ref}`")


def _render_rag_tab(status: dict[str, Any]) -> None:
    st.subheader("End-to-End Mini RAG Pipeline")

    if status["llm_configured"]:
        st.success(
            f"Optional LLM configured on backend (`{status['llm_model']}`). "
            "API keys stay strictly on the server."
        )
    else:
        st.info(
            "Running in **Retrieval + Prompt Inspection Mode** (`LLM_API_KEY` is not set). "
            "You can inspect every retrieval score, chunk, and the exact prompt without an API key."
        )

    source_choice = st.radio(
        "Knowledge Source",
        options=["Built-in Knowledge Base (18 docs)", "Custom / Uploaded Document"],
        horizontal=True,
    )
    source_mode = "knowledge_base" if source_choice.startswith("Built-in") else "custom_document"

    custom_text: str | None = None
    chunk_size = 100
    chunk_overlap = 20

    if source_mode == "custom_document":
        uploaded = st.file_uploader(
            "Optional: Upload TXT, MD, or PDF for RAG",
            type=["txt", "md", "pdf"],
            key="rag_file_uploader",
        )
        if "rag_custom_text" not in st.session_state:
            st.session_state["rag_custom_text"] = (
                "Spring Boot services validate JWT tokens at the API gateway using RS256 public keys. "
                "Rate limiting uses a token-bucket policy returning HTTP 429 during traffic bursts."
            )
        if uploaded is not None:
            file_key = f"rag:{uploaded.name}:{uploaded.size}"
            if st.session_state.get("rag_last_file_key") != file_key:
                try:
                    extracted = upload_document_for_chunking(uploaded.name, uploaded.getvalue())
                    st.session_state["rag_custom_text"] = extracted["text"]
                    st.session_state["rag_last_file_key"] = file_key
                    st.success(f"Loaded `{extracted['filename']}` ({extracted['token_count']} tokens).")
                except BackendAPIError as exc:
                    st.error(str(exc))

        custom_text = st.text_area("Custom document text", key="rag_custom_text", height=130)
        cc1, cc2 = st.columns(2)
        chunk_size = cc1.slider("Chunk Size (tokens)", 30, 300, 80, 10, key="rag_chunk_size")
        chunk_overlap = cc2.slider(
            "Chunk Overlap (tokens)",
            0,
            max(0, chunk_size - 10),
            min(15, max(0, chunk_size - 10)),
            5,
            key="rag_chunk_overlap",
        )

    if "rag_question_input" not in st.session_state:
        st.session_state["rag_question_input"] = _PRESET_QUESTIONS["Stateless Auth & Tokens"]

    pcols = st.columns(len(_PRESET_QUESTIONS))
    for col, (label, q_text) in zip(pcols, _PRESET_QUESTIONS.items()):
        if col.button(label, use_container_width=True):
            st.session_state["rag_question_input"] = q_text

    q_col, k_col, s_col = st.columns([3, 1, 1])
    question = q_col.text_input("Ask a question", key="rag_question_input")
    top_k = k_col.slider("Top-K", min_value=1, max_value=8, value=3, key="rag_top_k")
    min_score = s_col.slider("Min Score", min_value=0.0, max_value=0.8, value=0.0, step=0.05)

    if st.button("Run RAG Pipeline", type="primary"):
        try:
            with st.spinner("Running tokenization, embedding, retrieval, and prompt assembly..."):
                res = run_rag_query(
                    question=question,
                    top_k=top_k,
                    source_mode=source_mode,
                    custom_text=custom_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    min_score=min_score,
                )
            st.session_state["rag_last_result"] = res
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    res = st.session_state.get("rag_last_result")
    if res:
        _render_pipeline_trace(res)


def _render_learn_tab() -> None:
    st.subheader("Underlying AI Engineering Concepts: Retrieval-Augmented Generation (RAG)")

    st.markdown(
        """
For a Spring Boot engineer, **RAG** is like a **just-in-time dependency injection of verified facts**
into an LLM prompt at request time—separating **reasoning** (LLM weights) from **knowledge** (vector store).

1. **What happens internally?**
   - Your question is tokenized (`tiktoken`) and embedded (`all-MiniLM-L6-v2`).
   - Vector similarity search retrieves the Top-K matching chunks from the index.
   - Retrieved chunks are formatted with source IDs (`[doc-01]`) into a grounded system + user prompt.
   - If an LLM API key is configured, the LLM generates an answer constrained to that context.
2. **Why is this component required?**
   - Pre-trained LLMs cannot know your private company docs, recent code changes, or internal runbooks, and fine-tuning weights for every doc update is slow and expensive.
3. **What is the input?**
   - A user question, retrieval parameters (`top_k`, similarity threshold), and an indexed corpus of chunks.
4. **What is the output?**
   - Ranked source chunks with similarity scores, the exact assembled prompt, and (when an LLM key is configured) a cited answer.
5. **What happens if we remove this component?**
   - The LLM answers purely from frozen parametric memory—leading to stale answers, missing private facts, and confident hallucinations without citations.
6. **Where is this used in real-world AI applications?**
   - Internal engineering doc copilots, customer-support bots, legal/compliance Q&A, and codebase assistants.
        """
    )

    st.divider()
    st.subheader("Interactive Experiment: Grounded In-Scope vs. Out-of-Scope Query")
    c1, c2 = st.columns(2)
    if c1.button("Run In-Scope Question (JWT Auth)"):
        try:
            st.session_state["rag_exp_res"] = run_rag_query(
                question="How does JWT enable stateless authentication?",
                top_k=2,
            )
        except BackendAPIError as exc:
            st.error(str(exc))
    if c2.button("Run Out-of-Scope Question (Pizza Recipe)"):
        try:
            st.session_state["rag_exp_res"] = run_rag_query(
                question="What is the best recipe for sourdough pizza dough?",
                top_k=2,
            )
        except BackendAPIError as exc:
            st.error(str(exc))

    exp = st.session_state.get("rag_exp_res")
    if exp:
        top_score = exp["retrieved_chunks"][0]["score"] if exp["retrieved_chunks"] else 0.0
        st.metric("Top Retrieved Cosine Similarity", f"{top_score:.4f}")
        for ch in exp["retrieved_chunks"]:
            st.markdown(f"- `[{ch['source_id']}]` **{ch['title']}** (`score={ch['score']:.4f}`)")
        st.caption(
            "Takeaway: Notice how an out-of-scope query produces very low similarity scores (~0.0–0.2). "
            "Setting a `min_score` threshold (e.g., 0.30) prevents injecting irrelevant chunks into the LLM prompt."
        )


def render() -> None:
    """Render Module 5: Mini RAG Application."""
    st.header("Module 5: Mini RAG Application")
    st.write(
        "Trace the complete Retrieval-Augmented Generation pipeline end-to-end: "
        "tokenization, query embedding, cosine similarity retrieval, prompt construction, "
        "and optional LLM answer generation."
    )

    try:
        status = get_rag_status()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    tab_rag, tab_learn = st.tabs(["1. RAG Pipeline", "2. Learn & Experiment"])
    with tab_rag:
        _render_rag_tab(status)
    with tab_learn:
        _render_learn_tab()
