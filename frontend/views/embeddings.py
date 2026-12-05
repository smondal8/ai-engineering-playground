"""Streamlit view for Module 2: Embedding Explorer."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    analyze_embeddings,
    pairwise_similarity,
)

_DEFAULT_SENTENCES = "\n".join(
    [
        "Spring Boot simplifies building production-grade Java REST APIs.",
        "FastAPI makes it easy to build typed Python web services.",
        "Angular uses TypeScript services and dependency injection for frontend apps.",
        "How do I bake a chocolate sponge cake at home?",
        "Preheat the oven and whisk flour, cocoa powder, and eggs together.",
        "Authentication tokens expire after 15 minutes for security.",
    ]
)

_EXPERIMENT_PRESETS: dict[str, tuple[list[str], str]] = {
    "Experiment 1: Synonyms vs Different Topics": (
        [
            "The database query timed out under heavy load.",
            "SQL execution exceeded the latency threshold due to high traffic.",
            "The cat slept peacefully on the warm windowsill.",
        ],
        "Notice how Sentence 1 & 2 share almost no keywords ('database/query' vs 'SQL/execution/latency') yet have high cosine similarity because they share meaning.",
    ),
    "Experiment 2: Polysemy ('bank' in finance vs river)": (
        [
            "I deposited my paycheck at the local bank before 5 PM.",
            "The financial institution accepted my check this afternoon.",
            "Wildflowers grew along the muddy river bank after the rain.",
        ],
        "Contextual transformer embeddings disambiguate 'bank' using surrounding words—unlike static bag-of-words counts.",
    ),
    "Experiment 3: Backend vs Frontend vs Baking": (
        [
            "Spring Boot dependency injection wires @Service beans automatically.",
            "Angular injects services into components via constructor parameters.",
            "Mix sugar and butter until light and fluffy.",
        ],
        "Both Spring Boot and Angular share the architectural concept of dependency injection, clustering closer to each other than to baking.",
    ),
}


def _plot_similarity_heatmap(matrix: list[list[float]], labels: list[str]) -> plt.Figure:
    """Create a Matplotlib annotated heatmap for the N x N cosine similarity matrix."""
    arr = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    im = ax.imshow(arr, cmap="YlGnBu", vmin=-0.1, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_title("Cosine Similarity Matrix", fontsize=13)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            text_color = "white" if val > 0.55 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=11)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _plot_2d_projection(
    points_2d: list[dict[str, Any]],
    variance_ratio: list[float],
) -> plt.Figure:
    """Create a Matplotlib 2D scatter plot of PCA-projected sentence embeddings."""
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    xs = [p["x"] for p in points_2d]
    ys = [p["y"] for p in points_2d]

    ax.scatter(xs, ys, s=130, color="#2563eb", edgecolors="#0f172a", zorder=3)
    for pt in points_2d:
        short_text = pt["sentence"][:34] + ("..." if len(pt["sentence"]) > 34 else "")
        ax.annotate(
            f"{pt['label']}: {short_text}",
            (pt["x"], pt["y"]),
            textcoords="offset points",
            xytext=(7, 7),
            fontsize=10.5,
        )

    var_x = f"{variance_ratio[0] * 100:.1f}%" if len(variance_ratio) >= 1 else "n/a"
    var_y = f"{variance_ratio[1] * 100:.1f}%" if len(variance_ratio) >= 2 else "0.0%"
    ax.axhline(0, color="#cbd5e1", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#cbd5e1", linewidth=0.8, zorder=1)
    ax.set_xlabel(f"PC1 ({var_x} variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var_y} variance)", fontsize=11)
    ax.set_title("2D PCA Projection of 384D Embeddings", fontsize=13)
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    fig.tight_layout()
    return fig


def _render_batch_tab() -> None:
    st.subheader("Multi-Sentence Embedding & 2D Space Explorer")

    if "emb_sentences_input" not in st.session_state:
        st.session_state["emb_sentences_input"] = _DEFAULT_SENTENCES

    raw_text = st.text_area(
        "Enter 2 to 20 sentences (one sentence per line)",
        key="emb_sentences_input",
        height=170,
    )

    if st.button("Generate Embeddings & Analyze", type="primary"):
        sentences = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if len(sentences) < 2:
            st.error("Please enter at least 2 non-empty lines (one sentence per line).")
            return
        try:
            with st.spinner("Encoding sentences with all-MiniLM-L6-v2..."):
                res = analyze_embeddings(sentences)
            st.session_state["emb_last_analysis"] = res
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    res = st.session_state.get("emb_last_analysis")
    if not res:
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Embedding Model", res["model_name"])
    m2.metric("Vector Dimensions", res["dimensions"])
    m3.metric("Sentences Embedded", len(res["sentences"]))

    best = res["most_similar_pair"]
    worst = res["least_similar_pair"]
    p1, p2 = st.columns(2)
    p1.success(
        f"**Most Similar ({best['label_a']} ↔ {best['label_b']}): "
        f"{best['cosine_similarity']:.4f}**\n\n"
        f"- {best['sentence_a']}\n- {best['sentence_b']}"
    )
    p2.warning(
        f"**Least Similar ({worst['label_a']} ↔ {worst['label_b']}): "
        f"{worst['cosine_similarity']:.4f}**\n\n"
        f"- {worst['sentence_a']}\n- {worst['sentence_b']}"
    )

    st.markdown("**First 10 Vector Values & L2 Norm per Sentence**")
    vec_df = pd.DataFrame(
        [
            {
                "Label": item["label"],
                "Sentence": item["sentence"],
                "Dims": item["dimensions"],
                "L2 Norm": item["l2_norm"],
                "First 10 Values": ", ".join(f"{v:.4f}" for v in item["first_10_values"]),
            }
            for item in res["sentences"]
        ]
    )
    st.dataframe(vec_df, use_container_width=True, hide_index=True)

    labels = [item["label"] for item in res["sentences"]]
    col_heat, col_pca = st.columns(2)

    with col_heat:
        st.markdown("**Cosine Similarity Matrix**")
        fig_heat = _plot_similarity_heatmap(res["similarity_matrix"], labels)
        st.pyplot(fig_heat)
        plt.close(fig_heat)

    with col_pca:
        st.markdown("**2D Embedding Visualization (PCA)**")
        fig_pca = _plot_2d_projection(res["points_2d"], res["pca_explained_variance_ratio"])
        st.pyplot(fig_pca)
        plt.close(fig_pca)
        st.caption(
            "Note: PCA compresses 384 dimensions down to 2 axes so humans can visualize clustering; "
            "distances in full 384D space are exact."
        )

    st.markdown("**Raw Similarity Matrix Table**")
    sim_df = pd.DataFrame(res["similarity_matrix"], index=labels, columns=labels)
    st.dataframe(sim_df, use_container_width=True)


def _render_pairwise_tab() -> None:
    st.subheader("Pairwise Cosine Similarity Calculator")
    col1, col2 = st.columns(2)
    sent_a = col1.text_input(
        "Sentence A",
        value="How do I configure authentication in Spring Boot?",
        key="pair_sent_a",
    )
    sent_b = col2.text_input(
        "Sentence B",
        value="Setting up JWT security for Java REST APIs",
        key="pair_sent_b",
    )

    if st.button("Compute Pairwise Similarity", type="primary"):
        try:
            res = pairwise_similarity(sent_a, sent_b)
            st.session_state["emb_last_pairwise"] = res
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    res = st.session_state.get("emb_last_pairwise")
    if not res:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cosine Similarity", f"{res['cosine_similarity']:.4f}")
    c2.metric("Dot Product (unit norm)", f"{res['dot_product']:.4f}")
    c3.metric("Euclidean Distance", f"{res['euclidean_distance']:.4f}")
    c4.metric("Dimensions", res["dimensions"])

    st.caption(
        "Because `all-MiniLM-L6-v2` outputs are L2-normalized (`||v|| = 1`), "
        "cosine similarity equals the dot product: `cos(θ) = A · B`."
    )

    comp_df = pd.DataFrame(
        {
            "Dimension": [f"d[{i}]" for i in range(10)],
            "Sentence A": res["first_10_a"],
            "Sentence B": res["first_10_b"],
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)


def _render_learn_tab() -> None:
    st.subheader("Underlying AI Engineering Concepts: Embeddings")

    st.markdown(
        """
### Key Conceptual Distinctions
- **What do embeddings represent?** Dense floating-point coordinates (e.g., 384 floats in `all-MiniLM-L6-v2`) in a learned semantic vector space where direction encodes meaning.
- **Token IDs vs. Embeddings:** Token IDs (`9906`) are arbitrary integer dictionary keys—ID `9907` is not semantically closer to `9906` than `54000`. Embeddings are continuous vectors where geometric closeness reflects semantic relatedness.
- **Token Embeddings vs. Sentence Embeddings:** A token embedding represents one subword token (and in Transformers is context-adjusted per layer). A **sentence embedding** pools those contextual token vectors (typically via mean pooling + L2 normalization) into one fixed-size vector representing the whole sentence.
- **Why do semantically similar sentences have similar vectors?** Contrastive training pulls paraphrases/Q&A pairs together and pushes unrelated sentences apart, so sentences expressing the same intent point in nearly the same direction (high cosine similarity).

---

### Six-Point Engineering Breakdown
1. **What happens internally?** Text is tokenized into WordPiece tokens, passed through a 6-layer MiniLM Transformer encoder, mean-pooled across non-padding tokens, and L2-normalized into a 384-D unit vector.
2. **Why is this component required?** Exact string/SQL `LIKE` matching fails when users phrase questions differently ("timeout" vs "exceeded latency"). Embeddings enable meaning-based comparison.
3. **What is the input?** One or more strings (sentences, queries, or document chunks).
4. **What is the output?** A `float32` vector of fixed dimension (`384` for `all-MiniLM-L6-v2`), regardless of whether the input has 3 words or 100 words.
5. **What happens if we remove this component?** Semantic search and RAG collapse back to brittle keyword matching (TF-IDF/BM25), missing synonyms and paraphrases.
6. **Where is this used in real-world AI applications?** Vector databases (pgvector, Qdrant, Pinecone), RAG retrieval, semantic caching, duplicate-ticket detection, and recommendation engines.
        """
    )

    st.divider()
    st.subheader("Interactive Experiments (Live Vector Computations)")

    for idx, (title, (sentences, takeaway)) in enumerate(_EXPERIMENT_PRESETS.items()):
        with st.expander(title, expanded=(idx == 0)):
            for s_idx, sent in enumerate(sentences, start=1):
                st.markdown(f"- **S{s_idx}:** {sent}")
            if st.button(f"Run {title.split(':')[0]}", key=f"emb_exp_btn_{idx}"):
                try:
                    res = analyze_embeddings(sentences)
                    st.session_state[f"emb_exp_res_{idx}"] = res
                except BackendAPIError as exc:
                    st.error(str(exc))

            res = st.session_state.get(f"emb_exp_res_{idx}")
            if res:
                labels = [item["label"] for item in res["sentences"]]
                fig = _plot_similarity_heatmap(res["similarity_matrix"], labels)
                st.pyplot(fig)
                plt.close(fig)
                st.caption(f"Takeaway: {takeaway}")


def render() -> None:
    """Render Module 2: Embedding Explorer."""
    st.header("Module 2: Embedding Explorer")
    st.write(
        "Convert text into real 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`, "
        "inspect vector values, compute cosine similarity matrices, and visualize meaning in 2D."
    )

    tab_batch, tab_pair, tab_learn = st.tabs(
        [
            "1. Multi-Sentence & 2D Explorer",
            "2. Pairwise Similarity",
            "3. Learn & Experiment",
        ]
    )

    with tab_batch:
        _render_batch_tab()
    with tab_pair:
        _render_pairwise_tab()
    with tab_learn:
        _render_learn_tab()
