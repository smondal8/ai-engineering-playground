"""Streamlit view for Module 1: Tokenization Explorer."""

import html
import json
from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    compare_sentences,
    decode_token_ids,
    encode_text,
    list_encodings,
)

_TOKEN_PILL_COLORS = [
    "#dbeafe",
    "#dcfce7",
    "#fef3c7",
    "#fce7f3",
    "#ede9fe",
    "#ffedd5",
]

_ILLUSTRATIVE_PRICING_PRESETS: dict[str, tuple[float, float]] = {
    "Illustrative Small Model ($0.15 / $0.60 per 1M)": (0.15, 0.60),
    "Illustrative Mid Model ($2.50 / $10.00 per 1M)": (2.50, 10.00),
    "Illustrative Reasoning Model ($15.00 / $60.00 per 1M)": (15.00, 60.00),
    "Custom": (0.15, 0.60),
}

_SAMPLE_INPUTS: dict[str, str] = {
    "Spring Boot & Angular": (
        "In Spring Boot, @RestController exposes REST endpoints consumed by an Angular HttpClient service."
    ),
    "Rare & Compound Words": (
        "Superconductivity and antidisestablishmentarianism split into multiple BPE subword tokens."
    ),
    "Java CamelCase Identifiers": (
        "AbstractSingletonProxyFactoryBean bean = applicationContext.getBean(TransactionSynchronizationManager.class);"
    ),
    "Emojis & UTF-8 Bytes": (
        "Hello 🚀 AI Engineering! Café, naïve, and 日本語 show UTF-8 multi-byte token splits."
    ),
}


def _render_token_pills(tokens: list[dict[str, Any]]) -> None:
    """Render color-coded visual token spans with safe HTML escaping."""
    spans: list[str] = []
    for tok in tokens:
        color = _TOKEN_PILL_COLORS[tok["index"] % len(_TOKEN_PILL_COLORS)]
        label = html.escape(tok["display_text"]).replace("\n", "<br>")
        title = html.escape(
            f"Index: {tok['index']} | ID: {tok['token_id']} | Bytes: {tok['byte_length']} ({tok['hex_bytes']})"
        )
        spans.append(
            f'<span title="{title}" style="background-color:{color}; color:#111827; '
            f'padding:4px 9px; margin:3px; border-radius:6px; border:1px solid #cbd5e1; '
            f'display:inline-block; font-family:monospace; font-size:1.08rem;">'
            f'{label}<sub style="color:#475569; margin-left:5px; font-size:0.78em;">{tok["token_id"]}</sub></span>'
        )
    st.markdown(
        f'<div style="line-height:2.5; padding:14px; background:#f8fafc; '
        f'border-radius:8px; border:1px solid #e2e8f0;">{"".join(spans)}</div>',
        unsafe_allow_html=True,
    )


def _parse_token_ids(raw_input: str) -> list[int]:
    """Parse comma-separated or JSON-array token IDs into a list of integers."""
    cleaned = raw_input.strip()
    if not cleaned:
        raise ValueError("Please enter at least one integer token ID.")
    if cleaned.startswith("["):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in parsed):
            raise ValueError("JSON input must be a list of integers, e.g. [9906, 1917].")
        return parsed

    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise ValueError("Please enter at least one integer token ID.")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError("Token IDs must be integers separated by commas, e.g. 9906, 1917, 0.") from exc


def _render_encode_tab(encoding_name: str) -> None:
    st.subheader("Encode Text & Inspect Tokens")

    if "tok_input_text" not in st.session_state:
        st.session_state["tok_input_text"] = _SAMPLE_INPUTS["Spring Boot & Angular"]

    preset_cols = st.columns(len(_SAMPLE_INPUTS))
    for col, (label, sample_text) in zip(preset_cols, _SAMPLE_INPUTS.items()):
        if col.button(label, use_container_width=True):
            st.session_state["tok_input_text"] = sample_text

    text = st.text_area(
        "Enter text to tokenize",
        key="tok_input_text",
        height=120,
        placeholder="Type any sentence, Java code, JSON payload, or multilingual text...",
    )

    with st.expander("Illustrative LLM Cost Settings (Configurable)", expanded=False):
        st.caption(
            "Note: Pricing below is illustrative and configurable for educational estimation. "
            "Actual provider pricing varies by model and changes over time."
        )
        preset_name = st.selectbox(
            "Pricing profile",
            options=list(_ILLUSTRATIVE_PRICING_PRESETS.keys()),
            index=0,
        )
        default_in, default_out = _ILLUSTRATIVE_PRICING_PRESETS[preset_name]
        pcol1, pcol2 = st.columns(2)
        input_price = pcol1.number_input(
            "Input price ($ per 1M tokens)",
            min_value=0.0,
            value=default_in,
            step=0.05,
            format="%.4f",
        )
        output_price = pcol2.number_input(
            "Output price ($ per 1M tokens)",
            min_value=0.0,
            value=default_out,
            step=0.05,
            format="%.4f",
        )

    if st.button("Tokenize Text", type="primary"):
        try:
            result = encode_text(
                text=text,
                encoding_name=encoding_name,
                input_price_per_1m_usd=input_price,
                output_price_per_1m_usd=output_price,
            )
            st.session_state["tok_last_result"] = result
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    result = st.session_state.get("tok_last_result")
    if not result:
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Token Count", result["token_count"])
    m2.metric("Characters", result["char_count"])
    m3.metric("Words", result["word_count"])
    m4.metric("Chars / Token", result["chars_per_token"])

    st.markdown("**Token Breakdown (spaces shown as `·`, newlines as `↵`, subscripts = Token ID)**")
    _render_token_pills(result["tokens"])

    st.markdown("**Token IDs**")
    st.code(str(result["token_ids"]), language="json")

    id_col1, id_col2 = st.columns([3, 1])
    id_col1.caption(
        f"Round-trip decode check (`decode(encode(text)) == text`): "
        f"**{'Exact Match' if result['round_trip_matches'] else 'Mismatch'}**"
    )
    if id_col2.button("Send IDs to Decoder Tab"):
        st.session_state["decode_ids_input"] = ", ".join(str(i) for i in result["token_ids"])
        st.success("Copied token IDs into the 'Decode Token IDs' tab.")

    st.markdown("**Per-Token Table**")
    df = pd.DataFrame(result["tokens"])[
        ["index", "token_id", "display_text", "byte_length", "hex_bytes", "is_partial_utf8"]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("**Why Were Words Split Into Multiple Tokens?**")
    split_words = result.get("split_words", [])
    if split_words:
        st.info(
            "Byte-Pair Encoding (BPE) keeps frequent words as single tokens (`Spring`, `REST`), "
            "while rare words, compound words, camelCase identifiers, punctuation, or non-ASCII bytes "
            "are split into smaller subword pieces seen during tokenizer training."
        )
        split_df = pd.DataFrame(
            [
                {
                    "Word": item["word"],
                    "Sub-token Count": item["token_count"],
                    "Subword Pieces": " | ".join(repr(p) for p in item["pieces"]),
                    "Token IDs": str(item["token_ids"]),
                }
                for item in split_words
            ]
        )
        st.dataframe(split_df, use_container_width=True, hide_index=True)
    else:
        st.success(
            "Every standalone word in this input mapped to a single token (note: in full text, "
            "leading spaces often merge into the following word token)."
        )

    st.markdown("**Approximate LLM Token Cost (Illustrative Pricing)**")
    cost = result["cost_estimate"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("1 Input Request", f"${cost['single_input_cost_usd']:.8f}")
    c2.metric("1 Output (Same Len)", f"${cost['single_output_cost_same_len_usd']:.8f}")
    c3.metric("1,000 Input Requests", f"${cost['input_cost_1k_requests_usd']:.6f}")
    c4.metric("100,000 Input Requests", f"${cost['input_cost_100k_requests_usd']:.4f}")


def _render_decode_tab(encoding_name: str) -> None:
    st.subheader("Decode Token IDs Back to Text")
    st.caption(
        "Paste comma-separated integers or a JSON array of token IDs to reconstruct the exact UTF-8 text."
    )

    if "decode_ids_input" not in st.session_state:
        st.session_state["decode_ids_input"] = "9906, 1917, 0"

    raw_ids = st.text_input(
        "Token IDs (comma-separated or JSON list)",
        key="decode_ids_input",
    )

    if st.button("Decode Tokens", type="primary"):
        try:
            parsed_ids = _parse_token_ids(raw_ids)
            decoded = decode_token_ids(token_ids=parsed_ids, encoding_name=encoding_name)
            st.session_state["tok_last_decode"] = decoded
        except (ValueError, json.JSONDecodeError, BackendAPIError) as exc:
            st.error(str(exc))
            return

    decoded = st.session_state.get("tok_last_decode")
    if decoded:
        st.markdown("**Decoded Text**")
        st.code(decoded["decoded_text"], language="text")
        st.metric("Decoded Token Count", decoded["token_count"])
        _render_token_pills(decoded["tokens"])


def _render_compare_tab(encoding_name: str) -> None:
    st.subheader("Compare Token Counts Between Sentences")
    st.caption(
        "Compare how phrasing, formatting (e.g., JSON vs prose), code identifiers, or language affect token usage and cost."
    )

    col1, col2 = st.columns(2)
    text_a = col1.text_area(
        "Text 1",
        value="Please summarize the Spring Boot user authentication architecture in three bullet points.",
        height=110,
        key="compare_text_1",
    )
    text_b = col2.text_area(
        "Text 2",
        value='{"instruction":"summarize","topic":"Spring Boot user authentication architecture","format":"3 bullets"}',
        height=110,
        key="compare_text_2",
    )
    text_c = st.text_area(
        "Text 3 (optional)",
        value="",
        height=80,
        key="compare_text_3",
        placeholder="Leave blank to compare only Text 1 and Text 2.",
    )

    if st.button("Compare Tokenization", type="primary"):
        texts = [text_a, text_b]
        if text_c.strip():
            texts.append(text_c)
        try:
            comp = compare_sentences(
                texts=texts,
                encoding_name=encoding_name,
                input_price_per_1m_usd=0.15,
            )
            st.session_state["tok_last_compare"] = comp
        except BackendAPIError as exc:
            st.error(str(exc))
            return

    comp = st.session_state.get("tok_last_compare")
    if not comp:
        return

    s1, s2, s3 = st.columns(3)
    s1.metric("Most Compact", f"{comp['most_compact_label']} ({comp['min_tokens']} tokens)")
    s2.metric("Largest", f"{comp['most_expensive_label']} ({comp['max_tokens']} tokens)")
    s3.metric("Token Delta", f"{comp['token_delta']} tokens")

    summary_df = pd.DataFrame(
        [
            {
                "Label": item["label"],
                "Tokens": item["token_count"],
                "Characters": item["char_count"],
                "Words": item["word_count"],
                "Chars/Token": item["chars_per_token"],
                "Illustrative Input Cost ($)": f"${item['single_input_cost_usd']:.8f}",
            }
            for item in comp["results"]
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Label": [item["label"] for item in comp["results"]],
            "Tokens": [item["token_count"] for item in comp["results"]],
        }
    ).set_index("Label")
    st.bar_chart(chart_df)

    for item in comp["results"]:
        st.markdown(f"**{item['label']} ({item['token_count']} tokens)**")
        _render_token_pills(item["tokens"])


def _render_learn_tab(encoding_name: str) -> None:
    st.subheader("Underlying AI Engineering Concepts: Tokenization")

    st.markdown(
        """
For a Java/Spring Boot developer, think of a **tokenizer** like a deterministic compiler lexer/encoder
that converts arbitrary Unicode strings into integer indices for an LLM's vocabulary table.

1. **What happens internally?**
   - Text is first converted into **UTF-8 bytes** and split into coarse pre-tokens using regex rules (separating punctuation, whitespace, numbers, and words).
   - **Byte-Pair Encoding (BPE)** iteratively merges the most frequent adjacent byte/symbol pairs learned during tokenizer training until no more merges apply.
   - Each final subword piece maps to an integer **Token ID** in the vocabulary (e.g., `0` to `100,276` for `cl100k_base`).
2. **Why is this component required?**
   - Neural networks cannot multiply strings directly. An LLM's first layer is an **embedding lookup matrix** of shape `[vocab_size, embedding_dim]`. Token IDs are the exact row indices into that matrix.
3. **What is the input?**
   - A raw text string (prompt, code, JSON, document chunk) and a named encoding table (e.g., `cl100k_base`).
4. **What is the output?**
   - An ordered list of integer Token IDs (`list[int]`), which can also be decoded losslessly back into the original text.
5. **What happens if we remove this component?**
   - Without subword tokenization, the model would either fail to handle unseen words (word-level vocabulary OOV problem) or operate on raw characters/bytes (making sequences ~4x longer and Transformer attention $O(N^2)$ ~16x more expensive).
6. **Where is this used in real-world AI applications?**
   - **Context window enforcement** (ensuring prompt + retrieved RAG chunks + output fit inside model limits).
   - **Cost estimation & billing** (LLM APIs charge per input/output token, not per character).
   - **Chunking in RAG** (splitting documents by token count rather than arbitrary character counts).
        """
    )

    st.divider()
    st.subheader("Interactive Experiments (Live Computations)")
    st.caption("Click any experiment below to run real BPE tokenization against the FastAPI backend.")

    experiments = [
        (
            "Experiment 1: Leading Space Effect ('hello' vs ' hello')",
            ["hello", " hello", "Hello", "HELLO"],
            "Notice how `' hello'` is often 1 token including its leading space, whereas `'HELLO'` may split differently because uppercase tokens are rarer.",
        ),
        (
            "Experiment 2: Why LLMs Struggle With Digit Arithmetic",
            ["2026", "20261205", "123456789"],
            "BPE chunks digits into 1-3 digit groups inconsistently (e.g., '123','456','789'), unlike human base-10 place value.",
        ),
        (
            "Experiment 3: Pretty JSON vs Compact JSON Token Overhead",
            [
                '{\n  "service": "auth",\n  "status": "UP",\n  "port": 8080\n}',
                '{"service":"auth","status":"UP","port":8080}',
            ],
            "Indentation and newlines add extra tokens—something to watch when sending large structured payloads to an LLM.",
        ),
    ]

    for idx, (title, texts, takeaway) in enumerate(experiments):
        with st.expander(title, expanded=(idx == 0)):
            if st.button(f"Run {title.split(':')[0]}", key=f"exp_btn_{idx}"):
                try:
                    comp = compare_sentences(
                        texts=texts,
                        encoding_name=encoding_name,
                        input_price_per_1m_usd=0.15,
                    )
                    st.session_state[f"exp_res_{idx}"] = comp
                except BackendAPIError as exc:
                    st.error(str(exc))

            comp = st.session_state.get(f"exp_res_{idx}")
            if comp:
                for item in comp["results"]:
                    st.markdown(
                        f"- `{item['text']}` → **{item['token_count']} token(s)** | IDs: `{item['token_ids']}`"
                    )
                    _render_token_pills(item["tokens"])
                st.caption(f"Takeaway: {takeaway}")


def render() -> None:
    """Render Module 1: Tokenization Explorer."""
    st.header("Module 1: Tokenization Explorer")
    st.write(
        "Inspect how real LLM subword tokenizers (`tiktoken` BPE) split text into tokens, "
        "map them to integer IDs, decode them back, and drive API token costs."
    )

    try:
        encodings = list_encodings()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    encoding_map = {item["name"]: item for item in encodings}
    selected_encoding = st.selectbox(
        "Active Tokenizer Encoding",
        options=list(encoding_map.keys()),
        index=0,
        help="Different LLM families use different BPE vocabularies.",
    )
    info = encoding_map[selected_encoding]
    st.info(
        f"**Encoding:** `{info['name']}` | **Vocabulary Size:** `{info['vocab_size']:,}` tokens | "
        f"{info['description']}"
    )

    tab_encode, tab_decode, tab_compare, tab_learn = st.tabs(
        [
            "1. Encode & Breakdown",
            "2. Decode Token IDs",
            "3. Compare Sentences",
            "4. Learn & Experiment",
        ]
    )

    with tab_encode:
        _render_encode_tab(selected_encoding)
    with tab_decode:
        _render_decode_tab(selected_encoding)
    with tab_compare:
        _render_compare_tab(selected_encoding)
    with tab_learn:
        _render_learn_tab(selected_encoding)
