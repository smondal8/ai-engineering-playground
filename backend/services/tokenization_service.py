"""Tokenization service powered by tiktoken (BPE subword tokenization)."""

from functools import lru_cache
import re

import tiktoken

from backend.schemas.tokenization import (
    ComparedTextResult,
    CompareResponse,
    CostEstimate,
    DecodeResponse,
    EncodingInfo,
    SplitWordExample,
    TokenizeResponse,
    TokenPiece,
)

SUPPORTED_ENCODINGS: dict[str, str] = {
    "cl100k_base": "Used by GPT-4, GPT-3.5-turbo, and text-embedding-3 models (~100k BPE vocab).",
    "o200k_base": "Used by GPT-4o and o1/o3 models (~200k BPE vocab, more compact on code/multilingual).",
    "p50k_base": "Used by older Codex / text-davinci-002/003 models (~50k BPE vocab).",
    "r50k_base": "Used by GPT-2 / GPT-3 davinci base models (~50k BPE vocab).",
}


@lru_cache(maxsize=8)
def get_encoding(encoding_name: str) -> tiktoken.Encoding:
    """Load and cache a supported tiktoken BPE encoding."""
    if encoding_name not in SUPPORTED_ENCODINGS:
        valid = ", ".join(SUPPORTED_ENCODINGS.keys())
        raise ValueError(
            f"Unsupported tokenizer encoding '{encoding_name}'. Supported encodings: {valid}."
        )
    return tiktoken.get_encoding(encoding_name)


def list_supported_encodings() -> list[EncodingInfo]:
    """Return metadata for all supported tokenizer encodings."""
    infos: list[EncodingInfo] = []
    for name, description in SUPPORTED_ENCODINGS.items():
        enc = get_encoding(name)
        infos.append(
            EncodingInfo(
                name=name,
                vocab_size=enc.n_vocab,
                description=description,
            )
        )
    return infos


def _validate_non_empty_text(text: str, field_name: str = "Input text") -> None:
    if not text or not text.strip():
        raise ValueError(f"{field_name} must not be empty.")


def _validate_prices(input_price_per_1m: float, output_price_per_1m: float = 0.0) -> None:
    if input_price_per_1m < 0 or output_price_per_1m < 0:
        raise ValueError("Illustrative token prices must be non-negative.")


def _format_display_text(raw_text: str) -> str:
    """Render whitespace visibly so leading spaces and newlines are easy to spot."""
    return (
        raw_text.replace(" ", "·")
        .replace("\n", "↵\n")
        .replace("\t", "→")
    )


def _build_token_pieces(
    encoding: tiktoken.Encoding,
    token_ids: list[int],
) -> list[TokenPiece]:
    """Decode each token ID individually into its UTF-8 text and raw byte metadata."""
    pieces: list[TokenPiece] = []
    for index, token_id in enumerate(token_ids):
        raw_bytes = encoding.decode_single_token_bytes(token_id)
        try:
            decoded_piece = raw_bytes.decode("utf-8", errors="strict")
            is_partial_utf8 = False
        except UnicodeDecodeError:
            decoded_piece = raw_bytes.decode("utf-8", errors="replace")
            is_partial_utf8 = True

        pieces.append(
            TokenPiece(
                index=index,
                token_id=token_id,
                text=decoded_piece,
                display_text=_format_display_text(decoded_piece),
                byte_length=len(raw_bytes),
                hex_bytes=raw_bytes.hex(" "),
                is_partial_utf8=is_partial_utf8,
            )
        )
    return pieces


def _compute_cost_estimate(
    token_count: int,
    input_price_per_1m_usd: float,
    output_price_per_1m_usd: float,
) -> CostEstimate:
    """Calculate illustrative API cost metrics from token count and per-1M pricing."""
    single_input = (token_count / 1_000_000) * input_price_per_1m_usd
    single_output = (token_count / 1_000_000) * output_price_per_1m_usd
    return CostEstimate(
        input_price_per_1m_usd=input_price_per_1m_usd,
        output_price_per_1m_usd=output_price_per_1m_usd,
        single_input_cost_usd=round(single_input, 8),
        single_output_cost_same_len_usd=round(single_output, 8),
        input_cost_1k_requests_usd=round(single_input * 1_000, 6),
        input_cost_100k_requests_usd=round(single_input * 100_000, 4),
    )


def _find_split_words(
    text: str,
    encoding: tiktoken.Encoding,
    max_examples: int = 10,
) -> list[SplitWordExample]:
    """Identify distinct words in text that BPE splits into multiple subword tokens."""
    seen: set[str] = set()
    examples: list[SplitWordExample] = []
    for match in re.finditer(r"\S+", text):
        word = match.group(0)
        if word in seen:
            continue
        seen.add(word)
        word_ids = encoding.encode(word, disallowed_special=())
        if len(word_ids) > 1:
            word_pieces = [
                encoding.decode_single_token_bytes(tid).decode("utf-8", errors="replace")
                for tid in word_ids
            ]
            examples.append(
                SplitWordExample(
                    word=word,
                    token_count=len(word_ids),
                    pieces=word_pieces,
                    token_ids=word_ids,
                )
            )
            if len(examples) >= max_examples:
                break
    return examples


def tokenize_text(
    text: str,
    encoding_name: str = "cl100k_base",
    input_price_per_1m_usd: float = 0.15,
    output_price_per_1m_usd: float = 0.60,
) -> TokenizeResponse:
    """Encode text using tiktoken BPE and return breakdown, metrics, and cost estimate."""
    _validate_non_empty_text(text)
    _validate_prices(input_price_per_1m_usd, output_price_per_1m_usd)

    encoding = get_encoding(encoding_name)
    token_ids = encoding.encode(text, disallowed_special=())
    decoded_text = encoding.decode(token_ids)
    tokens = _build_token_pieces(encoding, token_ids)

    token_count = len(token_ids)
    char_count = len(text)
    word_count = len(text.split())
    chars_per_token = round(char_count / token_count, 2) if token_count else 0.0

    return TokenizeResponse(
        encoding_name=encoding_name,
        vocab_size=encoding.n_vocab,
        text=text,
        decoded_text=decoded_text,
        round_trip_matches=(decoded_text == text),
        token_ids=token_ids,
        tokens=tokens,
        token_count=token_count,
        char_count=char_count,
        word_count=word_count,
        chars_per_token=chars_per_token,
        split_words=_find_split_words(text, encoding),
        cost_estimate=_compute_cost_estimate(
            token_count=token_count,
            input_price_per_1m_usd=input_price_per_1m_usd,
            output_price_per_1m_usd=output_price_per_1m_usd,
        ),
    )


def decode_tokens(
    token_ids: list[int],
    encoding_name: str = "cl100k_base",
) -> DecodeResponse:
    """Decode a list of BPE token IDs back into text."""
    if not token_ids:
        raise ValueError("Token ID list must not be empty.")

    encoding = get_encoding(encoding_name)
    invalid_ids = [tid for tid in token_ids if tid < 0 or tid >= encoding.n_vocab]
    if invalid_ids:
        raise ValueError(
            f"Invalid token ID(s) {invalid_ids} for encoding '{encoding_name}'. "
            f"Valid range is 0 to {encoding.n_vocab - 1}."
        )

    try:
        decoded_text = encoding.decode(token_ids)
    except KeyError as exc:
        detail = exc.args[0] if exc.args else str(exc)
        raise ValueError(
            f"Unmapped token ID in '{encoding_name}': {detail}."
        ) from exc

    tokens = _build_token_pieces(encoding, token_ids)
    return DecodeResponse(
        encoding_name=encoding_name,
        token_ids=token_ids,
        token_count=len(token_ids),
        decoded_text=decoded_text,
        tokens=tokens,
    )


def compare_texts(
    texts: list[str],
    encoding_name: str = "cl100k_base",
    input_price_per_1m_usd: float = 0.15,
) -> CompareResponse:
    """Compare token counts, ratios, and costs across two or more texts."""
    if len(texts) < 2:
        raise ValueError("Provide at least two texts to compare.")
    _validate_prices(input_price_per_1m_usd)

    results: list[ComparedTextResult] = []
    for idx, text in enumerate(texts, start=1):
        _validate_non_empty_text(text, field_name=f"Text #{idx}")
        res = tokenize_text(
            text=text,
            encoding_name=encoding_name,
            input_price_per_1m_usd=input_price_per_1m_usd,
        )
        results.append(
            ComparedTextResult(
                label=f"Text {idx}",
                text=text,
                token_count=res.token_count,
                char_count=res.char_count,
                word_count=res.word_count,
                chars_per_token=res.chars_per_token,
                token_ids=res.token_ids,
                tokens=res.tokens,
                single_input_cost_usd=res.cost_estimate.single_input_cost_usd,
            )
        )

    min_item = min(results, key=lambda r: r.token_count)
    max_item = max(results, key=lambda r: r.token_count)

    return CompareResponse(
        encoding_name=encoding_name,
        results=results,
        min_tokens=min_item.token_count,
        max_tokens=max_item.token_count,
        token_delta=max_item.token_count - min_item.token_count,
        most_compact_label=min_item.label,
        most_expensive_label=max_item.label,
    )
