"""Unit and API tests for Stage 1: Project setup + Tokenization Explorer."""

from fastapi.testclient import TestClient
import pytest

from backend.main import app
from backend.services.tokenization_service import (
    compare_texts,
    decode_tokens,
    list_supported_encodings,
    tokenize_text,
)

client = TestClient(app)


def test_list_supported_encodings_includes_cl100k() -> None:
    encodings = list_supported_encodings()
    names = {enc.name for enc in encodings}
    assert "cl100k_base" in names
    assert "o200k_base" in names
    for enc in encodings:
        assert enc.vocab_size > 0


def test_tokenize_text_round_trip_and_split_words() -> None:
    text = "Spring Boot uses antidisestablishmentarianism!"
    result = tokenize_text(text=text, encoding_name="cl100k_base")

    assert result.encoding_name == "cl100k_base"
    assert result.token_count == len(result.token_ids)
    assert result.token_count > 0
    assert result.decoded_text == text
    assert result.round_trip_matches is True
    assert result.char_count == len(text)
    assert result.word_count == 4
    assert len(result.tokens) == result.token_count

    split_word_names = {item.word for item in result.split_words}
    assert "antidisestablishmentarianism!" in split_word_names


def test_tokenize_text_cost_calculation() -> None:
    result = tokenize_text(
        text="Hello world",
        encoding_name="cl100k_base",
        input_price_per_1m_usd=2.0,
        output_price_per_1m_usd=4.0,
    )
    expected_in = round((result.token_count / 1_000_000) * 2.0, 8)
    expected_out = round((result.token_count / 1_000_000) * 4.0, 8)
    assert result.cost_estimate.single_input_cost_usd == expected_in
    assert result.cost_estimate.single_output_cost_same_len_usd == expected_out


def test_tokenize_emoji_preserves_round_trip() -> None:
    text = "AI 🚀"
    result = tokenize_text(text=text, encoding_name="cl100k_base")
    assert result.decoded_text == text
    assert result.round_trip_matches is True
    assert any(tok.byte_length >= 1 for tok in result.tokens)


def test_decode_tokens_round_trip() -> None:
    original = "Tokenization maps text to integer IDs."
    encoded = tokenize_text(original, encoding_name="cl100k_base")
    decoded = decode_tokens(encoded.token_ids, encoding_name="cl100k_base")

    assert decoded.decoded_text == original
    assert decoded.token_count == encoded.token_count


def test_compare_texts_metrics() -> None:
    comp = compare_texts(
        texts=["Hello world", "Superconductivity antidisestablishmentarianism"],
        encoding_name="cl100k_base",
    )
    assert len(comp.results) == 2
    assert comp.min_tokens < comp.max_tokens
    assert comp.token_delta == comp.max_tokens - comp.min_tokens
    assert comp.most_compact_label == "Text 1"
    assert comp.most_expensive_label == "Text 2"


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t"])
def test_tokenize_empty_input_raises(bad_text: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        tokenize_text(bad_text)


def test_tokenize_unknown_encoding_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer encoding"):
        tokenize_text("hello", encoding_name="unknown_encoding")


def test_decode_invalid_token_ids_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        decode_tokens([])

    with pytest.raises(ValueError, match="Invalid token ID"):
        decode_tokens([-1], encoding_name="cl100k_base")

    with pytest.raises(ValueError, match="Invalid token ID"):
        decode_tokens([999_999_999], encoding_name="cl100k_base")


def test_api_health_and_tokenization_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    encodings_resp = client.get("/api/tokenization/encodings")
    assert encodings_resp.status_code == 200
    assert len(encodings_resp.json()) >= 2

    enc_resp = client.post(
        "/api/tokenization/encode",
        json={"text": "FastAPI + tiktoken", "encoding_name": "cl100k_base"},
    )
    assert enc_resp.status_code == 200
    enc_data = enc_resp.json()
    assert enc_data["round_trip_matches"] is True

    dec_resp = client.post(
        "/api/tokenization/decode",
        json={"token_ids": enc_data["token_ids"], "encoding_name": "cl100k_base"},
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["decoded_text"] == "FastAPI + tiktoken"

    cmp_resp = client.post(
        "/api/tokenization/compare",
        json={
            "texts": ["hi", "antidisestablishmentarianism"],
            "encoding_name": "cl100k_base",
        },
    )
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["token_delta"] > 0


def test_api_error_handling_for_bad_inputs() -> None:
    empty_resp = client.post(
        "/api/tokenization/encode",
        json={"text": "   ", "encoding_name": "cl100k_base"},
    )
    assert empty_resp.status_code == 400

    bad_enc_resp = client.post(
        "/api/tokenization/encode",
        json={"text": "hello", "encoding_name": "bad_enc"},
    )
    assert bad_enc_resp.status_code == 400

    bad_dec_resp = client.post(
        "/api/tokenization/decode",
        json={"token_ids": [-5], "encoding_name": "cl100k_base"},
    )
    assert bad_dec_resp.status_code == 400

    bad_cmp_resp = client.post(
        "/api/tokenization/compare",
        json={"texts": ["only one"], "encoding_name": "cl100k_base"},
    )
    assert bad_cmp_resp.status_code == 422


def test_literal_special_tokens_are_tokenized_safely() -> None:
    """Regression test for issue #3: literal special-token markers must not crash encode."""
    text = "Prompt example: <|endoftext|> and <|fim_prefix|>"
    resp = client.post(
        "/api/tokenization/encode",
        json={"text": text, "encoding_name": "cl100k_base"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["round_trip_matches"] is True
    assert data["decoded_text"] == text

    unmapped_resp = client.post(
        "/api/tokenization/decode",
        json={"token_ids": [100256], "encoding_name": "cl100k_base"},
    )
    assert unmapped_resp.status_code == 400
    assert "Unmapped token ID" in unmapped_resp.json()["detail"]
