"""Streamlit UI smoke and regression tests across all 5 playground modules."""

from typing import Any

from fastapi.testclient import TestClient
import pytest
from streamlit.testing.v1 import AppTest

from backend.main import app


def _patch_api_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route frontend HTTP calls in-process via FastAPI TestClient."""
    client = TestClient(app)

    def _fake_request(method: str, path: str, json_payload: dict[str, Any] | None = None) -> Any:
        resp = client.request(method=method, url=path, json=json_payload)
        assert resp.status_code < 400, f"Unexpected HTTP {resp.status_code}: {resp.text}"
        return resp.json()

    monkeypatch.setattr("frontend.api_client._request", _fake_request)


def test_all_five_modules_render_and_module2_actions_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_api_client(monkeypatch)

    at = AppTest.from_file("frontend/app.py", default_timeout=30).run()
    assert not at.exception
    assert any("font-size: 20px" in el.body for el in at.get("html"))

    # Module 2: Embedding Explorer (regression test for issue #1 tuple unpacking)
    at.sidebar.radio[0].set_value("2. Embedding Explorer").run()
    assert not at.exception

    analyze_btn = next(b for b in at.button if b.label == "Generate Embeddings & Analyze")
    analyze_btn.click().run()
    assert not at.exception

    exp_btn = next(b for b in at.button if b.label == "Run Experiment 1")
    exp_btn.click().run()
    assert not at.exception

    # Modules 3, 4, 5 smoke render
    for module_name in ["3. Semantic Search", "4. Chunking Explorer", "5. Mini RAG"]:
        at.sidebar.radio[0].set_value(module_name).run()
        assert not at.exception
