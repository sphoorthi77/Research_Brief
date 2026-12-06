"""Tests for GroqClient structured JSON, Compound web search parsing, and dense semantic embeddings."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.services.groq_client import GroqClient, GroqConfigError


class _SampleOut(BaseModel):
    indicator: str
    value: float


def test_missing_groq_key_raises_config_error(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = Settings(processed_dir=tmp_path / "p", web_cache_dir=tmp_path / "w")
    s.get_groq_api_key = lambda: ""  # type: ignore[method-assign]
    client = GroqClient(s)
    with pytest.raises(GroqConfigError):
        client.generate_text("hello")


def test_local_dense_embeddings_capture_domain_synonyms(tmp_path):
    s = Settings(processed_dir=tmp_path / "p", web_cache_dir=tmp_path / "w")
    client = GroqClient(s)
    vecs = client.embed_texts([
        "Scheduled commercial banks gross NPA ratio fell to 1.8 percent.",
        "Non-performing asset ratio of Indian banks declined.",
        "Solar photovoltaic module tariff policy in Europe.",
    ])
    assert len(vecs) == 3
    assert len(vecs[0]) == 768
    v0, v1, v2 = map(np.array, vecs)
    assert abs(np.linalg.norm(v0) - 1.0) < 1e-4
    # Banking NPA and non-performing asset texts should be closer than unrelated solar text
    assert float(v0 @ v1) > float(v0 @ v2)


def test_groq_generate_json_and_compound_search(tmp_path):
    s = Settings(processed_dir=tmp_path / "p", web_cache_dir=tmp_path / "w")
    s.get_groq_api_key = lambda: "gsk_test_dummy_key_12345"  # type: ignore[method-assign]
    client = GroqClient(s)

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='```json\n{"indicator": "CRAR", "value": 16.7}\n```')
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="RBI report summary",
                        executed_tools=[
                            SimpleNamespace(
                                search_results=SimpleNamespace(
                                    results=[
                                        SimpleNamespace(
                                            url="https://www.rbi.org.in/Scripts/FSR.aspx",
                                            title="RBI Financial Stability Report",
                                        )
                                    ]
                                ),
                                browser_results=[],
                            )
                        ],
                    )
                )
            ]
        ),
    ]
    client._client = mock_sdk

    parsed = client.generate_json("Extract CRAR", _SampleOut)
    assert parsed.indicator == "CRAR"
    assert parsed.value == 16.7

    search_res = client.search_with_grounding("RBI financial stability report")
    assert search_res["sources"][0]["url"] == "https://www.rbi.org.in/Scripts/FSR.aspx"
    assert search_res["sources"][0]["title"] == "RBI Financial Stability Report"
