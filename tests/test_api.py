import httpx
import pytest
from keel.api import GAIA_DATASET_REPO, download_attachment, submit_answers

from keel.api import GAIA_DATASET_REPO, download_attachment
from keel.models import Settings


def _settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        google_api_key="",
        gemini_model="gemini-helium",
        gemini_fallback_model="gemini-3.5-flash-lite",
        openrouter_api_key="",
        openrouter_model="",
        local_llm_base_url="http://127.0.0.1:9931/v1",
        local_llm_model="Qwen3.5-4B-abliterated-Q4_K_M",
        local_llm_disable_thinking=True,
        hf_token="fake-hf-token",
        hf_username="test-user",
        agent_code_url="https://github.com/moazzamaliakamonad-byte/keel",
        scoring_api_base="https://agents-course-unit4-scoring.hf.space",
        data_dir=tmp_path,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_download_attachment_falls_back_to_gaia_on_404(tmp_path, monkeypatch):
    cached_file = tmp_path / "hub_cached.xlsx"
    cached_file.write_bytes(b"fake-xlsx-bytes")
    calls = {"http": 0, "hf": None}

    def fake_get(url, timeout, follow_redirects):
        calls["http"] += 1
        assert url.endswith("/files/task-123")
        assert follow_redirects is True
        return httpx.Response(404, request=httpx.Request("GET", url))

    def fake_hf_download(**kwargs):
        calls["hf"] = kwargs
        return str(cached_file)

    monkeypatch.setattr("keel.api.httpx.get", fake_get)
    monkeypatch.setattr("keel.api.hf_hub_download", fake_hf_download)

    s = _settings(tmp_path)
    out = download_attachment(s, "task-123", "sample.xlsx")
    assert out == tmp_path / "attachments" / "sample.xlsx"
    assert out.read_bytes() == b"fake-xlsx-bytes"
    assert calls["hf"] == {
        "repo_id": GAIA_DATASET_REPO,
        "repo_type": "dataset",
        "filename": "2023/validation/sample.xlsx",
        "token": "fake-hf-token",
    }

    # Second call should hit local disk without calling the API again.
    out_cached = download_attachment(s, "task-123", "sample.xlsx")
    assert out_cached == out
    assert calls["http"] == 1


def test_download_attachment_404_without_hf_token_raises(tmp_path, monkeypatch):
    def fake_get(url, timeout, follow_redirects):
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr("keel.api.httpx.get", fake_get)

    with pytest.raises(ValueError, match="HF_TOKEN"):
        download_attachment(_settings(tmp_path, hf_token=""), "task-123", "sample.xlsx")


def test_submit_answers_payload_and_guard(tmp_path, monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent["url"] = url
        sent["json"] = json
        sent["timeout"] = timeout
        return httpx.Response(
            200,
            json={"score": 100, "correct_count": 1, "total_attempted": 1},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("keel.api.httpx.post", fake_post)

    sample = [{"task_id": "task-123", "submitted_answer": "42"}]
    result = submit_answers(_settings(tmp_path), sample)

    assert sent["url"].endswith("/submit")
    assert sent["timeout"] == 60.0
    assert sent["json"] == {
        "username": "test-user",
        "agent_code": "https://github.com/moazzamaliakamonad-byte/keel",
        "answers": sample,
    }
    assert result["correct_count"] == 1

    with pytest.raises(ValueError, match="HF_USERNAME"):
        submit_answers(_settings(tmp_path, hf_username=""), sample)