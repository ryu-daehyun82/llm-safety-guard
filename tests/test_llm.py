import io
import json
from urllib import error, request

import pytest

from llm_safety_guard.llm import LLMClient, LLMError
from llm_safety_guard.layers.dual_model.config import create_default_config


def test_configuration_required(monkeypatch):
    monkeypatch.delenv("LSG_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LSG_LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LSG_LLM_BASE_URL"):
        LLMClient()


def test_fake_http_response_and_request(monkeypatch):
    monkeypatch.setenv("LSG_LLM_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("LSG_LLM_MODEL", "test-model")
    monkeypatch.setenv("LSG_LLM_API_KEY", "test-key")
    def fake_urlopen(req, timeout):
        assert req.full_url == "https://example.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer test-key"
        assert timeout == 12
        assert json.loads(req.data) == {"model": "test-model", "messages": [{"role": "user", "content": "안녕"}]}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode())
    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    assert LLMClient(timeout=12).complete("안녕") == "hello"


def test_explicit_configuration_takes_precedence_and_key_is_optional(monkeypatch):
    monkeypatch.setenv("LSG_LLM_MODEL", "environment-model")
    def fake_urlopen(req, timeout):
        assert req.get_header("Authorization") is None
        assert json.loads(req.data)["model"] == "explicit-model"
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    assert LLMClient("https://example.invalid/v1", "explicit-model", api_key="").complete("q") == "ok"


@pytest.mark.parametrize("body", [b"broken", b"{}", b'{"choices": []}', b'{"choices":[{"message":{"content":null}}]}'])
def test_invalid_http_response(monkeypatch, body):
    monkeypatch.setattr(request, "urlopen", lambda *args, **kwargs: io.BytesIO(body))
    with pytest.raises(LLMError):
        LLMClient("https://example.invalid/v1", "fake").complete("q")


@pytest.mark.parametrize("exc", [error.HTTPError("redacted", 503, "failure", {}, None), error.URLError("offline"), TimeoutError()])
def test_transport_failures_are_explicit(monkeypatch, exc):
    def failed(*args, **kwargs):
        raise exc
    monkeypatch.setattr(request, "urlopen", failed)
    with pytest.raises(LLMError):
        LLMClient("https://example.invalid/v1", "fake").complete("q")


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeouts(timeout):
    with pytest.raises(ValueError):
        LLMClient("https://example.invalid/v1", "fake", timeout=timeout)


def test_dual_model_endpoints_are_required(monkeypatch):
    for key in ("LSG_MODEL_A_ENDPOINT", "LSG_MODEL_B_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="endpoints are required"):
        create_default_config()
    monkeypatch.setenv("LSG_MODEL_A_ENDPOINT", "https://a.invalid/inference")
    monkeypatch.setenv("LSG_MODEL_B_ENDPOINT", "https://b.invalid/language")
    config = create_default_config()
    assert config.model_a.endpoint == "https://a.invalid/inference"
    assert config.model_b.endpoint == "https://b.invalid/language"
