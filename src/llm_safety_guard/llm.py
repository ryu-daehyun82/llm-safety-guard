"""Small, non-streaming OpenAI-compatible HTTP client using the standard library."""

import json
import math
import os
from urllib import error, request
from urllib.parse import urlsplit


class LLMError(RuntimeError):
    """Transport error or malformed chat completion."""


class LLMClient:
    """Configuration is explicit or read from LSG_LLM_* environment variables.

    base_url is the API root (including its version path, when applicable).
    api_key is optional for servers without authentication.
    """

    def __init__(self, base_url=None, model=None, api_key=None, timeout=60.0):
        self.base_url = base_url if base_url is not None else os.getenv("LSG_LLM_BASE_URL")
        self.model = model if model is not None else os.getenv("LSG_LLM_MODEL")
        self.api_key = api_key if api_key is not None else os.getenv("LSG_LLM_API_KEY")
        if not self.base_url or not self.model:
            raise ValueError("Set LSG_LLM_BASE_URL and LSG_LLM_MODEL, or pass base_url and model")
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
            raise ValueError("base_url must be an HTTP(S) API root without a query or fragment")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.timeout = timeout

    def chat(self, messages, **parameters):
        """Return the assistant text; no sampling parameters are added by default."""
        if "model" in parameters or "messages" in parameters or parameters.get("stream"):
            raise ValueError("model/messages overrides and streaming are unsupported")
        payload = {"model": self.model, "messages": messages, **parameters}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                data = json.load(response)
        except error.HTTPError as exc:
            raise LLMError(f"LLM HTTP error: {exc.code}") from exc
        except (error.URLError, OSError) as exc:
            raise LLMError("LLM transport error") from exc
        except (ValueError, UnicodeError) as exc:
            raise LLMError("LLM returned invalid JSON") from exc
        try:
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("content must be text")
            return text
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response is missing assistant text") from exc

    def complete(self, prompt, **parameters):
        return self.chat([{"role": "user", "content": prompt}], **parameters)
