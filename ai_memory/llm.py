"""Local OpenAI-compatible LLM and Ollama embedding clients (stdlib only)."""

from __future__ import annotations

import json
import re
from typing import Any

from ai_memory.config import StoreConfig


def _headers(cfg: StoreConfig) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if cfg.llm_api_key:
        h["Authorization"] = f"Bearer {cfg.llm_api_key}"
    return h


def _chat_url(base: str) -> str:
    base = base.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _health_urls(base: str) -> list[str]:
    base = base.rstrip("/")
    if base.endswith("/v1"):
        root = base[:-3]
        return [root + "/health", base + "/models", root + "/api/tags"]
    return [base + "/health", base + "/v1/models", base + "/api/tags"]


def llm_available(cfg: StoreConfig, timeout: float = 5.0) -> bool:
    """Return True if the configured OpenAI-compatible server responds."""
    import urllib.request

    headers = _headers(cfg)
    for url in _health_urls(cfg.llm_url):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            continue
    return False


def _first_json(text: str) -> Any:
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("no JSON object in model output")


def complete(
    cfg: StoreConfig,
    prompt: str,
    *,
    schema: dict[str, Any] | None = None,
    max_tokens: int = 2500,
    timeout: float = 300.0,
    temperature: float = 0.2,
) -> tuple[Any, str]:
    """Call an OpenAI-compatible chat completions endpoint.

    Returns (parsed_or_text_result, backend_label).
    """
    import urllib.request

    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if cfg.llm_model:
        body["model"] = cfg.llm_model
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": schema},
        }
    req = urllib.request.Request(
        _chat_url(cfg.llm_url),
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(cfg),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    content = payload["choices"][0]["message"]["content"]
    label = payload.get("model") or cfg.llm_model or "local-llm"
    if schema is not None:
        return _first_json(content), str(label)
    return re.sub(r"(?s)<think>.*?</think>", "", content or "").strip(), str(label)


def embed_texts(
    cfg: StoreConfig,
    texts: list[str],
    *,
    query: bool = False,
    timeout: float = 120.0,
) -> list[list[float]]:
    """Embed texts via Ollama's /api/embed endpoint."""
    import urllib.request

    inputs = (
        [
            "Instruct: Given a question, retrieve relevant passages from past AI conversations and notes\nQuery: "
            + t
            for t in texts
        ]
        if query
        else texts
    )
    body = json.dumps(
        {
            "model": cfg.embed_model,
            "dimensions": cfg.embed_dims,
            "truncate": True,
            "keep_alive": "5m",
            "input": inputs,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        cfg.ollama_host + "/api/embed",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["embeddings"]
