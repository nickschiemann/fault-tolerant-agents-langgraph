"""Tiny model-provider layer: a local Ollama model or Claude, behind one method.

LLM_PROVIDER=ollama|anthropic   (default: ollama)
LLM_MODEL=<model id>            (default: qwen3:8b / claude-opus-5-6)
"""
from __future__ import annotations

import json
import os
import urllib.request


class LLMError(RuntimeError):
    """The model call failed or returned something unusable."""


class OllamaLLM:
    def __init__(self, model: str | None = None, timeout: float = 600.0):
        self.model = model or os.getenv("LLM_MODEL", "qwen3:8b")
        self.url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def complete(self, system: str, user: str, schema: dict | None = None) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if schema:
            body["format"] = schema
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except (OSError, ValueError) as exc:
            raise LLMError(f"ollama request failed: {exc}") from exc
        if data.get("done_reason") == "length":
            raise LLMError("ollama output was cut off")
        text = data.get("message", {}).get("content", "").strip()
        if not text:
            raise LLMError("ollama returned an empty message")
        return text


class AnthropicLLM:
    def __init__(self, model: str | None = None, timeout: float = 600.0):
        import anthropic  # imported lazily so local-only runs need no SDK

        self.model = model or os.getenv("LLM_MODEL", "claude-opus-5-6")
        self.client = anthropic.Anthropic(timeout=timeout)
        self.name = f"anthropic:{self.model}"

    def complete(self, system: str, user: str, schema: dict | None = None) -> str:
        import anthropic

        output_config: dict = {"effort": "medium"}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Claude API unreachable: {exc}") from exc
        if resp.stop_reason != "end_turn":
            raise LLMError(f"Claude stopped early: {resp.stop_reason}")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise LLMError("Claude returned no text")
        return text


def get_llm(provider: str | None = None, **kwargs):
    provider = provider or os.getenv("LLM_PROVIDER", "ollama")
    if provider == "ollama":
        return OllamaLLM(**kwargs)
    if provider == "anthropic":
        return AnthropicLLM(**kwargs)
    raise ValueError(f"unknown LLM provider: {provider}")
