"""LLM client wrapper (Google Gemini) with a scripted fake for tests."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol


class LLM(Protocol):
    def complete(self, prompt: str, json_mode: bool = False) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None, temperature: float = 0.0):
        from google import genai  # imported lazily so tests run without the package configured

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")
        self.temperature = temperature

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        return resp.text or ""


class FakeLLM:
    """Returns scripted replies in order; records prompts. Used by the test suite."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        self.prompts.append(prompt)
        if not self.replies:
            raise RuntimeError("FakeLLM ran out of scripted replies")
        return self.replies.pop(0)


def parse_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating ```json fences."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"No JSON object in reply: {text[:200]}")
    return json.loads(m.group(0))
