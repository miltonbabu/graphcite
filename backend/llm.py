"""Small wrapper around any OpenAI-compatible chat completion API.

Reads base URL, API key, and model from backend.config, so DeepSeek, OpenAI,
Qwen, or a local Ollama endpoint all work without code changes. call_llm()
centralizes temperature, token limits, and error handling for extraction,
summarization, and answer generation."""

from typing import Dict, List, Optional

from openai import OpenAI

from .config import Settings


def call_llm(
    cfg: Settings,
    messages: List[Dict[str, str]],
    temperature: Optional[float] = None,
) -> str:
    """Send chat messages and return the assistant text."""
    client = OpenAI(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        timeout=60.0,
    )
    response = client.chat.completions.create(
        model=cfg.llm_model,
        messages=messages,
        temperature=cfg.temperature if temperature is None else temperature,
    )
    return (response.choices[0].message.content or "").strip()
