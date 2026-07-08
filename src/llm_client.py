
import os
import re

import httpx
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_MODEL = "gpt-4.1-mini"
_MODEL = os.getenv("OPENAI_MODEL", _DEFAULT_MODEL)
_API_URL = "https://api.openai.com/v1/chat/completions"
_client: httpx.Client | None = None


def _get_client() -> httpx.Client | None:
    global _client
    if _client is None:
        api_key = os.getenv("GROK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        _client = httpx.Client(
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )
    return _client


def _extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_value = item.get("text") or item.get("content")
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "\n".join(parts)
    if isinstance(content, dict):
        text_value = content.get("text") or content.get("content")
        if isinstance(text_value, str):
            return text_value
    return ""


def _heuristic_fallback(system_prompt: str, user_prompt: str) -> str:
    lowered_prompt = f"{system_prompt}\n{user_prompt}".lower()
    if "valid json" in lowered_prompt or "json" in lowered_prompt:
        return '{"names": [], "locations": [], "keywords": []}'

    if "summary" in lowered_prompt:
        sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", user_prompt) if segment.strip()]
        preview = " ".join(sentences[:3])
        if len(preview) > 700:
            preview = preview[:700].rsplit(" ", 1)[0] + "..."
        return preview or "The document could not be summarized because the LLM service is unavailable."

    if "context:" in user_prompt.lower() and "question:" in user_prompt.lower():
        return "The LLM service is unavailable right now, so I cannot answer that reliably."

    return "The LLM service is unavailable right now."


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    fallback: str | None = None,
) -> str:
    client = _get_client()
    if client is None:
        if fallback is not None:
            return fallback
        return _heuristic_fallback(system_prompt, user_prompt)

    payload = {
        "model": _MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    try:
        response = client.post(_API_URL, json=payload)
        response.raise_for_status()
        data = response.json()
    except Exception:
        if fallback is not None:
            return fallback
        return _heuristic_fallback(system_prompt, user_prompt)

    choices = data.get("choices") or []
    if not choices:
        if fallback is not None:
            return fallback
        return _heuristic_fallback(system_prompt, user_prompt)

    first_choice = choices[0]
    message = first_choice.get("message") or {}
    content = _extract_text_content(message.get("content"))
    if not content:
        if fallback is not None:
            return fallback
        return _heuristic_fallback(system_prompt, user_prompt)
    return content.strip()
