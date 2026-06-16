"""
llm.py – thin Ollama client with streaming support
"""

import json
import logging
import requests
from typing import Generator

import config

logger = logging.getLogger(__name__)


def _url(path: str) -> str:
    return config.OLLAMA_BASE_URL.rstrip("/") + path


def list_local_models() -> list[str]:
    """Return model tags currently pulled in Ollama."""
    try:
        resp = requests.get(_url("/api/tags"), timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception as e:
        logger.warning("Could not list Ollama models: %s", e)
        return []


def is_ollama_running() -> bool:
    try:
        requests.get(_url("/"), timeout=3)
        return True
    except Exception:
        return False


def chat(
    prompt: str,
    system: str = "",
    model: str | None = None,
    stream: bool = False,
    temperature: float = 0.2,
) -> str | Generator[str, None, None]:
    """
    Send a prompt to Ollama and return the response.

    Parameters
    ----------
    prompt      : user message
    system      : optional system message
    model       : override config.OLLAMA_MODEL
    stream      : if True, yield token chunks as a generator
    temperature : sampling temperature (lower = more deterministic)

    Returns
    -------
    Full response string (stream=False) or token generator (stream=True).
    """
    model = model or config.OLLAMA_MODEL

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model":   model,
        "messages": messages,
        "stream":  stream,
        "options": {"temperature": temperature},
    }

    try:
        resp = requests.post(
            _url("/api/chat"),
            json=payload,
            stream=stream,
            timeout=(10, 300),   # (connect, read)
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. "
            f"Make sure Ollama is running at {config.OLLAMA_BASE_URL}."
        )

    if not stream:
        return resp.json()["message"]["content"]

    # Streaming: yield each token chunk
    def _stream() -> Generator[str, None, None]:
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    yield chunk
                if data.get("done"):
                    break
            except json.JSONDecodeError:
                continue

    return _stream()
