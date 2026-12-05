"""Thin wrapper around the local Ollama server.

Every LLM call in the app goes through this module, so switching model or
host only needs a change in .env (OLLAMA_HOST / OLLAMA_MODEL).
"""

import os
from collections.abc import Iterator

import ollama
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:latest")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
# Ollama's default context window is small; task lists and document chunks
# need more room. 8192 tokens is a good balance of size vs. speed/memory.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

_client = ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT)


class LLMUnavailableError(RuntimeError):
    """Ollama is not running, timed out, or the model is missing."""


def _wrap_error(exc: Exception, model: str = OLLAMA_MODEL) -> LLMUnavailableError:
    if isinstance(exc, ollama.ResponseError) and exc.status_code == 404:
        return LLMUnavailableError(
            f"Model '{model}' is not installed. Run: ollama pull {model}"
        )
    return LLMUnavailableError(
        f"Local AI is not reachable at {OLLAMA_HOST}. "
        "Make sure Ollama is running (ollama serve)."
    )


_EXPECTED_ERRORS = (ollama.ResponseError, ConnectionError, TimeoutError, OSError)


def chat(messages: list[dict], temperature: float = 0.2) -> str:
    try:
        response = _client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX},
        )
    except _EXPECTED_ERRORS as exc:
        raise _wrap_error(exc) from exc
    except Exception as exc:  # httpx timeouts etc.
        raise _wrap_error(exc) from exc

    return (response.message.content or "").strip()


def chat_stream(messages: list[dict], temperature: float = 0.2) -> Iterator[str]:
    """Yield the answer piece by piece.

    The first chunk is fetched eagerly so that connection errors are raised
    here (and can become a proper HTTP 503) instead of in the middle of a
    streaming response.
    """
    try:
        stream = _client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX},
            stream=True,
        )
        first = next(stream)
    except StopIteration:
        return iter(())
    except Exception as exc:
        raise _wrap_error(exc) from exc

    def generate() -> Iterator[str]:
        if first.message.content:
            yield first.message.content
        try:
            for part in stream:
                if part.message.content:
                    yield part.message.content
        except Exception:
            yield "\n\n[The local AI stopped responding. Please try again.]"

    return generate()


def embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Turn texts into embedding vectors with the local embedding model."""
    vectors: list[list[float]] = []
    try:
        for start in range(0, len(texts), batch_size):
            response = _client.embed(
                model=OLLAMA_EMBED_MODEL,
                input=texts[start:start + batch_size],
            )
            vectors.extend(response.embeddings)
    except Exception as exc:
        raise _wrap_error(exc, OLLAMA_EMBED_MODEL) from exc
    return vectors


def health() -> dict:
    try:
        models = [m.model for m in _client.list().models]
    except Exception:
        return {"ollama_running": False, "model": OLLAMA_MODEL, "model_installed": False}
    return {
        "ollama_running": True,
        "model": OLLAMA_MODEL,
        "model_installed": OLLAMA_MODEL in models,
    }
