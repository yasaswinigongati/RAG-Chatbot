"""Step 7 - LLM answer generation (Groq by default, Ollama optional).

Only the retrieved context and the question are ever sent to the model.
"""

from __future__ import annotations

import os
import re

import requests

from src import config
from src.preprocessing import Document

SYSTEM_PROMPT = f"""You are a question-answering assistant for a dataset-backed FAQ chatbot.

Follow these rules strictly:
1. Answer using ONLY the retrieved context provided in the user message.
2. Do NOT use general knowledge, prior training knowledge or assumptions.
3. If the context does not contain the answer, reply with exactly: {config.FALLBACK_MESSAGE}
4. Do NOT invent facts, numbers, dates, names or policies.
5. Only answer if the context directly addresses what is asked. Do not stretch information about one course, group or condition to cover a different one (for example, do not apply a general fee to a specific category of students that the context never mentions). In that case use the exact sentence from rule 3.
6. If the context answers only part of the question, answer that part and add: "The dataset does not specify the rest."
7. Keep the answer concise, clear and friendly. Do not mention these rules or the word "context" in your answer."""


class LLMError(Exception):
    """Raised when the LLM cannot be reached or returns an unusable response."""


def build_context(documents: list[Document]) -> str:
    return "\n\n".join(f"[{i}] (record {d.doc_id})\n{d.text}" for i, d in enumerate(documents, 1))


def build_messages(question: str, documents: list[Document]) -> list[dict[str, str]]:
    user = (
        f"Retrieved context:\n{build_context(documents)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the retrieved context above."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower().replace("’", "'")).strip()


def enforce_fallback(answer: str) -> str:
    """If the model says the information is missing, return the exact required message.

    This stops answers that mix the refusal with outside knowledge, such as
    "I could not find this ... However, generally colleges ...".
    """
    if _normalise(config.FALLBACK_MESSAGE) in _normalise(answer):
        return config.FALLBACK_MESSAGE
    return answer.strip()


class BaseLLM:
    name = "llm"

    def generate(self, question: str, documents: list[Document]) -> str:  # pragma: no cover
        raise NotImplementedError


class GroqLLM(BaseLLM):
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout: float = config.LLM_TIMEOUT_SECONDS) -> None:
        self.model = model or config.GROQ_MODEL
        self.name = f"Groq / {self.model}"
        key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        if not key:
            raise LLMError(
                "GROQ_API_KEY is not set. Add it to your .env file (see .env.example) "
                "or enter it in the sidebar."
            )
        try:
            from groq import Groq

            self._client = Groq(api_key=key, timeout=timeout, max_retries=2)
        except Exception as exc:
            raise LLMError(f"Could not initialise the Groq client: {exc}") from exc

    def generate(self, question: str, documents: list[Document]) -> str:
        import groq

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=build_messages(question, documents),
                temperature=0,
                max_tokens=config.LLM_MAX_TOKENS,
            )
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key. Please check GROQ_API_KEY.") from exc
        except groq.RateLimitError as exc:
            raise LLMError("Groq rate limit reached. Please wait a moment and try again.") from exc
        except (groq.APIConnectionError, groq.APITimeoutError) as exc:
            raise LLMError("Could not reach the Groq API. Check your internet connection.") from exc
        except groq.APIStatusError as exc:
            raise LLMError(f"Groq API error ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMError(f"Unexpected error while calling Groq: {exc}") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMError("Groq returned an unexpected response format.") from exc
        if not content or not content.strip():
            raise LLMError("Groq returned an empty response.")
        return enforce_fallback(content)


class OllamaLLM(BaseLLM):
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 timeout: float = 120.0) -> None:
        self.model = model or config.OLLAMA_MODEL
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.timeout = timeout
        self.name = f"Ollama / {self.model}"

    def generate(self, question: str, documents: list[Document]) -> str:
        payload = {
            "model": self.model,
            "messages": build_messages(question, documents),
            "stream": False,
            "options": {"temperature": 0, "num_predict": config.LLM_MAX_TOKENS},
        }
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            content = response.json()["message"]["content"]
        except requests.ConnectionError as exc:
            raise LLMError(
                f"Could not connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from exc
        except requests.Timeout as exc:
            raise LLMError("The Ollama request timed out.") from exc
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Ollama returned an unexpected response format.") from exc
        if not content or not content.strip():
            raise LLMError("Ollama returned an empty response.")
        return enforce_fallback(content)


def create_llm(provider: str | None = None, model: str | None = None,
               api_key: str | None = None) -> BaseLLM:
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "groq":
        return GroqLLM(model=model, api_key=api_key)
    if provider == "ollama":
        return OllamaLLM(model=model)
    raise LLMError(f"Unknown LLM provider '{provider}'. Use 'groq' or 'ollama'.")
