"""Tiny provider wrapper: one `complete_json()` call, three backends.

- anthropic: Anthropic Messages API
- openai:    OpenAI Chat Completions API
- ollama:    Ollama's OpenAI-compatible endpoint, so it reuses the OpenAI client

Structured output strategy (same for every provider): ask for JSON in the
prompt, parse it, validate it with a pydantic model, and on failure retry once
with the validation error shown to the model. Simple, portable, and the
pydantic check means bad output can never leak into the rest of the system.
"""

import json
import os
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from triage import config

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> dict:
    """Pull the first {...} object out of a model reply (handles ```json fences / chatter)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model reply: {text[:200]!r}")
    return json.loads(match.group(0))


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self.model = model or config.LLM_MODEL or config.DEFAULT_MODELS.get(self.provider)

        key_var = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(self.provider)
        if key_var and not os.getenv(key_var):
            raise LLMError(f"{key_var} is not set. Add it to .env, or set LLM_PROVIDER=ollama.")

        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
        elif self.provider == "openai":
            import openai
            self._client = openai.OpenAI()         # reads OPENAI_API_KEY
        elif self.provider == "ollama":
            import openai
            self._client = openai.OpenAI(base_url=f"{config.OLLAMA_BASE_URL}/v1", api_key="ollama")
        else:
            raise LLMError(f"Unknown LLM_PROVIDER {self.provider!r} (use anthropic|openai|ollama)")

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Send one system+user prompt, return the reply text."""
        if self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(block.text for block in resp.content if block.type == "text")

        # openai + ollama share the Chat Completions format
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""

    def complete_json(self, system: str, user: str, schema: type[T], max_tokens: int = 500) -> T:
        """Like complete(), but returns a validated pydantic object (1 retry on bad output)."""
        prompt = user
        for attempt in range(2):
            reply = self.complete(system, prompt, max_tokens)
            try:
                return schema.model_validate(extract_json(reply))
            except (ValueError, ValidationError) as err:
                if attempt == 1:
                    raise LLMError(f"Model output failed validation twice: {err}") from err
                prompt = (
                    f"{user}\n\nYour previous reply was invalid:\n{reply}\n\n"
                    f"Error: {err}\nReply again with ONLY a valid JSON object."
                )
        raise AssertionError("unreachable")
