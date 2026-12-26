"""BYOK LLM provider adapters for Gemini, OpenAI, Claude, and Custom/Ollama."""

from __future__ import annotations

import base64
from typing import Any

import anthropic
from google import genai
from google.genai import types as genai_types
import openai

from magic_daemon.agents.base import (
    SYSTEM_PROMPT,
    AgentAdapter,
    SecretVault,
    build_agent_user_prompt,
    parse_agent_response,
)
from magic_daemon.protocol import NormalizedPoint, ProposedAction


def _parse_base64_image(screen_b64: str) -> tuple[str, str]:
    """Extract (mime_type, raw_base64_payload) from a base64 string or data URI."""
    cleaned = screen_b64.strip()
    if cleaned.startswith("data:") and ";base64," in cleaned:
        header, payload = cleaned.split(";base64,", 1)
        mime_type = header[5:] or "image/png"
        return mime_type, payload.strip()
    return "image/png", cleaned


def _resolve_api_key(
    provider: str,
    api_key: str | None,
    vault: SecretVault | None,
    *,
    required: bool = True,
) -> str | None:
    if api_key is not None and api_key.strip():
        return api_key.strip()
    active_vault = vault if vault is not None else SecretVault()
    resolved = active_vault.get_key(provider)
    if resolved:
        return resolved
    if required:
        raise ValueError(f"Missing API key for provider '{provider}'")
    return None


class _BYOKClientAdapter(AgentAdapter):
    """Shared BYOK key-resolution and runtime client-cache invalidation support."""

    provider_name: str
    vault: SecretVault | None
    require_api_key: bool = True
    _explicit_api_key: str | None
    _client: Any
    _injected_client: bool
    _client_key: str | None

    def _resolve_api_key(self) -> str | None:
        return _resolve_api_key(
            self.provider_name,
            self._explicit_api_key,
            self.vault,
            required=self.require_api_key,
        )


class GeminiAdapter(_BYOKClientAdapter):
    """BYOK adapter backed by the official google-genai async client."""

    def __init__(
        self,
        vault: SecretVault | None = None,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        self.provider_name = "gemini"
        self.model = model
        self.vault = vault
        self.require_api_key = True
        self._explicit_api_key = api_key
        self._client = client
        self._injected_client = client is not None
        self._client_key: str | None = None

    def _get_client(self) -> Any:
        if self._injected_client:
            return self._client
        key = self._resolve_api_key()
        if self._client is None or key != self._client_key:
            self._client = genai.Client(api_key=key)
            self._client_key = key
        return self._client

    async def plan_or_answer(
        self,
        prompt: str,
        screen_b64: str | None,
        cursor: NormalizedPoint,
    ) -> list[ProposedAction]:
        client = self._get_client()
        contents: list[Any] = [build_agent_user_prompt(prompt, cursor)]
        if screen_b64:
            mime_type, payload = _parse_base64_image(screen_b64)
            contents.append(
                genai_types.Part.from_bytes(
                    data=base64.b64decode(payload),
                    mime_type=mime_type,
                )
            )
        config = genai_types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
        response = await client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return parse_agent_response(getattr(response, "text", None), cursor)


class OpenAIAdapter(_BYOKClientAdapter):
    """BYOK adapter backed by openai.AsyncOpenAI."""

    def __init__(
        self,
        vault: SecretVault | None = None,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        provider_name: str = "openai",
        require_api_key: bool = True,
        client: Any = None,
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.vault = vault
        self.base_url = base_url
        self.require_api_key = require_api_key
        self._explicit_api_key = api_key
        self._client = client
        self._injected_client = client is not None
        self._client_key: str | None = None
        self._client_base_url: str | None = None

    def _get_client(self) -> Any:
        if self._injected_client:
            return self._client
        key = self._resolve_api_key() or "local-no-key"
        if (
            self._client is None
            or key != self._client_key
            or self.base_url != self._client_base_url
        ):
            self._client = openai.AsyncOpenAI(
                api_key=key,
                base_url=self.base_url,
            )
            self._client_key = key
            self._client_base_url = self.base_url
        return self._client

    async def plan_or_answer(
        self,
        prompt: str,
        screen_b64: str | None,
        cursor: NormalizedPoint,
    ) -> list[ProposedAction]:
        client = self._get_client()
        user_text = build_agent_user_prompt(prompt, cursor)
        if screen_b64:
            mime_type, payload = _parse_base64_image(screen_b64)
            user_content: Any = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{payload}"},
                },
            ]
        else:
            user_content = user_text

        response = await client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        choices = getattr(response, "choices", None) or []
        raw_text = choices[0].message.content if choices else None
        return parse_agent_response(raw_text, cursor)


class CustomOpenAICompatAdapter(OpenAIAdapter):
    """BYOK adapter for OpenAI-compatible endpoints such as Ollama or vLLM."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2-vision",
        vault: SecretVault | None = None,
        api_key: str | None = None,
        provider_name: str = "custom",
        client: Any = None,
    ) -> None:
        super().__init__(
            vault=vault,
            model=model,
            api_key=api_key,
            base_url=base_url,
            provider_name=provider_name,
            require_api_key=False,
            client=client,
        )


class ClaudeAdapter(_BYOKClientAdapter):
    """BYOK adapter backed by anthropic.AsyncAnthropic."""

    def __init__(
        self,
        vault: SecretVault | None = None,
        model: str = "claude-3-7-sonnet-latest",
        api_key: str | None = None,
        max_tokens: int = 1024,
        client: Any = None,
    ) -> None:
        self.provider_name = "claude"
        self.model = model
        self.vault = vault
        self.max_tokens = max_tokens
        self.require_api_key = True
        self._explicit_api_key = api_key
        self._client = client
        self._injected_client = client is not None
        self._client_key: str | None = None

    def _get_client(self) -> Any:
        if self._injected_client:
            return self._client
        key = self._resolve_api_key()
        if self._client is None or key != self._client_key:
            self._client = anthropic.AsyncAnthropic(api_key=key)
            self._client_key = key
        return self._client

    async def plan_or_answer(
        self,
        prompt: str,
        screen_b64: str | None,
        cursor: NormalizedPoint,
    ) -> list[ProposedAction]:
        client = self._get_client()
        content_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": build_agent_user_prompt(prompt, cursor)}
        ]
        if screen_b64:
            mime_type, payload = _parse_base64_image(screen_b64)
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": payload,
                    },
                }
            )

        response = await client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content_blocks}],
        )
        text_parts = [
            getattr(block, "text", "")
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", None) == "text"
        ]
        raw_text = "\n".join(part for part in text_parts if part)
        return parse_agent_response(raw_text, cursor)
