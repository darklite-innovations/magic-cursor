"""Base interfaces, response parsing, and OS-keychain secret vault for BYOK agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

import keyring
from keyring.errors import KeyringError
from pydantic import ValidationError

from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction

logger = logging.getLogger(__name__)

_DEFAULT_VAULT_PATH = Path.home() / ".config" / "magic-pointer" / "secrets.enc"
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

_PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "claude": ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
    "custom": ("CUSTOM_API_KEY", "OPENAI_API_KEY"),
    "ollama": ("OLLAMA_API_KEY",),
}


def _derive_local_key(salt: bytes) -> bytes:
    """Derive a machine- and user-scoped symmetric key for local fallback storage."""
    seed = f"{os.getuid() if hasattr(os, 'getuid') else os.getlogin()}:{Path.home()}:magic-pointer".encode("utf-8")
    return hashlib.pbkdf2_hmac("sha256", seed, salt, 100_000, dklen=32)


def _xor_stream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    """Encrypt/decrypt bytes using a SHA-256 counter keystream."""
    out = bytearray(len(data))
    offset = 0
    counter = 0
    while offset < len(data):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        chunk = data[offset : offset + len(block)]
        for i, b in enumerate(chunk):
            out[offset + i] = b ^ block[i]
        offset += len(chunk)
        counter += 1
    return bytes(out)


class SecretVault:
    """OS keychain-backed API key store with encrypted local file and env fallback."""

    def __init__(
        self,
        service_name: str = "magic-pointer",
        env_prefix: str = "MAGIC_POINTER_",
        fallback_path: Path | None = None,
    ) -> None:
        self.service_name = service_name
        self.env_prefix = env_prefix
        self.fallback_path = Path(fallback_path) if fallback_path is not None else _DEFAULT_VAULT_PATH

    @staticmethod
    def _normalize_provider(provider: str) -> str:
        normalized = provider.strip().lower()
        if not normalized:
            raise ValueError("provider must not be empty")
        return normalized

    def _read_fallback_store(self) -> dict[str, str]:
        if not self.fallback_path.is_file():
            return {}
        try:
            raw = self.fallback_path.read_text(encoding="utf-8")
            envelope = json.loads(raw)
            salt = base64.b64decode(envelope["salt"])
            nonce = base64.b64decode(envelope["nonce"])
            ciphertext = base64.b64decode(envelope["ciphertext"])
            mac = base64.b64decode(envelope["mac"])
            key = _derive_local_key(salt)
            expected_mac = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
            if not hmac.compare_digest(mac, expected_mac):
                logger.warning("Local fallback secret store failed integrity check")
                return {}
            plaintext = _xor_stream(ciphertext, key, nonce).decode("utf-8")
            data = json.loads(plaintext)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read local fallback secret store: %s", exc)
        return {}

    def _write_fallback_store(self, entries: dict[str, str]) -> None:
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        salt = os.urandom(16)
        nonce = os.urandom(16)
        key = _derive_local_key(salt)
        plaintext = json.dumps(entries).encode("utf-8")
        ciphertext = _xor_stream(plaintext, key, nonce)
        mac = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
        envelope = {
            "v": 1,
            "salt": base64.b64encode(salt).decode("ascii"),
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
            "mac": base64.b64encode(mac).decode("ascii"),
        }
        tmp_path = self.fallback_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(envelope), encoding="utf-8")
        os.chmod(tmp_path, 0o600)
        tmp_path.replace(self.fallback_path)
        os.chmod(self.fallback_path, 0o600)

    def set_key(self, provider: str, api_key: str) -> None:
        """Store an API key in the OS keychain, falling back to encrypted local storage."""
        key_name = self._normalize_provider(provider)
        if not api_key or not api_key.strip():
            raise ValueError("api_key must not be empty")
        secret = api_key.strip()

        try:
            keyring.set_password(self.service_name, key_name, secret)
            return
        except (KeyringError, RuntimeError, OSError) as exc:
            logger.debug("Keyring unavailable for %s, using encrypted local fallback: %s", key_name, type(exc).__name__)

        entries = self._read_fallback_store()
        entries[key_name] = secret
        self._write_fallback_store(entries)

    def get_key(self, provider: str) -> str | None:
        """Retrieve an API key from OS keychain, encrypted local fallback, or environment."""
        key_name = self._normalize_provider(provider)

        try:
            value = keyring.get_password(self.service_name, key_name)
            if value:
                return value
        except (KeyringError, RuntimeError, OSError) as exc:
            logger.debug("Keyring read unavailable for %s: %s", key_name, type(exc).__name__)

        entries = self._read_fallback_store()
        if entries.get(key_name):
            return entries[key_name]

        prefixed_var = f"{self.env_prefix}{key_name.upper()}_API_KEY"
        candidates = (prefixed_var, *_PROVIDER_ENV_VARS.get(key_name, ()))
        for env_var in candidates:
            env_val = os.environ.get(env_var)
            if env_val and env_val.strip():
                return env_val.strip()
        return None


SYSTEM_PROMPT = (
    "You are Magic Pointer's desktop assistant and action planner. "
    "Given the user's prompt, cursor position (normalized [0, 1]), and optional screenshot, "
    "either answer the question directly or return a JSON array of desktop actions. "
    "Each action object must use keys: action_type (one of MOVE, CLICK, DOUBLE_CLICK, "
    "RIGHT_CLICK, DRAG, SCROLL, TYPE, HOTKEY, ANSWER, DONE), optional target "
    "{x, y, monitor_id}, optional text, optional keys (list of key names), "
    "confidence (0.0-1.0), risk_level ('safe' or 'risky'), and reason."
)


def build_agent_user_prompt(prompt: str, cursor: NormalizedPoint) -> str:
    """Format user prompt with normalized cursor metadata."""
    return (
        f"Cursor: x={cursor.x:.4f}, y={cursor.y:.4f}, monitor_id={cursor.monitor_id}\n"
        f"User request: {prompt}"
    )


def _coerce_action_dict(item: dict[str, Any], cursor: NormalizedPoint) -> dict[str, Any]:
    coerced = dict(item)
    if "target" in coerced and isinstance(coerced["target"], dict):
        target = dict(coerced["target"])
        target.setdefault("monitor_id", cursor.monitor_id)
        coerced["target"] = target
    coerced.setdefault("confidence", 0.8)
    coerced.setdefault("reason", "Planned by BYOK agent")
    action_type_raw = str(coerced.get("action_type", "")).upper()
    if "risk_level" not in coerced:
        coerced["risk_level"] = "risky" if action_type_raw in {"TYPE", "HOTKEY"} else "safe"
    return coerced


def parse_agent_response(raw_text: str | None, cursor: NormalizedPoint) -> list[ProposedAction]:
    """Parse structured JSON action lists or plain-text Q&A answers into ProposedAction."""
    if raw_text is None:
        return []
    text = raw_text.strip()
    if not text:
        return []

    match = _CODE_FENCE_RE.match(text)
    candidate = match.group(1).strip() if match else text

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return [
            ProposedAction(
                action_type=ActionType.ANSWER,
                text=text,
                confidence=1.0,
                risk_level="safe",
                reason="BYOK agent answer",
            )
        ]

    if isinstance(parsed, dict) and "actions" in parsed and isinstance(parsed["actions"], list):
        items = parsed["actions"]
    elif isinstance(parsed, dict) and "action_type" in parsed:
        items = [parsed]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return [
            ProposedAction(
                action_type=ActionType.ANSWER,
                text=text,
                confidence=1.0,
                risk_level="safe",
                reason="BYOK agent answer",
            )
        ]

    actions: list[ProposedAction] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            actions.append(ProposedAction.model_validate(_coerce_action_dict(item, cursor)))
        except ValidationError as exc:
            logger.warning("Skipping invalid planned action from agent: %s", exc)

    if not actions and items:
        return [
            ProposedAction(
                action_type=ActionType.ANSWER,
                text=text,
                confidence=1.0,
                risk_level="safe",
                reason="BYOK agent fallback answer",
            )
        ]
    return actions


class AgentAdapter(ABC):
    """Abstract base class for BYOK planning and Q&A providers."""

    @abstractmethod
    async def plan_or_answer(
        self,
        prompt: str,
        screen_b64: str | None,
        cursor: NormalizedPoint,
    ) -> list[ProposedAction]:
        """Return proposed desktop actions or an ANSWER action for the given prompt."""
