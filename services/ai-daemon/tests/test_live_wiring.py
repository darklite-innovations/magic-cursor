"""Tests for live runtime daemon wiring: /secrets, /secrets/status, and /browser/action."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from magic_daemon.agents.base import SecretVault
from magic_daemon.browser_agent import BrowserAutomationEngine
from magic_daemon.exclusions import ExclusionRules
from magic_daemon.server import create_app


class _MemoryVault(SecretVault):
    """In-memory SecretVault test double that never touches OS keyring or disk."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        super().__init__(fallback_path=Path("/nonexistent/magic-pointer-test-vault"))
        self._store: dict[str, str] = dict(initial or {})

    def set_key(self, provider: str, api_key: str) -> None:
        key_name = self._normalize_provider(provider)
        if not api_key or not api_key.strip():
            raise ValueError("api_key must not be empty")
        self._store[key_name] = api_key.strip()

    def get_key(self, provider: str) -> str | None:
        key_name = self._normalize_provider(provider)
        return self._store.get(key_name)


def _make_client(
    token: str = "live-test-token",
    vault: SecretVault | None = None,
    browser_engine: BrowserAutomationEngine | None = None,
) -> tuple[TestClient, _MemoryVault]:
    mem_vault = vault if isinstance(vault, _MemoryVault) else _MemoryVault()
    app = create_app(
        session_token=token,
        router=AsyncMock(),
        rules=ExclusionRules.defaults(),
        vault=mem_vault,
        browser_engine=browser_engine or BrowserAutomationEngine(),
    )
    return TestClient(app), mem_vault


def test_secrets_status_requires_auth_and_never_leaks_keys():
    raw_secret = "sk-super-secret-value-12345"
    client, _ = _make_client(vault=_MemoryVault({"openai": raw_secret}))

    assert client.get("/secrets/status").status_code == 401
    assert (
        client.get("/secrets/status", headers={"Authorization": "Bearer wrong"}).status_code
        == 401
    )

    res = client.get("/secrets/status", headers={"Authorization": "Bearer live-test-token"})
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {"gemini", "openai", "claude", "custom", "ollama"}
    assert body["openai"] == {"configured": True}
    assert body["gemini"] == {"configured": False}
    assert body["claude"] == {"configured": False}
    assert body["custom"] == {"configured": False}
    assert body["ollama"] == {"configured": False}
    assert raw_secret not in res.text


def test_save_secret_validates_and_stores_without_echoing_key():
    client, vault = _make_client()
    headers = {"Authorization": "Bearer live-test-token"}

    assert client.post("/secrets", json={"provider": "gemini", "api_key": "k"}).status_code == 401

    assert client.post("/secrets", headers=headers, json={"provider": "", "api_key": "abc"}).status_code == 400
    assert (
        client.post("/secrets", headers=headers, json={"provider": "unknown-vendor", "api_key": "abc"}).status_code
        == 400
    )
    assert client.post("/secrets", headers=headers, json={"provider": "gemini", "api_key": "   "}).status_code == 400

    secret = "AIzaSy-secret-gemini-key"
    res = client.post(
        "/secrets",
        headers=headers,
        json={"provider": "Gemini", "api_key": f"  {secret}  "},
    )
    assert res.status_code == 200
    assert res.json() == {"provider": "gemini", "configured": True}
    assert secret not in res.text
    assert vault.get_key("gemini") == secret

    status_res = client.get("/secrets/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["gemini"] == {"configured": True}
    assert secret not in status_res.text


def test_browser_action_confirmation_url_validation_and_missing_playwright():
    engine = BrowserAutomationEngine()
    client, _ = _make_client(browser_engine=engine)
    headers = {"Authorization": "Bearer live-test-token"}

    assert (
        client.post("/browser/action", json={"action_type": "NAVIGATE", "url": "https://example.com"}).status_code
        == 401
    )

    # Unsafe URL schemes rejected with 400.
    bad_js = client.post(
        "/browser/action",
        headers=headers,
        json={"action_type": "NAVIGATE", "url": "javascript:alert(1)"},
    )
    assert bad_js.status_code == 400

    bad_file = client.post(
        "/browser/action",
        headers=headers,
        json={"action_type": "NAVIGATE", "url": "file:///etc/passwd"},
    )
    assert bad_file.status_code == 400

    # Risky unapproved actions pause with confirmation_required.
    risky_submit = client.post(
        "/browser/action",
        headers=headers,
        json={
            "action_type": "SUBMIT_FORM",
            "selector": "#checkout-submit",
            "reason": "Submit payment order",
            "approved": False,
        },
    )
    assert risky_submit.status_code == 200
    submit_body = risky_submit.json()
    assert submit_body["status"] == "confirmation_required"
    assert submit_body["risk_level"] == "risky"
    assert submit_body["action_type"] == "SUBMIT_FORM"

    # Safe action (or approved risky action) returns 503 cleanly when Playwright is missing.
    with patch.object(BrowserAutomationEngine, "is_playwright_available", return_value=False):
        missing_pw = client.post(
            "/browser/action",
            headers=headers,
            json={
                "action_type": "NAVIGATE",
                "url": "https://example.com",
                "reason": "Open docs",
                "approved": False,
            },
        )
        assert missing_pw.status_code == 503
        assert "playwright" in missing_pw.json()["detail"].lower()

        approved_missing_pw = client.post(
            "/browser/action",
            headers=headers,
            json={
                "action_type": "SUBMIT_FORM",
                "selector": "#submit",
                "reason": "Submit form",
                "approved": True,
            },
        )
        assert approved_missing_pw.status_code == 503
