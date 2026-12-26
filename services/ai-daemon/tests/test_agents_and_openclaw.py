import asyncio
import base64
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from PIL import Image
from keyring.errors import KeyringError
import pytest

from magic_daemon.agents.base import SecretVault, parse_agent_response
from magic_daemon.agents.openclaw_bridge import OpenClawBridge
from magic_daemon.agents.providers import (
    ClaudeAdapter,
    CustomOpenAICompatAdapter,
    GeminiAdapter,
    OpenAIAdapter,
)
from magic_daemon.agents.router import HybridRouter
from magic_daemon.models.magic_policy import PolicyInferenceEngine
from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction


@pytest.mark.asyncio
async def test_openclaw_bridge_aborts_subprocess_immediately():
    # Spawn a long-running python child process to simulate OpenClaw loop
    bridge = OpenClawBridge(command=[sys.executable, "-c", "import time; time.sleep(30)"])
    abort_event = asyncio.Event()
    task = asyncio.create_task(bridge.run_task("do work", abort_event))
    await asyncio.sleep(0.05)
    abort_event.set()
    result = await asyncio.wait_for(task, timeout=1.0)
    assert result == []


@pytest.mark.asyncio
async def test_openclaw_bridge_escalates_sigterm_to_sigkill_and_parses_output():
    # Ignore SIGTERM so bridge must escalate to SIGKILL after grace period
    sigterm_ignorer = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(30)"
    )
    bridge = OpenClawBridge(
        command=[sys.executable, "-c", sigterm_ignorer],
        terminate_grace_seconds=0.05,
    )
    abort_event = asyncio.Event()
    task = asyncio.create_task(bridge.run_task("do work", abort_event))
    await asyncio.sleep(0.05)
    abort_event.set()
    result = await asyncio.wait_for(task, timeout=1.0)
    assert result == []

    # Normal JSON output parsing
    json_script = (
        "import json; "
        "print(json.dumps([{'action_type': 'CLICK', 'target': {'x': 0.2, 'y': 0.3, 'monitor_id': 'd1'}, "
        "'confidence': 0.9, 'risk_level': 'safe', 'reason': 'click button'}]))"
    )
    ok_bridge = OpenClawBridge(command=[sys.executable, "-c", json_script])
    actions = await ok_bridge.run_task("click", asyncio.Event())
    assert len(actions) == 1
    assert actions[0].action_type == ActionType.CLICK
    assert actions[0].target is not None
    assert actions[0].target.x == pytest.approx(0.2)
    assert actions[0].target.monitor_id == "d1"


@pytest.mark.asyncio
async def test_router_falls_back_to_byok_when_local_policy_unavailable(tmp_path: Path):
    engine = PolicyInferenceEngine(tmp_path / "empty", device="cpu")
    mock_adapter = AsyncMock()
    mock_adapter.plan_or_answer.return_value = [
        ProposedAction(
            action_type=ActionType.ANSWER,
            text="Here is the explanation",
            confidence=1.0,
            risk_level="safe",
            reason="Q&A",
        )
    ]
    router = HybridRouter(
        local_policy=engine,
        adapters={"gemini": mock_adapter},
        openclaw=OpenClawBridge(),
    )
    actions = await router.route(
        "explain this",
        "gemini",
        None,
        None,
        [0.0] * 16,
        NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
        asyncio.Event(),
    )
    assert len(actions) == 1 and actions[0].action_type == ActionType.ANSWER
    mock_adapter.plan_or_answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_router_uses_local_policy_when_confident_and_routes_openclaw(tmp_path: Path):
    expected = ProposedAction(
        action_type=ActionType.MOVE,
        target=NormalizedPoint(x=0.4, y=0.6, monitor_id="d0"),
        confidence=0.92,
        risk_level="safe",
        reason="Local policy confident",
    )
    mock_policy = MagicMock(spec=PolicyInferenceEngine)
    mock_policy.predict.return_value = expected

    mock_adapter = AsyncMock()
    mock_openclaw = AsyncMock(spec=OpenClawBridge)
    mock_openclaw.run_task.return_value = [
        ProposedAction(
            action_type=ActionType.DONE,
            confidence=1.0,
            risk_level="safe",
            reason="OpenClaw finished",
        )
    ]

    router = HybridRouter(
        local_policy=mock_policy,
        adapters={"openai": mock_adapter},
        openclaw=mock_openclaw,
    )
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    cursor = NormalizedPoint(x=0.1, y=0.2, monitor_id="d0")

    actions = await router.route("click save", "openai", img, img, [0.0] * 16, cursor, asyncio.Event())
    assert actions == [expected]
    mock_adapter.plan_or_answer.assert_not_awaited()

    oc_actions = await router.route("automate repo", "openclaw", img, img, [0.0] * 16, cursor, asyncio.Event())
    assert len(oc_actions) == 1 and oc_actions[0].action_type == ActionType.DONE
    mock_openclaw.run_task.assert_awaited_once()


@pytest.mark.asyncio
async def test_router_aborts_inflight_byok_and_rejects_unknown_provider(tmp_path: Path):
    engine = PolicyInferenceEngine(tmp_path / "empty", device="cpu")
    slow_adapter = AsyncMock()

    async def _slow_plan(*args, **kwargs):
        await asyncio.sleep(10)
        return []

    slow_adapter.plan_or_answer.side_effect = _slow_plan
    router = HybridRouter(
        local_policy=engine,
        adapters={"claude": slow_adapter},
        openclaw=OpenClawBridge(),
    )
    abort_event = asyncio.Event()
    cursor = NormalizedPoint(x=0.5, y=0.5, monitor_id="d0")
    task = asyncio.create_task(
        router.route("slow query", "claude", None, None, [0.0] * 16, cursor, abort_event)
    )
    await asyncio.sleep(0.05)
    abort_event.set()
    assert await asyncio.wait_for(task, timeout=1.0) == []

    with pytest.raises(ValueError, match="Unknown or unconfigured BYOK provider"):
        await router.route("hi", "unknown-provider", None, None, [0.0] * 16, cursor, asyncio.Event())


def test_secret_vault_keyring_encrypted_fallback_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fallback_file = tmp_path / "secrets.enc"
    vault = SecretVault(service_name="magic-pointer-test", fallback_path=fallback_file)

    # 1. Keyring failure falls back to encrypted local file (no plaintext secret on disk)
    monkeypatch.setattr("magic_daemon.agents.base.keyring.set_password", MagicMock(side_effect=KeyringError("locked")))
    monkeypatch.setattr("magic_daemon.agents.base.keyring.get_password", MagicMock(side_effect=KeyringError("locked")))

    vault.set_key("gemini", "sk-super-secret-gemini-123")
    assert fallback_file.exists()
    raw_disk = fallback_file.read_text(encoding="utf-8")
    assert "sk-super-secret-gemini-123" not in raw_disk
    assert vault.get_key("gemini") == "sk-super-secret-gemini-123"

    # 2. Environment fallback when keyring and file have no entry
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai-456")
    assert vault.get_key("openai") == "sk-env-openai-456"

    # 3. Keyring takes precedence when available
    monkeypatch.setattr("magic_daemon.agents.base.keyring.get_password", MagicMock(return_value="sk-keyring-claude-789"))
    assert vault.get_key("claude") == "sk-keyring-claude-789"

    with pytest.raises(ValueError):
        vault.set_key("", "secret")
    with pytest.raises(ValueError):
        vault.set_key("gemini", "   ")


def test_parse_agent_response_variants():
    cursor = NormalizedPoint(x=0.5, y=0.5, monitor_id="mon-2")

    fenced = '```json\n[{"action_type": "CLICK", "target": {"x": 0.25, "y": 0.75}}]\n```'
    parsed = parse_agent_response(fenced, cursor)
    assert len(parsed) == 1
    assert parsed[0].action_type == ActionType.CLICK
    assert parsed[0].target == NormalizedPoint(x=0.25, y=0.75, monitor_id="mon-2")

    plain = parse_agent_response("Press Cmd+S to save your file.", cursor)
    assert len(plain) == 1
    assert plain[0].action_type == ActionType.ANSWER
    assert "Cmd+S" in (plain[0].text or "")

    assert parse_agent_response("   ", cursor) == []


@pytest.mark.asyncio
async def test_provider_adapters_with_mocked_clients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cursor = NormalizedPoint(x=0.5, y=0.5, monitor_id="d0")
    img_b64 = "data:image/png;base64," + base64.b64encode(b"fake-png-bytes").decode("ascii")

    # GeminiAdapter
    gemini_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(
                    return_value=SimpleNamespace(
                        text='{"actions": [{"action_type": "MOVE", "target": {"x": 0.1, "y": 0.2}, "confidence": 0.9, "risk_level": "safe", "reason": "aim"}]}'
                    )
                )
            )
        )
    )
    gemini = GeminiAdapter(client=gemini_client)
    g_actions = await gemini.plan_or_answer("move mouse", img_b64, cursor)
    assert len(g_actions) == 1 and g_actions[0].action_type == ActionType.MOVE
    gemini_client.aio.models.generate_content.assert_awaited_once()

    # OpenAIAdapter
    openai_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    return_value=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Use Ctrl+C"))]
                    )
                )
            )
        )
    )
    oai = OpenAIAdapter(client=openai_client)
    o_actions = await oai.plan_or_answer("how to copy?", img_b64, cursor)
    assert len(o_actions) == 1 and o_actions[0].action_type == ActionType.ANSWER

    # ClaudeAdapter
    claude_client = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(
                return_value=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="text",
                            text='[{"action_type": "HOTKEY", "keys": ["ctrl", "s"], "confidence": 0.95, "risk_level": "risky", "reason": "save"}]',
                        )
                    ]
                )
            )
        )
    )
    claude = ClaudeAdapter(client=claude_client)
    c_actions = await claude.plan_or_answer("save", img_b64, cursor)
    assert len(c_actions) == 1 and c_actions[0].action_type == ActionType.HOTKEY
    assert c_actions[0].keys == ["ctrl", "s"]

    # CustomOpenAICompatAdapter works without an API key
    vault = SecretVault(fallback_path=tmp_path / "empty.enc")
    monkeypatch.setattr("magic_daemon.agents.base.keyring.get_password", MagicMock(return_value=None))
    monkeypatch.delenv("CUSTOM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MAGIC_POINTER_CUSTOM_API_KEY", raising=False)

    custom = CustomOpenAICompatAdapter(base_url="http://localhost:11434/v1", vault=vault)
    client = custom._get_client()
    assert str(client.base_url).startswith("http://localhost:11434/v1")

    # Missing key raises ValueError for cloud adapter
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("MAGIC_POINTER_GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Missing API key"):
        await GeminiAdapter(vault=vault).plan_or_answer("hi", None, cursor)
