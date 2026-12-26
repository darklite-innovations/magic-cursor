import asyncio
import base64
import os
from pathlib import Path
import sys
import time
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


def test_secret_vault_uses_separate_enc_and_mac_keys_and_0600_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from magic_daemon.agents.base import _current_user_id, _derive_local_keys

    enc_key, mac_key = _derive_local_keys(b"0123456789abcdef")
    assert len(enc_key) == 32
    assert len(mac_key) == 32
    assert enc_key != mac_key

    # No os.getlogin() requirement on headless/non-TTY environments
    monkeypatch.setattr("magic_daemon.agents.base.getpass.getuser", lambda: "headless-user")
    assert _current_user_id()

    fallback_file = tmp_path / "secrets.enc"
    vault = SecretVault(service_name="magic-pointer-hardening", fallback_path=fallback_file)
    monkeypatch.setattr("magic_daemon.agents.base.keyring.set_password", MagicMock(side_effect=KeyringError("locked")))
    monkeypatch.setattr("magic_daemon.agents.base.keyring.get_password", MagicMock(side_effect=KeyringError("locked")))

    vault.set_key("openai", "sk-hardened-key")
    assert (fallback_file.stat().st_mode & 0o777) == 0o600
    assert vault.get_key("openai") == "sk-hardened-key"


@pytest.mark.asyncio
async def test_openclaw_bridge_raises_runtime_error_on_nonzero_exit():
    script = "import sys; print('Error: auth failed'); sys.stderr.write('boom detail'); sys.exit(2)"
    bridge = OpenClawBridge(command=[sys.executable, "-c", script])
    with pytest.raises(RuntimeError, match="exited with code 2.*boom detail"):
        await bridge.run_task("do work", asyncio.Event())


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


@pytest.mark.asyncio
async def test_openclaw_bridge_default_grace_and_kills_process_tree(tmp_path: Path):
    default_bridge = OpenClawBridge()
    assert default_bridge.terminate_grace_seconds == pytest.approx(0.03)
    assert default_bridge.terminate_grace_seconds < 0.05

    child_pid_file = tmp_path / "child.pid"
    # Parent spawns a detached-pipe child (both ignoring SIGTERM) to verify process-group SIGKILL
    parent_script = (
        "import pathlib, signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "child_code = \"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\"; "
        "child = subprocess.Popen([sys.executable, '-c', child_code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid)); "
        "time.sleep(30)"
    )
    bridge = OpenClawBridge(command=[sys.executable, "-c", parent_script])
    abort_event = asyncio.Event()
    task = asyncio.create_task(bridge.run_task("spawn tree", abort_event))

    deadline = time.monotonic() + 2.0
    while not child_pid_file.exists() or not child_pid_file.read_text().strip():
        assert time.monotonic() < deadline, "Child process did not start in time"
        await asyncio.sleep(0.01)

    child_pid = int(child_pid_file.read_text().strip())
    abort_start = time.monotonic()
    abort_event.set()
    result = await asyncio.wait_for(task, timeout=1.0)
    abort_elapsed = time.monotonic() - abort_start

    assert result == []
    assert abort_elapsed < 0.2

    # Wait briefly for OS to reap the SIGKILLed child process
    reap_deadline = time.monotonic() + 0.5
    while time.monotonic() < reap_deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail(f"Child process {child_pid} survived process-group termination")


def test_byok_adapters_rebuild_client_on_runtime_key_or_base_url_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    vault = SecretVault(service_name="magic-pointer-refresh-test", fallback_path=tmp_path / "secrets.enc")
    monkeypatch.setattr("magic_daemon.agents.base.keyring.set_password", MagicMock(side_effect=KeyringError("locked")))
    monkeypatch.setattr("magic_daemon.agents.base.keyring.get_password", MagicMock(side_effect=KeyringError("locked")))

    created_gemini: list[str] = []
    created_openai: list[tuple[str, str | None]] = []
    created_claude: list[str] = []

    def fake_gemini_client(*, api_key: str):
        obj = SimpleNamespace(api_key=api_key)
        created_gemini.append(api_key)
        return obj

    def fake_openai_client(*, api_key: str, base_url: str | None = None):
        obj = SimpleNamespace(api_key=api_key, base_url=base_url)
        created_openai.append((api_key, base_url))
        return obj

    def fake_claude_client(*, api_key: str):
        obj = SimpleNamespace(api_key=api_key)
        created_claude.append(api_key)
        return obj

    monkeypatch.setattr("magic_daemon.agents.providers.genai.Client", fake_gemini_client)
    monkeypatch.setattr("magic_daemon.agents.providers.openai.AsyncOpenAI", fake_openai_client)
    monkeypatch.setattr("magic_daemon.agents.providers.anthropic.AsyncAnthropic", fake_claude_client)

    # GeminiAdapter
    vault.set_key("gemini", "gem-key-1")
    gemini = GeminiAdapter(vault=vault)
    g1 = gemini._get_client()
    g2 = gemini._get_client()
    assert g1 is g2
    assert g1.api_key == "gem-key-1"

    vault.set_key("gemini", "gem-key-2")
    g3 = gemini._get_client()
    assert g3 is not g1
    assert g3.api_key == "gem-key-2"
    assert created_gemini == ["gem-key-1", "gem-key-2"]

    # OpenAIAdapter (key update + base_url update)
    vault.set_key("openai", "oai-key-1")
    oai = OpenAIAdapter(vault=vault, base_url="https://api.example.com/v1")
    o1 = oai._get_client()
    assert oai._get_client() is o1
    assert o1.api_key == "oai-key-1"

    vault.set_key("openai", "oai-key-2")
    o2 = oai._get_client()
    assert o2 is not o1
    assert o2.api_key == "oai-key-2"

    oai.base_url = "https://api.other.example.com/v1"
    o3 = oai._get_client()
    assert o3 is not o2
    assert o3.base_url == "https://api.other.example.com/v1"
    assert created_openai == [
        ("oai-key-1", "https://api.example.com/v1"),
        ("oai-key-2", "https://api.example.com/v1"),
        ("oai-key-2", "https://api.other.example.com/v1"),
    ]

    # ClaudeAdapter
    vault.set_key("claude", "ant-key-1")
    claude = ClaudeAdapter(vault=vault)
    c1 = claude._get_client()
    assert claude._get_client() is c1
    vault.set_key("claude", "ant-key-2")
    c2 = claude._get_client()
    assert c2 is not c1
    assert c2.api_key == "ant-key-2"
    assert created_claude == ["ant-key-1", "ant-key-2"]


@pytest.mark.asyncio
async def test_router_bypasses_local_policy_for_qa_and_respects_mode():
    local_action = ProposedAction(
        action_type=ActionType.CLICK,
        target=NormalizedPoint(x=0.3, y=0.4, monitor_id="d0"),
        confidence=0.95,
        risk_level="safe",
        reason="Local policy confident",
    )
    mock_policy = MagicMock(spec=PolicyInferenceEngine)
    mock_policy.predict.return_value = local_action

    qa_answer = [
        ProposedAction(
            action_type=ActionType.ANSWER,
            text="That is a submit button.",
            confidence=1.0,
            risk_level="safe",
            reason="Q&A",
        )
    ]
    mock_adapter = AsyncMock()
    mock_adapter.plan_or_answer.return_value = qa_answer

    router = HybridRouter(
        local_policy=mock_policy,
        adapters={"gemini": mock_adapter},
        openclaw=OpenClawBridge(),
    )
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    cursor = NormalizedPoint(x=0.5, y=0.5, monitor_id="d0")

    # 1. Q&A prompts with screen context in auto mode bypass local_policy.predict
    for qa_prompt in (
        "explain this error",
        "what is highlighted here",
        "why is the build failing",
        "how do I export this",
        "summarize the screen",
        "describe this dialog",
        "is the download complete?",
    ):
        mock_policy.predict.reset_mock()
        mock_adapter.plan_or_answer.reset_mock()
        actions = await router.route(qa_prompt, "gemini", img, img, [0.0] * 16, cursor, asyncio.Event())
        assert actions == qa_answer
        mock_policy.predict.assert_not_called()
        mock_adapter.plan_or_answer.assert_awaited_once()
        _, passed_screen_b64, _ = mock_adapter.plan_or_answer.call_args.args
        assert passed_screen_b64 is not None

    # 2. Explicit mode="qa" bypasses local policy even for imperative wording
    mock_policy.predict.reset_mock()
    mock_adapter.plan_or_answer.reset_mock()
    actions = await router.route(
        "click save",
        "gemini",
        img,
        img,
        [0.0] * 16,
        cursor,
        asyncio.Event(),
        mode="qa",
    )
    assert actions == qa_answer
    mock_policy.predict.assert_not_called()
    mock_adapter.plan_or_answer.assert_awaited_once()

    # 3. Explicit mode="action" routes through local policy even for question wording
    mock_policy.predict.reset_mock()
    mock_adapter.plan_or_answer.reset_mock()
    actions = await router.route(
        "explain this?",
        "gemini",
        img,
        img,
        [0.0] * 16,
        cursor,
        asyncio.Event(),
        mode="action",
    )
    assert actions == [local_action]
    mock_policy.predict.assert_called_once()
    mock_adapter.plan_or_answer.assert_not_awaited()

    # 4. Action prompt containing question word mid-sentence still uses local policy in auto mode
    mock_policy.predict.reset_mock()
    mock_adapter.plan_or_answer.reset_mock()
    actions = await router.route(
        "click the describe button",
        "gemini",
        img,
        img,
        [0.0] * 16,
        cursor,
        asyncio.Event(),
    )
    assert actions == [local_action]
    mock_policy.predict.assert_called_once()
    mock_adapter.plan_or_answer.assert_not_awaited()
