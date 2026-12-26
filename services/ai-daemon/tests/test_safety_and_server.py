from __future__ import annotations

import base64
import io
import threading
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from PIL import Image
import pytest
from starlette.websockets import WebSocketDisconnect

from magic_daemon.exclusions import ExclusionRules
from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction, ServerMessage
from magic_daemon.recorder import RollingBufferRecorder
from magic_daemon.safety import classify_action_risk
from magic_daemon.server import (
    BUFFER_DIR_ENV,
    CHECKPOINT_DIR_ENV,
    DEFAULT_HOST,
    SESSION_TOKEN_ENV,
    bind_loopback_host,
    create_app,
    create_app_from_env,
)


def test_safety_classifier_flags_destructive_and_terminal_actions():
    safe_act = ProposedAction(
        action_type=ActionType.SCROLL,
        confidence=0.9,
        risk_level="safe",
        reason="Scroll down",
    )
    risky_type = ProposedAction(
        action_type=ActionType.TYPE,
        text="rm -rf /tmp/x",
        confidence=0.9,
        risk_level="safe",
        reason="Run shell",
    )
    risky_click = ProposedAction(
        action_type=ActionType.CLICK,
        target=NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
        confidence=0.9,
        risk_level="safe",
        reason="Click Send Email",
    )
    assert classify_action_risk(safe_act, "Firefox", "Docs") == "safe"
    assert classify_action_risk(risky_type, "Terminal", "bash") == "risky"
    assert classify_action_risk(risky_click, "Mail", "Compose") == "risky"


def test_safety_classifier_handles_terminal_hotkeys_keywords_and_qa_answers():
    terminal_hotkey = ProposedAction(
        action_type=ActionType.HOTKEY,
        keys=["ctrl", "c"],
        confidence=0.9,
        risk_level="safe",
        reason="Interrupt process",
    )
    benign_editor_type = ProposedAction(
        action_type=ActionType.TYPE,
        text="hello payload",
        confidence=0.9,
        risk_level="safe",
        reason="Type payload example",
    )
    sudo_type = ProposedAction(
        action_type=ActionType.TYPE,
        text="sudo apt update",
        confidence=0.9,
        risk_level="safe",
        reason="Update packages",
    )
    qa_answer = ProposedAction(
        action_type=ActionType.ANSWER,
        text="Use rm -rf carefully or sudo to remove files.",
        confidence=1.0,
        risk_level="safe",
        reason="Q&A explanation",
    )
    purchase_click = ProposedAction(
        action_type=ActionType.CLICK,
        target=NormalizedPoint(x=0.7, y=0.8, monitor_id="d0"),
        confidence=0.88,
        risk_level="safe",
        reason="Click Purchase Now",
    )

    assert classify_action_risk(terminal_hotkey, "Alacritty", "zsh") == "risky"
    assert classify_action_risk(benign_editor_type, "Code", "notes.md") == "safe"
    assert classify_action_risk(sudo_type, "Code", "notes.md") == "risky"
    assert classify_action_risk(qa_answer, "Terminal", "bash") == "safe"
    assert classify_action_risk(purchase_click, "Chrome", "Checkout") == "risky"


def test_server_requires_token_and_blocks_excluded_app_from_byok():
    router = AsyncMock()
    app = create_app("secret-tok", router, ExclusionRules(["1Password"], []))
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert (
        client.post(
            "/summon",
            json={
                "prompt": "hi",
                "app_name": "Code",
                "window_title": "a.py",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            },
        ).status_code
        == 401
    )
    assert client.post("/abort").status_code == 401

    res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "read password",
            "app_name": "1Password",
            "window_title": "Vault",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
        },
    )
    assert res.status_code == 403
    router.route.assert_not_called()


def test_server_reclassifies_actions_and_triggers_abort_event():
    router = AsyncMock()
    router.route.return_value = [
        ProposedAction(
            action_type=ActionType.CLICK,
            target=NormalizedPoint(x=0.4, y=0.6, monitor_id="d0"),
            confidence=0.92,
            risk_level="safe",
            reason="Click Delete Account",
        )
    ]
    app = create_app("secret-tok", router, ExclusionRules(["1Password"], [r"(?i)incognito"]))
    client = TestClient(app)

    res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "delete my account",
            "app_name": "Firefox",
            "window_title": "Settings",
            "cursor": {"x": 0.4, "y": 0.6, "monitor_id": "d0"},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["requires_confirmation"] is True
    assert body["actions"][0]["risk_level"] == "risky"

    # Excluded window title must also be blocked with 403 before router.route
    router.route.reset_mock()
    incognito_res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "summarize page",
            "app_name": "Firefox",
            "window_title": "Private - Incognito",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
        },
    )
    assert incognito_res.status_code == 403
    router.route.assert_not_called()

    # Abort endpoint must require auth and set abort_event immediately
    abort_res = client.post("/abort", headers={"Authorization": "Bearer secret-tok"})
    assert abort_res.status_code == 200
    assert app.state.abort_event.is_set()


def test_websocket_auth_exclusion_safety_and_abort():
    router = AsyncMock()
    router.route.return_value = [
        ProposedAction(
            action_type=ActionType.TYPE,
            text="submit order",
            confidence=0.9,
            risk_level="safe",
            reason="Submit order",
        )
    ]
    app = create_app("ws-secret", router, ExclusionRules(["Bitwarden"], []))
    client = TestClient(app)

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws?token=wrong-token"):
            pass

    with client.websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json({"type": "ping", "request_id": "p1"})
        pong = ServerMessage.model_validate(ws.receive_json())
        assert pong.type == "pong"
        assert pong.request_id == "p1"

        # Excluded app over WebSocket must return error without calling router.route
        ws.send_json(
            {
                "type": "summon",
                "request_id": "req-excl",
                "prompt": "autofill",
                "app_name": "Bitwarden",
                "window_title": "Vault",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            }
        )
        excl_msg = ServerMessage.model_validate(ws.receive_json())
        assert excl_msg.type == "error"
        router.route.assert_not_called()

        # Risky action over WebSocket must emit confirm_request and support confirm/abort
        ws.send_json(
            {
                "type": "summon",
                "request_id": "req-risk",
                "prompt": "place order",
                "app_name": "Chrome",
                "window_title": "Checkout",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            }
        )
        confirm_msg = ServerMessage.model_validate(ws.receive_json())
        assert confirm_msg.type == "confirm_request"
        assert confirm_msg.requires_confirmation is True
        assert confirm_msg.actions[0].risk_level == "risky"

        ws.send_json({"type": "confirm", "request_id": "req-risk", "approved": True})
        approved_msg = ServerMessage.model_validate(ws.receive_json())
        assert approved_msg.type == "action"
        assert len(approved_msg.actions) == 1

        ws.send_json({"type": "abort", "request_id": "req-abort"})
        aborted_msg = ServerMessage.model_validate(ws.receive_json())
        assert aborted_msg.type == "aborted"
        assert app.state.abort_event.is_set()


def test_websocket_abort_cancels_inflight_summon():
    started = threading.Event()
    finished = threading.Event()

    async def slow_route(prompt, provider, patch_img, full_img, history, cursor, abort_event, **kwargs):
        started.set()
        try:
            await abort_event.wait()
        finally:
            finished.set()
        return []

    router = AsyncMock()
    router.route.side_effect = slow_route
    app = create_app("ws-secret", router, ExclusionRules([], []))
    client = TestClient(app)

    with client.websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json(
            {
                "type": "summon",
                "request_id": "req-slow",
                "prompt": "run long task",
                "provider": "openclaw",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.2, "y": 0.2, "monitor_id": "d0"},
            }
        )
        assert started.wait(timeout=2.0)
        assert started.is_set()
        ws.send_json({"type": "abort", "request_id": "req-slow"})
        msg1 = ServerMessage.model_validate(ws.receive_json())
        assert msg1.type == "aborted"
        assert app.state.abort_event.is_set()
        assert finished.wait(timeout=2.0)


def test_http_abort_cancels_inflight_ws_summon():
    started = threading.Event()
    finished = threading.Event()

    async def slow_route(prompt, provider, patch_img, full_img, history, cursor, abort_event, **kwargs):
        started.set()
        try:
            await abort_event.wait()
        finally:
            finished.set()
        return []

    router = AsyncMock()
    router.route.side_effect = slow_route
    app = create_app("ws-secret", router, ExclusionRules([], []))
    client = TestClient(app)

    with client.websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json(
            {
                "type": "summon",
                "request_id": "req-http-abort",
                "prompt": "run long task",
                "provider": "openclaw",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.2, "y": 0.2, "monitor_id": "d0"},
            }
        )
        assert started.wait(timeout=2.0)
        assert started.is_set()
        abort_res = client.post("/abort", headers={"Authorization": "Bearer ws-secret"})
        assert abort_res.status_code == 200
        msg1 = ServerMessage.model_validate(ws.receive_json())
        assert msg1.type == "aborted"
        assert msg1.request_id == "req-http-abort"
        assert finished.wait(timeout=2.0)


def test_loopback_binding_and_ws_qa_and_malformed_json():
    assert DEFAULT_HOST == "127.0.0.1"
    assert bind_loopback_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(ValueError):
        bind_loopback_host("0.0.0.0")

    router = AsyncMock()
    router.route.return_value = [
        ProposedAction(
            action_type=ActionType.ANSWER,
            text="This function computes the sum.",
            confidence=1.0,
            risk_level="safe",
            reason="Q&A",
        )
    ]
    app = create_app("ws-qa", router, ExclusionRules(["1Password"], []))
    client = TestClient(app)

    with client.websocket_connect("/ws?token=ws-qa") as ws:
        ws.send_text("not-valid-json")
        err_msg = ServerMessage.model_validate(ws.receive_json())
        assert err_msg.type == "error"

        ws.send_json(
            {
                "type": "buffer_frame",
                "request_id": "bf-1",
                "app_name": "1Password",
                "window_title": "Vault",
            }
        )
        bf_msg = ServerMessage.model_validate(ws.receive_json())
        assert bf_msg.type == "status"
        assert bf_msg.message == "skipped"

        ws.send_json(
            {
                "type": "summon",
                "request_id": "qa-1",
                "prompt": "explain this function",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.3, "y": 0.4, "monitor_id": "d0"},
            }
        )
        ans_msg = ServerMessage.model_validate(ws.receive_json())
        assert ans_msg.type == "answer"
        assert ans_msg.requires_confirmation is False
        assert ans_msg.actions[0].action_type == ActionType.ANSWER


def test_create_app_from_env_requires_token_and_serves_health_and_auth(monkeypatch, tmp_path):
    monkeypatch.delenv(SESSION_TOKEN_ENV, raising=False)
    with pytest.raises(RuntimeError, match=SESSION_TOKEN_ENV):
        create_app_from_env()

    monkeypatch.setenv(SESSION_TOKEN_ENV, "env-session-secret")
    monkeypatch.setenv(CHECKPOINT_DIR_ENV, str(tmp_path / "ckpts"))
    monkeypatch.setenv(BUFFER_DIR_ENV, str(tmp_path / "buffer"))
    app = create_app_from_env()
    assert isinstance(app.state.recorder, RollingBufferRecorder)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "aborted": False}

    unauth = client.post(
        "/summon",
        json={
            "prompt": "hi",
            "app_name": "Code",
            "window_title": "a.py",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
        },
    )
    assert unauth.status_code == 401


def _sample_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 40, 60)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_summon_strips_data_uri_and_rejects_malformed_screenshot():
    router = AsyncMock()
    router.route.return_value = [
        ProposedAction(
            action_type=ActionType.ANSWER,
            text="Looks good",
            confidence=1.0,
            risk_level="safe",
            reason="Q&A",
        )
    ]
    app = create_app("secret-tok", router, ExclusionRules([], []))
    client = TestClient(app)

    raw_b64 = _sample_png_b64()
    data_uri = f"data:image/png;base64,{raw_b64}"

    # HTTP valid data URI strips prefix and decodes patch/full images
    ok_res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "what is here",
            "app_name": "Code",
            "window_title": "main.py",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            "screenshot_b64": data_uri,
        },
    )
    assert ok_res.status_code == 200
    call_kwargs = router.route.call_args.kwargs
    assert call_kwargs["full_img"] is not None
    assert call_kwargs["patch_img"] is not None
    assert call_kwargs["screen_b64"] == raw_b64

    # HTTP malformed base64 rejects with 400 and never calls router.route
    router.route.reset_mock()
    bad_res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "what is here",
            "app_name": "Code",
            "window_title": "main.py",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            "screenshot_b64": "!!!not-base64!!!",
        },
    )
    assert bad_res.status_code == 400
    router.route.assert_not_called()

    # HTTP valid base64 of non-image bytes rejects with 400
    bad_img_b64 = base64.b64encode(b"not an image").decode("ascii")
    bad_img_res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "prompt": "what is here",
            "app_name": "Code",
            "window_title": "main.py",
            "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
            "screenshot_b64": bad_img_b64,
        },
    )
    assert bad_img_res.status_code == 400
    router.route.assert_not_called()

    # WS malformed screenshot emits error without calling router.route
    with client.websocket_connect("/ws?token=secret-tok") as ws:
        ws.send_json(
            {
                "type": "summon",
                "request_id": "ws-bad-img",
                "prompt": "explain",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
                "screenshot_b64": "not-valid-base64@@@",
            }
        )
        err_msg = ServerMessage.model_validate(ws.receive_json())
        assert err_msg.type == "error"
        assert err_msg.request_id == "ws-bad-img"
        router.route.assert_not_called()

        # WS valid data URI succeeds
        ws.send_json(
            {
                "type": "summon",
                "request_id": "ws-good-img",
                "prompt": "explain",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
                "screenshot_b64": data_uri,
            }
        )
        ans_msg = ServerMessage.model_validate(ws.receive_json())
        assert ans_msg.type == "answer"
        assert router.route.call_args.kwargs["full_img"] is not None
        assert router.route.call_args.kwargs["screen_b64"] == raw_b64


def test_ws_confirm_unknown_request_id_returns_error():
    router = AsyncMock()
    app = create_app("ws-secret", router, ExclusionRules([], []))
    client = TestClient(app)

    with client.websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json({"type": "confirm", "request_id": "missing-id", "approved": True})
        msg = ServerMessage.model_validate(ws.receive_json())
        assert msg.type == "error"
        assert msg.request_id == "missing-id"
        assert "missing-id" in (msg.message or "")


def test_ws_buffer_frame_records_via_recorder_and_reports_skipped_or_error(tmp_path):
    router = AsyncMock()
    rules = ExclusionRules(["1Password"], [])
    raw_b64 = _sample_png_b64()

    # Without recorder configured, valid buffer_frame is skipped (not falsely "buffered")
    app_no_rec = create_app("ws-secret", router, rules, recorder=None)
    with TestClient(app_no_rec).websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json(
            {
                "type": "buffer_frame",
                "request_id": "bf-norec",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
                "screenshot_b64": raw_b64,
            }
        )
        msg = ServerMessage.model_validate(ws.receive_json())
        assert msg.type == "status"
        assert msg.message == "skipped"

    # With recorder configured, stores valid non-excluded frames and rejects bad payloads
    recorder = RollingBufferRecorder(tmp_path / "buf", max_bytes=1024 * 1024, rules=rules)
    app_with_rec = create_app("ws-secret", router, rules, recorder=recorder)
    with TestClient(app_with_rec).websocket_connect("/ws?token=ws-secret") as ws:
        ws.send_json(
            {
                "type": "buffer_frame",
                "request_id": "bf-ok",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.25, "y": 0.75, "monitor_id": "d1"},
                "screenshot_b64": f"data:image/png;base64,{raw_b64}",
                "payload": {"event_type": "click", "timestamp_ms": 12345},
            }
        )
        ok_msg = ServerMessage.model_validate(ws.receive_json())
        assert ok_msg.type == "status"
        assert ok_msg.message == "buffered"
        assert len(recorder.recent(10)) == 1
        assert recorder.recent(10)[0].timestamp_ms == 12345
        assert recorder.recent(10)[0].monitor_id == "d1"

        # Missing screenshot_b64 returns error
        ws.send_json(
            {
                "type": "buffer_frame",
                "request_id": "bf-missing",
                "app_name": "Code",
                "window_title": "main.py",
                "cursor": {"x": 0.25, "y": 0.75, "monitor_id": "d1"},
            }
        )
        missing_msg = ServerMessage.model_validate(ws.receive_json())
        assert missing_msg.type == "error"

        # Excluded app skips without recording
        ws.send_json(
            {
                "type": "buffer_frame",
                "request_id": "bf-excl",
                "app_name": "1Password",
                "window_title": "Vault",
                "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d1"},
                "screenshot_b64": raw_b64,
            }
        )
        excl_msg = ServerMessage.model_validate(ws.receive_json())
        assert excl_msg.type == "status"
        assert excl_msg.message == "skipped"
        assert len(recorder.recent(10)) == 1
