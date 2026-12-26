from pathlib import Path
import subprocess
import pytest

from magic_daemon.protocol import (
    ActionType,
    ClientMessage,
    NormalizedPoint,
    ProposedAction,
    ServerMessage,
)
from scripts.bootstrap import detect_accelerator, ensure_venv


def test_normalized_point_rejects_out_of_bounds():
    with pytest.raises(ValueError):
        NormalizedPoint(x=1.2, y=0.5, monitor_id="display-0")
    with pytest.raises(ValueError):
        NormalizedPoint(x=0.5, y=-0.01, monitor_id="display-0")


def test_proposed_action_roundtrip():
    act = ProposedAction(
        action_type=ActionType.CLICK,
        target=NormalizedPoint(x=0.25, y=0.75, monitor_id="display-1"),
        confidence=0.91,
        risk_level="safe",
        reason="Click submit",
    )
    restored = ProposedAction.model_validate_json(act.model_dump_json())
    assert restored == act


def test_client_and_server_message_roundtrip():
    client_msg = ClientMessage(
        type="summon",
        request_id="req-1",
        prompt="Click submit",
        provider="gemini",
        app_name="Firefox",
        window_title="Form",
        cursor=NormalizedPoint(x=0.5, y=0.5, monitor_id="display-0"),
    )
    assert ClientMessage.model_validate_json(client_msg.model_dump_json()) == client_msg

    server_msg = ServerMessage(
        type="confirm_request",
        request_id="req-1",
        actions=[
            ProposedAction(
                action_type=ActionType.CLICK,
                target=NormalizedPoint(x=0.5, y=0.5, monitor_id="display-0"),
                confidence=0.95,
                risk_level="risky",
                reason="Submit form",
            )
        ],
        requires_confirmation=True,
    )
    assert ServerMessage.model_validate_json(server_msg.model_dump_json()) == server_msg


def test_detect_accelerator_returns_valid_device():
    assert detect_accelerator() in {"cuda", "mps", "cpu"}


def test_ensure_venv_respects_custom_python_override(tmp_path: Path):
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n")
    fake_py.chmod(0o755)
    assert ensure_venv(tmp_path / ".venv", custom_python=fake_py) == fake_py


def test_ensure_venv_rejects_missing_or_non_executable_custom_python(tmp_path: Path):
    missing_py = tmp_path / "missing_python"
    with pytest.raises(FileNotFoundError):
        ensure_venv(tmp_path / ".venv", custom_python=missing_py)

    non_exec_py = tmp_path / "non_exec_python"
    non_exec_py.write_text("#!/bin/sh\n")
    non_exec_py.chmod(0o644)
    with pytest.raises(PermissionError):
        ensure_venv(tmp_path / ".venv", custom_python=non_exec_py)


def test_ensure_venv_bootstraps_with_uv_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[list[str]] = []

    def fake_which(name: str) -> str | None:
        return "/usr/local/bin/uv" if name == "uv" else None

    def fake_run(cmd: list[str], check: bool = False, **kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[1] == "venv":
            venv_path = Path(cmd[2])
            py_path = venv_path / "bin" / "python"
            py_path.parent.mkdir(parents=True, exist_ok=True)
            py_path.write_text("#!/bin/sh\n")
            py_path.chmod(0o755)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("scripts.bootstrap.shutil.which", fake_which)
    monkeypatch.setattr("scripts.bootstrap.subprocess.run", fake_run)

    venv_dir = tmp_path / ".venv"
    result = ensure_venv(venv_dir)
    assert result == venv_dir / "bin" / "python"
    assert len(calls) == 2
    assert calls[0][:2] == ["/usr/local/bin/uv", "venv"]
    assert calls[1][:3] == ["/usr/local/bin/uv", "pip", "install"]


def test_ensure_venv_recovers_from_half_bootstrapped_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    venv_dir = tmp_path / ".venv"
    py_path = venv_dir / "bin" / "python"
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_text("#!/bin/sh\n")
    py_path.chmod(0o755)

    installed = False
    uv_calls: list[list[str]] = []

    def fake_which(name: str) -> str | None:
        return "/usr/local/bin/uv" if name == "uv" else None

    def fake_run(cmd: list[str], check: bool = False, **kwargs) -> subprocess.CompletedProcess:
        nonlocal installed
        if cmd[0] == str(py_path) and cmd[1:3] == ["-c", "import magic_daemon"]:
            return subprocess.CompletedProcess(cmd, 0 if installed else 1)
        uv_calls.append(cmd)
        if cmd[1:3] == ["pip", "install"]:
            installed = True
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("scripts.bootstrap.shutil.which", fake_which)
    monkeypatch.setattr("scripts.bootstrap.subprocess.run", fake_run)

    # Half-bootstrapped venv: bin/python exists, but magic_daemon is not importable yet.
    result = ensure_venv(venv_dir)
    assert result == py_path
    assert len(uv_calls) == 1
    assert uv_calls[0][:3] == ["/usr/local/bin/uv", "pip", "install"]

    # Second call: magic_daemon is now importable, so ensure_venv returns early without invoking uv.
    uv_calls.clear()
    assert ensure_venv(venv_dir) == py_path
    assert uv_calls == []


def test_ensure_venv_cleans_up_newly_created_venv_on_install_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fake_which(name: str) -> str | None:
        return "/usr/local/bin/uv" if name == "uv" else None

    def fake_run(cmd: list[str], check: bool = False, **kwargs) -> subprocess.CompletedProcess:
        if cmd[1] == "venv":
            venv_path = Path(cmd[2])
            py_path = venv_path / "bin" / "python"
            py_path.parent.mkdir(parents=True, exist_ok=True)
            py_path.write_text("#!/bin/sh\n")
            py_path.chmod(0o755)
            return subprocess.CompletedProcess(cmd, 0)
        if cmd[1:3] == ["pip", "install"]:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("scripts.bootstrap.shutil.which", fake_which)
    monkeypatch.setattr("scripts.bootstrap.subprocess.run", fake_run)

    venv_dir = tmp_path / ".venv"
    with pytest.raises(subprocess.CalledProcessError):
        ensure_venv(venv_dir)
    assert not venv_dir.exists()
