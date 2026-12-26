# Magic Pointer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Magic Pointer, a cross-platform desktop AI cursor overlay and autonomous computer-use system powered by a from-scratch PyTorch vision-action model and background BYOK agents.

**Architecture:** A Tauri (Rust + React/TypeScript) desktop shell renders a transparent, click-through-when-idle overlay, captures global hotkeys/wiggle triggers and `<50ms` `Esc` aborts, and exposes cross-platform OS screen-capture and input-injection primitives. It communicates over an authenticated `127.0.0.1` WebSocket/HTTP channel with a local Python AI & Training Daemon (`uv`-managed) that runs the rolling-buffer recorder, from-scratch PyTorch Hybrid Grounder + Next-Action Predictor, BYOK agent router (including OpenClaw CLI/MCP bridge), and safety gate.

**Tech Stack:** Rust (`tauri` v2, `rdev`, `enigo`, `xcap`), React + TypeScript + Vite, Python 3.10+ (`uv`, `fastapi`, `uvicorn`, `websockets`, `torch`, `pillow`, `pydantic`, `keyring`, `google-genai`, `openai`, `anthropic`).

**Spec:** `docs/superpowers/specs/2026-12-26-magic-pointer-design.md`

## Global Constraints

- **Coordinate Normalization:** All screen captures, cursor coordinates, and model predictions MUST use normalized `[0, 1]` coordinates per display plus `monitor_id`.
- **Cross-Platform Day One:** Support Linux (X11 and Wayland), Windows, and macOS behind clean OS-abstraction layers.
- **Panic Abort Latency:** Pressing `Esc` (or Panic hotkey) MUST preempt autonomous input at the OS-hook level within `<50ms` and terminate any active subprocess (including OpenClaw).
- **Strict Idle Click-Through:** The overlay MUST be strictly click-through when idle and never block normal desktop clicks.
- **Privacy & Exclusions:** Never capture or log keystrokes/screenshots when an excluded window/app is focused, and never send excluded-app content to BYOK cloud APIs.
- **From-Scratch Model:** `models/magic_policy/` MUST train from scratch without requiring pretrained weights, and run on consumer GPUs, Apple Silicon MPS, or CPU fallback.
- **Local IPC & Secrets Security:** Bind daemon strictly to `127.0.0.1` with per-session local token auth; store BYOK keys in OS keychain / encrypted local store (never hardcoded or logged).
- **Runtime Lifecycle:** Auto-managed `uv` venv bootstrap on first launch with CPU/CUDA/MPS detection, plus a Settings override for a user-managed Python environment.

## Review Focus

- **Excluded app focused mid-recording or during summon:** Rolling buffer must immediately skip/drop screenshots and keystrokes, and daemon must refuse to send excluded-app context to BYOK cloud APIs (pinned in Task 2 & Task 5).
- **Panic `Esc` abort during an active OpenClaw subprocess or autonomous loop:** Abort must cancel the loop, terminate the OpenClaw child process, and release held modifier keys within `<50ms` (pinned in Task 4, Task 5, & Task 7).
- **Multi-monitor / HiDPI coordinate normalization round-trip:** Normalized `(x, y)` in `[0, 1]` on a scaled or secondary monitor must map to exact physical coordinates for `monitor_id` and clamp out-of-range predictions without crashing (pinned in Task 6).
- **Low-confidence or uninitialized PyTorch policy fallback:** When no checkpoint exists or confidence is below threshold, the router must fall back to the BYOK planner/grounder instead of emitting `(0, 0)` clicks (pinned in Task 3 & Task 5).
- **Wayland without `ydotool` or restricted window placement:** Missing `ydotool` socket or GNOME/Mutter placement restrictions must surface a setup-helper status and fall back to a centered/fixed HUD without crashing (pinned in Task 6 & Task 7).

---

### File Structure

- `services/ai-daemon/pyproject.toml` — Python daemon dependencies and pytest config.
- `services/ai-daemon/scripts/bootstrap.py` — `uv` venv bootstrapper with CPU/CUDA/MPS detection.
- `services/ai-daemon/src/magic_daemon/protocol.py` — Shared Pydantic schemas for IPC messages, actions, and coordinates.
- `services/ai-daemon/src/magic_daemon/exclusions.py` — App/window exclusion rule matcher.
- `services/ai-daemon/src/magic_daemon/recorder.py` — Bounded ring-buffer recorder and demonstration exporter.
- `services/ai-daemon/src/magic_daemon/models/magic_policy.py` — From-scratch PyTorch Hybrid Grounder + Next-Action Predictor.
- `services/ai-daemon/src/magic_daemon/models/dataset.py` — Dataset builder converting buffer/teacher trajectories to `(image_patch, full_screen_downscaled, action_history) -> (action_type, target_xy)`.
- `services/ai-daemon/src/magic_daemon/models/trainer.py` — Background PyTorch training loop with checkpointing & hot-reload.
- `services/ai-daemon/src/magic_daemon/agents/base.py` — Async BYOK agent adapter interface & keychain vault.
- `services/ai-daemon/src/magic_daemon/agents/providers.py` — Gemini, OpenAI, Claude, and custom OpenAI-compatible/Ollama adapters.
- `services/ai-daemon/src/magic_daemon/agents/openclaw_bridge.py` — CLI/MCP subprocess bridge for OpenClaw with immediate abort termination.
- `services/ai-daemon/src/magic_daemon/agents/router.py` — Hybrid Grounder + BYOK Planner orchestrator.
- `services/ai-daemon/src/magic_daemon/safety.py` — `safe` vs `risky` action classifier & confirmation gate.
- `services/ai-daemon/src/magic_daemon/server.py` — Authenticated `127.0.0.1` FastAPI + WebSocket server.
- `apps/desktop/package.json` & `apps/desktop/src-tauri/Cargo.toml` — Tauri v2 + React/TS dependencies.
- `apps/desktop/src-tauri/src/os_bridge/{mod,coords,linux,macos,windows}.rs` — Cross-platform capture, active-window metadata, input injection, Wayland `ydotool` helper, and `[0, 1]` coordinate math.
- `apps/desktop/src-tauri/src/{lib,panic,wiggle,daemon_manager}.rs` — Overlay window lifecycle, global hotkeys, wiggle detector, `<50ms` `Esc` panic hook, and Python daemon launcher.
- `apps/desktop/src/{App,types}.tsx` & `apps/desktop/src/components/{CommandPill,QaPopover,ActionReticle,ConfirmCard,SettingsModal}.tsx` — Overlay HUD, Q&A popover, confirmation card, and settings/training dashboard.

---

### Task 1: Workspace Scaffold, IPC Protocol & `uv` Runtime Bootstrap

**Files:**
- Create: `.gitignore`
- Create: `services/ai-daemon/pyproject.toml`
- Create: `services/ai-daemon/scripts/bootstrap.py`
- Create: `services/ai-daemon/src/magic_daemon/__init__.py`
- Create: `services/ai-daemon/src/magic_daemon/protocol.py`
- Test: `services/ai-daemon/tests/test_protocol_and_bootstrap.py`

**Interfaces:**
- Produces:
  - `NormalizedPoint(x: float, y: float, monitor_id: str)` (clamped/validated `[0.0, 1.0]`)
  - `ActionType(str, Enum)`: `MOVE`, `CLICK`, `DOUBLE_CLICK`, `RIGHT_CLICK`, `DRAG`, `SCROLL`, `TYPE`, `HOTKEY`, `ANSWER`, `DONE`
  - `ProposedAction(action_type: ActionType, target: NormalizedPoint | None, text: str | None, keys: list[str] | None, confidence: float, risk_level: Literal["safe", "risky"], reason: str)`
  - `detect_accelerator() -> Literal["cuda", "mps", "cpu"]`
  - `ensure_venv(venv_dir: Path, custom_python: Path | None = None) -> Path`

- [ ] **Step 1: Initialize git repo, `.gitignore`, and `services/ai-daemon/pyproject.toml`**

Initialize `git init` at `/home/darklite/Darklite_innovations/Projects/Magic_cursor`, add `.gitignore` (ignoring `.venv/`, `node_modules/`, `target/`, `*.pt`, `*.ckpt`, `buffer_data/`, `.env`), and create `pyproject.toml` with `fastapi`, `uvicorn[standard]`, `websockets`, `pydantic>=2.0`, `torch`, `pillow`, `keyring`, `httpx`, `pytest`, `pytest-asyncio`.

- [ ] **Step 2: Write the failing tests in `services/ai-daemon/tests/test_protocol_and_bootstrap.py`**

```python
import pytest
from pathlib import Path
from magic_daemon.protocol import NormalizedPoint, ActionType, ProposedAction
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

def test_detect_accelerator_returns_valid_device():
    assert detect_accelerator() in {"cuda", "mps", "cpu"}

def test_ensure_venv_respects_custom_python_override(tmp_path: Path):
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n")
    fake_py.chmod(0o755)
    assert ensure_venv(tmp_path / ".venv", custom_python=fake_py) == fake_py
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd services/ai-daemon && uv run --with pytest pytest tests/test_protocol_and_bootstrap.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'magic_daemon'`

- [ ] **Step 4: Implement `protocol.py` and `scripts/bootstrap.py`**

Implement `NormalizedPoint` (Pydantic `BaseModel` with `Field(ge=0.0, le=1.0)`), `ActionType`, `ProposedAction`, `ClientMessage`, and `ServerMessage` in `protocol.py`. Implement `detect_accelerator()` (probing `nvidia-smi` / `torch.cuda` or macOS `arm64` MPS, falling back to `"cpu"`) and `ensure_venv()` (returning `custom_python` if provided and executable, otherwise invoking `uv venv` + `uv pip install`) in `scripts/bootstrap.py`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd services/ai-daemon && uv sync && uv run pytest tests/test_protocol_and_bootstrap.py -v`
Expected: PASS (4 passed)

- [ ] **Step 6: Commit**

```bash
git add .gitignore services/ai-daemon/pyproject.toml services/ai-daemon/scripts/bootstrap.py services/ai-daemon/src/magic_daemon/__init__.py services/ai-daemon/src/magic_daemon/protocol.py services/ai-daemon/tests/test_protocol_and_bootstrap.py
git commit -m "feat: scaffold workspace, IPC protocol schemas, and uv bootstrap"
```

---

### Task 2: Rolling Buffer Recorder & App Exclusion Rules

**Files:**
- Create: `services/ai-daemon/src/magic_daemon/exclusions.py`
- Create: `services/ai-daemon/src/magic_daemon/recorder.py`
- Test: `services/ai-daemon/tests/test_recorder_exclusions.py`

**Interfaces:**
- Consumes: `NormalizedPoint`, `ActionType` from `magic_daemon.protocol`
- Produces:
  - `ExclusionRules(app_names: list[str], title_patterns: list[str])`
  - `is_excluded(app_name: str, window_title: str, rules: ExclusionRules) -> bool`
  - `BufferFrame(timestamp_ms: int, app_name: str, window_title: str, monitor_id: str, cursor: NormalizedPoint, image_bytes: bytes, event_type: str, event_payload: dict)`
  - `RollingBufferRecorder(storage_dir: Path, max_bytes: int, rules: ExclusionRules)` with `.record(frame: BufferFrame) -> bool`, `.recent(limit: int) -> list[BufferFrame]`, `.export_demonstration(segment_id: str, out_dir: Path) -> Path`

- [ ] **Step 1: Write the failing tests in `services/ai-daemon/tests/test_recorder_exclusions.py`**

```python
from pathlib import Path
from magic_daemon.exclusions import ExclusionRules, is_excluded
from magic_daemon.recorder import BufferFrame, RollingBufferRecorder
from magic_daemon.protocol import NormalizedPoint

def test_excluded_app_or_title_blocks_recording(tmp_path: Path):
    rules = ExclusionRules(
        app_names=["1Password", "Bitwarden"],
        title_patterns=[r"(?i)incognito", r"(?i)private browsing", r"(?i)bank"],
    )
    assert is_excluded("1Password", "Vault", rules) is True
    assert is_excluded("Firefox", "My Bank - Private Browsing", rules) is True
    assert is_excluded("Firefox", "GitHub - Magic Pointer", rules) is False

    rec = RollingBufferRecorder(tmp_path / "buf", max_bytes=1024 * 1024, rules=rules)
    blocked = BufferFrame(100, "Bitwarden", "Login", "d0", NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"), b"secret", "key", {"k": "p"})
    allowed = BufferFrame(200, "Code", "main.py", "d0", NormalizedPoint(x=0.2, y=0.3, monitor_id="d0"), b"img", "click", {})
    assert rec.record(blocked) is False
    assert rec.record(allowed) is True
    assert len(rec.recent(10)) == 1
    assert rec.recent(10)[0].app_name == "Code"

def test_rolling_buffer_evicts_oldest_when_over_max_bytes(tmp_path: Path):
    rec = RollingBufferRecorder(tmp_path / "buf", max_bytes=200, rules=ExclusionRules([], []))
    for i in range(5):
        rec.record(BufferFrame(i, "App", "Win", "d0", NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"), b"x" * 80, "move", {}))
    items = rec.recent(10)
    assert len(items) <= 2
    assert items[-1].timestamp_ms == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd services/ai-daemon && uv run pytest tests/test_recorder_exclusions.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `exclusions.py` and `recorder.py`**

Implement case-insensitive `app_names` matching + regex `title_patterns` in `exclusions.py` (with default presets for password managers, private browsing, and banking). Implement `RollingBufferRecorder` in `recorder.py` maintaining an in-memory + disk-backed ring buffer that enforces `max_bytes` FIFO eviction and skips writing anything when `is_excluded` is true.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd services/ai-daemon && uv run pytest tests/test_recorder_exclusions.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add services/ai-daemon/src/magic_daemon/exclusions.py services/ai-daemon/src/magic_daemon/recorder.py services/ai-daemon/tests/test_recorder_exclusions.py
git commit -m "feat: add rolling buffer recorder and app exclusion rules"
```

---

### Task 3: From-Scratch PyTorch Hybrid Grounder & Next-Action Predictor

**Files:**
- Create: `services/ai-daemon/src/magic_daemon/models/__init__.py`
- Create: `services/ai-daemon/src/magic_daemon/models/magic_policy.py`
- Create: `services/ai-daemon/src/magic_daemon/models/dataset.py`
- Create: `services/ai-daemon/src/magic_daemon/models/trainer.py`
- Test: `services/ai-daemon/tests/test_magic_policy.py`

**Interfaces:**
- Consumes: `ActionType`, `NormalizedPoint`, `ProposedAction` from `magic_daemon.protocol`; `BufferFrame` from `magic_daemon.recorder`
- Produces:
  - `MagicPolicyNet(num_actions: int, history_dim: int)` (`nn.Module` initialized from scratch, zero pretrained weights; `forward(patch, full_screen, history) -> tuple[Tensor, Tensor, Tensor]` returning `(action_logits, xy_pred_sigmoid, confidence_sigmoid)`)
  - `PolicyInferenceEngine(checkpoint_dir: Path, device: str, confidence_threshold: float = 0.65)` with `.predict(patch_img: Image, full_img: Image, history_vec: list[float], monitor_id: str) -> ProposedAction | None` (returns `None` if no checkpoint or confidence `< threshold`)
  - `TrajectoryDataset(samples: list[TrajectorySample])`
  - `Trainer(model: MagicPolicyNet, checkpoint_dir: Path, device: str)` with `.train_epoch(dataset: TrajectoryDataset, batch_size: int = 8) -> dict[str, float]` and `.save_checkpoint() -> Path`

- [ ] **Step 1: Write the failing tests in `services/ai-daemon/tests/test_magic_policy.py`**

```python
import torch
from PIL import Image
from pathlib import Path
from magic_daemon.models.magic_policy import MagicPolicyNet, PolicyInferenceEngine
from magic_daemon.models.dataset import TrajectoryDataset, TrajectorySample
from magic_daemon.models.trainer import Trainer

def test_policy_net_outputs_normalized_coords_and_confidence():
    net = MagicPolicyNet(num_actions=8, history_dim=16)
    patch = torch.rand(2, 3, 96, 96)
    full = torch.rand(2, 3, 128, 128)
    hist = torch.rand(2, 16)
    logits, xy, conf = net(patch, full, hist)
    assert logits.shape == (2, 8)
    assert xy.shape == (2, 2) and torch.all((xy >= 0.0) & (xy <= 1.0))
    assert conf.shape == (2, 1) and torch.all((conf >= 0.0) & (conf <= 1.0))

def test_inference_engine_returns_none_without_checkpoint(tmp_path: Path):
    engine = PolicyInferenceEngine(tmp_path / "ckpts", device="cpu", confidence_threshold=0.65)
    img = Image.new("RGB", (128, 128))
    assert engine.predict(img, img, [0.0] * 16, "display-0") is None

def test_trainer_runs_epoch_and_saves_checkpoint(tmp_path: Path):
    net = MagicPolicyNet(num_actions=8, history_dim=16)
    samples = [
        TrajectorySample(
            patch=torch.rand(3, 96, 96),
            full_screen=torch.rand(3, 128, 128),
            history=torch.zeros(16),
            action_idx=1,
            target_xy=torch.tensor([0.5, 0.5]),
        )
        for _ in range(4)
    ]
    trainer = Trainer(net, tmp_path / "ckpts", device="cpu")
    metrics = trainer.train_epoch(TrajectoryDataset(samples), batch_size=2)
    assert "loss" in metrics and metrics["loss"] >= 0.0
    ckpt = trainer.save_checkpoint()
    assert ckpt.exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd services/ai-daemon && uv run pytest tests/test_magic_policy.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `magic_policy.py`, `dataset.py`, and `trainer.py`**

Build a lightweight dual-stream CNN/Conv-stem encoder (no pretrained weights) fusing `patch` (`96x96`), `full_screen` (`128x128`), and `history` vector into three heads: action-type logits, `sigmoid` `(x, y)` target coordinates, and `sigmoid` confidence score. Implement `PolicyInferenceEngine` returning `None` when uninitialized or below `confidence_threshold` (enabling safe BYOK fallback). Implement `TrajectoryDataset` and `Trainer` with combined cross-entropy + L1 coordinate loss and atomic checkpoint saving.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd services/ai-daemon && uv run pytest tests/test_magic_policy.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add services/ai-daemon/src/magic_daemon/models/ services/ai-daemon/tests/test_magic_policy.py
git commit -m "feat: add from-scratch PyTorch hybrid grounder and trainer"
```

---

### Task 4: BYOK Agent Router & OpenClaw CLI/MCP Bridge

**Files:**
- Create: `services/ai-daemon/src/magic_daemon/agents/__init__.py`
- Create: `services/ai-daemon/src/magic_daemon/agents/base.py`
- Create: `services/ai-daemon/src/magic_daemon/agents/providers.py`
- Create: `services/ai-daemon/src/magic_daemon/agents/openclaw_bridge.py`
- Create: `services/ai-daemon/src/magic_daemon/agents/router.py`
- Test: `services/ai-daemon/tests/test_agents_and_openclaw.py`

**Interfaces:**
- Consumes: `ProposedAction`, `ActionType`, `NormalizedPoint` from `magic_daemon.protocol`; `PolicyInferenceEngine` from `magic_daemon.models.magic_policy`
- Produces:
  - `SecretVault`: `.set_key(provider: str, api_key: str)`, `.get_key(provider: str) -> str | None` (backed by `keyring` with encrypted/env fallback)
  - `AgentAdapter(ABC)`: `async def plan_or_answer(self, prompt: str, screen_b64: str | None, cursor: NormalizedPoint) -> list[ProposedAction]`
  - `GeminiAdapter`, `OpenAIAdapter`, `ClaudeAdapter`, `CustomOpenAICompatAdapter`
  - `OpenClawBridge(command: list[str] = ["openclaw", "run"])` with `async def run_task(self, prompt: str, abort_event: asyncio.Event) -> list[ProposedAction]` (terminates subprocess immediately on `abort_event.set()`)
  - `HybridRouter(local_policy: PolicyInferenceEngine, adapters: dict[str, AgentAdapter], openclaw: OpenClawBridge)` with `async def route(self, prompt: str, provider: str, patch_img, full_img, history, cursor, abort_event) -> list[ProposedAction]`

- [ ] **Step 1: Write the failing tests in `services/ai-daemon/tests/test_agents_and_openclaw.py`**

```python
import asyncio
import sys
import pytest
from pathlib import Path
from unittest.mock import AsyncMock
from magic_daemon.agents.openclaw_bridge import OpenClawBridge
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
async def test_router_falls_back_to_byok_when_local_policy_unavailable(tmp_path: Path):
    engine = PolicyInferenceEngine(tmp_path / "empty", device="cpu")
    mock_adapter = AsyncMock()
    mock_adapter.plan_or_answer.return_value = [
        ProposedAction(action_type=ActionType.ANSWER, text="Here is the explanation", confidence=1.0, risk_level="safe", reason="Q&A")
    ]
    router = HybridRouter(local_policy=engine, adapters={"gemini": mock_adapter}, openclaw=OpenClawBridge())
    actions = await router.route("explain this", "gemini", None, None, [0.0]*16, NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"), asyncio.Event())
    assert len(actions) == 1 and actions[0].action_type == ActionType.ANSWER
    mock_adapter.plan_or_answer.assert_awaited_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd services/ai-daemon && uv run pytest tests/test_agents_and_openclaw.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `base.py`, `providers.py`, `openclaw_bridge.py`, and `router.py`**

Implement `SecretVault` (using `keyring` with safe fallback), `AgentAdapter` subclasses for Gemini (`google-genai`), OpenAI (`openai`), Claude (`anthropic`), and Custom/Ollama (`openai` with `base_url`), `OpenClawBridge` using `asyncio.create_subprocess_exec` and watching `abort_event` to `terminate()`/`kill()` the child process immediately, and `HybridRouter` combining `PolicyInferenceEngine` (for action workflows when confident) with BYOK planning/Q&A fallback.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd services/ai-daemon && uv run pytest tests/test_agents_and_openclaw.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add services/ai-daemon/src/magic_daemon/agents/ services/ai-daemon/tests/test_agents_and_openclaw.py
git commit -m "feat: add BYOK agent router and abortable OpenClaw bridge"
```

---

### Task 5: Safety Classifier & Authenticated FastAPI/WebSocket Server

**Files:**
- Create: `services/ai-daemon/src/magic_daemon/safety.py`
- Create: `services/ai-daemon/src/magic_daemon/server.py`
- Test: `services/ai-daemon/tests/test_safety_and_server.py`

**Interfaces:**
- Consumes: `ProposedAction`, `ActionType` from `magic_daemon.protocol`; `ExclusionRules`, `is_excluded` from `magic_daemon.exclusions`; `HybridRouter` from `magic_daemon.agents.router`
- Produces:
  - `classify_action_risk(action: ProposedAction, active_app: str, active_title: str) -> Literal["safe", "risky"]`
  - `create_app(session_token: str, router: HybridRouter, rules: ExclusionRules) -> FastAPI`
  - Endpoints: `GET /health` (unauthenticated status), `POST /summon` (Bearer token required, rejects excluded apps from cloud BYOK), `POST /abort` (sets `abort_event`), `WS /ws?token=...`

- [ ] **Step 1: Write the failing tests in `services/ai-daemon/tests/test_safety_and_server.py`**

```python
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock
from magic_daemon.safety import classify_action_risk
from magic_daemon.server import create_app
from magic_daemon.exclusions import ExclusionRules
from magic_daemon.protocol import ActionType, ProposedAction, NormalizedPoint

def test_safety_classifier_flags_destructive_and_terminal_actions():
    safe_act = ProposedAction(action_type=ActionType.SCROLL, confidence=0.9, risk_level="safe", reason="Scroll down")
    risky_type = ProposedAction(action_type=ActionType.TYPE, text="rm -rf /tmp/x", confidence=0.9, risk_level="safe", reason="Run shell")
    risky_click = ProposedAction(action_type=ActionType.CLICK, target=NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"), confidence=0.9, risk_level="safe", reason="Click Send Email")
    assert classify_action_risk(safe_act, "Firefox", "Docs") == "safe"
    assert classify_action_risk(risky_type, "Terminal", "bash") == "risky"
    assert classify_action_risk(risky_click, "Mail", "Compose") == "risky"

def test_server_requires_token_and_blocks_excluded_app_from_byok():
    router = AsyncMock()
    app = create_app("secret-tok", router, ExclusionRules(["1Password"], []))
    client = TestClient(app)

    assert client.post("/summon", json={"prompt": "hi", "app_name": "Code", "window_title": "a.py", "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"}}).status_code == 401
    res = client.post(
        "/summon",
        headers={"Authorization": "Bearer secret-tok"},
        json={"prompt": "read password", "app_name": "1Password", "window_title": "Vault", "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"}},
    )
    assert res.status_code == 403
    router.route.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd services/ai-daemon && uv run pytest tests/test_safety_and_server.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `safety.py` and `server.py`**

Implement `classify_action_risk` checking `action_type`, terminal/shell `active_app` + `TYPE`/`HOTKEY`, and risky keywords (`send`, `submit`, `delete`, `remove`, `pay`, `purchase`, `sudo`, `rm `) in `reason`/`text`. Implement `create_app` binding `127.0.0.1` with Bearer/query-token verification, `is_excluded` guard before any BYOK call, and `POST /abort` triggering the active `asyncio.Event`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd services/ai-daemon && uv run pytest tests/test_safety_and_server.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add services/ai-daemon/src/magic_daemon/safety.py services/ai-daemon/src/magic_daemon/server.py services/ai-daemon/tests/test_safety_and_server.py
git commit -m "feat: add safety classifier and authenticated FastAPI/WS server"
```

---

### Task 6: Tauri Rust OS Bridge (Coordinates, Capture, Input Injection & Wayland Helper)

**Files:**
- Create: `apps/desktop/package.json`
- Create: `apps/desktop/src-tauri/Cargo.toml`
- Create: `apps/desktop/src-tauri/tauri.conf.json`
- Create: `apps/desktop/src-tauri/src/os_bridge/mod.rs`
- Create: `apps/desktop/src-tauri/src/os_bridge/coords.rs`
- Create: `apps/desktop/src-tauri/src/os_bridge/linux.rs`
- Create: `apps/desktop/src-tauri/src/os_bridge/macos.rs`
- Create: `apps/desktop/src-tauri/src/os_bridge/windows.rs`

**Interfaces:**
- Produces:
  - `MonitorBounds { id: String, x: i32, y: i32, width: u32, height: u32, scale_factor: f64 }`
  - `normalized_to_physical(nx: f64, ny: f64, monitor: &MonitorBounds) -> (i32, i32)` (clamps `[0.0, 1.0]`)
  - `physical_to_normalized(px: i32, py: i32, monitor: &MonitorBounds) -> (f64, f64)`
  - `WaylandCapability { is_wayland: bool, ydotool_ready: bool, compositor: String, placement_restricted: bool }`
  - `OsBridge` trait: `active_window()`, `capture_monitor()`, `inject_action()`, `check_permissions()`

- [ ] **Step 1: Scaffold Tauri v2 + Vite React project in `apps/desktop/`**

Create `apps/desktop/package.json` (React 18, TypeScript, Vite, `@tauri-apps/api`), `apps/desktop/src-tauri/Cargo.toml` (`tauri = "2"`, `serde`, `serde_json`, `rdev`, `enigo`, `xcap`, `tokio`), and `apps/desktop/src-tauri/tauri.conf.json` (transparent, always-on-top, frameless overlay window configuration).

- [ ] **Step 2: Write unit tests in `apps/desktop/src-tauri/src/os_bridge/coords.rs` and `linux.rs`**

Add `#[cfg(test)]` tests for:
- `test_normalized_roundtrip_on_scaled_secondary_monitor`: secondary monitor at `x: 1920, y: 0, width: 2560, height: 1440, scale_factor: 1.5` maps `(0.5, 0.5)` -> `(3200, 720)` and back to `(0.5, 0.5)` within `1e-3`.
- `test_normalized_clamps_out_of_range`: `(-0.2, 1.4)` clamps to monitor bounds `(1920, 1439)`.
- `test_wayland_capability_detects_missing_ydotool_gracefully`: verifies `detect_wayland_status` returns `WaylandCapability` without panicking when `WAYLAND_DISPLAY` is set and socket is absent, flagging `placement_restricted` on GNOME/Mutter.

- [ ] **Step 3: Run `cargo test` to verify it fails before implementation**

Run: `cd apps/desktop/src-tauri && cargo test os_bridge`
Expected: FAIL (functions not implemented)

- [ ] **Step 4: Implement `coords.rs` and OS-specific backends (`linux.rs`, `macos.rs`, `windows.rs`, `mod.rs`)**

Implement `MonitorBounds`, `normalized_to_physical`, `physical_to_normalized` in `coords.rs`. Implement `OsBridge` per platform (`linux.rs` with X11 `enigo`/`xcap` + Wayland `ydotool` & `udev` setup helper check; `macos.rs` with Accessibility/Screen Recording permission check; `windows.rs` with Win32 DPI-aware `enigo`/`xcap`).

- [ ] **Step 5: Run `cargo test` to verify it passes**

Run: `cd apps/desktop/src-tauri && cargo test os_bridge`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add apps/desktop/
git commit -m "feat: add Tauri OS bridge with normalized coords and Wayland support"
```

---

### Task 7: Overlay Window, Global Hotkeys, Wiggle Detector, `Esc` Panic Hook & Daemon Manager

**Files:**
- Create: `apps/desktop/src-tauri/src/panic.rs`
- Create: `apps/desktop/src-tauri/src/wiggle.rs`
- Create: `apps/desktop/src-tauri/src/daemon_manager.rs`
- Create: `apps/desktop/src-tauri/src/lib.rs`
- Create: `apps/desktop/src-tauri/src/main.rs`

**Interfaces:**
- Consumes: `OsBridge`, `WaylandCapability` from `os_bridge`
- Produces:
  - `PanicController`: atomic `AtomicBool` flag + callback triggered on `Esc` keypress; `trigger_abort()` completes in `<50ms` and sends `POST /abort` to daemon.
  - `WiggleDetector`: tracks rapid back-and-forth cursor direction reversals within a `600ms` window.
  - `DaemonManager`: generates per-session random token, launches `uv run uvicorn` (or custom Python override) on `127.0.0.1:<free_port>`, and exposes Tauri commands `summon_overlay`, `set_click_through(bool)`, `get_daemon_info()`, `abort_execution()`.

- [ ] **Step 1: Write unit tests in `panic.rs` and `wiggle.rs`**

Add `#[cfg(test)]` tests for:
- `test_panic_controller_sets_flag_under_50ms`: measures `Instant::now()` around `trigger_abort()` and asserts `< 50ms` and `is_aborted() == true`.
- `test_wiggle_detector_triggers_on_rapid_oscillation`: feeds 4 horizontal reversals within `400ms` and asserts `true`; feeds smooth linear motion and asserts `false`.

- [ ] **Step 2: Run `cargo test` to verify it fails**

Run: `cd apps/desktop/src-tauri && cargo test`
Expected: FAIL

- [ ] **Step 3: Implement `panic.rs`, `wiggle.rs`, `daemon_manager.rs`, `lib.rs`, and `main.rs`**

Wire `set_ignore_cursor_events(true)` when idle (strict click-through), `set_ignore_cursor_events(false)` when summoned, cursor-anchored window positioning with automatic centered HUD fallback when `WaylandCapability.placement_restricted` is true, and `Esc` global hook via `rdev::listen` calling `PanicController::trigger_abort()`.

- [ ] **Step 4: Run `cargo test` and `cargo check`**

Run: `cd apps/desktop/src-tauri && cargo test`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add apps/desktop/src-tauri/src/
git commit -m "feat: add overlay lifecycle, wiggle detector, Esc panic hook, and daemon manager"
```

---

### Task 8: React/TS Overlay HUD, Q&A Popover, Confirmation Card & Settings

**Files:**
- Create: `apps/desktop/index.html`
- Create: `apps/desktop/vite.config.ts`
- Create: `apps/desktop/src/types.ts`
- Create: `apps/desktop/src/App.tsx`
- Create: `apps/desktop/src/components/CommandPill.tsx`
- Create: `apps/desktop/src/components/QaPopover.tsx`
- Create: `apps/desktop/src/components/ActionReticle.tsx`
- Create: `apps/desktop/src/components/ConfirmCard.tsx`
- Create: `apps/desktop/src/components/SettingsModal.tsx`
- Create: `apps/desktop/src/__tests__/OverlayHud.test.tsx`

**Interfaces:**
- Consumes: Tauri commands (`set_click_through`, `get_daemon_info`, `abort_execution`) and Daemon WebSocket/HTTP API (`ProposedAction`, `NormalizedPoint`)
- Produces: Complete overlay UI with glowing cursor ring, floating command pill, scrollable Q&A popover with Copy + follow-up input, live target reticle, risky-action confirmation card (`Enter` approve / `Esc` abort), and Settings/BYOK Vault/Exclusions/Training dashboard.

- [ ] **Step 1: Add Vitest + Testing Library to `apps/desktop/package.json` and write `OverlayHud.test.tsx`**

Test:
1. `renders idle state without blocking pointer events`
2. `expands QaPopover with Copy button on ANSWER action`
3. `renders ConfirmCard on risky action and triggers abort on Escape`

- [ ] **Step 2: Run frontend tests to verify they fail**

Run: `cd apps/desktop && npm test -- --run`
Expected: FAIL

- [ ] **Step 3: Implement `types.ts`, `App.tsx`, and the 5 HUD components**

Implement clean glassmorphic CSS/Tailwind-free styling for the DeepMind-inspired glowing cursor ring, `CommandPill` (text input + context chips), `QaPopover` (markdown/code rendering + Copy + follow-up), `ActionReticle` (positioned via normalized `[0, 1]` coordinates), `ConfirmCard`, and `SettingsModal` (BYOK keys, OpenClaw CLI toggle, Exclusion Rules, `uv`/Python path override, and PyTorch training trigger/metrics).

- [ ] **Step 4: Run frontend tests and TypeScript/Vite build**

Run: `cd apps/desktop && npm test -- --run && npm run build`
Expected: PASS and clean production bundle in `apps/desktop/dist/`

- [ ] **Step 5: Commit**

```bash
git add apps/desktop/
git commit -m "feat: add React overlay HUD, Q&A popover, confirmation card, and settings"
```

---

## Self-Review Checklist

- **Spec Coverage:** Every section of `2026-12-26-magic-pointer-design.md` is covered: `apps/desktop/` (Tasks 6–8), `services/ai-daemon/` (Tasks 1–5), `uv` bootstrap + CUDA/MPS/CPU detection + custom Python override (Task 1), rolling buffer + exclusions (Task 2), from-scratch PyTorch Hybrid Grounder + trainer (Task 3), BYOK adapters + OpenClaw CLI/MCP bridge (Task 4), safety gate + `127.0.0.1` token auth (Task 5), Wayland `ydotool` + centered HUD fallback (Tasks 6–7), Q&A popover + reticle + confirmation card + settings (Task 8).
- **Type Consistency:** `NormalizedPoint`, `ActionType`, `ProposedAction`, `ExclusionRules`, `PolicyInferenceEngine`, `HybridRouter`, and `WaylandCapability` use identical names and field shapes across tasks.
- **Review Focus:** All 5 edge cases are explicitly pinned with tests in their owning tasks.
