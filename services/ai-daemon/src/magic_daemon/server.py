"""Authenticated localhost FastAPI and WebSocket server for Magic Pointer daemon."""

from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import hmac
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError
import uvicorn

from magic_daemon.agents.base import SecretVault
from magic_daemon.agents.openclaw_bridge import OpenClawBridge
from magic_daemon.agents.providers import (
    ClaudeAdapter,
    CustomOpenAICompatAdapter,
    GeminiAdapter,
    OpenAIAdapter,
)
from magic_daemon.agents.router import HybridRouter
from magic_daemon.browser_agent import (
    BrowserAction,
    BrowserActionType,
    BrowserAutomationEngine,
)
from magic_daemon.exclusions import ExclusionRules, is_excluded
from magic_daemon.models.dataset import TrajectoryDataset
from magic_daemon.models.magic_policy import (
    DEFAULT_ACTION_ORDER,
    MagicPolicyNet,
    PATCH_SIZE,
    PolicyInferenceEngine,
)
from magic_daemon.models.public_datasets import iter_jsonl_samples, list_public_datasets
from magic_daemon.models.trainer import Trainer
from magic_daemon.protocol import ActionType, ClientMessage, NormalizedPoint, ProposedAction, ServerMessage
from magic_daemon.recorder import BufferFrame, RollingBufferRecorder
from magic_daemon.safety import classify_action_risk

DEFAULT_HOST = "127.0.0.1"
SESSION_TOKEN_ENV = "MAGIC_POINTER_SESSION_TOKEN"
CHECKPOINT_DIR_ENV = "MAGIC_POINTER_CHECKPOINT_DIR"
BUFFER_DIR_ENV = "MAGIC_POINTER_BUFFER_DIR"
BUFFER_MAX_BYTES_ENV = "MAGIC_POINTER_BUFFER_MAX_BYTES"
DEFAULT_BUFFER_MAX_BYTES = 16 * 1024 * 1024
DEVICE_ENV = "MAGIC_POINTER_DEVICE"
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_SECRET_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "claude", "custom", "ollama")
_IMAGE_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)


class SummonRequest(BaseModel):
    """HTTP payload for triggering AI routing at the active cursor context."""

    prompt: str
    provider: str = "gemini"
    app_name: str = ""
    window_title: str = ""
    cursor: NormalizedPoint
    screenshot_b64: str | None = None
    history: list[float] = Field(default_factory=lambda: [0.0] * 16)
    mode: Literal["auto", "action", "qa"] = "auto"
    request_id: str | None = None


class SummonResponse(BaseModel):
    """HTTP response containing risk-classified actions and confirmation state."""

    request_id: str | None = None
    actions: list[ProposedAction] = Field(default_factory=list)
    requires_confirmation: bool = False
    aborted: bool = False


def _strip_image_data_uri(screenshot_b64: str) -> str:
    """Strip an optional data:image/...;base64, prefix and surrounding whitespace."""
    cleaned = screenshot_b64.strip()
    return _IMAGE_DATA_URI_RE.sub("", cleaned, count=1)


def _decode_screenshot_bytes(screenshot_b64: str) -> bytes:
    """Strictly decode base64 screenshot payload, raising ValueError on malformed input."""
    cleaned = _strip_image_data_uri(screenshot_b64)
    if not cleaned:
        raise ValueError("screenshot_b64 payload is empty after stripping prefix")
    try:
        return base64.b64decode(cleaned, validate=True)
    except ValueError as exc:
        raise ValueError("Malformed base64 screenshot_b64 payload") from exc


def _decode_screenshot(
    screenshot_b64: str | None,
    cursor: NormalizedPoint,
) -> tuple[Image.Image | None, Image.Image | None]:
    """Decode base64 screenshot and extract a cursor-centered patch.

    Returns ``(None, None)`` only when ``screenshot_b64`` is omitted or blank.
    Raises ``ValueError`` when a non-empty payload cannot be decoded as a valid image.
    """
    if screenshot_b64 is None or not screenshot_b64.strip():
        return None, None
    raw = _decode_screenshot_bytes(screenshot_b64)
    try:
        full_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("Malformed screenshot_b64 image data") from exc

    width, height = full_img.size
    if width <= 0 or height <= 0:
        raise ValueError("Decoded screenshot image has invalid dimensions")

    patch_w, patch_h = PATCH_SIZE
    cx = int(round(cursor.x * max(width - 1, 0)))
    cy = int(round(cursor.y * max(height - 1, 0)))
    left = max(0, min(width - patch_w, cx - patch_w // 2))
    top = max(0, min(height - patch_h, cy - patch_h // 2))
    right = min(width, left + patch_w)
    bottom = min(height, top + patch_h)
    patch_img = full_img.crop((left, top, right, bottom))
    return patch_img, full_img


def _reclassify_actions(
    actions: list[ProposedAction],
    app_name: str,
    window_title: str,
) -> list[ProposedAction]:
    """Re-classify every returned action's risk_level using the local safety gate."""
    return [
        action.model_copy(
            update={"risk_level": classify_action_risk(action, app_name, window_title)}
        )
        for action in actions
    ]


def bind_loopback_host(host: str = DEFAULT_HOST) -> str:
    """Validate that the daemon binds strictly to a loopback interface."""
    normalized = (host or "").strip().lower()
    if normalized not in _LOOPBACK_HOSTS:
        raise ValueError(f"Magic Pointer daemon must bind to loopback only, got '{host}'")
    return normalized


class TrainRequest(BaseModel):
    """HTTP payload to trigger local from-scratch training from buffer + optional JSONL dataset."""

    epochs: int = Field(default=1, ge=1, le=50)
    batch_size: int = Field(default=8, ge=1, le=128)
    jsonl_path: str | None = None
    max_public_samples: int = Field(default=256, ge=1, le=50000)


class SecretUpdateRequest(BaseModel):
    """HTTP payload to save a BYOK API key into the local secret vault."""

    provider: str
    api_key: str


class BrowserActionRequest(BaseModel):
    """HTTP payload to validate and optionally execute a browser automation action."""

    action_type: BrowserActionType
    url: str | None = None
    selector: str | None = None
    value: str | None = None
    reason: str = ""
    approved: bool = False


def _record_teacher_frame(
    recorder: RollingBufferRecorder | None,
    *,
    app_name: str,
    window_title: str,
    cursor: NormalizedPoint,
    screenshot_b64: str | None,
    actions: list[ProposedAction],
) -> bool:
    """Save non-excluded teacher trajectories into the rolling buffer for continuous learning."""
    if recorder is None or not screenshot_b64 or not screenshot_b64.strip() or not actions:
        return False
    if is_excluded(app_name, window_title, recorder.rules):
        return False
    action = actions[0]
    if action.action_type == ActionType.ANSWER:
        return False
    try:
        image_bytes = _decode_screenshot_bytes(screenshot_b64)
        frame = BufferFrame(
            timestamp_ms=int(time.time() * 1000),
            app_name=app_name,
            window_title=window_title,
            monitor_id=cursor.monitor_id,
            cursor=action.target or cursor,
            image_bytes=image_bytes,
            event_type=action.action_type.value.lower(),
            event_payload={"source": "teacher", "reason": action.reason, "confidence": action.confidence},
        )
        return recorder.record(frame)
    except (ValueError, OSError):
        return False


def create_app(
    session_token: str,
    router: HybridRouter,
    rules: ExclusionRules,
    recorder: RollingBufferRecorder | None = None,
    vault: SecretVault | None = None,
    browser_engine: BrowserAutomationEngine | None = None,
) -> FastAPI:
    """Build the authenticated localhost FastAPI/WebSocket daemon application."""
    if not session_token or not session_token.strip():
        raise ValueError("session_token must not be empty")

    app = FastAPI(title="Magic Pointer AI Daemon", version="0.1.0")
    app.state.session_token = session_token
    app.state.router = router
    app.state.rules = rules
    app.state.recorder = recorder
    app.state.vault = vault if vault is not None else SecretVault()
    app.state.browser_engine = (
        browser_engine if browser_engine is not None else BrowserAutomationEngine()
    )
    app.state.abort_event = asyncio.Event()
    app.state.training_state = {
        "status": "idle",
        "epochs_completed": 0,
        "last_loss": None,
        "last_sample_count": 0,
        "last_checkpoint": None,
        "last_error": None,
    }

    def verify_bearer(authorization: str | None = Header(default=None)) -> None:
        if not authorization:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing authorization header")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token, session_token):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session token")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "aborted": app.state.abort_event.is_set()}

    @app.get("/secrets/status", dependencies=[Depends(verify_bearer)])
    async def secrets_status() -> dict[str, dict[str, bool]]:
        return {
            provider: {"configured": bool((app.state.vault.get_key(provider) or "").strip())}
            for provider in _SECRET_PROVIDERS
        }

    @app.post("/secrets", dependencies=[Depends(verify_bearer)])
    async def save_secret(req: SecretUpdateRequest) -> dict[str, object]:
        provider = (req.provider or "").strip().lower()
        if not provider or provider not in _SECRET_PROVIDERS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown or unsupported provider '{req.provider}'",
            )
        if not req.api_key or not req.api_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="api_key must not be empty",
            )
        try:
            app.state.vault.set_key(provider, req.api_key)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"provider": provider, "configured": True}

    @app.post("/browser/action", dependencies=[Depends(verify_bearer)])
    async def browser_action(req: BrowserActionRequest) -> dict[str, object]:
        action = BrowserAction(
            action_type=req.action_type,
            url=req.url,
            selector=req.selector,
            value=req.value,
            reason=req.reason,
        )
        try:
            prepared = app.state.browser_engine.prepare_action(action)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if prepared.risk_level == "risky" and not req.approved:
            return {
                "status": "confirmation_required",
                "action_type": prepared.action_type.value,
                "risk_level": prepared.risk_level,
                "reason": prepared.reason or "Sensitive browser operation requires approval",
            }

        try:
            return await app.state.browser_engine.execute_action(
                prepared,
                approved=req.approved,
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @app.get("/datasets", dependencies=[Depends(verify_bearer)])
    async def datasets(commercial_only: bool = False) -> dict[str, object]:
        items = list_public_datasets(commercial_only=commercial_only)
        return {
            "datasets": [
                {
                    "id": d.id,
                    "hf_repo": d.hf_repo,
                    "domain": d.domain,
                    "approx_size": d.approx_size,
                    "license": d.license,
                    "commercial_friendly": d.commercial_friendly,
                    "recommended_tier": d.recommended_tier,
                    "notes": d.notes,
                }
                for d in items
            ]
        }

    @app.get("/training/status", dependencies=[Depends(verify_bearer)])
    async def training_status() -> dict[str, object]:
        buffered = len(app.state.recorder.recent(500)) if app.state.recorder is not None else 0
        return {**app.state.training_state, "buffered_frames": buffered}

    @app.post("/train", dependencies=[Depends(verify_bearer)])
    async def train_policy(req: TrainRequest) -> dict[str, object]:
        if app.state.training_state["status"] == "training":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Training already in progress")

        def _run_training() -> dict[str, object]:
            samples = []
            if app.state.recorder is not None:
                buffer_ds = TrajectoryDataset.from_buffer_frames(app.state.recorder.recent(500))
                samples.extend(buffer_ds.samples)
            if req.jsonl_path:
                manifest = Path(req.jsonl_path)
                if not manifest.is_file():
                    raise FileNotFoundError(f"JSONL dataset manifest not found: {manifest}")
                samples.extend(iter_jsonl_samples(manifest, max_samples=req.max_public_samples))
            if not samples:
                raise ValueError("No training samples available in rolling buffer or JSONL manifest")

            dataset = TrajectoryDataset(samples)
            policy_engine = router.local_policy
            model = policy_engine.model or MagicPolicyNet(
                num_actions=len(DEFAULT_ACTION_ORDER),
                history_dim=16,
            )
            trainer = Trainer(
                model=model,
                checkpoint_dir=policy_engine.checkpoint_dir,
                device=str(policy_engine.device),
            )
            last_metrics: dict[str, float] = {}
            for _ in range(req.epochs):
                last_metrics = trainer.train_epoch(dataset, batch_size=req.batch_size)
            ckpt_path = trainer.save_checkpoint()
            policy_engine.reload()
            return {
                "loss": last_metrics.get("loss", 0.0),
                "sample_count": len(samples),
                "checkpoint_path": str(ckpt_path),
            }

        app.state.training_state["status"] = "training"
        app.state.training_state["last_error"] = None
        try:
            result = await asyncio.to_thread(_run_training)
        except (ValueError, FileNotFoundError) as exc:
            app.state.training_state["status"] = "error"
            app.state.training_state["last_error"] = str(exc)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            app.state.training_state["status"] = "error"
            app.state.training_state["last_error"] = str(exc)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

        app.state.training_state.update(
            {
                "status": "idle",
                "epochs_completed": int(app.state.training_state["epochs_completed"]) + req.epochs,
                "last_loss": result["loss"],
                "last_sample_count": result["sample_count"],
                "last_checkpoint": result["checkpoint_path"],
                "last_error": None,
            }
        )
        return {**app.state.training_state}

    @app.post("/abort", dependencies=[Depends(verify_bearer)])
    async def abort() -> dict[str, str]:
        app.state.abort_event.set()
        return {"status": "aborted"}

    @app.post("/summon", response_model=SummonResponse, dependencies=[Depends(verify_bearer)])
    async def summon(req: SummonRequest) -> SummonResponse:
        if is_excluded(req.app_name, req.window_title, rules):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Active application or window title is excluded from AI processing",
            )

        app.state.abort_event.clear()
        try:
            patch_img, full_img = _decode_screenshot(req.screenshot_b64, req.cursor)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        cleaned_screen_b64 = (
            _strip_image_data_uri(req.screenshot_b64)
            if req.screenshot_b64 and req.screenshot_b64.strip()
            else None
        )

        try:
            raw_actions = await router.route(
                prompt=req.prompt,
                provider=req.provider,
                patch_img=patch_img,
                full_img=full_img,
                history=req.history,
                cursor=req.cursor,
                abort_event=app.state.abort_event,
                screen_b64=cleaned_screen_b64,
                mode=req.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        if app.state.abort_event.is_set():
            return SummonResponse(
                request_id=req.request_id,
                actions=[],
                requires_confirmation=False,
                aborted=True,
            )

        classified = _reclassify_actions(raw_actions, req.app_name, req.window_title)
        requires_confirmation = any(action.risk_level == "risky" for action in classified)
        if not requires_confirmation:
            _record_teacher_frame(
                app.state.recorder,
                app_name=req.app_name,
                window_title=req.window_title,
                cursor=req.cursor,
                screenshot_b64=cleaned_screen_b64,
                actions=classified,
            )
        return SummonResponse(
            request_id=req.request_id,
            actions=classified,
            requires_confirmation=requires_confirmation,
            aborted=False,
        )

    @app.websocket("/ws")
    async def websocket_endpoint(
        websocket: WebSocket,
        token: str | None = Query(default=None),
    ) -> None:
        if not token or not hmac.compare_digest(token, session_token):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        send_lock = asyncio.Lock()
        active_task: asyncio.Task[None] | None = None
        pending_confirmations: dict[str, list[ProposedAction]] = {}

        async def send_msg(msg: ServerMessage) -> None:
            async with send_lock:
                await websocket.send_json(msg.model_dump(mode="json"))

        async def run_summon_task(msg: ClientMessage) -> None:
            try:
                assert msg.prompt is not None and msg.cursor is not None
                app_name = msg.app_name or ""
                window_title = msg.window_title or ""
                patch_img, full_img = _decode_screenshot(msg.screenshot_b64, msg.cursor)
                cleaned_screen_b64 = (
                    _strip_image_data_uri(msg.screenshot_b64)
                    if msg.screenshot_b64 and msg.screenshot_b64.strip()
                    else None
                )
                history = msg.payload.get("history", [0.0] * 16)
                mode = msg.payload.get("mode", "auto")

                raw_actions = await router.route(
                    prompt=msg.prompt,
                    provider=msg.provider or "gemini",
                    patch_img=patch_img,
                    full_img=full_img,
                    history=history,
                    cursor=msg.cursor,
                    abort_event=app.state.abort_event,
                    screen_b64=cleaned_screen_b64,
                    mode=mode,
                )

                if app.state.abort_event.is_set():
                    await send_msg(
                        ServerMessage(
                            type="aborted",
                            request_id=msg.request_id,
                            message="Execution aborted",
                        )
                    )
                    return

                classified = _reclassify_actions(raw_actions, app_name, window_title)
                if any(action.risk_level == "risky" for action in classified):
                    req_key = msg.request_id or "__default__"
                    pending_confirmations[req_key] = classified
                    await send_msg(
                        ServerMessage(
                            type="confirm_request",
                            request_id=msg.request_id,
                            actions=classified,
                            requires_confirmation=True,
                        )
                    )
                elif classified and all(action.action_type == ActionType.ANSWER for action in classified):
                    await send_msg(
                        ServerMessage(
                            type="answer",
                            request_id=msg.request_id,
                            actions=classified,
                            requires_confirmation=False,
                        )
                    )
                else:
                    await send_msg(
                        ServerMessage(
                            type="action",
                            request_id=msg.request_id,
                            actions=classified,
                            requires_confirmation=False,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await send_msg(
                    ServerMessage(
                        type="error",
                        request_id=msg.request_id,
                        message=str(exc),
                    )
                )

        try:
            while True:
                try:
                    raw_text = await websocket.receive_text()
                    msg = ClientMessage.model_validate_json(raw_text)
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    await send_msg(ServerMessage(type="error", message=str(exc)))
                    continue

                if msg.type == "ping":
                    await send_msg(ServerMessage(type="pong", request_id=msg.request_id))
                elif msg.type == "abort":
                    app.state.abort_event.set()
                    if active_task is not None and not active_task.done():
                        active_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await active_task
                    await send_msg(
                        ServerMessage(
                            type="aborted",
                            request_id=msg.request_id,
                            message="Execution aborted",
                        )
                    )
                elif msg.type == "summon":
                    if not msg.prompt or msg.cursor is None:
                        await send_msg(
                            ServerMessage(
                                type="error",
                                request_id=msg.request_id,
                                message="summon requires prompt and cursor",
                            )
                        )
                        continue
                    if is_excluded(msg.app_name or "", msg.window_title or "", rules):
                        await send_msg(
                            ServerMessage(
                                type="error",
                                request_id=msg.request_id,
                                message="Active application or window title is excluded from AI processing",
                            )
                        )
                        continue
                    if active_task is not None and not active_task.done():
                        active_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await active_task
                    app.state.abort_event.clear()
                    active_task = asyncio.create_task(run_summon_task(msg))
                elif msg.type == "confirm":
                    req_key = msg.request_id or "__default__"
                    if msg.approved:
                        if req_key not in pending_confirmations:
                            await send_msg(
                                ServerMessage(
                                    type="error",
                                    request_id=msg.request_id,
                                    message=f"Unknown or expired confirmation request_id: {req_key}",
                                )
                            )
                            continue
                        pending = pending_confirmations.pop(req_key)
                        await send_msg(
                            ServerMessage(
                                type="action",
                                request_id=msg.request_id,
                                actions=pending,
                                requires_confirmation=False,
                            )
                        )
                    else:
                        pending_confirmations.pop(req_key, None)
                        app.state.abort_event.set()
                        await send_msg(
                            ServerMessage(
                                type="aborted",
                                request_id=msg.request_id,
                                message="Action rejected by user",
                            )
                        )
                elif msg.type == "buffer_frame":
                    if is_excluded(msg.app_name or "", msg.window_title or "", rules):
                        await send_msg(
                            ServerMessage(
                                type="status",
                                request_id=msg.request_id,
                                message="skipped",
                            )
                        )
                    elif app.state.recorder is None:
                        await send_msg(
                            ServerMessage(
                                type="status",
                                request_id=msg.request_id,
                                message="skipped",
                            )
                        )
                    elif msg.cursor is None or not msg.screenshot_b64 or not msg.screenshot_b64.strip():
                        await send_msg(
                            ServerMessage(
                                type="error",
                                request_id=msg.request_id,
                                message="buffer_frame requires cursor and screenshot_b64",
                            )
                        )
                    else:
                        try:
                            image_bytes = _decode_screenshot_bytes(msg.screenshot_b64)
                            raw_ts = msg.payload.get("timestamp_ms")
                            timestamp_ms = int(raw_ts) if raw_ts is not None else int(time.time() * 1000)
                            event_type = str(msg.payload.get("event_type") or "frame")
                            raw_event_payload = msg.payload.get("event_payload")
                            event_payload = dict(raw_event_payload) if isinstance(raw_event_payload, dict) else {}
                            frame = BufferFrame(
                                timestamp_ms=timestamp_ms,
                                app_name=msg.app_name or "",
                                window_title=msg.window_title or "",
                                monitor_id=msg.cursor.monitor_id,
                                cursor=msg.cursor,
                                image_bytes=image_bytes,
                                event_type=event_type,
                                event_payload=event_payload,
                            )
                            stored = app.state.recorder.record(frame)
                        except (ValueError, TypeError, OSError) as exc:
                            await send_msg(
                                ServerMessage(
                                    type="error",
                                    request_id=msg.request_id,
                                    message=str(exc),
                                )
                            )
                        else:
                            await send_msg(
                                ServerMessage(
                                    type="status",
                                    request_id=msg.request_id,
                                    message="buffered" if stored else "skipped",
                                )
                            )
        except WebSocketDisconnect:
            pass
        finally:
            if active_task is not None and not active_task.done():
                active_task.cancel()
                with suppress(asyncio.CancelledError):
                    await active_task

    return app


def create_app_from_env() -> FastAPI:
    """Zero-argument ASGI factory for uvicorn reading config strictly from env vars."""
    session_token = os.environ.get(SESSION_TOKEN_ENV, "").strip()
    if not session_token:
        raise RuntimeError(f"{SESSION_TOKEN_ENV} environment variable must be set")

    checkpoint_dir_env = os.environ.get(CHECKPOINT_DIR_ENV, "").strip()
    checkpoint_dir = (
        Path(checkpoint_dir_env)
        if checkpoint_dir_env
        else Path.home() / ".local" / "share" / "magic-pointer" / "checkpoints"
    )
    device = os.environ.get(DEVICE_ENV, "cpu").strip() or "cpu"
    buffer_dir_env = os.environ.get(BUFFER_DIR_ENV, "").strip()
    buffer_dir = (
        Path(buffer_dir_env)
        if buffer_dir_env
        else Path.home() / ".local" / "share" / "magic-pointer" / "buffer"
    )
    max_bytes_raw = os.environ.get(BUFFER_MAX_BYTES_ENV, "").strip()
    buffer_max_bytes = int(max_bytes_raw) if max_bytes_raw else DEFAULT_BUFFER_MAX_BYTES
    rules = ExclusionRules.defaults()
    recorder = RollingBufferRecorder(
        storage_dir=buffer_dir,
        max_bytes=buffer_max_bytes,
        rules=rules,
    )

    vault = SecretVault()
    adapters = {
        "gemini": GeminiAdapter(vault=vault),
        "openai": OpenAIAdapter(vault=vault),
        "claude": ClaudeAdapter(vault=vault),
        "custom": CustomOpenAICompatAdapter(vault=vault),
        "ollama": CustomOpenAICompatAdapter(vault=vault, provider_name="ollama"),
    }
    router = HybridRouter(
        local_policy=PolicyInferenceEngine(checkpoint_dir=checkpoint_dir, device=device),
        adapters=adapters,
        openclaw=OpenClawBridge(),
    )
    return create_app(
        session_token=session_token,
        router=router,
        rules=rules,
        recorder=recorder,
        vault=vault,
        browser_engine=BrowserAutomationEngine(),
    )


def run_server(
    app: FastAPI,
    host: str = DEFAULT_HOST,
    port: int = 8765,
) -> None:
    """Run the FastAPI daemon strictly bound to loopback."""
    loopback = bind_loopback_host(host)
    uvicorn.run(app, host=loopback, port=port, log_level="info")
