"""Shared IPC protocol schemas for Magic Pointer daemon and desktop shell."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class NormalizedPoint(BaseModel):
    """Resolution- and DPI-independent coordinate in [0.0, 1.0] for a monitor."""

    x: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    y: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    monitor_id: str


class ActionType(str, Enum):
    """Supported autonomous desktop and Q&A action types."""

    MOVE = "MOVE"
    CLICK = "CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    DRAG = "DRAG"
    SCROLL = "SCROLL"
    TYPE = "TYPE"
    HOTKEY = "HOTKEY"
    ANSWER = "ANSWER"
    DONE = "DONE"


class ProposedAction(BaseModel):
    """Single predicted or planned action returned by the AI engine."""

    action_type: ActionType
    target: NormalizedPoint | None = None
    text: str | None = None
    keys: list[str] | None = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    risk_level: Literal["safe", "risky"]
    reason: str


class ClientMessage(BaseModel):
    """Message sent from the Tauri desktop shell to the Python AI daemon."""

    type: Literal["summon", "abort", "confirm", "buffer_frame", "ping"]
    request_id: str | None = None
    prompt: str | None = None
    provider: str | None = None
    app_name: str | None = None
    window_title: str | None = None
    cursor: NormalizedPoint | None = None
    screenshot_b64: str | None = None
    approved: bool | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ServerMessage(BaseModel):
    """Message sent from the Python AI daemon to the Tauri desktop shell."""

    type: Literal[
        "action",
        "answer",
        "confirm_request",
        "status",
        "error",
        "aborted",
        "pong",
    ]
    request_id: str | None = None
    actions: list[ProposedAction] = Field(default_factory=list)
    requires_confirmation: bool = False
    message: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
