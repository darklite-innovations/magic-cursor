"""Action risk classification for Magic Pointer's safety gate."""

from __future__ import annotations

import re
from typing import Literal

from magic_daemon.protocol import ActionType, ProposedAction

_TERMINAL_APPS: frozenset[str] = frozenset(
    {
        "terminal",
        "iterm",
        "iterm2",
        "konsole",
        "alacritty",
        "wezterm",
        "wezterm-gui",
        "kitty",
        "gnome-terminal",
        "gnome-terminal-server",
        "xfce4-terminal",
        "mate-terminal",
        "tilix",
        "terminator",
        "urxvt",
        "xterm",
        "rxvt",
        "foot",
        "ghostty",
        "warp",
        "hyper",
        "tabby",
        "powershell",
        "pwsh",
        "cmd",
        "windows terminal",
        "windowsterminal",
        "wt",
        "mintty",
        "bash",
        "zsh",
        "fish",
        "sh",
        "tmux",
    }
)

_TERMINAL_APP_SUBSTRINGS: tuple[str, ...] = (
    "terminal",
    "iterm",
    "konsole",
    "alacritty",
    "wezterm",
    "kitty",
    "powershell",
    "ghostty",
    "mintty",
)

_RISKY_KEYWORD_RE = re.compile(
    r"(?:"
    r"\b(?:send|sending|sent|submit|submitting|submitted|delete|deleting|deleted|deletion|"
    r"remove|removing|removed|removal|erase|erasing|wipe|wiping|shred|unlink|empty\s+trash|"
    r"pay|paying|paid|payment|payments|payout|checkout|check\s+out|billing|credit\s+card|"
    r"bank\s+transfer|wire\s+transfer|place\s+order|confirm\s+order|complete\s+purchase|"
    r"purchase|purchasing|purchased|buy|buying|subscribe|subscription|unsubscribe|"
    r"book|booking|reserve|reservation|confirm\s+booking|cancel\s+booking|negotiate|make\s+offer|"
    r"sudo|chmod|chown|mkfs|fdisk|killall|pkill|shutdown|reboot|format\s+disk|"
    r"drop\s+table|drop\s+database|truncate\s+table|git\s+push\s+--force|push\s+-f)\b"
    r"|(?:^|[;\s|&`$(])rm(?:\s|$)"
    r"|(?:^|[;\s|&`$(])dd(?:\s+if=|\s+of=)"
    r")",
    re.IGNORECASE,
)

_NON_MUTATING_ACTIONS: frozenset[ActionType] = frozenset(
    {ActionType.ANSWER, ActionType.DONE}
)
_PASSIVE_NAVIGATION_ACTIONS: frozenset[ActionType] = frozenset(
    {ActionType.MOVE, ActionType.SCROLL}
)
_TEXT_OR_KEY_ACTIONS: frozenset[ActionType] = frozenset(
    {ActionType.TYPE, ActionType.HOTKEY}
)


def _normalize_app(name: str) -> str:
    normalized = (name or "").strip().casefold()
    for suffix in (".exe", ".app"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    return normalized


def _is_terminal_app(active_app: str, active_title: str) -> bool:
    app = _normalize_app(active_app)
    if app:
        if app in _TERMINAL_APPS:
            return True
        return any(sub in app for sub in _TERMINAL_APP_SUBSTRINGS)
    title = (active_title or "").strip().casefold()
    return title in {"bash", "zsh", "fish", "sh", "powershell", "pwsh", "cmd"}


def classify_action_risk(
    action: ProposedAction,
    active_app: str,
    active_title: str,
) -> Literal["safe", "risky"]:
    """Classify a proposed action as 'safe' or 'risky' before execution."""
    if action.action_type in _NON_MUTATING_ACTIONS:
        return "safe"

    if action.risk_level == "risky":
        return "risky"

    if action.action_type in _PASSIVE_NAVIGATION_ACTIONS:
        return "safe"

    if action.action_type in _TEXT_OR_KEY_ACTIONS and _is_terminal_app(
        active_app, active_title
    ):
        return "risky"

    text_fields = [action.reason or "", action.text or ""]
    if action.keys:
        text_fields.append(" ".join(action.keys))
    combined = " ".join(field for field in text_fields if field)
    if combined and _RISKY_KEYWORD_RE.search(combined):
        return "risky"

    return "safe"
