"""App and window exclusion rule matching for privacy-safe recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import re

DEFAULT_EXCLUDED_APP_NAMES: tuple[str, ...] = (
    "1Password",
    "Bitwarden",
    "KeePass",
    "KeePassXC",
    "LastPass",
    "Dashlane",
    "Proton Pass",
    "Enpass",
    "RoboForm",
    "Apple Passwords",
)

DEFAULT_EXCLUDED_TITLE_PATTERNS: tuple[str, ...] = (
    r"(?i)\bincognito\b",
    r"(?i)\bprivate browsing\b",
    r"(?i)\binprivate\b",
    r"(?i)\bguest\b.*\bwindow\b",
    r"(?i)\b(bank|banking|credit union)\b",
    r"(?i)\b(password|passkey|vault|2fa|authenticator)\b",
)


@dataclass
class ExclusionRules:
    """Rules defining which applications and window titles must never be recorded."""

    app_names: list[str] = field(default_factory=list)
    title_patterns: list[str] = field(default_factory=list)

    @classmethod
    def defaults(cls) -> "ExclusionRules":
        """Return default exclusion presets for password managers, private browsing, and banking."""
        return cls(
            app_names=list(DEFAULT_EXCLUDED_APP_NAMES),
            title_patterns=list(DEFAULT_EXCLUDED_TITLE_PATTERNS),
        )


def default_exclusion_rules() -> ExclusionRules:
    """Return default exclusion presets for password managers, private browsing, and banking."""
    return ExclusionRules.defaults()


def _normalize_app_name(name: str) -> str:
    """Normalize an application name for case-insensitive matching across OSes."""
    normalized = (name or "").strip().casefold()
    for suffix in (".exe", ".app"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    return normalized


@lru_cache(maxsize=256)
def _compile_title_pattern(pattern: str) -> re.Pattern[str]:
    """Compile and cache a window-title exclusion regex."""
    return re.compile(pattern)


def is_excluded(app_name: str, window_title: str, rules: ExclusionRules) -> bool:
    """Return True if the active app or window title matches any exclusion rule."""
    normalized_app = _normalize_app_name(app_name)
    if normalized_app:
        for rule_app in rules.app_names:
            normalized_rule = _normalize_app_name(rule_app)
            if normalized_rule and normalized_app == normalized_rule:
                return True

    title = window_title or ""
    for pattern in rules.title_patterns:
        if not pattern or not pattern.strip():
            continue
        if _compile_title_pattern(pattern).search(title):
            return True

    return False
