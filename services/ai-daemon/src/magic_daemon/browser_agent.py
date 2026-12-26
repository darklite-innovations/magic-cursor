"""Optional Antigravity-style browser automation layer for Magic Pointer.

Uses Playwright when installed (free, open-source, local-first) with strict URL
scheme validation and safety classification for paying, booking, deleting,
downloading executables, and shell-like operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction
from magic_daemon.safety import classify_action_risk

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_EXECUTABLE_SUFFIXES: frozenset[str] = frozenset(
    {".exe", ".msi", ".msix", ".bat", ".cmd", ".ps1", ".sh", ".dmg", ".pkg", ".deb", ".appimage"}
)


class BrowserActionType(str, Enum):
    """High-level browser actions complementing pixel-level OS control."""

    NAVIGATE = "NAVIGATE"
    WEB_SEARCH = "WEB_SEARCH"
    CLICK_SELECTOR = "CLICK_SELECTOR"
    FILL_SELECTOR = "FILL_SELECTOR"
    DOWNLOAD = "DOWNLOAD"
    EXTRACT_TEXT = "EXTRACT_TEXT"
    SUBMIT_FORM = "SUBMIT_FORM"


@dataclass(frozen=True)
class BrowserAction:
    """Validated browser automation step with automatic risk tagging."""

    action_type: BrowserActionType
    url: str | None = None
    selector: str | None = None
    value: str | None = None
    reason: str = ""
    risk_level: Literal["safe", "risky"] = "safe"
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_browser_url(url: str) -> str:
    """Allow only http/https URLs; reject javascript:, file:, data:, etc."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"Unsupported or unsafe browser URL '{url}': only http:// and https:// with a host are allowed"
        )
    return cleaned


def classify_browser_action(action: BrowserAction) -> Literal["safe", "risky"]:
    """Flag paying, booking, deleting, form submits, and executable downloads as risky."""
    if action.risk_level == "risky":
        return "risky"

    if action.action_type == BrowserActionType.SUBMIT_FORM:
        return "risky"

    if action.action_type == BrowserActionType.DOWNLOAD:
        target = (action.url or action.value or "").strip().lower()
        path_part = urlparse(target).path if "://" in target else target
        if any(path_part.endswith(ext) for ext in _EXECUTABLE_SUFFIXES):
            return "risky"

    probe = ProposedAction(
        action_type=ActionType.CLICK,
        target=NormalizedPoint(x=0.5, y=0.5, monitor_id="browser"),
        text=action.value,
        confidence=1.0,
        risk_level="safe",
        reason=f"{action.reason} {action.selector or ''} {action.url or ''}".strip(),
    )
    return classify_action_risk(probe, active_app="browser", active_title=action.url or "")


class BrowserAutomationEngine:
    """Lightweight Playwright/CDP-backed browser controller with safe degradation."""

    def __init__(self, download_dir: Path | None = None, headless: bool = False) -> None:
        self.download_dir = download_dir or (Path.home() / "Downloads" / "MagicPointer")
        self.headless = headless

    @staticmethod
    def is_playwright_available() -> bool:
        try:
            import playwright.async_api  # noqa: F401
        except ImportError:
            return False
        return True

    def prepare_action(self, action: BrowserAction) -> BrowserAction:
        """Validate URL and compute final risk classification before execution."""
        validated_url = validate_browser_url(action.url) if action.url is not None else None
        candidate = BrowserAction(
            action_type=action.action_type,
            url=validated_url,
            selector=action.selector,
            value=action.value,
            reason=action.reason,
            risk_level=action.risk_level,
            metadata=dict(action.metadata),
        )
        risk = classify_browser_action(candidate)
        return BrowserAction(
            action_type=candidate.action_type,
            url=candidate.url,
            selector=candidate.selector,
            value=candidate.value,
            reason=candidate.reason,
            risk_level=risk,
            metadata=candidate.metadata,
        )

    async def execute_action(
        self,
        action: BrowserAction,
        *,
        approved: bool = False,
        page: Any | None = None,
    ) -> dict[str, Any]:
        """Execute a validated browser action via an active Playwright page."""
        checked = self.prepare_action(action)
        if checked.risk_level == "risky" and not approved:
            return {
                "status": "confirmation_required",
                "action_type": checked.action_type.value,
                "risk_level": checked.risk_level,
                "reason": checked.reason or "Sensitive browser operation requires approval",
            }

        if page is None:
            if not self.is_playwright_available():
                raise RuntimeError(
                    "Playwright is not installed. Install optional browser support with: "
                    "uv pip install playwright && playwright install chromium"
                )
            raise ValueError("An active Playwright page instance must be provided for execution")

        if checked.action_type == BrowserActionType.NAVIGATE:
            assert checked.url is not None
            await page.goto(checked.url)
            return {"status": "ok", "url": checked.url}
        if checked.action_type == BrowserActionType.WEB_SEARCH:
            query = (checked.value or "").strip()
            if not query:
                raise ValueError("WEB_SEARCH requires a non-empty query value")
            from urllib.parse import quote_plus

            search_url = f"https://duckduckgo.com/?q={quote_plus(query)}"
            await page.goto(search_url)
            return {"status": "ok", "url": search_url}
        if checked.action_type == BrowserActionType.CLICK_SELECTOR:
            if not checked.selector:
                raise ValueError("CLICK_SELECTOR requires a selector")
            await page.click(checked.selector)
            return {"status": "ok", "selector": checked.selector}
        if checked.action_type == BrowserActionType.FILL_SELECTOR:
            if not checked.selector:
                raise ValueError("FILL_SELECTOR requires a selector")
            await page.fill(checked.selector, checked.value or "")
            return {"status": "ok", "selector": checked.selector}
        if checked.action_type == BrowserActionType.SUBMIT_FORM:
            if not checked.selector:
                raise ValueError("SUBMIT_FORM requires a selector")
            await page.click(checked.selector)
            return {"status": "ok", "selector": checked.selector}
        if checked.action_type == BrowserActionType.EXTRACT_TEXT:
            text = await page.inner_text(checked.selector or "body")
            return {"status": "ok", "text": text}
        if checked.action_type == BrowserActionType.DOWNLOAD:
            self.download_dir.mkdir(parents=True, exist_ok=True)
            if not checked.selector:
                raise ValueError("DOWNLOAD requires a trigger selector")
            async with page.expect_download() as download_info:
                await page.click(checked.selector)
            download = await download_info.value
            dest = self.download_dir / download.suggested_filename
            await download.save_as(str(dest))
            return {"status": "ok", "path": str(dest)}

        raise ValueError(f"Unsupported browser action: {checked.action_type}")
