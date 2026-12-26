"""Abort-safe live Playwright browser session manager for Magic Pointer.

Complements ``browser_agent.py`` with lazy browser lifecycle management,
single-page reuse across safe steps, explicit pause-for-confirmation on risky
actions, immediate abort cancellation with resource cleanup, and safe teardown.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
import inspect
import logging
from pathlib import Path
from typing import Any, Literal, TypeVar

from magic_daemon.browser_agent import BrowserAction, BrowserAutomationEngine

logger = logging.getLogger(__name__)

_SUPPORTED_BROWSERS: frozenset[str] = frozenset({"chromium", "firefox", "webkit"})
_T = TypeVar("_T")


@dataclass(frozen=True)
class PlaywrightSessionConfig:
    """Runtime configuration for a live Playwright browser session."""

    headless: bool = False
    browser_type: str = "chromium"
    default_timeout_ms: int = 15000
    download_dir: Path | None = None


@dataclass(frozen=True)
class SessionStepResult:
    """Structured outcome for a single step executed inside a live session."""

    index: int
    action_type: str
    status: Literal["ok", "confirmation_required", "aborted", "error"]
    risk_level: Literal["safe", "risky"]
    detail: dict[str, Any] = field(default_factory=dict)


class PlaywrightSessionManager:
    """Manage a single lazily launched, abort-safe Playwright browser session."""

    def __init__(
        self,
        engine: BrowserAutomationEngine | None = None,
        config: PlaywrightSessionConfig | None = None,
        playwright_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config or PlaywrightSessionConfig()
        if engine is None:
            self.engine = BrowserAutomationEngine(
                download_dir=self.config.download_dir,
                headless=self.config.headless,
            )
        else:
            self.engine = engine
            if self.config.download_dir is not None:
                self.engine.download_dir = self.config.download_dir
        self._playwright_factory = playwright_factory
        self._playwright: Any | None = None
        self._browser: Any | None = None
        self._context: Any | None = None
        self._page: Any | None = None

    @property
    def is_open(self) -> bool:
        """Return True while any Playwright handle is active."""
        return any(
            handle is not None
            for handle in (self._page, self._context, self._browser, self._playwright)
        )

    async def __aenter__(self) -> PlaywrightSessionManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    def _load_playwright_factory(self) -> Callable[[], Any]:
        if self._playwright_factory is not None:
            return self._playwright_factory
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Install optional local browser support with: "
                "uv pip install playwright && playwright install chromium"
            ) from exc
        return async_playwright

    async def ensure_page(self) -> Any:
        """Lazily start Playwright and return the reused active browser page."""
        if self._page is not None:
            return self._page

        if self.config.browser_type not in _SUPPORTED_BROWSERS:
            raise ValueError(
                f"Unsupported browser_type '{self.config.browser_type}': "
                f"expected one of {sorted(_SUPPORTED_BROWSERS)}"
            )

        factory = self._load_playwright_factory()
        try:
            pw_manager = factory()
            if hasattr(pw_manager, "start"):
                playwright = await pw_manager.start()
            elif inspect.isawaitable(pw_manager):
                playwright = await pw_manager
            else:
                playwright = pw_manager
            self._playwright = playwright

            launcher = getattr(playwright, self.config.browser_type, None)
            if launcher is None:
                raise RuntimeError(
                    f"Playwright instance does not expose browser '{self.config.browser_type}'"
                )

            browser = await launcher.launch(headless=self.config.headless)
            self._browser = browser

            context = await browser.new_context(accept_downloads=True)
            self._context = context

            page = await context.new_page()
            if hasattr(page, "set_default_timeout"):
                page.set_default_timeout(self.config.default_timeout_ms)
            self._page = page
            return page
        except BaseException:
            await self.close()
            raise

    async def _race_with_abort(
        self,
        coro: Awaitable[_T],
        abort_event: asyncio.Event | None,
    ) -> tuple[bool, _T | None]:
        """Run ``coro`` unless ``abort_event`` fires first."""
        if abort_event is None:
            return False, await coro
        if abort_event.is_set():
            if inspect.iscoroutine(coro):
                coro.close()
            return True, None

        action_task = asyncio.ensure_future(coro)
        abort_task = asyncio.create_task(abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {action_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if abort_task in done and abort_event.is_set():
                if not action_task.done():
                    action_task.cancel()
                await asyncio.gather(action_task, return_exceptions=True)
                return True, None
            if not abort_task.done():
                abort_task.cancel()
                await asyncio.gather(abort_task, return_exceptions=True)
            return False, action_task.result()
        except BaseException:
            for task in (action_task, abort_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(action_task, abort_task, return_exceptions=True)
            raise

    async def _run_step(
        self,
        *,
        index: int,
        action: BrowserAction,
        approved: bool,
        abort_event: asyncio.Event | None,
    ) -> SessionStepResult:
        # Validate URL scheme and compute final risk level before launching Chromium.
        checked = self.engine.prepare_action(action)

        if abort_event is not None and abort_event.is_set():
            await self.close()
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="aborted",
                risk_level=checked.risk_level,
                detail={"reason": "Aborted before action started"},
            )

        if checked.risk_level == "risky" and not approved:
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="confirmation_required",
                risk_level=checked.risk_level,
                detail={
                    "reason": checked.reason or "Sensitive browser operation requires approval",
                    "url": checked.url,
                    "selector": checked.selector,
                },
            )

        aborted, page = await self._race_with_abort(self.ensure_page(), abort_event)
        if aborted:
            await self.close()
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="aborted",
                risk_level=checked.risk_level,
                detail={"reason": "Aborted while starting browser session"},
            )

        try:
            aborted, raw = await self._race_with_abort(
                self.engine.execute_action(checked, approved=approved, page=page),
                abort_event,
            )
        except Exception as exc:
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="error",
                risk_level=checked.risk_level,
                detail={"error": str(exc), "error_type": type(exc).__name__},
            )

        if aborted:
            await self.close()
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="aborted",
                risk_level=checked.risk_level,
                detail={"reason": "Aborted during action execution"},
            )

        assert raw is not None
        detail = {k: v for k, v in raw.items() if k != "status"}
        raw_status = raw.get("status")
        if raw_status == "confirmation_required":
            return SessionStepResult(
                index=index,
                action_type=checked.action_type.value,
                status="confirmation_required",
                risk_level=checked.risk_level,
                detail=detail,
            )
        return SessionStepResult(
            index=index,
            action_type=checked.action_type.value,
            status="ok",
            risk_level=checked.risk_level,
            detail=detail,
        )

    async def run_action(
        self,
        action: BrowserAction,
        *,
        approved: bool = False,
        abort_event: asyncio.Event | None = None,
    ) -> SessionStepResult:
        """Validate, risk-gate, and execute a single browser action on the live session."""
        return await self._run_step(
            index=0,
            action=action,
            approved=approved,
            abort_event=abort_event,
        )

    async def run_plan(
        self,
        actions: Sequence[BrowserAction],
        *,
        approved_indices: set[int] | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> list[SessionStepResult]:
        """Run a sequence of browser actions, stopping on confirmation, abort, or error."""
        approved = approved_indices or set()
        results: list[SessionStepResult] = []
        for idx, action in enumerate(actions):
            try:
                step = await self._run_step(
                    index=idx,
                    action=action,
                    approved=idx in approved,
                    abort_event=abort_event,
                )
            except ValueError as exc:
                step = SessionStepResult(
                    index=idx,
                    action_type=action.action_type.value,
                    status="error",
                    risk_level=action.risk_level,
                    detail={"error": str(exc), "error_type": type(exc).__name__},
                )
            results.append(step)
            if step.status != "ok":
                break
        return results

    async def close(self) -> None:
        """Safely close page, context, browser, and stop Playwright even on errors."""
        page, self._page = self._page, None
        context, self._context = self._context, None
        browser, self._browser = self._browser, None
        playwright, self._playwright = self._playwright, None

        for handle, method in (
            (page, "close"),
            (context, "close"),
            (browser, "close"),
            (playwright, "stop"),
        ):
            if handle is None:
                continue
            closer = getattr(handle, method, None)
            if closer is None:
                continue
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.debug(
                    "Ignoring error while calling %s() on browser handle",
                    method,
                    exc_info=True,
                )
