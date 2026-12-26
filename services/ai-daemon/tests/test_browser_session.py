"""Unit tests for the abort-safe Playwright live browser session manager."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from typing import Any

import pytest

from magic_daemon.browser_agent import (
    BrowserAction,
    BrowserActionType,
    BrowserAutomationEngine,
)
from magic_daemon.browser_session import (
    PlaywrightSessionConfig,
    PlaywrightSessionManager,
)


class FakeDownload:
    def __init__(self, filename: str, content: bytes = b"ok") -> None:
        self.suggested_filename = filename
        self._content = content
        self.saved_to: str | None = None

    async def save_as(self, path: str) -> None:
        self.saved_to = path
        Path(path).write_bytes(self._content)


class FakeDownloadContext:
    def __init__(self, download: FakeDownload) -> None:
        self.value = self._get_value(download)

    @staticmethod
    async def _get_value(download: FakeDownload) -> FakeDownload:
        return download

    async def __aenter__(self) -> FakeDownloadContext:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class FakePage:
    def __init__(
        self,
        *,
        goto_hook: Any | None = None,
        close_error: Exception | None = None,
        text_map: dict[str, str] | None = None,
        download_filename: str = "installer.exe",
    ) -> None:
        self.events: list[tuple[str, Any]] = []
        self.timeout_ms: int | None = None
        self.closed = False
        self._goto_hook = goto_hook
        self._close_error = close_error
        self._text_map = text_map or {"body": "Welcome to Magic Pointer"}
        self._download_filename = download_filename

    def set_default_timeout(self, timeout_ms: int) -> None:
        self.timeout_ms = timeout_ms

    async def goto(self, url: str) -> None:
        self.events.append(("goto", url))
        if self._goto_hook is not None:
            await self._goto_hook(url)

    async def click(self, selector: str) -> None:
        self.events.append(("click", selector))

    async def fill(self, selector: str, value: str) -> None:
        self.events.append(("fill", (selector, value)))

    async def inner_text(self, selector: str) -> str:
        self.events.append(("inner_text", selector))
        return self._text_map.get(selector, "")

    def expect_download(self) -> FakeDownloadContext:
        self.events.append(("expect_download", self._download_filename))
        return FakeDownloadContext(FakeDownload(self._download_filename))

    async def close(self) -> None:
        self.closed = True
        self.events.append(("page.close", None))
        if self._close_error is not None:
            raise self._close_error


class FakeContext:
    def __init__(self, page: FakePage, *, close_error: Exception | None = None) -> None:
        self.page = page
        self.closed = False
        self.new_page_calls = 0
        self.options: dict[str, Any] = {}
        self._close_error = close_error

    async def new_page(self) -> FakePage:
        self.new_page_calls += 1
        return self.page

    async def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class FakeBrowser:
    def __init__(self, context: FakeContext, *, close_error: Exception | None = None) -> None:
        self.context = context
        self.closed = False
        self.new_context_calls = 0
        self._close_error = close_error

    async def new_context(self, **kwargs: Any) -> FakeContext:
        self.new_context_calls += 1
        self.context.options = kwargs
        return self.context

    async def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class FakeBrowserType:
    def __init__(self, browser: FakeBrowser) -> None:
        self.browser = browser
        self.launch_calls = 0
        self.launch_kwargs: dict[str, Any] = {}

    async def launch(self, **kwargs: Any) -> FakeBrowser:
        self.launch_calls += 1
        self.launch_kwargs = kwargs
        return self.browser


class FakePlaywright:
    def __init__(self, browser_type: FakeBrowserType, *, stop_error: Exception | None = None) -> None:
        self.chromium = browser_type
        self.stopped = False
        self._stop_error = stop_error

    async def stop(self) -> None:
        self.stopped = True
        if self._stop_error is not None:
            raise self._stop_error


class FakePlaywrightContextManager:
    def __init__(self, playwright: FakePlaywright) -> None:
        self.playwright = playwright
        self.start_calls = 0

    async def start(self) -> FakePlaywright:
        self.start_calls += 1
        return self.playwright


def _make_fake_stack(
    *,
    goto_hook: Any | None = None,
    page_close_error: Exception | None = None,
    context_close_error: Exception | None = None,
    browser_close_error: Exception | None = None,
    stop_error: Exception | None = None,
    download_filename: str = "installer.exe",
) -> tuple[FakePlaywrightContextManager, FakePlaywright, FakeBrowserType, FakeBrowser, FakeContext, FakePage]:
    page = FakePage(
        goto_hook=goto_hook,
        close_error=page_close_error,
        download_filename=download_filename,
    )
    context = FakeContext(page, close_error=context_close_error)
    browser = FakeBrowser(context, close_error=browser_close_error)
    browser_type = FakeBrowserType(browser)
    playwright = FakePlaywright(browser_type, stop_error=stop_error)
    cm = FakePlaywrightContextManager(playwright)
    return cm, playwright, browser_type, browser, context, page


@pytest.mark.asyncio
async def test_missing_playwright_raises_actionable_runtime_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)

    manager = PlaywrightSessionManager()
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        await manager.ensure_page()


@pytest.mark.asyncio
async def test_lazy_launch_reuses_single_page_across_safe_steps(tmp_path: Path):
    cm, playwright, browser_type, browser, context, page = _make_fake_stack()
    config = PlaywrightSessionConfig(headless=True, default_timeout_ms=9000, download_dir=tmp_path)
    async with PlaywrightSessionManager(config=config, playwright_factory=lambda: cm) as session:
        assert cm.start_calls == 0
        assert not session.is_open

        results = await session.run_plan(
            [
                BrowserAction(action_type=BrowserActionType.WEB_SEARCH, value="magic pointer"),
                BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com/docs"),
                BrowserAction(action_type=BrowserActionType.EXTRACT_TEXT, selector="body"),
            ]
        )

        assert [r.status for r in results] == ["ok", "ok", "ok"]
        assert results[0].detail["url"].startswith("https://duckduckgo.com/?q=")
        assert results[1].detail["url"] == "https://example.com/docs"
        assert results[2].detail["text"] == "Welcome to Magic Pointer"

        assert cm.start_calls == 1
        assert browser_type.launch_calls == 1
        assert browser_type.launch_kwargs == {"headless": True}
        assert browser.new_context_calls == 1
        assert context.options == {"accept_downloads": True}
        assert context.new_page_calls == 1
        assert page.timeout_ms == 9000
        assert session.engine.download_dir == tmp_path
        assert session.is_open

    assert page.closed
    assert context.closed
    assert browser.closed
    assert playwright.stopped
    assert not session.is_open


@pytest.mark.asyncio
async def test_run_plan_pauses_on_risky_steps_and_resumes_when_approved(tmp_path: Path):
    cm, playwright, browser_type, browser, context, page = _make_fake_stack(
        download_filename="setup.exe"
    )
    risky_actions = [
        BrowserAction(
            action_type=BrowserActionType.CLICK_SELECTOR,
            selector="#checkout",
            reason="Checkout cart",
        ),
        BrowserAction(
            action_type=BrowserActionType.SUBMIT_FORM,
            selector="#submit-order",
            reason="Confirm order",
        ),
        BrowserAction(
            action_type=BrowserActionType.DOWNLOAD,
            url="https://example.com/setup.exe",
            selector="#download-btn",
            reason="Download installer",
        ),
    ]

    async with PlaywrightSessionManager(
        config=PlaywrightSessionConfig(download_dir=tmp_path),
        playwright_factory=lambda: cm,
    ) as session:
        for risky in risky_actions:
            plan = [
                BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com/shop"),
                risky,
                BrowserAction(action_type=BrowserActionType.EXTRACT_TEXT, selector="body"),
            ]
            paused = await session.run_plan(plan)
            assert [r.status for r in paused] == ["ok", "confirmation_required"]
            assert paused[1].risk_level == "risky"
            assert paused[1].index == 1
            assert session.is_open

            resumed = await session.run_plan(plan, approved_indices={1})
            assert [r.status for r in resumed] == ["ok", "ok", "ok"]
            assert resumed[1].risk_level == "risky"
            if risky.action_type == BrowserActionType.DOWNLOAD:
                assert Path(resumed[1].detail["path"]).is_file()

        assert browser_type.launch_calls == 1
        assert browser.new_context_calls == 1
        assert context.new_page_calls == 1

    assert page.closed
    assert context.closed
    assert browser.closed
    assert playwright.stopped


@pytest.mark.asyncio
async def test_abort_event_during_inflight_step_cancels_and_closes_resources():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_goto(_url: str) -> None:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    cm, playwright, _, _, context, page = _make_fake_stack(goto_hook=slow_goto)
    abort_event = asyncio.Event()
    session = PlaywrightSessionManager(playwright_factory=lambda: cm)

    task = asyncio.create_task(
        session.run_plan(
            [
                BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com/slow"),
                BrowserAction(action_type=BrowserActionType.EXTRACT_TEXT, selector="body"),
            ],
            abort_event=abort_event,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    abort_event.set()
    results = await asyncio.wait_for(task, timeout=2.0)

    assert len(results) == 1
    assert results[0].status == "aborted"
    assert cancelled.is_set()
    assert page.closed
    assert context.closed
    assert playwright.stopped
    assert not session.is_open


@pytest.mark.asyncio
async def test_abort_before_action_does_not_launch_browser():
    cm, playwright, browser_type, _, _, _ = _make_fake_stack()
    abort_event = asyncio.Event()
    abort_event.set()

    session = PlaywrightSessionManager(playwright_factory=lambda: cm)
    res = await session.run_action(
        BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com"),
        abort_event=abort_event,
    )

    assert res.status == "aborted"
    assert cm.start_calls == 0
    assert browser_type.launch_calls == 0
    assert not playwright.stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_url", ["javascript:alert(1)", "file:///etc/passwd", "data:text/html,hi"])
async def test_unsafe_urls_rejected_before_launching_chromium(bad_url: str):
    factory_calls = 0

    def counting_factory() -> Any:
        nonlocal factory_calls
        factory_calls += 1
        raise AssertionError("Playwright must not launch for unsafe URLs")

    session = PlaywrightSessionManager(
        engine=BrowserAutomationEngine(),
        playwright_factory=counting_factory,
    )
    with pytest.raises(ValueError, match="Unsupported or unsafe browser URL"):
        await session.run_action(
            BrowserAction(action_type=BrowserActionType.NAVIGATE, url=bad_url)
        )
    assert factory_calls == 0

    plan_results = await session.run_plan(
        [
            BrowserAction(action_type=BrowserActionType.NAVIGATE, url=bad_url),
            BrowserAction(action_type=BrowserActionType.EXTRACT_TEXT, selector="body"),
        ]
    )
    assert len(plan_results) == 1
    assert plan_results[0].status == "error"
    assert "Unsupported or unsafe browser URL" in plan_results[0].detail["error"]
    assert factory_calls == 0


@pytest.mark.asyncio
async def test_context_manager_cleans_up_all_handles_even_when_close_raises():
    cm, playwright, _, browser, context, page = _make_fake_stack(
        page_close_error=RuntimeError("page already closed"),
        context_close_error=RuntimeError("context crashed"),
        browser_close_error=RuntimeError("browser disconnected"),
        stop_error=RuntimeError("playwright already stopped"),
    )

    async with PlaywrightSessionManager(playwright_factory=lambda: cm) as session:
        res = await session.run_action(
            BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com")
        )
        assert res.status == "ok"

    assert page.closed
    assert context.closed
    assert browser.closed
    assert playwright.stopped
    assert not session.is_open


@pytest.mark.asyncio
async def test_run_plan_stops_on_execution_error():
    async def failing_goto(_url: str) -> None:
        raise TimeoutError("navigation timed out")

    cm, playwright, _, _, context, page = _make_fake_stack(goto_hook=failing_goto)
    async with PlaywrightSessionManager(playwright_factory=lambda: cm) as session:
        results = await session.run_plan(
            [
                BrowserAction(action_type=BrowserActionType.NAVIGATE, url="https://example.com/timeout"),
                BrowserAction(action_type=BrowserActionType.EXTRACT_TEXT, selector="body"),
            ]
        )

    assert len(results) == 1
    assert results[0].status == "error"
    assert "navigation timed out" in results[0].detail["error"]
    assert page.closed
    assert context.closed
    assert playwright.stopped
