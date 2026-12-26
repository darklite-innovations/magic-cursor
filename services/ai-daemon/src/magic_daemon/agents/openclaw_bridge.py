"""Abortable CLI/MCP subprocess bridge for invoking OpenClaw loops."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import logging

from magic_daemon.agents.base import parse_agent_response
from magic_daemon.protocol import NormalizedPoint, ProposedAction

logger = logging.getLogger(__name__)


class OpenClawBridge:
    """Subprocess bridge that runs OpenClaw and kills it immediately on abort."""

    def __init__(
        self,
        command: list[str] | None = None,
        terminate_grace_seconds: float = 0.2,
    ) -> None:
        self.command = list(command) if command is not None else ["openclaw", "run"]
        if not self.command:
            raise ValueError("command must not be empty")
        self.terminate_grace_seconds = float(terminate_grace_seconds)

    async def _terminate_process(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        with suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=self.terminate_grace_seconds)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            with suppress(ProcessLookupError):
                await proc.wait()

    async def run_task(
        self,
        prompt: str,
        abort_event: asyncio.Event,
        cursor: NormalizedPoint | None = None,
    ) -> list[ProposedAction]:
        """Launch OpenClaw subprocess for prompt, terminating immediately if abort_event fires."""
        if abort_event.is_set():
            return []

        proc = await asyncio.create_subprocess_exec(
            *self.command,
            prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        comm_task = asyncio.create_task(proc.communicate())
        abort_task = asyncio.create_task(abort_event.wait())

        try:
            done, _ = await asyncio.wait(
                {comm_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if abort_event.is_set() or abort_task in done:
                await self._terminate_process(proc)
                comm_task.cancel()
                with suppress(asyncio.CancelledError, OSError):
                    await comm_task
                return []

            abort_task.cancel()
            with suppress(asyncio.CancelledError):
                await abort_task

            stdout_bytes, stderr_bytes = await comm_task
        except asyncio.CancelledError:
            await self._terminate_process(proc)
            comm_task.cancel()
            abort_task.cancel()
            with suppress(asyncio.CancelledError, OSError):
                await comm_task
            with suppress(asyncio.CancelledError):
                await abort_task
            raise

        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            logger.warning(
                "OpenClaw exited with code %s: %s",
                proc.returncode,
                stderr_text or stdout_text,
            )
            if not stdout_text:
                return []

        fallback_cursor = cursor or NormalizedPoint(x=0.5, y=0.5, monitor_id="d0")
        return parse_agent_response(stdout_text, fallback_cursor)
