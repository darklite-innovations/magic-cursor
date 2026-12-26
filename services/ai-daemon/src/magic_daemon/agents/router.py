"""Hybrid router combining local MagicPolicyNet inference, BYOK agents, and OpenClaw."""

from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import io
import re
from typing import Literal

from PIL import Image

from magic_daemon.agents.base import AgentAdapter
from magic_daemon.agents.openclaw_bridge import OpenClawBridge
from magic_daemon.models.magic_policy import PolicyInferenceEngine
from magic_daemon.protocol import NormalizedPoint, ProposedAction

_QA_PREFIX_RE = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you|would\s+you)\s+)?"
    r"(?:explain|what|why|how|summarize|describe|who|where|when|which|tell\s+me)\b",
    re.IGNORECASE,
)


def _is_qa_prompt(prompt: str) -> bool:
    """Return True when prompt appears to be an informational Q&A question."""
    stripped = prompt.strip()
    if not stripped:
        return False
    if stripped.endswith("?"):
        return True
    return bool(_QA_PREFIX_RE.match(stripped))


def _encode_image_b64(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class HybridRouter:
    """Routes prompts between local PyTorch policy, BYOK adapters, and OpenClaw."""

    def __init__(
        self,
        local_policy: PolicyInferenceEngine,
        adapters: dict[str, AgentAdapter],
        openclaw: OpenClawBridge,
    ) -> None:
        self.local_policy = local_policy
        self.adapters = adapters
        self.openclaw = openclaw

    async def route(
        self,
        prompt: str,
        provider: str,
        patch_img: Image.Image | None,
        full_img: Image.Image | None,
        history: list[float],
        cursor: NormalizedPoint,
        abort_event: asyncio.Event,
        screen_b64: str | None = None,
        mode: Literal["auto", "action", "qa"] = "auto",
    ) -> list[ProposedAction]:
        """Route request via OpenClaw, local policy, or BYOK adapter fallback."""
        if abort_event.is_set():
            return []

        if mode not in {"auto", "action", "qa"}:
            raise ValueError(f"Unsupported routing mode: '{mode}'")

        provider_key = provider.strip().lower()
        if provider_key == "openclaw":
            return await self.openclaw.run_task(prompt, abort_event, cursor=cursor)

        is_qa = mode == "qa" or (mode == "auto" and _is_qa_prompt(prompt))
        if not is_qa:
            local_action = self.local_policy.predict(
                patch_img,
                full_img,
                history,
                cursor.monitor_id,
            )
            if local_action is not None:
                return [local_action]

        adapter = self.adapters.get(provider) or self.adapters.get(provider_key)
        if adapter is None:
            raise ValueError(f"Unknown or unconfigured BYOK provider: '{provider}'")

        resolved_screen_b64 = screen_b64 if screen_b64 is not None else _encode_image_b64(full_img)

        plan_task = asyncio.create_task(
            adapter.plan_or_answer(prompt, resolved_screen_b64, cursor)
        )
        abort_task = asyncio.create_task(abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {plan_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if abort_event.is_set() or abort_task in done:
                plan_task.cancel()
                with suppress(asyncio.CancelledError):
                    await plan_task
                return []
            abort_task.cancel()
            with suppress(asyncio.CancelledError):
                await abort_task
            return await plan_task
        except asyncio.CancelledError:
            plan_task.cancel()
            abort_task.cancel()
            with suppress(asyncio.CancelledError):
                await plan_task
            with suppress(asyncio.CancelledError):
                await abort_task
            raise
