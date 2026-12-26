"""BYOK agent adapters, secret vault, OpenClaw bridge, and hybrid router."""

from magic_daemon.agents.base import AgentAdapter, SecretVault, parse_agent_response
from magic_daemon.agents.openclaw_bridge import OpenClawBridge
from magic_daemon.agents.providers import (
    ClaudeAdapter,
    CustomOpenAICompatAdapter,
    GeminiAdapter,
    OpenAIAdapter,
)
from magic_daemon.agents.router import HybridRouter

__all__ = [
    "AgentAdapter",
    "ClaudeAdapter",
    "CustomOpenAICompatAdapter",
    "GeminiAdapter",
    "HybridRouter",
    "OpenAIAdapter",
    "OpenClawBridge",
    "SecretVault",
    "parse_agent_response",
]
