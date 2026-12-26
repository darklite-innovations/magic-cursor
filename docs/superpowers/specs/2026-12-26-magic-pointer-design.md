# Magic Pointer — Design Specification

**Date:** 2026-12-26  
**Project Root:** `/home/darklite/Darklite_innovations/Projects/Magic_cursor`  
**Status:** Ready for User Approval

---

## 1. Intent & Why

Build a cross-platform desktop **Magic Pointer** inspired by Google DeepMind's Magic Pointer—turning the passive mouse cursor and keyboard into a context-aware, autonomous AI partner. Instead of copying, pasting, or switching into a separate chat window, the user points at or selects anything on screen, summons a floating command pill right at the cursor, and lets the AI either answer/explain or autonomously operate the mouse and keyboard across applications.

Crucially, the system combines **two AI layers**:
1. **Your Own AI Trained From Scratch (PyTorch):** A custom lightweight vision-action and UI-grounding model trained locally on your own screen + cursor + keyboard trajectories, giving fast, private, zero-marginal-cost execution for learned workflows.
2. **BYOK Background Agents:** Pluggable Bring-Your-Own-Key agents (Gemini, OpenAI/ChatGPT, Anthropic/Claude, OpenClaw, and custom/local OpenAI-compatible endpoints) running in the background for complex reasoning, fallback when the local model is uncertain, and teacher distillation to generate training trajectories for the from-scratch model.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **OS-Wide Floating Cursor UX:** Lightweight, transparent, click-through overlay that follows/anchors to the cursor with an animated prompt pill, live action HUD (showing target highlights before/during clicks), and confirmation prompts.
- **Cross-Platform From Day One:** Support Linux (X11 and Wayland), Windows, and macOS behind clean OS-abstraction layers for global hotkeys, screen capture, active-window metadata, and mouse/keyboard injection.
- **Full Autonomous OS Control (Computer Use):** Move cursor, click/double-click/right-click/drag, scroll, type text, and trigger keyboard shortcuts across any desktop application.
- **Dual-Layer AI Engine:**
  - Custom PyTorch vision-action model trained from scratch (behavioral cloning / UI-grounding + action-type & coordinate prediction) with local training pipeline and checkpoint management.
  - BYOK agent router supporting Gemini, OpenAI, Claude, OpenClaw, and custom endpoints in the background.
- **Always-On Rolling Buffer Recorder:** Continuously records recent screen patches/frames + cursor/keyboard events into a bounded local ring buffer, respecting configurable app/window exclusion rules (e.g., password managers, private browsing, banking) and offering one-click promotion/export into training datasets.
- **Hybrid Safety & Instant Abort:** Routine navigation/typing runs automatically with a visible cursor indicator; risky/destructive actions (sending messages/emails, deleting files, submitting forms, shell/terminal execution, financial actions) pause for explicit confirmation. Pressing `Esc` (or Panic hotkey) immediately halts all autonomous input.

### Non-Goals
- Training a general-purpose frontier LLM from scratch (the from-scratch PyTorch model is a specialized vision-action / UI-grounding & workflow policy model, while BYOK agents handle broad language/reasoning).
- Replacing full-featured IDE or browser automation frameworks like Playwright/Selenium for headless server scraping.
- Cloud syncing or remote telemetry of recorded screen/input data (all rolling-buffer recordings and local model weights stay strictly on the user's machine).

### Anti-Goals
- **Runaway Input Hijacking:** The autonomous loop must never trap the user's mouse/keyboard; `Esc` / panic abort must preempt at the OS-hook level within <50ms.
- **Privacy Leaks:** Never capture or log keystrokes/screenshots when an excluded window/app is focused, and never send excluded-app content to BYOK cloud APIs.
- **Heavy / Laggy Overlay:** The cursor UI must never block normal desktop clicks when inactive (strict click-through when idle).

---

## 3. Constraints

- **Cross-Platform OS Realities:**
  - *Linux:* Must handle both X11 and Wayland (e.g., `evdev`/`uinput` or `ydotool`/portal fallbacks on Wayland where global cursor positioning and synthetic input are restricted compared to X11).
  - *macOS:* Requires Accessibility & Screen Recording permissions; graceful permission-check onboarding.
  - *Windows:* Standard Win32 / `SendInput` / DXGI screen capture, handling DPI scaling accurately.
- **Coordinate Normalization:** All screen captures, cursor coordinates, and model predictions must use normalized `[0, 1]` coordinates per display (plus monitor ID) so training data and actions remain resolution- and DPI-independent.
- **Local Compute Budget:** The from-scratch PyTorch model must be small enough to train/fine-tune and run inference on consumer GPUs (or Apple Silicon MPS / CPU fallback) without blocking the UI.

---

## 4. Approaches Considered

| Approach | Tradeoffs | Verdict |
|---|---|---|
| **1. Hybrid: Tauri (Rust + React/HTML) Overlay + Python AI Daemon** | Clean separation: Rust/Tauri handles native cross-platform transparent overlays, DPI, global hotkeys, and fast screen/input primitives; Python handles PyTorch training/inference and BYOK agent SDKs over local WebSocket/HTTP. Slightly more IPC plumbing, but best UX + ML ecosystem. | **Selected** |
| **2. Pure Python (PySide6/Qt6 + PyTorch)** | Single language, simpler local process model. Harder to achieve smooth, modern glassmorphic/glowing cursor animations and reliable click-through transparency across Linux Wayland, macOS, and Windows. | Rejected |
| **3. Electron + Python AI Daemon** | Fast web UI iteration, similar split to Tauri, but significantly higher idle RAM/CPU footprint for an always-on background utility. | Rejected |

---

## 5. Architecture & Decided Design

### 5.1 System Topology
1. **Tauri Desktop Shell (`apps/desktop/` — Rust + React/TypeScript):**
   - **Overlay Window:** Always-on-top, frameless, transparent, click-through when idle; activates around the cursor when summoned.
   - **Trigger Engine:** Global hotkey listener (configurable, default e.g. `Alt+Space` / `Super+G`) + optional cursor wiggle detector + dedicated `Esc` Panic/Abort hook.
   - **Visual HUD:**
     - Glowing cursor ring + floating command pill (text input + quick context chips).
     - **[Architect's Call] Q&A Popover:** For non-action queries (e.g., *"explain this error"*), the command pill expands into a scrollable markdown/code popover anchored near the cursor with one-click Copy and an optional multi-turn follow-up input.
     - Live action indicator (target reticle + action label) during autonomous execution.
     - Inline confirmation card for risky actions (`Enter` to approve, `Esc` to abort).
     - Settings / BYOK Key Vault / Rolling Buffer Exclusion Rules / Training Dashboard.
   - **OS Input & Capture Bridge:** Screen/region capture (around cursor + full active monitor), active window title/process inspection (for exclusion rules), and mouse/keyboard injection.
     - **[Architect's Call] Linux Wayland Support:** Provide a one-time `udev`/`ydotool` setup helper for synthetic input on Wayland, and fall back to a fixed/centered HUD position on compositors (e.g., GNOME/Mutter) that restrict arbitrary cursor-anchored window placement.
2. **Python AI & Training Daemon (`services/ai-daemon/` — Python + PyTorch):**
   - **[Architect's Call] Runtime Lifecycle:** Auto-managed `uv` virtual environment bootstrap on first launch with automatic CPU/CUDA/MPS detection, plus a Settings override to point to a user-managed Python environment.
   - **Local IPC Server:** FastAPI / WebSocket server on `127.0.0.1` (authenticated via per-session local token).
   - **Rolling Buffer Recorder:**
     - Receives periodic/event-driven screen snapshots + cursor/keyboard events from the Tauri/OS bridge.
     - Evaluates **App/Window Exclusion Rules** before writing anything to disk/memory; paused automatically when an excluded app is focused.
     - Stores bounded ring-buffer segments (configurable max duration/size, e.g., last 15–30 minutes or N GB) in local storage.
   - **From-Scratch PyTorch Model (`models/magic_policy/`) — Hybrid Grounder + Next-Action Predictor:**
     - Custom neural architecture trained from scratch (vision encoder + cursor/history context + action head predicting action type, normalized `(x, y)` UI target, and confidence score).
     - Works in a **Hybrid Grounder + BYOK Planner** loop: BYOK agents interpret open-ended natural-language prompts and plan sub-goals, while the from-scratch PyTorch model handles fast local UI element grounding and next-action prediction on learned workflows (falling back to BYOK vision grounding when confidence is low).
     - **Training Pipeline:** Dataset builder converting rolling-buffer segments and BYOK teacher trajectories into `(image_patch, full_screen_downscaled, action_history) -> (action_type, target_xy)` samples; local PyTorch training loop with checkpoints, loss/accuracy metrics, and hot-reload into inference.
   - **BYOK Background Agent Router (`agents/`):**
     - Unified async adapter interface for **Gemini**, **OpenAI (ChatGPT)**, **Anthropic (Claude)** (via official SDKs / HTTP APIs), plus a **CLI / MCP tool-call bridge for OpenClaw** (invoking OpenClaw and letting it run its own loop, while keeping the `Esc` panic hook active to terminate the subprocess/session immediately on abort), and custom OpenAI-compatible/Ollama endpoints.
     - Keys stored securely in OS keychain / encrypted local store (never hardcoded or logged).
     - Acts as: (a) **Planner / Heavy Reasoner / Fallback** for open-ended language prompts and low-confidence states, and (b) **Teacher** whose successful action trajectories are logged for distilling into the from-scratch PyTorch model.
   - **Safety Classifier & Action Gate:**
     - Classifies proposed actions into `safe` (move, scroll, focus, non-destructive click, typing in non-sensitive fields) vs `risky` (sending/submitting, deleting, terminal/sudo commands, payments, closing unsaved work) and pauses execution for user confirmation on `risky` actions.

### 5.2 Core User Flows
1. **Summon & Act:** User presses global hotkey (or wiggles cursor) → Overlay pops up at cursor with screen context captured → User types (e.g., *"fill this form from my notes"* or *"explain this error"*) → Router decides local PyTorch model vs BYOK agent (or hybrid plan+grounding) → Routine steps execute with live reticle; risky steps pause for confirmation → `Esc` aborts anytime.
2. **Always-On Learning Loop:** Rolling buffer captures non-excluded desktop activity → User can mark a recent segment as a demonstration or let BYOK teacher runs auto-save trajectories → Training pipeline trains/updates the from-scratch PyTorch weights in the background.

---

## 6. Left to the Builder

The builder has full discretion over:
- Exact Rust crates (`tauri`, `rdev`, `enigo`, `xcap`/`scrap`, etc.) and Python packages (`torch`, `fastapi`, `uvicorn`, `google-genai`, `openai`, `anthropic`, `pillow`, etc.) that best support cross-platform X11/Wayland/macOS/Windows reliability.
- Specific PyTorch model architecture details (e.g., lightweight ConvNeXt/ViT-tiny vision backbone + transformer/MLP action head) and hyperparameter defaults, provided it trains from scratch without requiring pretrained weights.
- Exact local WebSocket/HTTP JSON schema between the Tauri shell and Python daemon.
- UI styling details for the DeepMind-inspired glowing cursor ring and floating command pill.
