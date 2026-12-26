# Magic Pointer (`magic-cursor`)

A cross-platform, local-first AI cursor & keyboard overlay and autonomous browser/OS companion built by **Darklite Innovations**.

Inspired by Google DeepMind's **Magic Pointer** and agentic browser automation workflows, Magic Pointer turns your mouse cursor into a context-aware AI partner across every desktop window and browser tab—combining:

1. **Your Own AI Trained From Scratch (PyTorch):** A lightweight dual-stream vision-action model (`MagicPolicyNet`) initialized with **zero pretrained weights**, trained locally from an always-on rolling buffer, BYOK teacher runs, and streamed open GUI datasets.
2. **BYOK Background Agents & OpenClaw:** Pluggable Bring-Your-Own-Key routing across **Gemini**, **OpenAI (ChatGPT)**, **Anthropic (Claude)**, **OpenClaw** (CLI/MCP subprocess bridge), and local **Ollama / OpenAI-compatible** servers.
3. **Antigravity-Style Browser Automation:** Optional local Playwright controller (`http`/`https`-only URL validation) for web search, navigation, filling forms, text extraction, and downloads.
4. **Hybrid Safety & `<50ms` Panic Abort:** Routine navigation runs automatically with a live target reticle; sensitive operations—especially **paying/checkout**, **shell commands**, **deleting**, **booking**, and **form submissions**—pause for explicit user confirmation. Pressing `Esc` immediately halts autonomous actions and terminates subprocesses.
5. **Privacy-First Rolling Buffer:** Configurable app/window exclusion rules (`1Password`, `Bitwarden`, `Private Browsing`, banking titles, etc.) prevent capturing screenshots/keystrokes or sending excluded context to cloud APIs.

---

## Architecture

```text
magic-cursor/
├── apps/desktop/                 # Tauri v2 (Rust) + React/TypeScript overlay HUD
│   ├── src-tauri/src/os_bridge/  # Linux (X11/Wayland), macOS, Windows capture & input
│   └── src/components/           # CommandPill, QaPopover, ActionReticle, ConfirmCard, SettingsModal
├── services/ai-daemon/           # FastAPI + WebSocket local daemon (127.0.0.1 token-auth)
│   ├── src/magic_daemon/models/  # From-scratch PyTorch policy, dataset builder, trainer, public datasets
│   ├── src/magic_daemon/agents/  # SecretVault, Gemini/OpenAI/Claude/Ollama adapters, OpenClaw bridge
│   └── scripts/                  # uv bootstrapper & streaming Hugging Face dataset fetcher
├── packaging/                    # Linux Snap recipe & Windows MSIX / Microsoft Store guide
├── docs/                         # Design spec, implementation plan, dataset & packaging guide
└── .github/workflows/release.yml # Cross-platform Tauri release CI (Linux, macOS, Windows)
```

---

## Installation

### Option 1 — Download Prebuilt Installers (Easiest)

Prebuilt installers are generated via GitHub Actions (`.github/workflows/release.yml`) on tagged releases (`v*`) or manual workflow runs:

1. Open the repository's **Actions** tab → **Build & Release Installers** → **Run workflow** (or check **Releases** once a release tag such as `v0.1.0` is published).
2. Download the archive for your OS and install:
   - **Linux (Ubuntu / Debian `.deb`):**
     *(Unzip the downloaded artifact first and `cd` into the folder containing the `.deb` file.)*
     ```bash
     sudo apt install ./"Magic Pointer_0.1.0_amd64.deb"
     ```
   - **Linux (`.AppImage`):**
     ```bash
     chmod +x "Magic Pointer_0.1.0_amd64.AppImage"
     ./"Magic Pointer_0.1.0_amd64.AppImage"
     ```
   - **macOS (`.dmg`):** Open the `.dmg` and drag **Magic Pointer** into `Applications`.
   - **Windows (`.exe` / `.msi`):** Run the NSIS `*-setup.exe` or `.msi` installer. See [packaging/windows/msix-microsoft-store.md](packaging/windows/msix-microsoft-store.md) for Microsoft Store / MSIX submission steps.

> **Important:** Make sure the `.deb` file is present in your current directory before running `sudo apt install ./"Magic Pointer_0.1.0_amd64.deb"`, otherwise `apt` will report `E: Unsupported file ... given on commandline`.

---

### Option 2 — Build & Install From Source

#### Prerequisites
- **Git**
- **Python 3.10+** and **[uv](https://docs.astral.sh/uv/)**
- **Node.js 20+** (`npm`)
- **Rust stable toolchain** (`cargo`, `rustc`)
- **OS-specific desktop dependencies:**
  - **Ubuntu / Debian Linux:**
    ```bash
    sudo apt update && sudo apt install -y \
      pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev libdbus-1-dev \
      libxdo-dev libayatana-appindicator3-dev librsvg2-dev patchelf build-essential
    ```
    *Wayland note:* Install `ydotool` and ensure `ydotoold` is running with `uinput` permissions for synthetic mouse/keyboard input on Wayland.
  - **macOS:** Xcode Command Line Tools (`xcode-select --install`). Grant **Accessibility** and **Screen Recording** permissions on first launch.
  - **Windows:** Visual Studio C++ Build Tools + Microsoft Edge WebView2 Runtime (plus WiX Toolset if building `.msi`).

#### Step 1: Clone & Bootstrap the Python AI Daemon
```bash
git clone https://github.com/darklite-innovations/magic-cursor.git
cd magic-cursor/services/ai-daemon

# Auto-creates .venv and detects CUDA / MPS / CPU:
uv run python scripts/bootstrap.py
```
*(Optional browser automation runtime: `uv pip install playwright && playwright install chromium`)*

#### Step 2: Build or Run the Desktop App
```bash
cd ../../apps/desktop
npm install
npm run build

# Run in development mode:
npx tauri dev -- --features desktop-full

# Or build native installers (.deb / .appimage / .dmg / .exe / .msi):
npx tauri build -- --features desktop-full
```

On Ubuntu/Debian, you can then install your locally built `.deb`:
```bash
sudo apt install ./src-tauri/target/release/bundle/deb/"Magic Pointer_0.1.0_amd64.deb"
```

---

## Training Your From-Scratch AI Model

Magic Pointer never requires downloading giant third-party pretrained LLM weights. You can bootstrap from open datasets or run a 2-second offline smoke train:

```bash
cd services/ai-daemon

# 1. List curated open-source datasets (OmniAct, AgentNet, GroundCUA, Mind2Web, OS-Atlas)
uv run python scripts/fetch_dataset.py --list

# 2. Offline demo dataset + 1-epoch CPU smoke train
uv run python scripts/fetch_dataset.py --dataset demo --verify-train

# 3. Stream a starter slice from Hugging Face (bounded memory & disk guard)
uv run python scripts/fetch_dataset.py --dataset omniact --max-samples 200 --max-disk-mb 512
```

See [docs/DATASETS_AND_PACKAGING.md](docs/DATASETS_AND_PACKAGING.md) for the full dataset catalog, licenses, and packaging details.

---

## Running Tests

```bash
# Python AI Daemon (76 tests)
cd services/ai-daemon && uv run pytest -v

# Rust Core & OS Bridge (33 tests, headless default features)
cd apps/desktop/src-tauri && cargo test --offline && cargo check --offline --all-targets

# Frontend Overlay HUD (18 tests + production build)
cd apps/desktop && npm test -- --run && npm run build
```

---

## License

Licensed under the [MIT License](LICENSE).
