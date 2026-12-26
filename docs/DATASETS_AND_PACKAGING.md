# Magic Pointer — Requirements Audit, Open Web Datasets & Packaging Guide

## 1. Requirements Audit Against `feat/magic-pointer-mvp`

| Requirement | Status | Implementation |
|---|---|---|
| **Own AI brain trained from scratch** (zero pretrained weights) | ✅ Done | `services/ai-daemon/src/magic_daemon/models/magic_policy.py` (`MagicPolicyNet` random init) |
| **BYOK fallback agents** (OpenAI, Claude, Gemini, OpenClaw, Ollama/custom) | ✅ Done | `services/ai-daemon/src/magic_daemon/agents/{providers,openclaw_bridge,router}.py` |
| **Ask confirmation for sensitive ops** (paying, shell commands, deleting, booking, negotiating, form submits, executable downloads) | ✅ Done | Expanded `services/ai-daemon/src/magic_daemon/safety.py` + `browser_agent.py` |
| **Antigravity-style browser automation** (web search, navigate, fill, click, extract, download, submit) | ✅ Foundation Added | `services/ai-daemon/src/magic_daemon/browser_agent.py` (optional Playwright runtime + strict `http`/`https` URL validation + risk gating) |
| **Learns every time you use it** (continuous learning loop) | ✅ Wired in Backend | `RollingBufferRecorder` + `_record_teacher_frame` in `POST /summon` + `POST /train` & `GET /training/status` with hot `PolicyInferenceEngine.reload()` |
| **Initial large open web dataset ingestion** | ✅ Catalog + Streaming Importer Added | `services/ai-daemon/src/magic_daemon/models/public_datasets.py` (`PUBLIC_DATASET_CATALOG`, `iter_jsonl_samples`) |
| **Cross-platform installers** (Windows Store / MSIX / NSIS, Linux `apt`/`.deb` / AppImage / Snap, macOS `.dmg`) | ✅ Config + Recipes Added | `apps/desktop/src-tauri/tauri.conf.json`, `packaging/snap/snapcraft.yaml`, `packaging/windows/msix-microsoft-store.md` |

> **Still pending before end-user launch:**
> - Install Linux GUI dev packages (`pkg-config`, `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libdbus-1-dev`, `libxdo-dev`) to compile `--features desktop-full`.
> - Wire `App.tsx` `case "action":` → `OsBridge::inject_action`, live global hotkey / `wiggle_detector` events, `DaemonManager` calling `scripts/bootstrap.py`, and OS-keychain settings persistence endpoints.
> - Connect `BrowserAutomationEngine` to a live Playwright Chromium instance (optional dependency: `uv pip install playwright && playwright install chromium`).

---

## 2. Verified Open Web Datasets for Initial From-Scratch Training

All datasets below are publicly hosted on Hugging Face and can be streamed/converted into Magic Pointer's JSONL format (`iter_jsonl_samples`) with bounded memory so low-spec machines never run out of RAM or disk:

| Dataset | Hugging Face Repo | Domain | Approx. Scale | License | Recommended Tier |
|---|---|---|---|---|---|
| **OmniAct** | `Writer/omniact` | Desktop + Web | ~418 MB | MIT | **Starter** (download first!) |
| **AgentNet** | `xlangai/AgentNet` | Windows + macOS + Ubuntu + Web | 22.6K human tasks | MIT | **Core** |
| **GroundCUA** | `ServiceNow/GroundCUA` | Desktop UI grounding | 56K screenshots / 3.56M+ boxes | MIT | **Core** |
| **Mind2Web** | `osunlp/Mind2Web` | Web action trajectories | Thousands of tasks, 137+ sites | CC BY 4.0 | **Core** |
| **OS-Atlas** | `OS-Copilot/OS-Atlas-data` | Desktop + Mobile + Web | ~816–831 GB | Apache-2.0 | **Scale** (stream subsets only) |
| **WaveUI-25k** | `agentsea/wave-ui-25k` | Web + Desktop + Mobile | ~10.6 GB | Multi-license (check AGPL-3.0 subset) | Optional |
| **WebLINX** | `McGill-NLP/WebLINX` | Conversational web nav | ~233–318 GB full | CC BY-NC-SA 4.0 | Research-only (non-commercial) |

### Recommended Low-Spec Strategy
1. **Start small & clean:** Begin with **OmniAct** (~418 MB, MIT) + a streamed slice of **GroundCUA** (MIT) to train the from-scratch visual encoder and `(x, y)` grounding head without filling disk.
2. **Add multi-step behavior:** Stream subsets of **AgentNet** (desktop) and **Mind2Web** (web) into JSONL manifests (`image_path`, `action_type`, `target_xy` or `bbox`, `prev_xy`).
3. **Continuously personalize:** Every non-excluded safe action executed through Magic Pointer automatically appends to the rolling buffer via `_record_teacher_frame`; call `POST /train` to refine weights and hot-reload locally.

### Fetching & Smoke-Testing via `scripts/fetch_dataset.py`
Use the bounded-memory CLI to list curated datasets, generate a tiny offline synthetic demo dataset, stream rows from the free Hugging Face Datasets Server API (no API keys required), or run a 1-epoch CPU smoke train:

```bash
# List curated datasets, repos, sizes, licenses, commercial flags, and tiers
python services/ai-daemon/scripts/fetch_dataset.py --list

# Offline synthetic UI dataset + 1-epoch CPU smoke train (<1 MB, <2 s)
python services/ai-daemon/scripts/fetch_dataset.py \
  --dataset demo \
  --max-samples 24 \
  --verify-train

# Stream a disk-bounded slice from Hugging Face (refuses if free disk < --min-free-mb)
python services/ai-daemon/scripts/fetch_dataset.py \
  --dataset omniact \
  --max-samples 500 \
  --max-disk-mb 512 \
  --min-free-mb 1024
```

Pass `--out-dir <path>` to override the default `~/.local/share/magic-pointer/datasets/<dataset>`, `--download-images` to cache referenced image URLs under `<out-dir>/images/` (still bounded by `--max-disk-mb`), and `--checkpoint-dir <path>` to choose where `--verify-train` saves `policy_latest.pt`.

---

## 3. Cross-Platform Installation Matrix

| OS | Format | Tauri v2 Native? | Command / Notes |
|---|---|---|---|
| **Linux (Ubuntu/Debian `apt`)** | `.deb` | Yes | `npx tauri build --bundles deb -- --features desktop-full` → `sudo apt install ./Magic\ Pointer_0.1.0_amd64.deb` |
| **Linux (Universal)** | `.AppImage` | Yes | `npx tauri build --bundles appimage -- --features desktop-full` |
| **Linux (Snap)** | `.snap` | Recipe | `packaging/snap/snapcraft.yaml` (run `snapcraft`) |
| **Windows (Installer)** | `.exe` (NSIS) / `.msi` | Yes | `npx tauri build --bundles nsis,msi -- --features desktop-full` |
| **Windows (Microsoft Store)** | Win32 EXE or `.msix` | Repackage | See `packaging/windows/msix-microsoft-store.md` |
| **macOS** | `.dmg` / `.app` | Yes | `npx tauri build --bundles dmg -- --features desktop-full` (build on macOS runner) |
