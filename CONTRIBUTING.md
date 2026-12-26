# Contributing to Magic Pointer

Thank you for contributing! Magic Pointer is local-first, cross-platform, and open source.

## Development Workflow

1. Fork or create a feature branch from `main`.
2. Keep Python daemon changes under `services/ai-daemon/`, Rust/Tauri changes under `apps/desktop/src-tauri/`, and React overlay changes under `apps/desktop/src/`.
3. Follow our safety & privacy invariants:
   - All screen/cursor coordinates use normalized `[0.0, 1.0]` per monitor plus `monitor_id`.
   - Excluded windows/apps must never be logged to the rolling buffer or sent to cloud BYOK providers.
   - Sensitive operations (`paying`, `shell commands`, `deleting`, `booking`, `form submits`) must require explicit confirmation.
   - Never hardcode or log API keys; use `SecretVault` / OS keychain.

## Verification Before Opening a PR

Run all three test suites:

```bash
cd services/ai-daemon && uv run pytest -v
cd ../../apps/desktop/src-tauri && cargo test && cargo check --all-targets
cd .. && npm test -- --run && npm run build
```
