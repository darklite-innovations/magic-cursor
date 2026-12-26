# Windows Distribution — Installer & Microsoft Store (MSIX)

Tauri v2 natively generates `.exe` (`nsis`) and `.msi` (`wix`) installers via `apps/desktop/src-tauri/tauri.conf.json`:

```powershell
cd apps/desktop
npm install
npm run build
npx tauri build -- --features desktop-full
```

Output installers:
- `apps/desktop/src-tauri/target/release/bundle/nsis/Magic Pointer_0.1.0_x64-setup.exe`
- `apps/desktop/src-tauri/target/release/bundle/msi/Magic Pointer_0.1.0_x64_en-US.msi`

## Publishing to the Microsoft Store

Tauri v2 does not generate `.msix` directly. You have two official Microsoft Store paths:

1. **Direct Win32 EXE/MSI submission (easiest):**
   - Upload the signed NSIS `-setup.exe` (or `.msi`) as a *Win32 Desktop App* in Microsoft Partner Center with silent install flag `/S`.
2. **Repackage as MSIX:**
   - Install the free **MSIX Packaging Tool** from Microsoft (or `winapp` CLI).
   - Wrap the built `Magic Pointer_0.1.0_x64-setup.exe` into `MagicPointer.msix`.
   - Sign with your certificate and submit to Partner Center.
