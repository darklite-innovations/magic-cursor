"""uv virtual environment bootstrapper and hardware accelerator detection."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Literal

AcceleratorType = Literal["cuda", "mps", "cpu"]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _probe_nvidia_smi() -> bool:
    """Return True if nvidia-smi reports at least one accessible CUDA GPU."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    try:
        res = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def detect_accelerator() -> AcceleratorType:
    """Detect the best available compute accelerator ('cuda', 'mps', or 'cpu')."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None:
        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"

    if _probe_nvidia_smi():
        return "cuda"

    if platform.system() == "Darwin" and platform.machine().lower() == "arm64":
        return "mps"

    return "cpu"


def _venv_python_path(venv_dir: Path) -> Path:
    """Return the expected Python interpreter path inside a virtual environment."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _is_venv_ready(venv_python: Path) -> bool:
    """Return True if venv_python exists, is executable, and can import magic_daemon."""
    if not (venv_python.is_file() and os.access(venv_python, os.X_OK)):
        return False
    try:
        res = subprocess.run(
            [str(venv_python), "-c", "import magic_daemon"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_venv(venv_dir: Path, custom_python: Path | None = None) -> Path:
    """Ensure a ready Python interpreter, respecting custom_python or bootstrapping with uv."""
    if custom_python is not None:
        if not custom_python.is_file():
            raise FileNotFoundError(f"Custom Python interpreter not found: {custom_python}")
        if not os.access(custom_python, os.X_OK):
            raise PermissionError(f"Custom Python interpreter is not executable: {custom_python}")
        return custom_python

    venv_python = _venv_python_path(venv_dir)
    if _is_venv_ready(venv_python):
        return venv_python

    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("uv executable not found on PATH; cannot bootstrap AI daemon environment")

    created_venv = not (venv_python.is_file() and os.access(venv_python, os.X_OK))
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if created_venv:
        subprocess.run([uv_bin, "venv", str(venv_dir)], check=True)

    install_cmd = [
        uv_bin,
        "pip",
        "install",
        "--python",
        str(venv_python),
    ]
    if platform.system() == "Linux" and detect_accelerator() == "cpu":
        install_cmd.extend(
            [
                "--index",
                "https://download.pytorch.org/whl/cpu",
                "--default-index",
                "https://pypi.org/simple",
            ]
        )
    install_cmd.extend(["-e", str(_PROJECT_ROOT)])
    try:
        subprocess.run(install_cmd, check=True)
    except Exception:
        if created_venv:
            shutil.rmtree(venv_dir, ignore_errors=True)
        raise
    return venv_python


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting accelerator support or ensuring the daemon venv."""
    parser = argparse.ArgumentParser(description="Bootstrap Magic Pointer AI daemon runtime.")
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=_PROJECT_ROOT / ".venv",
        help="Target virtual environment directory.",
    )
    parser.add_argument(
        "--custom-python",
        type=Path,
        default=None,
        help="Optional user-managed Python interpreter override.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit bootstrap result as JSON.",
    )
    args = parser.parse_args(argv)

    accelerator = detect_accelerator()
    python_path = ensure_venv(args.venv_dir, custom_python=args.custom_python)

    if args.json:
        print(json.dumps({"accelerator": accelerator, "python": str(python_path)}))
    else:
        print(f"accelerator={accelerator} python={python_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
