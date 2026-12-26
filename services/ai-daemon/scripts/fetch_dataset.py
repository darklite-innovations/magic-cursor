"""Bounded-memory streaming dataset fetcher & JSONL manifest builder for MagicPolicyNet.

Fetches subsets of open GUI grounding / browser trajectory datasets from the free
Hugging Face Datasets Server API (zero paid API keys) or generates a tiny offline
synthetic UI dataset (`--dataset demo`) to verify end-to-end from-scratch training.
Enforces both per-run disk caps (`--max-disk-mb`) and free-space floors (`--min-free-mb`)
so low-spec machines never run out of RAM or disk.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    _DAEMON_ROOT = Path(__file__).resolve().parent.parent
    _SRC_ROOT = _DAEMON_ROOT / "src"
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))

from magic_daemon.models.dataset import TrajectoryDataset
from magic_daemon.models.magic_policy import MagicPolicyNet
from magic_daemon.models.public_datasets import (
    PUBLIC_DATASET_CATALOG,
    PublicDatasetSpec,
    bbox_to_normalized_center,
    iter_jsonl_samples,
)
from magic_daemon.models.trainer import Trainer
from magic_daemon.protocol import ActionType

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
BYTES_PER_MB = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * BYTES_PER_MB
MAX_SINGLE_IMAGE_BYTES = 8 * BYTES_PER_MB

REMOTE_DATASET_IDS: tuple[str, ...] = (
    "omniact",
    "agentnet",
    "groundcua",
    "mind2web",
    "os-atlas",
)
SUPPORTED_DATASETS: tuple[str, ...] = (*REMOTE_DATASET_IDS, "demo")
_CATALOG_BY_ID: dict[str, PublicDatasetSpec] = {
    spec.id: spec for spec in PUBLIC_DATASET_CATALOG
}

_ACTION_ALIASES: dict[str, ActionType] = {
    "click": ActionType.CLICK,
    "left_click": ActionType.CLICK,
    "tap": ActionType.CLICK,
    "select": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "dblclick": ActionType.DOUBLE_CLICK,
    "right_click": ActionType.RIGHT_CLICK,
    "context_click": ActionType.RIGHT_CLICK,
    "type": ActionType.TYPE,
    "input": ActionType.TYPE,
    "text": ActionType.TYPE,
    "write": ActionType.TYPE,
    "scroll": ActionType.SCROLL,
    "move": ActionType.MOVE,
    "hover": ActionType.MOVE,
    "drag": ActionType.DRAG,
    "hotkey": ActionType.HOTKEY,
    "key": ActionType.HOTKEY,
    "press": ActionType.HOTKEY,
}


class DiskBudgetError(RuntimeError):
    """Raised when a dataset write or download would violate disk budget constraints."""


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _nearest_existing_dir(path: Path) -> Path:
    current = path.expanduser().resolve()
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def list_catalog(
    catalog: Sequence[PublicDatasetSpec] = PUBLIC_DATASET_CATALOG,
) -> str:
    """Format the curated public dataset catalog for CLI display."""
    lines = [
        f"{'ID':<13} {'HF REPO':<28} {'SIZE':<30} {'LICENSE':<22} {'COMMERCIAL':<11} {'TIER':<13}"
    ]
    lines.append("-" * len(lines[0]))
    for spec in catalog:
        commercial = "yes" if spec.commercial_friendly else "no"
        lines.append(
            f"{spec.id:<13} {spec.hf_repo:<28} {spec.approx_size:<30} "
            f"{spec.license:<22} {commercial:<11} {spec.recommended_tier:<13}"
        )
    return "\n".join(lines)


def check_disk_budget(
    target_dir: Path,
    *,
    bytes_written: int = 0,
    planned_bytes: int = 0,
    max_disk_mb: float = 512.0,
    min_free_mb: float = 1024.0,
) -> None:
    """Enforce both per-run disk cap (`max_disk_mb`) and free-space floor (`min_free_mb`)."""
    if max_disk_mb < 0:
        raise ValueError("max_disk_mb must be non-negative")
    if min_free_mb < 0:
        raise ValueError("min_free_mb must be non-negative")
    if bytes_written < 0 or planned_bytes < 0:
        raise ValueError("bytes_written and planned_bytes must be non-negative")

    max_disk_bytes = int(max_disk_mb * BYTES_PER_MB)
    projected_written = bytes_written + planned_bytes
    if projected_written > max_disk_bytes:
        raise DiskBudgetError(
            f"Disk budget exceeded: {projected_written} bytes exceeds "
            f"max_disk_mb={max_disk_mb:g} ({max_disk_bytes} bytes)."
        )

    probe_dir = _nearest_existing_dir(target_dir)
    usage = shutil.disk_usage(probe_dir)
    min_free_bytes = int(min_free_mb * BYTES_PER_MB)
    remaining_free = usage.free - planned_bytes
    if remaining_free < min_free_bytes:
        raise DiskBudgetError(
            f"Insufficient free disk space at {probe_dir}: "
            f"{usage.free / BYTES_PER_MB:.1f} MB free, requires at least "
            f"min_free_mb={min_free_mb:g} MB free."
        )


def _extract_dimensions(
    row: dict[str, Any],
    default_width: int,
    default_height: int,
) -> tuple[int, int] | None:
    for w_key, h_key in (("width", "height"), ("screen_width", "screen_height")):
        if w_key in row and h_key in row:
            w, h = row[w_key], row[h_key]
            if _is_finite_number(w) and _is_finite_number(h) and float(w) > 0 and float(h) > 0:
                return (int(round(float(w))), int(round(float(h))))

    for size_key in ("image_size", "screen_size", "resolution"):
        raw = row.get(size_key)
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 2
            and _is_finite_number(raw[0])
            and _is_finite_number(raw[1])
            and float(raw[0]) > 0
            and float(raw[1]) > 0
        ):
            return (int(round(float(raw[0]))), int(round(float(raw[1]))))

    img = row.get("image")
    if isinstance(img, dict):
        w, h = img.get("width"), img.get("height")
        if _is_finite_number(w) and _is_finite_number(h) and float(w) > 0 and float(h) > 0:
            return (int(round(float(w))), int(round(float(h))))

    if default_width <= 0 or default_height <= 0:
        return None
    return (default_width, default_height)


def _parse_action_type(row: dict[str, Any]) -> ActionType | None:
    raw_action = None
    for key in ("action_type", "action", "operation"):
        if key in row and row[key] is not None:
            raw_action = row[key]
            break
    if raw_action is None:
        return ActionType.CLICK
    if not isinstance(raw_action, str):
        return None
    normalized = raw_action.strip()
    if not normalized:
        return ActionType.CLICK
    try:
        return ActionType(normalized.upper())
    except ValueError:
        return _ACTION_ALIASES.get(normalized.lower())


def _normalize_point(
    raw: Any,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    if isinstance(raw, dict) and "x" in raw and "y" in raw:
        x_val, y_val = raw["x"], raw["y"]
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        x_val, y_val = raw[0], raw[1]
    else:
        return None

    if not (_is_finite_number(x_val) and _is_finite_number(y_val)):
        return None
    x = float(x_val)
    y = float(y_val)
    if max(abs(x), abs(y)) > 1.0:
        x /= float(width)
        y /= float(height)
    return (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))


def _normalize_history(raw: Any, history_dim: int) -> list[float]:
    if not isinstance(raw, (list, tuple)):
        return [0.0] * history_dim
    cleaned = [float(v) for v in raw if _is_finite_number(v)]
    tail = cleaned[-history_dim:]
    return [0.0] * (history_dim - len(tail)) + tail


def convert_row_to_manifest_entry(
    row: dict[str, Any],
    *,
    image_path: str | None = None,
    default_width: int = 1000,
    default_height: int = 1000,
    history_dim: int = 16,
    source: str | None = None,
) -> dict[str, Any] | None:
    """Normalize a raw dataset row into Magic Pointer's `manifest.jsonl` schema.

    Supports both bounding boxes (`bbox`, `box`, `bounding_box`, `bounds`, `target_bbox`)
    and points (`target_xy`, `point`, `click_point`, `coord`, `coordinates`, `xy`).
    Returns `None` for malformed rows.
    """
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("row"), dict) and len(row) <= 3:
        row = row["row"]

    dims = _extract_dimensions(row, default_width, default_height)
    if dims is None:
        return None
    width, height = dims

    action_type = _parse_action_type(row)
    if action_type is None:
        return None

    bbox_out: list[float] | None = None
    target_xy: tuple[float, float] | None = None

    for bbox_key in ("bbox", "box", "bounding_box", "bounds", "target_bbox"):
        if bbox_key not in row or row[bbox_key] is None:
            continue
        raw_bbox = row[bbox_key]
        if (
            not isinstance(raw_bbox, (list, tuple))
            or len(raw_bbox) != 4
            or not all(_is_finite_number(v) for v in raw_bbox)
        ):
            return None
        x1, y1, x2, y2 = (float(v) for v in raw_bbox)
        if x2 < x1 or y2 < y1:
            return None
        target_xy = bbox_to_normalized_center((x1, y1, x2, y2), width, height)
        bbox_out = [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]
        break

    if target_xy is None:
        for point_key in ("target_xy", "point", "click_point", "coord", "coordinates", "xy"):
            if point_key not in row or row[point_key] is None:
                continue
            target_xy = _normalize_point(row[point_key], width, height)
            if target_xy is None:
                return None
            break

    if target_xy is None:
        return None

    prev_xy = _normalize_point(row.get("prev_xy"), width, height)
    if prev_xy is None:
        prev_xy = (0.5, 0.5)

    resolved_image_path = image_path
    if resolved_image_path is None:
        for key in ("image_path", "screenshot_path", "file_name"):
            candidate = row.get(key)
            if isinstance(candidate, str) and candidate.strip():
                resolved_image_path = candidate.strip()
                break
    if resolved_image_path is None:
        resolved_image_path = ""

    entry: dict[str, Any] = {
        "image_path": resolved_image_path,
        "action_type": action_type.value,
        "target_xy": [round(target_xy[0], 6), round(target_xy[1], 6)],
        "prev_xy": [round(prev_xy[0], 6), round(prev_xy[1], 6)],
        "history": _normalize_history(row.get("history"), history_dim),
    }
    if bbox_out is not None:
        entry["bbox"] = bbox_out
    if source:
        entry["source"] = source
    for text_key in ("instruction", "task", "prompt"):
        raw_text = row.get(text_key)
        if isinstance(raw_text, str) and raw_text.strip():
            entry["instruction"] = raw_text.strip()
            break
    return entry


def generate_demo_dataset(
    out_dir: Path,
    *,
    max_samples: int = 24,
    max_disk_mb: float = 16.0,
    min_free_mb: float = 1.0,
    image_size: tuple[int, int] = (160, 120),
    seed: int = 42,
    history_dim: int = 16,
) -> Path:
    """Generate a compact deterministic synthetic UI dataset for offline smoke training."""
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    width, height = image_size
    if width < 32 or height < 32:
        raise ValueError("image_size dimensions must be at least 32px")

    out_dir = Path(out_dir)
    check_disk_budget(
        out_dir,
        bytes_written=0,
        planned_bytes=0,
        max_disk_mb=max_disk_mb,
        min_free_mb=min_free_mb,
    )

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    rng = random.Random(seed)
    action_cycle = (
        ActionType.CLICK,
        ActionType.TYPE,
        ActionType.SCROLL,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.MOVE,
    )
    accents = (
        (64, 156, 255),
        (52, 199, 89),
        (255, 159, 10),
        (191, 90, 242),
    )

    bytes_written = 0
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        for idx in range(max_samples):
            action_type = action_cycle[idx % len(action_cycle)]
            is_input = action_type == ActionType.TYPE
            box_w = rng.randint(44, 72) if is_input else rng.randint(28, 52)
            box_h = rng.randint(16, 22) if is_input else rng.randint(16, 26)
            x1 = rng.randint(8, max(8, width - box_w - 8))
            y1 = rng.randint(24, max(24, height - box_h - 8))
            x2 = x1 + box_w
            y2 = y1 + box_h

            img = Image.new("RGB", (width, height), color=(20, 24, 34))
            draw = ImageDraw.Draw(img)
            # Subtle window chrome bar
            draw.rectangle((0, 0, width - 1, 16), fill=(36, 42, 58))
            draw.ellipse((6, 5, 12, 11), fill=(255, 95, 86))
            draw.ellipse((18, 5, 24, 11), fill=(255, 189, 46))
            draw.ellipse((30, 5, 36, 11), fill=(39, 201, 63))

            color = accents[idx % len(accents)]
            if is_input:
                draw.rectangle((x1, y1, x2, y2), fill=(245, 247, 250), outline=color, width=2)
                draw.line((x1 + 6, y1 + 4, x1 + 6, y2 - 4), fill=(30, 35, 45), width=1)
            else:
                draw.rectangle((x1, y1, x2, y2), fill=color, outline=(255, 255, 255), width=1)

            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            png_bytes = buf.getvalue()

            rel_img_path = f"images/sample_{idx:04d}.png"
            tx, ty = bbox_to_normalized_center((x1, y1, x2, y2), width, height)
            prev_xy = [round(rng.uniform(0.05, 0.95), 6), round(rng.uniform(0.05, 0.95), 6)]
            history = [0.0] * history_dim
            for h_idx in range(min(3, history_dim)):
                history[history_dim - 1 - h_idx] = round(rng.uniform(0.0, 1.0), 4)

            entry = {
                "image_path": rel_img_path,
                "action_type": action_type.value,
                "target_xy": [round(tx, 6), round(ty, 6)],
                "bbox": [x1, y1, x2, y2],
                "prev_xy": prev_xy,
                "history": history,
                "source": "demo",
                "instruction": f"{action_type.value} control #{idx}",
            }
            line_bytes = (json.dumps(entry) + "\n").encode("utf-8")

            check_disk_budget(
                out_dir,
                bytes_written=bytes_written,
                planned_bytes=len(png_bytes) + len(line_bytes),
                max_disk_mb=max_disk_mb,
                min_free_mb=min_free_mb,
            )

            img_path = out_dir / rel_img_path
            img_path.write_bytes(png_bytes)
            manifest_file.write(line_bytes.decode("utf-8"))
            bytes_written += len(png_bytes) + len(line_bytes)

    return manifest_path


def _read_bounded_bytes(response: httpx.Response, max_bytes: int) -> bytes:
    """Stream an HTTP response body into memory with a strict byte cap."""
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise DiskBudgetError(
                f"Remote response exceeded bounded cap of {max_bytes} bytes."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _download_image_bounded(
    http_client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    out_dir: Path,
    bytes_written: int,
    max_disk_mb: float,
    min_free_mb: float,
) -> int | None:
    """Stream an http/https image to disk respecting disk budget limits."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return None
    max_disk_bytes = int(max_disk_mb * BYTES_PER_MB)
    remaining_budget = max(0, max_disk_bytes - bytes_written)
    cap = min(MAX_SINGLE_IMAGE_BYTES, remaining_budget)
    if cap <= 0:
        raise DiskBudgetError("Disk budget exhausted before image download.")

    with http_client.stream("GET", url) as resp:
        resp.raise_for_status()
        data = _read_bounded_bytes(resp, cap)

    check_disk_budget(
        out_dir,
        bytes_written=bytes_written,
        planned_bytes=len(data),
        max_disk_mb=max_disk_mb,
        min_free_mb=min_free_mb,
    )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(data)
    return len(data)


def fetch_hf_dataset_rows(
    dataset_id: str,
    out_dir: Path,
    *,
    max_samples: int = 500,
    max_disk_mb: float = 512.0,
    min_free_mb: float = 1024.0,
    page_size: int = 100,
    config: str = "default",
    split: str = "train",
    timeout_s: float = 30.0,
    download_images: bool = False,
    client: httpx.Client | None = None,
) -> tuple[Path, int]:
    """Stream paginated rows from Hugging Face Datasets Server into `manifest.jsonl`.

    Refuses to start if free disk space is below `min_free_mb`, writing zero bytes.
    Stops cleanly before exceeding `max_disk_mb`.
    """
    spec = _CATALOG_BY_ID.get(dataset_id)
    if spec is None:
        raise ValueError(
            f"Unknown dataset '{dataset_id}'. Expected one of: {', '.join(_CATALOG_BY_ID)}"
        )
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    if page_size <= 0:
        raise ValueError("page_size must be positive")

    out_dir = Path(out_dir)
    # Fail before creating directories, issuing network requests, or writing any bytes.
    check_disk_budget(
        out_dir,
        bytes_written=0,
        planned_bytes=0,
        max_disk_mb=max_disk_mb,
        min_free_mb=min_free_mb,
    )

    manifest_path = out_dir / "manifest.jsonl"
    written = 0
    bytes_written = 0
    offset = 0
    manifest_handle = None

    owns_client = client is None
    http_client = (
        client
        if client is not None
        else httpx.Client(timeout=timeout_s, follow_redirects=True)
    )

    try:
        budget_hit = False
        while written < max_samples and not budget_hit:
            length = min(page_size, max_samples - written)
            params = {
                "dataset": spec.hf_repo,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            }
            with http_client.stream("GET", HF_ROWS_ENDPOINT, params=params) as resp:
                resp.raise_for_status()
                raw_bytes = _read_bounded_bytes(resp, MAX_RESPONSE_BYTES)

            payload = json.loads(raw_bytes.decode("utf-8"))
            rows = payload.get("rows", [])
            if not isinstance(rows, list) or not rows:
                break

            for item in rows:
                if written >= max_samples:
                    break
                raw_row = item.get("row", item) if isinstance(item, dict) else None
                if not isinstance(raw_row, dict):
                    continue

                local_img_rel: str | None = None
                if download_images and isinstance(raw_row.get("image"), dict):
                    src_url = raw_row["image"].get("src")
                    if isinstance(src_url, str) and src_url.strip():
                        rel = f"images/sample_{written:05d}.png"
                        try:
                            img_bytes = _download_image_bounded(
                                http_client,
                                src_url.strip(),
                                out_dir / rel,
                                out_dir=out_dir,
                                bytes_written=bytes_written,
                                max_disk_mb=max_disk_mb,
                                min_free_mb=min_free_mb,
                            )
                            if img_bytes is not None:
                                bytes_written += img_bytes
                                local_img_rel = rel
                        except DiskBudgetError:
                            budget_hit = True
                            break

                entry = convert_row_to_manifest_entry(
                    raw_row,
                    image_path=local_img_rel,
                    source=spec.id,
                )
                if entry is None:
                    continue

                line = json.dumps(entry) + "\n"
                line_bytes = line.encode("utf-8")
                try:
                    check_disk_budget(
                        out_dir,
                        bytes_written=bytes_written,
                        planned_bytes=len(line_bytes),
                        max_disk_mb=max_disk_mb,
                        min_free_mb=min_free_mb,
                    )
                except DiskBudgetError:
                    budget_hit = True
                    break

                if manifest_handle is None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    manifest_handle = manifest_path.open("w", encoding="utf-8")

                manifest_handle.write(line)
                bytes_written += len(line_bytes)
                written += 1

            offset += len(rows)
            if len(rows) < length:
                break
    finally:
        if manifest_handle is not None:
            manifest_handle.close()
        if owns_client:
            http_client.close()

    return manifest_path, written


def run_verify_train(
    manifest_path: Path,
    checkpoint_dir: Path,
    *,
    max_samples: int = 64,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Run a 1-epoch CPU smoke train on `manifest_path` and save a `.pt` checkpoint."""
    samples = list(iter_jsonl_samples(Path(manifest_path), max_samples=max_samples))
    if not samples:
        raise ValueError(f"No valid training samples loaded from {manifest_path}")

    dataset = TrajectoryDataset(samples)
    model = MagicPolicyNet()
    trainer = Trainer(model, checkpoint_dir=Path(checkpoint_dir), device="cpu")
    metrics = trainer.train_epoch(dataset, batch_size=batch_size)
    ckpt_path = trainer.save_checkpoint("policy_latest.pt")
    return {
        "samples": len(samples),
        "epoch": trainer.epoch,
        "checkpoint": str(ckpt_path),
        "metrics": metrics,
    }


def _default_out_dir(dataset: str) -> Path:
    return Path.home() / ".local" / "share" / "magic-pointer" / "datasets" / dataset


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for listing, fetching, generating demo data, and smoke training."""
    parser = argparse.ArgumentParser(
        description="Fetch or synthesize bounded-disk datasets for MagicPolicyNet."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List curated public datasets and exit.",
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default=None,
        help="Dataset ID to fetch from Hugging Face or 'demo' for offline synthetic data.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: ~/.local/share/magic-pointer/datasets/<dataset>).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Maximum number of samples to write (default: 500).",
    )
    parser.add_argument(
        "--max-disk-mb",
        type=float,
        default=512.0,
        help="Maximum disk space in MB to write for this run (default: 512).",
    )
    parser.add_argument(
        "--min-free-mb",
        type=float,
        default=1024.0,
        help="Minimum free disk space in MB required for remote downloads (default: 1024).",
    )
    parser.add_argument(
        "--download-images",
        action="store_true",
        help="Also stream image URLs from remote rows into <out-dir>/images/.",
    )
    parser.add_argument(
        "--verify-train",
        action="store_true",
        help="Run a 1-epoch CPU smoke train on the generated manifest.jsonl.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Checkpoint directory for --verify-train (default: <out-dir>/checkpoints).",
    )
    args = parser.parse_args(argv)

    if args.list:
        print(list_catalog())
        return 0

    if args.dataset is None:
        parser.error("--dataset is required unless --list is specified")

    out_dir = (args.out_dir or _default_out_dir(args.dataset)).expanduser()

    try:
        if args.dataset == "demo":
            manifest_path = generate_demo_dataset(
                out_dir,
                max_samples=args.max_samples,
                max_disk_mb=args.max_disk_mb,
                min_free_mb=min(args.min_free_mb, 1.0),
            )
            print(f"Generated demo dataset at {manifest_path}")
        else:
            manifest_path, written = fetch_hf_dataset_rows(
                args.dataset,
                out_dir,
                max_samples=args.max_samples,
                max_disk_mb=args.max_disk_mb,
                min_free_mb=args.min_free_mb,
                download_images=args.download_images,
            )
            print(f"Fetched {written} rows for '{args.dataset}' into {manifest_path}")
    except DiskBudgetError as exc:
        print(f"Disk budget error: {exc}", file=sys.stderr)
        return 2

    if args.verify_train:
        ckpt_dir = (args.checkpoint_dir or (out_dir / "checkpoints")).expanduser()
        summary = run_verify_train(manifest_path, ckpt_dir, max_samples=args.max_samples)
        print(json.dumps(summary))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
