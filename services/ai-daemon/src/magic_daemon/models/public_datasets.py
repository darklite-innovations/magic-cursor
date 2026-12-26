"""Open public web dataset catalog & bounded-memory JSONL importer for MagicPolicyNet.

Enables bootstrapping Magic Pointer's from-scratch PyTorch policy from open GUI/browser
trajectory datasets (e.g. AgentNet, GroundCUA, OmniAct, Mind2Web, OS-Atlas) without
loading entire multi-hundred-GB archives into RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

from PIL import Image
import torch

from magic_daemon.models.dataset import ACTION_TO_INDEX, TrajectorySample, crop_cursor_patch
from magic_daemon.models.magic_policy import FULL_SCREEN_SIZE, PATCH_SIZE, pil_image_to_tensor
from magic_daemon.protocol import ActionType, NormalizedPoint


@dataclass(frozen=True)
class PublicDatasetSpec:
    """Metadata for a publicly available GUI grounding / computer-use dataset."""

    id: str
    hf_repo: str
    domain: str
    approx_size: str
    license: str
    commercial_friendly: bool
    recommended_tier: str
    notes: str


PUBLIC_DATASET_CATALOG: tuple[PublicDatasetSpec, ...] = (
    PublicDatasetSpec(
        id="omniact",
        hf_repo="Writer/omniact",
        domain="desktop+web",
        approx_size="~418 MB",
        license="MIT",
        commercial_friendly=True,
        recommended_tier="starter",
        notes="Compact cross-platform starter dataset with task scripts and UI coordinates.",
    ),
    PublicDatasetSpec(
        id="agentnet",
        hf_repo="xlangai/AgentNet",
        domain="windows+macos+ubuntu+web",
        approx_size="~tens of GB (22.6K tasks)",
        license="MIT",
        commercial_friendly=True,
        recommended_tier="core",
        notes="Cross-platform human desktop trajectories with multi-step actions and reasoning.",
    ),
    PublicDatasetSpec(
        id="groundcua",
        hf_repo="ServiceNow/GroundCUA",
        domain="desktop",
        approx_size="56K screenshots / 3.56M+ boxes",
        license="MIT",
        commercial_friendly=True,
        recommended_tier="core",
        notes="Human-verified desktop UI grounding bounding boxes ideal for from-scratch visual stems.",
    ),
    PublicDatasetSpec(
        id="mind2web",
        hf_repo="osunlp/Mind2Web",
        domain="web",
        approx_size="thousands of tasks across 137+ sites",
        license="CC BY 4.0",
        commercial_friendly=True,
        recommended_tier="core",
        notes="Real-world multi-step web interaction sequences (clicks, typing, selects).",
    ),
    PublicDatasetSpec(
        id="os-atlas",
        hf_repo="OS-Copilot/OS-Atlas-data",
        domain="desktop+mobile+web",
        approx_size="~816-831 GB (subset streamable)",
        license="Apache-2.0",
        commercial_friendly=True,
        recommended_tier="scale",
        notes="Massive multi-domain corpus; stream subsets rather than downloading all at once.",
    ),
    PublicDatasetSpec(
        id="wave-ui-25k",
        hf_repo="agentsea/wave-ui-25k",
        domain="web+desktop+mobile",
        approx_size="~10.6 GB",
        license="Multi-license (check AGPL-3.0 GroundUI-18K subset)",
        commercial_friendly=False,
        recommended_tier="optional",
        notes="Check individual sub-source licenses before commercial redistribution.",
    ),
    PublicDatasetSpec(
        id="weblinx",
        hf_repo="McGill-NLP/WebLINX",
        domain="web",
        approx_size="~233-318 GB full",
        license="CC BY-NC-SA 4.0",
        commercial_friendly=False,
        recommended_tier="research-only",
        notes="Non-commercial multi-turn conversational web navigation demonstrations.",
    ),
)


def list_public_datasets(
    *,
    commercial_only: bool = False,
    tier: str | None = None,
) -> list[PublicDatasetSpec]:
    """Filter the curated public dataset catalog."""
    items = list(PUBLIC_DATASET_CATALOG)
    if commercial_only:
        items = [d for d in items if d.commercial_friendly]
    if tier is not None:
        items = [d for d in items if d.recommended_tier == tier]
    return items


def bbox_to_normalized_center(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float]:
    """Convert `[x1, y1, x2, y2]` (pixel or normalized) into clamped center `[0, 1]`."""
    x1, y1, x2, y2 = bbox
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0:
        cx /= float(width)
        cy /= float(height)
    return (max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)))


def iter_jsonl_samples(
    jsonl_path: Path,
    *,
    image_root: Path | None = None,
    max_samples: int | None = None,
    history_dim: int = 16,
) -> Iterator[TrajectorySample]:
    """Stream normalized TrajectorySamples from a JSONL manifest with bounded memory.

    Expected JSONL record keys:
      - ``image_path``: relative or absolute path to PNG/JPG screenshot
      - ``action_type``: e.g. ``CLICK``, ``TYPE``, ``SCROLL`` (defaults to ``CLICK``)
      - ``target_xy``: ``[x, y]`` normalized `[0, 1]`, OR ``bbox``: ``[x1, y1, x2, y2]``
      - ``prev_xy``: optional previous cursor ``[x, y]`` (defaults to ``[0.5, 0.5]``)
      - ``history``: optional list of floats (padded/truncated to ``history_dim``)
    """
    base_dir = (image_root or jsonl_path.parent).resolve()
    yielded = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if max_samples is not None and yielded >= max_samples:
                break
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            raw_img_path = row.get("image_path")
            if not raw_img_path:
                continue
            img_path = Path(raw_img_path)
            if not img_path.is_absolute():
                img_path = (base_dir / img_path).resolve()
                if not img_path.is_relative_to(base_dir):
                    continue
            if not img_path.is_file():
                continue

            action_name = str(row.get("action_type", "CLICK")).upper()
            try:
                action_type = ActionType(action_name)
            except ValueError:
                continue
            action_idx = ACTION_TO_INDEX.get(action_type)
            if action_idx is None:
                continue

            with Image.open(img_path) as raw_img:
                rgb = raw_img.convert("RGB")
                width, height = rgb.size
                if width <= 0 or height <= 0:
                    continue

                if "target_xy" in row and len(row["target_xy"]) == 2:
                    tx = max(0.0, min(1.0, float(row["target_xy"][0])))
                    ty = max(0.0, min(1.0, float(row["target_xy"][1])))
                elif "bbox" in row and len(row["bbox"]) == 4:
                    b = row["bbox"]
                    tx, ty = bbox_to_normalized_center(
                        (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        width,
                        height,
                    )
                else:
                    continue

                raw_prev = row.get("prev_xy")
                if isinstance(raw_prev, list) and len(raw_prev) == 2:
                    px = max(0.0, min(1.0, float(raw_prev[0])))
                    py = max(0.0, min(1.0, float(raw_prev[1])))
                else:
                    px, py = 0.5, 0.5

                patch_img = crop_cursor_patch(
                    rgb,
                    NormalizedPoint(x=px, y=py, monitor_id="dataset"),
                    PATCH_SIZE,
                )
                patch_tensor = pil_image_to_tensor(patch_img, PATCH_SIZE)
                full_tensor = pil_image_to_tensor(rgb, FULL_SCREEN_SIZE)

            raw_hist = row.get("history")
            if isinstance(raw_hist, list):
                padded = [float(v) for v in raw_hist[-history_dim:]]
                padded = [0.0] * (history_dim - len(padded)) + padded
                hist_tensor = torch.tensor(padded, dtype=torch.float32)
            else:
                hist_tensor = torch.zeros(history_dim, dtype=torch.float32)

            yield TrajectorySample(
                patch=patch_tensor,
                full_screen=full_tensor,
                history=hist_tensor,
                action_idx=action_idx,
                target_xy=torch.tensor([tx, ty], dtype=torch.float32),
            )
            yielded += 1
