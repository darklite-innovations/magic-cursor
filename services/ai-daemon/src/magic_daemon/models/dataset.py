"""Dataset builder converting buffer frames and trajectories into PyTorch samples."""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Sequence

from PIL import Image, UnidentifiedImageError
import torch
from torch import Tensor
from torch.utils.data import Dataset

from magic_daemon.models.magic_policy import (
    DEFAULT_ACTION_ORDER,
    FULL_SCREEN_SIZE,
    PATCH_SIZE,
    pil_image_to_tensor,
)
from magic_daemon.protocol import ActionType, NormalizedPoint
from magic_daemon.recorder import BufferFrame, map_event_to_action_type

ACTION_TO_INDEX: dict[ActionType, int] = {
    action: idx for idx, action in enumerate(DEFAULT_ACTION_ORDER)
}


@dataclass
class TrajectorySample:
    """Single training sample for MagicPolicyNet."""

    patch: Tensor
    full_screen: Tensor
    history: Tensor
    action_idx: int
    target_xy: Tensor


def crop_cursor_patch(
    full_img: Image.Image,
    cursor: NormalizedPoint,
    patch_size: tuple[int, int] = PATCH_SIZE,
) -> Image.Image:
    """Crop a local context patch centered near the normalized cursor coordinates."""
    rgb = full_img.convert("RGB") if full_img.mode != "RGB" else full_img
    width, height = rgb.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    win_w = min(width, max(patch_size[0], width // 4))
    win_h = min(height, max(patch_size[1], height // 4))
    cx = int(round(cursor.x * (width - 1)))
    cy = int(round(cursor.y * (height - 1)))

    left = max(0, min(cx - win_w // 2, width - win_w))
    top = max(0, min(cy - win_h // 2, height - win_h))
    cropped = rgb.crop((left, top, left + win_w, top + win_h))
    if cropped.size != patch_size:
        cropped = cropped.resize(patch_size, Image.Resampling.BILINEAR)
    return cropped


def encode_action_history(
    past_actions: Sequence[ActionType],
    history_dim: int = 16,
    action_to_idx: dict[ActionType, int] | None = None,
) -> Tensor:
    """Encode recent ActionType history into a fixed-length float32 tensor in [0, 1]."""
    mapping = action_to_idx if action_to_idx is not None else ACTION_TO_INDEX
    denom = max(1, len(mapping))
    vec = torch.zeros(history_dim, dtype=torch.float32)
    recent = list(past_actions)[-history_dim:]
    offset = history_dim - len(recent)
    for i, action in enumerate(recent):
        idx = mapping.get(action)
        if idx is not None:
            vec[offset + i] = float(idx + 1) / float(denom)
    return vec


def sample_from_buffer_frame(
    frame: BufferFrame,
    history_vec: Sequence[float] | Tensor | None = None,
    history_dim: int = 16,
    action_to_idx: dict[ActionType, int] | None = None,
    *,
    target_frame: BufferFrame | None = None,
    prev_cursor: NormalizedPoint | None = None,
) -> TrajectorySample | None:
    """Convert a BufferFrame (or `(frame, target_frame)` transition) into a TrajectorySample.

    When `target_frame` is provided, `frame`'s screenshot and `prev_cursor or frame.cursor`
    form the input observation while `target_frame`'s event and cursor provide the supervision
    target (preventing target-coordinate leakage into the input patch crop).
    """
    label_frame = target_frame if target_frame is not None else frame
    action_type = map_event_to_action_type(label_frame.event_type)
    if action_type is None:
        return None
    mapping = action_to_idx if action_to_idx is not None else ACTION_TO_INDEX
    action_idx = mapping.get(action_type)
    if action_idx is None:
        return None
    if not frame.image_bytes:
        return None

    try:
        with Image.open(io.BytesIO(frame.image_bytes)) as img:
            rgb_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None

    input_cursor = prev_cursor if prev_cursor is not None else frame.cursor
    patch_img = crop_cursor_patch(rgb_img, input_cursor, PATCH_SIZE)
    patch_tensor = pil_image_to_tensor(patch_img, PATCH_SIZE)
    full_tensor = pil_image_to_tensor(rgb_img, FULL_SCREEN_SIZE)

    if history_vec is None:
        hist_tensor = torch.zeros(history_dim, dtype=torch.float32)
    elif isinstance(history_vec, Tensor):
        hist_tensor = history_vec.to(dtype=torch.float32).flatten()
    else:
        hist_tensor = torch.tensor(list(history_vec), dtype=torch.float32)

    if hist_tensor.numel() != history_dim:
        raise ValueError(f"Expected history_dim={history_dim}, got {hist_tensor.numel()}")

    target_xy = torch.tensor(
        [
            max(0.0, min(1.0, float(label_frame.cursor.x))),
            max(0.0, min(1.0, float(label_frame.cursor.y))),
        ],
        dtype=torch.float32,
    )
    return TrajectorySample(
        patch=patch_tensor,
        full_screen=full_tensor,
        history=hist_tensor,
        action_idx=action_idx,
        target_xy=target_xy,
    )


class TrajectoryDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]):
    """PyTorch Dataset of trajectory samples for MagicPolicyNet training."""

    def __init__(self, samples: list[TrajectorySample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        sample = self.samples[idx]
        return (
            sample.patch.to(dtype=torch.float32),
            sample.full_screen.to(dtype=torch.float32),
            sample.history.to(dtype=torch.float32),
            torch.tensor(sample.action_idx, dtype=torch.long),
            sample.target_xy.to(dtype=torch.float32),
        )

    @classmethod
    def from_buffer_frames(
        cls,
        frames: Sequence[BufferFrame],
        history_dim: int = 16,
        action_to_idx: dict[ActionType, int] | None = None,
    ) -> TrajectoryDataset:
        """Build sequential `(frames[i] -> frames[i+1])` samples from BufferFrame records."""
        samples: list[TrajectorySample] = []
        past_actions: list[ActionType] = []
        for idx in range(len(frames) - 1):
            prev_frame = frames[idx]
            next_frame = frames[idx + 1]
            prev_action = map_event_to_action_type(prev_frame.event_type)
            if prev_action is not None:
                past_actions.append(prev_action)
            if prev_frame.monitor_id != next_frame.monitor_id:
                continue

            history_tensor = encode_action_history(
                past_actions,
                history_dim=history_dim,
                action_to_idx=action_to_idx,
            )
            sample = sample_from_buffer_frame(
                prev_frame,
                history_vec=history_tensor,
                history_dim=history_dim,
                action_to_idx=action_to_idx,
                target_frame=next_frame,
                prev_cursor=prev_frame.cursor,
            )
            if sample is not None:
                samples.append(sample)
        return cls(samples)
