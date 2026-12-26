import io
import logging
from pathlib import Path

from PIL import Image
import pytest
import torch

from magic_daemon.models.dataset import (
    TrajectoryDataset,
    TrajectorySample,
    sample_from_buffer_frame,
)
from magic_daemon.models.magic_policy import (
    MagicPolicyNet,
    PolicyInferenceEngine,
    pil_image_to_tensor,
    resolve_device,
)
from magic_daemon.models.trainer import Trainer
from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction
from magic_daemon.recorder import BufferFrame


def test_policy_net_outputs_normalized_coords_and_confidence():
    net = MagicPolicyNet(num_actions=8, history_dim=16)
    patch = torch.rand(2, 3, 96, 96)
    full = torch.rand(2, 3, 128, 128)
    hist = torch.rand(2, 16)
    logits, xy, conf = net(patch, full, hist)
    assert logits.shape == (2, 8)
    assert xy.shape == (2, 2) and torch.all((xy >= 0.0) & (xy <= 1.0))
    assert conf.shape == (2, 1) and torch.all((conf >= 0.0) & (conf <= 1.0))


def test_inference_engine_returns_none_without_checkpoint(tmp_path: Path):
    engine = PolicyInferenceEngine(tmp_path / "ckpts", device="cpu", confidence_threshold=0.65)
    img = Image.new("RGB", (128, 128))
    assert engine.predict(img, img, [0.0] * 16, "display-0") is None


def test_trainer_runs_epoch_and_saves_checkpoint(tmp_path: Path):
    net = MagicPolicyNet(num_actions=8, history_dim=16)
    samples = [
        TrajectorySample(
            patch=torch.rand(3, 96, 96),
            full_screen=torch.rand(3, 128, 128),
            history=torch.zeros(16),
            action_idx=1,
            target_xy=torch.tensor([0.5, 0.5]),
        )
        for _ in range(4)
    ]
    trainer = Trainer(net, tmp_path / "ckpts", device="cpu")
    metrics = trainer.train_epoch(TrajectoryDataset(samples), batch_size=2)
    assert "loss" in metrics and metrics["loss"] >= 0.0
    ckpt = trainer.save_checkpoint()
    assert ckpt.exists()


def test_inference_engine_loads_checkpoint_and_enforces_threshold(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts"
    net = MagicPolicyNet(num_actions=len(ActionType), history_dim=16)
    samples = [
        TrajectorySample(
            patch=torch.full((3, 96, 96), 0.25),
            full_screen=torch.full((3, 128, 128), 0.5),
            history=torch.zeros(16),
            action_idx=1,
            target_xy=torch.tensor([0.4, 0.6]),
        )
        for _ in range(4)
    ]
    trainer = Trainer(net, ckpt_dir, device="cpu")
    trainer.train_epoch(TrajectoryDataset(samples), batch_size=2)
    trainer.save_checkpoint()

    patch_img = Image.new("RGBA", (200, 150), (64, 64, 64, 255))
    full_img = Image.new("RGB", (640, 480), (128, 128, 128))

    permissive_engine = PolicyInferenceEngine(ckpt_dir, device="cpu", confidence_threshold=0.0)
    action = permissive_engine.predict(patch_img, full_img, [0.0] * 16, "display-1")
    assert isinstance(action, ProposedAction)
    assert action.target is not None
    assert action.target.monitor_id == "display-1"
    assert 0.0 <= action.target.x <= 1.0
    assert 0.0 <= action.target.y <= 1.0
    assert 0.0 <= action.confidence <= 1.0

    strict_engine = PolicyInferenceEngine(ckpt_dir, device="cpu", confidence_threshold=1.0)
    assert strict_engine.predict(patch_img, full_img, [0.0] * 16, "display-1") is None
    assert permissive_engine.predict(None, full_img, [0.0] * 16, "display-1") is None


def _make_quadrant_png(width: int = 400, height: int = 400) -> bytes:
    """Create a PNG with red top-left and blue bottom-right quadrants."""
    img = Image.new("RGB", (width, height), (0, 255, 0))
    img.paste((255, 0, 0), (0, 0, width // 2, height // 2))
    img.paste((0, 0, 255), (width // 2, height // 2, width, height))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_dataset_builds_sequential_transitions_without_target_leakage():
    png_bytes = _make_quadrant_png()
    blue_buf = io.BytesIO()
    Image.new("RGB", (400, 400), (0, 0, 255)).save(blue_buf, format="PNG")
    blue_png = blue_buf.getvalue()

    frames = [
        BufferFrame(
            timestamp_ms=1000,
            app_name="Editor",
            window_title="main.py",
            monitor_id="display-0",
            cursor=NormalizedPoint(x=0.1, y=0.1, monitor_id="display-0"),
            image_bytes=png_bytes,
            event_type="move",
        ),
        BufferFrame(
            timestamp_ms=1050,
            app_name="Editor",
            window_title="main.py",
            monitor_id="display-0",
            cursor=NormalizedPoint(x=0.9, y=0.9, monitor_id="display-0"),
            image_bytes=blue_png,
            event_type="click",
        ),
        BufferFrame(
            timestamp_ms=1100,
            app_name="Editor",
            window_title="main.py",
            monitor_id="display-0",
            cursor=NormalizedPoint(x=0.5, y=0.5, monitor_id="display-0"),
            image_bytes=png_bytes,
            event_type="unknown_noise",
        ),
        BufferFrame(
            timestamp_ms=1150,
            app_name="Editor",
            window_title="main.py",
            monitor_id="display-0",
            cursor=NormalizedPoint(x=0.8, y=0.2, monitor_id="display-0"),
            image_bytes=png_bytes,
            event_type="scroll",
        ),
    ]

    dataset = TrajectoryDataset.from_buffer_frames(frames, history_dim=16)
    # Transitions: (0 -> 1: click), (1 -> 2: skipped unknown_noise), (2 -> 3: scroll)
    assert len(dataset) == 2

    patch0, full0, hist0, act0, xy0 = dataset[0]
    patch1, _, hist1, act1, xy1 = dataset[1]
    assert patch0.shape == (3, 96, 96)
    assert full0.shape == (3, 128, 128)
    assert hist0.shape == (16,)
    assert hist0[-1] > 0.0  # move recorded from frames[0]
    assert hist1[-1] > 0.0  # click recorded from frames[1]

    # Patch for transition (0 -> 1) MUST come from frames[0] around (0.1, 0.1) (red), NOT (0.9, 0.9) (blue)
    assert patch0[0].mean() > 0.9 and patch0[2].mean() < 0.1
    assert int(act0.item()) == list(ActionType).index(ActionType.CLICK)
    assert torch.allclose(xy0, torch.tensor([0.9, 0.9]))

    # Patch for transition (2 -> 3) comes from frames[2] around (0.5, 0.5), predicting frames[3]
    assert int(act1.item()) == list(ActionType).index(ActionType.SCROLL)
    assert torch.allclose(xy1, torch.tensor([0.8, 0.2]))

    # Single-frame explicit prev_cursor crops at prev_cursor while supervising on frame.cursor
    single = sample_from_buffer_frame(
        BufferFrame(
            timestamp_ms=1200,
            app_name="Editor",
            window_title="main.py",
            monitor_id="display-0",
            cursor=NormalizedPoint(x=0.9, y=0.9, monitor_id="display-0"),
            image_bytes=png_bytes,
            event_type="click",
        ),
        prev_cursor=NormalizedPoint(x=0.1, y=0.1, monitor_id="display-0"),
    )
    assert single is not None
    assert single.patch[0].mean() > 0.9 and single.patch[2].mean() < 0.1
    assert torch.allclose(single.target_xy, torch.tensor([0.9, 0.9]))

    tensor = pil_image_to_tensor(Image.new("L", (64, 32), 255), (96, 96))
    assert tensor.shape == (3, 96, 96)
    assert torch.allclose(tensor, torch.ones_like(tensor))


def test_inference_engine_recovers_from_corrupted_or_incompatible_checkpoint(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True)
    bad_ckpt = ckpt_dir / "policy_latest.pt"
    bad_ckpt.write_bytes(b"not a valid pytorch checkpoint")

    img = Image.new("RGB", (128, 128))
    with caplog.at_level(logging.WARNING):
        engine = PolicyInferenceEngine(ckpt_dir, device="cpu", confidence_threshold=0.0)
    assert engine.model is None
    assert engine.checkpoint_path is None
    assert engine.predict(img, img, [0.0] * 16, "display-0") is None
    assert any("Failed to load policy checkpoint" in rec.message for rec in caplog.records)

    # Incompatible payload (missing required keys / mismatched state_dict)
    torch.save({"unexpected": 123}, bad_ckpt)
    assert engine.reload() is False
    assert engine.model is None
    assert engine.predict(img, img, [0.0] * 16, "display-0") is None


def test_trainer_rejects_empty_dataset_and_resolve_device(tmp_path: Path):
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    net = MagicPolicyNet(num_actions=8, history_dim=16)
    trainer = Trainer(net, tmp_path / "ckpts", device="cpu")
    with pytest.raises(ValueError):
        trainer.train_epoch(TrajectoryDataset([]))


def test_dataset_skips_cross_monitor_transitions():
    png_bytes = _make_quadrant_png()
    frames = [
        BufferFrame(
            timestamp_ms=100,
            app_name="Editor",
            window_title="a.py",
            monitor_id="d0",
            cursor=NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"),
            image_bytes=png_bytes,
            event_type="move",
        ),
        BufferFrame(
            timestamp_ms=150,
            app_name="Browser",
            window_title="docs",
            monitor_id="d1",
            cursor=NormalizedPoint(x=0.8, y=0.8, monitor_id="d1"),
            image_bytes=png_bytes,
            event_type="click",
        ),
        BufferFrame(
            timestamp_ms=200,
            app_name="Browser",
            window_title="docs",
            monitor_id="d1",
            cursor=NormalizedPoint(x=0.6, y=0.4, monitor_id="d1"),
            image_bytes=png_bytes,
            event_type="scroll",
        ),
    ]
    dataset = TrajectoryDataset.from_buffer_frames(frames, history_dim=16)
    # Cross-monitor pair (0 -> 1) is skipped; same-monitor pair (1 -> 2) is kept.
    assert len(dataset) == 1
    _, _, _, act, xy = dataset[0]
    assert int(act.item()) == list(ActionType).index(ActionType.SCROLL)
    assert torch.allclose(xy, torch.tensor([0.6, 0.4]))
