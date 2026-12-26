"""Local PyTorch training loop with combined loss and atomic checkpoint saving."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from magic_daemon.models.dataset import TrajectoryDataset
from magic_daemon.models.magic_policy import (
    DEFAULT_ACTION_ORDER,
    MagicPolicyNet,
    resolve_device,
)


class Trainer:
    """Trainer for MagicPolicyNet using cross-entropy + L1 coordinate + confidence loss."""

    def __init__(
        self,
        model: MagicPolicyNet,
        checkpoint_dir: Path,
        device: str = "cpu",
        lr: float = 1e-3,
        coord_loss_weight: float = 2.0,
        conf_loss_weight: float = 0.5,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.coord_loss_weight = float(coord_loss_weight)
        self.conf_loss_weight = float(conf_loss_weight)
        self.epoch = 0
        self.last_metrics: dict[str, float] = {}

    def train_epoch(self, dataset: TrajectoryDataset, batch_size: int = 8) -> dict[str, float]:
        """Run one training epoch over dataset and return loss and accuracy metrics."""
        if len(dataset) == 0:
            raise ValueError("Cannot train on an empty TrajectoryDataset")

        loader = DataLoader(dataset, batch_size=max(1, batch_size), shuffle=True)
        self.model.train()

        total_loss = 0.0
        total_action_loss = 0.0
        total_coord_loss = 0.0
        total_conf_loss = 0.0
        total_correct = 0
        total_samples = 0

        for patch, full_screen, history, action_idx, target_xy in loader:
            patch = patch.to(self.device)
            full_screen = full_screen.to(self.device)
            history = history.to(self.device)
            action_idx = action_idx.to(self.device)
            target_xy = target_xy.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits, xy_pred, conf_pred = self.model(patch, full_screen, history)

            action_loss = F.cross_entropy(logits, action_idx)
            coord_loss = F.l1_loss(xy_pred, target_xy)
            correct_mask = (logits.argmax(dim=-1) == action_idx).to(dtype=torch.float32).unsqueeze(-1)
            conf_loss = F.binary_cross_entropy(
                conf_pred.clamp(1e-6, 1.0 - 1e-6),
                correct_mask,
            )

            loss = (
                action_loss
                + self.coord_loss_weight * coord_loss
                + self.conf_loss_weight * conf_loss
            )
            loss.backward()
            self.optimizer.step()

            n = patch.size(0)
            total_loss += float(loss.item()) * n
            total_action_loss += float(action_loss.item()) * n
            total_coord_loss += float(coord_loss.item()) * n
            total_conf_loss += float(conf_loss.item()) * n
            total_correct += int((logits.argmax(dim=-1) == action_idx).sum().item())
            total_samples += n

        self.epoch += 1
        metrics = {
            "loss": total_loss / total_samples,
            "action_loss": total_action_loss / total_samples,
            "coord_loss": total_coord_loss / total_samples,
            "conf_loss": total_conf_loss / total_samples,
            "action_accuracy": total_correct / total_samples,
        }
        self.last_metrics = metrics
        return metrics

    def save_checkpoint(self, filename: str = "policy_latest.pt") -> Path:
        """Atomically save model weights and metadata to checkpoint_dir."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.checkpoint_dir / filename
        tmp_path = self.checkpoint_dir / f".{filename}.{os.getpid()}.tmp"

        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        action_names = [
            action.value for action in DEFAULT_ACTION_ORDER[: self.model.num_actions]
        ]
        payload = {
            "state_dict": cpu_state,
            "num_actions": self.model.num_actions,
            "history_dim": self.model.history_dim,
            "embed_dim": self.model.embed_dim,
            "action_names": action_names,
            "epoch": self.epoch,
            "metrics": dict(self.last_metrics),
        }

        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return target_path
