"""From-scratch PyTorch Hybrid Grounder and Next-Action Predictor."""

from __future__ import annotations

import logging
from pathlib import Path
import pickle
import zipfile

from PIL import Image
import torch
from torch import Tensor, nn

from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction

logger = logging.getLogger(__name__)

PATCH_SIZE: tuple[int, int] = (96, 96)
FULL_SCREEN_SIZE: tuple[int, int] = (128, 128)
DEFAULT_ACTION_ORDER: tuple[ActionType, ...] = tuple(ActionType)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve torch.device supporting CUDA, Apple Silicon MPS, and CPU fallback."""
    normalized = (device or "auto").strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def pil_image_to_tensor(img: Image.Image, size: tuple[int, int]) -> Tensor:
    """Convert a PIL Image to a normalized [3, H, W] float32 tensor without NumPy."""
    target_w, target_h = size
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    if rgb.size != (target_w, target_h):
        rgb = rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)
    raw_bytes = bytearray(rgb.tobytes())
    tensor = torch.frombuffer(raw_bytes, dtype=torch.uint8)
    return tensor.reshape(target_h, target_w, 3).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)


class _ConvEncoder(nn.Module):
    """Lightweight from-scratch convolutional vision encoder."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.stem(x)


class MagicPolicyNet(nn.Module):
    """Dual-stream CNN + history fusion network predicting action, (x, y), and confidence."""

    def __init__(
        self,
        num_actions: int = len(DEFAULT_ACTION_ORDER),
        history_dim: int = 16,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        if history_dim <= 0:
            raise ValueError("history_dim must be positive")

        self.num_actions = num_actions
        self.history_dim = history_dim
        self.embed_dim = embed_dim

        self.patch_encoder = _ConvEncoder(in_channels=3, embed_dim=embed_dim)
        self.full_encoder = _ConvEncoder(in_channels=3, embed_dim=embed_dim)
        self.history_encoder = nn.Sequential(
            nn.Linear(history_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        fusion_dim = embed_dim * 2 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 128),
            nn.GELU(),
        )

        self.action_head = nn.Linear(128, num_actions)
        self.coord_head = nn.Linear(128, 2)
        self.confidence_head = nn.Linear(128, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize all weights from scratch (zero pretrained weights)."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        patch: Tensor,
        full_screen: Tensor,
        history: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        patch_feat = self.patch_encoder(patch)
        full_feat = self.full_encoder(full_screen)
        hist_feat = self.history_encoder(history)

        fused = self.fusion(torch.cat([patch_feat, full_feat, hist_feat], dim=-1))
        action_logits = self.action_head(fused)
        xy_pred = torch.sigmoid(self.coord_head(fused))
        confidence = torch.sigmoid(self.confidence_head(fused))
        return action_logits, xy_pred, confidence


class PolicyInferenceEngine:
    """Local PyTorch policy inference wrapper with confidence-gated BYOK fallback."""

    def __init__(
        self,
        checkpoint_dir: Path,
        device: str = "cpu",
        confidence_threshold: float = 0.65,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = resolve_device(device)
        self.confidence_threshold = float(confidence_threshold)
        self.model: MagicPolicyNet | None = None
        self.action_order: tuple[ActionType, ...] = DEFAULT_ACTION_ORDER
        self.checkpoint_path: Path | None = None
        self.reload()

    def _find_latest_checkpoint(self) -> Path | None:
        if not self.checkpoint_dir.exists():
            return None
        preferred = self.checkpoint_dir / "policy_latest.pt"
        if preferred.is_file():
            return preferred
        candidates = [p for p in self.checkpoint_dir.glob("*.pt") if p.is_file()]
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime_ns)

    def reload(self) -> bool:
        """Load or hot-reload the latest checkpoint from checkpoint_dir."""
        ckpt_path = self._find_latest_checkpoint()
        if ckpt_path is None:
            self.model = None
            self.checkpoint_path = None
            return False

        try:
            payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            num_actions = int(payload["num_actions"])
            history_dim = int(payload["history_dim"])
            embed_dim = int(payload.get("embed_dim", 128))

            model = MagicPolicyNet(
                num_actions=num_actions,
                history_dim=history_dim,
                embed_dim=embed_dim,
            )
            model.load_state_dict(payload["state_dict"])
            model.to(self.device)
            model.eval()

            action_names = payload.get("action_names")
            if isinstance(action_names, list) and len(action_names) == num_actions:
                action_order = tuple(ActionType(name) for name in action_names)
            else:
                action_order = DEFAULT_ACTION_ORDER[:num_actions]
        except (
            OSError,
            EOFError,
            RuntimeError,
            KeyError,
            ValueError,
            TypeError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
        ) as exc:
            logger.warning("Failed to load policy checkpoint %s: %s", ckpt_path, exc)
            self.model = None
            self.checkpoint_path = None
            return False

        self.action_order = action_order
        self.model = model
        self.checkpoint_path = ckpt_path
        return True

    @torch.no_grad()
    def predict(
        self,
        patch_img: Image.Image | None,
        full_img: Image.Image | None,
        history_vec: list[float],
        monitor_id: str,
    ) -> ProposedAction | None:
        """Predict next action and normalized coordinates, or None for BYOK fallback."""
        if self.model is None or patch_img is None or full_img is None:
            return None
        if len(history_vec) != self.model.history_dim:
            raise ValueError(
                f"Expected history_vec of length {self.model.history_dim}, got {len(history_vec)}"
            )

        patch_tensor = pil_image_to_tensor(patch_img, PATCH_SIZE).unsqueeze(0).to(self.device)
        full_tensor = pil_image_to_tensor(full_img, FULL_SCREEN_SIZE).unsqueeze(0).to(self.device)
        hist_tensor = torch.tensor(history_vec, dtype=torch.float32, device=self.device).unsqueeze(0)

        logits, xy_pred, conf_pred = self.model(patch_tensor, full_tensor, hist_tensor)
        confidence = float(conf_pred[0, 0].clamp(0.0, 1.0).item())
        if confidence < self.confidence_threshold:
            return None

        action_idx = int(torch.argmax(logits[0]).item())
        action_type = self.action_order[action_idx]
        x = float(xy_pred[0, 0].clamp(0.0, 1.0).item())
        y = float(xy_pred[0, 1].clamp(0.0, 1.0).item())

        risk_level = "risky" if action_type in {ActionType.TYPE, ActionType.HOTKEY} else "safe"
        return ProposedAction(
            action_type=action_type,
            target=NormalizedPoint(x=x, y=y, monitor_id=monitor_id),
            confidence=confidence,
            risk_level=risk_level,
            reason=f"Local MagicPolicyNet predicted {action_type.value} (confidence={confidence:.2f})",
        )
