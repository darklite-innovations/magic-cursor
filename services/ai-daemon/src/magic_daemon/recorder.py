"""Bounded rolling-buffer recorder and demonstration exporter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import threading
from typing import Any

from magic_daemon.exclusions import ExclusionRules, default_exclusion_rules, is_excluded
from magic_daemon.protocol import ActionType, NormalizedPoint

_SEGMENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_EVENT_TO_ACTION_TYPE: dict[str, ActionType] = {
    "move": ActionType.MOVE,
    "click": ActionType.CLICK,
    "double_click": ActionType.DOUBLE_CLICK,
    "right_click": ActionType.RIGHT_CLICK,
    "drag": ActionType.DRAG,
    "scroll": ActionType.SCROLL,
    "type": ActionType.TYPE,
    "key": ActionType.TYPE,
    "hotkey": ActionType.HOTKEY,
    "answer": ActionType.ANSWER,
    "done": ActionType.DONE,
}


@dataclass
class BufferFrame:
    """Single captured frame and input event stored in the rolling buffer."""

    timestamp_ms: int
    app_name: str
    window_title: str
    monitor_id: str
    cursor: NormalizedPoint
    image_bytes: bytes
    event_type: str
    event_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StoredEntry:
    seq: int
    frame: BufferFrame
    size_bytes: int
    img_path: Path
    meta_path: Path


def map_event_to_action_type(event_type: str) -> ActionType | None:
    """Map a recorder event_type string to a protocol ActionType when recognized."""
    return _EVENT_TO_ACTION_TYPE.get((event_type or "").strip().lower())


def _frame_accounting_bytes(image_bytes: bytes) -> int:
    """Return byte cost tracked against max_bytes (minimum 1 byte so empty frames still evict)."""
    return max(1, len(image_bytes))


class RollingBufferRecorder:
    """In-memory + disk-backed FIFO ring buffer with privacy exclusion enforcement."""

    def __init__(
        self,
        storage_dir: Path,
        max_bytes: int,
        rules: ExclusionRules | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.storage_dir = Path(storage_dir)
        self.frames_dir = self.storage_dir / "frames"
        self.max_bytes = max_bytes
        self.rules = rules if rules is not None else default_exclusion_rules()
        self._lock = threading.RLock()
        self._entries: deque[_StoredEntry] = deque()
        self._total_bytes = 0
        self._next_seq = 0

        self._load_existing()

    def _load_existing(self) -> None:
        """Reload persisted frames from storage_dir while enforcing exclusions and max_bytes."""
        if not self.frames_dir.exists():
            return
        frames_root = self.frames_dir.resolve()
        for meta_path in sorted(self.frames_dir.glob("*.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                image_file = str(raw["image_file"])
                if not image_file or Path(image_file).name != image_file:
                    continue
                img_path = (self.frames_dir / image_file).resolve()
                if not img_path.is_relative_to(frames_root):
                    continue
                if not img_path.exists():
                    meta_path.unlink(missing_ok=True)
                    continue
                image_bytes = img_path.read_bytes()
                frame = BufferFrame(
                    timestamp_ms=int(raw["timestamp_ms"]),
                    app_name=str(raw["app_name"]),
                    window_title=str(raw["window_title"]),
                    monitor_id=str(raw["monitor_id"]),
                    cursor=NormalizedPoint.model_validate(raw["cursor"]),
                    image_bytes=image_bytes,
                    event_type=str(raw["event_type"]),
                    event_payload=dict(raw.get("event_payload") or {}),
                )
                seq = int(raw.get("seq", self._next_seq))
            except (OSError, ValueError, KeyError, TypeError):
                continue

            if is_excluded(frame.app_name, frame.window_title, self.rules):
                img_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                continue

            size_bytes = _frame_accounting_bytes(frame.image_bytes)
            if size_bytes > self.max_bytes:
                img_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                continue

            self._evict_until_fits(size_bytes)
            self._entries.append(
                _StoredEntry(
                    seq=seq,
                    frame=frame,
                    size_bytes=size_bytes,
                    img_path=img_path,
                    meta_path=meta_path,
                )
            )
            self._total_bytes += size_bytes
            self._next_seq = max(self._next_seq, seq + 1)

    def _evict_oldest(self) -> None:
        evicted = self._entries.popleft()
        self._total_bytes -= evicted.size_bytes
        evicted.img_path.unlink(missing_ok=True)
        evicted.meta_path.unlink(missing_ok=True)

    def _evict_until_fits(self, incoming_bytes: int) -> None:
        while self._entries and (self._total_bytes + incoming_bytes > self.max_bytes):
            self._evict_oldest()

    def record(self, frame: BufferFrame) -> bool:
        """Record a frame if not excluded and within max_bytes; returns True when stored."""
        if is_excluded(frame.app_name, frame.window_title, self.rules):
            return False

        size_bytes = _frame_accounting_bytes(frame.image_bytes)
        if size_bytes > self.max_bytes:
            return False

        with self._lock:
            seq = self._next_seq
            stem = f"{seq:012d}_{frame.timestamp_ms}"
            img_path = self.frames_dir / f"{stem}.bin"
            meta_path = self.frames_dir / f"{stem}.json"

            metadata = {
                "seq": seq,
                "timestamp_ms": frame.timestamp_ms,
                "app_name": frame.app_name,
                "window_title": frame.window_title,
                "monitor_id": frame.monitor_id,
                "cursor": frame.cursor.model_dump(),
                "event_type": frame.event_type,
                "event_payload": frame.event_payload,
                "image_file": img_path.name,
                "image_bytes_len": len(frame.image_bytes),
            }
            metadata_text = json.dumps(metadata)

            self._evict_until_fits(size_bytes)
            self.frames_dir.mkdir(parents=True, exist_ok=True)

            try:
                img_path.write_bytes(frame.image_bytes)
                meta_path.write_text(metadata_text, encoding="utf-8")
            except Exception:
                img_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                raise

            self._entries.append(
                _StoredEntry(
                    seq=seq,
                    frame=frame,
                    size_bytes=size_bytes,
                    img_path=img_path,
                    meta_path=meta_path,
                )
            )
            self._total_bytes += size_bytes
            self._next_seq = seq + 1
            return True

    def recent(self, limit: int) -> list[BufferFrame]:
        """Return up to `limit` most recent frames in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            if not self._entries:
                return []
            return [entry.frame for entry in list(self._entries)[-limit:]]

    def export_demonstration(self, segment_id: str, out_dir: Path) -> Path:
        """Export buffered non-excluded frames as a demonstration bundle directory."""
        if (
            not segment_id
            or segment_id in {".", ".."}
            or not _SEGMENT_ID_RE.fullmatch(segment_id)
        ):
            raise ValueError(f"Invalid segment_id: {segment_id!r}")

        with self._lock:
            snapshot = [
                entry.frame
                for entry in self._entries
                if not is_excluded(entry.frame.app_name, entry.frame.window_title, self.rules)
            ]

        export_dir = Path(out_dir) / segment_id
        export_frames_dir = export_dir / "frames"
        export_frames_dir.mkdir(parents=True, exist_ok=True)
        for stale_file in export_frames_dir.iterdir():
            if stale_file.is_file():
                stale_file.unlink()

        manifest_frames: list[dict[str, Any]] = []
        for idx, frame in enumerate(snapshot):
            img_name = f"{idx:06d}_{frame.timestamp_ms}.bin"
            (export_frames_dir / img_name).write_bytes(frame.image_bytes)
            action_type = map_event_to_action_type(frame.event_type)
            manifest_frames.append(
                {
                    "index": idx,
                    "timestamp_ms": frame.timestamp_ms,
                    "app_name": frame.app_name,
                    "window_title": frame.window_title,
                    "monitor_id": frame.monitor_id,
                    "cursor": frame.cursor.model_dump(),
                    "event_type": frame.event_type,
                    "action_type": action_type.value if action_type else None,
                    "event_payload": frame.event_payload,
                    "image_path": f"frames/{img_name}",
                    "image_bytes_len": len(frame.image_bytes),
                }
            )

        manifest = {
            "segment_id": segment_id,
            "frame_count": len(manifest_frames),
            "frames": manifest_frames,
        }
        (export_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return export_dir
