import json
from pathlib import Path
import pytest

from magic_daemon.exclusions import ExclusionRules, default_exclusion_rules, is_excluded
from magic_daemon.protocol import ActionType, NormalizedPoint
from magic_daemon.recorder import BufferFrame, RollingBufferRecorder


def test_excluded_app_or_title_blocks_recording(tmp_path: Path):
    rules = ExclusionRules(
        app_names=["1Password", "Bitwarden"],
        title_patterns=[r"(?i)incognito", r"(?i)private browsing", r"(?i)bank"],
    )
    assert is_excluded("1Password", "Vault", rules) is True
    assert is_excluded("Firefox", "My Bank - Private Browsing", rules) is True
    assert is_excluded("Firefox", "GitHub - Magic Pointer", rules) is False

    rec = RollingBufferRecorder(tmp_path / "buf", max_bytes=1024 * 1024, rules=rules)
    blocked = BufferFrame(
        100,
        "Bitwarden",
        "Login",
        "d0",
        NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
        b"secret",
        "key",
        {"k": "p"},
    )
    allowed = BufferFrame(
        200,
        "Code",
        "main.py",
        "d0",
        NormalizedPoint(x=0.2, y=0.3, monitor_id="d0"),
        b"img",
        "click",
        {},
    )
    assert rec.record(blocked) is False
    assert rec.record(allowed) is True
    assert len(rec.recent(10)) == 1
    assert rec.recent(10)[0].app_name == "Code"


def test_rolling_buffer_evicts_oldest_when_over_max_bytes(tmp_path: Path):
    rec = RollingBufferRecorder(tmp_path / "buf", max_bytes=200, rules=ExclusionRules([], []))
    for i in range(5):
        rec.record(
            BufferFrame(
                i,
                "App",
                "Win",
                "d0",
                NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"),
                b"x" * 80,
                "move",
                {},
            )
        )
    items = rec.recent(10)
    assert len(items) <= 2
    assert items[-1].timestamp_ms == 4
    assert [item.timestamp_ms for item in items] == [3, 4]

    frames_dir = tmp_path / "buf" / "frames"
    assert len(list(frames_dir.glob("*.bin"))) == 2
    assert len(list(frames_dir.glob("*.json"))) == 2


def test_default_exclusion_presets_cover_password_managers_private_browsing_and_banking():
    rules = default_exclusion_rules()
    assert is_excluded("1password.exe", "Unlock", rules) is True
    assert is_excluded("KeePassXC", "Database.kdbx", rules) is True
    assert is_excluded("Chrome", "New Tab - Incognito", rules) is True
    assert is_excluded("Safari", "Private Browsing", rules) is True
    assert is_excluded("Edge", "InPrivate", rules) is True
    assert is_excluded("Firefox", "Chase Online Banking", rules) is True
    assert is_excluded("Code", "bank_reconciliation.py", rules) is False


def test_excluded_frames_write_zero_bytes_to_disk(tmp_path: Path):
    buf_dir = tmp_path / "buf"
    rec = RollingBufferRecorder(buf_dir, max_bytes=4096)
    blocked = BufferFrame(
        100,
        "1Password",
        "Master Password",
        "d0",
        NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
        b"super-secret-screen",
        "key",
        {"text": "hunter2"},
    )
    assert rec.record(blocked) is False
    assert not buf_dir.exists()


def test_disk_backed_reload_and_rule_purge(tmp_path: Path):
    buf_dir = tmp_path / "buf"
    rec1 = RollingBufferRecorder(buf_dir, max_bytes=1024, rules=ExclusionRules([], []))
    rec1.record(
        BufferFrame(
            10,
            "Code",
            "app.py",
            "d0",
            NormalizedPoint(x=0.2, y=0.3, monitor_id="d0"),
            b"frame1",
            "click",
            {"button": "left"},
        )
    )
    rec1.record(
        BufferFrame(
            20,
            "Bitwarden",
            "Vault",
            "d0",
            NormalizedPoint(x=0.4, y=0.5, monitor_id="d0"),
            b"frame2",
            "key",
            {"k": "secret"},
        )
    )

    rec2 = RollingBufferRecorder(
        buf_dir, max_bytes=1024, rules=ExclusionRules(["Bitwarden"], [])
    )
    items = rec2.recent(10)
    assert len(items) == 1
    assert items[0].app_name == "Code"
    assert items[0].image_bytes == b"frame1"
    assert len(list((buf_dir / "frames").glob("*.bin"))) == 1


def test_export_demonstration_and_validation(tmp_path: Path):
    rec = RollingBufferRecorder(
        tmp_path / "buf", max_bytes=4096, rules=ExclusionRules(["1Password"], [])
    )
    rec.record(
        BufferFrame(
            100,
            "Code",
            "main.py",
            "d0",
            NormalizedPoint(x=0.25, y=0.75, monitor_id="d0"),
            b"img-0",
            "click",
            {"button": "left"},
        )
    )
    rec.record(
        BufferFrame(
            200,
            "1Password",
            "Vault",
            "d0",
            NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
            b"secret",
            "key",
            {},
        )
    )

    out_dir = tmp_path / "exports"
    export_dir = rec.export_demonstration("seg-001", out_dir)
    assert export_dir == out_dir / "seg-001"
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["segment_id"] == "seg-001"
    assert manifest["frame_count"] == 1
    frame_meta = manifest["frames"][0]
    assert frame_meta["action_type"] == ActionType.CLICK.value
    assert (export_dir / frame_meta["image_path"]).read_bytes() == b"img-0"

    with pytest.raises(ValueError):
        rec.export_demonstration("../escape", out_dir)
    with pytest.raises(ValueError):
        rec.export_demonstration("", out_dir)


def test_recorder_rejects_invalid_max_bytes_and_oversized_frames(tmp_path: Path):
    with pytest.raises(ValueError):
        RollingBufferRecorder(tmp_path / "bad", max_bytes=0, rules=ExclusionRules([], []))

    rec = RollingBufferRecorder(tmp_path / "buf", max_bytes=10, rules=ExclusionRules([], []))
    assert (
        rec.record(
            BufferFrame(
                1,
                "App",
                "Win",
                "d0",
                NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"),
                b"small",
                "move",
                {},
            )
        )
        is True
    )
    assert (
        rec.record(
            BufferFrame(
                2,
                "App",
                "Win",
                "d0",
                NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"),
                b"way-too-large-frame",
                "move",
                {},
            )
        )
        is False
    )
    assert len(rec.recent(10)) == 1
    assert rec.recent(0) == []


def test_non_serializable_payload_does_not_evict_or_orphan_bin_files(tmp_path: Path):
    buf_dir = tmp_path / "buf"
    rec = RollingBufferRecorder(buf_dir, max_bytes=100, rules=ExclusionRules([], []))
    assert (
        rec.record(
            BufferFrame(
                1,
                "App",
                "Win",
                "d0",
                NormalizedPoint(x=0.1, y=0.1, monitor_id="d0"),
                b"a" * 80,
                "click",
                {"ok": True},
            )
        )
        is True
    )

    with pytest.raises(TypeError):
        rec.record(
            BufferFrame(
                2,
                "App",
                "Win",
                "d0",
                NormalizedPoint(x=0.2, y=0.2, monitor_id="d0"),
                b"b" * 80,
                "click",
                {"bad": object()},
            )
        )

    items = rec.recent(10)
    assert len(items) == 1
    assert items[0].timestamp_ms == 1
    frames_dir = buf_dir / "frames"
    assert len(list(frames_dir.glob("*.bin"))) == 1
    assert len(list(frames_dir.glob("*.json"))) == 1


def test_load_existing_blocks_path_traversal_outside_frames_dir(tmp_path: Path):
    buf_dir = tmp_path / "buf"
    frames_dir = buf_dir / "frames"
    frames_dir.mkdir(parents=True)

    outside_secret = tmp_path / "outside.bin"
    outside_secret.write_bytes(b"do-not-read-or-delete")

    # Crafted metadata referencing parent directory traversal
    malicious_meta = {
        "seq": 0,
        "timestamp_ms": 1,
        "app_name": "1Password",
        "window_title": "Vault",
        "monitor_id": "d0",
        "cursor": {"x": 0.5, "y": 0.5, "monitor_id": "d0"},
        "event_type": "click",
        "event_payload": {},
        "image_file": "../../outside.bin",
        "image_bytes_len": 21,
    }
    (frames_dir / "000000000000_1.json").write_text(json.dumps(malicious_meta), encoding="utf-8")

    rec = RollingBufferRecorder(buf_dir, max_bytes=4096, rules=ExclusionRules(["1Password"], []))
    assert rec.recent(10) == []
    assert outside_secret.exists()
    assert outside_secret.read_bytes() == b"do-not-read-or-delete"
