"""Unit tests for the streaming dataset fetcher, demo generator, and smoke trainer."""

from __future__ import annotations

from collections import namedtuple
import json
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image
import pytest

from magic_daemon.models.public_datasets import iter_jsonl_samples
from scripts.fetch_dataset import (
    BYTES_PER_MB,
    DiskBudgetError,
    check_disk_budget,
    convert_row_to_manifest_entry,
    fetch_hf_dataset_rows,
    generate_demo_dataset,
    list_catalog,
    main,
    run_verify_train,
)

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def test_list_catalog_contains_core_datasets():
    output = list_catalog()
    for dataset_id in ("omniact", "agentnet", "groundcua", "mind2web"):
        assert dataset_id in output
    assert "Writer/omniact" in output
    assert "MIT" in output


def test_check_disk_budget_enforces_free_space_and_cap(tmp_path: Path):
    low_free = DiskUsage(total=10_000 * BYTES_PER_MB, used=9_500 * BYTES_PER_MB, free=500 * BYTES_PER_MB)
    with patch("scripts.fetch_dataset.shutil.disk_usage", return_value=low_free):
        with pytest.raises(DiskBudgetError, match="free disk"):
            check_disk_budget(tmp_path / "missing-sub", max_disk_mb=512, min_free_mb=1024)

    ample_free = DiskUsage(total=10_000 * BYTES_PER_MB, used=2_000 * BYTES_PER_MB, free=8_000 * BYTES_PER_MB)
    with patch("scripts.fetch_dataset.shutil.disk_usage", return_value=ample_free):
        check_disk_budget(tmp_path, bytes_written=100, planned_bytes=100, max_disk_mb=1, min_free_mb=1024)
        with pytest.raises(DiskBudgetError, match="max_disk_mb"):
            check_disk_budget(
                tmp_path,
                bytes_written=900_000,
                planned_bytes=300_000,
                max_disk_mb=1,
                min_free_mb=1024,
            )


def test_generate_demo_dataset_loads_with_iter_jsonl_samples(tmp_path: Path):
    out_dir = tmp_path / "demo"
    manifest = generate_demo_dataset(out_dir, max_samples=6, max_disk_mb=5, min_free_mb=0)
    assert manifest.is_file()

    lines = manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    first_row = json.loads(lines[0])
    assert {"image_path", "action_type", "target_xy", "bbox", "prev_xy", "history"} <= set(first_row)
    with Image.open(out_dir / first_row["image_path"]) as img:
        assert img.size == (160, 120)

    samples = list(iter_jsonl_samples(manifest, max_samples=10))
    assert len(samples) == 6
    assert samples[0].history.shape == (16,)
    assert 0.0 <= samples[0].target_xy[0].item() <= 1.0
    assert 0.0 <= samples[0].target_xy[1].item() <= 1.0


def test_convert_row_to_manifest_entry_normalizes_and_rejects_malformed():
    bbox_entry = convert_row_to_manifest_entry(
        {
            "image_path": "shots/a.png",
            "action": "left_click",
            "bbox": [100, 50, 300, 150],
            "width": 400,
            "height": 200,
            "prev_xy": [200, 100],
            "history": [0.1, 0.2],
        },
        source="omniact",
    )
    assert bbox_entry is not None
    assert bbox_entry["image_path"] == "shots/a.png"
    assert bbox_entry["action_type"] == "CLICK"
    assert bbox_entry["target_xy"] == [0.5, 0.5]
    assert bbox_entry["bbox"] == [100.0, 50.0, 300.0, 150.0]
    assert bbox_entry["prev_xy"] == [0.5, 0.5]
    assert len(bbox_entry["history"]) == 16
    assert bbox_entry["history"][-2:] == [0.1, 0.2]
    assert bbox_entry["source"] == "omniact"

    point_entry = convert_row_to_manifest_entry(
        {"point": [0.25, 0.75], "action_type": "TYPE"}
    )
    assert point_entry is not None
    assert point_entry["action_type"] == "TYPE"
    assert point_entry["target_xy"] == [0.25, 0.75]
    assert "bbox" not in point_entry

    # Malformed rows must be rejected.
    assert convert_row_to_manifest_entry({}) is None
    assert convert_row_to_manifest_entry({"bbox": [300, 50, 100, 150]}) is None  # inverted
    assert convert_row_to_manifest_entry({"bbox": [1, 2, 3]}) is None  # wrong length
    assert convert_row_to_manifest_entry({"point": [float("nan"), 0.5]}) is None
    assert convert_row_to_manifest_entry({"point": [0.5, 0.5], "action_type": "FLY"}) is None
    assert convert_row_to_manifest_entry({"point": [True, False]}) is None


def test_fetch_hf_dataset_rows_paginates_and_respects_limits(tmp_path: Path):
    pages = {
        0: {
            "rows": [
                {"row": {"image_path": "p0.png", "bbox": [10, 20, 30, 40], "width": 100, "height": 100}},
                {"row": {"image_path": "p1.png", "point": [0.4, 0.6], "action": "click"}},
            ]
        },
        2: {
            "rows": [
                {"row": {"image_path": "p2.png", "point": [0.8, 0.2], "action": "scroll"}},
                {"row": {"image_path": "p3.png", "point": [0.1, 0.9], "action": "type"}},
            ]
        },
    }
    seen_offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        seen_offsets.append(offset)
        return httpx.Response(200, json=pages.get(offset, {"rows": []}))

    ample_free = DiskUsage(total=20_000 * BYTES_PER_MB, used=2_000 * BYTES_PER_MB, free=18_000 * BYTES_PER_MB)
    out_dir = tmp_path / "hf_ok"
    with (
        patch("scripts.fetch_dataset.shutil.disk_usage", return_value=ample_free),
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        manifest_path, written = fetch_hf_dataset_rows(
            "omniact",
            out_dir,
            max_samples=3,
            page_size=2,
            max_disk_mb=5,
            min_free_mb=1024,
            client=client,
        )

    assert seen_offsets == [0, 2]
    assert written == 3
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [r["image_path"] for r in rows] == ["p0.png", "p1.png", "p2.png"]

    # Stops cleanly before exceeding max_disk_mb.
    tiny_out = tmp_path / "hf_cap"
    with (
        patch("scripts.fetch_dataset.shutil.disk_usage", return_value=ample_free),
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        cap_manifest, cap_written = fetch_hf_dataset_rows(
            "omniact",
            tiny_out,
            max_samples=10,
            page_size=2,
            max_disk_mb=0.0004,  # ~419 bytes: fits ~1-2 rows, stops before exceeding cap
            min_free_mb=1024,
            client=client,
        )
    assert cap_written < 3
    if cap_written > 0:
        assert cap_manifest.stat().st_size <= int(0.0004 * BYTES_PER_MB)

    # Refuses download and writes zero bytes when free disk is below min_free_mb.
    low_free = DiskUsage(total=20_000 * BYTES_PER_MB, used=19_800 * BYTES_PER_MB, free=200 * BYTES_PER_MB)
    blocked_out = tmp_path / "hf_blocked"
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"rows": []})

    with (
        patch("scripts.fetch_dataset.shutil.disk_usage", return_value=low_free),
        httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client,
    ):
        with pytest.raises(DiskBudgetError):
            fetch_hf_dataset_rows(
                "omniact",
                blocked_out,
                max_samples=5,
                min_free_mb=1024,
                client=client,
            )
    assert not called
    assert not blocked_out.exists()


def test_run_verify_train_and_cli_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out_dir = tmp_path / "cli_demo"
    ckpt_dir = tmp_path / "cli_ckpts"
    exit_code = main(
        [
            "--dataset",
            "demo",
            "--out-dir",
            str(out_dir),
            "--max-samples",
            "6",
            "--max-disk-mb",
            "4",
            "--verify-train",
            "--checkpoint-dir",
            str(ckpt_dir),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Generated demo dataset" in stdout

    ckpt_path = ckpt_dir / "policy_latest.pt"
    assert ckpt_path.is_file()
    assert ckpt_path.stat().st_size > 0

    direct = run_verify_train(out_dir / "manifest.jsonl", tmp_path / "direct_ckpts", max_samples=4)
    assert direct["epoch"] == 1
    assert direct["samples"] == 4
    assert Path(direct["checkpoint"]).is_file()


def test_cli_list_flag(capsys: pytest.CaptureFixture[str]):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "omniact" in out
    assert "groundcua" in out
