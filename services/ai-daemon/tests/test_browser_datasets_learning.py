"""Tests for expanded safety rules, browser automation, public datasets, and continuous learning."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from magic_daemon.browser_agent import (
    BrowserAction,
    BrowserActionType,
    BrowserAutomationEngine,
    classify_browser_action,
    validate_browser_url,
)
from magic_daemon.exclusions import ExclusionRules
from magic_daemon.models.magic_policy import PolicyInferenceEngine
from magic_daemon.models.public_datasets import (
    bbox_to_normalized_center,
    iter_jsonl_samples,
    list_public_datasets,
)
from magic_daemon.protocol import ActionType, NormalizedPoint, ProposedAction
from magic_daemon.recorder import RollingBufferRecorder
from magic_daemon.safety import classify_action_risk
from magic_daemon.server import create_app


def test_safety_catches_paying_booking_shell_and_deleting():
    cases = [
        ("Click Checkout button", "browser", "Shop"),
        ("Confirm Booking for hotel", "browser", "Travel"),
        ("Make Offer $500", "browser", "Marketplace"),
        ("Drop Table users", "browser", "DB Admin"),
        ("Erase all local drafts", "Notes", "Inbox"),
        ("Run dd if=/dev/zero of=/dev/sda", "bash", "shell"),
    ]
    for reason, app, title in cases:
        act = ProposedAction(
            action_type=ActionType.CLICK,
            target=NormalizedPoint(x=0.5, y=0.5, monitor_id="d0"),
            confidence=0.9,
            risk_level="safe",
            reason=reason,
        )
        assert classify_action_risk(act, app, title) == "risky", f"Expected risky for: {reason}"


def test_browser_url_validation_and_risk_gating():
    assert validate_browser_url("https://example.com/search?q=hi") == "https://example.com/search?q=hi"
    with pytest.raises(ValueError):
        validate_browser_url("javascript:alert(1)")
    with pytest.raises(ValueError):
        validate_browser_url("file:///etc/passwd")

    submit = BrowserAction(action_type=BrowserActionType.SUBMIT_FORM, selector="#pay", reason="Submit form")
    exe_dl = BrowserAction(
        action_type=BrowserActionType.DOWNLOAD,
        url="https://example.com/installer.exe",
        selector="#dl",
        reason="Download app",
    )
    pdf_dl = BrowserAction(
        action_type=BrowserActionType.DOWNLOAD,
        url="https://example.com/report.pdf",
        selector="#dl",
        reason="Download report",
    )
    assert classify_browser_action(submit) == "risky"
    assert classify_browser_action(exe_dl) == "risky"
    assert classify_browser_action(pdf_dl) == "safe"


@pytest.mark.asyncio
async def test_browser_engine_pauses_for_confirmation_on_risky_action():
    engine = BrowserAutomationEngine()
    res = await engine.execute_action(
        BrowserAction(
            action_type=BrowserActionType.CLICK_SELECTOR,
            selector="#checkout",
            reason="Checkout cart",
        ),
        approved=False,
    )
    assert res["status"] == "confirmation_required"
    assert res["risk_level"] == "risky"


def test_public_dataset_catalog_and_streaming_jsonl(tmp_path: Path):
    commercial = list_public_datasets(commercial_only=True)
    repos = {d.hf_repo for d in commercial}
    assert "Writer/omniact" in repos
    assert "xlangai/AgentNet" in repos
    assert "ServiceNow/GroundCUA" in repos
    assert "McGill-NLP/WebLINX" not in repos

    assert bbox_to_normalized_center((100, 50, 300, 150), 400, 200) == (0.5, 0.5)

    img_path = tmp_path / "shot.png"
    Image.new("RGB", (200, 100), color=(10, 20, 30)).save(img_path)
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"image_path": "shot.png", "action_type": "CLICK", "bbox": [50, 25, 150, 75]}) + "\n",
        encoding="utf-8",
    )
    samples = list(iter_jsonl_samples(manifest, max_samples=10))
    assert len(samples) == 1
    assert torch_close(samples[0].target_xy[0].item(), 0.5)
    assert torch_close(samples[0].target_xy[1].item(), 0.5)


def torch_close(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def test_server_datasets_and_train_endpoint(tmp_path: Path):
    img_path = tmp_path / "shot.png"
    Image.new("RGB", (128, 128), color=(40, 80, 120)).save(img_path)
    manifest = tmp_path / "train.jsonl"
    row = {"image_path": str(img_path), "action_type": "CLICK", "target_xy": [0.4, 0.6]}
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

    router = AsyncMock()
    router.local_policy = PolicyInferenceEngine(tmp_path / "ckpts", device="cpu")
    recorder = RollingBufferRecorder(tmp_path / "buf", max_bytes=1024 * 1024, rules=ExclusionRules.defaults())
    app = create_app("tok-123", router, ExclusionRules.defaults(), recorder=recorder)
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok-123"}

    assert client.get("/datasets").status_code == 401
    ds_res = client.get("/datasets?commercial_only=true", headers=headers)
    assert ds_res.status_code == 200
    assert any(d["id"] == "agentnet" for d in ds_res.json()["datasets"])

    tr_res = client.post(
        "/train",
        headers=headers,
        json={"epochs": 1, "batch_size": 2, "jsonl_path": str(manifest)},
    )
    assert tr_res.status_code == 200
    body = tr_res.json()
    assert body["status"] == "idle"
    assert body["epochs_completed"] == 1
    assert body["last_sample_count"] == 2
    assert Path(body["last_checkpoint"]).is_file()

    st_res = client.get("/training/status", headers=headers)
    assert st_res.status_code == 200
    assert st_res.json()["epochs_completed"] == 1
