import json

import torch
from torch import nn

from defuse.checkpoint import load_latest, load_model_weights, prune_model_checkpoints, save_latest, save_model_weights
from defuse.evaluation import gather_sample_records
from defuse.tracking import JsonlLogger


META = {
    "model_type": "sdxl",
    "image_tokens": 4,
    "feature_dim": 8,
    "feature_mode": "global",
    "cross_attention_dim": 16,
    "include_text_tokens": False,
    "conditioning_version": 2,
}


def test_checkpoint_model_and_full_roundtrip(tmp_path):
    model = nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    save_model_weights(model, tmp_path / "model.pt", META, 3)
    save_latest(model, optimizer, tmp_path / "latest.pt", META, 3, 1, 2)
    with torch.no_grad():
        model.weight.zero_()
    load_model_weights(model, tmp_path / "model.pt", META)
    assert torch.equal(model.weight, original["weight"])
    state = load_latest(model, optimizer, tmp_path / "latest.pt", META)
    assert state == {"step": 3, "epoch": 1, "batch_in_epoch": 2}


def test_checkpoint_metadata_rejected(tmp_path):
    model = nn.Linear(8, 4)
    save_model_weights(model, tmp_path / "model.pt", META, 1)
    wrong = dict(META, image_tokens=8)
    try:
        load_model_weights(model, tmp_path / "model.pt", wrong)
    except ValueError as exc:
        assert "image_tokens" in str(exc)
    else:
        raise AssertionError("Expected incompatible checkpoint to be rejected")


def test_prune_model_checkpoints_keeps_latest_two(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for step in (100, 200, 300):
        (checkpoint_dir / f"model-step-{step:08d}.pt").touch()
    prune_model_checkpoints(checkpoint_dir, 2)
    assert [path.name for path in checkpoint_dir.iterdir()] == [
        "model-step-00000200.pt",
        "model-step-00000300.pt",
    ]


def test_jsonl_is_idempotent_and_keeps_two_evaluations(tmp_path):
    logger = JsonlLogger(tmp_path / "metrics.jsonl")
    logger.write({"global_step": 1, "value": "first"})
    logger.write({"global_step": 2, "value": "old"})
    logger.write({"global_step": 2, "value": "resumed"})
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"global_step": 1, "value": "first"}, {"global_step": 2, "value": "resumed"}]


def test_distributed_records_are_gathered_before_metrics(monkeypatch):
    remote = [{"index": 1, "l2": 10.0}, {"index": 0, "l2": 0.0}]
    monkeypatch.setattr("defuse.evaluation.gather_object", lambda local: local + remote)
    assert gather_sample_records([{"index": 0, "l2": 0.0}]) == [
        {"index": 0, "l2": 0.0},
        {"index": 1, "l2": 10.0},
    ]
