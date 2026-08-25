from argparse import Namespace
from pathlib import Path

import pytest

from defuse.config import config_from_args, load_config


BASE = """
model:
  pretrained: model
encoder:
  model: encoder
data:
  train_manifest: train.jsonl
  val_manifest: val.jsonl
  root: images
training:
  output_dir: outputs
evaluation:
  dino_model: dino
"""


def test_config_inheritance_override_and_relative_paths(tmp_path, monkeypatch):
    base_dir = tmp_path / "base"
    child_dir = tmp_path / "experiment"
    base_dir.mkdir()
    child_dir.mkdir()
    (base_dir / "base.yaml").write_text(BASE, encoding="utf-8")
    (child_dir / "child.yaml").write_text(
        "extends: ../base/base.yaml\ntraining:\n  max_steps: 9\nlogging:\n  level: debug\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEFUSE_TEST_PROJECT", "unit-test")
    config = load_config(
        child_dir / "child.yaml",
        [
            "training.max_steps=7",
            "training.output_dir=cli-output",
            "logging.wandb.project=${oc.env:DEFUSE_TEST_PROJECT}",
        ],
    )
    assert config["training"]["max_steps"] == 7
    assert config["logging"]["level"] == "DEBUG"
    assert config["logging"]["wandb"]["project"] == "unit-test"
    assert config["data"]["train_manifest"] == str((base_dir / "train.jsonl").resolve())
    assert config["training"]["output_dir"] == str((child_dir / "cli-output").resolve())


def test_multiple_parents_merge_in_order(tmp_path):
    (tmp_path / "base.yaml").write_text(BASE, encoding="utf-8")
    (tmp_path / "logging.yaml").write_text("logging:\n  train_interval: 4\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text(
        "extends: [base.yaml, logging.yaml]\ntraining:\n  max_steps: 5\n", encoding="utf-8"
    )
    config = load_config(tmp_path / "child.yaml")
    assert config["logging"]["train_interval"] == 4
    assert config["training"]["max_steps"] == 5


def test_unknown_invalid_and_cyclic_config_are_rejected(tmp_path):
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(BASE + "unknown: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_config(unknown)

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(BASE + "logging:\n  backends: [wandb]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must include local"):
        load_config(invalid)

    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text("extends: second.yaml\n", encoding="utf-8")
    second.write_text("extends: first.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_config(first)


def test_print_and_validate_modes_exit_before_execution(tmp_path, capsys):
    path = tmp_path / "base.yaml"
    path.write_text(BASE, encoding="utf-8")
    args = Namespace(config=str(path), set=[], print_config=False, validate_only=True)
    assert config_from_args(args) is None
    assert capsys.readouterr().out.strip() == "Configuration is valid"

    args = Namespace(config=str(path), set=[], print_config=True, validate_only=False)
    assert config_from_args(args) is None
    assert "logging:" in capsys.readouterr().out


def test_repository_configs_remain_valid():
    root = Path(__file__).resolve().parents[1]
    base = load_config(root / "configs/base.yaml")
    train = load_config(root / "configs/train.yaml")
    assert base["model"]["type"] == "sdxl"
    assert base["training"]["max_grad_norm"] is None
    assert train["data"]["val_root"] == str(root)
    assert load_config(root / "configs/smoke.yaml")["training"]["max_steps"] == 2
    assert load_config(root / "configs/wandb-offline.yaml")["logging"]["backends"] == ["local", "wandb"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("training.learning_rate=nan", "positive"),
        ("training.weight_decay=-1", "cannot be negative"),
        ("training.max_grad_norm=-1", "positive"),
        ("training.max_grad_norm=nan", "positive"),
        ("logging.train_dino_interval=0", "positive"),
        ("evaluation.dino_threshold=nan", "finite"),
        ("evaluation.dino_threshold=2", "\\[-1, 1\\]"),
        ("training.batch_size=wrong", "Invalid configuration"),
        ("data.resolution=7", "at least 8"),
        ("data.resolution=10", "divisible by 8"),
    ],
)
def test_invalid_numeric_and_type_values_are_rejected(tmp_path, override, message):
    path = tmp_path / "base.yaml"
    path.write_text(BASE, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path, [override])


def test_local_model_paths_resolve_but_huggingface_ids_do_not(tmp_path):
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    (parent / "base.yaml").write_text(
        BASE.replace("pretrained: model", "pretrained: ../models/sdxl")
        .replace("model: encoder", "model: ./models/clip")
        .replace("dino_model: dino", "dino_model: ../models/dino"),
        encoding="utf-8",
    )
    (child / "local.yaml").write_text("extends: ../parent/base.yaml\n", encoding="utf-8")
    config = load_config(child / "local.yaml")
    assert config["model"]["pretrained"] == str((parent / "../models/sdxl").resolve())
    assert config["encoder"]["model"] == str((parent / "models/clip").resolve())
    assert config["evaluation"]["dino_model"] == str((parent / "../models/dino").resolve())

    (child / "hub.yaml").write_text(
        "extends: ../parent/base.yaml\nmodel:\n  pretrained: stabilityai/sdxl\n",
        encoding="utf-8",
    )
    assert load_config(child / "hub.yaml")["model"]["pretrained"] == "stabilityai/sdxl"


def test_home_model_path_is_expanded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    path = tmp_path / "base.yaml"
    path.write_text(BASE.replace("pretrained: model", "pretrained: ~/sdxl"), encoding="utf-8")
    assert load_config(path)["model"]["pretrained"] == str(home / "sdxl")
