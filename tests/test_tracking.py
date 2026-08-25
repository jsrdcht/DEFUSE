import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import defuse.tracking as tracking
from defuse.config import load_config
from defuse.tracking import RunLogger


class FakeTable:
    def __init__(self, columns):
        self.columns = columns
        self.data = []

    def add_data(self, *values):
        self.data.append(values)


class FakeRun:
    def __init__(self, run_id):
        self.id = run_id
        self.logs = []
        self.metrics = []
        self.finished = False

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, values):
        self.logs.append(values)

    def finish(self):
        self.finished = True


class BrokenMetricRun(FakeRun):
    def define_metric(self, *args, **kwargs):
        raise RuntimeError("metric failure")


class FakeWandb:
    Histogram = staticmethod(lambda values: ("histogram", list(values)))
    Image = staticmethod(lambda path: ("image", path))
    Table = FakeTable

    def __init__(self):
        self.calls = []
        self.runs = []

    def init(self, **kwargs):
        self.calls.append(kwargs)
        run = FakeRun(kwargs.get("id") or "new-run")
        self.runs.append(run)
        return run


def config_for(tmp_path, wandb=False):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/base.yaml", [f"training.output_dir={tmp_path}"])
    if wandb:
        config["logging"]["backends"] = ["local", "wandb"]
        config["logging"]["wandb"]["mode"] = "offline"
    return config


def test_local_logging_snapshots_and_idempotent_steps(tmp_path):
    logger = RunLogger(config_for(tmp_path), tmp_path, True, False)
    logger.log_train(1, 0, 1.0, 1e-4)
    logger.log_train(1, 0, 0.5, 1e-4)
    rows = [json.loads(line) for line in (tmp_path / "train_metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["loss"] == 0.5
    assert (tmp_path / "config.resolved.yaml").is_file()
    assert (tmp_path / "run.json").is_file()

    event = {"global_step": 1, "metrics": {"l2": {"mean": 0.2}}, "failed_samples": []}
    logger.log_evaluation(event, [], [])
    event["metrics"]["l2"]["mean"] = 0.1
    logger.log_evaluation(event, [], [])
    saved = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert saved["metrics"]["l2"]["mean"] == 0.1


def test_new_jsonl_steps_append_without_rereading(tmp_path, monkeypatch):
    logger = tracking.JsonlLogger(tmp_path / "metrics.jsonl")
    logger.write({"global_step": 1})
    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))
    logger.write({"global_step": 2})


def test_out_of_order_jsonl_steps_are_sorted(tmp_path):
    logger = tracking.JsonlLogger(tmp_path / "metrics.jsonl")
    for step in (1, 3, 2):
        logger.write({"global_step": step})
    rows = [json.loads(line) for line in logger.path.read_text().splitlines()]
    assert [row["global_step"] for row in rows] == [1, 2, 3]


def test_jsonl_truncates_steps_after_resume_point(tmp_path):
    logger = tracking.JsonlLogger(tmp_path / "metrics.jsonl")
    for step in (1, 2, 3):
        logger.write({"global_step": step, "value": "old"})

    logger.truncate_after(1)
    logger.write({"global_step": 2, "value": "resumed"})

    rows = [json.loads(line) for line in logger.path.read_text().splitlines()]
    assert rows == [
        {"global_step": 1, "value": "old"},
        {"global_step": 2, "value": "resumed"},
    ]


def test_resume_truncates_all_local_metric_streams(tmp_path):
    logger = RunLogger(config_for(tmp_path), tmp_path, True, False)
    for jsonl in (logger.train_jsonl, logger.train_dino_jsonl, logger.eval_jsonl):
        jsonl.write({"global_step": 10})
        jsonl.write({"global_step": 20})

    logger.truncate_local_metrics(10)

    for jsonl in (logger.train_jsonl, logger.train_dino_jsonl, logger.eval_jsonl):
        rows = [json.loads(line) for line in jsonl.path.read_text().splitlines()]
        assert rows == [{"global_step": 10}]


def test_jsonl_recovers_from_truncated_final_line(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"global_step": 1}\n{"global_step":', encoding="utf-8")
    tracking.JsonlLogger(path).write({"global_step": 2})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["global_step"] for row in rows] == [1, 2]


def test_wandb_logs_scalars_distributions_media_and_resumes(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    config = config_for(tmp_path, wandb=True)
    logger = RunLogger(config, tmp_path, True, False)
    logger.log_train(2, 1, 0.25, 2e-4)
    event = {
        "global_step": 2,
        "learning_rate": 2e-4,
        "metrics": {"l2": {"mean": 0.4}, "detection": {"status": "computed"}},
        "failed_samples": [{"index": 9}],
    }
    records = [{"index": 0, "label": 1, "l2": 0.4, "ssim": 0.5, "dino": 0.6}]
    media = [{**records[0], "original": tmp_path / "o.png", "reconstruction": tmp_path / "r.png"}]
    logger.log_evaluation(event, records, media)
    logger.finish()

    run = fake.runs[0]
    assert run.finished
    assert run.logs[0]["global_step"] == 2 and run.logs[0]["train/loss"] == 0.25
    assert run.logs[1]["eval/l2/mean"] == 0.4
    assert "eval/learning_rate" not in run.logs[1]
    assert run.logs[1]["eval/failed_samples"] == 1
    assert len(run.logs[1]["eval/reconstructions"].data) == 1
    assert (tmp_path / "wandb_run_id.txt").read_text().strip() == "new-run"

    resumed = RunLogger(deepcopy(config), tmp_path, True, True)
    assert fake.calls[-1]["id"] == "new-run"
    assert fake.calls[-1]["resume"] == "allow"
    resumed.finish()


def test_train_dino_logs_locally_and_to_wandb(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    logger = RunLogger(config_for(tmp_path, wandb=True), tmp_path, True, False)
    event = {
        "global_step": 200,
        "epoch": 0,
        "timestamp": "now",
        "duration_seconds": 1.5,
        "dino": {"mean": 0.3, "std": 0.1, "count": 2},
    }
    logger.log_train_dino(event, np.asarray([0.2, 0.4]))

    assert json.loads((tmp_path / "train_dino_metrics.jsonl").read_text()) == event
    payload = fake.runs[0].logs[0]
    assert payload["global_step"] == 200
    assert payload["train/dino_similarity"] == 0.3
    assert payload["train/dino_distribution"] == ("histogram", [0.2, 0.4])


@pytest.mark.parametrize(
    ("policy", "explicit_id", "resume_training", "expected_id", "expected_resume"),
    [
        ("never", "chosen", False, "chosen", "never"),
        ("allow", "chosen", False, "chosen", "allow"),
        ("auto", "chosen", False, "chosen", "allow"),
        ("auto", None, False, None, None),
    ],
)
def test_wandb_resume_policies(
    tmp_path, monkeypatch, policy, explicit_id, resume_training, expected_id, expected_resume
):
    fake = FakeWandb()
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    config = config_for(tmp_path, wandb=True)
    config["logging"]["wandb"].update({"resume": policy, "run_id": explicit_id})
    logger = RunLogger(config, tmp_path, True, resume_training)
    assert fake.calls[0]["id"] == expected_id
    assert fake.calls[0]["resume"] == expected_resume
    assert fake.calls[0]["mode"] == "offline"
    logger.finish()


def test_wandb_must_requires_a_run_id(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    config = config_for(tmp_path, wandb=True)
    config["logging"]["wandb"]["resume"] = "must"
    with pytest.raises(RuntimeError, match="requires a provided"):
        RunLogger(config, tmp_path, True, False)


def test_resume_snapshots_never_overwrite(tmp_path, monkeypatch):
    config = config_for(tmp_path)
    monkeypatch.setattr(tracking.time, "strftime", lambda *args, **kwargs: "fixed")
    RunLogger(config, tmp_path, True, True)
    RunLogger(config, tmp_path, True, True)
    assert len(list(tmp_path.glob("config.resume-*.resolved.yaml"))) == 2
    assert len(list(tmp_path.glob("run.resume-*.json"))) == 2


def test_non_main_process_has_no_side_effects(tmp_path):
    logger = RunLogger(config_for(tmp_path), tmp_path, False, False)
    logger.log_train(1, 0, 1.0, 1e-4)
    assert not list(tmp_path.iterdir())


def test_local_mode_never_imports_wandb(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tracking.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(AssertionError("W&B should not be imported")),
    )
    RunLogger(config_for(tmp_path), tmp_path, True, False)


def test_enabled_wandb_reports_missing_dependency(tmp_path, monkeypatch):
    def missing(_):
        raise ImportError("missing")

    monkeypatch.setattr(tracking.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="optional dependency"):
        RunLogger(config_for(tmp_path, wandb=True), tmp_path, True, False)


def test_partially_initialized_wandb_run_is_closed(tmp_path, monkeypatch):
    fake = FakeWandb()
    broken = BrokenMetricRun("broken")
    fake.init = lambda **kwargs: broken
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    with pytest.raises(RuntimeError, match="initialization failed"):
        RunLogger(config_for(tmp_path, wandb=True), tmp_path, True, False)
    assert broken.finished


def test_git_metadata_is_best_effort(monkeypatch):
    monkeypatch.setattr(
        tracking.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("git unavailable")),
    )
    assert tracking._git_metadata() == {"status": "not-versioned"}
