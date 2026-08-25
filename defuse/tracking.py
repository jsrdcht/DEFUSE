from __future__ import annotations

import importlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


SECRET_KEYS = {"api_key", "password", "secret", "token", "access_token", "auth_token"}


class JsonlLogger:
    """Append new steps cheaply and atomically replace existing steps."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.max_step: int | None = None

    def _read_records(self) -> list[dict[str, Any]]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        records = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if any(item.strip() for item in lines[index + 1 :]):
                    raise
                temporary = self.path.with_suffix(self.path.suffix + ".tmp")
                temporary.write_text(
                    "".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records),
                    encoding="utf-8",
                )
                temporary.replace(self.path)
                break
        return records

    def truncate_after(self, step: int) -> None:
        if not self.path.exists():
            self.max_step = -1
            return
        records = self._read_records()
        retained = [record for record in records if int(record["global_step"]) <= step]
        self.max_step = max((int(record["global_step"]) for record in retained), default=-1)
        if len(retained) == len(records):
            return
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in retained:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(self.path)

    def write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[int, dict[str, Any]] = {}
        if self.max_step is None:
            steps = [int(row["global_step"]) for row in self._read_records()] if self.path.exists() else []
            self.max_step = max(steps, default=-1)
        step = int(record["global_step"])
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        if step > self.max_step:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            self.max_step = step
            return
        if self.path.exists():
            for row in self._read_records():
                existing[int(row["global_step"])] = row
        existing[step] = record
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for step in sorted(existing):
                handle.write(json.dumps(existing[step], ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(self.path)


def configure_logging(output_dir: str | Path, level: str, is_main_process: bool) -> None:
    numeric_level = getattr(logging, level.upper())
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if is_main_process:
        path = Path(output_dir) / "run.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=numeric_level if is_main_process else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _redact(value: Any, key: str = "") -> Any:
    if key.lower() in SECRET_KEYS:
        return "<redacted>"
    if isinstance(value, dict):
        return {name: _redact(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _git_metadata() -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
        repository_root = Path(result.stdout.strip()).resolve()
        relative = project_root.relative_to(repository_root)
        tracked = bool(
            subprocess.run(
                ["git", "ls-files", "--", str(relative)],
                cwd=repository_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        if not tracked:
            return {"status": "not-versioned", "repository_root": str(repository_root)}
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--", str(relative)],
                cwd=repository_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {"status": "not-versioned"}
    return {
        "status": "dirty" if dirty else "clean",
        "repository_root": str(repository_root),
        "revision": revision,
    }


def _versions() -> dict[str, str]:
    packages = ("accelerate", "diffusers", "omegaconf", "torch", "torchvision", "transformers", "wandb")
    result = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def _device_info() -> dict[str, Any]:
    available = torch.cuda.is_available()
    count = torch.cuda.device_count() if available else 0
    return {
        "cuda_available": available,
        "cuda_device_count": count,
        "cuda_devices": [torch.cuda.get_device_name(index) for index in range(count)],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _atomic_yaml(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _flatten(prefix: str, value: Any, output: dict[str, float]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}/{key}" if prefix else key, item, output)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        output[prefix] = float(value)


class RunLogger:
    def __init__(self, config: dict[str, Any], output_dir: str | Path, is_main_process: bool, resume: bool) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.is_main_process = is_main_process
        self.wandb: Any = None
        self.run: Any = None
        self.train_jsonl = JsonlLogger(self.output_dir / "train_metrics.jsonl")
        self.train_dino_jsonl = JsonlLogger(self.output_dir / "train_dino_metrics.jsonl")
        self.eval_jsonl = JsonlLogger(self.output_dir / "metrics.jsonl")
        if not is_main_process:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_run_files(resume)
        if "wandb" in config["logging"]["backends"]:
            self._start_wandb(resume)

    def _write_run_files(self, resume: bool) -> None:
        timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        suffix = f".resume-{timestamp}" if resume else ""
        counter = 1
        while resume and (self.output_dir / f"config{suffix}.resolved.yaml").exists():
            suffix = f".resume-{timestamp}-{counter}"
            counter += 1
        config_path = self.output_dir / f"config{suffix}.resolved.yaml"
        metadata_path = self.output_dir / f"run{suffix}.json"
        if not resume and (config_path.exists() or metadata_path.exists()):
            raise FileExistsError(
                f"Output directory already contains run metadata; resume the run or use a different directory: "
                f"{self.output_dir}"
            )
        _atomic_yaml(config_path, _redact(self.config))
        metadata = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": sys.argv,
            "git": _git_metadata(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "device": _device_info(),
            "versions": _versions(),
        }
        _atomic_json(metadata_path, metadata)

    def truncate_local_metrics(self, global_step: int) -> None:
        if not self.is_main_process:
            return
        for logger in (self.train_jsonl, self.train_dino_jsonl, self.eval_jsonl):
            logger.truncate_after(global_step)

    def _start_wandb(self, resume_training: bool) -> None:
        try:
            self.wandb = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError("W&B is enabled; install the project's wandb optional dependency") from exc
        settings = self.config["logging"]["wandb"]
        id_path = self.output_dir / "wandb_run_id.txt"
        run_id = settings.get("run_id")
        if run_id is None and resume_training and settings["resume"] != "never" and id_path.is_file():
            run_id = id_path.read_text(encoding="utf-8").strip() or None
        if settings["resume"] == "must" and not run_id:
            raise RuntimeError("logging.wandb.resume=must requires a provided or recovered run ID")
        resume = settings["resume"]
        if resume == "auto":
            resume = "allow" if run_id else None
        elif resume == "never" and run_id is None:
            resume = None
        kwargs = {
            "project": settings["project"],
            "entity": settings.get("entity"),
            "name": settings.get("name"),
            "group": settings.get("group"),
            "tags": settings.get("tags") or None,
            "mode": settings["mode"],
            "id": run_id,
            "resume": resume,
            "dir": str(self.output_dir),
            "config": _redact(self.config),
        }
        try:
            self.run = self.wandb.init(**kwargs)
            if self.run is None:
                raise RuntimeError("No run was created")
            self.run.define_metric("global_step")
            self.run.define_metric("*", step_metric="global_step")
        except Exception as exc:
            if self.run is not None:
                self.run.finish()
                self.run = None
            raise RuntimeError(f"W&B initialization failed; try offline mode: {exc}") from exc
        temporary = id_path.with_suffix(".txt.tmp")
        temporary.write_text(str(self.run.id) + "\n", encoding="utf-8")
        temporary.replace(id_path)

    def log_train(self, global_step: int, epoch: int, loss: float, learning_rate: float) -> None:
        if not self.is_main_process:
            return
        record = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "loss": float(loss),
            "learning_rate": float(learning_rate),
        }
        self.train_jsonl.write(record)
        if self.run is not None:
            self.run.log(
                {
                    "global_step": global_step,
                    "train/loss": record["loss"],
                    "train/learning_rate": record["learning_rate"],
                    "train/epoch": epoch,
                }
            )

    def log_evaluation(
        self,
        event: dict[str, Any],
        records: list[dict[str, Any]],
        media: list[dict[str, Any]],
    ) -> None:
        if not self.is_main_process:
            return
        self.eval_jsonl.write(event)
        if self.run is None:
            return
        payload: dict[str, Any] = {}
        payload["global_step"] = int(event["global_step"])
        for key in ("epoch", "train_loss", "duration_seconds"):
            value = event.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                payload[f"eval/{key}"] = float(value)
        _flatten("eval", event["metrics"], payload)
        payload["eval/failed_samples"] = len(event["failed_samples"])
        for key in ("l2", "ssim", "dino"):
            values = np.asarray([record[key] for record in records], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                payload[f"eval/distribution/{key}"] = self.wandb.Histogram(values)
        if media:
            table = self.wandb.Table(
                columns=["index", "label", "original", "reconstruction", "l2", "ssim", "dino"]
            )
            for row in media:
                label = {0: "clean", 1: "backdoor"}.get(row["label"], "unlabeled")
                table.add_data(
                    row["index"],
                    label,
                    self.wandb.Image(str(row["original"])),
                    self.wandb.Image(str(row["reconstruction"])),
                    row["l2"],
                    row["ssim"],
                    row["dino"],
                )
            payload["eval/reconstructions"] = table
        self.run.log(payload)

    def log_train_dino(self, event: dict[str, Any], values: np.ndarray) -> None:
        if not self.is_main_process:
            return
        self.train_dino_jsonl.write(event)
        if self.run is None:
            return
        payload = {
            "global_step": int(event["global_step"]),
            "train/dino_similarity": float(event["dino"]["mean"]),
            "train/dino_similarity_std": float(event["dino"]["std"]),
            "train/dino_similarity_count": int(event["dino"]["count"]),
            "train/dino_duration_seconds": float(event["duration_seconds"]),
            "train/dino_distribution": self.wandb.Histogram(values),
        }
        self.run.log(payload)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None
