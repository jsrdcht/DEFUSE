from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import MISSING, DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException


@dataclass
class ModelConfig:
    pretrained: str = MISSING
    type: str = "sdxl"
    image_tokens: int = 4
    include_text_tokens: bool = False


@dataclass
class EncoderConfig:
    model: str = MISSING
    type: str = "hf_clip"
    checkpoint: str | None = None
    feature_mode: str = "global"


@dataclass
class DataConfig:
    train_manifest: str = MISSING
    val_manifest: str = MISSING
    root: str = MISSING
    val_root: str | None = None
    resolution: int = 512
    center_crop: bool = True
    num_workers: int = 0


@dataclass
class TrainingConfig:
    output_dir: str = MISSING
    batch_size: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    max_steps: int = 1000
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "fp16"
    checkpoint_interval: int = 100
    checkpoint_keep_last: int = 2
    eval_interval: int = 100
    max_grad_norm: float | None = None
    resume: str | bool | None = None


@dataclass
class EvaluationConfig:
    dino_model: str = MISSING
    num_samples: int = 100
    batch_size: int = 1
    run_at_start: bool = False
    run_at_end: bool = True
    seed: int = 1234
    inference_steps: int = 25
    save_images: int = 4
    dino_threshold: float = 0.1


@dataclass
class ReconstructionConfig:
    checkpoint: str | None = None
    manifest: str | None = None
    output_dir: str = "outputs/reconstruct"


@dataclass
class WandbConfig:
    project: str = "defuse"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    mode: str = "online"
    run_id: str | None = None
    resume: str = "auto"


@dataclass
class LoggingConfig:
    backends: list[str] = field(default_factory=lambda: ["local"])
    level: str = "INFO"
    train_interval: int = 1
    train_dino_interval: int = 200
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class Config:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


PATH_FIELDS = (
    ("encoder", "checkpoint"),
    ("data", "train_manifest"),
    ("data", "val_manifest"),
    ("data", "root"),
    ("data", "val_root"),
    ("training", "output_dir"),
    ("training", "resume"),
    ("reconstruction", "checkpoint"),
    ("reconstruction", "manifest"),
    ("reconstruction", "output_dir"),
)
MODEL_PATH_FIELDS = (("model", "pretrained"), ("encoder", "model"), ("evaluation", "dino_model"))


def _looks_like_local_path(value: str) -> bool:
    return value.startswith(("./", "../", "~"))


def _resolve_layer_paths(config: DictConfig, config_path: Path) -> None:
    for section, key in (*PATH_FIELDS, *MODEL_PATH_FIELDS):
        value = OmegaConf.select(config, f"{section}.{key}")
        if not isinstance(value, str) or not value or value.lower() in {"latest", "none"}:
            continue
        if (section, key) in MODEL_PATH_FIELDS and not _looks_like_local_path(value):
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = config_path.parent / path
        OmegaConf.update(config, f"{section}.{key}", str(path.resolve()))


def _load_composed(path: Path, stack: tuple[Path, ...] = ()) -> DictConfig:
    path = path.expanduser().resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Cyclic configuration inheritance: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")
    raw = OmegaConf.load(path)
    if not isinstance(raw, DictConfig):
        raise ValueError(f"Top level of the configuration file must be a mapping: {path}")
    parents = raw.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, (list, tuple, ListConfig)) or not all(isinstance(item, str) for item in parents):
        raise ValueError(f"extends must be a path or a list of paths: {path}")
    merged = OmegaConf.create()
    for parent in parents:
        parent_path = Path(parent).expanduser()
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        merged = OmegaConf.merge(merged, _load_composed(parent_path, (*stack, path)))
    _resolve_layer_paths(raw, path)
    return OmegaConf.merge(merged, raw)


def validate_config(config: dict[str, Any]) -> None:
    if config["model"]["type"] != "sdxl":
        raise ValueError("Only model.type=sdxl is supported")
    if config["encoder"]["type"] not in {"hf_clip", "torchvision"}:
        raise ValueError("encoder.type must be hf_clip or torchvision")
    if config["encoder"]["feature_mode"] not in {"global", "dense"}:
        raise ValueError("encoder.feature_mode must be global or dense")
    if config["training"]["mixed_precision"] not in {"no", "fp16", "bf16"}:
        raise ValueError("training.mixed_precision must be no, fp16, or bf16")
    positive = (
        ("model", "image_tokens"),
        ("data", "resolution"),
        ("training", "batch_size"),
        ("training", "learning_rate"),
        ("training", "max_steps"),
        ("training", "gradient_accumulation_steps"),
        ("training", "checkpoint_interval"),
        ("training", "eval_interval"),
        ("evaluation", "num_samples"),
        ("evaluation", "batch_size"),
        ("evaluation", "inference_steps"),
        ("logging", "train_interval"),
        ("logging", "train_dino_interval"),
    )
    for section, key in positive:
        value = float(config[section][key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{section}.{key} must be positive")
    resolution = int(config["data"]["resolution"])
    if resolution < 8 or resolution % 8:
        raise ValueError("data.resolution must be at least 8 and divisible by 8")
    for section, key in (
        ("training", "weight_decay"),
        ("evaluation", "dino_threshold"),
    ):
        value = float(config[section][key])
        if not math.isfinite(value):
            raise ValueError(f"{section}.{key} must be finite")
    if float(config["training"]["weight_decay"]) < 0:
        raise ValueError("training.weight_decay cannot be negative")
    max_grad_norm = config["training"]["max_grad_norm"]
    if max_grad_norm is not None:
        max_grad_norm = float(max_grad_norm)
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("training.max_grad_norm must be null or positive")
    if not -1 <= float(config["evaluation"]["dino_threshold"]) <= 1:
        raise ValueError("evaluation.dino_threshold must be within [-1, 1]")
    if int(config["training"]["checkpoint_keep_last"]) < 0:
        raise ValueError("training.checkpoint_keep_last cannot be negative")
    if int(config["data"]["num_workers"]) < 0 or int(config["evaluation"]["save_images"]) < 0:
        raise ValueError("data.num_workers and evaluation.save_images cannot be negative")
    backends = config["logging"]["backends"]
    if len(backends) != len(set(backends)) or not set(backends) <= {"local", "wandb"}:
        raise ValueError("logging.backends may contain only unique local and wandb entries")
    if "local" not in backends:
        raise ValueError("logging.backends must include local")
    wandb = config["logging"]["wandb"]
    if wandb["mode"] not in {"online", "offline"}:
        raise ValueError("logging.wandb.mode must be online or offline")
    if wandb["resume"] not in {"auto", "allow", "must", "never"}:
        raise ValueError("logging.wandb.resume must be auto, allow, must, or never")
    level = config["logging"]["level"].upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("logging.level is not a valid logging level")
    config["logging"]["level"] = level


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    try:
        composed = _load_composed(Path(path))
        schema = OmegaConf.structured(Config)
        OmegaConf.set_struct(schema, True)
        config = OmegaConf.merge(schema, composed, OmegaConf.from_dotlist(overrides or []))
        _resolve_layer_paths(config, Path(path).expanduser().resolve())
        missing = sorted(OmegaConf.missing_keys(config))
        if missing:
            raise ValueError("Missing required configuration values: " + ", ".join(missing))
        result = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    except (OmegaConfBaseException, TypeError) as exc:
        raise ValueError(f"Invalid configuration: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError("Top level of the configuration file must be a mapping")
    validate_config(result)
    return result


def config_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a configuration value; may be repeated, e.g. --set training.max_steps=2",
    )
    parser.add_argument("--print-config", action="store_true", help="Print the resolved configuration and exit")
    parser.add_argument("--validate-only", action="store_true", help="Validate the configuration and exit")
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    config = load_config(args.config, args.set)
    if args.print_config:
        print(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True, sort_keys=False))
    elif args.validate_only:
        print("Configuration is valid")
    return None if args.print_config or args.validate_only else config
