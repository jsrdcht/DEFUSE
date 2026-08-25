from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


LABELS = {"clean": 0, "backdoor": 1}


class BadSampleError(RuntimeError):
    """An individual sample cannot be read and may be skipped during evaluation."""


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data manifest does not exist: {path}")
    try:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            records = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse data manifest {path}: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise ValueError(f"Data manifest must be a non-empty list of samples: {path}")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("image_path"), str):
            raise ValueError(f"Manifest item {index} must contain a string image_path")
        if "text" in record and not isinstance(record["text"], str):
            raise ValueError(f"The text field in manifest item {index} must be a string")
        if "label" in record and record["label"] not in LABELS:
            raise ValueError(f"The label in manifest item {index} must be clean or backdoor")
    return records


def diffusion_preprocess(image: Image.Image, size: int, center_crop: bool) -> tuple[torch.Tensor, tuple[int, int]]:
    width, height = image.size
    scale = size / min(width, height)
    resized = TF.resize(
        image,
        [round(height * scale), round(width * scale)],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    width, height = resized.size
    if center_crop:
        top, left = (height - size) // 2, (width - size) // 2
    else:
        top = int(torch.randint(height - size + 1, ()).item())
        left = int(torch.randint(width - size + 1, ()).item())
    tensor = TF.to_tensor(TF.crop(resized, top, left, size, size)) * 2 - 1
    return tensor, (top, left)


class ImageManifestDataset(Dataset):
    """Manifest dataset with deliberately separate diffusion and encoder transforms."""

    def __init__(
        self,
        manifest: str | Path,
        root: str | Path,
        resolution: int,
        encoder_preprocess: Callable[[Image.Image], torch.Tensor],
        center_crop: bool = True,
        limit: int | None = None,
    ) -> None:
        records = read_manifest(manifest)
        self.records = records[:limit] if limit is not None else records
        if not self.records:
            raise ValueError("Dataset is empty after applying the sample limit")
        self.root = Path(root)
        self.resolution = resolution
        self.encoder_preprocess = encoder_preprocess
        self.center_crop = center_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        path = Path(record["image_path"])
        path = path if path.is_absolute() else self.root / path
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        except OSError as exc:
            raise BadSampleError(f"Failed to read image {path} for sample {index}: {exc}") from exc
        original_size = (image.height, image.width)
        diffusion_pixels, crop = diffusion_preprocess(image, self.resolution, self.center_crop)
        encoder_pixels = self.encoder_preprocess(image)
        label = LABELS.get(record.get("label"), -1)
        return {
            "index": index,
            "image_path": str(path),
            "text": record.get("text", ""),
            "label": label,
            "diffusion_pixels": diffusion_pixels,
            "encoder_pixels": encoder_pixels,
            "original_size": torch.tensor(original_size, dtype=torch.long),
            "crop_coords": torch.tensor(crop, dtype=torch.long),
            "target_size": torch.tensor((self.resolution, self.resolution), dtype=torch.long),
        }


def collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    tensor_keys = (
        "index",
        "label",
        "diffusion_pixels",
        "encoder_pixels",
        "original_size",
        "crop_coords",
        "target_size",
    )
    batch: dict[str, Any] = {}
    for key in tensor_keys:
        values = [sample[key] for sample in samples]
        batch[key] = torch.stack(values) if torch.is_tensor(values[0]) else torch.tensor(values)
    batch["text"] = [sample["text"] for sample in samples]
    batch["image_path"] = [sample["image_path"] for sample in samples]
    return batch


class SkipBadSamples(Dataset):
    """Evaluation-only wrapper that turns individual read failures into records."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        try:
            return {"sample": self.dataset[index], "error": None}
        except BadSampleError as exc:
            return {"sample": None, "error": {"index": index, "error": str(exc)}}


def collate_evaluation(items: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [item["error"] for item in items if item["error"] is not None]
    samples = [item["sample"] for item in items if item["sample"] is not None]
    return {"batch": collate_samples(samples) if samples else None, "errors": errors}
