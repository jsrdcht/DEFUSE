import json

import pytest
import torch
from PIL import Image

from defuse.data import ImageManifestDataset, SkipBadSamples, collate_samples, read_manifest


def _preprocess(image):
    return torch.zeros(3, 8, 8)


def test_manifest_defaults_and_separate_tensors(tmp_path):
    Image.new("RGB", (10, 12), "red").save(tmp_path / "ok.png")
    (tmp_path / "data.jsonl").write_text(json.dumps({"image_path": "ok.png"}) + "\n")
    dataset = ImageManifestDataset(tmp_path / "data.jsonl", tmp_path, 8, _preprocess)
    sample = dataset[0]
    assert sample["text"] == "" and sample["label"] == -1
    assert sample["diffusion_pixels"].shape == (3, 8, 8)
    assert sample["encoder_pixels"].shape == (3, 8, 8)
    batch = collate_samples([sample])
    assert batch["diffusion_pixels"].shape == (1, 3, 8, 8)


def test_manifest_and_image_errors_are_clear(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("[]")
    with pytest.raises(ValueError, match="non-empty"):
        read_manifest(empty)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"image_path":"missing.png","label":"other"}\n')
    with pytest.raises(ValueError, match="clean or backdoor"):
        read_manifest(bad)
    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"image_path":"missing.png"}\n')
    with pytest.raises(RuntimeError, match="Failed to read image"):
        ImageManifestDataset(missing, tmp_path, 8, _preprocess)[0]


def test_evaluation_skips_only_unreadable_images(tmp_path):
    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"image_path":"missing.png"}\n')
    wrapped = SkipBadSamples(ImageManifestDataset(missing, tmp_path, 8, _preprocess))
    item = wrapped[0]
    assert item["sample"] is None
    assert item["error"]["index"] == 0
    assert "Failed to read image" in item["error"]["error"]


def test_evaluation_does_not_hide_preprocess_failures(tmp_path):
    Image.new("RGB", (10, 12), "red").save(tmp_path / "ok.png")
    manifest = tmp_path / "data.jsonl"
    manifest.write_text('{"image_path":"ok.png"}\n')

    def failing_preprocess(_image):
        raise RuntimeError("CUDA out of memory")

    wrapped = SkipBadSamples(ImageManifestDataset(manifest, tmp_path, 8, failing_preprocess))
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        wrapped[0]
