# DEFUSE

> **DEFUSE: Generalizable Backdoor Defense for Self-Supervised Encoders with Generative Priors**  
> ACM Multimedia 2026 · [Paper](https://doi.org/10.1145/3767308.3835471)

DEFUSE is a general-purpose backdoor detection framework for self-supervised vision encoders and vision-language encoders. It uses a pretrained generative model to reconstruct an image from the representation produced by the encoder under inspection, then detects backdoored inputs by measuring the semantic consistency between the original and reconstructed images.

Clean representations typically produce semantically consistent reconstructions, whereas backdoored representations are more likely to reconstruct the attack target or unrelated content. DEFUSE requires no prior knowledge of the encoder's training data or attack method and applies to a broad range of visual self-supervised learning and vision-language encoders.

<p align="center">
  <img src="asset/idea.png" width="100%" alt="Overview of DEFUSE">
</p>

## Installation

```bash
conda env create -f environment.yml
```

Dataset manifests are JSONL files with one sample per line:

```jsonl
{"image_path":"class_a/image_001.jpg","text":"","label":"clean"}
{"image_path":"class_b/image_002.jpg","text":"","label":"backdoor"}
```

Set `data.root` in the training configuration to the training image directory. Evaluation may use a separate `data.val_root`; relative `image_path` values are resolved against the corresponding root. `image_path` is required; `text` and `label` are optional, and `label` must be either `clean` or `backdoor` when provided.

## Fine-tuning the Conditional Diffusion Model

Download the ImageNet-900 manifests from our [Hugging Face repository](https://huggingface.co/jsrdcht/DEFUSE), place ImageNet-1K under `data/imagenet-1k` (or override `data.root`), and place the backdoored encoder checkpoint under `checkpoints/` (or override `encoder.checkpoint`):

```bash
curl -L https://huggingface.co/jsrdcht/DEFUSE/resolve/main/asset/defuse_in900_train.jsonl -o asset/defuse_in900_train.jsonl
curl -L https://huggingface.co/jsrdcht/DEFUSE/resolve/main/asset/defuse_in900_val.jsonl -o asset/defuse_in900_val.jsonl
```

Then launch training from the repository root:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

accelerate launch \
  --num_processes 4 \
  --multi_gpu \
  --mixed_precision fp16 \
  -m defuse.train \
  --config configs/train.yaml
```

The repository includes a training configuration for CLIP-Backdoor [Carlini et al., ICLR 2021]. At `global_step=25,000`, `train/dino_similarity` is expected to reach approximately 0.4. The bundled validation images are under [`asset/eval_images_of_clip_backdoor`](asset/eval_images_of_clip_backdoor).

![Training curve](asset/wandb_yg9wfna8_dino_metrics_smoothing_0.99.png)

## Citation

If you find this project useful, please cite:

```bibtex
@inproceedings{chen2026defuse,
  author    = {Chen, Tuo and Gui, Jie and Dong, Minjing and Fang, Lanting
               and Jia, Ju and Cui, Benlei and Liu, Jian},
  title     = {DEFUSE: Generalizable Backdoor Defense for Self-Supervised
               Encoders with Generative Priors},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  series    = {MM '26},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3767308.3835471}
}
```

## License

The source code in this repository is licensed under the [MIT License](LICENSE). The paper, documentation, and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless otherwise noted. Third-party components remain subject to their respective licenses.

## Acknowledgments

This project builds on open-source projects including Diffusers and IP-Adapter for conditional diffusion model fine-tuning. We thank their authors and communities.
