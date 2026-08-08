# DEFUSE

Official implementation of **DEFUSE: Generalizable Backdoor Defense for
Self-Supervised Encoders with Generative Priors**.

DEFUSE detects backdoored samples by reconstructing encoder representations
with conditional diffusion generative models and measuring semantic
consistency between the input and reconstruction.

> The repository is being initialized for the paper release. Training,
> evaluation, pretrained-model, and data-preparation instructions will be
> added with the public code release.

## Repository layout

```text
configs/       Experiment configurations
scripts/       Training and evaluation entry points
src/defuse/    DEFUSE Python package
tests/         Automated tests
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Citation

Citation information will be added after publication.

## License

This project is released under the MIT License.
