# MambaTF

MambaTF is a packaged version of the original `ATAC_TFBS_01_V1.2_without_aupr_loss` research codebase, reorganized for GitHub publication.

## Structure

```text
MambaTF/
├── configs/                  # JSON config templates
├── scripts/                  # Training and prediction entry points
├── src/mambatf/              # Library code
│   ├── data/                 # Dataset and feature extraction
│   ├── models/               # BiMamba model and Mamba blocks
│   ├── training/             # Losses, metrics, config loaders
│   └── utils/                # Genome helpers
└── tools/                    # Utility scripts
```

## Install

```bash
pip install -e .
```

If you use Mamba-based layers, you may also need a compatible `mamba-ssm` installation for your CUDA and PyTorch environment.

## Usage

Train:

```bash
python scripts/train.py --config configs/train.example.json
```

Predict:

```bash
python scripts/predict_to_bigwig.py --config configs/predict.example.json
```

## Notes

- This repository contains source code only.
- Training outputs, checkpoints, logs, and sample result files are intentionally excluded.
- Data paths in the example configs are placeholders and should be replaced with your local paths.
