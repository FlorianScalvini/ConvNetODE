# LIR-NODE: Longitudinal Image Registration with Neural ODEs

This project accompanies the manuscript *“Spatiotemporal Estimation of Early Brain Deformation Using Neural ODE-Based Registration of Longitudinal MRI”*, which is currently under review.


## About

Early brain development changes the shape of the brain, including the growth of cortical folds. This project studies those changes by registering MRI scans collected at different ages.

LIR-NODE estimates a time-varying velocity field and integrates it with a Neural ODE to form a continuous deformation from the first scan to later scans. A 3-D U-Net uses the first and last MRI scans together with the current deformation state in image space. Intermediate scans guide training. The goal is to follow anatomical change while keeping the deformation smooth and regular.


## Install

Run commands from the repository root. Python 3.10 or later is needed. If virtual environment creation fails because `ensurepip` is missing on Debian/Ubuntu, install the matching package first (for example, `sudo apt install python3.14-venv`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU use, install the PyTorch/TorchVision build that matches your system using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). The requirements file does not pin versions or choose a GPU build.

## Prepare data

Training uses NIfTI MRI scans, segmentation labels, two JSON manifests, and a YAML config. Each subject needs at least two sessions.

```json
{
  "subjects": [{
    "subject_id": "subject-001",
    "sessions": [
      {"image": "/subject-001/session-01/image.nii.gz", "segmentation": "/subject-001/session-01/labels.nii.gz", "age": 85},
      {"image": "/subject-001/session-02/image.nii.gz", "segmentation": "/subject-001/session-02/labels.nii.gz", "age": 100}
    ]
  }]
}
```

Edit a YAML file in `data/` for your dataset. Training requires `name`, `root_dir`, `train_json`, `val_json`, `t0`, `tn`, `csize`, and `rsize`. Set `root_dir` to the dataset directory. Session image and segmentation paths are appended to `root_dir`, so write them as root-relative paths beginning with `/`. `t0` and `tn` define the age range used for time normalization; `csize` and `rsize` are the crop and model input sizes.

Some YAML files are for other workflows. For example, `data/gholipour.yaml` uses a CSV format and cannot be used directly with `src/train.py`. Update example paths to locations on your machine.

## Train

```bash
python src/train.py --dataset data/macaque.yaml
```

Useful options:

- `--max_epochs 5000`: maximum training epochs.
- `--learning_rate 1e-4`: initial learning rate.
- `--num_workers 4`: data loading workers.
- `--use_augmentation` or `--no-use_augmentation`: override the YAML setting.
- `--checkpoint PATH`: resume from a Lightning `.ckpt` file.

See all options with `python src/train.py --help`. Batch size must be `1` because subjects have different numbers of sessions.

Runs are saved to `results/<name>/train/<timestamp>/`. Validation writes:

```text
images/          Warped MRI scans
parcellations/   Warped segmentations
flows/           Displacement fields
```

The run also contains model checkpoints and TensorBoard logs. View the logs with:

```bash
tensorboard --logdir results
```

## Project layout

```text
src/
  dataloader/  dataset and data-loading code
  model/       U-Net and Neural ODE registration model
  losses/      training losses and deformation regularizers
  metrics/     image, surface, and deformation evaluation metrics
  utils/       warping, grids, Jacobians, image helpers, and I/O
  evaluation/  post-training evaluation pipeline
  pl_module.py Lightning training and validation orchestration
  train.py     command-line training entry point
```

The registration model lives in `model/`; reusable registration operations
(warping, coordinate conversion, smoothing, and Jacobian computation) live in
`utils/registration.py`.

Resume from a Lightning checkpoint with:

```bash
python src/train.py --dataset data/macaque.yaml \
  --checkpoint results/macaque/train/<run>/last.ckpt
```

`last_registration.pt` is a weights-only file; `--checkpoint` expects a `.ckpt` file.

## Predict

Run inference on the validation manifest in the dataset YAML, or pass another
JSON manifest with the same `subjects` / `sessions` format used for training:

```bash
python src/predict.py --dataset data/macaque.yaml \
  --checkpoint results/macaque/train/<run>/last_registration.pt \
  --json /path/to/prediction.json \
  --output results/macaque/predictions
```

`--json` defaults to `predict_json` or `val_json` from the YAML. Each sequence
gets its own output directory containing warped `images/` and `flows/` for all
time points. Warped `segmentations/` are also written when a baseline
segmentation is present. Both `last_registration.pt` and Lightning `.ckpt`
checkpoints are supported. See `python src/predict.py --help` for options.


# Cite

If you use LIR-NODE in your research, please cite the associated manuscript, currently under review:

> *Spatiotemporal Estimation of Early Brain Deformation Using Neural ODE-Based Registration of Longitudinal MRI.* Manuscript under review.

```bibtex
@unpublished{lir_node_longitudinal_registration,
  title = {Spatiotemporal Estimation of Early Brain Deformation Using Neural ODE-Based Registration of Longitudinal MRI},
  note  = {Manuscript under review}
}
```

The author list and publication details can be added here once available.
