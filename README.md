# ConvNetODE: Longitudinal Image Registration based on a Neural ODE framework

This project accompanies the manuscript *“Registration-based analysis of early brain development using spatio-temporal MRI atlases”*


## About

Early brain development changes the shape of the brain, including the growth of cortical folds. This project studies those changes by registering MRI scans collected at different ages.

ConvNetODE estimates a time-varying velocity field and integrates it with a Neural ODE to form a continuous deformation from the first scan to later scans. A 3-D U-Net uses the first and last MRI scans together with the current deformation state in image space. Intermediate scans guide training. The goal is to follow anatomical change while keeping the deformation smooth and regular.


## Install

Run commands from the repository root. Python 3.10 or later is needed. If virtual environment creation fails because `ensurepip` is missing on Debian/Ubuntu, install the matching package first (for example, `sudo apt install python3.14-venv`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU use, install the PyTorch/TorchVision build that matches your system using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). The requirements file does not pin versions or choose a GPU build.

## Try it on synthetic data

The anatomical datasets used in the paper cannot be shared. The notebook [`notebooks/synthetic_demo.ipynb`](notebooks/synthetic_demo.ipynb) runs the whole pipeline on a synthetic longitudinal sequence written in exactly the same format (NIfTI images, label maps, JSON manifest, dataset YAML). As for the atlases, the model is fitted to a single sequence: one subject scanned 6 times at irregular, fake gestational ages (20–40 weeks).

1. **Generate** the sequence.
2. **Look** at it: 2-D slices of the images and labels, and 3-D surfaces with their gyrification index (GI).
3. **Train** ConvNetODE by calling `src/train.py`. Its output (Lightning messages, progress bar) is shown in the notebook and copied to `notebooks/train_synthetic_<shape>.log`.
4. **Predict** the continuous trajectory from the first scan to the last one, including ages between scans.
5. **Evaluate** it at every scan (Dice, GI, volume) and show the forward grid and the local volume change along the trajectory.

`SHAPE`, at the top of the notebook, selects the sequence:

| `SHAPE` | What changes over time | Labels |
|---|---|---|
| `"folding"` (default) | A toy foetal brain grows; primary sulci appear and deepen, secondary sulci appear later; the ventricles shrink; the white-matter contrast changes (myelination). | CSF, cortex, white matter, ventricles |
| `"sphere2cube"` | A sphere grows and turns into a rounded cube; an off-centre nucleus moves with it. | shell, core, nucleus |

```bash
jupyter notebook notebooks/synthetic_demo.ipynb
```

Training runs 1000 epochs on a 64³ volume: 56 min on one RTX 3090 for `"folding"`, with a final validation Dice of 0.98. To reuse a finished run, set `RUN_DIR` in the training cell to its folder (`results/synthetic_<shape>/train/<timestamp>`); the training is then skipped.

The generator can also be used without the notebook. It writes one `image.nii.gz` and one `labels.nii.gz` per session, plus `data.json`, `labels_metadata.json` and `config.yaml` (64³ voxels of 1 mm, `t0` = 20 and `tn` = 40 weeks), which `src/train.py` reads like any dataset YAML. The training options below are those of the notebook:

```bash
python notebooks/synthetic_data.py --shape folding --out_dir notebooks/synthetic
python src/train.py --dataset notebooks/synthetic/synthetic_folding/config.yaml \
  --lambda_seg 1 --lambda_sim 0 --lambda_reg 1 --lambda_jac 8 \
  --learning_rate 5e-4 --max_epochs 1000 --check_val_every_n_epoch 50
```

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

Manifest fields:

- `subject_id`: used by `compute_evaluation.py --subject_id` when a manifest holds several subjects.
- `image`: NIfTI path relative to `root_dir`, starting with `/` (see `root_dir` below).
- `segmentation`: label map, same convention. Omit it for image-only datasets and train with `--lambda_seg 0 --lambda_sim 1`. Evaluation needs it.
- `age`: acquisition age, in any unit (days, weeks, months) as long as `t0` and `tn` use the same one. Sessions are sorted by age when loaded, so their order in the file does not matter.

### Dataset YAML

Each dataset, and each variant of a dataset (for example a subsampled training set), has its own YAML file in `data/`. The example paths point to the author's machine; change `root_dir` before use.

```yaml
name: 'macaque'                       # output folder name
root_dir: /path/to/Macaque_Atlas      # dataset folder
train_json: data.json                 # training manifest
val_json: data.json                   # validation manifest
label_metadata: labels_metadata.json  # label names and cortex label (evaluation)
gi_normalized: gi.csv                 # reference GI curve (evaluation)
t0: 85                                # age mapped to time 0
tn: 155                               # age mapped to time 1
num_classes: 11                       # number of labels, background included (evaluation)
csize: [ 128, 160, 128 ]              # crop / pad size (voxels)
rsize: [ 128, 160, 128 ]              # network input size (voxels)
```

**Data and training** (`src/train.py`, `src/test.py`, and evaluation):

| Key | Required | Description |
|---|---|---|
| `name` | yes | Name of the output folders. Training writes to `results/<name>/train/<timestamp>/`, `test.py` to `results/<name>/test/`, evaluation to `methods/results/<name>/`. Give each variant its own name (for example `macaque_div3`) so that runs are not mixed. |
| `root_dir` | yes | Dataset folder. The session paths of the manifests are appended to it as plain strings (`root_dir + image`), so they must start with `/`. |
| `train_json` | yes | Training manifest, relative to `root_dir` (an absolute path also works). The model learns only from the ages listed here. |
| `val_json` | yes | Validation manifest. Validation integrates each sequence from its first to its last session and scores every session, so it can contain ages missing from `train_json`; these are scored as held-out ages. `compute_evaluation.py` reads it by default (`--split val`). |
| `test_json` | no | Manifest for `src/test.py` and `compute_evaluation.py --split test`. `test.py` falls back to `val_json`. |
| `t0`, `tn` | yes | Time scale. Every age becomes `(age - t0) / (tn - t0)`, so `t0` maps to 0 and `tn` to 1; normally they are the first and last ages of the dataset. They have three effects: **(1)** the RK4 step is fixed at 0.05 on this scale, so the full `[t0, tn]` range takes about 20 steps, and a range much wider than the data gives fewer steps per sequence; **(2)** the network receives the start age and the interval length on this scale, so a checkpoint must be used with the `t0`/`tn` it was trained with; **(3)** the subsampled variants of a dataset must keep the values of the full dataset (for example `macaque_div3` keeps 85 / 155) so that their results compare. |
| `csize` | yes | `[D, H, W]` size of `tio.CropOrPad`, applied first at the native resolution. It crops or zero-pads around the volume centre and must contain the whole brain. |
| `rsize` | yes | `[D, H, W]` size of `tio.Resize`, applied after the crop: the grid the network works on. `rsize = csize` keeps the native resolution; `rsize = csize / 2` halves it and uses much less GPU memory. Each dimension must be divisible by 16 (four stride-2 levels in the U-Net). Saved outputs are resampled back to the original grid. |
| `merge_labels_0_1` | no (false) | Merges labels 0 and 1 when label maps are loaded: every label is lowered by one, with a floor at 0. It is used for Babofet, where label 1 (CSF) joins the background. It applies to training, validation and evaluation alike. |

**Evaluation only** (`src/evaluation/compute_evaluation.py`):

| Key | Required | Description |
|---|---|---|
| `label_metadata` | for evaluation | JSON file relative to `root_dir`, with `num_classes`, `class_labels` (label names in label order) and `CortexIndex` (label(s) of the cortex, used for the cortex Dice, the cortex ASSD, the surfaces and the GI). `null` for image-only datasets. |
| `num_classes` | for evaluation | Number of labels including the background. Labels are one-hot encoded as `0 … num_classes-1`, and evaluation stops on any label outside that range. With `merge_labels_0_1`, give the count after merging. Training does not use it: it reads the number of labels from the label maps. |
| `gi_normalized` | no | Reference gyrification index of the atlas, relative to `root_dir`: a whitespace-separated file with the columns `time GI Normalized_GI`, one row per age. It is used to compute the GI error. `null` skips that comparison. `--gi_normalized` overrides it. |

**Subsampled variants.** To train on fewer ages, copy the dataset YAML and change only `name` and `train_json`. Keep `val_json` on the full manifest so that the removed ages are still scored, and keep `t0` and `tn`. For example, to train on the macaque sessions at 85, 122 and 155 days only and still score all 7 ages, list these 3 sessions in a new manifest (`data_train_div3.json`) and create `data/macaque_div3.yaml`:

```yaml
name: 'macaque_div3'
train_json: data_train_div3.json   # sessions at 85, 122, 155 days
val_json: data.json                # all 7 sessions
# all other keys as in macaque.yaml
```

## Train

```bash
python src/train.py --dataset data/macaque.yaml
```

Useful options:

- `--max_epochs 5000`: maximum training epochs.
- `--learning_rate 1e-4`: initial learning rate.
- `--num_workers 4`: data loading workers.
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
  metrics/     image, surface, and deformation evaluation metrics
  utils/       losses, warping, grids, Jacobians, optimiser, image helpers, and I/O
  evaluation/  post-training evaluation pipeline
  pl_module.py Lightning training and validation orchestration
  train.py     command-line training entry point
  test.py      evaluation of a trained model on test_json
  predict.py   inference on any manifest
notebooks/
  synthetic_data.py     generator of synthetic longitudinal sequences
  synthetic_demo.ipynb  end-to-end example on synthetic data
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

The author list and publication details can be added here once available.
