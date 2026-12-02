"""Synthetic longitudinal 3-D shapes with fake acquisition ages.

Builds a small dataset that ConvNetODE reads like a real one (NIfTI images,
label maps, JSON manifests, YAML config), so that the method can be shown
without sharing anatomical data.

Two shapes, both continuous in time, so every session is a sample of one
smooth trajectory per subject:

* ``sphere2cube`` - a sphere that grows and turns into a rounded cube
  (superellipsoid exponent 2 -> ~8). Labels: shell, core, and an off-centre
  "nucleus" that gives the inside a landmark.
* ``folding`` - a toy foetal brain: it grows, primary folds appear and deepen,
  secondary folds appear later, the ventricles shrink and the white-matter
  contrast changes (myelination). Labels: CSF, cortex, white matter,
  ventricles.

Ages are fake gestational weeks in [20, 40]. By default the dataset is a single
sequence of 6 sessions at irregular ages, used for both training and validation
(like the atlases). With ``n_subjects > 1`` every subject gets its own irregular
ages, size, fold pattern, orientation and pace.

Author : Florian Scalvini
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

T0, TN = 20.0, 40.0          # fake gestational weeks
SHAPES = {
    "sphere2cube": ["background", "Shell", "Core", "Nucleus"],
    "folding": ["background", "CSF", "Cortex", "WhiteMatter", "Ventricles"],
}
CORTEX_INDEX = {"sphere2cube": [1], "folding": [2]}


def _smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _coordinates(n: int, rotation: np.ndarray) -> np.ndarray:
    """Voxel-centred coordinates (3, n, n, n), rotated into the subject frame."""
    axis = np.arange(n) - (n - 1) / 2
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"))
    return np.einsum("ij,jxyz->ixyz", rotation.T, grid)


def _fold_pattern(rng: np.random.Generator, n_waves: int, frequency: float):
    """Random smooth function on the unit sphere, scaled to unit std."""
    directions = rng.normal(size=(n_waves, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    phases = rng.uniform(0, 2 * np.pi, n_waves)

    def pattern(u: np.ndarray) -> np.ndarray:   # u: (3, ...) unit vectors
        projection = np.tensordot(directions, u, axes=(1, 0))            # (n_waves, ...)
        return np.cos(frequency * projection + phases[(...,) + (None,) * (u.ndim - 1)]).mean(0)

    sample = rng.normal(size=(3, 20000))
    sample /= np.linalg.norm(sample, axis=0)
    std = pattern(sample).std()
    return lambda u: pattern(u) / std


def _subject_parameters(shape: str, rng: np.random.Generator) -> dict:
    params = {
        "rotation": Rotation.from_rotvec(rng.normal(size=3) * np.deg2rad(8)).as_matrix(),
        "pace": float(rng.uniform(0.85, 1.15)),      # developmental pace: s = progress ** pace
    }
    if shape == "sphere2cube":
        params.update(size0=rng.uniform(13, 15), growth=rng.uniform(1.25, 1.4),
                      p_end=rng.uniform(7, 10), nucleus=rng.uniform(-0.35, 0.35, 3))
    else:
        params.update(radius0=rng.uniform(12, 14), radius1=rng.uniform(21, 23),
                      primary=_fold_pattern(rng, 6, 3.0), secondary=_fold_pattern(rng, 10, 5.5),
                      onset1=rng.uniform(0.10, 0.25), onset2=rng.uniform(0.40, 0.55))
    return params


def _progress(age: float, params: dict) -> float:
    return float(np.clip((age - T0) / (TN - T0), 0, 1) ** params["pace"])


def _sphere2cube(x: np.ndarray, s: float, p: dict) -> tuple[np.ndarray, dict]:
    size = p["size0"] * (1 + (p["growth"] - 1) * s)
    exponent = 2 + (p["p_end"] - 2) * s ** 2          # 2 = sphere, ~8 = rounded cube

    def norm(v: np.ndarray, a: float) -> np.ndarray:   # superellipsoid "radius" (< 1 inside)
        return ((np.abs(v) / a) ** exponent).sum(0) ** (1 / exponent)

    labels = np.zeros(x.shape[1:], np.uint8)
    outer = norm(x, size)
    labels[outer <= 1] = 1                                          # shell
    labels[norm(x, size - 3.0) <= 1] = 2                            # core
    centre = (p["nucleus"] * size)[:, None, None, None]
    labels[np.linalg.norm(x - centre, axis=0) <= 0.28 * size] = 3   # nucleus
    intensity = {0: 0.0, 1: 0.9, 2: 0.45, 3: 0.75 - 0.2 * s}
    return labels, intensity


def _folding(x: np.ndarray, s: float, p: dict) -> tuple[np.ndarray, dict]:
    radius = p["radius0"] + (p["radius1"] - p["radius0"]) * s
    depth1 = 0.26 * _smoothstep((s - p["onset1"]) / 0.5)     # primary sulci: early, deep
    depth2 = 0.14 * _smoothstep((s - p["onset2"]) / 0.4)     # secondary sulci: later, shallower
    rho = np.linalg.norm(x, axis=0)
    u = x / np.maximum(rho, 1e-6)
    # Sulci are narrow grooves along the zero lines of two random patterns on the sphere.
    groove1 = np.exp(-(p["primary"](u) / 0.30) ** 2)
    groove2 = np.exp(-(p["secondary"](u) / 0.25) ** 2)
    surface = radius * (1 - depth1 * groove1 - depth2 * groove2)
    thickness = 2.5

    labels = np.zeros(x.shape[1:], np.uint8)
    labels[rho <= radius + 2.5] = 1                                           # CSF (fills the sulci)
    labels[rho <= surface] = 2                                                # cortex
    labels[rho <= surface - thickness] = 3                                    # white matter
    axes = np.array([0.42, 0.22, 0.20]) * p["radius0"] * (1 - 0.35 * s)       # ventricles shrink
    labels[(((x / axes[:, None, None, None]) ** 2).sum(0) <= 1) & (labels == 3)] = 4
    intensity = {0: 0.0, 1: 1.0, 2: 0.35, 3: 0.78 - 0.18 * s, 4: 0.95}       # T2-like contrast
    return labels, intensity


def _render(labels: np.ndarray, intensity: dict, rng: np.random.Generator) -> np.ndarray:
    """Label map -> MR-like image: partial volume, smooth bias field, noise."""
    image = np.zeros(labels.shape, np.float32)
    for label, value in intensity.items():
        image[labels == label] = value
    image = gaussian_filter(image, 0.7)
    bias = gaussian_filter(rng.normal(size=labels.shape), 12)
    image *= 1 + 0.08 * bias / (np.abs(bias).max() + 1e-8)
    image += rng.normal(0, 0.02, labels.shape)
    return np.clip(image, 0, None).astype(np.float32)


def session_volume(shape: str, params: dict, age: float, size: int = 64,
                   rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Image and labels of one subject at any age (also between sessions)."""
    rng = rng or np.random.default_rng(0)
    x = _coordinates(size, params["rotation"])
    build = _sphere2cube if shape == "sphere2cube" else _folding
    labels, intensity = build(x, _progress(age, params), params)
    return _render(labels, intensity, rng), labels


def _fake_ages(rng: np.random.Generator, n: int) -> list[float]:
    """Irregular acquisition ages, n sessions spanning most of [T0, TN].

    Ages are rounded to half weeks and at least 1.5 weeks apart: the ODE
    solver needs strictly increasing times.
    """
    while True:
        first, last = rng.uniform(T0, T0 + 2), rng.uniform(TN - 2, TN)
        middle = np.sort(rng.uniform(first + 1, last - 1, n - 2))
        ages = [round(float(a) * 2) / 2 for a in (first, *middle, last)]
        if np.diff(ages).min() >= 1.5:
            return ages


def generate_dataset(shape: str = "folding", out_dir: str | Path = "synthetic", n_subjects: int = 1,
                     n_sessions: int = 6, size: int = 64, seed: int = 0) -> Path:
    """Write images, labels, the manifest, label metadata and config.yaml; return the YAML path.

    Like the atlas configs, one manifest (data.json) serves for both training and
    validation: the model is fitted to the sequence(s) it is evaluated on.
    """
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {list(SHAPES)}")
    if size % 16:
        raise ValueError("size must be divisible by 16 (four stride-2 levels in the U-Net)")
    if n_sessions < 2:
        raise ValueError("a sequence needs at least 2 sessions")
    root = Path(out_dir).resolve() / f"synthetic_{shape}"
    rng = np.random.default_rng(seed)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])            # 1 mm isotropic
    subjects = []
    for index in range(n_subjects):
        subject = f"sub-{index:02d}"
        params = _subject_parameters(shape, rng)
        sessions = []
        for j, age in enumerate(_fake_ages(rng, n_sessions)):
            image, labels = session_volume(shape, params, age, size, rng)
            folder = root / subject / f"ses-{j:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(image, affine), folder / "image.nii.gz")
            nib.save(nib.Nifti1Image(labels, affine), folder / "labels.nii.gz")
            sessions.append({"session_id": f"ses-{j:02d}", "age": age,
                             "image": f"/{subject}/ses-{j:02d}/image.nii.gz",
                             "segmentation": f"/{subject}/ses-{j:02d}/labels.nii.gz"})
        subjects.append({"subject_id": subject, "sessions": sessions})

    (root / "data.json").write_text(json.dumps({"subjects": subjects}, indent=2))
    (root / "labels_metadata.json").write_text(json.dumps(
        {"num_classes": len(SHAPES[shape]), "CortexIndex": CORTEX_INDEX[shape],
         "class_labels": SHAPES[shape]}, indent=2))
    config = {"name": f"synthetic_{shape}", "root_dir": str(root),
              "train_json": "data.json", "val_json": "data.json",
              "label_metadata": "labels_metadata.json", "gi_normalized": None,
              "t0": T0, "tn": TN, "num_classes": len(SHAPES[shape]),
              "csize": [size] * 3, "rsize": [size] * 3}
    yaml_path = root / "config.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return yaml_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", choices=list(SHAPES), default="folding")
    parser.add_argument("--out_dir", default="notebooks/synthetic")
    parser.add_argument("--n_subjects", type=int, default=1)
    parser.add_argument("--n_sessions", type=int, default=6)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    print(generate_dataset(a.shape, a.out_dir, a.n_subjects, a.n_sessions, a.size, a.seed))
