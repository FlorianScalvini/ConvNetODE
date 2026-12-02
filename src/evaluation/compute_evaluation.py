"""
Post-registration evaluation pipeline for longitudinal brain MRI experiments.

Given a directory of model predictions (warped images, parcellations, and
displacement flow fields), this module computes and saves:

* **Dice scores** – per-label and mean Dice between predicted and ground-truth
  parcellations, with error-map and segmentation-overlay slice images.
* **Flow metrics** – mean displacement magnitude and the percentage of
  non-positive Jacobian determinants (deformation regularity), with log-Jdet
  colormap slices and deformation-grid visualisations.
* **VTK surface meshes** – cortex-label union surfaces extracted from
  predicted parcellations for 3-D visualisation.
* **Gyrification Index (GI)** – computed by rescaling an initial smooth mesh
  onto each folded predicted mesh and comparing areas.
* **Surface agreement** – cortex ASSD for spatial alignment.

Results are written to a dataset-specific output directory alongside CSV
summaries and visualizations.

Usage::

    python src/evaluation/compute_evaluation.py --dataset_yaml data/macaque.yaml \\
                                 --pred results/macaque/train/24_01_10_30/predictions

Author : Florian Scalvini
"""

# --- Standard library ---
import os
import csv
import json
import glob
import re
import argparse
import tempfile
import sys
import zlib
from pathlib import Path
from collections.abc import Mapping
from typing import Any

# --- Third-party ---
import matplotlib.pyplot as plt
import meshio
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torchio as tio
import vtk
import yaml
from matplotlib.colors import ListedColormap, Normalize
from monai.metrics import DiceMetric  # type: ignore
from PIL import Image

# --- Local ---
# Keep both ``python -m evaluation.compute_evaluation`` and direct script
# execution from the repository root working.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from metrics.cortex_metrics import load_labels, pad_prediction_to_gt, cortex_assd
from metrics.gyrification_index import (
    rescale_initial_smooth_mesh_to_folded_mesh,
    compute_gyrification_index,
)
from metrics.flow_metrics import masked_negative_jacobian_stats
from utils import registration, visualize
from utils.flow_io import load_voxel_displacement
from utils.nifti_to_vtk import convert_nifti_labels_union_to_vtk
from utils.registration import compute_jacobian_determinant_3d


# ──────────────────────────────────────────────────────────────────────────────
#  I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def natural_filename_key(path: str) -> tuple[tuple[int, int | str], ...]:
    """Sort numbered exports by numeric filename components (2 before 10)."""
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", Path(path).name)
    )


def load_evaluation_manifest(
    config: Mapping[str, Any],
    split: str = "val",
    subject_id: str | None = None,
) -> tuple[list[tuple[float, str, str]], dict[str, Any]]:
    """Read the same root-relative subjects/sessions JSON as the dataloader."""
    root = Path(config["root_dir"])
    manifest_path = Path(config[f"{split}_json"])
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    with manifest_path.open() as stream:
        subjects = json.load(stream)["subjects"]
    if subject_id is not None:
        subjects = [subject for subject in subjects if subject["subject_id"] == subject_id]
    if len(subjects) != 1:
        raise ValueError("Select exactly one subject using --subject_id for this prediction directory")
    sessions = sorted(subjects[0]["sessions"], key=lambda session: float(session["age"]))
    if not sessions:
        raise ValueError("The selected subject has no sessions")
    rows = []
    for session in sessions:
        if not session.get("segmentation"):
            raise ValueError(f"Missing GT segmentation for session {session.get('session_id', session['age'])}")
        # Manifest paths use a leading slash but are relative to root_dir.
        rows.append((float(session["age"]), str(root / session["image"].lstrip("/")),
                     str(root / session["segmentation"].lstrip("/"))))
    metadata_path = Path(config["label_metadata"])
    if not metadata_path.is_absolute():
        metadata_path = root / metadata_path
    with metadata_path.open() as stream:
        metadata = json.load(stream)
    return rows, metadata


def read_parcellations(path: str, num_classes: int) -> torch.Tensor:
    """
    Load a label map using TorchIO and convert it to one-hot encoded tensor
    (C, X, Y, Z). Fixes bad loading by forcing integer label casting.
    """
    to_onehot = tio.transforms.OneHot(num_classes=num_classes)
    label = tio.ScalarImage(str(path))
    affine = label.affine
    if label.data.shape[0] != 1:
        label = torch.argmax(label.data, dim=0, keepdim=True)
        label = tio.LabelMap(tensor=label, affine=affine)
    else:
        # --- Always load label maps with LabelMap ---
        label = tio.LabelMap(str(path))
    print(label.data.shape)
    # --- One-hot encoding ---
    return to_onehot(label).data


def read_vtk_dataset(path: str) -> vtk.vtkDataSet:
    """Read legacy VTK polydata or unstructured grids."""
    reader = vtk.vtkGenericDataObjectReader()
    reader.SetFileName(path)
    reader.Update()
    output = reader.GetOutput()
    if not isinstance(output, vtk.vtkDataSet) or output.GetNumberOfPoints() == 0:
        raise ValueError(f"VTK file contains no dataset points: {path}")
    return output


def create_cortex_surface(
    segmentation_path: str,
    output_path: str,
    cortex_labels: list[int],
) -> str:
    """Create one cortex VTK, handling one-hot NIfTI segmentations safely."""
    image = tio.ScalarImage(segmentation_path)
    source_path = segmentation_path
    with tempfile.TemporaryDirectory(prefix="surface_eval_") as temporary_dir:
        if image.data.shape[0] != 1:
            labels = torch.argmax(image.data, dim=0).unsqueeze(0)
            temporary_path = os.path.join(temporary_dir, "labels.nii.gz")
            tio.LabelMap(tensor=labels.int(), affine=image.affine).save(temporary_path)
            source_path = temporary_path
        convert_nifti_labels_union_to_vtk(source_path, cortex_labels, output_path)
    return output_path


def corresponding_surface_path(segmentation_path: str) -> str:
    """Return the conventional ``*_surface.vtk`` path beside a NIfTI label map."""
    path = Path(segmentation_path)
    name = path.name[:-7] if path.name.endswith(".nii.gz") else path.stem
    return str(path.with_name(f"{name}_surface.vtk"))


def ensure_gt_surface(segmentation_path: str, output_dir: str, cortex_labels: list[int]) -> str:
    """Reuse a GT surface or extract it into the evaluation output directory."""
    path = Path(segmentation_path)
    stem = path.name[:-7] if path.name.endswith(".nii.gz") else path.stem
    legacy_path = path.parent.parent / "vtk" / f"{stem}.vtk"
    for candidate in (legacy_path, Path(corresponding_surface_path(segmentation_path))):
        if candidate.is_file():
            return str(candidate)
    directory = Path(output_dir) / "ground_truth_vtk"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{stem}_surface.vtk"
    if not output.is_file():
        print(f"Creating missing GT cortex surface: {output}")
        create_cortex_surface(segmentation_path, str(output), cortex_labels)
        read_vtk_dataset(str(output))  # Verify that extraction produced a nonempty mesh.
    return str(output)


# ──────────────────────────────────────────────────────────────────────────────
#  Deformation / Jacobian metrics
# ──────────────────────────────────────────────────────────────────────────────

def Get_Ja(displacement: torch.Tensor) -> torch.Tensor:
    """Return det(I + grad(u)) using the shared voxel-space implementation.

    Accepts ``(B, 3, D, H, W)`` or ``(3, D, H, W)`` displacement fields in
    voxel units and returns a determinant map of shape ``(B, D, H, W)``.
    """
    return compute_jacobian_determinant_3d(displacement, spacing=(1.0, 1.0, 1.0))

def flow_jacdet(flow: torch.Tensor) -> np.ndarray:
    """Compute the Jacobian determinant field of a voxel-space flow using numpy gradients."""
    grid = registration.get_reference_grid(flow).permute(0,2,3,4,1).squeeze(0)
    flow = flow.permute(0,2,3,4,1).squeeze(0)
    J = np.gradient(flow + grid)
    dx = J[0]
    dy = J[1]
    dz = J[2]
    Jdet0 = dx[:,:,:,0] * (dy[:,:,:,1] * dz[:,:,:,2] - dy[:,:,:,2] * dz[:,:,:,1])
    Jdet1 = dx[:,:,:,1] * (dy[:,:,:,0] * dz[:,:,:,2] - dy[:,:,:,2] * dz[:,:,:,0])
    Jdet2 = dx[:,:,:,2] * (dy[:,:,:,0] * dz[:,:,:,1] - dy[:,:,:,1] * dz[:,:,:,0])
    Jdet = Jdet0 - Jdet1 + Jdet2
    return Jdet

def magnitude(x: torch.Tensor) -> torch.Tensor:
    """
    Compute the magnitude of a tensor.
    Args:
        x: Input tensor.
    Returns:
        Magnitude of the input tensor.
    """
    mag =  torch.linalg.norm(x, dim=0)  # (D, H, W)
    mean_mag = mag.mean()  # scalar
    return mean_mag


# ──────────────────────────────────────────────────────────────────────────────
#  Slice extraction
# ──────────────────────────────────────────────────────────────────────────────

def get_slice_axial(img: torch.Tensor, slice_idx: int) -> np.ndarray:
    """Return a 2-D axial slice from *img* at position *slice*."""
    slice_img_ax = img.data[:, :, slice_idx, :].squeeze().numpy()
    return slice_img_ax

def get_slice_coronal(img: torch.Tensor, slice_idx: int) -> np.ndarray:
    """Return a 2-D coronal slice from *img* at position *slice_idx*."""
    slice_img_cor = img.data[:, slice_idx, :, :].squeeze().numpy()
    return slice_img_cor

def get_slice_sagittal(img: torch.Tensor, slice_idx: int) -> np.ndarray:
    """Return a 2-D sagittal slice from *img* at position *slice*."""
    slice_img_sag = img.data[:, :, :, slice_idx].squeeze().numpy()
    return slice_img_sag

def slice_spatial_axis(plane_idx: int) -> int:
    """Spatial tensor axis used by get_slice (excluding the channel axis)."""
    if plane_idx not in (0, 1, 2):
        raise ValueError("plane must be 0, 1, or 2")
    return (2, 0, 1)[plane_idx]


def get_slice(img: torch.Tensor, slice_idx: int, plane_idx: int = 1) -> np.ndarray:
    """Dispatch to the correct anatomical plane slicer (0 = sagittal, 1 = coronal, 2 = axial)."""
    if plane_idx == 0:
        slice = get_slice_sagittal(img, slice_idx)
    elif plane_idx == 1:
        slice = get_slice_coronal(img, slice_idx)
    elif plane_idx == 2:
        slice = get_slice_axial(img, slice_idx)
    else:
        raise ValueError("Invalid plane. Choose from 'axial', 'coronal', 'sagittal'.")
    return slice


# ──────────────────────────────────────────────────────────────────────────────
#  Visualisation helpers
# ──────────────────────────────────────────────────────────────────────────────

def to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize to 0..255 uint8 for display."""
    img = img.astype(np.float32)
    mn, mx = np.min(img), np.max(img)
    if mx > mn:
        img = (img - mn) / (mx - mn)
    else:
        img = np.zeros_like(img, dtype=np.float32)
    return (img * 255).astype(np.uint8)

def build_overlay_rgba(error_slice_onehot: np.ndarray,
                       alpha: float = 1) -> Image.Image:
    """
    error_slice_onehot: (C, H, W) numpy [0/1], where channel c marks error for class c.
    class_colors: list of RGB for classes 1..C-1 (background channel 0 optional).
    Returns an RGBA overlay image with transparency outside errors.
    """
    colors = (255, 0, 0)
    C, H, W = error_slice_onehot.shape
    a = int(np.clip(alpha, 0.0, 1.0) * 255)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    for c in range(C):
        mask = error_slice_onehot[c].astype(bool)
        if not np.any(mask):
            continue
        r, g, b = colors
        layer = np.zeros((H, W, 4), dtype=np.uint8)
        layer[mask] = (r, g, b, a)
        overlay = Image.alpha_composite(overlay, Image.fromarray(layer))

    return overlay

def error_map_slice_with_color_map(
    slice_img_ax: np.ndarray,
    error_map_ax: np.ndarray,
    alpha: float = 0.8,
    rotate: int = 90,
) -> Image.Image:
    """Composite a red error-map overlay on top of a greyscale image slice."""
    bg = Image.fromarray(slice_img_ax).convert("L").convert("RGBA")
    overlay = build_overlay_rgba(error_map_ax, alpha=alpha)
    overlay = Image.alpha_composite(bg, overlay)
    overlay = overlay.rotate(rotate, expand=True)
    return overlay

def mri_segmentation_split(img: np.ndarray, segmentation: np.ndarray, rotate: int = 90) -> Image.Image:
    """MRI on the left, predicted segmentation on the right of the displayed centre.

    Rotate both complete slices first so the dividing line stays vertical.
    Each half retains the corresponding anatomy, without resizing either side.
    """
    if img.ndim != 2 or img.shape != segmentation.shape:
        raise ValueError("MRI and segmentation must be matching 2-D slices")
    mri = img_map_normalized_to_uint8(img, rotate=rotate).convert("RGB")
    seg = segmentation_map_slice_with_color_map(segmentation, rotate=rotate)
    middle = mri.width // 2
    mri.paste(seg.crop((middle, 0, seg.width, seg.height)), (middle, 0))
    return mri


def segmentation_map_slice_with_color_map(img: np.ndarray, rotate: int = 90) -> Image.Image:
    """Render a label-map slice with the tab20 colormap and rotate for display."""
    cmap = plt.colormaps.get_cmap('tab20')
    cmap_r = cmap.reversed()
    colors = cmap_r.colors # type: ignore
    colors = [(0,0,0,0)] + list(colors)
    cmap_r = ListedColormap(colors, name='new_tab21')
    img = cmap_r(img % 21)[:, :, :3]  # keep RGB, drop alpha
    img = (img * 255).astype(np.uint8)
    pil_img = Image.fromarray(img).convert("RGB")
    pil_img = pil_img.rotate(rotate, expand=True)
    return pil_img

def img_map_normalized_to_uint8(img: np.ndarray, rotate: int = 90) -> Image.Image:
    """Normalise *img* to uint8, convert to greyscale PIL image, and rotate."""
    img = to_uint8(img)
    pil_img = Image.fromarray(img).convert("L")
    pil_img = pil_img.rotate(rotate, expand=True)
    return pil_img

def crop_from_segmentation_mask_with_ratio(
    img: np.ndarray,
    mask: np.ndarray,
    ratio: float,
    margin: int = 4,
    value: int = 0,
) -> np.ndarray:
    """Crop around the complete mask, then pad to H/W=ratio without clipping.

    Accepts (H,W) or (C,H,W); an empty mask returns an unchanged array copy.
    """
    if img.ndim not in (2, 3) or mask.ndim != 2 or img.shape[-2:] != mask.shape:
        raise ValueError("Slice and crop mask must use the same spatial axes")
    if ratio <= 0 or margin < 0:
        raise ValueError("ratio must be positive and margin nonnegative")
    coords = np.argwhere(mask > 0)
    if not len(coords):
        return img.copy()
    low = np.maximum(coords.min(axis=0) - margin, 0)
    high = np.minimum(coords.max(axis=0) + margin + 1, mask.shape)
    cropped = img[..., low[0]:high[0], low[1]:high[1]]
    height, width = cropped.shape[-2:]
    target_h = max(height, int(np.ceil(width * ratio)))
    target_w = max(width, int(np.ceil(height / ratio)))
    dh, dw = target_h - height, target_w - width
    padding = [(dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2)]
    if img.ndim == 3:
        padding.insert(0, (0, 0))
    return np.pad(cropped, padding, mode="constant", constant_values=value)


def crop_volume_with_mask(
    img: torch.Tensor,
    mask: torch.Tensor,
    margin: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """
    img: torch tensor [1, H, W, D]
    mask: torch tensor [C,H,W,D] or [1,H,W,D]
    margin: margins (in voxels) to pad around bounding box
    """
    # Ensure mask is single-channel
    if mask.shape[0] > 1:
        mask = torch.argmax(mask, dim=0, keepdim=True)  # -> [1,H,W,D]

    mask_bin = mask[0] > 0  # -> [H,W,D]

    # Get bounding box from mask
    coords = mask_bin.nonzero(as_tuple=False)  # [N,3]

    x_min = int(coords[:, 0].min())
    x_max = int(coords[:, 0].max())
    y_min = int(coords[:, 1].min())
    y_max = int(coords[:, 1].max())
    z_min = int(coords[:, 2].min())
    z_max = int(coords[:, 2].max())

    # Add margins (clamped to volume size)
    H, W, D = mask.shape[1:]

    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    z_min = max(0, z_min - margin)

    x_max = min(H, x_max + margin)
    y_max = min(W, y_max + margin)
    z_max = min(D, z_max + margin)

    # Crop using bounding box
    cropped_img = img[:, x_min:x_max, y_min:y_max, z_min:z_max]
    cropped_mask = mask[:, x_min:x_max, y_min:y_max, z_min:z_max]

    return cropped_img, cropped_mask, (x_min, x_max, y_min, y_max, z_min, z_max)


# ──────────────────────────────────────────────────────────────────────────────
#  Main evaluation pipeline
# ──────────────────────────────────────────────────────────────────────────────

def compute_evaluation(
    dataset_yaml: str,
    prediction_dir: str,
    compute_dice: bool = True,
    create_vtk: bool = True,
    compute_flow: bool = True,
    compute_gi: bool = True,
    create_img_slice: bool = True,
    plane_idx: int = 0,
    gi_normalized_csv: str | None = None,
    rotate: int = 90,
    compute_assd: bool = True,
    split: str = "val",
    subject_id: str | None = None,
    flow_units: str | None = None,
    out_name: str | None = None,
    grid_spacing: float = 1.0,
) -> None:
    """Run the full evaluation suite and write CSV results and image exports to disk."""
    ratio = 0.9
    with open(dataset_yaml, "r") as f:
        config = yaml.safe_load(f)
    dataset_name = config["name"]
    if gi_normalized_csv is None:
        gi_path = config.get("gi_normalized")
        gi_normalized_csv = str(Path(config["root_dir"]) / gi_path) if gi_path else ""




    num_classes = config['num_classes']
    ground_truth_sessions, labels_config = load_evaluation_manifest(config, split, subject_id)
    print(labels_config['CortexIndex'])
    cortex_labels = labels_config['CortexIndex']
    label_names = labels_config['class_labels']
    source_cortex_labels = list(cortex_labels)
    merge_labels = config.get("merge_labels_0_1", False)
    predictions_merged = config.get("prediction_labels_merged", False)
    if merge_labels:
        if len(label_names) != num_classes + 1:
            raise ValueError("Merged evaluation expects original metadata with num_classes + 1 labels")
        cortex_labels = sorted({int(label) - 1 for label in cortex_labels if int(label) > 1})
        label_names = ["background_CSF", *label_names[2:]]

    def evaluation_labels(path: str, prediction: bool = False) -> tio.LabelMap:
        """Load labels and check they fit the configured class range."""
        labels = load_labels(path, merge_labels_0_1=merge_labels and not (prediction and predictions_merged))
        if labels.data.min() < 0 or labels.data.max() >= num_classes:
            raise ValueError(f"Labels in {path} exceed evaluation range 0..{num_classes - 1}; check prediction_labels_merged")
        return labels

    name_methods = out_name or Path(prediction_dir).resolve().name
    corrections = config.get("evaluation_origin_corrections", {})
    correction = corrections.get(name_methods, corrections.get("default"))

    def align_prediction(image: tio.Image, gt: tio.Image) -> tio.Image:
        """Restore a prediction to the ground-truth voxel grid."""
        shift = None
        if correction is not None:
            expected_shape = tuple(correction["prediction_shape"])
            # The configured correction only describes legacy cropped exports.
            # Full-grid and other exports must be aligned using their own affine.
            if image.spatial_shape == expected_shape:
                shift = correction["shift_voxels"]
        return pad_prediction_to_gt(image, gt, origin_shift_voxels=shift)

    if correction is not None:
        print(
            f"Origin correction for {name_methods}: {correction['shift_voxels']} GT voxels "
            f"only for shape {tuple(correction['prediction_shape'])}; other shapes use their affine"
        )
    # Save paths for results
    results_dir = os.path.join("../methods/results", dataset_name, name_methods)
    if os.path.exists(results_dir):
        # create versioned directory if the base directory already exists
        version = 1
        while os.path.exists(f"{results_dir}_v{version}"):
            version += 1
        results_dir = f"{results_dir}_v{version}"
    os.makedirs(results_dir, exist_ok=True)
    predicted_segmentations = glob.glob(os.path.join(prediction_dir, "parcellations", "*.nii*"))
    # predict-time exports use structural/, the current training/validation loop writes images/
    image_dir = "structural" if os.path.isdir(os.path.join(prediction_dir, "structural")) else "images"
    predicted_images = [
        path for path in glob.glob(os.path.join(prediction_dir, image_dir, "*.nii*"))
        if "_model_grid.nii" not in path
    ]
    predicted_flows = glob.glob(os.path.join(prediction_dir, "flows", "*.nii*"))
    predicted_images.sort(key=natural_filename_key)
    predicted_flows.sort(key=natural_filename_key)
    predicted_segmentations.sort(key=natural_filename_key)
    print("Number of imgs :", len(predicted_images), "--", len(predicted_segmentations), "--", len(predicted_flows))
    # Remove the t0 element if not included in the predictions
    initial_session = ground_truth_sessions[0]
    # slice_k.png always refers to the k-th session (k = 0 is t0), also when t0 is not predicted (e.g. SyN)
    slice_offset = 0

    if len(predicted_segmentations) == len(ground_truth_sessions) - 1:
        ground_truth_sessions = ground_truth_sessions[1:]
        slice_offset = 1
    elif len(predicted_segmentations) != len(ground_truth_sessions):
        raise ValueError("Prediction count must match selected subject sessions, optionally excluding t0. Found {} predictions, {} GT sessions".format(len(predicted_segmentations), len(ground_truth_sessions)))

    rescale_int = tio.transforms.Compose([
        tio.transforms.RescaleIntensity(percentiles=(0.3, 98), masking_method='label'),
        tio.transforms.Clamp(out_min=0, out_max=1)])
    # Export MRI slices and vertical MRI/predicted-segmentation splits on the GT grid.
    if create_img_slice:
        save_path = os.path.join(results_dir, "image_slices")
        split_path = os.path.join(results_dir, "mri_pred_seg_split_slices")
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(split_path, exist_ok=True)
        for i in range(len(predicted_images)):
            gt_labels = evaluation_labels(ground_truth_sessions[i][2])
            img = align_prediction(tio.ScalarImage(predicted_images[i]), gt_labels)
            pred_labels = align_prediction(evaluation_labels(predicted_segmentations[i], prediction=True), gt_labels)
            subject = rescale_int(tio.Subject(image=img, label=pred_labels))
            slice_idx = subject.image.data.shape[1 + slice_spatial_axis(plane_idx)] // 2
            img_slice = get_slice(subject.image.data.float(), slice_idx, plane_idx=plane_idx)
            pred_slice = get_slice(pred_labels.data, slice_idx, plane_idx=plane_idx)
            # One shared crop keeps MRI and predicted segmentation aligned.
            union = (pred_labels.data[0] > 0) | (gt_labels.data[0] > 0)
            crop_mask = np.max(union.numpy(), axis=slice_spatial_axis(plane_idx))
            # Segmentation may omit visible MRI tissue: retain the complete MRI
            # support too, and apply exactly the same crop to both panels.
            raw_slice = get_slice(img.data, slice_idx, plane_idx=plane_idx)
            crop_mask = crop_mask | (np.isfinite(raw_slice) & (raw_slice != 0))
            img_slice = crop_from_segmentation_mask_with_ratio(img_slice, crop_mask, ratio=ratio)
            pred_slice = crop_from_segmentation_mask_with_ratio(pred_slice, crop_mask, ratio=ratio)
            img_map_normalized_to_uint8(img_slice, rotate=rotate).save(
                os.path.join(save_path, f"slice_{i + slice_offset}.png"))
            mri_segmentation_split(img_slice, pred_slice, rotate=rotate).save(
                os.path.join(split_path, f"slice_{i + slice_offset}.png"))

    # Standalone ASSD extracts triangle surfaces in memory.
    assd_cache = {}
    assd_summary = {}  # One value per prediction, shared by both evaluation branches.
    dice_summary = []
    if compute_assd:
        with open(os.path.join(results_dir, "cortex_assd.csv"), "w", newline="") as stream:
            writer = csv.writer(stream, delimiter=" ")
            writer.writerow(["time", "cortex_assd_mm"])
            for i, path in enumerate(predicted_segmentations):
                gt = evaluation_labels(ground_truth_sessions[i][2])
                pred = align_prediction(evaluation_labels(path, prediction=True), gt)
                assd = cortex_assd(pred, gt, cortex_labels)
                assd_cache[i] = assd
                writer.writerow([ground_truth_sessions[i][0], assd])
                if ground_truth_sessions[i][0] != initial_session[0]:
                    assd_summary[i] = assd

    # Step 2 : Compute the dice score for all the parcellations
    if compute_dice:
        header = ["time", "mDice", "cortex"] + label_names + ["cortex_assd_mm"]
        dice = DiceMetric(include_background=True, reduction="none", ignore_empty=False)
        processed_rows = 0
        path_csv = os.path.join(results_dir, f"dice.csv")
        save_path_error = os.path.join(results_dir, "error_seg_slices")
        save_path_seg = os.path.join(results_dir, "seg_slices")
        os.makedirs(save_path_error, exist_ok=True)
        os.makedirs(save_path_seg, exist_ok=True)
        with open(path_csv, mode="w", newline="") as f:
            writer = csv.writer(f, delimiter=" ")
            writer.writerow(header)
            for i in range(len(predicted_segmentations)):
                print(predicted_segmentations[i])
                gt_labels = evaluation_labels(ground_truth_sessions[i][2])
                pred_labels = align_prediction(evaluation_labels(predicted_segmentations[i], prediction=True), gt_labels)
                pred_1h = tio.OneHot(num_classes=num_classes)(pred_labels).data
                gt_1h = tio.OneHot(num_classes=num_classes)(gt_labels).data
                rst = dice(y_pred=pred_1h.unsqueeze(0), y=gt_1h.unsqueeze(0))
                dice.reset()
                # rst shape: (B=1, C, ...)
                per_label = rst[0]  # (C,)
                mdice = per_label.mean().item()
                cortex_values = []
                for c in cortex_labels:
                    cortex_values.append(float(per_label[c]))
                cortex_dice = float(np.mean(cortex_values))
                row = [ground_truth_sessions[i][0], mdice, cortex_dice] + [float(per_label[c]) for c in range(per_label.shape[0])] # type: ignore
                if i not in assd_cache:
                    assd_cache[i] = cortex_assd(pred_labels, gt_labels, cortex_labels)
                assd = assd_cache[i]
                row.append(assd)
                if ground_truth_sessions[i][0] != initial_session[0]:
                    dice_summary.append(per_label.detach().cpu().numpy().astype(float))
                    assd_summary[i] = assd
                writer.writerow(row)
                processed_rows += 1
                error_map = (pred_1h != gt_1h).float()
                slice_idx = error_map.shape[1 + slice_spatial_axis(plane_idx)] // 2
                error_map = get_slice(error_map, slice_idx, plane_idx=plane_idx)
                pred_argmax = torch.argmax(pred_1h, dim=0).unsqueeze(0)
                mask = np.max(pred_argmax.squeeze().numpy(), axis=slice_spatial_axis(plane_idx))
                slice_seg = get_slice(pred_argmax, slice_idx, plane_idx=plane_idx)

                img = align_prediction(tio.ScalarImage(predicted_images[i]), gt_labels)
                mask = pred_labels.data

                if mask.shape[0] != 1:
                    mask = torch.argmax(mask, dim=0).unsqueeze(0)
                subject = tio.Subject(
                    image=img,
                    label=tio.LabelMap(tensor=mask, affine=img.affine),
                )
                subject = rescale_int(subject)
                img = get_slice(subject.image.data.float(), slice_idx, plane_idx=plane_idx)
                img = to_uint8(img)
                mask = np.max(pred_argmax.squeeze().numpy(), axis=slice_spatial_axis(plane_idx))
                img = crop_from_segmentation_mask_with_ratio(img, mask, ratio=ratio)
                error_map = crop_from_segmentation_mask_with_ratio(error_map, mask, ratio=ratio)
                slice_seg = crop_from_segmentation_mask_with_ratio(slice_seg, mask, ratio=ratio)
                slice_seg = segmentation_map_slice_with_color_map(slice_seg, rotate=rotate)
                error_map_img = error_map_slice_with_color_map(img, error_map, alpha=0.8, rotate=rotate)
                output_path = os.path.join(save_path_error, f"slice_{i + slice_offset}.png")
                error_map_img.save(output_path)
                output_path = os.path.join(save_path_seg, f"slice_{i + slice_offset}.png")
                slice_seg.save(output_path)
                print(output_path)

    if compute_dice or compute_assd:
        print(f"\nScores mean ± SD excluding timestep 0 (age {initial_session[0]}; population SD):")
        if dice_summary:
            dice_by_time_and_class = np.stack(dice_summary)
            all_dice_values = dice_by_time_and_class.reshape(-1)
            cortex_dice_values = dice_by_time_and_class[:, cortex_labels].reshape(-1)
            print(
                f"  Dice:          {np.mean(all_dice_values):.6f} ± "
                f"{np.std(all_dice_values, ddof=0):.6f} "
                f"({all_dice_values.size} class-timepoint values; "
                f"{len(dice_summary)} timesteps)"
            )
            print(
                f"  Cortical Dice: {np.mean(cortex_dice_values):.6f} ± "
                f"{np.std(cortex_dice_values, ddof=0):.6f}"
            )
            for class_name, class_values in zip(label_names, dice_by_time_and_class.T):
                print(
                    f"  {class_name}: "
                    f"{np.mean(class_values):.6f} ± {np.std(class_values, ddof=0):.6f}"
                )
        elif compute_assd:
            print("  Dice / Cortical Dice: N/A (no timesteps after t0)")
        if assd_summary:
            assd_values = list(assd_summary.values())
            print(f"  Cortex ASSD:   {np.mean(assd_values):.6f} ± {np.std(assd_values, ddof=0):.6f} mm ({len(assd_summary)} timesteps)")
        else:
            print("  Cortex ASSD: N/A (no timesteps after t0)")

    # Step 3 : Compute the flow metrics for all the flows
    if compute_flow:
        path_csv = os.path.join(results_dir, f"flow.csv")
        header = ["time", "magnitude", 'Neg_J']
        image_save_path = os.path.join(results_dir, "flow_slices")
        grid_save_path = os.path.join(results_dir, "grid_slices")
        os.makedirs(image_save_path, exist_ok=True)
        os.makedirs(grid_save_path, exist_ok=True)
        all_slices = []  # store slices for the global plot
        # Colormap and normalization
        norm = Normalize(vmin=-4, vmax=4)
        with open(path_csv, mode="w", newline="") as f:
            writer = csv.writer(f, delimiter=" ")
            writer.writerow(header)
            for i in range(len(predicted_flows)):
                age = ground_truth_sessions[i][0]
                try:
                    flow_image = load_voxel_displacement(
                        predicted_flows[i], units=flow_units or config.get("flow_units", "auto")
                    )
                except (OSError, EOFError, zlib.error) as error:   # corrupted .nii.gz: keep the time axis
                    print(f"WARNING: unreadable flow {predicted_flows[i]} ({error}); NaN row, no slice")
                    writer.writerow([age, float("nan"), float("nan")])
                    continue
                linear = torch.as_tensor(flow_image.affine[:3, :3].copy(), dtype=torch.float32)
                flow = flow_image.data
                row = [age]
                # Preserve physical magnitude; Jacobian and grids use voxel vectors.
                mag = magnitude(torch.einsum("rc,cijk->rijk", linear, flow)).item()
                row.append(mag)
                # Compute determinant
                segmentation = evaluation_labels(predicted_segmentations[i], prediction=True)
                if (segmentation.spatial_shape != flow_image.spatial_shape
                        or not np.allclose(segmentation.affine, flow_image.affine, atol=1e-5)):
                    raise ValueError("Flow and segmentation must share a grid for brain-masked Jacobian metrics")
                mask = segmentation.data
                jdet = Get_Ja(flow.unsqueeze(0)).numpy()
                brain_mask = mask.cpu().numpy() > 0
                nb_jac_neg, nb_elem_volume, negative_percent = masked_negative_jacobian_stats(jdet, brain_mask)
                print(f"Negative Jacobians in brain: {nb_jac_neg}/{nb_elem_volume} ({negative_percent:.6f}%)")
                row.append(negative_percent)
                if nb_elem_volume == 0:
                    writer.writerow(row)
                    continue
                # Get_Ja already returns (1, X, Y, Z), ready for get_slice.
                slice_idx = jdet.shape[1 + slice_spatial_axis(plane_idx)] // 2
                jdet_slice = get_slice(torch.from_numpy(jdet), slice_idx, plane_idx=plane_idx)
                # Mask negative values
                brain_slice = get_slice(torch.from_numpy(brain_mask), slice_idx, plane_idx=plane_idx)
                neg_mask = (jdet_slice < 0) & brain_slice
                mask = np.max(mask.squeeze(0).numpy(), axis=slice_spatial_axis(plane_idx))
                # jdet is det(grad phi) of the pull-back map (warped(x) = I0(phi(x))), i.e. the local
                # volume ratio V_t0 / V_t. Show the forward change log(V_t / V_t0) = -log J, consistent
                # with the forward grid: green (< 0) = compression, pink (> 0) = expansion from t0 to t.
                jdet_log = -np.log(np.clip(jdet_slice, 1e-8, None))
                jdet_log = crop_from_segmentation_mask_with_ratio(jdet_log, mask=mask, ratio=ratio)
                neg_mask = crop_from_segmentation_mask_with_ratio(neg_mask, mask=mask, ratio=ratio)

                # Rotate for correct orientation
                jdet_log = np.rot90(jdet_log, 1)
                neg_mask = np.rot90(neg_mask, 1)

                norm = Normalize(vmin=-4, vmax=4)
                cmap = sns.diverging_palette(145, 300, as_cmap=True)
                gray_map = cmap(norm(jdet_log))[:, :, :3]  # drop alpha
                gray_img = (gray_map * 255).astype(np.uint8)
                gray_pil = Image.fromarray(gray_img)
                # --- Create red overlay from neg_mask ---
                overlay = np.zeros((*neg_mask.shape, 4), dtype=np.uint8)
                overlay[..., 0] = 255  # red channel
                overlay[..., 3] = (neg_mask * 200).astype(np.uint8)  # alpha (0–255)
                overlay_pil = Image.fromarray(overlay)
                # --- Composite overlay on grayscale ---
                base = gray_pil.convert("RGBA")
                composite = Image.alpha_composite(base, overlay_pil)
                composite.save(os.path.join(image_save_path, f"slice_{i + slice_offset}.png"))
                # Forward grid. The flow is the pull-back map phi = id + u
                # (warped(x) = I0(phi(x))), so the t0 grid seen at time t is made of
                # the level sets of phi's in-plane components, not of the points x + u(x).
                flow_slice = get_slice(flow, slice_idx=slice_idx, plane_idx=plane_idx)  # (3, h, w)
                in_plane = [a for a in range(3) if a != slice_spatial_axis(plane_idx)]
                pixel_coords = np.meshgrid(*(np.arange(n) for n in flow_slice.shape[1:]), indexing="ij")
                phi_slice = np.stack([pixel_coords[c] + flow_slice[a] for c, a in enumerate(in_plane)])
                phi_slice = crop_from_segmentation_mask_with_ratio(phi_slice, mask=mask, ratio=ratio, value=np.nan)
                phi_slice = np.rot90(phi_slice, 1, axes=(1, 2))  # same orientation as the Jacobian slice
                grid_plot = visualize.plt_forward_grid(phi_slice, spacing=grid_spacing,
                                                       linewidth=0.6 if grid_spacing < 2 else 0.8)
                grid_plot.save(os.path.join(grid_save_path, f"slice_{i + slice_offset}.png"))

                all_slices.append(np.array(composite))
                # Write CSV row
                writer.writerow(row)
        # --- Global figure with all slices in one row ---
        n = len(all_slices)
        if n > 0:
            fig, axs = plt.subplots(1, n, figsize=(4*n, 4))
            if n == 1:
                axs = [axs]  # make iterable if only one subplot
            for i in range(n):
                im = axs[i].imshow(all_slices[i], cmap=cmap, norm=norm)
                axs[i].axis('off')
            fig.colorbar(im, ax=axs, orientation='vertical', fraction=0.02,
                         label='log volume change t0 → t  (green: compression, pink: expansion)')
            plt.savefig(os.path.join(image_save_path, f'jacobian_all.png'), bbox_inches='tight')

    # Build predicted surfaces when requested or needed for GI computation.
    vtk_path = os.path.join(prediction_dir, "vtk")
    predicted_vtk_files = [
        p_seg.replace('parcellations', 'vtk').replace('nii.gz', 'vtk')
        for p_seg in predicted_segmentations
    ]
    if create_vtk or compute_gi:
        os.makedirs(vtk_path, exist_ok=True)
        for segmentation, output_path in zip(predicted_segmentations, predicted_vtk_files):
            if not os.path.isfile(output_path):
                create_cortex_surface(
                    segmentation, output_path,
                    cortex_labels if merge_labels and predictions_merged else source_cortex_labels,
                )

    # Step 4 : Compute the GI metric
    if compute_gi:
        header = ["time", "GI", "Normalized_GI"]
        path_csv = os.path.join(results_dir, f"gi.csv")
        initial_gt_surface = ensure_gt_surface(initial_session[2], results_dir, source_cortex_labels)
        initial_smooth_mesh = meshio.read(initial_gt_surface)
        with open(path_csv, mode="w", newline="") as f:
            writer = csv.writer(f, delimiter=" ")
            writer.writerow(header)
            vtk_files = predicted_vtk_files
            for i in range(len(vtk_files)):
                print(vtk_files[i])
                folded_mesh = meshio.read(vtk_files[i])
                # rescale initial smooth brain mesh onto the folded brain mesh
                rescaled_initial_smooth_mesh = rescale_initial_smooth_mesh_to_folded_mesh(initial_smooth_mesh,
                                                                                          folded_mesh)
                # compute gyrification index
                GI = compute_gyrification_index(rescaled_initial_smooth_mesh, folded_mesh)
                row = [ground_truth_sessions[i][0]]
                row.append(GI)
                if gi_normalized_csv != "":
                    data = pd.read_csv(gi_normalized_csv, sep=" ")
                    gi_gt = data[data['time'] == ground_truth_sessions[i][0]].values[0][1]
                    row.append(GI / gi_gt)
                writer.writerow(row)


# ──────────────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Evaluate saved longitudinal registration predictions."
    )
    parser.add_argument(
        '--dataset_yaml',
        type=str,
        default='data/macaque.yaml',
        help='Path to the dataset YAML file.',
    )
    parser.add_argument(
        '--pred',
        type=str,
        required=True,
        help='Directory containing prediction subfolders.',
    )
    parser.add_argument(
        '--dice', action=argparse.BooleanOptionalAction, default=True,
        help='Compute Dice scores (use --no-dice to skip).',
    )
    parser.add_argument(
        '--vtk', action=argparse.BooleanOptionalAction, default=True,
        help='Create cortex surface meshes (GI may still require them).',
    )
    parser.add_argument(
        '--flow', action=argparse.BooleanOptionalAction, default=True,
        help='Compute flow metrics (use --no-flow to skip).',
    )
    parser.add_argument(
        '--gi', action=argparse.BooleanOptionalAction, default=True,
        help='Compute gyrification index (use --no-gi to skip).',
    )
    parser.add_argument(
        '--img-slice', '--img_slice', dest='img_slice',
        action=argparse.BooleanOptionalAction, default=True,
        help='Create image and segmentation slices (use --no-img-slice to skip).',
    )
    parser.add_argument(
        '--plane', type=int, default=0,
        help='Slice orientation: 0, 1, or 2.',
    )
    parser.add_argument(
        '--gi_normalized', type=str, default=None,
        help='Path to the CSV file containing normalized GI values.',
    )
    parser.add_argument(
        '--rotate', type=int, default=90,
        help='Rotation in degrees for exported slices.',
    )
    parser.add_argument(
        '--assd', action=argparse.BooleanOptionalAction, default=True,
        help='Write standalone cortex_assd.csv (use --no-assd to skip).',
    )
    parser.add_argument(
        '--split', choices=('train', 'val', 'test'), default='val',
        help='Manifest split to evaluate.',
    )
    parser.add_argument(
        '--subject_id',
        help='Subject to evaluate when the manifest contains multiple subjects.',
    )
    parser.add_argument(
        '--flow_units', choices=('auto', 'voxel', 'ras_mm', 'voxel_mm'), default=None,
        help='Units of the exported flows (overrides flow_units of the dataset yaml). '
             'Baseline exports (SVF-LIN, SVF-INT, MLP, NODER, HH) use voxel_mm.',
    )
    parser.add_argument(
        '--out_name',
        help='Output folder name under methods/results/<dataset>/ (default: basename of --pred).',
    )
    parser.add_argument(
        '--grid_spacing', type=float, default=1.0,
        help='Spacing of the forward-grid lines, in t0 voxels (1 = one line per voxel, no subsampling).',
    )
    args = parser.parse_args()
    compute_evaluation(
        dataset_yaml=args.dataset_yaml,
        prediction_dir=args.pred,
        compute_dice=args.dice,
        create_vtk=args.vtk,
        compute_flow=args.flow,
        compute_gi=args.gi,
        create_img_slice=args.img_slice,
        plane_idx=args.plane,
        gi_normalized_csv=args.gi_normalized,
        rotate=args.rotate,
        compute_assd=args.assd,
        split=args.split,
        subject_id=args.subject_id,
        flow_units=args.flow_units,
        out_name=args.out_name,
        grid_spacing=args.grid_spacing,
    )
