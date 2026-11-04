"""Run longitudinal registration on one or more JSON-listed sequences.

Example::

    python src/predict.py --dataset data/macaque.yaml \\
        --checkpoint results/macaque/train/run/last_registration.pt

The JSON manifest has the same ``subjects`` / ``sessions`` structure as the
training manifests. Each subject must contain at least two sessions.

Author : Florian Scalvini
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torchio as tio
import yaml

from dataloader.dataloader import SpatioTemporalSequenceDatamoduleJSON
from model.neural_ode import LongitudinalODERegistration
from utils import registration


def parse_args() -> argparse.Namespace:
    """Parse dataset, checkpoint, manifest, output, and device options."""
    parser = argparse.ArgumentParser(
        description="Predict longitudinal registrations from a JSON manifest."
    )
    parser.add_argument("--dataset", required=True, help="Dataset YAML used for training.")
    parser.add_argument(
        "--checkpoint", required=True,
        help="Model weights (.pt saved_registration or Lightning .ckpt).",
    )
    parser.add_argument(
        "--json", dest="manifest", default=None,
        help="Sequence manifest; defaults to predict_json, then val_json from the YAML.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output directory (defaults to results/<name>/predict/<timestamp>).",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device, for example cuda, cuda:0, or cpu.",
    )
    return parser.parse_args()


def _safe_name(value: Any) -> str:
    """Convert a subject identifier into a safe output-directory name."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return name or "sequence"


def _load_weights(model: LongitudinalODERegistration, checkpoint_path: Path) -> None:
    """Load either this project's weights-only file or a Lightning checkpoint."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
        model_weights = {
            key.removeprefix("model."): value
            for key, value in payload.items()
            if key.startswith("model.")
        }
    else:
        model_weights = payload
    if not isinstance(model_weights, dict) or not model_weights:
        raise ValueError(f"No model weights found in checkpoint: {checkpoint_path}")
    model.load_state_dict(model_weights, strict=True)


def _reverse_transform(
    model_shape: tuple[int, int, int],
    crop_shape: tuple[int, int, int],
    original_shape: tuple[int, int, int],
) -> tio.transforms.Compose:
    """Create the validation-style transform back to the original image grid."""
    inverse = []
    if model_shape != crop_shape:
        inverse.append(tio.transforms.Resize(crop_shape))
    if crop_shape != original_shape:
        inverse.append(tio.transforms.CropOrPad(original_shape))
    return tio.transforms.Compose(inverse)


def _save_flow(flow_voxel: torch.Tensor, affine: np.ndarray, path: Path) -> None:
    """Write a voxel flow as an RAS-mm NIfTI displacement vector field."""
    model_linear = torch.as_tensor(affine[:3, :3], dtype=flow_voxel.dtype)
    flow_ras_mm = torch.einsum("rc,cijk->rijk", model_linear, flow_voxel)
    data = flow_ras_mm.permute(1, 2, 3, 0).unsqueeze(3).numpy().astype(
        np.float32, copy=False
    )
    image = nib.Nifti1Image(data, affine)
    image.header.set_intent(1006, name="displacement")
    nib.save(image, str(path))


def _age_tag(age: float) -> str:
    """Format an age for use in a portable output filename."""
    return f"{age:g}".replace("-", "m").replace(".", "p")


def main(args: argparse.Namespace) -> None:
    """Load the model and save warped outputs for every listed sequence."""
    torch.set_float32_matmul_precision("high")

    dataset_config_path = Path(args.dataset).expanduser().resolve()
    with dataset_config_path.open() as stream:
        config = yaml.safe_load(stream)

    root_dir = Path(config["root_dir"]).expanduser().resolve()
    manifest_value = args.manifest or config.get("predict_json") or config.get("val_json")
    if manifest_value is None:
        raise ValueError("Pass --json or define predict_json/val_json in the dataset YAML.")
    manifest_path = Path(manifest_value).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = root_dir / manifest_path
    manifest_path = manifest_path.resolve()

    with manifest_path.open() as stream:
        manifest = json.load(stream)
    subjects = manifest.get("subjects")
    if not isinstance(subjects, list):
        raise ValueError("The JSON manifest must contain a 'subjects' list.")
    included_subjects = [
        subject for subject in subjects
        if len(subject.get("sessions", [])) >= 2
    ]
    if not included_subjects:
        raise ValueError("The JSON manifest contains no sequence with at least two sessions.")

    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path("results") / config["name"] / "predict" / datetime.now().strftime("%y_%m_%d_%H_%M_%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # The datamodule parses, sorts, normalizes, and transforms sequences exactly
    # as it does for validation. Supplying the same manifest for both splits
    # keeps its existing train/validation setup out of the prediction path.
    datamodule = SpatioTemporalSequenceDatamoduleJSON(
        root_dir=str(root_dir) + "/",
        json_path=str(manifest_path),
        json_path_val=str(manifest_path),
        batch_size=1,
        num_workers=args.num_workers,
        size=tuple(config["rsize"]),
        crop=tuple(config["csize"]),
        t0=config["t0"],
        tn=config["tn"],
        merge_labels_0_1=config.get("merge_labels_0_1", False),
    )
    loader = datamodule.val_dataloader()
    prediction_dataset = loader.dataset

    model = LongitudinalODERegistration(
        shape=tuple(config["rsize"]), step_time=0.05
    )
    _load_weights(model, Path(args.checkpoint).expanduser().resolve())
    device = torch.device(args.device)
    model.to(device).eval()

    used_names: set[str] = set()
    with torch.inference_mode():
        for sequence_index, (batch, subject_info) in enumerate(zip(loader, included_subjects)):
            images, _, ages = batch
            images = images.squeeze(0).to(device)
            ages = ages.squeeze(0).to(device)
            model_shape = tuple(images.shape[2:])
            identity_grid = registration.generate_grid3d_tensor(model_shape).unsqueeze(0).to(device)

            phi_trajectory, _, _ = model(
                images[0:1].float(), images[-1:].float(), ages, ages[-1], identity_grid
            )

            requested_name = subject_info.get("subject_id") or subject_info.get("id") or f"sequence_{sequence_index:03d}"
            sequence_name = _safe_name(requested_name)
            if sequence_name in used_names:
                base_name = sequence_name
                suffix = sequence_index
                while sequence_name in used_names:
                    sequence_name = f"{base_name}_{suffix:03d}"
                    suffix += 1
            used_names.add(sequence_name)
            sequence_dir = output_dir / sequence_name
            image_dir = sequence_dir / "images"
            segmentation_dir = sequence_dir / "segmentations"
            flow_dir = sequence_dir / "flows"
            for folder in (image_dir, flow_dir):
                folder.mkdir(parents=True, exist_ok=True)

            sessions = sorted(subject_info["sessions"], key=lambda session: session["age"])
            first_segmentation = sessions[0].get("segmentation")
            initial_segmentation = None
            if first_segmentation:
                # Transform the baseline label with the same crop/resize as the
                # images; TorchIO uses label-safe interpolation for LabelMap.
                segmentation_path = root_dir / first_segmentation.lstrip("/")
                baseline_subject = tio.Subject(
                    image=tio.ScalarImage(str(root_dir / sessions[0]["image"].lstrip("/"))),
                    label=tio.LabelMap(str(segmentation_path)),
                )
                baseline_subject = datamodule.transform(baseline_subject)
                initial_segmentation = baseline_subject.label.data.unsqueeze(0).to(device).float()
                segmentation_dir.mkdir(parents=True, exist_ok=True)

            for time_index, session in enumerate(sessions):
                raw_subject = prediction_dataset.get_subject(sequence_index, time_index)
                original_affine = raw_subject.image.affine
                original_shape = tuple(raw_subject.image.spatial_shape)
                processed_subject = datamodule.transform(raw_subject)
                model_affine = processed_subject.image.affine
                inverse = _reverse_transform(
                    model_shape,
                    tuple(datamodule.transform.transforms[0].target_shape),
                    original_shape,
                )

                phi = phi_trajectory[time_index]
                warped_image = registration.warp_with_phi(images[0:1].float(), phi)
                image_to_save = inverse(
                    tio.ScalarImage(tensor=warped_image.squeeze(0).cpu().float())
                )
                image_to_save.affine = original_affine

                output_stem = f"time_{time_index:03d}_age_{_age_tag(float(session['age']))}"
                image_to_save.save(str(image_dir / f"{output_stem}.nii.gz"))

                if initial_segmentation is not None:
                    warped_segmentation = registration.warp_with_phi(
                        initial_segmentation, phi, mode="nearest"
                    )[:, 0].round().to(torch.int32)
                    segmentation_to_save = inverse(
                        tio.LabelMap(tensor=warped_segmentation.cpu())
                    )
                    segmentation_to_save.affine = original_affine
                    segmentation_to_save.save(
                        str(segmentation_dir / f"{output_stem}.nii.gz")
                    )

                displacement_voxel = registration.phi_to_displacement_voxel(phi)
                _save_flow(
                    displacement_voxel.squeeze(0).cpu(),
                    model_affine,
                    flow_dir / f"{output_stem}.nii.gz",
                )

            print(f"Saved {len(sessions)} time points for {sequence_name} to {sequence_dir}")


if __name__ == "__main__":
    main(parse_args())
