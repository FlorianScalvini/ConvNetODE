"""Load displacement exports as voxel-axis vectors for Jacobian evaluation.

Author : Florian Scalvini
"""
# --- Third-party ---
import nibabel as nib
import numpy as np
import torch
import torchio as tio


def load_voxel_displacement(path: str, units: str = "auto") -> tio.ScalarImage:
    """Decode this project's RAS-mm DISPVECT exports or legacy voxel vectors.

    Auto selects RAS millimetres for NIfTI intent 1006 (the validation
    export convention), and voxel units otherwise. External exporters with
    different conventions must specify units explicitly:

    * ``voxel``    - components along the voxel axes, in voxels;
    * ``ras_mm``   - world (RAS) vectors in mm, converted with the affine;
    * ``voxel_mm`` - components along the voxel axes, in mm (divided by the
      voxel size of each axis). This is the convention of the baseline
      exports (SVF-LIN, SVF-INT, MLP, NODER, HH; intent 1007).
    """
    if units not in ("auto", "voxel", "ras_mm", "voxel_mm"):
        raise ValueError("Flow units must be auto, voxel, ras_mm, or voxel_mm")
    nifti = nib.load(str(path))
    if units == "auto":
        units = "ras_mm" if int(nifti.header["intent_code"]) == 1006 else "voxel"
    # Read raw stored components: SimpleITK may convert DISPVECT RAS to LPS.
    array = nifti.get_fdata(dtype=np.float32)
    if array.ndim == 5 and array.shape[-2:] == (1, 3):
        array = array[..., 0, :]
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"Expected NIfTI shape (I,J,K,3) or (I,J,K,1,3), got {array.shape}")
    data = torch.from_numpy(np.array(array, copy=True)).permute(3, 0, 1, 2).contiguous()
    if data.ndim != 4 or data.shape[0] != 3:
        raise ValueError(f"Expected a 3-component displacement field, got {tuple(data.shape)}")
    if units == "ras_mm":
        spatial_units = nifti.header.get_xyzt_units()[0]
        if spatial_units not in ("unknown", "mm"):
            raise ValueError(f"RAS-mm conversion requires an affine in mm, got {spatial_units}")
        linear = torch.as_tensor(np.array(nifti.affine[:3, :3]), dtype=data.dtype)
        data = torch.linalg.solve(linear, data.reshape(3, -1)).reshape_as(data)
    elif units == "voxel_mm":
        spacing = np.linalg.norm(np.array(nifti.affine[:3, :3]), axis=0)  # voxel size of each array axis
        data = data / torch.as_tensor(spacing, dtype=data.dtype).view(3, 1, 1, 1)
    return tio.ScalarImage(tensor=data, affine=nifti.affine)
