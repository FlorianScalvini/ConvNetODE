"""Load displacement exports as voxel-axis vectors for Jacobian evaluation.

Author : Florian Scalvini
"""
# --- Third-party ---
import nibabel as nib
import numpy as np
import torch
import torchio as tio


def load_voxel_displacement(path: str) -> tio.ScalarImage:
    """Load a displacement field saved by this project, in voxels along the voxel axes.

    The validation step and ``predict.py`` save the pull-back displacement as
    RAS vectors in mm (NIfTI intent 1006, DISPVECT, shape ``(I,J,K,1,3)``).
    They are converted back to components along the voxel axes with the affine.
    """
    nifti = nib.load(str(path))
    if int(nifti.header["intent_code"]) != 1006:
        raise ValueError(f"{path} is not a displacement field saved by this project (NIfTI intent 1006)")
    spatial_units = nifti.header.get_xyzt_units()[0]
    if spatial_units not in ("unknown", "mm"):
        raise ValueError(f"RAS-mm conversion requires an affine in mm, got {spatial_units}")
    # Read raw stored components: SimpleITK may convert DISPVECT RAS to LPS.
    array = nifti.get_fdata(dtype=np.float32)
    if array.ndim == 5 and array.shape[-2:] == (1, 3):
        array = array[..., 0, :]
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"Expected NIfTI shape (I,J,K,3) or (I,J,K,1,3), got {array.shape}")
    data = torch.from_numpy(np.array(array, copy=True)).permute(3, 0, 1, 2).contiguous()
    linear = torch.as_tensor(np.array(nifti.affine[:3, :3]), dtype=data.dtype)
    data = torch.linalg.solve(linear, data.reshape(3, -1)).reshape_as(data)
    return tio.ScalarImage(tensor=data, affine=nifti.affine)
