"""Cortex boundary metrics and restoration of centrally cropped predictions.

Author : Florian Scalvini
"""
# --- Standard library ---
from copy import deepcopy
from collections.abc import Sequence

# --- Third-party ---
import numpy as np
import torch
import torchio as tio
import vtk
from skimage.measure import marching_cubes
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray


def pad_prediction_to_gt(
    prediction: tio.Image, ground_truth: tio.Image,
    origin_shift_voxels: Sequence[float] | np.ndarray | None = None,
) -> tio.Image:
    """Restore a cropped prediction using its voxel offset in the GT affine.

    Matching voxel axes/spacing and an integer offset inside GT are required.
    An explicit origin_shift_voxels corrects a known stale header in GT voxel
    axes before padding. The input image is not modified. No resampling occurs.
    """
    # Materialize first: loading a lazy file-backed ScalarImage restores its
    # file affine and would otherwise overwrite an in-memory origin correction.
    prediction.load()
    ground_truth.load()
    if not np.allclose(prediction.affine[:3, :3], ground_truth.affine[:3, :3], atol=1e-5):
        raise ValueError('Prediction and GT must have matching voxel axes and spacing')
    if origin_shift_voxels is not None:
        shift = np.asarray(origin_shift_voxels, dtype=float)
        if shift.shape != (3,) or not np.isfinite(shift).all():
            raise ValueError('origin_shift_voxels must contain three finite values')
        prediction = deepcopy(prediction)
        affine = prediction.affine.copy()
        affine[:3, 3] += ground_truth.affine[:3, :3] @ shift
        prediction.affine = affine
    difference = np.array(ground_truth.spatial_shape) - prediction.spatial_shape
    if np.any(difference < 0):
        raise ValueError('Prediction is larger than GT; padding cannot align it')
    if not np.any(difference):
        if not np.allclose(prediction.affine, ground_truth.affine, atol=1e-5):
            raise ValueError('Equal-sized prediction and GT have different affines')
        return prediction
    offset = np.linalg.solve(
        ground_truth.affine[:3, :3],
        prediction.affine[:3, 3] - ground_truth.affine[:3, 3],
    )
    low = np.rint(offset).astype(int)
    if not np.allclose(offset, low, atol=1e-4) or np.any(low < 0) or np.any(low > difference):
        raise ValueError('Prediction affine does not describe an integer crop inside GT')
    high = difference - low
    bounds = tuple(int(v) for pair in zip(low, high) for v in pair)
    padded = tio.Pad(bounds, padding_mode=0)(prediction)
    return padded


def load_labels(path: str, merge_labels_0_1: bool = False) -> tio.LabelMap:
    """Load a NIfTI label map and optionally merge its first two labels."""
    image = tio.ScalarImage(str(path))
    data = image.data
    if data.shape[0] != 1:
        data = torch.argmax(data, dim=0, keepdim=True)
    data = data.long()
    if merge_labels_0_1:
        data = (data - 1).clamp_min(0)
    return tio.LabelMap(tensor=data, affine=image.affine)


def _cortex_mesh(
    mask: np.ndarray, affine: np.ndarray
) -> tuple[vtk.vtkPolyData, np.ndarray]:
    """Build a world-coordinate triangle mesh for a binary cortex mask."""
    # Pad by one background voxel so surfaces touching the image edge close.
    vertices, faces, _, _ = marching_cubes(np.pad(mask.astype(np.float32), 1), level=0.5)
    vertices = (vertices.astype(np.float64) - 1) @ affine[:3, :3].T + affine[:3, 3]
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    connectivity = np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64)
    cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(connectivity.ravel(), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh, vertices[faces]


def _directed_surface_mean(
    triangles: np.ndarray, target: vtk.vtkPolyData
) -> float:
    """Area-weighted three-point quadrature of point-to-triangle distances."""
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    distance = vtk.vtkImplicitPolyDataDistance()
    distance.SetInput(target)
    triangle_means = np.zeros(len(triangles))
    for weights in ((2/3, 1/6, 1/6), (1/6, 2/3, 1/6), (1/6, 1/6, 2/3)):
        samples = np.einsum("v,tvc->tc", weights, triangles)
        triangle_means += np.fromiter(
            (abs(distance.FunctionValue(point)) for point in samples),
            dtype=np.float64, count=len(samples),
        ) / 3
    return float(np.dot(areas, triangle_means) / areas.sum())


def cortex_assd(prediction: tio.Image, ground_truth: tio.Image, cortex_labels: list[int]) -> float:
    """ASSD in mm on the triangulated cortex-label union, including inner surfaces.

    Both masks use unsmoothed marching cubes at 0.5 and the full NIfTI affine.
    Each directed mean approximates the surface-area integral using three
    quadrature points per triangle, with closest points on target triangles.
    ASSD is the arithmetic mean of the two directed means. Both empty returns
    NaN; one empty returns infinity. Inputs must share the restored GT grid.
    """
    if not cortex_labels:
        raise ValueError('At least one cortex label is required')
    if prediction.spatial_shape != ground_truth.spatial_shape or not np.allclose(prediction.affine, ground_truth.affine):
        raise ValueError('Prediction and GT must share the same grid')
    masks = [np.isin(image.data[0].cpu().numpy(), cortex_labels) for image in (prediction, ground_truth)]
    if not any(mask.any() for mask in masks):
        return float('nan')
    if not all(mask.any() for mask in masks):
        return float('inf')
    if np.array_equal(*masks):
        return 0.0
    meshes = [_cortex_mesh(mask, ground_truth.affine) for mask in masks]
    return (_directed_surface_mean(meshes[0][1], meshes[1][0])
            + _directed_surface_mean(meshes[1][1], meshes[0][0])) / 2
