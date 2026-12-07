# Copyright (c) 2025 xDEM developers
# Copyright (c) 2025 Centre National d'Etudes Spatiales (CNES)
#
# This file is part of the xDEM project:
# https://github.com/glaciohack/xdem
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Affine coregistration classes."""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Literal,
    Sequence,
    TypedDict,
    TypeVar,
    cast,
    overload,
)

import affine
import geopandas as gpd
import geoutils as gu
import numpy as np
import pandas as pd
import rasterio as rio
import rasterio.warp  # pylint: disable=unused-import
import scipy.optimize
import scipy.spatial
from geoutils._dispatch import (
    _get_pointcloud_interface,
    _get_raster_interface,
    _is_pointcloud,
    _is_raster,
    is_dask_array,
    is_dask_dataframe,
)
from geoutils._typing import Number
from geoutils.interface.gridding import _grid_pointcloud, _source_support_pixels
from geoutils.multiproc import MultiprocConfig, map_overlap
from geoutils.multiproc.chunked import ChunkedGeoGrid, GeoGrid, normalize_chunks
from geoutils.multiproc.cluster import _map_bounded
from geoutils.multiproc.mparray import _write_multiproc_result
from geoutils.operators.interpolator import Interpolator, _interpn_interpolator
from geoutils.operators.methods import _resampling_operator
from geoutils.operators.neighbours import _compute_resampling_overlap
from geoutils.operators.reducer import Reducer
from geoutils.pointcloud.dataframe import _get_dataframe_attrs, _set_dataframe_attrs
from geoutils.pointcloud.io import (
    _load_pointcloud_rows,
    _resolve_pointcloud_output,
    _stage_pointcloud_partition,
    _write_pointcloud_partitions,
)
from geoutils.pointcloud.las import _point_partition_size
from geoutils.pointcloud.pointcloud import PointCloud
from geoutils.pointcloud.transformation import _cast_multiproc_output
from geoutils.projtools import _affine_matmul
from geoutils.raster import Raster
from geoutils.raster.referencing import _coords
from geoutils.raster.transformation import _reproject_grid_operator, _translate
from geoutils.stats import nmad
from geoutils.uncertainty.error_structure import (
    _prepare_source_errors,
    _source_covariance_matrix,
)
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from xdem._misc import get_progress, import_optional
from xdem._typing import NDArrayf
from xdem.coreg.base import (
    Coreg,
    CoregDict,
    InFitOrBinDict,
    InRandomDict,
    OutAffineDict,
    OutIterativeDict,
    _as_coreg_elevation,
    _bin_or_and_fit_nd,
    _check_coreg_input_families,
    _ols_fit,
    _sample_coreg_inputs,
)
from xdem.fit import _check_fit_rank, index_trimmed

if TYPE_CHECKING:
    from geoutils.pointcloud.base import PointCloudBase
    from geoutils.pointcloud.pointcloud import PointCloudLike
    from geoutils.raster.base import RasterBase, RasterLike

_CorrelationModel = tuple[Callable[..., NDArrayf], float]
_SampledErrors = tuple[NDArrayf | None, _CorrelationModel | None, NDArrayf | None, _CorrelationModel | None]

######################################
# Generic functions for affine methods
######################################


def _check_inputs_bin_before_fit(
    bin_before_fit: bool,
    fit_optimizer: Callable[..., tuple[NDArrayf, Any]] | Literal["ols"] | None,
    bin_sizes: int | dict[str, int | Iterable[float]],
    bin_statistic: Callable[[NDArrayf], np.floating[Any]],
) -> None:
    """
    Check input types of fit or bin_and_fit affine functions.

    :param bin_before_fit: Whether to bin data before fitting the coregistration function.
    :param fit_optimizer: Optimizer for the coregistration.
    :param bin_sizes: Size (if integer) or edges (if iterable) for binning variables later passed in .fit().
    :param bin_statistic: Statistic of central tendency (e.g., mean) to apply during the binning.
    """

    is_ols = isinstance(fit_optimizer, str) and fit_optimizer == "ols"
    if fit_optimizer is not None and not is_ols and not callable(fit_optimizer):
        raise TypeError(
            f"Argument `fit_optimizer` must be a function (callable), 'ols' or None, got {type(fit_optimizer)}."
        )

    if bin_before_fit:
        # Check input types for "bin" to raise user-friendly errors
        if not (
            isinstance(bin_sizes, int)
            or (isinstance(bin_sizes, dict) and all(isinstance(val, (int, Iterable)) for val in bin_sizes.values()))
        ):
            raise TypeError(
                "Argument `bin_sizes` must be an integer, or a dictionary of integers or iterables, got {}.".format(
                    type(bin_sizes)
                )
            )

        if not callable(bin_statistic):
            raise TypeError(f"Argument `bin_statistic` must be a function (callable), got {type(bin_statistic)}.")


def _resolve_fit_minimizer(
    fit_minimizer: Callable[..., Any] | Literal["ols"] | None,
    fit_loss_func: Callable[[NDArrayf], np.floating[Any]] | str,
    linearized: bool,
) -> Callable[..., Any] | Literal["ols"]:
    """Select direct OLS for a linear model and linear loss, or preserve the requested minimizer."""

    # Preserve robust losses by using the iterative solver when no minimizer was explicitly selected
    linear_loss = isinstance(fit_loss_func, str) and fit_loss_func == "linear"
    if fit_minimizer is None:
        if linearized and linear_loss:
            return "ols"
        return scipy.optimize.least_squares

    # Require a callable minimizer or an OLS solve whose model and loss are both linear
    if isinstance(fit_minimizer, str):
        if fit_minimizer != "ols":
            raise ValueError("fit_minimizer must be 'ols', a callable or None.")
        if not linearized:
            raise ValueError("fit_minimizer='ols' requires a linearized LZD or point-to-plane ICP model.")
        if not linear_loss:
            raise ValueError("fit_minimizer='ols' requires fit_loss_func='linear'.")
    elif not callable(fit_minimizer):
        raise TypeError("fit_minimizer must be 'ols', a callable or None.")
    return fit_minimizer


###############################################
# Affine matrix manipulation and transformation
###############################################


def _check_matrix(matrix: NDArrayf, atol: float = 10e-8, warn_failure_reason: bool = False) -> bool:
    """
    Check affine matrix is valid.

    :param matrix: Input affine matrix.
    :param atol: Absolute tolerance for check.
    :param warn_failure_reason: Whether to warn of reason of check failure.

    :return: True or False.
    """
    # Is affine, shape should be 4x4 and last row must be [0, 0, 0, 1]
    is_affine = matrix.shape == (4, 4) and np.allclose(matrix[3], [0, 0, 0, 1], atol=atol)

    # The rotation part should be invertible
    R = matrix[:3, :3]
    is_invertible = abs(np.linalg.det(R)) > atol

    # The matrix should be finite
    is_finite = all(np.isfinite(matrix))

    # Complete validity
    checks = np.array([is_affine, is_invertible, is_finite])
    check_names = ["Not affine shape (4x4 with last row of [0, 0, 0, 1])", "Not invertible", "Not finite"]
    complete_validitiy = all(checks)

    if not complete_validitiy and warn_failure_reason:
        where_fail = np.nonzero(~np.array(checks))[0]
        warnings.warn(
            category=UserWarning, message=f"Validity check failed: {', '.join([check_names[w] for w in where_fail])}."
        )

    return complete_validitiy


def _make_matrix_valid(matrix: NDArrayf) -> NDArrayf:
    """
    Make affine matrix valid given numerical imprecisions.

    :param matrix: Input affine matrix.
    :return: Valid matrix.
    """

    # Copy matrix
    T = np.asarray(matrix).copy()

    # Enforce last row
    T[3, :] = [0, 0, 0, 1]

    # Orthogonalize rotation
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R_ortho = U @ Vt
    # Enforce right-handed system
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1
        R_ortho = U @ Vt
    T[:3, :3] = R_ortho

    return T


def _euler_to_matrix(alpha1: float, alpha2: float, alpha3: float) -> NDArrayf:
    """
    Extrinsic Euler angles to affine matrix.

    :param alpha1: Angle around X in radians.
    :param alpha2: Angle around Y in radians.
    :param alpha3: Angle around Z in radians.

    :return: Rotation matrix.
    """

    def Rx(a: float) -> NDArrayf:
        ca, sa = np.cos(a), np.sin(a)
        return np.array(
            [
                [1, 0, 0],
                [0, ca, -sa],
                [0, sa, ca],
            ]
        )

    def Ry(a: float) -> NDArrayf:
        ca, sa = np.cos(a), np.sin(a)
        return np.array(
            [
                [ca, 0, sa],
                [0, 1, 0],
                [-sa, 0, ca],
            ]
        )

    def Rz(a: float) -> NDArrayf:
        ca, sa = np.cos(a), np.sin(a)
        return np.array(
            [
                [ca, -sa, 0],
                [sa, ca, 0],
                [0, 0, 1],
            ]
        )

    return Rz(alpha3) @ Ry(alpha2) @ Rx(alpha1)


def _matrix_to_euler(rotation_matrix: NDArrayf, atol: float = 10e-8) -> tuple[float, float, float]:
    """
    Affine matrix to extrinsic Euler angles.

    :param rotation_matrix: Rotation matrix.

    :return: Euler extrinsic angles in radians (rotations about X, Y and Z).
    """

    if not np.allclose(rotation_matrix.T @ rotation_matrix, np.eye(3), atol=atol):
        raise ValueError("Matrix is not orthogonal")

    if abs(rotation_matrix[2, 0]) < 1 - atol:
        beta = -np.arcsin(rotation_matrix[2, 0])
        cb = np.cos(beta)

        alpha = np.arctan2(rotation_matrix[2, 1] / cb, rotation_matrix[2, 2] / cb)
        gamma = np.arctan2(rotation_matrix[1, 0] / cb, rotation_matrix[0, 0] / cb)

    # Gimbal lock
    else:
        beta = np.pi / 2 if rotation_matrix[2, 0] <= -1 else -np.pi / 2
        alpha = 0.0
        gamma = np.arctan2(-rotation_matrix[0, 1], rotation_matrix[1, 1])

    return float(alpha), float(beta), float(gamma)


def matrix_from_translations_rotations(
    t1: float = 0.0,
    t2: float = 0.0,
    t3: float = 0.0,
    alpha1: float = 0.0,
    alpha2: float = 0.0,
    alpha3: float = 0.0,
    use_degrees: bool = True,
) -> NDArrayf:
    """
    Build rigid affine matrix based on 3 translations (unit of coordinates) and 3 rotations (degrees or radians).

    The euler rotations use the extrinsic convention.

    :param t1: Translation in the X (west-east) direction (unit of coordinates).
    :param t2: Translation in the Y (south-north) direction (unit of coordinates).
    :param t3: Translation in the Z (vertical) direction (unit of DEM).
    :param alpha1: Rotation around the X (west-east) direction.
    :param alpha2: Rotation around the Y (south-north) direction.
    :param alpha3: Rotation around the Z (vertical) direction.
    :param use_degrees: Whether to use degrees for input rotations, otherwise radians.

    :raises ValueError: If the given translation or rotations contained invalid values.

    :return: Rigid affine matrix of transformation.
    """

    # Initialize diagonal matrix
    matrix = np.eye(4)
    # Convert euler angles to rotation matrix
    e = np.array([alpha1, alpha2, alpha3])
    # If angles were given in degrees
    if use_degrees:
        e = np.deg2rad(e)
    rot_matrix = _euler_to_matrix(alpha1=e[0], alpha2=e[1], alpha3=e[2])

    # Add rotation matrix, and translations
    matrix[0:3, 0:3] = rot_matrix
    matrix[:3, 3] = [t1, t2, t3]

    return matrix


def translations_rotations_from_matrix(
    matrix: NDArrayf, return_degrees: bool = True
) -> tuple[float, float, float, float, float, float]:
    """
    Extract 3 translations (unit of coordinates) and 3 rotations (degrees or radians) from rigid affine matrix.

    The extracted euler rotations use the extrinsic convention.

    :param matrix: Rigid affine matrix of transformation.
    :param return_degrees: Whether to return rotations in degrees, otherwise radians.

    :return: Translations in the X, Y and Z direction and rotations around the X, Y and Z directions.
    """

    # Extract translations
    t1, t2, t3 = matrix[:3, 3]

    # Get rotations from affine matrix
    rots = _matrix_to_euler(matrix[:3, :3])
    if return_degrees:
        rots = np.rad2deg(np.array(rots))

    # Extract rotations
    alpha1, alpha2, alpha3 = rots

    return t1, t2, t3, alpha1, alpha2, alpha3


def invert_matrix(matrix: NDArrayf, atol: float = 10e-8) -> NDArrayf:
    """
    Invert a transformation matrix.

    :param matrix: Affine transformation matrix.

    :return: Inverted transformation matrix.
    """

    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=atol):
        raise ValueError("Not affine")

    R = matrix[:3, :3]
    t = matrix[:3, 3]

    if not np.allclose(R.T @ R, np.eye(3), atol=atol):
        raise ValueError("Not a rigid transform")

    # Make valid before inversion
    valid_matrix = _make_matrix_valid(matrix)

    R = valid_matrix[:3, :3]
    t = valid_matrix[:3, 3]

    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t

    return Tinv


def _apply_matrix_pts_mat(
    mat: NDArrayf,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    invert: bool = False,
) -> NDArrayf:
    """Apply matrix to points as a 3D array with 3D array output (to improve speed in some functions)."""

    # Invert matrix if required
    if invert:
        matrix = invert_matrix(matrix)

    # First, get 4xN array, adding a column of ones for translations during matrix multiplication
    points = np.concatenate((mat, np.ones((1, mat.shape[1]))))

    # Temporarily subtract centroid coordinates
    if centroid is not None:
        points[:3, :] -= np.array(centroid)[:, None]

    # Transform using matrix multiplication, and get only the first three columns
    transformed_points = (matrix @ points)[:3, :]

    # Add back centroid coordinates
    if centroid is not None:
        transformed_points += np.array(centroid)[:, None]

    return transformed_points


def _apply_matrix_pts_arr(
    x: NDArrayf,
    y: NDArrayf,
    z: NDArrayf,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    invert: bool = False,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """Apply matrix to points as arrays with array outputs (to improve speed in some functions)."""

    transformed = _apply_matrix_pts_mat(np.vstack((x, y, z)), matrix, centroid=centroid, invert=invert)
    return transformed[0], transformed[1], transformed[2]


def _apply_matrix_pts(
    epc: gpd.GeoDataFrame,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    z_name: str = "z",
) -> gpd.GeoDataFrame:
    """
    Apply a 3D affine transformation matrix to a 3D elevation point cloud.

    :param epc: Elevation point cloud.
    :param matrix: Affine (4x4) transformation matrix to apply to the DEM.
    :param invert: Whether to invert the transformation matrix.
    :param centroid: The X/Y/Z transformation centroid. Irrelevant for pure translations.
        Defaults to the midpoint (Z=0).
    :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.

    :return: Transformed elevation point cloud.
    """

    # Apply transformation to X/Y/Z arrays
    tx, ty, tz = _apply_matrix_pts_arr(
        x=epc.geometry.x.values,
        y=epc.geometry.y.values,
        z=epc[z_name].values,
        matrix=matrix,
        centroid=centroid,
        invert=invert,
    )

    # Preserve auxiliary columns and the row index while updating only geometry and elevation
    transformed_epc = epc.copy()
    transformed_epc[z_name] = tz
    transformed_epc.geometry = gpd.points_from_xy(x=tx, y=ty, crs=epc.crs)

    return transformed_epc


def _apply_matrix_pts_block(
    frame: gpd.GeoDataFrame, matrix: NDArrayf, centroid: tuple[float, float, float] | None, data_name: str | None
) -> gpd.GeoDataFrame:
    """Apply an affine transform to a point partition (chunk)."""

    if data_name is not None:
        return _apply_matrix_pts(frame, matrix, centroid=centroid, z_name=data_name)
    if frame.empty:
        return frame.copy()

    # Read and transform elevations stored in the point geometry
    x, y, z = PointCloud(frame, data_name=None).to_xyz()
    x, y, z = _apply_matrix_pts_arr(x, y, z, matrix=matrix, centroid=centroid)

    # Replace the 3D geometry without changing other columns
    result = frame.copy()
    result.geometry = gpd.points_from_xy(x, y, z, crs=frame.crs)
    return result


def _wrapper_multiproc_apply_matrix_pts_block(
    partition: Any,
    start: int,
    count: int,
    data_name: str | None,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None,
    filename: Path,
) -> Path:
    """Read and apply affine transform to a point partition, then save it with the GeoUtils partition writer."""

    # Read only the worker's rows, including auxiliary attributes
    if isinstance(partition, gpd.GeoDataFrame):
        frame = partition
    else:
        source = _get_pointcloud_interface(partition)
        if source._is_xr:
            frame = source._dataset.compute().pc.to_geoutils().gdf
        else:
            frame = _load_pointcloud_rows(source, start, count)
    transformed = _apply_matrix_pts_block(frame, matrix, centroid, data_name)
    return _stage_pointcloud_partition(transformed, filename)


def _multiproc_apply_matrix_pointcloud(
    source: PointCloudBase,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None,
    mp_config: MultiprocConfig,
) -> Any:
    """Apply an affine transform to a point cloud by partition (chunk), writing to file with multiprocessing."""

    # 1/ Prepare point partitions
    chunks = _point_partition_size(mp_config)
    if chunks <= 0:
        raise ValueError("Point cloud chunks must be a strictly positive integer.")
    output_filename, driver = _resolve_pointcloud_output(
        mp_config.outfile,
        mp_config.driver,
        supported_drivers=("GPKG", "LAS", "LAZ", "PARQUET"),
        operation_name="apply_matrix()",
    )
    output_filename.parent.mkdir(parents=True, exist_ok=True)
    data_name = source.data_name
    if source._is_xr and source._dataset.attrs.get("geometry_z"):
        data_name = None

    # 2/ Transform and write point partitions
    with TemporaryDirectory(prefix=".xdem-apply-matrix-", dir=output_filename.parent) as directory:

        def partitions() -> Iterable[tuple[Any, ...]]:
            """Yield source row slices without loading the complete point cloud."""
            for index, start in enumerate(range(0, max(source.point_count, 1), chunks)):
                count = min(chunks, source.point_count - start)
                if source._is_xr:
                    partition = source._dataset.isel({source._dataset.dims[0]: slice(start, start + count)})
                elif source.is_loaded:
                    partition = source._dataset.iloc[start : start + count]
                else:
                    partition = source
                yield partition, start, count, data_name, matrix, centroid, Path(directory) / f"points_{index}.pkl"

        results = _map_bounded(mp_config.cluster, _wrapper_multiproc_apply_matrix_pts_block, partitions())
        output = _write_pointcloud_partitions(
            output_filename,
            (filename for _, filename in results),
            driver=driver,
            data_name=data_name,
            geometry_type="Point Z" if data_name is None else "Point",
            las_elevation_column=data_name,
        )

    # 3/ Construct the point output
    if not source._is_xr:
        return _cast_multiproc_output(source, output)
    result = gu.open_pointcloud(output.name, data_name=output.data_name, columns="all", as_object_type="dataarray")
    if result.dims != source._dataset.dims:
        result = result.rename({result.dims[0]: source._dataset.dims[0]})
    result.attrs.update(source._dataset.attrs)
    for name in result.coords:
        if name in source._dataset.coords:
            result.coords[name].attrs = source._dataset.coords[name].attrs.copy()
    return result


def _apply_matrix_pointcloud(
    source: PointCloudBase,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    mp_config: MultiprocConfig | None = None,
) -> Any:
    """Apply affine transform to an elevation point cloud."""

    # 1/ Check inputs
    if mp_config is not None and source._is_dask:
        raise ValueError("Cannot use multiprocessing and Dask simultaneously. Remove mp_config for Dask inputs.")

    # 2/ Run depending on chunked execution
    # 2.1/ Multiprocessing (early return, as writes to file)
    if mp_config is not None:
        return _multiproc_apply_matrix_pointcloud(source, matrix, centroid, mp_config)

    # 2.2/ Dask
    if source._is_dask:
        # If points use Xarray accessor
        if source._is_xr:
            import_optional("dask")
            import dask.array as da

            x, y, z = source.to_xyz()
            points = da.stack((x, y, z)).rechunk({0: 3})
            dtype = np.result_type(points.dtype, matrix.dtype, float)
            transformed = da.map_blocks(
                _apply_matrix_pts_mat,
                points,
                matrix=matrix,
                centroid=centroid,
                dtype=dtype,
                meta=np.empty((0, 0), dtype=dtype),
            )
        # If points use GeoPandas accessor
        else:
            frame = source._dataset
            meta = _apply_matrix_pts_block(frame._meta, matrix, centroid, source.data_name)
            result = frame.map_partitions(_apply_matrix_pts_block, matrix, centroid, source.data_name, meta=meta)

    # 2.3/ In-memory
    else:
        if source._is_xr:
            x, y, z = source.to_xyz()
            transformed = _apply_matrix_pts_mat(np.stack((x, y, z)), matrix, centroid)
        else:
            result = _apply_matrix_pts_block(source._dataset, matrix, centroid, source.data_name)

    # 3/ Build output
    # If Xarray point input
    if source._is_xr:
        result = source.copy(new_array=transformed[2])
        coordinates = {
            name: source._dataset.coords[name].variable.copy(data=values)
            for name, values in zip(("x", "y"), transformed[:2])
        }
        return result.assign_coords(coordinates)

    # If GeoPandas point input
    output = source._cast_pointcloud_output(result)
    if source.data_name is None and is_dask_dataframe(output):
        # Geometry elevations remain three-dimensional after transformation
        attributes = {**_get_dataframe_attrs(output), "geometry_type": "Point Z"}
        _set_dataframe_attrs(output, attributes)
    return output


def _iterate_affine_regrid_small_rotations(
    dem: NDArrayf,
    transform: rio.transform.Affine,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    grid_meta: dict[str, Any] | None = None,
) -> tuple[NDArrayf, rio.transform.Affine]:
    """
    Iterative process to find the best reprojection of affine transformation for small rotations.

    Faster than regridding point cloud by triangulation of points (for instance with scipy.interpolate.griddata).
    """

    # First, we locate destination pixel centers using global indices (for identical calculations across chunks)
    out_transform = transform if out_transform is None else out_transform
    out_shape = (dem.shape[0], dem.shape[1]) if out_shape is None else out_shape
    grid_meta = {} if grid_meta is None else grid_meta
    src_offset = grid_meta.get("src_offset", (0, 0))
    dst_offset = grid_meta.get("dst_offset", (0, 0))
    # Start with full array of X/Y regular coordinates (subset during iterations to improve computational efficiency)
    rows, columns = np.indices(out_shape)
    x, y = _affine_matmul(
        grid_meta.get("global_dst_transform", out_transform),
        (columns.ravel() + dst_offset[1] + 0.5, rows.ravel() + dst_offset[0] + 0.5),
    )
    source_inverse = ~grid_meta.get("global_src_transform", transform)

    # We need to find the elevation Z of a transformed DEM at the exact grid coordinates X,Y
    # Which means we need to find coordinates X',Y',Z' of the original DEM that, after the exact affine transform,
    # fall exactly on regular X,Y coordinates

    # 1/ The elevation of the original DEM, Z', is simply a 2D interpolator function of X',Y' (bilinear, typically)
    # (We create the interpolator only once here for computational speed, instead of using Raster.interp_points)
    z_interp = _interpn_interpolator(
        points=(np.arange(dem.shape[0]) + src_offset[0], np.arange(dem.shape[1]) + src_offset[1]),
        values=dem,
        method=resampling,
        nodata_propagation="propagate",
        bounds_error=False,
    )

    # 2/ As a first guess of a transformed DEM elevation Z near the grid coordinates, we initialize with the elevations
    # of a horizontal plane halfway through the source elevation range

    # OLD METHOD
    # (Longest step computationally)
    # with warnings.catch_warnings():
    #     warnings.filterwarnings("ignore", category=UserWarning, message="Geometry is in a geographic CRS.*")
    #     nearest = gpd.sjoin_nearest(epc, trans_epc)
    #
    # # In case several points are found at exactly the same distance, take the mean of their elevations
    # new_z = nearest.groupby(by=nearest.index)["z_left"].mean().values

    # NEW METHOD: Use a horizontal plane instead of searching for a nearest neighbour,
    # so the first guess is defined even outside the source grid
    z_range = grid_meta.get("z_range")
    zmin, zmax = _zmin_zmax(dem) if z_range is None else z_range
    center = np.zeros(3) if centroid is None else np.asarray(centroid)
    inverse = invert_matrix(matrix)
    if abs(inverse[2, 2]) < np.finfo(float).eps:
        raise ValueError("Iterative regridding requires a surface that is not vertical.")
    new_z = (
        center[2]
        + (
            (zmin + zmax) / 2
            - center[2]
            - inverse[2, 0] * (x - center[0])
            - inverse[2, 1] * (y - center[1])
            - inverse[2, 3]
        )
        / inverse[2, 2]
    )

    # 3/ We then iterate between two steps until convergence:
    # a/ Use the Z guess to derive invert affine transform X',Y' coordinates for the original DEM,
    # b/ Interpolate Z' at new coordinates X',Y' on the original DEM, and apply affine transform to get updated Z guess

    # Initialize output z array, and array to store points that have converged
    zfinal = np.full(len(x), np.nan, dtype=dem.dtype)
    ind_converged = np.zeros(len(x), dtype=bool)

    # For small rotations, and large DEMs (elevation range smaller than the DEM extent), this converges fast
    max_niter = 20  # Maximum iteration number
    niter_check = 5  # Number of iterations between residual checks
    tolerance = 10 ** (-4)  # Tolerance in X/Y relative to resolution of X/Y
    res_x = np.hypot(transform.a, transform.d)  # Resolution in X
    res_y = np.hypot(transform.b, transform.e)  # Resolution in Y
    niter = 1  # Starting iteration
    while niter < max_niter:
        # Invert X,Y (exact grid coordinates) with Z guess to find X',Y' coordinates on original DEM
        tx, ty = _apply_matrix_pts_arr(x=x, y=y, z=new_z, matrix=matrix, invert=True, centroid=centroid)[:2]

        # Interpolate original DEM at X', Y' to get Z', and convert to point cloud
        source_columns, source_rows = _affine_matmul(source_inverse, (tx, ty))
        query_rows, query_columns = source_rows - 0.5, source_columns - 0.5
        if niter == 1:
            # Seed outside-source guesses with edge elevations before checking the actual source domain
            query_rows = np.clip(query_rows, src_offset[0], src_offset[0] + dem.shape[0] - 1)
            query_columns = np.clip(query_columns, src_offset[1], src_offset[1] + dem.shape[1] - 1)
            seed_clipped = (source_rows - 0.5 != query_rows) | (source_columns - 0.5 != query_columns)
        tz = z_interp((query_rows, query_columns))

        # Transform to see if we fall back on our feet (on the regular grid), or if we need to iterate more
        x0, y0, z0 = _apply_matrix_pts_arr(x=tx, y=ty, z=tz, matrix=matrix, centroid=centroid)

        zfinal[~ind_converged] = z0

        # Only check residuals after first iteration (to remove NaNs) then every 5 iterations to reduce computing time
        if niter == 1 or niter % niter_check == 0:
            # Compute difference between exact grid coordinates and current coordinates, and stop if tolerance reached
            diff_x = x0 - x
            diff_y = y0 - y

            logging.debug(
                "Residual check at iteration number %d:\n    Mean diff x: %f\n    Mean diff y: %f",
                niter,
                np.mean(np.abs(diff_x[np.isfinite(diff_x)])) if np.any(np.isfinite(diff_x)) else np.nan,
                np.mean(np.abs(diff_y[np.isfinite(diff_y)])) if np.any(np.isfinite(diff_y)) else np.nan,
            )

            # Get index of points below tolerance in both X/Y for this subsample (all points before convergence update)
            # Nodata values are considered having converged
            subind_diff_x = np.logical_or(np.abs(diff_x) < (tolerance * res_x), ~np.isfinite(diff_x))
            subind_diff_y = np.logical_or(np.abs(diff_y) < (tolerance * res_y), ~np.isfinite(diff_y))
            subind_converged = np.logical_and(subind_diff_x, subind_diff_y)
            if niter == 1:
                # Check clipped seeds at their actual source coordinates before accepting convergence
                subind_converged &= ~seed_clipped

            logging.debug(
                "    Points not within tolerance: %d for X; %d for Y",
                np.count_nonzero(~subind_diff_x),
                np.count_nonzero(~subind_diff_y),
            )

            # If all points left are below convergence, update Z one final time and stop here
            if all(subind_converged):
                zfinal[~ind_converged] = z0
                break
            # Otherwise, save Z for new converged points and keep only not converged in next iterations (for speed)
            else:
                zfinal[~ind_converged] = z0
                x = x[~subind_converged]
                y = y[~subind_converged]
                z0 = z0[~subind_converged]

            # Otherwise, for this check, update convergence status for points not having converged yet
            ind_converged[~ind_converged] = subind_converged

        # If another iteration is required, update Z guess and increment
        new_z = z0
        niter += 1

    # 4/ Write the regular-grid point cloud back into a raster
    return zfinal.reshape(out_shape), out_transform


def _apply_matrix_rst(
    dem: NDArrayf,
    transform: rio.transform.Affine,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resampling: str | Interpolator | Reducer = "linear",
    force_regrid_method: Literal["iterative", "griddata"] | None = None,
    gridding_options: Mapping[str, Any] | None = None,
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    grid_meta: dict[str, Any] | None = None,
) -> tuple[NDArrayf, rio.transform.Affine]:
    """
    Apply a 3D affine transformation matrix to a 2.5D DEM.

    See details in description of apply_matrix().

    :param dem: DEM to transform.
    :param transform: Geotransform of the DEM.
    :param matrix: Affine (4x4) transformation matrix to apply to the DEM.
    :param invert: Whether to invert the transformation matrix.
    :param centroid: The X/Y/Z transformation centroid. Irrelevant for pure translations.
        Defaults to the midpoint (Z=0).
    :param resampling: GeoUtils interpolation or gridding method name, or an Interpolator/Reducer object.
    :param gridding_options: Additional options passed to GeoUtils gridding.
    :param force_regrid_method: Force re-gridding method to convert 3D point cloud to 2.5 DEM, only for testing.
    :param out_transform: Destination grid transform. Defaults to the input grid for rotations, or the translated
        grid for translations.
    :param out_shape: Destination rows and columns. Defaults to the input shape.
    :param grid_meta: Global grid coordinates and elevation range shared by chunked calculations.

    :returns: Transformed DEM, Transform.
    """

    # Validate destination dimensions before any resampling
    out_shape = (dem.shape[0], dem.shape[1]) if out_shape is None else out_shape
    if len(out_shape) != 2 or any(not isinstance(size, (int, np.integer)) or size <= 0 for size in out_shape):
        raise ValueError("'out_shape' must contain two positive integers.")
    dem = np.asarray(np.ma.filled(np.ma.asarray(dem, dtype=np.result_type(dem.dtype, np.float32)), np.nan))

    # Invert matrix if required
    if invert:
        matrix = invert_matrix(matrix)

    # Check DEM has valid values
    if np.count_nonzero(np.isfinite(dem)) == 0:
        raise ValueError("Input DEM has all nans.")

    shift_z_only_matrix = np.diag(np.ones(4, float))
    shift_z_only_matrix[2, 3] = matrix[2, 3]

    shift_only_matrix = np.diag(np.ones(4, float))
    shift_only_matrix[:3, 3] = matrix[:3, 3]

    # 1/ Check if the matrix only contains a Z correction, in that case only shift the DEM values by the vertical shift
    if (
        np.array_equal(shift_z_only_matrix, matrix)
        and force_regrid_method is None
        and out_shape == dem.shape
        and (out_transform is None or out_transform == transform)
    ):
        return dem + matrix[2, 3], transform

    # 2/ Check if the matrix contains only translations, in that case only shift the DEM only by translation
    if np.array_equal(shift_only_matrix, matrix) and force_regrid_method is None:
        new_transform = _translate(transform, xoff=matrix[0, 3], yoff=matrix[1, 3])
        new_dem = dem + matrix[2, 3]

        # Reproject onto a different output grid with GeoUtils
        if out_shape != dem.shape or (out_transform is not None and out_transform != new_transform):
            out_transform = new_transform if out_transform is None else out_transform
            new_dem = _reproject_grid_operator(
                new_dem,
                src_transform=new_transform,
                src_crs=None,
                dst_transform=out_transform,
                dst_crs=None,
                dst_shape=out_shape,
                operator=_resampling_operator(resampling),
                source_nodata=np.nan,
                nodata_propagation="nearest",
            )
            new_transform = out_transform
        return new_dem, new_transform

    # 3/ If matrix contains only small rotations (less than 20 degrees), use the fast iterative reprojection
    rotations = translations_rotations_from_matrix(matrix)[3:]
    if all(np.abs(rot) < 20 for rot in rotations) and force_regrid_method is None or force_regrid_method == "iterative":
        new_dem, transform = _iterate_affine_regrid_small_rotations(
            dem=dem,
            transform=transform,
            matrix=matrix,
            centroid=centroid,
            resampling=cast(Literal["nearest", "linear", "cubic", "quintic"], resampling),
            out_transform=out_transform,
            out_shape=out_shape,
            grid_meta=grid_meta,
        )
        return new_dem, transform

    # 4/ Otherwise, we grid the transformed point cloud
    # Convert DEM to elevation point cloud, keeping all exact grid coordinates X/Y even for NaNs
    dem_rst = gu.Raster.from_array(dem, transform=transform, crs=None, nodata=99999)
    epc = dem_rst.to_pointcloud(data_name="z").gdf
    trans_epc = _apply_matrix_pts(epc, matrix=matrix, centroid=centroid)

    out_transform = transform if out_transform is None else out_transform
    new_dem = _grid_pointcloud(
        trans_epc,
        grid_coords=_coords(out_transform, out_shape, grid=False),
        data_name="z",
        resampling=resampling,
        grid_res=(abs(out_transform.a), abs(out_transform.e)),
        **dict(gridding_options or {}),
    )[0]

    return new_dem, out_transform


############################################################
# Affine transforms for raster chunks and point partitions
############################################################


def _zmin_zmax(arr: NDArrayf) -> tuple[float, float]:
    """Calculate min/max elevation in a source chunk."""

    values = np.ma.asarray(arr)
    values = values.compressed()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    return float(values.min()), float(values.max())


def _wrapper_multiproc_zmin_zmax_per_block(rst: RasterBase | NDArrayf, tile_idx: dict[str, int]) -> tuple[float, float]:
    """Extract altitude min and max in a block, for multiprocessing."""
    if isinstance(rst, np.ndarray):
        return _zmin_zmax(rst)
    rst_block = rst.icrop((tile_idx["xs"], tile_idx["ys"], tile_idx["xe"], tile_idx["ye"]))
    return _zmin_zmax(_get_raster_interface(rst_block).data)


def _delayed_zmin_zmax(arr_chunk: NDArrayf) -> tuple[float, float]:
    """Extract altitude min and max in a block for Dask."""
    return _zmin_zmax(arr_chunk)


def _build_geotiling_and_meta_apply_matrix(
    src_geotiling: ChunkedGeoGrid,
    dst_geotiling: ChunkedGeoGrid,
    elevation_bounds: list[tuple[float, float]],
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    resampling: str | Interpolator | Reducer = "linear",
    force_regrid_method: Literal["iterative", "griddata"] | None = None,
    gridding_options: Mapping[str, Any] | None = None,
) -> tuple[list[list[int]], list[tuple[dict[str, Any], list[dict[str, int]]]]]:
    """
    Map destination chunks to source chunks using their transformed elevation bounds.

    Each source chunk bounds a 3D box (xmin/xmax, ymin/ymax and zmin/zmax). We transform the 8 corners of that 3D
    box to ensure we cover any transformation that could happen within the chunk.

    This requires a first quick pass reading zmax/zmin in each chunk (so not entirely "lazy", although the computation
    of the result is).

    Other than these steps, this function has similar logic than chunk mapping for reproject() in GeoUtils.
    """

    from shapely.geometry import MultiPoint, Polygon
    from shapely.strtree import STRtree

    # 1/ Get bounds of source tiles after the affine transform at both elevation extremes
    src_block_ids = src_geotiling.get_block_locations()
    src_boxes = []
    for block_id, (zmin, zmax) in zip(src_block_ids, elevation_bounds):
        block = GeoGrid(
            _affine_matmul(src_geotiling.grid.transform, affine.Affine.translation(block_id["xs"], block_id["ys"])),
            (block_id["ye"] - block_id["ys"], block_id["xe"] - block_id["xs"]),
            src_geotiling.grid.crs,
        )
        if not np.isfinite(zmin):
            src_boxes.append(Polygon())
            continue
        columns = np.array([0, block.width, block.width, 0])
        rows = np.array([0, 0, block.height, block.height])
        xx, yy = _affine_matmul(block.transform, (columns, rows))
        corners = np.vstack((np.tile(xx, 2), np.tile(yy, 2), np.repeat([zmin, zmax], 4)))
        moved = _apply_matrix_pts_mat(corners, matrix=matrix, centroid=centroid)
        src_boxes.append(MultiPoint(moved[:2].T).convex_hull)

    # 2/ Get bounds of tiles in CRS of destination array, with an interpolation buffer for destination ones to ensure
    # overlap, then map indexes of source blocks that intersect a given destination block
    tree = STRtree(src_boxes)
    if force_regrid_method == "griddata":
        options = dict(gridding_options or {})
        depth = _source_support_pixels(
            dst_geotiling.grid,
            resampling=resampling,
            radius=options.get("radius", 1.0),
            nodata_handling=options.get("nodata_handling"),
        )
    else:
        depth = _compute_resampling_overlap(resampling)
    dst_block_geogrids = [
        GeoGrid(
            _affine_matmul(dst_geotiling.grid.transform, affine.Affine.translation(block["xs"], block["ys"])),
            (block["ye"] - block["ys"], block["xe"] - block["xs"]),
            dst_geotiling.grid.crs,
        )
        for block in dst_geotiling.get_block_locations()
    ]
    # Build mapping: for each destination box, list intersecting source indices
    dest2source = []
    row_edges = np.cumsum((0, *src_geotiling.chunks[0]))
    column_edges = np.cumsum((0, *src_geotiling.chunks[1]))
    for block in dst_block_geogrids:
        columns = np.array([0, block.width, block.width, 0])
        rows = np.array([0, 0, block.height, block.height])
        xx, yy = _affine_matmul(block.transform, (columns, rows))
        # Adjacent source cells can contribute even when their centers fall just outside the output block
        if np.isfinite(depth):
            footprint = Polygon(zip(xx, yy)).buffer(depth * max(block.res))
            indices = sorted(int(index) for index in tree.query(footprint, predicate="intersects"))
        else:
            # An unbounded point neighborhood must search every source chunk
            indices = [index for index, footprint in enumerate(src_boxes) if not footprint.is_empty]
        if indices and np.isfinite(depth):
            # Read a rectangle around the contributors, including the interpolation buffer on every side
            selected = [src_block_ids[index] for index in indices]
            xs = min(block_id["xs"] for block_id in selected) - depth
            xe = max(block_id["xe"] for block_id in selected) + depth
            ys = min(block_id["ys"] for block_id in selected) - depth
            ye = max(block_id["ye"] for block_id in selected) + depth
            # Locate intersecting source rows and columns without scanning every source block
            first_row = max(0, int(np.searchsorted(row_edges, ys, side="right")) - 1)
            last_row = min(len(row_edges) - 1, int(np.searchsorted(row_edges, ye, side="left")))
            first_column = max(0, int(np.searchsorted(column_edges, xs, side="right")) - 1)
            last_column = min(len(column_edges) - 1, int(np.searchsorted(column_edges, xe, side="left")))
            indices = [
                src_geotiling.flat_block_index((row, column))
                for row in range(first_row, last_row)
                for column in range(first_column, last_column)
            ]
        dest2source.append(indices)

    # 3/ To reconstruct a square source array during chunked reprojection, we need to derive the combined shape and
    # transform of each tuples of source blocks
    finite_bounds = np.asarray(elevation_bounds)
    finite_bounds = finite_bounds[np.isfinite(finite_bounds)]
    z_range = (float(finite_bounds.min()), float(finite_bounds.max())) if finite_bounds.size else (0.0, 0.0)
    meta_params = []
    for indices, destination, dst_id in zip(dest2source, dst_block_geogrids, dst_geotiling.get_block_locations()):
        if indices:
            selected = [src_block_ids[index] for index in indices]
            src_offset = (min(block["ys"] for block in selected), min(block["xs"] for block in selected))
            src_end = (max(block["ye"] for block in selected), max(block["xe"] for block in selected))
            combined = {"src_shape": (src_end[0] - src_offset[0], src_end[1] - src_offset[1])}
            relative = [
                {
                    "rys": block["ys"] - src_offset[0],
                    "rye": block["ye"] - src_offset[0],
                    "rxs": block["xs"] - src_offset[1],
                    "rxe": block["xe"] - src_offset[1],
                }
                for block in selected
            ]
            combined["src_transform"] = tuple(
                _affine_matmul(src_geotiling.grid.transform, affine.Affine.translation(*src_offset[::-1]))
            )
        else:
            combined, relative, src_offset = {}, [], (0, 0)
        # Append dst shape/transform to metadata
        combined.update(
            dst_shape=destination.shape,
            dst_transform=destination.transform,
            global_src_transform=src_geotiling.grid.transform,
            global_dst_transform=dst_geotiling.grid.transform,
            src_offset=src_offset,
            dst_offset=(dst_id["ys"], dst_id["xs"]),
            z_range=z_range,
        )
        meta_params.append((combined, relative))
    return dest2source, meta_params


def _apply_matrix_per_block(
    *src_arrs: NDArrayf,
    block_ids: list[dict[str, int]],
    combined_meta: dict[str, Any],
    src_nodata: int | float | None,
    output_dtype: Any,
    **kwargs: Any,
) -> NDArrayf:
    """
    Apply affine transform per destination block (also rebuilds a square array from intersecting source blocks).
    """

    # If no source chunk intersects, we return a chunk of destination nodata values
    dst_shape = combined_meta["dst_shape"]
    if len(src_arrs) == 0:
        return np.full(dst_shape, np.nan, dtype=output_dtype)

    # First, we build an empty array with the combined shape, only with nodata values
    working_dtype = np.result_type(src_arrs[0].dtype, np.float32)
    comb_src_arr = np.full(combined_meta["src_shape"], np.nan, dtype=working_dtype)
    # Then fill it with the source chunks values
    for arr, bid in zip(src_arrs, block_ids):
        values = np.asarray(np.ma.getdata(arr), dtype=working_dtype).copy()
        invalid = np.ma.getmaskarray(arr) | ~np.isfinite(values)
        if src_nodata is not None:
            invalid |= values == src_nodata
        values[invalid] = np.nan
        comb_src_arr[bid["rys"] : bid["rye"], bid["rxs"] : bid["rxe"]] = values
    if not np.any(np.isfinite(comb_src_arr)):
        return np.full(dst_shape, np.nan, dtype=output_dtype)

    # Apply matrix directly on the destination grid
    dst_arr, _ = _apply_matrix_rst(
        dem=comb_src_arr,
        transform=affine.Affine(*combined_meta["src_transform"]),
        out_transform=combined_meta["dst_transform"],
        out_shape=dst_shape,
        grid_meta=combined_meta,
        **kwargs,
    )
    return np.asarray(dst_arr, dtype=output_dtype)


def _wrapper_multiproc_apply_matrix_per_block(
    rst: RasterBase | None,
    src_block_ids: Mapping[int, dict[str, int]],
    dst_block_id: dict[str, int],
    idx_d2s: list[int],
    block_ids: list[dict[str, int]],
    combined_meta: dict[str, Any],
    source_arrays: tuple[NDArrayf, ...] | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, tuple[int, int, int, int]]:
    """Wrapper of affine transform for multiprocessing."""

    # Get source array block for each destination block
    src_arrs = list(source_arrays) if source_arrays is not None else []
    if source_arrays is None:
        assert rst is not None
        for index in idx_d2s:
            block = src_block_ids[index]
            cropped = rst.icrop((block["xs"], block["ys"], block["xe"], block["ye"]))
            src_arrs.append(
                _get_raster_interface(cropped).data.reshape((block["ye"] - block["ys"], block["xe"] - block["xs"]))
            )
    # Call apply matrix per block
    dst_block_arr = _apply_matrix_per_block(*src_arrs, block_ids=block_ids, combined_meta=combined_meta, **kwargs)

    # Preserve missing cells in integer-nodata files as well as NaN-nodata files
    dst_block_arr = np.ma.masked_invalid(dst_block_arr)
    if kwargs["src_nodata"] is not None:
        dst_block_arr = dst_block_arr.filled(kwargs["src_nodata"])
    return dst_block_arr, (dst_block_id["ys"], dst_block_id["ye"], dst_block_id["xs"], dst_block_id["xe"])


def _multiproc_apply_matrix(
    rst: RasterBase,
    mp_config: MultiprocConfig,
    dst_transform: affine.Affine,
    dst_shape: tuple[int, int],
    **kwargs: Any,
) -> Raster:
    """Apply affine transform to raster chunks with multiprocessing and write to a file."""

    # Prepare geotiling and reprojection metadata for source and destination grids
    src_chunks = normalize_chunks(mp_config.chunks, rst.shape)
    src_geotiling = ChunkedGeoGrid(GeoGrid(rst.transform, rst.shape, rst.crs), src_chunks)
    dst_chunks = normalize_chunks(tuple(max(axis) for axis in src_chunks), dst_shape)
    dst_geotiling = ChunkedGeoGrid(GeoGrid(dst_transform, dst_shape, rst.crs), dst_chunks)
    src_block_ids = src_geotiling.get_block_locations()
    # Send loaded source slices rather than serializing the complete raster for every task
    loaded_values = rst.data.reshape(rst.shape) if rst.is_loaded else None
    bounds_arguments = (
        (
            rst if loaded_values is None else loaded_values[block["ys"] : block["ye"], block["xs"] : block["xe"]],
            block,
        )
        for block in src_block_ids
    )
    elevation_bounds = [
        result
        for _, result in _map_bounded(mp_config.cluster, _wrapper_multiproc_zmin_zmax_per_block, bounds_arguments)
    ]
    if not np.any(np.isfinite(elevation_bounds)):
        raise ValueError("Input DEM has all nans.")
    dest2source, meta_params = _build_geotiling_and_meta_apply_matrix(
        src_geotiling,
        dst_geotiling,
        elevation_bounds,
        kwargs["matrix"],
        kwargs["centroid"],
        resampling=kwargs["resampling"],
        force_regrid_method=kwargs.get("force_regrid_method"),
        gridding_options=kwargs.get("gridding_options"),
    )

    # Get location of destination blocks to write file
    dst_block_ids = np.array(dst_geotiling.get_block_locations())

    # Create tasks for multiprocessing
    def arguments() -> Iterable[tuple[Any, ...]]:
        """Yield only the source blocks needed by each output tile."""
        for index, indices in enumerate(dest2source):
            blocks = {source_index: src_block_ids[source_index] for source_index in indices}
            source_arrays = None
            if loaded_values is not None:
                source_arrays = tuple(
                    loaded_values[block["ys"] : block["ye"], block["xs"] : block["xe"]] for block in blocks.values()
                )
            yield (
                rst if source_arrays is None else None,
                blocks,
                dst_block_ids[index],
                indices,
                meta_params[index][1],
                meta_params[index][0],
                source_arrays,
            )

    tasks = _map_bounded(mp_config.cluster, partial(_wrapper_multiproc_apply_matrix_per_block, **kwargs), arguments())

    # Retrieve metadata for saving file
    file_metadata = {
        "width": dst_shape[1],
        "height": dst_shape[0],
        "count": 1,
        "crs": rst.crs,
        "transform": dst_transform,
        "dtype": kwargs["output_dtype"],
        "nodata": kwargs["src_nodata"],
    }
    # Create a new raster file to save the processed results
    return _write_multiproc_result(tasks, mp_config, file_metadata, tags=rst.tags)


def _delayed_apply_matrix_per_block(
    *src_arrs: NDArrayf, block_ids: list[dict[str, int]], combined_meta: dict[str, Any], **kwargs: Any
) -> NDArrayf:
    """
    Delayed apply matrix per destination block (also rebuilds a square array combined from intersecting source blocks).
    """
    return _apply_matrix_per_block(*src_arrs, block_ids=block_ids, combined_meta=combined_meta, **kwargs)


def _dask_apply_matrix(
    darr: Any,
    src_grid: GeoGrid,
    dst_grid: GeoGrid,
    **kwargs: Any,
) -> Any:
    """Apply affine transform per source chunk with Dask."""

    # To raise appropriate error on missing optional dependency
    import_optional("dask")
    import dask.array as da
    from dask import compute, delayed

    # Create a delayed object for each block, and flatten the blocks into a 1d shape
    blocks_delayed = darr.to_delayed().ravel()
    # Read elevation bounds together
    elevation_bounds = list(compute(*(delayed(_delayed_zmin_zmax)(block) for block in blocks_delayed)))
    if not np.any(np.isfinite(elevation_bounds)):
        raise ValueError("Input DEM has all nans.")
    src_geotiling = ChunkedGeoGrid(src_grid, darr.chunks)
    dst_chunks = darr.chunks if dst_grid.shape == src_grid.shape else normalize_chunks(darr.chunksize, dst_grid.shape)
    dst_geotiling = ChunkedGeoGrid(dst_grid, dst_chunks)
    dest2source, meta_params = _build_geotiling_and_meta_apply_matrix(
        src_geotiling,
        dst_geotiling,
        elevation_bounds,
        kwargs["matrix"],
        kwargs["centroid"],
        resampling=kwargs["resampling"],
        force_regrid_method=kwargs.get("force_regrid_method"),
        gridding_options=kwargs.get("gridding_options"),
    )

    # Output data type
    out_dtype = np.dtype(kwargs.get("output_dtype", darr.dtype))

    # Run the delayed apply matrix, looping for each destination block
    list_reproj_da = []
    for indices, (combined, relative) in zip(dest2source, meta_params):
        r = delayed(_delayed_apply_matrix_per_block)(
            *(blocks_delayed[index] for index in indices), block_ids=relative, combined_meta=combined, **kwargs
        )
        # We define the expected output shape and dtype to simplify things for Dask
        list_reproj_da.append(da.from_delayed(r, shape=combined["dst_shape"], dtype=out_dtype))

    # Array comes out as flat blocks x chunksize0 (varying) x chunksize1 (varying), so we can't reshape directly
    # We concatenate all columns, then rows to align X/Y
    nx_dst = len(dst_chunks[1])
    rows = [
        da.concatenate(list_reproj_da[start : start + nx_dst], axis=1)
        for start in range(0, len(list_reproj_da), nx_dst)
    ]
    concat_all = da.concatenate(rows, axis=0)

    return concat_all


def _apply_matrix_raster(
    source: RasterBase,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    mp_config: MultiprocConfig | None = None,
    resample: bool = False,
    resampling: str | Interpolator | Reducer = "linear",
    output_dtype: Any = None,
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    force_regrid_method: Literal["iterative", "griddata"] | None = None,
    gridding_options: Mapping[str, Any] | None = None,
) -> Any:
    """Select the raster output grid and transform it in memory, with Dask, or with multiprocessing."""

    # 1/ Check inputs
    chunked = source._chunks is not None
    if mp_config is not None and chunked:
        raise ValueError("Cannot use multiprocessing and Dask simultaneously. Remove mp_config for Dask inputs.")

    if source.count != 1:
        raise ValueError("apply_matrix() requires a single elevation band.")
    out_shape = source.shape if out_shape is None else out_shape
    if len(out_shape) != 2 or any(not isinstance(size, (int, np.integer)) or size <= 0 for size in out_shape):
        raise ValueError("'out_shape' must contain two positive integers.")
    if out_transform is None:
        out_transform = source.transform
        if not resample and np.array_equal(matrix[:3, :3], np.eye(3)):
            out_transform = _translate(source.transform, xoff=matrix[0, 3], yoff=matrix[1, 3])
    if force_regrid_method not in (None, "iterative", "griddata"):
        raise ValueError("'force_regrid_method' must be 'iterative', 'griddata' or None.")
    regular_interpolation = isinstance(resampling, str) and resampling in ("nearest", "linear", "cubic", "quintic")
    if force_regrid_method == "iterative" and (not regular_interpolation or gridding_options is not None):
        raise ValueError("Iterative regridding requires a regular interpolation name and no gridding_options.")
    rotations = translations_rotations_from_matrix(matrix)[3:]
    if force_regrid_method is None and (
        not regular_interpolation or gridding_options is not None or any(abs(rotation) >= 20 for rotation in rotations)
    ):
        force_regrid_method = "griddata"

    # 2/ Run depending on chunked execution
    dtype = np.dtype(output_dtype if output_dtype is not None else np.result_type(source.dtype, np.float32))
    nodata = source.nodata if source.nodata is not None else np.nan
    options: dict[str, Any] = dict(
        matrix=matrix,
        centroid=centroid,
        resampling=resampling,
        force_regrid_method=force_regrid_method,
        gridding_options=gridding_options,
    )

    # 2.1/ Multiprocessing
    if mp_config is not None:
        result = _multiproc_apply_matrix(
            source, mp_config, out_transform, out_shape, src_nodata=nodata, output_dtype=dtype, **options
        )
        return source._cast_raster_output(result)

    # 2.2/ Dask
    if chunked:
        values = _dask_apply_matrix(
            source.data.reshape(source.shape),
            GeoGrid(source.transform, source.shape, source.crs),
            GeoGrid(out_transform, out_shape, source.crs),
            src_nodata=nodata,
            output_dtype=dtype,
            **options,
        )

    # 2.3/ In-memory
    else:
        values, _ = _apply_matrix_rst(
            source.to_nanarray(), source.transform, out_transform=out_transform, out_shape=out_shape, **options
        )
        values = values.astype(dtype)

    # 3/ Build output
    return source.from_array(
        values, out_transform, source.crs, nodata=nodata, area_or_point=source.area_or_point, tags=source.tags.copy()
    )


@overload
def apply_matrix(
    elev: NDArrayf,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: str | Interpolator | Reducer = "linear",
    transform: rio.transform.Affine = None,
    z_name: str | None = "z",
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    mp_config: MultiprocConfig | None = None,
    gridding_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, affine.Affine]: ...


@overload
def apply_matrix(
    elev: RasterLike | PointCloudLike,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: str | Interpolator | Reducer = "linear",
    transform: rio.transform.Affine = None,
    z_name: str | None = "z",
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    mp_config: MultiprocConfig | None = None,
    gridding_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> RasterLike | PointCloudLike: ...


def apply_matrix(
    elev: RasterLike | PointCloudLike | NDArrayf,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: str | Interpolator | Reducer = "linear",
    transform: rio.transform.Affine = None,
    z_name: str | None = "z",
    out_transform: affine.Affine | None = None,
    out_shape: tuple[int, int] | None = None,
    mp_config: MultiprocConfig | None = None,
    gridding_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, affine.Affine] | RasterLike | PointCloudLike:
    """
    Apply a 3D affine transformation matrix to a 3D elevation point cloud or 2.5D DEM.

    Chunked datasets are supported through Dask or multiprocessing.

    For an elevation point cloud, the transformation is exact.

    For a DEM, it requires re-gridding because the affine-transformed point cloud of the DEM does not fall onto a
    regular grid anymore (except if the affine transformation only has translations). For this, this function uses the
    three following methods:

    1. For transformations with only translations, the transform is updated and vertical shift added to the array,

    2. For transformations with a small rotation (20 degrees or less for all axes), this function maps which 2D
    point coordinates will fall back exactly onto the original DEM grid coordinates after affine transformation by
    searching iteratively using the invert affine transformation and 2D point regular-grid interpolation on the
    original DEM with GeoUtils,

    3. For transformations with large rotations (20 degrees or more), or when gridding is requested, GeoUtils
    re-grids the irregular affine-transformed 3D point cloud using the selected method.

    :param elev: Elevation point cloud or DEM, including GeoUtils objects, Xarray/GeoPandas objects or accessors,
        or a 2D array (requires transform).
    :param matrix: Affine (4x4) transformation matrix to apply to the DEM.
    :param invert: Whether to invert the transformation matrix.
    :param centroid: The X/Y/Z transformation centroid. Irrelevant for pure translations.
        Defaults to the midpoint (Z=0).
    :param resample: (For translations) If set to True, will resample output on the translated grid to match the input
        transform. Otherwise, only the transform will be updated and no resampling is done.
    :param resampling: GeoUtils resampling, or Interpolator/Reducer object.
        The names 'nearest', 'linear', 'cubic' and 'quintic' use iterative regridding for small rotations by default.
        Other methods grid the transformed points. Defaults to linear.
    :param transform: Geotransform of the DEM, only for DEM passed as 2D array.
    :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.
    :param out_transform: Destination grid transform, overriding the grid selected by resample.
    :param out_shape: Destination rows and columns. Defaults to the input shape.
    :param mp_config: Worker, chunk and output file settings for raster tiles or point partitions.
    :param gridding_options: Additional GeoUtils grid() options, such as radius, nodata_handling,
        distance_power, min_points or max_points. Supplying this mapping selects point gridding.
    :param kwargs: Keywords passed to _apply_matrix_rst for testing.

    :return: Affine transformed elevation point cloud or DEM.
    """

    # 1/ Check inputs
    # Identify point clouds and rasters before handling array input
    _check_coreg_input_families(elev, mp_config=mp_config)
    array_input = isinstance(elev, np.ndarray) or is_dask_array(elev)

    # Wrap NumPy and Dask arrays with their geotransform
    if array_input:
        if transform is None:
            raise ValueError("'transform' must be given if the DEM is array-like.")
        constructor = Raster.from_array
        if is_dask_array(elev):
            from geoutils.raster.xr_accessor import DataArrayRasterAccessor

            constructor = DataArrayRasterAccessor.from_array
        nodata = np.nan if np.issubdtype(elev.dtype, np.floating) else None
        source = _get_raster_interface(constructor(elev, transform, crs=None, nodata=nodata))
    else:
        source = _as_coreg_elevation(elev, z_name=z_name)

    # 2/ Dispatch to the point cloud or raster function
    if invert:
        matrix = invert_matrix(matrix)

    if not _is_raster(source):
        return _apply_matrix_pointcloud(source, matrix, centroid, mp_config)
    applied = _apply_matrix_raster(
        source,
        matrix,
        centroid,
        mp_config=mp_config,
        resample=resample,
        resampling=resampling,
        out_transform=out_transform,
        out_shape=out_shape,
        gridding_options=gridding_options,
        **kwargs,
    )

    # 3/ Format outputs
    # We return a raster if input was a raster
    if not array_input:
        return applied

    # Return arrays in their original family with the destination geotransform
    result = _get_raster_interface(applied)
    values = result.data if is_dask_array(elev) else result.to_nanarray()
    if np.ma.isMaskedArray(elev):
        values = np.ma.masked_invalid(values)
    return values, result.transform


######################################
# Raster and point cloud preparation
######################################


def _prepare_affine_inputs(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    mp_config: MultiprocConfig | None,
    temporary_files: ExitStack | None,
) -> tuple[RasterBase | PointCloudBase, RasterBase | PointCloudBase]:
    """
    Reproject a raster or point cloud to the reference CRS when needed.

    For affine methods, we cannot rely directly on cosample() for CRS reprojection, because it always returns
    a single support (point or raster), and we need to interpolate the raster multiple times (once per iteration) even
    if the other sample is point.

    Therefore, we reproject the tba_elev to ref_elev, using Dask or multiprocessing in a temporary file.
    """

    if ref_elev.crs != tba_elev.crs:
        config = None
        if mp_config is not None:
            assert temporary_files is not None
            config = temporary_files.enter_context(mp_config.temporary())
        projected = tba_elev.reproject(crs=ref_elev.crs, mp_config=config)
        if _is_raster(tba_elev):
            tba_elev = _get_raster_interface(projected)
        else:
            tba_elev = _get_pointcloud_interface(projected)
    return ref_elev, tba_elev


def _prepare_interpolation_raster(raster: RasterBase) -> RasterBase:
    """Cast raster values to float64 before interpolation."""

    if raster.dtype == np.dtype(float):
        return raster
    if raster._is_xr:
        return _get_raster_interface(raster.copy(new_array=raster.data.astype(float)))
    return raster.astype(float, convert_nodata=False)


def _get_centroid_scale(
    ref_elev: RasterBase | PointCloudBase,
    mp_config: MultiprocConfig | None = None,
) -> tuple[tuple[float, float, float], float]:
    """
    Get centroid and standardization factor from reference elevation (whether it is a DEM or an elevation point cloud).

    This step respects chunked inputs, with Dask or multiprocessing.

    It needs to be computed before subsampling to avoid inconsistencies between random samplings.

    :param ref_elev: Reference elevation raster or point cloud.
    :param mp_config: Worker and tile settings for calculating the elevation statistics.

    :return: Centroid of elevation object, Scale factor of elevation object.
    """

    # For a DEM
    if _is_raster(ref_elev):
        raster = ref_elev

        # Derive centroid from the middle of the grid
        centroid_x, centroid_y = raster.ij2xy((raster.height - 1) / 2, (raster.width - 1) / 2, force_offset="ul")
        statistics = raster.stats(["median", "nmad"], method="groupwise", mp_config=mp_config)
        centroid = (centroid_x, centroid_y, statistics["median"])

        # Derive standardization factor along the pixel axes without building coordinate grids
        # (and accounting for possible rotated grids)
        column_distances = np.arange(raster.width) * np.hypot(raster.transform.a, raster.transform.d)
        row_distances = np.arange(raster.height) * np.hypot(raster.transform.b, raster.transform.e)
        scale = np.mean([nmad(column_distances), nmad(row_distances), statistics["nmad"]])
        return centroid, float(scale)

    # For an elevation point cloud
    # Derive centroid and standardization factor
    points = ref_elev
    x, y, z = points.to_xyz()
    statistics = points.stats(
        ["median", "nmad"], values={"x": x, "y": y, "z": z}, method="groupwise", mp_config=mp_config
    )
    centroid = tuple(statistics[name]["median"] for name in ("x", "y", "z"))
    scale = np.mean([statistics[name]["nmad"] for name in ("x", "y", "z")])
    return centroid, float(scale)


def _standardize_epc(
    ref_epc: NDArrayf, tba_epc: NDArrayf, centroid: tuple[float, float, float], scale: float | int = 1
) -> tuple[NDArrayf, NDArrayf]:
    """
    Standardize elevation point clouds by subtracting a centroid and dividing per scale factor.

    Usually paired with _get_centroid_scale() to get the centroid and scale factor.
    To avoid applying the scale, simply leave to default (=1).

    :param ref_epc: Reference point cloud.
    :param tba_epc: To-be-aligned point cloud.
    :param centroid: Centroid of point cloud.
    :param scale: Scale of point cloud (defaults to 1).

    :return: Standardized point clouds.
    """

    # Convert centroid to array
    centroid_array = np.asarray(centroid)

    # Subtract centroid from point clouds
    ref_epc = ref_epc - centroid_array[:, None]
    tba_epc = tba_epc - centroid_array[:, None]

    # Standardize point clouds
    if scale != 1:
        ref_epc = ref_epc / scale
        tba_epc = tba_epc / scale

    return ref_epc, tba_epc


def _axis_weights_from_epc(
    epc: NDArrayf,
    *,
    anisotropic: Literal["xy_vs_z", "per_axis"] | None = None,
    eps: float = 1e-12,
) -> NDArrayf:
    """
    Compute anisotropic axis weights from a 3xN EPC.

    Either None (isotropic), "per_axis" (each axis weighted independent by its std), or "xy_vs_z" where X/Y share the
    same weight pooled from X and Y std.

    :param epc: EPC array (3, N).
    :param anisotropic: Type of anisotropic weighting.
    :param eps: Small value to avoid division by zero.

    :return: w shape (3,), axis weights.
    """
    xyz = np.asarray(epc, dtype=float)

    if xyz.shape[0] != 3:
        raise ValueError("epc must have shape (3, N).")

    if anisotropic is None:
        return np.ones(3, dtype=float)

    # Get STD of each axis, avoid division per zero
    std = np.nanstd(xyz, axis=1)
    std = np.clip(std, eps, None)

    # Per axis
    if anisotropic == "per_axis":
        w = 1.0 / (std**2)

    # For XY vs Z, we sum the variances of X/Y and take the half-squareroot
    elif anisotropic == "xy_vs_z":
        std_xy = np.sqrt(0.5 * (std[0] ** 2 + std[1] ** 2))
        std_xy = max(std_xy, eps)
        w_xy = 1.0 / (std_xy**2)
        w_z = 1.0 / (std[2] ** 2)
        w = np.array([w_xy, w_xy, w_z], dtype=float)

    else:
        raise ValueError("anisotropic must be None, 'xy_vs_z', or 'per_axis'.")

    return w.astype(float)


#####################
# Iteration helpers
#####################


def _format_iteration_value(value: float | None) -> str:
    """Format iteration statistics and tolerances with the precision used in workflow reports."""

    if value is None:
        return "None"
    if 0 < abs(value) < 1e-3 or abs(value) > 1e5:
        return np.format_float_scientific(value, precision=3)
    return f"{value:.3f}"


def _iterate_method(
    method: Callable[..., Any],
    iterating_input: Any,
    constant_inputs: tuple[Any, ...],
    tolerances: dict[str, float | None],
    max_iterations: int,
) -> tuple[Any, Any, OutIterativeDict, Any]:
    """
    Function to iterate a method (e.g. ICP, Nuth and Kääb) until it reaches tolerances or maximum number of iterations.

    :param method: Method that needs to be iterated to derive a transformation. Takes argument "inputs" as its input,
        and outputs three terms: a "statistic" to compare to tolerance, "updated inputs" with this transformation, and
        the parameters of the transformation.
    :param iterating_input: Iterating input to method, should be first argument.
    :param constant_inputs: Constant inputs to method, should be all positional arguments after first.
    :param tolerances: Tolerances to reach for the method statistics (i.e. maximum value for the statistic).
    :param max_iterations: Maximum number of iterations for the method.

    :return: Final output of iterated method.
    """

    # Initiate inputs
    new_inputs = iterating_input
    converged = False

    # Initiate storage of iteration statistics
    list_df = []

    # Iteratively run the analysis until the maximum iterations or until the error gets low enough
    # If logging level <= INFO, will use progressbar and print additional statements
    pbar = get_progress(
        range(max_iterations), disable=logging.getLogger().getEffectiveLevel() > logging.INFO, desc="   Progress"
    )
    for i in pbar:
        # Apply method and get new statistics to compare to tolerances, new inputs for next iterations, and
        # outputs in case this is the final one
        new_inputs, new_statistics, static_outputs = method(new_inputs, *constant_inputs)

        # Store statistics to dataframe and append to list
        df_iteration = pd.DataFrame(new_statistics, index=[i + 1])
        df_iteration["iteration"] = i + 1
        list_df.append(df_iteration)

        # Check that all statistics have a matching tolerance, otherwise the process should fail with a dev error
        new_statistics_keys = list(new_statistics.keys())
        tolerance_keys = list(tolerances.keys())
        if not all(n in tolerance_keys for n in new_statistics_keys):
            raise NotImplementedError(
                "Developer Error: The keys of the tolerances dictionary passed "
                "to _iterate_method in the coregistration method call should match the keys of "
                "the statistics return by the method's iteration_step function."
            )

        # Print final results
        if logging.getLogger().getEffectiveLevel() <= logging.INFO:
            pbar.write(f"      Iteration #{i + 1:d}")
            for name in tolerances:
                pbar.write(f"   Last {name} offset: {_format_iteration_value(new_statistics[name])}")

        # Check that all statistics are below their respective tolerance
        if all(tolerances[k] is None or new_statistics[k] < tolerances[k] for k in tolerances):
            converged = True
            if logging.getLogger().getEffectiveLevel() <= logging.INFO:
                pbar.write("   The last offset(s) were all below the set tolerance(s) -> stopping")
                all_tolerances = "; ".join(f"{k}: {_format_iteration_value(v)}" for k, v in tolerances.items())
                pbar.write(f"   Set tolerance(s) were: {all_tolerances}.")

            break

    df_all_it = pd.concat(list_df)
    output_iterative = OutIterativeDict(last_iteration=i + 1, iteration_stats=df_all_it, converged=converged)

    return new_inputs, new_statistics, output_iterative, static_outputs


###############################################
# Helpers for computing gradients and normals
###############################################


class DemGeometryDict(TypedDict, total=False):
    """Keys and types of DEM-derived geometry rasters."""

    nx: NDArrayf
    ny: NDArrayf
    nz: NDArrayf


def _dem_gradients(array: NDArrayf) -> tuple[NDArrayf, NDArrayf]:
    """Calculate pixel X/Y gradients where centered differences are available."""

    # Discard one-sided gradients at the raster edges
    gradient_y, gradient_x = np.gradient(array)
    gradients = np.stack((gradient_x, gradient_y))
    gradients[:, [0, -1], :] = np.nan
    gradients[:, :, [0, -1]] = np.nan
    return gradients[0], gradients[1]


def _dem_normals_curvature(
    dem: NDArrayf,
    transform: affine.Affine,
) -> DemGeometryDict:
    """
    Derive fixed-surface geometry from a DEM: unit normals.

    This helper is meant to be used consistently by both ICP ("point-to-plane") and CPD (LSG variant),
    so that "fixed surface" geometry is derived the same way across methods.

    Normals are derived from the height field z(x, y) using (-dz/dx, -dz/dy, 1) normalized to unit length.

    :param dem: DEM array.
    :param transform: Affine transform of DEM.

    :return: Dictionary of rasters: nx (east component of unit normal), ny (north), nz (up).
    """

    # If masked array input
    if np.ma.isMaskedArray(dem):
        dem = dem.filled(np.nan)

    # 1) First derivatives (dz/dx, dz/dy) in map units (need to scale per resolution)
    dz_dcol, dz_drow = _dem_gradients(dem.astype(float))
    inverse = ~transform
    dz_dx = inverse.a * dz_dcol + inverse.d * dz_drow
    dz_dy = inverse.b * dz_dcol + inverse.e * dz_drow

    # 2) Unit normals: (-dz/dx, -dz/dy, 1)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(nx)
    # Normalize relative to precision
    n_norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    n_norm = np.clip(n_norm, np.finfo(float).eps, None)
    nx = nx / n_norm
    ny = ny / n_norm
    nz = nz / n_norm

    return {"nx": nx, "ny": ny, "nz": nz}


def _dem_geometry_array(
    array: NDArrayf, transform: affine.Affine, normals: bool, pixel_gradients: bool = False, min_slope: float = 0
) -> NDArrayf:
    """Derive raster gradients or unit normals, returned as a stack (nx, ny nz) or (gradx, grady)."""

    if normals:
        geometry = _dem_normals_curvature(array, transform)
        return np.stack((geometry["nx"], geometry["ny"], geometry["nz"]))
    if pixel_gradients:
        # Exclude gentle slopes before interpolating NK gradients
        gradient_x, gradient_y = _dem_gradients(array)
        inverse = ~transform
        slope_x = inverse.a * gradient_x + inverse.d * gradient_y
        slope_y = inverse.b * gradient_x + inverse.e * gradient_y
        valid = np.sqrt(slope_x**2 + slope_y**2) > np.tan(np.deg2rad(min_slope))
        return np.stack((np.where(valid, gradient_x, np.nan), np.where(valid, gradient_y, np.nan)))
    return np.stack(_lzd_aux_vars(array, transform))


def _dem_geometry_block(raster: gu.Raster, normals: bool, pixel_gradients: bool, min_slope: float) -> gu.Raster:
    """Calculate raster gradients or normals on a tile with neighboring pixels."""

    array = _dem_geometry_array(raster.data.filled(np.nan), raster.transform, normals, pixel_gradients, min_slope)
    return gu.Raster.from_array(array, raster.transform, raster.crs, nodata=np.nan, area_or_point=raster.area_or_point)


def _dem_geometry(
    raster: RasterBase,
    normals: bool,
    mp_config: MultiprocConfig | None,
    temporary_files: ExitStack | None,
    pixel_gradients: bool = False,
    min_slope: float = 0,
) -> dict[str, RasterBase]:
    """
    Calculate raster gradients or unit normals with NumPy, Dask or multiprocessing.

    _dem_geometry_array() calculates X/Y gradients or X/Y/Z unit normals. Dask shares neighboring raster pixels
    between chunks; multiprocessing passes overlapping raster tiles to _dem_geometry_block().
    Each gradient or normal component is returned as a separate raster.
    """

    # 1/ Calculate gradient or normal rasters with multiprocessing
    names = ("nx", "ny", "nz") if normals else ("gradient_x", "gradient_y")
    if mp_config is not None:
        assert temporary_files is not None
        config = temporary_files.enter_context(mp_config.temporary())
        result = map_overlap(
            _dem_geometry_block,
            raster,
            config,
            normals=normals,
            pixel_gradients=pixel_gradients,
            min_slope=min_slope,
            depth=1,
        )

        # Separate the gradient or normal bands for point interpolation
        result = _get_raster_interface(result)
        if result._is_xr:
            bands = [result._obj.isel(band=index, drop=True) for index in range(len(names))]
        else:
            bands = result.split_bands(deep=False)
        return {name: _prepare_interpolation_raster(_get_raster_interface(band)) for name, band in zip(names, bands)}

    # 2/ Read DEM values and adjust Dask raster chunks
    array = raster.data
    if array.ndim == 3:
        array = array[0]
    if is_dask_array(array):
        import_optional("dask")
        from dask.array.overlap import ensure_minimum_chunksize

        # Dask gradients need at least two cells per chunk
        chunks = tuple(ensure_minimum_chunksize(2, axis_chunks) for axis_chunks in array.chunks)
        array = array.rechunk(chunks)
    else:
        array = np.ma.filled(array, np.nan)

    # 3/ Calculate gradient or normal rasters with NumPy or Dask
    # Dask chunks remain lazy until the rasters are sampled
    geometry = _dem_geometry_array(array, raster.transform, normals, pixel_gradients, min_slope)

    # Gradients can have missing values even when the DEM has no nodata value
    rasters = {}
    for index, name in enumerate(names):
        component = raster.from_array(
            geometry[index].reshape(raster.data.shape),
            raster.transform,
            raster.crs,
            nodata=np.nan,
            area_or_point=raster.area_or_point,
        )
        rasters[name] = _prepare_interpolation_raster(_get_raster_interface(component))
    return rasters


def _epc_normals_curvature(points: NDArrayf, neighbours: int) -> tuple[NDArrayf, NDArrayf]:
    """
    Compute normals and curvature-like variation measure from a point cloud using kNN PCA.

    :param points: Point cloud (M,3).
    :param neighbours: Number of neighbors for local PCA.
    :return: normals (M,3) unit, curvature (M,) = smallest_eig / sum_eigs.
    """
    Y = np.asarray(points, dtype=float)
    k = min(max(int(neighbours), 3), len(Y) - 1)

    tree = cKDTree(Y)
    _, idx = tree.query(Y, k=k + 1)  # includes itself
    idx = idx[:, 1:]  # drop self
    neigh = Y[idx]  # (M,k,3)

    mu = neigh.mean(axis=1, keepdims=True)
    Xc = neigh - mu
    C = np.einsum("mki,mkj->mij", Xc, Xc) / max(k - 1, 1)

    evals, evecs = np.linalg.eigh(C)  # ascending
    normals = evecs[:, :, 0]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12

    curvature = evals[:, 0] / (evals.sum(axis=1) + 1e-12)
    curvature = np.clip(curvature, 1e-12, None)

    return normals.astype(float), curvature.astype(float)


###########################################
# Shared helpers for error propagation
###########################################


def _coreg_error_inputs(
    error_structure: gu.ErrorStructure | Mapping[str, gu.ErrorStructure] | None,
    error_predictors: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[dict[str, gu.ErrorStructure], dict[str, Mapping[str, Any]]]:
    """Check error inputs, before analytical propagation."""

    #  By default, a single error structure is associated to "tba"
    models = {"tba": error_structure} if isinstance(error_structure, gu.ErrorStructure) else error_structure
    if models is not None and (not isinstance(models, Mapping) or not models):
        raise TypeError("error_structure must be an ErrorStructure or a nonempty mapping keyed by 'ref' and 'tba'.")
    models = dict(models or {})
    if set(models) - {"ref", "tba"}:
        raise ValueError("error_structure keys must be 'ref' or 'tba'.")
    if any(not isinstance(model, gu.ErrorStructure) for model in models.values()):
        raise TypeError("Each error_structure value must be an ErrorStructure.")

    # Coregistration error models use horizontal coordinates
    for model in models.values():
        for component in model.components.values():
            dimensions = None if component.correlation is None else component.correlation.active_dims
            if dimensions is not None and max(dimensions) >= 2:
                raise ValueError("Coregistration error correlations require X/Y coordinates.")

    # Predictors must also be a dictionary with "ref"/"tba"
    if error_predictors is not None and not isinstance(error_predictors, Mapping):
        raise TypeError("error_predictors must be a mapping keyed by 'ref' and 'tba'.")
    predictors = dict(error_predictors or {})
    if set(predictors) - set(models):
        raise ValueError("error_predictors keys must name inputs in error_structure.")
    if any(not isinstance(values, Mapping) for values in predictors.values()):
        raise TypeError("Each error_predictors value must be a mapping of predictor names to values.")
    return models, predictors


def _transform_parameter_covariance(
    matrix: NDArrayf,
    covariance: NDArrayf,
    *,
    local_increments: bool = False,
    invert_output: bool = False,
) -> NDArrayf:
    """
    Convert the final matrix covariance into 6-parameter translations and Euler angles.

    Translations use coordinate units and rotations use radians. With local_increments=True, covariance describes
    increments applied on the left of matrix and the result has shape (6, 6). Otherwise, covariance describes
    the translations and Euler angles of matrix and its shape is unchanged. Set invert_output=True when the
    reported matrix is inverted to restore the original reference/moving order.
    """

    if not local_increments and not invert_output:
        return covariance
    count = len(covariance)

    # Convert local increments using centered differences around the fitted transform
    if local_increments:
        jacobian = np.empty((6, count))
        step = 1e-6
        for column in range(count):
            delta = np.zeros(6)
            delta[column] = step
            tx, ty, tz, rx, ry, rz = delta
            plus = matrix_from_translations_rotations(tx, ty, tz, rx, ry, rz, use_degrees=False) @ matrix
            minus = matrix_from_translations_rotations(-tx, -ty, -tz, -rx, -ry, -rz, use_degrees=False) @ matrix
            if invert_output:
                plus, minus = invert_matrix(plus), invert_matrix(minus)
            positive = np.asarray(translations_rotations_from_matrix(plus, return_degrees=False))
            negative = np.asarray(translations_rotations_from_matrix(minus, return_degrees=False))
            jacobian[:, column] = (positive - negative) / (2 * step)

    # Convert fitted translations and Euler angles when the output transform is inverted
    else:
        beta = np.asarray(translations_rotations_from_matrix(matrix, return_degrees=False))[:count]
        baseline = np.asarray(translations_rotations_from_matrix(invert_matrix(matrix), return_degrees=False))[:count]
        jacobian = np.empty((count, count))
        for column in range(count):
            step = 1e-6 if column < 3 else 1e-7
            moved = beta.copy()
            moved[column] += step
            inverse = invert_matrix(matrix_from_translations_rotations(*moved, use_degrees=False))  # type: ignore
            inverted = np.asarray(translations_rotations_from_matrix(inverse, return_degrees=False))[:count]
            jacobian[:, column] = (inverted - baseline) / step

    # Combine parameter changes with the fitted covariance
    return jacobian @ covariance @ jacobian.T


def _propagate_sampled_covariance(
    coordinates: NDArrayf,
    jacobian: NDArrayf,
    error_structure: gu.ErrorStructure,
    predictors: Mapping[str, Any] | None = None,
    gradient_jacobians: tuple[NDArrayf, NDArrayf] | None = None,
    pixel_size: float | tuple[float, float] = 1.0,
) -> NDArrayf:
    """
    Propagate error structure to the result.

    The Jacobian describes how the fitted parameters change with each observation. Gradient errors use centered
    differences of the model elevation errors at offsets of pixel_size.
    We evaluate the covariance in blocks of at most 512 observations to limit RAM usage.
    """

    # Express gradient errors as differences of the same spatial error field
    if gradient_jacobians is not None:
        spacing_x, spacing_y = pixel_size if isinstance(pixel_size, tuple) else (pixel_size, pixel_size)
        if not np.all(np.isfinite((spacing_x, spacing_y))) or min(spacing_x, spacing_y) <= 0:
            raise ValueError("Gradient spacing must be finite and positive.")
        offsets = np.array([[0, 0], [spacing_x, 0], [-spacing_x, 0], [0, spacing_y], [0, -spacing_y]])
        coordinates = np.concatenate([coordinates + offset for offset in offsets])
        gx, gy = gradient_jacobians
        jacobian = np.column_stack(
            (jacobian, gx / (2 * spacing_x), -gx / (2 * spacing_x), gy / (2 * spacing_y), -gy / (2 * spacing_y))
        )
        predictors = {
            name: np.tile(values, 5) if np.ndim(values) else values for name, values in (predictors or {}).items()
        }

    # Gradient differences share field values where their offset locations overlap
    if gradient_jacobians is not None:
        _, source_ids = np.unique(coordinates, axis=0, return_inverse=True)
    else:
        source_ids = np.arange(len(coordinates))
    _, components = _prepare_source_errors(error_structure, len(coordinates), coordinates, predictors)
    covariance = np.zeros((len(jacobian), len(jacobian)))
    spatial_components = []
    for component, magnitude in components:
        if component.correlation is not None:
            spatial_components.append((component, magnitude))
            continue

        # Combine contributions from repeated observations before calculating their covariance
        weighted = np.zeros((source_ids.max() + 1, len(jacobian)))
        np.add.at(weighted, source_ids, (jacobian * magnitude).T)
        covariance += weighted.T @ weighted

    # Multiply correlated components in bounded blocks instead of storing the complete covariance
    if spatial_components:
        component_data = tuple(spatial_components)
        for start in range(0, len(coordinates), 512):
            rows = np.arange(start, min(start + 512, len(coordinates)))
            for stop in range(start, len(coordinates), 512):
                columns = np.arange(stop, min(stop + 512, len(coordinates)))
                # Select the row/column block from the covariance of their combined observations
                indexes = np.union1d(rows, columns)
                combined = _source_covariance_matrix(source_ids, coordinates, component_data, indexes)
                block = combined[: len(rows), -len(columns) :]
                product = jacobian[:, rows] @ block @ jacobian[:, columns].T
                covariance += product if start == stop else product + product.T
    return (covariance + covariance.T) / 2


###########################################
# Shared helpers for GLS and TLS fitting
###########################################


def _check_gls_tls_options(
    models: Mapping[str, gu.ErrorStructure],
    legacy_errors: bool,
    force_opti: Literal["ols", "gls", "tls"] | None,
    gls_method: Literal["approximate", "exact", "inducing"],
    gls_neighbors: int | None,
    gls_rank: int | None,
    tls_method: Literal["spatial", "independent"] | None,
) -> Literal["spatial", "independent"]:
    """Check shared error inputs and solver settings before preparing fitting observations."""

    # User inputs
    if force_opti not in (None, "ols", "gls", "tls"):
        raise ValueError("force_opti must be 'ols', 'gls', 'tls' or None.")
    if models and legacy_errors:
        raise ValueError("Use error_structure or sig_ref/sig_tba/corr_ref/corr_tba, without combining them.")
    if models and force_opti == "ols":
        raise ValueError("error_structure cannot be combined with force_opti='ols'.")
    if force_opti in ("gls", "tls") and not models and not legacy_errors:
        raise ValueError(f"{force_opti.upper()} requires observation errors for at least one elevation input.")
    if tls_method not in (None, "spatial", "independent"):
        raise ValueError("tls_method must be 'spatial' or 'independent'.")
    if tls_method == "spatial" and not models:
        raise ValueError("tls_method='spatial' requires input models through error_structure.")
    if gls_method not in ("approximate", "exact", "inducing"):
        raise ValueError("gls_method must be 'approximate', 'exact' or 'inducing'.")
    for name, value, minimum in (("gls_neighbors", gls_neighbors, 1), ("gls_rank", gls_rank, 0)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    return tls_method or ("spatial" if models else "independent")


def _gls_covariance_operator(
    coordinates: Sequence[NDArrayf],
    magnitudes: Sequence[NDArrayf],
    correlations: tuple[Callable[..., NDArrayf], ...],
    block_size: int,
) -> Any:
    """Build a linear_operator (library below GPyTorch) covariance from the input spatial error components."""

    import_optional("linear_operator")

    import torch
    from linear_operator.operators import LinearOperator

    class CovarianceOperator(LinearOperator):  # type: ignore[misc]
        """
        Multiply by the spatial covariance using blocks of observation pairs.

        Follows the custom operator interface:
        https://linear-operator.readthedocs.io/en/latest/custom_linear_operators.html
        """

        def __init__(
            self,
            coordinates: torch.Tensor,
            magnitudes: torch.Tensor,
            *,
            correlations: tuple[Callable[..., NDArrayf], ...],
            block_size: int,
        ) -> None:
            """Store coordinates and error magnitudes, without calculating pairwise covariances."""

            super().__init__(coordinates, magnitudes, correlations=correlations, block_size=block_size)
            self.coordinates = coordinates
            self.magnitudes = magnitudes
            self.correlations = correlations
            self.block_size = block_size

        def _size(self) -> torch.Size:
            """Return the number of observations along each covariance axis."""

            count = len(self.coordinates)
            return torch.Size((count, count))

        def _transpose_nonbatch(self) -> CovarianceOperator:
            """Return the same operator because the covariance is symmetric."""

            return self

        def _get_indices(
            self, row_index: torch.Tensor, col_index: torch.Tensor, *batch_indices: torch.Tensor
        ) -> torch.Tensor:
            """Calculate selected covariances, including rows needed by the preconditioner."""

            values = self.coordinates.new_zeros(torch.broadcast_shapes(row_index.shape, col_index.shape))
            for index, correlation in enumerate(self.correlations):
                differences = self.coordinates[row_index, index] - self.coordinates[col_index, index]
                distances = torch.linalg.vector_norm(differences, dim=-1).detach().numpy()
                scale = self.magnitudes[row_index, index] * self.magnitudes[col_index, index]
                values += scale * torch.as_tensor(correlation(distances), dtype=values.dtype)
            return values

        def _matmul(self, rhs: torch.Tensor) -> torch.Tensor:
            """Multiply all right-hand sides together while storing only one covariance block."""

            coordinates = self.coordinates.detach().numpy()
            magnitudes = self.magnitudes.detach().numpy()
            result = rhs.new_zeros(rhs.shape)
            count = len(coordinates)

            # Evaluate one triangle of blocks and use symmetry for the other triangle
            for row_start in range(0, count, self.block_size):
                rows = slice(row_start, min(row_start + self.block_size, count))
                for column_start in range(0, row_start + 1, self.block_size):
                    columns = slice(column_start, min(column_start + self.block_size, count))
                    # Each independent error component contributes its own spatial covariance
                    covariance = np.zeros((len(coordinates[rows]), len(coordinates[columns])))
                    for index, correlation in enumerate(self.correlations):
                        distances = scipy.spatial.distance.cdist(coordinates[rows, index], coordinates[columns, index])
                        scale = magnitudes[rows, index, None] * magnitudes[columns, index][None, :]
                        covariance += correlation(distances) * scale

                    # Accumulate products directly instead of storing a complete covariance matrix
                    block = torch.from_numpy(covariance)
                    result[rows].addmm_(block, rhs[columns])
                    if column_start != row_start:
                        result[columns].addmm_(block.T, rhs[rows])
            return result

    return CovarianceOperator(
        torch.from_numpy(np.stack(coordinates, axis=1)),
        torch.from_numpy(np.column_stack(magnitudes)),
        correlations=correlations,
        block_size=block_size,
    )


def _gls_fit_coefficients(
    design: NDArrayf, residuals: NDArrayf, initial_beta: NDArrayf, covariance: Any
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Solve GLS normal equations with the input observation covariance.

    residuals contains the response after subtracting design @ initial_beta. Solve for a correction and
    add it back to initial_beta. Known observation errors set the parameter covariance without residual scaling.
    """

    import torch
    from linear_operator import settings
    from linear_operator.operators import DenseLinearOperator

    # Apply the observation covariance to the residuals and design in one solve
    design_tensor = torch.from_numpy(design)
    values = torch.column_stack((torch.from_numpy(residuals), design_tensor))
    with torch.no_grad():
        weighted = covariance.solve(values)

        # Compute GLS coefficients and their covariance from the weighted normal equations
        # This is the standard GLS estimator documented in _fit_gls()
        normal = design_tensor.T @ weighted[:, 1:]
        normal = (normal + normal.T) * 0.5
        target = design_tensor.T @ weighted[:, 0]
        right_hand_sides = torch.column_stack((target, torch.eye(len(initial_beta), dtype=normal.dtype)))

        # Solve the small parameter system directly, even when observation solves use CG
        with settings.max_cholesky_size(len(initial_beta) + 1):
            solution = DenseLinearOperator(normal).solve(right_hand_sides)
        beta = torch.from_numpy(initial_beta) + solution[:, 0]
        covariance_beta = solution[:, 1:]
        standard_errors = torch.sqrt(covariance_beta.diagonal())
    return beta.numpy(), standard_errors.numpy(), covariance_beta.numpy()


def _gls_neighbors(
    coordinates: NDArrayf, neighbors: int, block_size: int
) -> Iterable[tuple[slice, NDArray[np.intp], NDArrayf]]:
    """
    Find the nearest preceding observations in blocks for Vecchia conditioning.

    A forest of KD-trees covers disjoint groups of preceding observations. Equal-sized groups are merged as
    blocks are added, so searches and tree construction avoid repeatedly scanning all preceding observations.
    Distances within the current block exclude observations that come later in the ordering.

    Neighbors are selected by Euclidean distance. The tree forest accelerates this search without changing
    the conditioning sets used by _gls_approximate() and _gls_inducing().
    """

    trees: list[tuple[int, int, cKDTree]] = []
    for start in range(0, len(coordinates), block_size):
        stop = min(start + block_size, len(coordinates))
        current = coordinates[start:stop]
        size = len(current)

        # Query every preceding group and select the closest candidates across groups
        previous_distances = []
        previous_indexes = []
        for first, last, tree in trees:
            number = min(neighbors, last - first)
            distances, indexes = tree.query(current, k=number)
            previous_distances.append(distances.reshape(size, number))
            previous_indexes.append(indexes.reshape(size, number) + first)

        # Earlier observations within this block are also eligible neighbors
        distances = scipy.spatial.distance.cdist(current, current)
        distances[np.triu_indices(size)] = np.inf
        number = min(neighbors, size)
        indexes = np.argpartition(distances, number - 1, axis=1)[:, :number]
        previous_distances.append(np.take_along_axis(distances, indexes, axis=1))
        previous_indexes.append(indexes + start)
        candidate_distances = np.column_stack(previous_distances)
        candidate_indexes = np.column_stack(previous_indexes)

        # The first observations have fewer than the requested neighbors and are handled together by GLS
        number = min(neighbors, candidate_distances.shape[1])
        closest = np.argpartition(candidate_distances, number - 1, axis=1)[:, :number]
        distances = np.take_along_axis(candidate_distances, closest, axis=1)
        indexes = np.take_along_axis(candidate_indexes, closest, axis=1)
        yield slice(start, stop), indexes, distances

        # Merge groups of equal size, as in a binary counter, to bound the number of trees
        first = start
        while trees and trees[-1][1] - trees[-1][0] == stop - first:
            first = trees.pop()[0]
        trees.append((first, stop, cKDTree(coordinates[first:stop])))


def _gls_approximate(
    xcoord: NDArrayf,
    ycoord: NDArrayf,
    X: NDArrayf,
    Y: NDArrayf,
    errors: _SampledErrors,
    neighbors: int = 30,
    rank: int = 64,
    jitter: float = 1e-3,
    block_size: int = 512,
    components: Sequence[tuple[NDArrayf, _CorrelationModel | None]] | None = None,
    component_coordinates: Sequence[NDArrayf] | None = None,
    factor_method: Literal["cholesky", "inducing"] = "cholesky",
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Fit GLS with pivoted Cholesky and local Vecchia conditioning.

    Return coefficients, standard errors and parameter covariance. Storage grows linearly at fixed rank and
    neighbor count. Samples within one block are exact. See https://doi.org/10.1214/19-STS755 for conditioning.

    For observation covariance C and global factor L, approximate the residual covariance R = C - L L.T
    by conditioning on neighbors from _gls_neighbors(). Whitening the residuals, design and L together
    lets linear_operator apply the Woodbury correction before solving the small normal equations.

    This low rank plus residual Vecchia construction is described by Gyger et al. (2026), Section 2.1:
    https://www.jmlr.org/papers/volume27/25-1549/25-1549.pdf#page=5
    The random ordering, Euclidean neighbors and per-component pivoted Cholesky factors are choices made here.

    factor_method="inducing" uses _gls_inducing_factor() instead of pivoted Cholesky. Both methods share
    the conditioning and fitting steps. Independent errors use diagonal weighting without optional dependencies.
    """

    # 1/ Prepare observations and their variances
    for name, value, minimum in (("neighbors", neighbors, 1), ("rank", rank, 0), ("block_size", block_size, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    if components is None:
        components = [
            (sigma, corr) for sigma, corr in ((errors[0], errors[1]), (errors[2], errors[3])) if sigma is not None
        ]
    if not components:
        raise ValueError("GLS requires observation errors for at least one elevation input.")

    # Order observations across the whole area
    count = len(Y)
    if count <= max(block_size, neighbors + 1):
        rank = 0
    order = np.random.default_rng(0).permutation(count)
    coordinates = np.column_stack((xcoord, ycoord))[order]
    design = X[order]
    initial_beta = np.linalg.lstsq(design, Y[order], rcond=None)[0]
    residuals = Y[order] - design @ initial_beta

    # Separate independent and spatial components
    # Independent variances are exact, jitter adds a small diagonal term for numerical stability
    diagonal = np.zeros(count)
    spatial = []
    for component_index, (sigma, correlation) in enumerate(components):
        if sigma is None:
            continue
        magnitude = sigma[order]
        if correlation is None:
            diagonal += magnitude**2
        else:
            locations = coordinates if component_coordinates is None else component_coordinates[component_index][order]
            spatial.append((magnitude, correlation[0], locations))
            diagonal += jitter * magnitude**2
    variance = diagonal.copy()
    for magnitude, correlation_function, _locations in spatial:
        variance += correlation_function(np.zeros(1))[0] * magnitude**2

    # Independent errors require only diagonal weighting
    if not spatial:
        weighted_design = design / variance[:, None]
        normal = design.T @ weighted_design
        covariance_beta = np.linalg.inv(normal)
        beta = initial_beta + np.linalg.solve(normal, weighted_design.T @ residuals)
        return beta, np.sqrt(np.diag(covariance_beta)), covariance_beta

    import_optional("linear_operator")

    import torch
    from linear_operator import settings
    from linear_operator.operators import (
        DenseLinearOperator,
        DiagLinearOperator,
        LowRankRootLinearOperator,
    )

    # 2/ Approximate broad spatial correlation with a small global factor
    # Standard pivoted Cholesky: Gardner et al. (2018), Section 4.1
    # https://arxiv.org/pdf/1809.11165#page=5
    factors = []
    for magnitude, correlation_function, locations in spatial:
        if factor_method == "inducing":
            factor = _gls_inducing_factor(locations, magnitude, correlation_function, min(rank, count))
        elif rank:
            spatial_covariance = _gls_covariance_operator([locations], [magnitude], (correlation_function,), block_size)
            with torch.no_grad():
                if torch.any(spatial_covariance.diagonal() > 0):
                    # The library tests residual trace, so scale its tolerance with observation count
                    factor = spatial_covariance.pivoted_cholesky(rank=min(rank, count), error_tol=1e-12 * count).numpy()
                    # Stop at the last finite column when roundoff exhausts the numerical rank
                    finite = np.all(np.isfinite(factor), axis=0)
                    if not np.all(finite):
                        factor = factor[:, : np.flatnonzero(~finite)[0]]
                else:
                    factor = np.empty((count, 0))
        else:
            factor = np.empty((count, 0))
        factors.append(factor)
    if len(factors) == 1:
        global_factor = factors[0]
    else:
        global_factor = np.column_stack(factors)
    del factors, factor

    # Subtract diag(L L.T) to obtain the residual variances diag(R)
    variance -= np.sum(global_factor**2, axis=1)
    right_hand_sides = np.column_stack((residuals, design, global_factor))
    global_factor = right_hand_sides[:, X.shape[1] + 1 :]

    # 3/ Whiten the remaining covariance using nearby observations
    neighbors = min(neighbors, count - 1)
    whitened_all = np.empty_like(right_hand_sides)

    # Whiten the first block with its full covariance
    block_size = max(block_size, neighbors + 1)
    for rows, indexes, distances in _gls_neighbors(coordinates, neighbors, block_size):
        if rows.start == 0:
            covariance = np.diag(diagonal[rows])
            for magnitude, correlation_function, locations in spatial:
                pair_distances = scipy.spatial.distance.cdist(locations[rows], locations[rows])
                covariance += correlation_function(pair_distances) * np.outer(magnitude[rows], magnitude[rows])
            covariance -= global_factor[rows] @ global_factor[rows].T
            cholesky = DenseLinearOperator(torch.from_numpy(covariance)).cholesky()
            whitened = cholesky.solve(torch.from_numpy(right_hand_sides[rows])).numpy()
        else:
            # Build each neighborhood covariance
            covariance = np.zeros((*indexes.shape, indexes.shape[1]))
            cross_covariance = np.zeros_like(distances)
            for magnitude, correlation_function, locations in spatial:
                neighbor_coordinates = locations[indexes]
                differences = neighbor_coordinates[:, :, None, :] - neighbor_coordinates[:, None, :, :]
                pair_distances = np.linalg.norm(differences, axis=-1)
                component_distances = np.linalg.norm(locations[rows, None] - neighbor_coordinates, axis=-1)
                neighbor_magnitude = magnitude[indexes]
                covariance += (
                    correlation_function(pair_distances)
                    * neighbor_magnitude[:, :, None]
                    * neighbor_magnitude[:, None, :]
                )
                cross_covariance += (
                    correlation_function(component_distances) * magnitude[rows, None] * neighbor_magnitude
                )

            # Subtract the global covariance factor
            neighbor_factor = global_factor[indexes]
            covariance -= neighbor_factor @ neighbor_factor.swapaxes(1, 2)
            cross_covariance -= np.einsum("br,bkr->bk", global_factor[rows], neighbor_factor)
            positions = np.arange(neighbors)
            covariance[:, positions, positions] += diagonal[indexes]

            # Gaussian conditioning: a = R_NN^-1 R_Ni and d = R_ii - R_iN a
            # These are the neighbor weights and conditional variance in Gyger et al. (2026), Eq. (4)
            with settings.max_cholesky_size(neighbors + 1):
                weights = (
                    DenseLinearOperator(torch.from_numpy(covariance))
                    .solve(torch.from_numpy(cross_covariance[..., None]))
                    .numpy()[..., 0]
                )
            conditional_variance = variance[rows] - np.einsum("bk,bk->b", cross_covariance, weights)
            if np.any(~np.isfinite(conditional_variance) | (conditional_variance <= 0)):
                raise ValueError("GLS requires a positive definite observation covariance.")

            # Whiten local errors with their conditional mean and variance
            # Each row becomes (z_i - a.T z_N) / sqrt(d), for every right-hand side z
            conditional_mean = np.einsum("bk,bkp->bp", weights, right_hand_sides[indexes])
            whitened = (right_hand_sides[rows] - conditional_mean) / np.sqrt(conditional_variance[:, None])

        whitened_all[rows] = whitened

    del right_hand_sides, global_factor

    # 4/ Integrate out the global factors and solve for the fitted parameters
    # Woodbury adds L L.T back to the Vecchia residual covariance using a small factor system
    # Rasmussen and Williams (2006), Eq. (A.9): https://gaussianprocess.org/gpml/chapters/RWA.pdf#page=3
    parameters = X.shape[1]
    factor_tensor = torch.from_numpy(whitened_all[:, parameters + 1 :])
    diagonal_tensor = factor_tensor.new_ones(count)
    covariance_operator = DiagLinearOperator(diagonal_tensor)
    if factor_tensor.shape[1]:
        # The whitened residual covariance is I, with global covariance (W L)(W L).T added back
        covariance_operator = LowRankRootLinearOperator(factor_tensor).add_diagonal(diagonal_tensor)

    # Standard GLS normal equations for the approximated covariance (see _fit_gls())
    return _gls_fit_coefficients(
        whitened_all[:, 1 : parameters + 1], whitened_all[:, 0], initial_beta, covariance_operator
    )


def _gls_inducing_factor(
    coordinates: NDArrayf, magnitude: NDArrayf, correlation: Callable[..., NDArrayf], rank: int
) -> NDArrayf:
    """
    Calculate a spatial covariance factor with GPyTorch inducing points.

    At inducing locations U, L L.T = D K_XU K_UU^-1 K_UX D, where D = diag(magnitude).
    This is the Nystrom approximation in Rasmussen and Williams (2006), Eq. (8.4):
    https://gaussianprocess.org/gpml/chapters/RW8.pdf#page=2
    K-means selects the locations geometrically, with the input kernel parameters fixed.
    """

    if rank == 0:
        return np.empty((len(coordinates), 0))

    import_optional("gpytorch")

    import gpytorch
    import torch
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits

    # Spread inducing points across the observed area
    # We use one thread on Windows to avoid MKL memory leak
    clustering_threads = 1 if sys.platform == "win32" else None
    with threadpool_limits(limits=clustering_threads, user_api="openmp"):
        centers = (
            MiniBatchKMeans(n_clusters=rank, n_init=1, max_iter=20, batch_size=4096, random_state=0)
            .fit(coordinates)
            .cluster_centers_
        )

    class InputKernel(gpytorch.kernels.Kernel):  # type: ignore[misc]
        """Evaluate the input correlation without changing its covariance model."""

        def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **kwargs: Any) -> torch.Tensor:
            """Calculate correlations for all requested pairs or corresponding observations."""

            differences = x1 - x2 if diag else x1[..., :, None, :] - x2[..., None, :, :]
            distances = torch.linalg.vector_norm(differences, dim=-1).numpy()
            return torch.from_numpy(correlation(distances))

    # Use only the global factor, since Vecchia conditioning accounts for C - L L.T separately
    # Disabling GPyTorch's diagonal correction avoids counting residual variance twice
    kernel = gpytorch.kernels.InducingPointKernel(
        InputKernel().double(),
        torch.from_numpy(centers),
        gpytorch.likelihoods.GaussianLikelihood().double(),
    ).double()
    kernel.train(False)
    kernel.requires_grad_(False)
    with torch.no_grad(), gpytorch.settings.sgpr_diagonal_correction(False):
        covariance = kernel(torch.from_numpy(coordinates)).evaluate_kernel()
        return magnitude[:, None] * covariance.root.to_dense().numpy()


def _gls_inducing(
    xcoord: NDArrayf,
    ycoord: NDArrayf,
    X: NDArrayf,
    Y: NDArrayf,
    errors: _SampledErrors,
    neighbors: int = 60,
    rank: int = 512,
    jitter: float = 1e-3,
    block_size: int = 512,
    components: Sequence[tuple[NDArrayf, _CorrelationModel | None]] | None = None,
    component_coordinates: Sequence[NDArrayf] | None = None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Fit GLS with GPyTorch inducing points and local Vecchia conditioning.

    Return coefficients, standard errors and parameter covariance. Storage grows linearly at fixed rank and
    neighbor count. See https://docs.gpytorch.ai/en/stable/kernels.html#gpytorch.kernels.InducingPointKernel
    and https://doi.org/10.1214/19-STS755. Samples within one block are exact.

    Use the same residual Vecchia construction as _gls_approximate(), with L from _gls_inducing_factor().
    With W the Vecchia whitening matrix, solve with I + (W L)(W L).T to account for global correlation.
    linear_operator applies its inverse before _gls_fit_coefficients() solves the standard GLS normal equations.
    """

    return _gls_approximate(
        xcoord,
        ycoord,
        X,
        Y,
        errors,
        neighbors,
        rank,
        jitter,
        block_size,
        components,
        component_coordinates,
        factor_method="inducing",
    )


#############################################
# GLS with the full observation covariance
#############################################


def _gls_lazy_gpytorch(
    xcoord: NDArrayf,
    ycoord: NDArrayf,
    X: NDArrayf,
    Y: NDArrayf,
    errors: _SampledErrors,
    cg_tol: float = 1e-3,
    max_preconditioner_size: int = 100,
    jitter: float = 1e-3,
    block_size: int = 512,
    components: Sequence[tuple[NDArrayf, _CorrelationModel | None]] | None = None,
    component_coordinates: Sequence[NDArrayf] | None = None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Fit GLS with the full covariance evaluated in bounded blocks.

    Return coefficients, standard errors and parameter covariance. Conjugate gradients avoid storing the N by N
    covariance, but each iteration still needs quadratic work. See https://arxiv.org/abs/1809.11165 for the solver.

    The "exact" option uses the full covariance, including jitter, with CG accuracy controlled by cg_tol.
    Gardner et al. (2018), Appendix A, Algorithm 2 describes batched conjugate gradients, and Section 4.1
    describes pivoted Cholesky preconditioning. Preconditioning changes convergence, while the covariance
    operator still evaluates all observation pairs.
    """
    # 1/ Prepare observations and a covariance operator
    # Import optional linear_operator dependencies
    import_optional("linear_operator")

    import linear_operator
    import torch
    from linear_operator.operators import DiagLinearOperator

    # Share memory with NumPy inputs
    if block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    coords = np.column_stack((xcoord, ycoord))

    # 2/ Sum the spatial covariances and observation variances
    # C_ij = sum_k sigma_ki sigma_kj rho_k(d_kij), with independent variances added on the diagonal
    # Jitter adds a small variance to each spatial component for numerical stability
    if components is None:
        components = [
            (sigma, corr) for sigma, corr in ((errors[0], errors[1]), (errors[2], errors[3])) if sigma is not None
        ]
    if not components:
        raise ValueError("GLS requires observation errors for at least one elevation input.")
    diagonal = np.zeros(len(coords))
    spatial_magnitudes = []
    spatial_coordinates = []
    correlations = []
    for component_index, (sigma, correlation) in enumerate(components):
        if sigma is None:
            continue
        sigma_noise = sigma
        if correlation is None:
            diagonal += sigma_noise**2
        else:
            spatial_magnitudes.append(sigma_noise)
            locations = coords if component_coordinates is None else component_coordinates[component_index]
            spatial_coordinates.append(locations)
            correlations.append(correlation[0])
            diagonal += jitter * sigma_noise**2

    # Use diagonal noise for the low rank preconditioner
    K_lazy = DiagLinearOperator(torch.from_numpy(diagonal))
    if spatial_magnitudes:
        spatial = _gls_covariance_operator(spatial_coordinates, spatial_magnitudes, tuple(correlations), block_size)
        # A zero regularization leaves no diagonal noise for the preconditioner to invert
        K_lazy = spatial + K_lazy if np.any(diagonal != 0) else spatial

    # 3/ Solve the weighted normal equations
    # Subtract an OLS fit so CG accuracy is set by residuals rather than large offsets
    initial_beta = torch.linalg.lstsq(Xt, Yt).solution
    residuals = Yt - Xt @ initial_beta

    # Use conjugate gradients above the block size
    cholesky_size = min(block_size, linear_operator.settings.max_cholesky_size.value())
    precondition_size = min(block_size + 1, linear_operator.settings.min_preconditioning_size.value())
    with (
        torch.no_grad(),
        linear_operator.settings.cg_tolerance(cg_tol),
        linear_operator.settings.max_preconditioner_size(max_preconditioner_size),
        linear_operator.settings.min_preconditioning_size(precondition_size),
        linear_operator.settings.max_cholesky_size(cholesky_size),
        linear_operator.settings.fast_computations(solves=True),
    ):
        return _gls_fit_coefficients(X, residuals.numpy(), initial_beta.numpy(), K_lazy)


def _fit_gls(
    x: NDArrayf,
    y: NDArrayf,
    design: NDArrayf,
    Y: NDArrayf,
    errors: _SampledErrors,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    components: Sequence[tuple[NDArrayf, _CorrelationModel | None]] | None = None,
    component_coordinates: Sequence[NDArrayf] | None = None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Fit the input linear design with the selected spatial GLS solver.

    component_coordinates supplies one (N, 2) coordinate array per covariance component to describe each input's
    native locations. The solvers return coefficients, standard errors and their covariance.

    All solvers use standard GLS: beta = (X.T C^-1 X)^-1 X.T C^-1 Y and
    Cov(beta) = (X.T C^-1 X)^-1, with known observation covariance C.
    See https://en.wikipedia.org/wiki/Generalized_least_squares#Method.
    _gls_approximate() and _gls_inducing() approximate C, while _gls_lazy_gpytorch() uses its full form.
    """

    component_options: dict[str, Any] = {} if components is None else {"components": components}
    if component_coordinates is not None:
        component_options["component_coordinates"] = component_coordinates
    if gls_method in ("approximate", "inducing"):
        solver = _gls_inducing if gls_method == "inducing" else _gls_approximate
        options: dict[str, Any] = {}
        if gls_neighbors is not None:
            options["neighbors"] = gls_neighbors
        if gls_rank is not None:
            options["rank"] = gls_rank
        beta, sd_beta, cov_beta = solver(
            xcoord=x, ycoord=y, X=design, Y=Y, errors=errors, **component_options, **options
        )
    elif gls_method == "exact":
        beta, sd_beta, cov_beta = _gls_lazy_gpytorch(
            xcoord=x, ycoord=y, X=design, Y=Y, errors=errors, **component_options
        )
    else:
        raise ValueError("gls_method must be 'approximate', 'exact' or 'inducing'.")

    return beta, sd_beta, cov_beta


#############################################
# TLS with errors in the response and design
#############################################


def _fit_tls(
    X: NDArrayf,
    Y: NDArrayf,
    cov_Y: NDArrayf,
    cov_XX: NDArrayf,
    cov_XY: NDArrayf | None = None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Fit an intercept and linear coefficients with known errors in the response and design.

    X has shape (variables, observations), cov_XX has shape (variables, variables, observations), and
    cov_XY optionally contains the covariance between each design variable and its response.

    This is weighted orthogonal distance regression with independent observations, as in Boggs et al.
    (1992), Eq. (1.8): https://docs.scipy.org/doc/external/odrpack_guide.pdf#page=21
    Within each observation, design and response errors may be correlated. _tls_score() differentiates
    the same objective after eliminating the observation corrections.
    """

    # Convert to weight, easy for a vector variance
    w_Y = 1 / cov_Y

    from scipy.odr import ODR, Data, Model, RealData, multilinear

    var_X = np.diagonal(cov_XX, axis1=0, axis2=1).T

    ratio_X = np.mean(cov_Y) / np.var(Y)
    logging.info(f"Y error/variance ratio: {ratio_X}")
    ratio_X = np.mean(var_X, axis=1) / np.var(X, axis=1)
    logging.info(f"X error/variance ratio: {ratio_X}")

    # TODO: Move those to tests
    # ind_symmetric = [np.all(np.array_equal(cov_XX[:, :, i], cov_XX[:, :, i].T)) for i in range(cov_XX.shape[-1])]
    # ind_pos_semidef = np.array([np.all(np.linalg.eigvals(cov_XX[:, :, i]) > 0) for i in range(cov_XX.shape[-1])])
    #
    # indices_wrong = np.arange(len(ind_pos_semidef))[ind_pos_semidef]
    #
    # for i in range(len(indices_wrong)):
    #     print(f"Variance: {var_h_grid[indices_wrong[i]]}")
    #     print(f"Gradient X: {gx[indices_wrong[i]]}")
    #     print(f"Gradient Y: {gy[indices_wrong[i]]}")
    #     print(f"X: {x[indices_wrong[i]]}")
    #     print(f"Y: {y[indices_wrong[i]]}")
    #     print(f"Z: {z[indices_wrong[i]]}")

    # Regularize the design covariance before separating correlated observation variables
    # This is a numerical safeguard for nearly dependent design variables
    regularization = 1e-5 * np.trace(cov_XX, axis1=0, axis2=1) / cov_XX.shape[0]
    cov_XX = cov_XX + np.eye(cov_XX.shape[0])[:, :, None] * regularization

    # Separate response and design errors before fitting correlated observation variables
    # X' = X - Cov(X,Y) / Var(Y) * Y has zero covariance with Y
    # Its covariance is the Gaussian Schur complement in Rasmussen and Williams (2006), Eq. (A.6)
    # https://gaussianprocess.org/gpml/chapters/RWA.pdf#page=2
    model = multilinear
    if cov_XY is not None:
        response_scale = cov_XY / cov_Y
        X = X - response_scale * Y
        cov_XX = cov_XX - np.einsum("in,jn->ijn", cov_XY, response_scale)

        # Substitute X = X' + response_scale * Y into Y = beta[0] + beta[1:].T X
        def correlated_model(beta: NDArrayf, variables: NDArrayf) -> NDArrayf:
            """Calculate the response after removing its covariance with the design."""

            return (beta[0] + beta[1:] @ variables) / (1 - beta[1:] @ response_scale)

        model = Model(correlated_model)

    # Invert each observation covariance to obtain weights (observations are assumed uncorrelated)
    w_XX = RealData(x=X, y=Y, covx=cov_XX).wd

    # rd = RealData(x=X, y=Y, covx=cov_XX, covy=cov_Y)
    rd = Data(x=X, y=Y, we=w_Y, wd=w_XX)
    # Fit one coefficient per input variable and the vertical translation as an intercept
    odr = ODR(rd, model, beta0=np.zeros(X.shape[0] + 1))

    output = odr.run()
    # logging.info("TLS summary from scipy.odr:")
    # logging.info(output.pprint())

    # Get output
    beta = output.beta
    cov_beta = output.cov_beta
    # Known observation errors set uncertainty independently of the fitted residual scatter
    # SciPy returns cov_beta without residual scaling (sd_beta includes it)
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.odr.Output.html
    sd_beta = np.sqrt(np.diag(cov_beta))

    return beta, sd_beta, cov_beta


def _tls_score(
    beta: NDArray[Any],
    variables: NDArray[Any],
    response: NDArray[Any],
    variance_y: NDArray[Any],
    covariance_x: NDArray[Any],
    covariance_xy: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """
    Calculate each observation's derivative of the profiled TLS objective.

    Eliminating observation corrections from the linear ODR objective in _fit_tls() gives sum(r_i**2 / v_i).
    For slopes b = beta[1:], r_i = Y_i - beta[0] - X_i.T b and
    v_i = Var(Y_i) + b.T Cov(X_i) b - 2 Cov(X_i,Y_i).T b.
    We differentiate this expression directly, including the change in v_i with b.
    """

    # Match the covariance ridge used by _fit_tls()
    covariance_x = covariance_x.transpose(2, 0, 1)
    regularization = 1e-5 * np.trace(covariance_x, axis1=1, axis2=2) / covariance_x.shape[1]
    covariance_x = covariance_x + regularization[:, None, None] * np.eye(covariance_x.shape[1])
    design = np.column_stack((np.ones(len(response)), variables.T))

    # Propagate response and design errors into the residual variance v_i
    residual = response - design @ beta
    covariance_beta = covariance_x @ beta[1:]
    variance = variance_y + covariance_beta @ beta[1:]
    if covariance_xy is not None:
        variance -= 2 * covariance_xy.T @ beta[1:]
        covariance_beta -= covariance_xy.T

    # Apply d(r^2/v) = 2r/v dr - r^2/v^2 dv to the intercept and slopes
    variance_derivative = np.column_stack((np.zeros(len(response)), 2 * covariance_beta))
    return -2 * design * (residual / variance)[:, None] - variance_derivative * (residual**2 / variance**2)[:, None]


##################################
# Affine coregistration methods
##################################

##################
# 1/ Nuth and Kääb
##################


def _nuth_kaab_fit_func(xx: NDArrayf, *params: tuple[float, float, float]) -> NDArrayf:
    """
    Nuth and Kääb (2011) fitting function.

    Describes the elevation differences divided by the slope tangent (y) as a 1D function of the aspect.

    y(x) = a * cos(b - x) + c

    where y = dh/tan(slope) and x = aspect.

    :param xx: The aspect in radians.
    :param params: Parameters a, b and c of above function.

    :returns: Estimated y-values with the same shape as the given x-values
    """
    return params[0] * np.cos(params[1] - xx) + params[2]


def _design_matrix_nuth_kaab(xdata: NDArrayf) -> NDArrayf:
    """
    Build the OLS design matrix for the linearized Nuth and Kääb (2011) fit.

    The original model a*cos(b-x)+c is rewritten as A*cos(x) + B*sin(x) + c via the cosine
    subtraction identity, where A=a*cos(b) and B=a*sin(b). The design matrix columns are
    [cos(aspect), sin(aspect), 1].

    :param xdata: 1D array of aspect values in radians.

    :returns: Design matrix of shape (N, 3).
    """
    return np.column_stack([np.cos(xdata), np.sin(xdata), np.ones(len(xdata))])


def _nuth_kaab_bin_fit(
    dh: NDArrayf,
    slope_tan: NDArrayf,
    aspect: NDArrayf,
    params_fit_or_bin: InFitOrBinDict,
) -> tuple[float, float, float]:
    """
    Optimize the Nuth and Kääb (2011) function based on observed values of elevation differences, slope tangent and
    aspect at the same locations, using either fitting or binning + fitting.

    The default optimizer uses the linearized formulation a*cos(b-x)+c = A*cos(x) + B*sin(x) + c, where
    A=a*cos(b) and B=a*sin(b). A user-provided optimizer instead receives the original non-linear function.

    :param dh: 1D array of elevation differences (in georeferenced unit, typically meters).
    :param slope_tan: 1D array of slope tangent (unitless).
    :param aspect: 1D array of aspect (units = radians).
    :param params_fit_or_bin: Dictionary of parameters for fitting or binning.

    :returns: Horizontal offsets in pixels and the fitted constant in slope-normalized units.
        The fitted constant is not a vertical translation.
    """

    # Slope tangents near zero were removed beforehand, so errors should never happen here
    with np.errstate(divide="ignore", invalid="ignore"):
        y = dh / slope_tan
        valids = np.isfinite(y)
        y = y[valids]
        dh = dh[valids]
        aspect = aspect[valids]

    # Trim if required
    if "trim_residuals" in params_fit_or_bin.keys() and params_fit_or_bin["trim_residuals"]:
        ind = index_trimmed(
            y,
            central_estimator=params_fit_or_bin["trim_central_statistic"],
            spread_estimator=params_fit_or_bin["trim_spread_statistic"],
            spread_coverage=params_fit_or_bin["trim_spread_coverage"],
            iterative=params_fit_or_bin["trim_iterative"],
        )
        logging.info(f"Trimmed {np.count_nonzero(ind)} residuals.")
        # Keep data not trimmed
        y = y[~ind]
        aspect = aspect[~ind]

    # Require variation in aspect to distinguish a horizontal shift from the fitted constant
    _check_fit_rank(_design_matrix_nuth_kaab(aspect), ("tx", "ty", "offset"), "NuthKaab")

    # Prepare an initial estimate for optimizers that use the original non-linear model
    p0 = (3 * np.nanstd(y) / (2**0.5), 0.0, np.nanmean(y))

    # For this type of method, the procedure can only be fit, or bin + fit (binning alone does not estimate parameters)
    if params_fit_or_bin["fit_or_bin"] not in ["fit", "bin_and_fit"]:
        raise ValueError("Nuth and Kääb method only supports 'fit' or 'bin_and_fit'.")

    # Define the fixed Nuth and Kääb model inputs
    params_fit_or_bin["fit_func"] = _nuth_kaab_fit_func

    params_fit_or_bin["nd"] = 1
    params_fit_or_bin["bias_var_names"] = ["aspect"]

    # Run bin and/or fit; if design_matrix_func is set and "ols" is optimizer, it runs _ols_fit internally
    _, results = _bin_or_and_fit_nd(
        fit_or_bin=params_fit_or_bin["fit_or_bin"],
        params_fit_or_bin=params_fit_or_bin,
        values=y,
        bias_vars={"aspect": aspect},
        design_matrix_func=_design_matrix_nuth_kaab,
        p0=p0,
    )
    assert results is not None

    # OLS fits A*cos(x) + B*sin(x) + c, so it returns Cartesian coefficients rather than the amplitude and phase
    # returned by optimizers fitting a*cos(b-x) + c
    if params_fit_or_bin["fit_optimizer"] == "ols":
        northing_offset, easting_offset, normalized_offset = results[0]
    else:
        amplitude, phase, normalized_offset = results[0]
        easting_offset = amplitude * np.sin(phase)
        northing_offset = amplitude * np.cos(phase)

    return float(easting_offset), float(northing_offset), float(normalized_offset)


def _nuth_kaab_interpolate(
    sub_rst: RasterBase,
    sub_pts: NDArrayf,
    coordinates: tuple[NDArrayf, NDArrayf],
    sub_gradx: RasterBase,
    sub_grady: RasterBase,
    min_slope: float,
    mp_config: MultiprocConfig | None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """Interpolate raster elevations and gradients, excluding invalid values and slopes below the threshold."""

    coords_x, coords_y = coordinates

    # Calculate the elevation difference with offsets at the same XY locations
    # (continuous grid minus other elevations)
    dh_step = (
        np.asarray(sub_rst.interp_at_points((coords_x, coords_y), method="linear", as_array=True, mp_config=mp_config))
        - sub_pts
    )

    # Evaluate auxiliary variables at the same shifted XY locations
    gradx = np.asarray(
        sub_gradx.interp_at_points((coords_x, coords_y), method="linear", as_array=True, mp_config=mp_config)
    )
    grady = np.asarray(
        sub_grady.interp_at_points((coords_x, coords_y), method="linear", as_array=True, mp_config=mp_config)
    )

    # Original NK slope/aspect from raw pixel gradients
    slope_tan = np.sqrt(gradx**2 + grady**2)
    aspect = np.arctan2(-gradx, grady)
    aspect += np.pi

    # Interpolating with an offset creates new invalid values, so the subsample is reduced
    # Check the slope in map units after interpolating the pixel gradients
    inverse = ~sub_rst.transform
    slope_x = inverse.a * gradx + inverse.d * grady
    slope_y = inverse.b * gradx + inverse.e * grady
    map_slope_tan = np.sqrt(slope_x**2 + slope_y**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = dh_step / slope_tan
    mask_valid = (
        np.isfinite(y) & np.isfinite(aspect) & np.isfinite(slope_tan) & (map_slope_tan > np.tan(np.deg2rad(min_slope)))
    )

    if np.count_nonzero(mask_valid) == 0:
        raise ValueError(
            "The subsample contains no more valid values. This can happen is the horizontal shift to "
            "correct is very large, or if the algorithm diverged. To ensure all possible points can "
            "be used at any iteration step, use subsample=1."
        )
    dh_step = dh_step[mask_valid]
    slope_tan = slope_tan[mask_valid]
    aspect = aspect[mask_valid]

    return dh_step, slope_tan, aspect


def _nuth_kaab_iteration_step(
    coords_offsets: tuple[float, float, float],
    sub_rst: RasterBase,
    sub_pts: NDArrayf,
    sub_coords: tuple[NDArrayf, NDArrayf],
    sub_gradx: RasterBase,
    sub_grady: RasterBase,
    res: tuple[float, float],
    params_fit_bin: InFitOrBinDict,
    min_slope: float,
    vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]],
    mp_config: MultiprocConfig | None = None,
) -> tuple[tuple[float, float, float], dict[str, float], None]:
    """
    Iteration step of Nuth and Kääb (2011), using LZD-like preprocessing.

    Returns newly incremented coordinate offsets, and new statistic to compare to tolerance to reach.

    :param coords_offsets: Coordinate offsets at this iteration (easting, northing, vertical) in georeferenced unit.
    :param sub_rst: Reference DEM raster sampled during each iteration.
    :param sub_pts: Subsampled elevation for the other elevation data (DEM or point) as 1D array.
    :param sub_coords: Subsampled X/Y coordinates arrays for point or second DEM input as 1D arrays.
    :param sub_gradx: Raster of the gradient in X.
    :param sub_grady: Raster of the gradient in Y.
    :param res: Resolution of X/Y grid.
    :param params_fit_bin: Dictionary of fitting and binning parameters.
    :param min_slope: Minimum terrain slope in degrees.
    :param vshift_reduc_func: Function estimating the vertical offset from valid elevation differences.
    :param mp_config: Worker settings for interpolating the raster values.

    :return X/Y/Z offsets, Horizontal tolerance.
    """

    # Apply horizontal offsets to subsampled coordinates
    coords_y = sub_coords[1] - coords_offsets[1]
    coords_x = sub_coords[0] - coords_offsets[0]

    dh_step, slope_tan, aspect = _nuth_kaab_interpolate(
        sub_rst, sub_pts, (coords_x, coords_y), sub_gradx, sub_grady, min_slope, mp_config
    )

    # Estimate an absolute Z offset because the fitted sinusoid constant is not a vertical translation
    vshift = float(vshift_reduc_func(dh_step))
    dh_step -= vshift

    # Estimate the horizontal shift from the implementation by Nuth and Kääb (2011)
    easting_offset, northing_offset, _ = _nuth_kaab_bin_fit(
        dh=dh_step,
        slope_tan=slope_tan,
        aspect=aspect,
        params_fit_or_bin=params_fit_bin,
    )

    # Compute statistic on offset to know if it reached tolerance
    # The easting and northing are here in pixels because of the slope/aspect derivation
    offset_translation = float(np.sqrt((easting_offset * res[0]) ** 2 + (northing_offset * res[1]) ** 2))
    step_statistics = {"translation": offset_translation}

    # Increment the offsets by the new offset
    new_coords_offsets = (
        coords_offsets[0] + easting_offset * res[0],
        coords_offsets[1] + northing_offset * res[1],
        float(vshift),
    )

    return new_coords_offsets, step_statistics, None


def nuth_kaab(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    tolerance_translation: float | None,
    max_iterations: int,
    params_fit_or_bin: InFitOrBinDict,
    params_random: InRandomDict,
    weights: NDArrayf | None = None,
    min_slope: float = 1.0,
    vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]] = np.median,
    **kwargs: Any,
) -> tuple[tuple[float, float, float], int, OutIterativeDict]:
    """
    Nuth and Kääb (2011) iterative coregistration.

    This function subsamples input data, then runs Nuth and Kääb iteration steps to optimize its fit function until
    convergence or a maximum of iterations is reached.

    :param min_slope: Minimum terrain slope in degrees, checked before sampling and after interpolation.
    :param vshift_reduc_func: Function used to center each iteration and estimate Z at the final X/Y alignment.

    :return: Final estimated offset: east, north, vertical (in georeferenced units).
    """

    mp_config = kwargs.pop("mp_config", None)
    temporary_files = kwargs.pop("temporary_files", None)
    ref_elev, tba_elev = _prepare_affine_inputs(ref_elev, tba_elev, mp_config, temporary_files)

    logging.info("Running Nuth and Kääb (2011) coregistration")

    # Check that DEM CRS is projected, otherwise slope is not correctly calculated
    if not ref_elev.crs.is_projected:
        raise NotImplementedError(
            f"NuthKaab coregistration only works with a projected CRS, current CRS is {ref_elev.crs}. Reproject "
            f"your DEMs with DEM.reproject() in a local projected CRS such as UTM, that you can find "
            f"using DEM.get_metric_crs()."
        )

    # Calculate gradients before selecting valid raster or point elevations
    grid_dem = ref_elev if _is_raster(ref_elev) else tba_elev
    if not _is_raster(grid_dem):
        raise TypeError("NuthKaab requires a DEM raster as the continuous grid to derive slope/aspect.")
    gradients = _dem_geometry(grid_dem, False, mp_config, temporary_files, pixel_gradients=True, min_slope=min_slope)
    sub_gradx, sub_grady = gradients["gradient_x"], gradients["gradient_y"]

    # First, enforce identical XY sampling
    sub_ref, sub_tba, _ = _sample_coreg_inputs(
        subsample=params_random["subsample"],
        random_state=params_random["random_state"],
        ref_elev=ref_elev,
        tba_elev=tba_elev,
        inlier_mask=inlier_mask,
        sampling_strategy="same_xy",
        aux_vars=gradients,
        aux_tied_to="ref" if _is_raster(ref_elev) else "tba",
        mp_config=mp_config,
    )

    # Simplify output given that the X/Y coordinates are the same
    sub_coords = (sub_ref[0, :], sub_ref[1, :])
    sub_ref = sub_ref[2, :]
    sub_tba = sub_tba[2, :]

    # Define the continuous grid used for dh and for deriving slope/aspect (same logic as LZD)
    sub_rst = _prepare_interpolation_raster(grid_dem)
    if _is_raster(ref_elev):
        sub_pts = sub_tba
        ref = "rst"
    else:
        sub_pts = sub_ref
        ref = "pts"

    # Initialise east, north and vertical offset variables (these will be incremented up and down)
    initial_offset = (0.0, 0.0, 0.0)
    res = grid_dem.res

    # Iterate through method of Nuth and Kääb (2011) until tolerance or max number of iterations is reached
    constant_inputs = (
        sub_rst,
        sub_pts,
        sub_coords,
        sub_gradx,
        sub_grady,
        res,
        params_fit_or_bin,
        min_slope,
        vshift_reduc_func,
        mp_config,
    )
    final_offsets, _, output_iterative, _ = _iterate_method(
        method=_nuth_kaab_iteration_step,
        iterating_input=initial_offset,
        constant_inputs=constant_inputs,
        tolerances={"translation": tolerance_translation},
        max_iterations=max_iterations,
    )

    # Re-estimate Z at the final X/Y alignment without another horizontal fit
    final_coordinates = (sub_coords[0] - final_offsets[0], sub_coords[1] - final_offsets[1])
    final_dh, _, _ = _nuth_kaab_interpolate(
        sub_rst, sub_pts, final_coordinates, sub_gradx, sub_grady, min_slope, mp_config
    )
    final_offsets = (final_offsets[0], final_offsets[1], float(vshift_reduc_func(final_dh)))
    subsample_final = len(sub_pts)

    # Change sign of output if reference was the point dataset
    if ref == "pts":
        final_offsets = (-final_offsets[0], -final_offsets[1], -final_offsets[2])

    return final_offsets, subsample_final, output_iterative


####################
# 2/ Dh minimization
####################


def _dh_minimize_fit(
    grid_dem: RasterBase,
    points: NDArrayf,
    grid_is_reference: bool,
    params_fit_or_bin: InFitOrBinDict,
    mp_config: MultiprocConfig | None = None,
    **kwargs: Any,
) -> tuple[float, float, float]:
    """
    Optimize the statistical dispersion of the elevation differences residuals.

    :param grid_dem: Raster interpolated at each candidate horizontal offset.
    :param points: Sampled point X/Y/Z coordinates as a 3-by-N array.
    :param grid_is_reference: Whether the raster supplies the reference elevations.
    :param mp_config: Worker settings for interpolating the raster at the shifted coordinates.
    :param params_fit_or_bin: Parameters for fitting or binning.

    :return: Optimized offsets (easing, northing, vertical) in georeferenced unit.
    """
    # Define partial function
    loss_func = params_fit_or_bin["fit_loss_func"]
    if not callable(loss_func):
        raise TypeError("DhMinimize requires a callable fit_loss_func.")
    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    assert callable(fit_minimizer)

    def difference(shift_x: float, shift_y: float) -> NDArrayf:
        """Calculate elevation differences at the shifted point coordinates."""

        # Reverse coordinate offsets and residual signs when sampling the reference raster
        direction = -1 if grid_is_reference else 1
        coordinates = (points[0] + direction * shift_x, points[1] + direction * shift_y)
        values = grid_dem.interp_at_points(coordinates, method="linear", as_array=True, mp_config=mp_config)
        return direction * (points[2] - np.asarray(values))

    def fit_func(coords_offsets: tuple[float, float]) -> np.floating[Any]:
        residuals = difference(coords_offsets[0], coords_offsets[1]).flatten()
        return loss_func(residuals)

    # Initial offset near zero
    init_offsets = (0, 0)

    # Default parameters depending on optimizer used
    if fit_minimizer == scipy.optimize.minimize:
        if "method" not in kwargs.keys():
            kwargs.update({"method": "Nelder-Mead"})
            # This method has trouble when initialized with 0,0, so defaulting to 1,1
            # (tip from Simon Gascoin: https://github.com/GlacioHack/xdem/pull/595#issuecomment-2387104719)
            init_offsets = (1, 1)

    results = fit_minimizer(fit_func, init_offsets, **kwargs)

    # Get final offsets with the right sign direction
    offset_east = -results.x[0]
    offset_north = -results.x[1]
    offset_vertical = float(np.nanmedian(difference(-offset_east, -offset_north)))

    return offset_east, offset_north, offset_vertical


def dh_minimize(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    params_random: InRandomDict,
    params_fit_or_bin: InFitOrBinDict,
    weights: NDArrayf | None = None,
    **kwargs: Any,
) -> tuple[tuple[float, float, float], int]:
    """
    Elevation difference minimization coregistration method, for any point-raster or raster-raster input,
    including subsampling and interpolation to the same points.

    :return: Final estimated offset: east, north, vertical (in georeferenced units).
    """

    logging.info("Running dh minimization coregistration.")

    mp_config = kwargs.pop("mp_config", None)
    temporary_files = kwargs.pop("temporary_files", None)
    ref_elev, tba_elev = _prepare_affine_inputs(ref_elev, tba_elev, mp_config, temporary_files)

    # Perform preprocessing: subsampling inputs
    reference, aligned, _ = _sample_coreg_inputs(
        ref_elev,
        tba_elev,
        inlier_mask,
        subsample=params_random["subsample"],
        random_state=params_random["random_state"],
        mp_config=mp_config,
    )
    grid_is_reference = not _is_raster(tba_elev)
    grid_dem = _prepare_interpolation_raster(ref_elev if grid_is_reference else tba_elev)
    points = aligned if grid_is_reference else reference

    # Perform fit
    # TODO: To match original implementation, need to add back weight support for point data
    final_offsets = _dh_minimize_fit(grid_dem, points, grid_is_reference, params_fit_or_bin, mp_config=mp_config)
    subsample_final = reference.shape[1]

    return final_offsets, subsample_final


###################
# 3/ Vertical shift
###################


def vertical_shift(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    params_random: InRandomDict,
    vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]],
    weights: NDArrayf | None = None,
    **kwargs: Any,
) -> tuple[float, int]:
    """
    Vertical shift coregistration, for any point-raster or raster-raster input, including subsampling.
    """

    logging.info("Running vertical shift coregistration")

    # Pre-process point-raster inputs to the same subsampled points
    sub_ref, sub_tba, _ = _sample_coreg_inputs(
        mp_config=kwargs.get("mp_config"),
        subsample=params_random["subsample"],
        random_state=params_random["random_state"],
        ref_elev=ref_elev,
        tba_elev=tba_elev,
        inlier_mask=inlier_mask,
        # Enforce identical X/Y samples so the elevation differences describe the same locations
        sampling_strategy="same_xy",
    )
    # Get elevation difference
    dh = sub_ref[2] - sub_tba[2]

    # Get vertical shift on subsa weights if those were provided.
    vshift = float(vshift_reduc_func(dh) if weights is None else vshift_reduc_func(dh, weights))  # type: ignore

    # TODO: We might need to define the type of bias_func with Callback protocols to get the optional argument,
    # TODO: once we have the weights implemented

    logging.info("Vertical shift estimated")

    # Get final subsample size
    subsample_final = sub_ref.shape[1]

    return vshift, subsample_final


############################
# 4/ Iterative closest point
############################


def _icp_fit_func(
    inputs: tuple[NDArrayf, NDArrayf, NDArrayf | None],
    t1: float,
    t2: float,
    t3: float,
    alpha1: float,
    alpha2: float,
    alpha3: float,
    method: Literal["point-to-point", "point-to-plane"],
    linearized: bool = False,
    weights: NDArrayf | None = None,
    axis_weights: NDArrayf | None = None,
) -> NDArrayf:
    """
    Fit function of ICP, a rigid transformation with 6 parameters (3 translations and 3 rotations) between closest
    points (that are fixed for this optimization and located at the same indexes, and update at each iterative step).

    If method is "point-to-plane" and linearized=True, returns the Low (2004) linearized residual r = A x - B
    for x = [alpha1, alpha2, alpha3, t1, t2, t3] (internally mapped from (t, alpha) args).
    See Low (2004), https://www.comp.nus.edu.sg/~lowkl/publications/lowk_point-to-plane_icp_techrep.pdf for the
    "point-to-plane" approximation.

    If weights is provided, applies weighted LS as sqrt(w_i) * r_i (per correspondence).

    :param inputs: Constant input for the fit function: three arrays of size 3xN, for the reference point cloud, the
        to-be-aligned point cloud ordered for its nearest points to the reference, and the plane normals.
    :param t1: Translation in X.
    :param t2: Translation in Y.
    :param t3: Translation in Z.
    :param alpha1: Rotation around X.
    :param alpha2: Rotation around Y.
    :param alpha3: Rotation around Z.
    :param method: Method of iterative closest point registration, either "point-to-point" of Besl and McKay (1992)
        that minimizes 3D distances, or "point-to-plane" of Chen and Medioni (1992) that minimizes 3D distances
        projected on normals.

    :return: Array of distances between closest points.
    """

    # Get inputs
    ref, tba, norm = inputs

    # Per point weights
    w_sqrt = None if weights is None else np.sqrt(weights)

    # Axis weights
    if axis_weights is None:
        sqrt_w_axis = None
        w_axis = None
    else:
        w_axis = np.asarray(axis_weights, dtype=float).reshape(3)
        sqrt_w_axis = np.sqrt(np.clip(w_axis, 0.0, None))

    # 1/ Point-to-point method, from Besl and McKay (1992), https://doi.org/10.1117/12.57955
    if method == "point-to-point":
        # No linearization possible, get the exact transformation
        matrix = matrix_from_translations_rotations(t1, t2, t3, alpha1, alpha2, alpha3, use_degrees=False)
        trans_tba = _apply_matrix_pts_mat(mat=tba, matrix=matrix)

        # Vector residuals (3, N)
        r = trans_tba - ref

        # Apply axis weight for anisotropic X/Y versus Z (3, N)
        if sqrt_w_axis is not None:
            r = r * sqrt_w_axis[:, None]

        # Apply per-point weights (3, N)
        if w_sqrt is not None:
            r = r * w_sqrt[None, :]

        # Return 1D residual vector
        res = r.reshape(-1)

    # 2/ Point-to-plane used the normals, from Chen and Medioni (1992), https://doi.org/10.1016/0262-8856(92)90066-C
    # A priori, this method is faster based on Rusinkiewicz and Levoy (2001), https://doi.org/10.1109/IM.2001.924423
    elif method == "point-to-plane":
        assert norm is not None
        # If using linearized point-to-plane (Low, 2004)
        if linearized:
            # Work in Nx3 for dot products
            p = tba.T  # (N,3)
            q = ref.T  # (N,3)
            n = norm.T  # (N,3)

            # Build residual directly without forming A explicitly
            A_rot = np.cross(p, n)  # (N,3)
            A_trans = n  # (N,3)
            B = np.sum(n * (q - p), axis=1)  # (N,)
            alpha = np.array([alpha1, alpha2, alpha3], dtype=float)  # (3,)
            t = np.array([t1, t2, t3], dtype=float)  # (3,)
            res = (A_rot @ alpha) + (A_trans @ t) - B  # (N,)

        else:
            # Otherwise, use nonlinear point-to-plane
            matrix = matrix_from_translations_rotations(t1, t2, t3, alpha1, alpha2, alpha3, use_degrees=False)
            trans_tba = _apply_matrix_pts_mat(mat=tba, matrix=matrix)

            # Distance projected on 3D normal
            diffs = (trans_tba - ref) * norm
            res = np.sum(diffs, axis=0)  # shape (N,)

        # Axis weighting for plane residuals
        if w_axis is not None:
            # The norm is (3, N)
            normal_variance = np.sum(norm * norm / w_axis[:, None], axis=0)  # (N,)
            res = res / np.sqrt(normal_variance)

        # Apply per-point weight
        if w_sqrt is not None:
            res = w_sqrt * res
    else:
        raise ValueError("ICP method must be 'point-to-point' or 'point-to-plane'.")

    return res


def _icp_tls_observations(
    ref: NDArray[Any],
    tba: NDArray[Any],
    gx: NDArray[Any],
    gy: NDArray[Any],
    variances: tuple[NDArrayf, NDArrayf, NDArrayf, NDArrayf],
    moving_axis: NDArrayf,
    only_translation: bool,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Calculate the linear ICP variables and their height and gradient error covariances."""

    # Divide the plane equation by its vertical normal to use a vertical translation as the intercept
    x, y, z = tba
    separation_x, separation_y = ref[0] - x, ref[1] - y
    response = ref[2] - z - gx * separation_x - gy * separation_y
    variables = np.stack((-gx, -gy, y + gy * z, -x - gx * z, gx * y - gy * x))
    derivative_x = np.stack((-np.ones_like(x), np.zeros_like(x), np.zeros_like(x), -z, y))
    derivative_y = np.stack((np.zeros_like(x), -np.ones_like(x), z, np.zeros_like(x), -x))

    # Moving height errors also change the rotation columns after the accumulated rigid transform
    ax, ay, az = moving_axis
    derivative_height = np.stack((np.zeros_like(x), np.zeros_like(x), ay + gy * az, -ax - gx * az, gx * ay - gy * ax))
    projected_height = az - gx * ax - gy * ay
    if only_translation:
        variables = variables[:2]
        derivative_x, derivative_y, derivative_height = derivative_x[:2], derivative_y[:2], derivative_height[:2]

    # Normal errors affect both the response and design when the paired points have different X/Y coordinates
    variance_ref, variance_tba, variance_gx, variance_gy = variances
    covariance_y = variance_ref.copy()
    covariance_x = np.zeros((len(variables), len(variables), len(x)), dtype=np.result_type(ref, tba, gx, gy))
    covariance_xy = np.zeros(variables.shape, dtype=np.result_type(ref, tba, gx, gy))
    for derivative, response_derivative, variance in (
        (derivative_height, -projected_height, variance_tba),
        (derivative_x, -separation_x, variance_gx),
        (derivative_y, -separation_y, variance_gy),
    ):
        covariance_y = covariance_y + response_derivative**2 * variance
        covariance_x += np.einsum("in,jn,n->ijn", derivative, derivative, variance)
        covariance_xy += derivative * (response_derivative * variance)
    return variables, response, covariance_y, covariance_x, covariance_xy


def _icp_fit_gls_tls(
    ref: NDArrayf,
    tba: NDArrayf,
    normals: NDArrayf,
    only_translation: bool,
    error_structure: Mapping[str, gu.ErrorStructure],
    error_predictors: Mapping[str, Mapping[str, Any]],
    error_samples: tuple[NDArrayf, NDArrayf],
    error_indices: tuple[NDArray[np.intp], NDArray[np.intp]],
    pixel_size: float | tuple[float, float],
    scale: float,
    moving_axis: NDArrayf,
    force_opti: Literal["gls", "tls"] | None = None,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    tls_method: Literal["spatial", "independent"] = "spatial",
    sampled_errors: _SampledErrors | None = None,
) -> tuple[NDArrayf, NDArrayf]:
    """
    Fit linearized point-to-plane ICP with the shared GLS or TLS solvers.

    Covariance components use each input's original coordinates and sampled point IDs. Reference errors select
    TLS unless force_opti selects GLS, as in LZD. TLS includes errors in normals and the linear design.
    Point pairs are standardized by scale, while error_samples uses the original coordinate units.

    _icp_tls_observations() builds the regression, and _fit_gls() or _fit_tls() solves it.
    _propagate_sampled_covariance() accounts for the native spatial covariance in TLS uncertainties.
    """

    # Evaluate errors in the original sample order before nearest pairs select or repeat observations
    reference, moving = error_samples
    matched, selected = error_indices
    components = []
    component_coordinates = []
    native_components: dict[str, list[tuple[NDArrayf, _CorrelationModel | None]]] = {}
    native_locations: dict[str, list[NDArrayf]] = {}
    native_dimensions: dict[str, list[Sequence[int] | None]] = {}
    gx, gy = -normals[0] / normals[2], -normals[1] / normals[2]
    projected_height = moving_axis[2] - gx * moving_axis[0] - gy * moving_axis[1]
    variances = {}
    for side, points, indexes, projection in (
        ("ref", reference, matched, np.ones(len(matched))),
        ("tba", moving, selected, projected_height),
    ):
        values = []
        native_locations[side], native_dimensions[side] = [], []
        if side in error_structure:
            _, data = _prepare_source_errors(
                error_structure[side], points.shape[1], points[:2].T, error_predictors.get(side)
            )
            for component, magnitude in data:
                correlation = None if component.correlation is None else (component.predict_correlation, 0.0)
                values.append((magnitude, correlation))
                locations = points[:2].T.copy()
                dimensions = None if component.correlation is None else component.correlation.active_dims
                if dimensions is not None:
                    locations[:, [axis for axis in range(2) if axis not in dimensions]] = 0
                native_locations[side].append(locations)
                native_dimensions[side].append(dimensions)
        elif sampled_errors is not None:
            sigma, correlation = sampled_errors[:2] if side == "tba" else sampled_errors[2:]
            if sigma is not None:
                values.append((sigma, correlation))
                native_locations[side].append(points[:2].T)
                native_dimensions[side].append(None)
        native_components[side] = values
        variances[side] = (
            sum((magnitude[indexes] / scale) ** 2 for magnitude, _ in values) if values else np.zeros(len(indexes))
        )

        # Repeated reference observations share their independent noise across all matched pairs
        for (magnitude, correlation), locations in zip(values, native_locations[side]):
            locations = locations[indexes]
            if correlation is None and len(np.unique(indexes)) != len(indexes):

                def repeated_noise(distance: NDArrayf) -> NDArrayf:
                    """Correlate pairs that reuse the same original observation."""

                    return (distance == 0).astype(float)

                correlation = (repeated_noise, 0.0)
                locations = np.column_stack((indexes, np.zeros(len(indexes))))
            components.append((magnitude[indexes] * projection / scale, correlation))
            component_coordinates.append(locations)

    # Reference gradients are uncertain only when their DEM has an error model
    use_tls = force_opti == "tls" or (force_opti is None and bool(native_components["ref"]))
    gradient_variances = [np.zeros(len(matched)), np.zeros(len(matched))]
    spacing = pixel_size if isinstance(pixel_size, tuple) else (pixel_size, pixel_size)
    if use_tls:
        for axis, distance in enumerate(spacing):
            for (magnitude, correlation), dimensions in zip(native_components["ref"], native_dimensions["ref"]):
                lag = 2 * distance if dimensions is None or axis in dimensions else 0
                correlation_at_spacing = 0 if correlation is None else correlation[0](np.asarray(lag))
                gradient_variances[axis] += magnitude[matched] ** 2 * (1 - correlation_at_spacing) / (2 * distance**2)
    if use_tls and not native_components["ref"]:
        # Match LZD's small gradient variance when TLS is explicitly requested for an exact grid
        for index, distance in enumerate(spacing):
            gradient_variances[index] = np.full(
                len(matched), np.mean(variances["tba"]) * scale**2 / (2000 * distance**2)
            )
    variances_tuple = (variances["ref"], variances["tba"], gradient_variances[0], gradient_variances[1])
    observations = _icp_tls_observations(ref, tba, gx, gy, variances_tuple, moving_axis, only_translation)
    variables, response, covariance_y, covariance_x, covariance_xy = observations
    order = np.array([1, 2, 0] if only_translation else [1, 2, 0, 3, 4, 5])

    # Solve the actual fixed-pair regression with the same backend selection as LZD
    if not use_tls:
        design = np.column_stack((np.ones(len(response)), variables.T))
        beta, _, covariance = _fit_gls(
            reference[0, matched],
            reference[1, matched],
            design,
            response,
            (None, None, None, None),
            gls_method,
            gls_neighbors,
            gls_rank,
            components,
            component_coordinates,
        )
        return beta[order], covariance[np.ix_(order, order)]
    beta, _, covariance = _fit_tls(variables, response, covariance_y, covariance_x, covariance_xy)
    covariance = covariance[np.ix_(order, order)]
    if tls_method != "spatial" or not error_structure:
        return beta[order], covariance

    # Differentiate the TLS estimating equation before propagating the native spatial errors
    def score(parameters: NDArray[Any], inputs: Sequence[NDArray[Any]]) -> NDArray[Any]:
        """Calculate the TLS score from the current paired points and DEM gradients."""

        values, target, variance_y, covariance_x, covariance_xy = _icp_tls_observations(
            inputs[0], inputs[1], inputs[2], inputs[3], variances_tuple, moving_axis, only_translation
        )
        return _tls_score(parameters, values, target, variance_y, covariance_x, covariance_xy)

    inputs = (ref, tba, gx, gy)
    step = 1e-20
    hessian = np.empty((len(beta), len(beta)))
    for column in range(len(beta)):
        parameters = beta.astype(complex)
        parameters[column] += 1j * step
        hessian[:, column] = np.imag(score(parameters, inputs).sum(axis=0)) / step
    hessian = (hessian + hessian.T) / 2
    derivatives = []
    for column in range(4):
        changed = [value.astype(complex) for value in inputs]
        if column == 0:
            changed[column][2] += 1j * step / scale
        elif column == 1:
            changed[column] += moving_axis[:, None] * (1j * step / scale)
        else:
            changed[column] += 1j * step
        derivative = np.imag(score(beta, changed)) / step
        derivatives.append(-np.linalg.solve(hessian, derivative.T)[order])

    # Add sensitivities for pairs that reuse an observation, then propagate its height and gradient fields
    covariance = np.zeros((len(beta), len(beta)))
    if "ref" in error_structure:
        sensitivities = []
        for derivative in (derivatives[0], derivatives[2], derivatives[3]):
            total = np.zeros((reference.shape[1], len(beta)))
            np.add.at(total, matched, derivative.T)
            sensitivities.append(total.T)
        covariance += _propagate_sampled_covariance(
            reference[:2].T,
            sensitivities[0],
            error_structure["ref"],
            error_predictors.get("ref"),
            (sensitivities[1], sensitivities[2]),
            pixel_size,
        )
    if "tba" in error_structure:
        total = np.zeros((moving.shape[1], len(beta)))
        np.add.at(total, selected, derivatives[1].T)
        covariance += _propagate_sampled_covariance(
            moving[:2].T, total.T, error_structure["tba"], error_predictors.get("tba")
        )
    return beta[order], covariance


def _icp_fit(
    ref: NDArrayf,
    tba: NDArrayf,
    norms: NDArrayf | None,
    weights: NDArrayf | None,
    axis_weights: NDArrayf | None,
    method: Literal["point-to-point", "point-to-plane"],
    params_fit_or_bin: InFitOrBinDict,
    only_translation: bool,
    linearized: bool,
    error_structure: Mapping[str, gu.ErrorStructure] | None = None,
    error_predictors: Mapping[str, Mapping[str, Any]] | None = None,
    error_samples: tuple[NDArrayf, NDArrayf] | None = None,
    error_indices: tuple[NDArray[np.intp], NDArray[np.intp]] | None = None,
    pixel_size: float | tuple[float, float] = 1.0,
    error_scale: float = 1.0,
    moving_axis: NDArrayf | None = None,
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    tls_method: Literal["spatial", "independent"] = "spatial",
    sampled_errors: _SampledErrors | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, NDArrayf | None]:
    """
    Optimization of ICP fit function, using either any optimizer or specific linearized approximations for ICP.

    Returns affine transform optimized for this iteration.

    :param ref: Reference point cloud as 3xN array.
    :param tba: To-be-aligned point cloud as 3xN array.
    :param norms: Plane normals as 3xN array.
    :param method: Method of iterative closest point registration, either "point-to-point" of Besl and McKay (1992)
        that minimizes 3D distances, or "point-to-plane" of Chen and Medioni (1992) that minimizes 3D distances
        projected on normals.
    :param params_fit_or_bin: Dictionary of parameters for fitting or binning.
    :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
        rotation as default.
    :param **kwargs: Keyword arguments passed to fit optimizer.

    :return: Affine transform matrix and optional parameter covariance.
    """

    # Trim if required
    if "trim_residuals" in params_fit_or_bin.keys() and params_fit_or_bin["trim_residuals"]:
        res = _icp_fit_func((ref, tba, norms), 0, 0, 0, 0, 0, 0, method=method)

        # Point-to-point returns three coordinates, while trimming selects whole point pairs
        if method == "point-to-point":
            res = np.linalg.norm(res.reshape(3, -1), axis=0)
        ind = index_trimmed(
            res,
            central_estimator=params_fit_or_bin["trim_central_statistic"],
            spread_estimator=params_fit_or_bin["trim_spread_statistic"],
            spread_coverage=params_fit_or_bin["trim_spread_coverage"],
            iterative=params_fit_or_bin["trim_iterative"],
        )
        logging.info(f"Trimmed {np.count_nonzero(ind)} residuals.")
        # Keep data not trimmed
        ref = ref[:, ~ind]
        tba = tba[:, ~ind]
        if norms is not None:
            norms = norms[:, ~ind]
        if weights is not None:
            weights = weights[~ind]
        if error_indices is not None:
            error_indices = (error_indices[0][~ind], error_indices[1][~ind])

    # Group inputs into a single array
    inputs = (ref, tba, norms)

    # Check rank to capture potential convergence issues on flat/planar surface
    if method == "point-to-plane":
        assert norms is not None
        design = norms.T
        names: tuple[str, ...] = ("tx", "ty", "tz")
        if not only_translation:
            design = np.column_stack((design, np.cross(tba.T, norms.T)))
            names = ("tx", "ty", "tz", "rx", "ry", "rz")

        # Apply the same weights as the minimizer
        row_scale = np.ones(ref.shape[1])
        if axis_weights is not None:
            normal_variance = np.sum(norms * norms / np.asarray(axis_weights).reshape(3, 1), axis=0)
            row_scale /= np.sqrt(normal_variance)
        if weights is not None:
            row_scale *= np.sqrt(weights)
        design = design * row_scale[:, None]
        _check_fit_rank(design, names, "ICP")

    # Fit the input observation errors with GLS or TLS before constructing the step transform
    if error_structure or (sampled_errors is not None and force_opti != "ols"):
        if method != "point-to-plane" or not linearized or dict(params_fit_or_bin).get("fit_loss_func") != "linear":
            raise NotImplementedError("ICP error models require linearized point-to-plane fitting with a linear loss.")
        if error_structure and params_fit_or_bin.get("trim_residuals", False):
            raise NotImplementedError("ICP error models do not support residual trimming.")
        if force_opti == "ols":
            raise ValueError("error_structure cannot be combined with force_opti='ols'.")
        assert norms is not None and error_samples is not None and error_indices is not None
        axis = np.array([0.0, 0.0, 1.0]) if moving_axis is None else moving_axis
        beta, covariance = _icp_fit_gls_tls(
            ref,
            tba,
            norms,
            only_translation,
            error_structure or {},
            error_predictors or {},
            error_samples,
            error_indices,
            pixel_size,
            error_scale,
            axis,
            force_opti,
            gls_method,
            gls_neighbors,
            gls_rank,
            tls_method,
            sampled_errors,
        )
        matrix = matrix_from_translations_rotations(*beta, use_degrees=False)  # type: ignore
        return matrix, covariance

    # Solve the fixed point-to-plane correspondences directly when their residuals are linear
    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    if isinstance(fit_minimizer, str):
        assert method == "point-to-plane" and linearized and norms is not None
        target = np.sum(norms * (ref - tba), axis=0) * row_scale
        beta, _ = _ols_fit(None, design, target, None)
        matrix = matrix_from_translations_rotations(*beta, use_degrees=False)  # type: ignore

    else:
        # Define loss function
        loss_func = params_fit_or_bin["fit_loss_func"]

        # With rotation
        if not only_translation:

            def fit_func(offsets: tuple[float, float, float, float, float, float]) -> NDArrayf:
                return _icp_fit_func(
                    inputs=inputs,
                    t1=offsets[0],
                    t2=offsets[1],
                    t3=offsets[2],
                    alpha1=offsets[3],
                    alpha2=offsets[4],
                    alpha3=offsets[5],
                    method=method,
                    linearized=linearized,
                    weights=weights,
                    axis_weights=axis_weights,
                )

            # Initial offset near zero
            init_offsets = np.zeros(6)

        # Without rotation
        else:

            def fit_func(offsets: tuple[float, float, float, float, float, float]) -> NDArrayf:
                return _icp_fit_func(
                    inputs=inputs,
                    t1=offsets[0],
                    t2=offsets[1],
                    t3=offsets[2],
                    alpha1=0.0,
                    alpha2=0.0,
                    alpha3=0.0,
                    method=method,
                    linearized=linearized,
                    weights=weights,
                    axis_weights=axis_weights,
                )

            # Initial offset near zero
            init_offsets = np.zeros(3)

        results = fit_minimizer(fit_func, init_offsets, **kwargs, loss=loss_func)
        # Mypy: having results as "None" is impossible, but not understood through overloading of _bin_or_and_fit_nd...
        assert results is not None
        # Build matrix out of optimized parameters
        matrix = matrix_from_translations_rotations(*results.x, use_degrees=False)  # type: ignore

    return matrix, None


def _icp_iteration_step(
    matrix: NDArrayf,
    ref_epc: NDArrayf,
    tba_epc: NDArrayf,
    norms: NDArrayf,
    axis_weights: NDArrayf,
    ref_epc_nearest_tree: scipy.spatial.KDTree,
    params_fit_or_bin: InFitOrBinDict,
    method: Literal["point-to-point", "point-to-plane"],
    picky: bool,
    linearized: bool,
    only_translation: bool,
    error_structure: Mapping[str, gu.ErrorStructure] | None = None,
    error_predictors: Mapping[str, Mapping[str, Any]] | None = None,
    error_samples: tuple[NDArrayf, NDArrayf] | None = None,
    pixel_size: float | tuple[float, float] = 1.0,
    error_scale: float = 1.0,
    error_fit_options: dict[str, Any] | None = None,
) -> tuple[NDArrayf, dict[str, float], NDArrayf | None]:
    """
    Iteration step of Iterative Closest Point coregistration.

    Returns optimized affine matrix and statistics (mostly offsets) to compare to tolerances for this iteration step.

    :param matrix: Affine transform matrix.
    :param ref_epc: Reference point cloud as 3xN array.
    :param tba_epc: To-be-aligned point cloud as 3xN array.
    :param norms: Plane normals as 3xN array.
    :param ref_epc_nearest_tree: Nearest neighbour mapping to reference point cloud as scipy.KDTree.
    :param params_fit_or_bin: Dictionary of parameters for fitting or binning.
    :param method: Method of iterative closest point registration, either "point-to-point" of Besl and McKay (1992)
        that minimizes 3D distances, or "point-to-plane" of Chen and Medioni (1992) that minimizes 3D distances
        projected on normals.
    :param picky: Whether to use the duplicate removal for pairs of closest points of Zinsser et al. (2003).
    :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
        rotation as default.

    :return Affine matrix, Iteration statistics to compare to tolerances.
    """

    # Apply transform matrix from previous steps
    trans_tba_epc = _apply_matrix_pts_mat(tba_epc, matrix=matrix)

    # Choose nearest pairs: picky or not!
    # Query the reference tree for the transformed point cloud
    dists, ind = ref_epc_nearest_tree.query(trans_tba_epc.T, k=1)

    # Picky ICP: Remove duplicates of transformed points with the same closest reference points
    # Keep only the one with minimum distance
    if picky:
        init_len = len(ind)
        df = pd.DataFrame(data={"ind": ind, "dists": dists})
        ind_tba = df.groupby(["ind"]).idxmin()["dists"].values
        logging.info(f"Picky ICP duplicate removal: Reducing from {init_len} to {len(ind)} point pairs.")
    # In case the number of points is different for ref and tba (can't happen with current subsampling)
    else:
        ind_tba = np.flatnonzero(ind < ref_epc_nearest_tree.n)

    # Reference index is the original indexed by the other
    ind_ref = ind[ind_tba]

    ind_tba = np.asarray(ind_tba, dtype=np.intp)

    # Index points to get nearest
    step_ref = ref_epc[:, ind_ref]
    step_trans_tba = trans_tba_epc[:, ind_tba]

    if method == "point-to-plane":
        step_normals = norms[:, ind_ref]
    else:
        step_normals = None

    # Fit to get new step transform
    step_matrix, covariance = _icp_fit(
        ref=step_ref,
        tba=step_trans_tba,
        norms=step_normals,
        params_fit_or_bin=params_fit_or_bin,
        method=method,
        only_translation=only_translation,
        linearized=linearized,
        weights=None,
        axis_weights=axis_weights,
        error_structure=error_structure,
        error_predictors=error_predictors,
        error_samples=error_samples,
        error_indices=(ind_ref, ind_tba),
        pixel_size=pixel_size,
        error_scale=error_scale,
        moving_axis=matrix[:3, 2],
        **(error_fit_options or {}),
    )

    # Increment transformation matrix by step
    new_matrix = step_matrix @ matrix

    # Compute statistics to know if they reached tolerance
    # (offsets in translation/rotation, but can also be other statistics)
    translations = step_matrix[:3, 3]
    offset_translation = np.sqrt(np.sum(translations**2))
    rotations = step_matrix[:3, :3]
    offset_rotation = np.rad2deg(np.arccos(np.clip((np.trace(rotations) - 1) / 2, -1, 1)))

    step_statistics = {"translation": offset_translation, "rotation": offset_rotation}

    return new_matrix, step_statistics, covariance


def icp(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    max_iterations: int,
    tolerance_translation: float | None,
    tolerance_rotation: float | None,
    params_random: InRandomDict,
    params_fit_or_bin: InFitOrBinDict,
    method: Literal["point-to-point", "point-to-plane"] = "point-to-plane",
    sampling_strategy: Literal["independent", "same_xy", "nearest_xy"] = "nearest_xy",
    picky: bool = False,
    linearized: bool = False,
    only_translation: bool = False,
    anisotropic: Literal["xy_vs_z", "per_axis"] | None = "xy_vs_z",
    standardize: bool = True,
    error_structure: gu.ErrorStructure | Mapping[str, gu.ErrorStructure] | None = None,
    error_predictors: Mapping[str, Mapping[str, Any]] | None = None,
    sig_ref: NDArrayf | None = None,
    corr_ref: _CorrelationModel | None = None,
    sig_tba: NDArrayf | None = None,
    corr_tba: _CorrelationModel | None = None,
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    tls_method: Literal["spatial", "independent"] | None = None,
    mp_config: MultiprocConfig | None = None,
    temporary_files: ExitStack | None = None,
    *,
    iterative_sampling: bool = False,
) -> tuple[NDArrayf, tuple[float, float, float], int, OutIterativeDict, NDArrayf | None]:
    """
    Main function for Iterative Closest Point coregistration.

    This function subsamples input data, then runs ICP iteration steps to optimize its fit function until
    convergence or a maximum of iterations is reached.

    Based on Besl and McKay (1992), https://doi.org/10.1117/12.57955 for "point-to-point" and on
    Chen and Medioni (1992), https://doi.org/10.1016/0262-8856(92)90066-C for "point-to-plane".

    The function assumes we have two DEMs, or DEM and an elevation point cloud, in the same CRS.
    The normals for "point-to-plane" are computed on the DEM for speed.

    :return: Affine transform matrix, centroid, sample size, iteration metadata and optional covariance.
    """

    # The "same_xy" sampling requires a raster for interpolation
    if sampling_strategy == "same_xy" and not (_is_raster(ref_elev) or _is_raster(tba_elev)):
        raise ValueError("same_xy requires at least one raster. Use nearest_xy or independent for two point clouds.")

    if mp_config is not None:
        assert temporary_files is not None
    ref_elev, tba_elev = _prepare_affine_inputs(ref_elev, tba_elev, mp_config, temporary_files)

    models, predictors = _coreg_error_inputs(error_structure, error_predictors)
    legacy_errors = any(value is not None for value in (sig_ref, corr_ref, sig_tba, corr_tba))
    tls_method = _check_gls_tls_options(
        models, legacy_errors, force_opti, gls_method, gls_neighbors, gls_rank, tls_method
    )
    has_errors = (bool(models) or legacy_errors) and force_opti != "ols"
    if has_errors:
        if method != "point-to-plane" or not linearized or dict(params_fit_or_bin).get("fit_loss_func") != "linear":
            raise NotImplementedError("Analytical ICP requires linearized point-to-plane fitting with a linear loss.")
        if (models and params_fit_or_bin.get("trim_residuals", False)) or iterative_sampling:
            raise NotImplementedError("Analytical ICP requires a fixed sample without residual trimming.")
        if force_opti == "ols":
            raise ValueError("error_structure cannot be combined with force_opti='ols'.")
        if any(
            elevation.transform.b != 0 or elevation.transform.d != 0
            for elevation in (ref_elev, tba_elev)
            if _is_raster(elevation)
        ):
            raise NotImplementedError("Analytical ICP requires north-up raster grids.")

    # Derive centroid and scale ahead of any potential iterative sampling loop, and scale translation tolerance
    centroid, scale = _get_centroid_scale(
        ref_elev=ref_elev if _is_raster(ref_elev) else tba_elev,
        mp_config=mp_config,
    )
    if not standardize:
        scale = 1
    if tolerance_translation is not None:
        tolerance_translation /= scale

    # Initial parameters and tolerances as dictionary
    init_matrix = np.eye(4)  # Initial matrix is the identity transform
    tolerances = {"translation": tolerance_translation, "rotation": tolerance_rotation}

    # Derive normals if method is point-to-plane, otherwise not
    # (This has to happen before subsampling, because it creates new invalid data
    # and we wanted a fixed valid data size for subsampling)
    invert_output = False
    if method == "point-to-plane":
        # Fixed reference must be a raster to derive normals
        if _is_raster(ref_elev):
            fixed_elev = "ref"
        elif _is_raster(tba_elev):
            fixed_elev = "tba"
        else:
            raise TypeError("point-to-plane ICP requires one input to be a DEM raster to derive normals.")

        # The normals must always be derived relative to a "fixed reference" (we don't rotate them during iterations),
        # so internally we'll need to invert inputs if 'tba' is the raster, then invert the matrix at the end
        if fixed_elev == "tba":
            invert_output = True
            ref_elev, tba_elev = tba_elev, ref_elev

        # Now ref is always the raster
        aux_vars = _dem_geometry(ref_elev, True, mp_config, temporary_files)

    else:
        aux_vars = None

    # Sample each predictor with the elevation input described by its error model
    if invert_output:
        models = {"ref" if name == "tba" else "tba": value for name, value in models.items()}
        predictors = {"ref" if name == "tba" else "tba": value for name, value in predictors.items()}
        sig_ref, sig_tba, corr_ref, corr_tba = sig_tba, sig_ref, corr_tba, corr_ref
    auxiliary: dict[str, Any] = dict(aux_vars or {})
    owners = dict.fromkeys(auxiliary, "ref")
    if aux_vars is not None and sampling_strategy != "same_xy":
        # Exclude moving points where reference normals are invalid
        auxiliary["normal_validity"] = aux_vars["nx"]
        owners["normal_validity"] = "tba"
    for side, sigma in (("ref", sig_ref), ("tba", sig_tba)):
        if sigma is not None:
            auxiliary[f"sigma_{side}"] = sigma
            owners[f"sigma_{side}"] = side
    for side, values in predictors.items():
        for name, value in values.items():
            if _is_raster(value) or _is_pointcloud(value) or np.ndim(value):
                auxiliary[f"error_{side}_{name}"] = value
                owners[f"error_{side}_{name}"] = side
    pixel_size = ref_elev.res if _is_raster(ref_elev) else 1.0

    # If we iterate the sampling, we re-define maximum iterations to be in the outside loop,
    # running a single iteration with every sample
    if iterative_sampling:
        in_loop_max_it = 1
        out_loop_max_it = max_iterations
    # Otherwise, we run a single iteration of outside loop, as if there was no loop
    else:
        in_loop_max_it = max_iterations
        out_loop_max_it = 1

    # Initialize values for iterative sampling loop (tba_elev updates out_step_matrix that updates tba_elev)
    list_iteration_stats = []
    final_matrix = np.eye(4)
    original = tba_elev.copy()
    tba_elev_orig = _get_raster_interface(original) if _is_raster(tba_elev) else _get_pointcloud_interface(original)
    for i in range(out_loop_max_it):
        # Pre-process raster or point cloud inputs to subsampled points
        ref_epc, tba_epc, sub_aux = _sample_coreg_inputs(
            mp_config=mp_config,
            subsample=params_random["subsample"],
            random_state=params_random["random_state"],
            ref_elev=ref_elev,
            tba_elev=tba_elev,  # For iterative sampling, tba_elev is updated below
            inlier_mask=inlier_mask,
            sampling_strategy=sampling_strategy,
            aux_vars=auxiliary or None,
            aux_tied_to=owners,
        )

        # Re-stack normals if defined
        if method == "point-to-plane":
            assert sub_aux is not None
            norms = np.vstack((sub_aux["nx"], sub_aux["ny"], sub_aux["nz"]))
        else:
            norms = None

        # Preserve only the prepared observations and predictors for error propagation
        error_samples = (ref_epc.copy(), tba_epc.copy()) if has_errors else None
        sampled_predictors = {}
        for side, values in predictors.items():
            assert sub_aux is not None
            sampled_predictors[side] = {
                name: sub_aux.get(f"error_{side}_{name}", value) for name, value in values.items()
            }

        error_fit_options: dict[str, Any] = dict(
            force_opti=force_opti,
            gls_method=gls_method,
            gls_neighbors=gls_neighbors,
            gls_rank=gls_rank,
            tls_method=tls_method,
        )
        if legacy_errors:
            assert sub_aux is not None
            error_fit_options["sampled_errors"] = (
                sub_aux.get("sigma_tba"),
                corr_tba,
                sub_aux.get("sigma_ref"),
                corr_ref,
            )

        # Remove centroid and standardize to facilitate numerical convergence
        ref_epc, tba_epc = _standardize_epc(ref_epc, tba_epc, centroid=centroid, scale=scale)

        # Calculate standard deviation for axes for optional anisotropic weighting
        w_axis = _axis_weights_from_epc(ref_epc, anisotropic=anisotropic)

        # Define search tree outside of loop for performance
        ref_epc_nearest_tree = scipy.spatial.KDTree(ref_epc.T)

        # Iterate through method until tolerance or max number of iterations is reached
        constant_inputs = (
            ref_epc,
            tba_epc,  # For iterative sampling, tba_epc is updated above
            norms,
            w_axis,
            ref_epc_nearest_tree,
            params_fit_or_bin,
            method,
            picky,
            linearized,
            only_translation,
            models,
            sampled_predictors,
            error_samples,
            pixel_size,
            scale,
            error_fit_options,
        )
        out_step_matrix, new_stats, output_iterative, covariance = _iterate_method(
            method=_icp_iteration_step,
            iterating_input=init_matrix,
            constant_inputs=constant_inputs,
            tolerances=tolerances,
            max_iterations=in_loop_max_it,
        )

        # We destandardize and update the matrix
        out_step_matrix[:3, 3] *= scale
        final_matrix = out_step_matrix @ final_matrix

        # If we apply iterative sampling, we need to do additional things each loop
        if iterative_sampling:
            # Update the to-be-aligned elevation before subsampling so each iteration uses the transformed X/Y positions
            assert temporary_files is not None
            config = temporary_files.enter_context(mp_config.temporary()) if mp_config is not None else None
            if config is not None and not _is_raster(tba_elev_orig):
                # Use point row counts and a point file format
                config.chunks = int(np.prod(config.chunks))
                config.driver = "GPKG"
            moved = apply_matrix(tba_elev_orig, final_matrix, centroid=centroid, resample=False, mp_config=config)
            tba_elev = _get_raster_interface(moved) if _is_raster(tba_elev_orig) else _get_pointcloud_interface(moved)
            # We update the iterative output with the outside loop iteration number
            it_stats = output_iterative["iteration_stats"]
            it_stats["iteration"] = i + 1
            list_iteration_stats.append(it_stats)

            # Check exit condition was reached in inside loop
            if all(tolerances[k] is None or new_stats[k] < tolerances[k] for k in tolerances):
                logging.debug("Exiting outside loop of iterative sampling as statistics have all reached tolerance.")
                break

    # Over-write iterative output for iterative sampling
    if iterative_sampling:
        iteration_stats = pd.concat(list_iteration_stats)
        output_iterative = OutIterativeDict(
            last_iteration=i + 1, iteration_stats=iteration_stats, converged=output_iterative["converged"]
        )

    # Get subsample size
    # TODO: Support reporting different number of subsamples when independent?
    subsample_final = min(ref_epc.shape[1], tba_epc.shape[1])

    # Convert local standardized covariance to the reported translations and Euler angles
    if has_errors:
        if not output_iterative["converged"]:
            raise ValueError("Analytical ICP requires a converged fit.")
        assert covariance is not None
        dimension = len(covariance)
        units = np.ones(dimension)
        units[:3] = scale
        covariance = covariance * np.outer(units, units)
        covariance = _transform_parameter_covariance(
            final_matrix, covariance, local_increments=True, invert_output=invert_output
        )

    # If we solved the inverted problem (fixed surface was originally tba), we invert to keep the external convention
    if method == "point-to-plane" and invert_output:
        final_matrix = invert_matrix(final_matrix)

    return final_matrix, centroid, subsample_final, output_iterative, covariance


#########################
# 5/ Coherent Point Drift
#########################


def _plane_ratio_from_curvature(curvature: NDArrayf, lsg_lambda: float, max_plane_ratio: float) -> NDArrayf:
    """
    Port of Matlab pre-calculation:
      a = max(2 ./ (1 + exp(lambda .* (3 - 1 ./ Curvature))) - 1, 0) .* alimit;
    """
    curv = np.asarray(curvature, dtype=float)
    a = 2.0 / (1.0 + np.exp(float(lsg_lambda) * (3.0 - 1.0 / (curv + 1e-12)))) - 1.0
    a = np.maximum(a, 0.0) * float(max_plane_ratio)
    return a


# CPD cache precomputation (reused across iterations)
#####################################################


def _cpd_precompute(
    ref_epc: NDArrayf,
    tba_epc: NDArrayf,
    weight_cpd: float,
    *,
    axis_weights: NDArrayf | None = None,
    lsg: bool = False,
    # LSG-CPD options
    ref_normals: NDArrayf | None = None,
    curvature: NDArrayf | None = None,
    neighbours: int = 10,
    max_plane_ratio: float = 30.0,
    truncation_threshold: float = 0.19,
    lsg_lambda: float = 0.2,
    estep_knn_k: int | None = None,
) -> dict[str, Any]:
    """
    Precompute quantities that can be reused across CPD iterations.

    This is meant to be called once per subsample set (i.e. inside the outer sampling loop),
    then passed through `constant_inputs` of _iterate_method to avoid recomputing invariant terms.

    :return: Cache dictionary.
    """
    X = ref_epc.T  # (N,3)
    Y = tba_epc.T  # (M,3)

    # Get shape of inputs
    N, D = X.shape
    M, _ = Y.shape

    if axis_weights is None:
        axis_weights = np.ones(3, dtype=float)
    axis_weights = np.asarray(axis_weights, dtype=float).reshape(3)

    cache: dict[str, Any] = {
        "classic": {
            "X": X,
            "Y": Y,
            "N": N,
            "M": M,
            "D": D,
            "dtype": X.dtype,
            "w": axis_weights,
        },
        "lsg": None,
        "weight_cpd": float(weight_cpd),
        "truncation_threshold": float(truncation_threshold),
    }

    # Optional kNN cache: build a KD-tree on X in anisotropically-weighted coordinates
    if estep_knn_k is not None:
        k = int(estep_knn_k)
        if k <= 0:
            raise ValueError("knn_k must be a positive integer when provided.")

        # cKDTree uses Euclidean distance, so we fold axis weights into the coordinates:
        w = cache["classic"]["w"]  # (3,)
        w_sqrt = np.sqrt(np.clip(np.asarray(w, dtype=float).reshape(3), 0.0, None))

        Xw = (cache["classic"]["X"] * w_sqrt[None, :]).astype(float, copy=False)  # (N,3)

        # Build tree once, which we later reuse across EM iterations
        tree = cKDTree(Xw)

        cache["knn"] = {
            "tree": tree,
            "k": k,
        }

    else:
        cache["knn"] = None

    if not lsg:
        return cache

    # We precompute geometry-heavy terms independent of sigma2.
    V = float((X[:, 0].max() - X[:, 0].min()) * (X[:, 1].max() - X[:, 1].min()) * (X[:, 2].max() - X[:, 2].min()))
    V = max(V, 1e-12)

    # Normals and curvature
    # (Fewer than three points cannot measure curvature)
    if curvature is None and ref_normals is not None and N < 3:
        curvature = np.zeros(N)
    if ref_normals is None or curvature is None:
        # Derive PCA surface variation for the LSG plane ratio
        normals_cpu, curv = _epc_normals_curvature(X, neighbours=neighbours)
        if ref_normals is None:
            ref_normals = normals_cpu
        if curvature is None:
            curvature = curv
    else:
        ref_normals = np.asarray(ref_normals, dtype=float)
        if ref_normals.shape != X.shape:
            raise ValueError("ref_normals must have shape (N,3) matching ref_epc.")
        ref_normals /= np.linalg.norm(ref_normals, axis=1, keepdims=True) + 1e-12

        curvature = np.asarray(curvature, dtype=float).reshape(-1)
        if curvature.shape[0] != N:
            raise ValueError("curvature must have shape (N,) matching ref_epc.")

    # Plane ratio a(m)
    a = _plane_ratio_from_curvature(curvature, lsg_lambda=lsg_lambda, max_plane_ratio=max_plane_ratio)  # (N,)

    w = cache["classic"]["w"]  # (3,)
    W = np.diag(w)  # (3,3)

    # Variance of distances along each normal: n^T W^-1 n
    normal_variance = np.sum(ref_normals * ref_normals / w[None, :], axis=1)
    normal_variance = np.clip(normal_variance, 1e-12, None)

    # Precompute invSigma per target point m: invSigma_m = W + a(m) * n n^T / (n^T W^-1 n)
    invSigma = np.empty((N, 3, 3), dtype=float)
    for i in range(N):
        normal = ref_normals[i].reshape(3, 1)
        invSigma[i] = W + (float(a[i]) / float(normal_variance[i])) * (normal @ normal.T)

    invSigma_flat = invSigma.reshape(N, 9)  # (N,9)
    x_invSigma = np.einsum("ni,nij->nj", X, invSigma)  # (N,3)
    x_invSigma_x = np.einsum("ni,nij,nj->n", X, invSigma, X)  # (N,)

    # Precompute dot(x, n)
    X_normal = np.sum(X * ref_normals, axis=1)  # (N,)

    # pi(m) base (before sigma2-dependent scaling and outlier reweighting)
    f_X_base = np.ones(N, dtype=float) / N
    vol = np.sqrt(a + 1.0)
    f_X_scaled = f_X_base * vol

    # Confidence weights (Matlab has optional confidence filtering; we default to ones)
    confidence_Y = np.ones(M, dtype=float)

    cache["lsg"] = {
        "X": X,  # target/GMM (N,3)
        "Y": Y,  # source/moving (M,3)
        "N": N,
        "M": M,
        "V": V,
        "w": axis_weights,
        "normal_variance": normal_variance,
        "ref_normals": ref_normals,  # (N,3)
        "curvature": curvature,  # (N,)
        "a": a,  # (N,)
        "invSigma_flat": invSigma_flat,
        "x_invSigma": x_invSigma,
        "x_invSigma_x": x_invSigma_x,
        "X_normal": X_normal,
        "f_X_scaled": f_X_scaled,  # (N,)
        "confidence_Y": confidence_Y,
        "lsg_lambda": float(lsg_lambda),
        "max_plane_ratio": float(max_plane_ratio),
        "neighbours": int(neighbours),
    }

    return cache


def _lsg_update_sigma_dependent(cache_lsg: dict[str, Any], sigma2: float, weight_cpd: float) -> dict[str, Any]:
    """
    Update LSG-CPD quantities that depend on sigma2 (and weight).

    This is called at every iteration, but it is cheap compared to recomputing normals/curvature/invSigma.
    """
    sigma2 = float(sigma2)
    V = cache_lsg["V"]
    a = cache_lsg["a"]
    f_X_scaled = cache_lsg["f_X_scaled"]
    confidence_Y = cache_lsg["confidence_Y"]

    # Estimate outlier weight (Matlab block)
    # w0 = V * w * f_Y * (2*pi*sigma2)^(-3/2) * sqrt(a+1)
    # Here, target is X (size N), source is Y (size M). We keep the same structure:
    w0 = V * float(weight_cpd) * float(f_X_scaled @ ((2.0 * np.pi * sigma2) ** (-1.5) * np.sqrt(a + 1.0)))
    w0 = float(w0 / (1.0 - float(weight_cpd) + w0))

    # Outlier mixing for source points (Matlab uses confidence_X on source; here source is Y)
    wn = 1.0 - (1.0 - w0) * confidence_Y  # (M,)
    f_Y = (1.0 - wn) / np.clip(wn, 1e-12, None)  # (M,)

    # F_matrix = f_X .* f_Y (N,M)
    F_matrix = f_X_scaled[:, None] * f_Y[None, :]  # (N,M)

    # E-step constants
    C_const = float((2.0 * np.pi * sigma2) ** 1.5 * (1.0 / V)) if weight_cpd > 0 else 0.0
    c_const = float(-1.0 / (2.0 * sigma2))

    return {"F_matrix": F_matrix, "C_const": C_const, "c_const": c_const}


# -----------------------------------------------------------------------------
# Classic CPD helpers (E-step / M-step / shrink step)
# -----------------------------------------------------------------------------


def _cpd_estep_classic(
    X: NDArrayf,
    Y: NDArrayf,
    TY: NDArrayf,
    weight_cpd: float,
    sigma2: float,
    w: NDArrayf,
    *,
    knn_tree: cKDTree | None = None,
    knn_k: int | None = None,
    knn_workers: int = -1,
) -> dict[str, NDArrayf]:
    """
    Expectation step of classic CPD.

    Returns a dictionary of precomputed quantities (P, Pt1, P1, Np, PX) used by the M-step and shrink step.
    """
    N, D = X.shape
    M, _ = Y.shape

    # Build P numerator either densely or for kNN pairs only
    P = np.zeros((M, N), dtype=X.dtype)

    if knn_tree is None:
        # Dense: numerator for all pairs (M,N)
        diff2 = (X[None, :, :] - TY[:, None, :]) ** 2 * w[None, None, :]
        P = np.sum(diff2, axis=2)
        P = np.exp(-P / (2 * sigma2))

    else:
        if knn_k is None:
            raise ValueError("If knn_tree is provided, knn_k must be provided as well.")

        # kNN: query neighbors in anisotropically-weighted space
        w_sqrt = np.sqrt(np.clip(np.asarray(w, dtype=float).reshape(3), 0.0, None))
        TYs = TY * w_sqrt[None, :]
        dists, idx = knn_tree.query(TYs, k=min(int(knn_k), N), workers=int(knn_workers))

        # Ensure (M,k) even if k==1
        if np.ndim(idx) == 1:
            idx = idx[:, None]
            dists = dists[:, None]

        d2 = dists.astype(float) ** 2  # already weighted by w through scaling
        num = np.exp(-d2 / (2.0 * float(sigma2))).astype(X.dtype)  # (M,k)

        rows = np.repeat(np.arange(M), idx.shape[1])
        cols = idx.reshape(-1)
        P[rows, cols] = num.reshape(-1)

    # Normalize (same for both paths)
    Pden = np.sum(P, axis=0, keepdims=True)
    c = (2 * np.pi * sigma2) ** (D / 2) * weight_cpd / (1.0 - weight_cpd) * M / N
    Pden = np.clip(Pden, np.finfo(X.dtype).eps, None) + c
    P = np.divide(P, Pden)

    # Extract P subterms useful for next steps
    Pt1 = np.sum(P, axis=0)
    P1 = np.sum(P, axis=1)
    Np = np.sum(P1)
    PX = np.matmul(P, X)

    return {"P": P, "Pt1": Pt1, "P1": P1, "Np": np.asarray(Np), "PX": PX}


def _cpd_mstep_classic_fit_minimizer(
    X: NDArrayf,
    TY: NDArrayf,
    estep: dict[str, NDArrayf],
    scale: bool,
    w: NDArrayf,
    only_translation: bool,
    params_fit_or_bin: Any,  # InFitOrBinDict
) -> tuple[NDArrayf, NDArrayf, float]:
    """
    Minimization step of classic CPD using a generic fit_minimizer.

    Returns (R, t, s) for the shrink step.

    This optimizes the classic CPD M-step objective directly. It is mathematically accurate but can be expensive
    because it creates N*M residual blocks.
    """
    N, D = X.shape
    M, _ = TY.shape

    P = estep["P"]  # (M,N)
    Np = float(estep["Np"])
    PX = estep["PX"]  # (N,D) since PX = P @ X

    # Get centroid of each point cloud (unchanged, needed for shrink step outputs)
    muX = np.divide(np.sum(PX, axis=0), Np)
    muY = np.divide(np.sum(np.dot(np.transpose(P), TY), axis=0), Np)

    # Subtract centroid from each point cloud
    X_hat = X - np.tile(muX, (N, 1))
    Y_hat = TY - np.tile(muY, (M, 1))

    # Derive A as in Fig. 2 (kept so shrink step remains identical)
    A = np.dot(np.transpose(X_hat), np.transpose(P))
    A = np.dot(A, Y_hat)

    # Optimization hook
    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    assert callable(fit_minimizer)
    loss_func = params_fit_or_bin["fit_loss_func"]

    # Precompute pair indices once (constant shape each iteration)
    # P shape is (M,N), so pairs are (m,n)
    # Weighted residual for each pair: sqrt(P[m,n]) * (X[n] - (s R Y[m] + t))
    # We'll flatten to 1D vector for least_squares compatibility.
    P_sqrt = np.sqrt(np.clip(P, 0.0, None))  # (M,N)

    # With rotation (and maybe scale)
    if not only_translation:
        if scale is True:

            def fit_func(params: NDArrayf) -> NDArrayf:
                # params = [rx, ry, rz, tx, ty, tz, log_s]
                R = Rot.from_rotvec(params[:3]).as_matrix()
                t = params[3:6]
                s = float(np.exp(params[6]))  # keep scale positive

                trans_Y = (s * (TY @ R.T)) + t.reshape(1, 3)  # (M,3)

                # Build residuals for all pairs (m,n)
                # diff[m,n,:] = X[n,:] - trans_Y[m,:]
                diff = X[None, :, :] - trans_Y[:, None, :]  # (M,N,3)
                diff = diff * np.sqrt(w[None, None, :])
                r = P_sqrt[:, :, None] * diff  # (M,N,3)
                return r.reshape(-1)

            init_offsets = np.zeros(7, dtype=float)  # log_s=0 => s=1

        else:

            def fit_func(params: NDArrayf) -> NDArrayf:
                # params = [rx, ry, rz, tx, ty, tz]
                R = Rot.from_rotvec(params[:3]).as_matrix()
                t = params[3:6]
                s = 1.0

                trans_Y = (s * (TY @ R.T)) + t.reshape(1, 3)  # (M,3)
                diff = X[None, :, :] - trans_Y[:, None, :]  # (M,N,3)
                diff = diff * np.sqrt(w[None, None, :])
                r = P_sqrt[:, :, None] * diff  # (M,N,3)
                return r.reshape(-1)

            init_offsets = np.zeros(6, dtype=float)

    # Without rotation: translate only (and maybe scale)
    else:
        if scale is True:

            def fit_func(params: NDArrayf) -> NDArrayf:
                # params = [tx, ty, tz, log_s]
                t = params[0:3]
                s = float(np.exp(params[3]))

                trans_Y = (s * TY) + t.reshape(1, 3)  # (M,3)
                diff = X[None, :, :] - trans_Y[:, None, :]  # (M,N,3)
                diff = diff * np.sqrt(w[None, None, :])
                r = P_sqrt[:, :, None] * diff  # (M,N,3)
                return r.reshape(-1)

            init_offsets = np.zeros(4, dtype=float)

        else:

            def fit_func(params: NDArrayf) -> NDArrayf:
                # params = [tx, ty, tz]
                t = params[0:3]
                s = 1.0

                trans_Y = (s * TY) + t.reshape(1, 3)  # (M,3)
                diff = X[None, :, :] - trans_Y[:, None, :]  # (M,N,3)
                diff = diff * np.sqrt(w[None, None, :])
                r = P_sqrt[:, :, None] * diff  # (M,N,3)
                return r.reshape(-1)

            init_offsets = np.zeros(3, dtype=float)

    results = fit_minimizer(fit_func, init_offsets, loss=loss_func)
    assert results is not None

    # Decode solution
    if not only_translation:
        R_opt = Rot.from_rotvec(results.x[:3]).as_matrix()
        t_opt = results.x[3:6]
        if scale is True:
            s_opt = float(np.exp(results.x[6]))
        else:
            s_opt = 1.0
    else:
        R_opt = np.eye(3)
        t_opt = results.x[:3]
        if scale is True:
            s_opt = float(np.exp(results.x[3]))
        else:
            s_opt = 1.0

    return R_opt, t_opt, s_opt


def _cpd_mstep_classic_fit_minimizer_fast(
    X: NDArrayf,
    TY: NDArrayf,
    w: NDArrayf,
    estep: dict[str, NDArrayf],
    scale: bool,
    only_translation: bool,
    params_fit_or_bin: Any,  # InFitOrBinDict
) -> tuple[NDArrayf, NDArrayf, float]:
    """
    Minimization step of classic CPD using a generic fit_minimizer (fast collapsed form).

    Returns (R, t, s).
    """
    N, D = X.shape
    M, _ = TY.shape

    P = estep["P"]  # (M,N)
    P1 = estep["P1"]  # (M,)
    Np = float(estep["Np"])
    PX = estep["PX"]  # (M,3)

    # Check cross moment shape
    if PX.shape[0] != M:
        raise ValueError("estep['PX'] must have shape (M,3) for classic CPD fast M-step.")

    # Soft correspondence centroids for each Y_m
    P1_safe = np.clip(P1, 1e-12, None)
    Xbar = PX / P1_safe[:, None]  # (M,3)

    # Build the SVD-derived terms too (so shrink step is unchanged)
    muX = (
        np.divide(np.sum(estep["PX"], axis=0), Np)
        if estep["PX"].shape[0] == N
        else np.divide(np.sum(P @ X, axis=0), Np)
    )
    muY = np.divide(np.sum(np.dot(np.transpose(P), TY), axis=0), Np)
    X_hat = X - np.tile(muX, (N, 1))
    Y_hat = TY - np.tile(muY, (M, 1))
    A = np.dot(np.transpose(X_hat), np.transpose(P))
    A = np.dot(A, Y_hat)

    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    assert callable(fit_minimizer)
    loss_func = params_fit_or_bin["fit_loss_func"]

    w_sqrt = np.sqrt(P1_safe)  # (M,)

    if not only_translation:
        if scale is True:

            def fit_func(params: NDArrayf) -> NDArrayf:
                R = Rot.from_rotvec(params[:3]).as_matrix()
                t = params[3:6]
                s = float(np.exp(params[6]))

                pred = (s * (TY @ R.T)) + t.reshape(1, 3)  # (M,3)
                r = w_sqrt[:, None] * (Xbar - pred) * np.sqrt(w[None, :])  # (M,3)
                return r.reshape(-1)

            init_offsets = np.zeros(7, dtype=float)

        else:

            def fit_func(params: NDArrayf) -> NDArrayf:
                R = Rot.from_rotvec(params[:3]).as_matrix()
                t = params[3:6]
                s = 1.0

                pred = (s * (TY @ R.T)) + t.reshape(1, 3)
                r = w_sqrt[:, None] * (Xbar - pred) * np.sqrt(w[None, :])
                return r.reshape(-1)

            init_offsets = np.zeros(6, dtype=float)

    else:
        if scale is True:

            def fit_func(params: NDArrayf) -> NDArrayf:
                t = params[0:3]
                s = float(np.exp(params[3]))

                pred = (s * TY) + t.reshape(1, 3)
                r = w_sqrt[:, None] * (Xbar - pred) * np.sqrt(w[None, :])
                return r.reshape(-1)

            init_offsets = np.zeros(4, dtype=float)

        else:

            def fit_func(params: NDArrayf) -> NDArrayf:
                t = params[0:3]
                pred = TY + t.reshape(1, 3)
                r = w_sqrt[:, None] * (Xbar - pred) * np.sqrt(w[None, :])
                return r.reshape(-1)

            init_offsets = np.zeros(3, dtype=float)

    results = fit_minimizer(fit_func, init_offsets, loss=loss_func)
    assert results is not None

    if not only_translation:
        R_opt = Rot.from_rotvec(results.x[:3]).as_matrix()
        t_opt = results.x[3:6]
        s_opt = float(np.exp(results.x[6])) if scale else 1.0
    else:
        R_opt = np.eye(3)
        t_opt = results.x[:3]
        s_opt = float(np.exp(results.x[3])) if scale else 1.0

    return R_opt, t_opt, s_opt


def _cpd_shrink_classic(
    X: NDArrayf,
    Ycur: NDArrayf,
    estep: dict[str, NDArrayf],
    R: NDArrayf,
    t: NDArrayf,
    s: float,
    w: NDArrayf,
    sigma2: float,
    sigma2_min: float,
) -> tuple[float, float]:
    """Update classic CPD variance and objective from the expected squared residual."""

    P = estep["P"]  # (M,N)
    Pt1 = estep["Pt1"]  # (N,)
    P1 = estep["P1"]  # (M,)
    Np = max(float(estep["Np"]), 1e-12)  # scalar
    D = X.shape[1]
    if Ycur.shape[1] != D:
        raise ValueError("X and Ycur must have the same dimensionality.")

    # Weighted means (Fig. 2, Eq. 6)
    muX = (Pt1 @ X) / Np  # (D,)
    muY = (P1 @ Ycur) / Np  # (D,)

    # Centered clouds
    # Rotate moving points before applying axis weights
    X_hat = X - muX
    Y_hat = s * ((Ycur - muY) @ R.T)

    # Terms used in q and sigma2 update
    xPx = float(Pt1 @ np.sum(X_hat * X_hat * w, axis=1))
    YPY = float(P1 @ np.sum(Y_hat * Y_hat * w, axis=1))
    cross = float(np.sum((P @ X_hat) * Y_hat * w))

    # Include any remaining difference between transformed means
    mean_difference = muX - (s * (muY @ R.T) + t)
    mean_residual = Np * float(np.sum(mean_difference * mean_difference * w))
    squared_residual = max(xPx + YPY - 2.0 * cross + mean_residual, 0.0)

    # Objective (Eq. 7)
    q = squared_residual / (2.0 * sigma2) + (D * Np / 2.0) * np.log(sigma2)

    # Sigma2 update (Fig. 2, without the free-scale simplification)
    sigma2_new = squared_residual / (Np * D)

    # If sigma2 gets too small, we use a minimal sigma value instead
    sigma2_new = max(float(sigma2_new), float(sigma2_min))

    return float(sigma2_new), float(q)


def _cpd_estep_lsg(
    cache_lsg: dict[str, Any],
    sigma_terms: dict[str, Any],
    TY: NDArrayf,
    *,
    knn_tree: cKDTree | None = None,
    knn_k: int | None = None,
    knn_workers: int = -1,
) -> dict[str, NDArrayf]:
    """
    Expectation step of LSG-CPD.

    Returns a dictionary of precomputed quantities (P, M0, M1, M2, sum_P) used by the least-squares M-step.

    :param cache_lsg: LSG cache (contains X, normals, etc.).
    :param sigma_terms: Sigma-dependent terms returned by _lsg_update_sigma_dependent.
    :param TY: Transformed moving/source point cloud using the current estimate, shape (M,3).
        This mirrors classic CPD where the E-step is evaluated at the current transform.
    """
    X = cache_lsg["X"]  # (N,3)
    a = cache_lsg["a"]  # (N,)
    invSigma_flat = cache_lsg["invSigma_flat"]  # (N,9)
    x_invSigma = cache_lsg["x_invSigma"]  # (N,3)
    x_invSigma_x = cache_lsg["x_invSigma_x"]  # (N,)
    w = cache_lsg["w"]  # (3,)
    normals = cache_lsg["ref_normals"]  # (N,3)
    normal_variance = cache_lsg["normal_variance"]  # (N,)
    X_normal = cache_lsg["X_normal"]  # (N,) = x^T n

    F_matrix = sigma_terms["F_matrix"]  # (N,M)
    C_const = sigma_terms["C_const"]  # scalar
    c_const = sigma_terms["c_const"]  # scalar

    gY = np.asarray(TY, dtype=float)  # (M,3)

    N = X.shape[0]
    M = gY.shape[0]

    # Build P numerator either densely or for kNN pairs only
    P = np.zeros((N, M), dtype=float)

    if knn_tree is None:
        # Dense: plane term weighted (N,M)
        normal_distance = (normals @ gY.T) - X_normal[:, None]
        plane_term = (normal_distance * normal_distance) / normal_variance[:, None]

        # Calculate squared distances directly to avoid cancellation near an exact fit (N,M)
        weighted_reference = X * np.sqrt(w)
        weighted_moving = gY * np.sqrt(w)
        quad_term = scipy.spatial.distance.cdist(weighted_reference, weighted_moving, metric="sqeuclidean")

        P = F_matrix * np.exp(c_const * (a[:, None] * plane_term + quad_term))

    else:
        if knn_k is None:
            raise ValueError("If knn_tree is provided, knn_k must be provided as well.")

        # Query neighbors in anisotropically-weighted coordinate space
        w_sqrt = np.sqrt(np.clip(np.asarray(w, dtype=float).reshape(3), 0.0, None))
        TYs = gY * w_sqrt[None, :]
        dists, idx = knn_tree.query(TYs, k=min(int(knn_k), N), workers=int(knn_workers))

        if np.ndim(idx) == 1:
            idx = idx[:, None]
            dists = dists[:, None]
        k_eff = idx.shape[1]

        # Gather per-neighbor terms (M,k)
        a_nb = a[idx]
        normal_variance_nb = normal_variance[idx]
        X_normal_nb = X_normal[idx]
        normals_nb = normals[idx]  # (M,k,3)

        # Plane term (M,k)
        normal_dot_y = np.einsum("mkd,md->mk", normals_nb, gY)
        normal_distance = normal_dot_y - X_normal_nb
        plane_term = (normal_distance * normal_distance) / np.clip(normal_variance_nb, 1e-12, None)

        # The neighbour search already calculates weighted distances without cancellation
        quad_term = dists**2

        # F_nb = F_matrix[n, m] for (m,k) pairs
        cols_m = np.arange(M)[:, None]
        F_nb = F_matrix[idx, cols_m]  # (M,k)

        P_nb = F_nb * np.exp(c_const * (a_nb * plane_term + quad_term))  # (M,k)

        # Scatter into P (N,M)
        rows = idx.reshape(-1)  # n indices
        cols = np.repeat(np.arange(M), k_eff)  # m indices
        P[rows, cols] = P_nb.reshape(-1)

    # Normalize (same for both paths)
    denom = P.sum(axis=0, keepdims=True) + C_const
    P = P / np.clip(denom, 1e-300, None)

    # Sufficient stats (same for both paths)
    M0_flat = P.T @ invSigma_flat
    M0 = M0_flat.reshape(gY.shape[0], 3, 3)

    M1 = P.T @ x_invSigma
    M2 = P.T @ x_invSigma_x
    sum_P = float(np.sum(P))

    return {"P": P, "M0": M0, "M1": M1, "M2": M2, "sum_P": np.asarray(sum_P)}


def _lsg_build_whitened_terms(
    M0: NDArrayf,
    M1: NDArrayf,
) -> tuple[NDArrayf, NDArrayf]:
    """
    Build Cholesky factors L_m and targets mu_m for the whitened least-squares residuals.

    :param M0: (M,3,3) SPD matrices.
    :param M1: (M,3) vectors.
    :return: (Ls, mus) with Ls shape (M,3,3) and mus shape (M,3).
    """
    M = M0.shape[0]
    Ls = np.zeros((M, 3, 3), dtype=float)
    mus = np.zeros((M, 3), dtype=float)

    for m in range(M):
        A = M0[m]
        b = M1[m]

        # Points assigned entirely to the outlier distribution contribute no residual
        if not np.any(A):
            continue

        # Scale jitter per axis to preserve unequal weights
        jitter = 1e-12 * np.maximum(np.diag(A), np.finfo(float).tiny)
        A_stable = A + np.diag(jitter)

        try:
            L = np.linalg.cholesky(A_stable)
        except np.linalg.LinAlgError:
            # Fallback: eigen clamp
            w, V = np.linalg.eigh(A_stable)
            w = np.clip(w, 1e-12, None)
            A_spd = (V * w) @ V.T
            L = np.linalg.cholesky(A_spd)

        mu = np.linalg.solve(A_stable, b)

        # NumPy returns A = L L^T, so residuals must use L^T to reproduce the quadratic
        Ls[m] = L.T
        mus[m] = mu

    return Ls, mus


def _cpd_mstep_lsg_least_squares(
    TY: NDArrayf,
    estep: dict[str, NDArrayf],
    only_translation: bool,
    params_fit_or_bin: Any,
) -> tuple[NDArrayf, NDArrayf]:
    """
    Minimization step of LSG-CPD.

    Uses the generic fit_minimizer on a whitened residual.

    :param TY: Transformed moving points for this iteration (M, 3).
    :param estep: Output of LSG E-step with at least "M0" (M,3,3) and "M1" (M,3).
    :param only_translation: Whether to solve only translation, otherwise solves rotation+translation.
    :param params_fit_or_bin: Dict with "fit_minimizer" and "fit_loss_func" entries.

    :return: (R, t)
    """
    M0 = estep["M0"]  # (M,3,3)
    M1 = estep["M1"]  # (M,3)

    # Build whitened terms once for this M-step
    Ls, mus = _lsg_build_whitened_terms(M0=M0, M1=M1)

    # Define loss function (same naming as ICP)
    loss_func = params_fit_or_bin["fit_loss_func"]
    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    assert callable(fit_minimizer)

    # With rotation: optimize rotvec + translation
    if not only_translation:

        def fit_func(offsets: NDArrayf) -> NDArrayf:
            # offsets = [rx, ry, rz, tx, ty, tz]
            R = Rot.from_rotvec(offsets[:3]).as_matrix()
            t = offsets[3:6]
            gY = (TY @ R.T) + t.reshape(1, 3)  # (M,3)
            diff = gY - mus  # (M,3)
            r = np.einsum("mij,mj->mi", Ls, diff)  # (M,3)
            return r.reshape(-1)

        # Initial offset near zero
        init_offsets = np.zeros(6, dtype=float)

    # Without rotation: optimize translation only
    else:

        def fit_func(offsets: NDArrayf) -> NDArrayf:
            # offsets = [tx, ty, tz]
            t = offsets[:3]
            gY = TY + t.reshape(1, 3)  # (M,3)
            diff = gY - mus  # (M,3)
            r = np.einsum("mij,mj->mi", Ls, diff)  # (M,3)
            return r.reshape(-1)

        # Initial offset near zero
        init_offsets = np.zeros(3, dtype=float)

    results = fit_minimizer(fit_func, init_offsets, loss=loss_func)

    assert results is not None

    if not only_translation:
        R_opt = Rot.from_rotvec(results.x[:3]).as_matrix()
        t_opt = results.x[3:6]
    else:
        R_opt = np.eye(3, dtype=float)
        t_opt = results.x[:3]

    return R_opt, t_opt


def _cpd_shrink_lsg(
    TY: NDArrayf,
    estep: dict[str, NDArrayf],
    R: NDArrayf,
    t: NDArrayf,
    sigma2_min: float,
) -> tuple[float, float]:
    """
    Shrink step of LSG-CPD.

    Updates sigma2 and returns loglikelihood-like objective, following the same quadratic structure used in LSG code.
    """
    M0 = estep["M0"]  # (M,3,3)
    M1 = estep["M1"]  # (M,3)
    M2 = estep["M2"]  # (M,)
    sum_P = float(estep["sum_P"])

    # g(y) = R y + t
    gY = (TY @ R.T) + t.reshape(1, 3)  # (M,3)

    # Equivalent of:
    #   sum_m gY_m^T M0_m gY_m - 2 sum_m gY_m^T M1_m + sum_m M2_m
    term1 = float(np.einsum("mi,mij,mj->", gY, M0, gY))
    term2 = float(2.0 * np.einsum("mi,mi->", gY, M1))
    term3 = float(np.sum(M2))
    q = term1 - term2 + term3

    sigma2_new = q / max(3.0 * sum_P, 1e-12)

    # If sigma2 gets too small, we use a minimal sigma value instead
    sigma2_new = max(float(sigma2_new), float(sigma2_min))

    return float(sigma2_new), float(q)


def _cpd_fit(
    ref_epc: NDArrayf,
    tba_epc: NDArrayf,
    trans_tba_epc: NDArrayf,
    params_fit_or_bin: InFitOrBinDict,
    weight_cpd: float,
    sigma2: float | None,
    sigma2_min: float,
    scale: bool = False,
    only_translation: bool = False,
    lsg: bool = False,
    # Precomputed constants reused across iterations
    cache: dict[str, Any] | None = None,
) -> tuple[NDArrayf, float, float]:
    """
    Fit step of Coherent Point Drift by expectation-minimization, with variance updating.

    See Myronenko and Song (2010), https://doi.org/10.1109/TPAMI.2010.46, Figure 2, for equations below and in
    subfunctions.
    See Liu et al. (2021), https://doi.org/10.1109/ICCV48922.2021.01501 for local surface geometry (LSG) method.

    Note: CPD often solves for the full absolute transform again at every step with different initialization.
    Here we solve for the step transform instead with no initialization (equivalent), but carry the absolute
    transform to properly update the shrinking step.
    """

    # Convert inputs from 3xN to Nx3 for CPD math (classic CPD notation uses row vectors)
    X = ref_epc.T
    Y = tba_epc.T
    TY = trans_tba_epc.T

    # Get shape of inputs
    N, D = X.shape
    M, _ = Y.shape

    # 0/ Initialize variance if not defined
    assert cache is not None
    if sigma2 is None:
        # Match the weighted distances used by the expectation step
        weights = cache["classic"]["w"]
        spread = X.var(axis=0) + TY.var(axis=0) + (X.mean(axis=0) - TY.mean(axis=0)) ** 2
        sigma2 = max(float(np.sum(weights * spread) / D), sigma2_min)

    # Get kNN tree if used to accelerate expectation step
    knn = None if cache is None else cache.get("knn", None)
    knn_tree = None if knn is None else knn["tree"]
    knn_k = None if knn is None else knn["k"]

    # Classic CPD
    if not lsg:
        w = cache["classic"]["w"]

        # 1/ Expectation step
        estep = _cpd_estep_classic(
            X=X, Y=Y, TY=TY, w=w, weight_cpd=weight_cpd, sigma2=float(sigma2), knn_tree=knn_tree, knn_k=knn_k
        )

        # 2/ Minimization step
        use_generic_mstep = False  # To check internally the consistency with old implementation
        if use_generic_mstep:
            R, t, s = _cpd_mstep_classic_fit_minimizer(
                X=X,
                TY=TY,
                estep=estep,
                scale=scale,
                w=w,
                only_translation=only_translation,
                params_fit_or_bin=params_fit_or_bin,
            )
        else:
            R, t, s = _cpd_mstep_classic_fit_minimizer_fast(
                X=X,
                TY=TY,
                estep=estep,
                scale=scale,
                w=w,
                only_translation=only_translation,
                params_fit_or_bin=params_fit_or_bin,
            )

        # 3/ Update variance and objective function
        sigma2_new, q = _cpd_shrink_classic(
            X=X, Ycur=TY, estep=estep, R=R, t=t, s=s, w=w, sigma2=float(sigma2), sigma2_min=float(sigma2_min)
        )

    # LSG-CPD
    else:
        # LSG-CPD uses normals and local plane ratios, and replaces the SVD M-step
        # by a least-squares minimization of whitened residuals.
        assert cache is not None and cache["lsg"] is not None
        cache_lsg = cache["lsg"]

        sigma_terms = _lsg_update_sigma_dependent(
            cache_lsg=cache_lsg,
            sigma2=float(sigma2),
            weight_cpd=float(weight_cpd),
        )

        # 1/ Expectation step evaluated at current transform (TY)
        estep_lsg = _cpd_estep_lsg(
            cache_lsg=cache_lsg,
            sigma_terms=sigma_terms,
            TY=TY,
            knn_tree=knn_tree,
            knn_k=knn_k,
        )

        # 2/ Minimization step
        R, t = _cpd_mstep_lsg_least_squares(
            TY,
            estep=estep_lsg,
            only_translation=only_translation,
            params_fit_or_bin=params_fit_or_bin,
        )

        # 3/ Update variance and objective function
        sigma2_new, q = _cpd_shrink_lsg(
            TY,
            estep=estep_lsg,
            R=R,
            t=t,
            sigma2_min=float(sigma2_min),
        )

    # Build output matrix
    matrix = np.eye(4)
    matrix[:3, :3] = R
    matrix[:3, 3] = t

    return matrix, float(sigma2_new), float(q)


def _cpd_iteration_step(
    iterating_input: tuple[NDArrayf, float, float],
    ref_epc: NDArrayf,
    tba_epc: NDArrayf,
    params_fit_or_bin: InFitOrBinDict,
    weight_cpd: float,
    sigma2_min: float,
    only_translation: bool,
    lsg: bool = False,
    cache: dict[str, Any] | None = None,
) -> tuple[tuple[NDArrayf, float, float], dict[str, float], None]:
    """
    Iteration step for Coherent Point Drift algorithm.

    Returns the updated iterating input (affine matrix, variance and objective function).
    """
    matrix, sigma2, q = iterating_input

    # Apply transform matrix from previous step
    trans_tba_epc = _apply_matrix_pts_mat(tba_epc, matrix=matrix)

    # Fit to get new step transform
    # (Note: the CPD algorithm re-computes the full transform from the original target point cloud,
    # so there is no need to combine a step transform within the iteration as in ICP/LZD)
    step_matrix, new_sigma2, new_q = _cpd_fit(
        ref_epc=ref_epc,
        tba_epc=tba_epc,
        trans_tba_epc=trans_tba_epc,
        sigma2=sigma2,
        weight_cpd=weight_cpd,
        sigma2_min=sigma2_min,
        only_translation=only_translation,
        lsg=lsg,
        cache=cache,
        params_fit_or_bin=params_fit_or_bin,
    )

    # Compute statistic on offset to know if it reached tolerance
    offset_q = np.abs(q - new_q)

    # Add step matrix to full matrix
    new_matrix = step_matrix @ matrix

    translations = step_matrix[:3, 3]
    rotations = step_matrix[:3, :3]
    offset_translation = np.sqrt(np.sum(translations**2))
    offset_rotation = np.rad2deg(np.arccos(np.clip((np.trace(rotations) - 1) / 2, -1, 1)))

    step_statistics = {
        "objective_func": float(offset_q),
        "translation": float(offset_translation),
        "rotation": float(offset_rotation),
    }

    return (new_matrix, new_sigma2, new_q), step_statistics, None


def cpd(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    weight_cpd: float,
    params_random: InRandomDict,
    params_fit_or_bin: InFitOrBinDict,
    max_iterations: int,
    tolerance_q: float | None,
    tolerance_translation: float | None,
    tolerance_rotation: float | None,
    sampling_strategy: Literal["independent", "same_xy", "nearest_xy"] = "nearest_xy",
    anisotropic: Literal["xy_vs_z", "per_axis"] | None = "xy_vs_z",
    estep_knn_k: int | None = 64,
    only_translation: bool = False,
    lsg: bool = False,
    standardize: bool = True,
    mp_config: MultiprocConfig | None = None,
    temporary_files: ExitStack | None = None,
    *,
    iterative_sampling: bool = False,
) -> tuple[NDArrayf, tuple[float, float, float], int, OutIterativeDict]:
    """
    Main function for Coherent Point Drift coregistration including "local surface geometry" (LSG) variant.

    See Myronenko and Song (2010), https://doi.org/10.1109/TPAMI.2010.46 for original implementation.
    See Liu et al. (2021), https://doi.org/10.1109/ICCV48922.2021.01501 for LSG variant.

    This function subsamples input data, then runs CPD iteration steps to optimize its expectation-minimization until
    convergence or a maximum of iterations is reached.

    The function assumes we have two DEMs, or DEM and an elevation point cloud, in the same CRS.
    """

    # Common X/Y sampling in ICP and CPD requires a raster for interpolation
    if sampling_strategy == "same_xy" and not (_is_raster(ref_elev) or _is_raster(tba_elev)):
        raise ValueError("same_xy requires at least one raster. Use nearest_xy or independent for two point clouds.")

    if mp_config is not None:
        assert temporary_files is not None
    ref_elev, tba_elev = _prepare_affine_inputs(ref_elev, tba_elev, mp_config, temporary_files)

    # Derive centroid and scale ahead of any potential iterative sampling loop, and scale translation tolerance
    centroid, scale = _get_centroid_scale(ref_elev=ref_elev, mp_config=mp_config)
    if not standardize:
        scale = 1
    if tolerance_translation is not None:
        tolerance_translation /= scale

    # Initial values and tolerances as dictionary
    init_matrix = np.eye(4)  # Initial matrix is the identity transform
    init_q = np.inf
    init_sigma2 = None
    tolerances = {"translation": tolerance_translation, "rotation": tolerance_rotation, "objective_func": tolerance_q}

    # Derive normals if method is LSG, otherwise not
    invert_output = False
    if lsg:
        if _is_raster(ref_elev):
            fixed_elev = "ref"
        elif _is_raster(tba_elev):
            fixed_elev = "tba"
        else:
            raise TypeError("LSG-CPD requires one input to be a DEM raster to derive normals.")

        # The normals must always be derived relative to a "fixed reference" (we don't rotate them during iterations),
        # so internally we'll need to invert inputs if 'tba' is the raster, then invert the matrix at the end
        if fixed_elev == "tba":
            invert_output = True
            ref_elev, tba_elev = tba_elev, ref_elev

        # Now ref is always the raster
        aux_vars = _dem_geometry(ref_elev, True, mp_config, temporary_files)
        aux_tied_to: str | dict[str, str] = "ref"
        if sampling_strategy != "same_xy":
            # Exclude moving points where reference normals are invalid
            aux_tied_to = dict.fromkeys(aux_vars, "ref")
            aux_vars["normal_validity"] = aux_vars["nx"]
            aux_tied_to["normal_validity"] = "tba"
    else:
        aux_vars = None
        aux_tied_to = "ref"

    # If we iterate the sampling, we re-define maximum iterations to be in the outside loop,
    # running a single CPD iteration with every sample
    if iterative_sampling:
        in_loop_max_it = 1
        out_loop_max_it = max_iterations
    # Otherwise, we run a single iteration of outside loop, as if there was no loop
    else:
        in_loop_max_it = max_iterations
        out_loop_max_it = 1

    # Initialize values for iterative sampling loop (tba_elev updates out_step_matrix that updates tba_elev)
    list_iteration_stats = []
    final_matrix = np.eye(4)
    original = tba_elev.copy()
    tba_elev_orig = _get_raster_interface(original) if _is_raster(tba_elev) else _get_pointcloud_interface(original)
    new_q = init_q
    new_sigma2 = init_sigma2
    for i in range(out_loop_max_it):
        # Pre-process raster or point cloud inputs to subsampled points
        ref_epc, tba_epc, sub_aux = _sample_coreg_inputs(
            mp_config=mp_config,
            subsample=params_random["subsample"],
            random_state=params_random["random_state"],
            ref_elev=ref_elev,
            tba_elev=tba_elev,  # For iterative sampling, tba_elev is updated below
            aux_vars=aux_vars,
            aux_tied_to=aux_tied_to,
            inlier_mask=inlier_mask,
            sampling_strategy=sampling_strategy,
        )

        # Remove centroid and standardize to facilitate numerical convergence
        ref_epc, tba_epc = _standardize_epc(ref_epc, tba_epc, centroid=centroid, scale=scale)

        # Calculate standard deviation for axes for optional anisotropic weighting
        w_axis = _axis_weights_from_epc(ref_epc, anisotropic=anisotropic)

        # Re-stack normals if defined
        if sub_aux is not None:
            norms = np.vstack((sub_aux["nx"], sub_aux["ny"], sub_aux["nz"])).T
        else:
            norms = None

        # Run rigid CPD registration
        # Iterate through method until tolerance or max number of iterations is reached
        iterating_input = (init_matrix, new_sigma2, new_q)
        # Square the tolerance for the variance bound
        sigma2_min = (tolerance_translation / 10) ** 2 if tolerance_translation is not None else np.finfo(float).eps
        # Pre-compute values reused through iteration for efficiency
        cpd_cache = _cpd_precompute(
            ref_epc=ref_epc,
            tba_epc=tba_epc,
            weight_cpd=weight_cpd,
            lsg=lsg,
            ref_normals=norms,
            axis_weights=w_axis,
            estep_knn_k=estep_knn_k,
        )
        constant_inputs = (
            ref_epc,
            tba_epc,
            params_fit_or_bin,
            weight_cpd,
            sigma2_min,
            only_translation,
            lsg,
            cpd_cache,
        )  # For iterative sampling, tba_epc is updated above
        new_output, new_stats, output_iterative, _ = _iterate_method(
            method=_cpd_iteration_step,
            iterating_input=iterating_input,
            constant_inputs=constant_inputs,
            tolerances=tolerances,
            max_iterations=in_loop_max_it,
        )

        # Re-define inputs
        out_step_matrix = new_output[0]
        new_sigma2 = new_output[1]
        new_q = new_output[2]

        # We invert, destandardize and update the matrix
        out_step_matrix[:3, 3] *= scale
        final_matrix = out_step_matrix @ final_matrix

        # If we apply iterative sampling, we need to do additional things each loop
        if iterative_sampling:
            # Update the to-be-aligned elevation before subsampling so each iteration uses the transformed X/Y positions
            assert temporary_files is not None
            config = temporary_files.enter_context(mp_config.temporary()) if mp_config is not None else None
            if config is not None and not _is_raster(tba_elev_orig):
                # Use point row counts and a point file format
                config.chunks = int(np.prod(config.chunks))
                config.driver = "GPKG"
            moved = apply_matrix(tba_elev_orig, final_matrix, centroid=centroid, resample=False, mp_config=config)
            tba_elev = _get_raster_interface(moved) if _is_raster(tba_elev_orig) else _get_pointcloud_interface(moved)
            # We update the iterative output with the outside loop iteration number
            it_stats = output_iterative["iteration_stats"]
            it_stats["iteration"] = i + 1
            list_iteration_stats.append(it_stats)

            # Check exit condition was reached in inside loop
            if all(tolerances[k] is None or new_stats[k] < tolerances[k] for k in tolerances):
                logging.debug("Exiting outside loop of iterative sampling as statistics have all reached tolerance.")
                break

    # Over-write iterative output for iterative sampling
    if iterative_sampling:
        iteration_stats = pd.concat(list_iteration_stats)
        output_iterative = OutIterativeDict(
            last_iteration=i + 1, iteration_stats=iteration_stats, converged=output_iterative["converged"]
        )

    # Get subsample size
    # TODO: Support reporting different number of subsamples when independent?
    subsample_final = min(ref_epc.shape[1], tba_epc.shape[1])

    # If we solved the swapped problem for LSG (tba was the fixed reference), invert to keep external convention
    if lsg and invert_output:
        final_matrix = invert_matrix(final_matrix)

    return final_matrix, centroid, subsample_final, output_iterative


#######################
# 6/ Least Z-difference
#######################


def _check_lzd_rank(
    x: NDArrayf,
    y: NDArrayf,
    z: NDArrayf,
    gradx: NDArrayf,
    grady: NDArrayf,
    only_translation: bool,
) -> NDArrayf:
    """
    Require enough terrain variation to distinguish the active LZD parameters.

    Return the checked design matrix with three translation columns and, if requested, three rotation columns.
    """

    # Derive translation columns from the surface normal and rotation columns about the fit centroid
    normals = np.column_stack((-gradx, -grady, np.ones_like(gradx)))
    if only_translation:
        design = normals
        names: tuple[str, ...] = ("tx", "ty", "tz")
    else:
        centered = np.column_stack((x, y, z))
        design = np.column_stack((normals, np.cross(centered, normals)))
        names = ("tx", "ty", "tz", "rx", "ry", "rz")
    _check_fit_rank(design, names, "LZD")
    return design


def _lzd_aux_vars(
    array: NDArrayf,
    transform: affine.Affine,
) -> tuple[NDArrayf, NDArrayf]:
    """
    Deriving gradient in X/Y expected by the Least Z-difference coregistration.

    :return: Gradient in X/Y, scaled based on the DEM resolution.
    """

    # Derive gradients along the raster axes
    dem_array = array if is_dask_array(array) else np.asarray(np.ma.filled(array, np.nan))
    gradient_x, gradient_y = _dem_gradients(dem_array)

    # Convert column/row derivatives to gradients per map X/Y unit
    # The inverse affine accounts for both pixel size and rotation
    # For a north-up raster, inverse.e is already negative (because rows increase southward), so matches the gradient
    inverse = ~transform
    gradient_x, gradient_y = (
        inverse.a * gradient_x + inverse.d * gradient_y,
        inverse.b * gradient_x + inverse.e * gradient_y,
    )

    return gradient_x, gradient_y


def _lzd_fit_func_nonlinear(
    inputs: tuple[RasterBase, NDArrayf, tuple[float, float, float], MultiprocConfig | None],
    t1: float,
    t2: float,
    t3: float,
    alpha1: float,
    alpha2: float,
    alpha3: float,
) -> NDArrayf:
    """
    Fit function for nonlinear LZD.

    Returns elevation residuals after applying a candidate rigid step transform to the point cloud:
        r = z_grid(x', y') - z'

    :param inputs: Tuple of (reference raster, point cloud, centroid, worker settings).
        - sub_rst: Reference raster sampled at candidate X/Y coordinates.
        - pts_epc: Point cloud as 3xN array (in map coordinates).
        - centroid: Centroid used as rotation center for _apply_matrix_pts_mat.
        - mp_config: Worker settings for interpolating the raster values.
    :param t1: Translation in X.
    :param t2: Translation in Y.
    :param t3: Translation in Z.
    :param alpha1: Rotation around X.
    :param alpha2: Rotation around Y.
    :param alpha3: Rotation around Z.

    :return: 1D array of finite residuals (dh) in map units.
    """

    sub_rst, pts_epc, centroid, mp_config = inputs

    # Build candidate step matrix
    step = matrix_from_translations_rotations(t1, t2, t3, alpha1, alpha2, alpha3, use_degrees=False)

    # Apply candidate step to current points
    pts_step = _apply_matrix_pts_mat(pts_epc, matrix=step, centroid=centroid)

    x = pts_step[0, :]
    y = pts_step[1, :]
    z = pts_step[2, :]

    # Residuals: grid elevation at transformed XY minus transformed Z
    dh = np.asarray(sub_rst.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config)) - z
    dh = np.asarray(dh).reshape(-1)

    # Exclude invalid samples from the objective without changing its residual dimensions during finite differences
    valid = np.isfinite(dh)
    if not np.any(valid):
        raise ValueError("The subsample contains no more valid values during nonlinear LZD fitting.")
    return np.where(valid, dh, 0.0)


def _lzd_fit_nonlinear(
    sub_rst: RasterBase,
    pts_epc: NDArrayf,
    centroid: tuple[float, float, float],
    params_fit_or_bin: InFitOrBinDict,
    only_translation: bool,
    mp_config: MultiprocConfig | None = None,
    **kwargs: Any,
) -> NDArrayf:
    """
    Optimize one nonlinear LZD step transform by minimizing dh residuals directly.

    This is analogous to ICP's point-to-plane nonlinear solve pattern:
    - return a residual vector (here: vertical residuals),
    - let fit_minimizer + loss handle robust losses.

    :param sub_rst: Reference raster sampled during optimization.
    :param pts_epc: Current point cloud as 3xN array (already in the current iteration frame).
    :param centroid: Centroid used as rotation center for _apply_matrix_pts_mat.
    :param params_fit_or_bin: Fit configuration dictionary (expects keys "fit_minimizer" and "fit_loss_func").
    :param only_translation: Whether to solve only for translation (no rotations).
    :param kwargs: Extra keyword arguments forwarded to fit_minimizer.
    :param mp_config: Worker settings for interpolating the raster values.

    :return: Step affine matrix (4x4) for this iteration.
    """

    inputs = (sub_rst, pts_epc, centroid, mp_config)

    fit_minimizer = params_fit_or_bin["fit_minimizer"]
    assert callable(fit_minimizer)
    loss_func = params_fit_or_bin["fit_loss_func"]

    # Start from an identity step, fitting three translations and optionally three rotations
    parameter_count = 3 if only_translation else 6
    init_offsets = np.zeros(parameter_count, dtype=float)

    def fit_func(offsets: NDArrayf) -> NDArrayf:
        """Evaluate vertical residuals with zero rotations when fitting translations only."""

        parameters = np.zeros(6, dtype=float)
        parameters[:parameter_count] = offsets
        return _lzd_fit_func_nonlinear(inputs, *parameters)

    results = fit_minimizer(fit_func, init_offsets, loss=loss_func, **kwargs)

    # Restore zero rotations for translation-only fits before constructing the step matrix
    beta = np.zeros(6, dtype=float)
    beta[:parameter_count] = results.x

    return matrix_from_translations_rotations(
        t1=float(beta[0]),
        t2=float(beta[1]),
        t3=float(beta[2]),
        alpha1=float(beta[3]),
        alpha2=float(beta[4]),
        alpha3=float(beta[5]),
        use_degrees=False,
    )


def _lzd_fit_func(
    inputs: tuple[NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf],
    t1: float,
    t2: float,
    t3: float,
    alpha1: float,
    alpha2: float,
    alpha3: float,
    scale: float = 0.0,
) -> NDArrayf:
    """
    Fit function of Least Z-difference coregistration, Rosenholm and Torlegård (1988).

    Linearizes a rigid transformation for small rotations and utilizes dZ as a differential function of the plane
    coordinates (Equation 6).

    Will solve for the 7 parameters of a scaled rigid transform.

    :param inputs: Inputs not optimized by fit function: 1D arrays of X, Y, Z, as well as elevation change and elevation
        gradient along X and Y evaluated at X/Y coordinates.
    :param t1: Translation in X.
    :param t2: Translation in Y.
    :param t3: Translation in Z.
    :param alpha1: Rotation around X.
    :param alpha2: Rotation around Y.
    :param alpha3: Rotation around Z.
    :param scale: Scaling factor.

    :return: 1D array of residuals between elevation change and approximate rigid transformation in X/Y.
    """

    # Get constant inputs
    x, y, z, dh, gradx, grady = inputs

    # We compute lambda from estimated parameters (Equation 6)
    lda = (
        t3
        - x * alpha2
        + y * alpha1
        + z * scale
        - gradx * (t1 + x * scale - y * alpha3 + z * alpha2)
        - grady * (t2 + x * alpha3 + y * scale - z * alpha1)
    )

    # Get residuals with elevation change
    res = lda - dh

    return res


def _lzd_tls_observation_covariance(
    inputs: Sequence[NDArray[Any]],
    errors: _SampledErrors,
    pixel_size: float | tuple[float, float],
    only_translation: bool,
    gradient_variances: tuple[NDArrayf, NDArrayf] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """
    Calculate the covariances of height differences and TLS gradient variables.

    The results have shapes (N,) and (2 or 5, 2 or 5, N). Complex heights and gradients are supported
    so the same formulas can be differentiated when propagating native elevation errors.
    gradient_variances supplies per-observation X/Y variances for mapped correlation components.
    """

    x, y, z, _, gx, gy = inputs
    sig_h_other, _, sig_h_grid, corr_h_grid = errors

    # Transform sigma in variance to simplify writing below
    # If sig_h_grid is not defined, we simply apply a fraction of sig_h_other
    if sig_h_grid is not None:
        var_h_grid = sig_h_grid**2
    elif sig_h_other is not None:
        var_h_grid = np.mean(sig_h_other**2) / 1000 * np.ones(len(x))
    else:
        raise ValueError("TLS error propagation requires elevation errors for at least one input.")

    # Get amplitude of gradient errors from elevation errors and their correlations
    spacing_x, spacing_y = pixel_size if isinstance(pixel_size, tuple) else (pixel_size, pixel_size)
    corr_func = corr_h_grid[0] if corr_h_grid is not None else None
    if gradient_variances is None:
        correlation_x = corr_func(2 * spacing_x) if corr_func is not None else 0
        correlation_y = corr_func(2 * spacing_y) if corr_func is not None else 0
        var_gx = var_h_grid * (1 - correlation_x) / (2 * spacing_x**2)
        var_gy = var_h_grid * (1 - correlation_y) / (2 * spacing_y**2)
    else:
        var_gx, var_gy = gradient_variances
    var_dh = var_h_grid + sig_h_other**2 if sig_h_other is not None else var_h_grid
    var_z = var_h_grid / 10000
    var_x = var_h_grid / 10000
    var_y = var_h_grid / 10000

    # 1/ Covariance of dependent variable
    cov_Y = var_dh

    # 2/ Covariance of independent variable
    # Build a (2, 2, N) or (5, 5, N) covariance for gradients and optional rotation variables
    # The intercept constant (z translation) has no input error and is added by the multilinear model

    # Diagonals
    var_X = np.array(
        [
            var_gx,
            var_gy,
            z**2 * var_gy + var_z * gy**2 + var_y,
            z**2 * var_gx + var_z * gx**2 + var_x,
            y**2 * var_gx + x**2 * var_gy + var_x * gy**2 + var_y * gx**2,
        ]
    )

    # For zeros
    zeros = np.zeros(len(z))
    # Deactivate black formatting for readability of the matrix
    # fmt: off
    cov_XX = np.stack(
        [
            [
                var_X[0], zeros, zeros, z * var_gx, -y * var_gx,
            ],
            [
                zeros, var_X[1], -z * var_gy, zeros, x * var_gy,
            ],
            [
                zeros, -z * var_gy, var_X[2], var_z * gx * gy, -z * x * var_gy + gx * var_y,
            ],
            [
                z * var_gx, zeros, var_z * gx * gy, var_X[3], -z * y * var_gx + gy * var_x,
            ],
            [
                -y * var_gx,
                x * var_gy,
                -z * x * var_gy + gx * var_y,
                -z * y * var_gx + gy * var_x,
                var_X[4],
            ],
        ]
    )
    # Reactivate black formatting
    # fmt: on

    # Translation fits use only gradient errors, excluding coordinate errors from the rotation variables
    if only_translation:
        var_X = var_X[:2]
        cov_XX = cov_XX[:2, :2]

    return cov_Y, cov_XX


def _lzd_tls_score(
    beta: NDArray[Any],
    inputs: Sequence[NDArray[Any]],
    errors: _SampledErrors,
    pixel_size: float | tuple[float, float],
    gradient_variances: tuple[NDArrayf, NDArrayf] | None = None,
) -> NDArray[Any]:
    """
    Calculate each observation's contribution to the TLS objective derivative.

    This reproduces the weights and regularization in _lzd_fit_gls_tls(). Profiling out the ODR observation
    adjustments gives sum(residual**2 / variance), where variance depends on the fitted parameters. We also
    differentiate that variance, including its dependence on heights and gradients. Complex inputs are supported
    so _lzd_tls_spatial_covariance() can calculate derivatives without subtracting nearly equal values.
    """

    # 1/ Reproduce the original TLS observation variances
    variance_y, covariance_x = _lzd_tls_observation_covariance(
        inputs, errors, pixel_size, len(beta) == 3, gradient_variances
    )
    covariance_x = covariance_x.transpose(2, 0, 1)

    # 2/ Build the gradient and rotation variables, in ODR order with the vertical translation first
    x, y, z, dh, gx, gy = inputs
    variables = np.stack((-gx, -gy, y + gy * z, -x - gx * z, gx * y - gy * x))
    if len(beta) == 3:
        variables = variables[:2]

    return _tls_score(beta, variables, dh, variance_y, covariance_x.transpose(1, 2, 0))


def _lzd_tls_observation_jacobians(
    beta: NDArrayf,
    inputs: tuple[NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf],
    errors: _SampledErrors,
    pixel_size: float | tuple[float, float],
    gradient_variances: tuple[NDArrayf, NDArrayf] | None = None,
) -> tuple[NDArrayf, NDArrayf, NDArrayf, NDArrayf]:
    """Differentiate the TLS fit with respect to sampled heights, differences and gradients."""

    # 1/ Differentiate the TLS estimating equation with respect to parameters and measured values
    order = np.array([1, 2, 0] if len(beta) == 3 else [1, 2, 0, 3, 4, 5])
    parameters = beta[np.argsort(order)]
    step = 1e-20
    hessian = np.empty((len(beta), len(beta)))
    for column in range(len(beta)):
        moved = parameters.astype(complex)
        moved[column] += 1j * step
        hessian[:, column] = (
            np.imag(_lzd_tls_score(moved, inputs, errors, pixel_size, gradient_variances).sum(axis=0)) / step
        )
    hessian = (hessian + hessian.T) / 2

    # Coordinates are fixed, while other heights, elevation differences and both gradients are uncertain
    derivatives = []
    for column in (2, 3, 4, 5):
        moved_inputs: list[NDArray[Any]] = list(inputs)
        moved_inputs[column] = inputs[column].astype(complex) + 1j * step
        derivative = (
            np.imag(_lzd_tls_score(parameters, tuple(moved_inputs), errors, pixel_size, gradient_variances)) / step
        )
        derivatives.append(-np.linalg.solve(hessian, derivative.T)[order])

    return derivatives[0], derivatives[1], derivatives[2], derivatives[3]


def _lzd_tls_spatial_covariance(
    beta: NDArrayf,
    inputs: tuple[NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf, NDArrayf],
    errors: _SampledErrors,
    pixel_size: float | tuple[float, float],
    error_structure: tuple[gu.ErrorStructure | None, gu.ErrorStructure | None],
    error_predictors: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None],
    gradient_variances: tuple[NDArrayf, NDArrayf] | None = None,
) -> NDArrayf:
    """Propagate spatial height and gradient errors through the sampled TLS estimating equation."""

    # Differentiate the fit with respect to the sampled variables
    height, difference, gradient_x, gradient_y = _lzd_tls_observation_jacobians(
        beta, inputs, errors, pixel_size, gradient_variances
    )
    coordinates = np.column_stack(inputs[:2])
    covariance = np.zeros((len(beta), len(beta)))

    # Both elevation inputs contribute to differences, while the grid also contributes gradient errors
    other, grid = error_structure
    if other is not None:
        covariance += _propagate_sampled_covariance(coordinates, height - difference, other, error_predictors[0])
    if grid is not None:
        covariance += _propagate_sampled_covariance(
            coordinates, difference, grid, error_predictors[1], (gradient_x, gradient_y), pixel_size
        )
    return covariance


def _lzd_fit_gls_tls(
    x: NDArrayf,
    y: NDArrayf,
    z: NDArrayf,
    dh: NDArrayf,
    gx: NDArrayf,
    gy: NDArrayf,
    pixel_size: float | tuple[float, float],
    sig_h_other: NDArrayf | None,
    corr_h_other: _CorrelationModel | None,
    sig_h_grid: NDArrayf | None = None,
    corr_h_grid: _CorrelationModel | None = None,
    force_opti: Literal["gls", "tls"] | None = None,
    only_translation: bool = False,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    components: Sequence[tuple[NDArrayf, _CorrelationModel | None]] | None = None,
    error_structure: tuple[gu.ErrorStructure | None, gu.ErrorStructure | None] | None = None,
    error_predictors: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None] = (None, None),
    tls_method: Literal["spatial", "independent"] = "independent",
) -> tuple[NDArrayf, NDArrayf, NDArrayf]:
    """
    Error-aware LZD using either generalized least-squares (GLS) or total least-squares (TLS), depending on
    the error structure of the inputs.

    Fit three translations when only_translation=True, otherwise also fit three rotations. Return parameter
    estimates, standard errors and their covariance in the order tx, ty, tz, followed by rx, ry, rz when fitted.

    GLS approximates the input spatial covariance by default. Set gls_method="exact" for the full covariance.
    TLS uses height and gradient errors at each observation and assumes spatially independent observations.
    """

    # Test data
    # import logging
    # import numpy as np
    # print("Careful: TEST DATA UNCOMMENTED")
    # x = np.linspace(0, 50, 50)
    # y = np.linspace(0, 50, 50)
    # z = np.random.normal(size=50)
    # dh = np.random.normal(size=50)
    # gx = np.random.normal(size=50)
    # gy = np.random.normal(size=50)

    #
    # var_h_other = None
    # var_h_grid = np.ones(50)
    # corr_h_grid = None
    # var_h_other = np.ones(50)
    # var_h_grid = var_h_other
    # corr_h_other = None
    # corr_h_grid = corr_h_other
    # var_h_other = var_h_grid
    # corr_h_other = corr_h_grid
    # var_h_other = np.abs(np.random.normal(size=50))

    # print(np.min(var_h_grid), np.max(var_h_grid))
    # def corr_h_other(d):
    #     return np.exp(-(d/10)**2)
    # var_gx = np.abs(np.random.normal(size=50))
    # var_gy = np.abs(np.random.normal(size=50))

    component_coordinates = None
    gradient_variances = None

    # Evaluate the lightweight models on the co-sampled predictors
    if error_structure is not None:
        sampled_components = []
        component_coordinates = []
        magnitudes = []
        grid_components: list[tuple[gu.ErrorComponent, NDArrayf]] = []
        for source_index, (model, predictor) in enumerate(zip(error_structure, error_predictors)):
            values = []
            if model is not None:
                _, component_data = _prepare_source_errors(model, len(x), np.column_stack((x, y)), predictor)
                if source_index == 1:
                    grid_components.extend(component_data)
                for component, magnitude in component_data:
                    correlation = None if component.correlation is None else (component.predict_correlation, 0.0)
                    values.append((magnitude, correlation))
                    locations = np.column_stack((x, y))
                    dimensions = None if component.correlation is None else component.correlation.active_dims
                    if dimensions is not None:
                        locations[:, [axis for axis in range(2) if axis not in dimensions]] = 0
                    component_coordinates.append(locations)
            sampled_components.append(values)
            magnitudes.append(np.sqrt(sum(sigma**2 for sigma, _ in values)) if values else None)
        sig_h_other, sig_h_grid = magnitudes
        components = sampled_components[0] + sampled_components[1]

        # Derive each gradient variance from the components that vary along that axis
        spacing = pixel_size if isinstance(pixel_size, tuple) else (pixel_size, pixel_size)
        if grid_components:
            gradient_variances = (np.zeros(len(x)), np.zeros(len(x)))
            for component, magnitude in grid_components:
                dimensions = None if component.correlation is None else component.correlation.active_dims
                for axis, distance in enumerate(spacing):
                    lag = 2 * distance if dimensions is None or axis in dimensions else 0
                    gradient_correlation = 0 if component.correlation is None else component.predict_correlation(lag)
                    gradient_variances[axis][:] += magnitude**2 * (1 - gradient_correlation) / (2 * distance**2)

        # Weight each grid component's gradient correlation by its sampled variance
        corr_h_other = None
        corr_h_grid = None
        if sampled_components[1]:

            def correlation_spacing(distance: Any) -> NDArrayf:
                """Combine the grid components' correlations at the gradient spacing."""

                assert sig_h_grid is not None
                variance = sig_h_grid**2
                numerator = sum(
                    sigma**2 * (0 if corr is None else corr[0](distance)) for sigma, corr in sampled_components[1]
                )
                return np.divide(numerator, variance, out=np.zeros_like(variance), where=variance > 0)

            corr_h_grid = (correlation_spacing, 0.0)

    # Linear regression Y = β X
    # Independent variable
    if only_translation:
        X = np.stack([-gx, -gy])
    else:
        X = np.stack([-gx, -gy, y + gy * z, -x - gx * z, gx * y - gy * x])
    # Dependent variable
    Y = dh

    # 1/ GENERALIZED LEAST SQUARES: Only error in dependent variable Y, no errors in the independent variable X
    # In our case, if only the secondary (not necessarily gridded) elevation has significant errors
    if force_opti == "gls" or (force_opti is None and sig_h_grid is None):
        if force_opti == "gls":
            logging.info("Forcing method optimization method 'gls' for LZD.")
        logging.info("No error passed for gridded elevation, using GLS for LZD error propagation.")

        # Add the vertical translation as an intercept before the gradient and optional rotation columns
        X2 = np.column_stack((np.ones_like(dh), X.T))

        # Known error covariance matrix accounting for autocorrelation and heteroscedasticity
        # pdists = squareform(pdist(np.stack([x, y]).T))
        #
        # logging.info(f"Max distance: {np.max(pdists)}")
        #
        # if corr_h_other is not None:
        #
        #     corr_func = corr_h_other[0]
        #     logging.info("Using correlation function to estimate square covariance matrix.")
        #     logging.info(f"Mean correlation: {np.mean(corr_func(pdists))}")
        #
        #     covar = corr_func(pdists) * np.outer(np.sqrt(var_h_other), np.sqrt(var_h_other))
        #     covar += 10e-6 * np.mean(var_h_other) * np.eye(len(x))
        #
        #     # def clip_eigenvalues(Sigma, min_eig_frac=1e-6):
        #     #     Sigma = (Sigma + Sigma.T) / 2
        #     #     eigvals, eigvecs = np.linalg.eigh(Sigma)
        #     #     floor = max(eigvals.max() * min_eig_frac, 1e-12)
        #     #     eigvals_clipped = np.clip(eigvals, floor, None)
        #     #     return eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        #     # covar = clip_eigenvalues(covar)
        # else:
        #     logging.info("No correlation, using diagonal variance.")
        #     covar = 1 / var_h_other

        # print(f"Cholesky: {np.linalg.cholesky(covar)}\n")
        # print(f"Cond: {np.linalg.cond(covar)}")
        # Z = np.linalg.solve(covar, X)
        # print(np.linalg.cond(X.T @ Z))

        # K is a LazyTensor (from scale(coords)) instead of a dense matrix

        # Instantiate and fit the GLS model
        # gls_model = sm.GLS(Y, X2, sigma=covar)
        # gls_results = gls_model.fit()

        # Print the summary of the results
        # logging.info("GLS summary from statsmodels:")
        # gls_results.summary()

        # Extract results
        # beta = gls_results.params
        # sd_beta = gls_results.bse
        # cov_beta = gls_results.cov_params()
        #
        # logging.info(f"Statsmodel GLS beta: {beta}")
        # logging.info(f"Statsmodel GLS SE: {sd_beta}")

        # Independent elevation inputs contribute separate covariances to their differences
        sampled_errors = (sig_h_other, corr_h_other, sig_h_grid, corr_h_grid)
        beta, sd_beta, cov_beta = _fit_gls(
            x, y, X2, Y, sampled_errors, gls_method, gls_neighbors, gls_rank, components, component_coordinates
        )

        logging.info(f"GLS beta: {beta}")
        logging.info(f"GLS SE: {sd_beta}")

    # 2/ TOTAL LEAST SQUARES: Errors in both dependent variable Y and independent variable X
    # In our case, if the gridded elevation and its gradient have significant errors
    else:
        if force_opti == "tls":
            logging.info("Forcing method optimization method 'tls' for LZD.")

        logging.info("Error passed for gridded elevation, using TLS for LZD error propagation.")

        spacing_x = pixel_size[0] if isinstance(pixel_size, tuple) else pixel_size
        corr_grad_spacing = 0 if corr_h_grid is None else corr_h_grid[0](2 * spacing_x)
        logging.info(f"Mean correlation at gradient spacing: {np.mean(corr_grad_spacing):.2f}")

        # CAVEAT: This ODR implementation doesn't support autocorrelation of the variables,
        # only heteroscedasticity and inter-correlation between independent variables
        # Thankfully, both elevation errors and its gradient errors share the same correlation lengths,
        # so we can simply sample sparse points according to the correlation error
        # 1/ Covariance of dependent variable
        cov_Y, cov_XX = _lzd_tls_observation_covariance(
            (x, y, z, dh, gx, gy),
            (sig_h_other, corr_h_other, sig_h_grid, corr_h_grid),
            pixel_size,
            only_translation,
            gradient_variances,
        )
        beta, sd_beta, cov_beta = _fit_tls(X, Y, cov_Y, cov_XX)

    # logging.info(beta1)
    # logging.info(beta2)

    # Move the intercept (vertical translation) after the two horizontal translations in every output
    ind = np.array([1, 2, 0] if only_translation else [1, 2, 0, 3, 4, 5])
    beta = beta[ind]
    sd_beta = sd_beta[ind]
    cov_beta = cov_beta[np.ix_(ind, ind)]

    # Spatial TLS uses the model's covariance between sampled height and gradient errors
    if (
        error_structure is not None
        and tls_method == "spatial"
        and (force_opti == "tls" or (force_opti is None and sig_h_grid is not None))
    ):
        sampled_errors = (sig_h_other, corr_h_other, sig_h_grid, corr_h_grid)
        cov_beta = _lzd_tls_spatial_covariance(
            beta,
            (x, y, z, dh, gx, gy),
            sampled_errors,
            pixel_size,
            error_structure,
            error_predictors,
            gradient_variances,
        )
        sd_beta = np.sqrt(np.maximum(np.diag(cov_beta), 0))
    return beta, sd_beta, cov_beta


def _lzd_fit_linearized(
    x: NDArrayf,
    y: NDArrayf,
    z: NDArrayf,
    dh: NDArrayf,
    gradx: NDArrayf,
    grady: NDArrayf,
    params_fit_or_bin: InFitOrBinDict,
    only_translation: bool,
    pixel_size: float | tuple[float, float],
    errors: _SampledErrors | None = None,
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    error_structure: tuple[gu.ErrorStructure | None, gu.ErrorStructure | None] | None = None,
    error_predictors: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None] = (None, None),
    tls_method: Literal["spatial", "independent"] = "independent",
    error_output: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, NDArrayf | None]:
    """
    Optimization of fit function for Least Z-difference coregistration.

    _lzd_fit_gls_tls() fits the sampled observations and propagates their error structures.
    The result contains the transformation matrix and parameter standard errors.

    :param x: X coordinate as 1D array.
    :param y: Y coordinate as 1D array.
    :param z: Z coordinate as 1D array.
    :param dh: Elevation change with other elevation dataset at X/Y coordinates as 1D array.
    :param gradx: DEM gradient along X axis at X/Y coordinates as 1D array.
    :param grady: DEM gradient along Y axis at X/Y coordinates as 1D array.
    :param params_fit_or_bin: Dictionary of fitting and binning parameters.
    :param only_translation: Whether to coregister only a translation, otherwise both translation and rotation.
    :param: **kwargs: Keyword arguments passed to fit optimizer.

    :return: Optimized affine matrix.
    """

    # Trim if required
    if "trim_residuals" in params_fit_or_bin.keys() and params_fit_or_bin["trim_residuals"]:
        res = _lzd_fit_func((x, y, z, dh, gradx, grady), 0, 0, 0, 0, 0, 0)
        ind = index_trimmed(
            res,
            central_estimator=params_fit_or_bin["trim_central_statistic"],
            spread_estimator=params_fit_or_bin["trim_spread_statistic"],
            spread_coverage=params_fit_or_bin["trim_spread_coverage"],
            iterative=params_fit_or_bin["trim_iterative"],
        )
        logging.info(f"Trimmed {np.count_nonzero(ind)} residuals.")
        # Keep data not trimmed
        x = x[~ind]
        y = y[~ind]
        z = z[~ind]
        dh = dh[~ind]
        gradx = gradx[~ind]
        grady = grady[~ind]
        if errors is not None:
            sig_other = errors[0][~ind] if errors[0] is not None else None
            sig_grid = errors[2][~ind] if errors[2] is not None else None
            errors = (sig_other, errors[1], sig_grid, errors[3])

    # Inputs that are not parameters to optimize
    inputs = (x, y, z, dh, gradx, grady)

    # Refuse flat or planar samples before an arbitrary transform can be fitted
    design = _check_lzd_rank(x, y, z, gradx, grady, only_translation)

    # Define loss function
    loss_func = params_fit_or_bin["fit_loss_func"]

    # For translation + rotation
    if not only_translation:

        def fit_func(offsets: tuple[float, float, float, float, float, float]) -> NDArrayf:
            return _lzd_fit_func(
                inputs=inputs,
                t1=offsets[0],
                t2=offsets[1],
                t3=offsets[2],
                alpha1=offsets[3],
                alpha2=offsets[4],
                alpha3=offsets[5],
            )

        # Initial offset near zero
        init_offsets = np.zeros(6)

    # For only translation
    else:

        def fit_func(offsets: tuple[float, float, float, float, float, float]) -> NDArrayf:
            return _lzd_fit_func(
                inputs=inputs,
                t1=offsets[0],
                t2=offsets[1],
                t3=offsets[2],
                alpha1=0.0,
                alpha2=0.0,
                alpha3=0.0,
            )

        # Initial offset near zero
        init_offsets = np.zeros(3)

    # Run optimizer on function
    if force_opti == "ols" or (force_opti is None and errors is None and error_structure is None):
        if force_opti == "ols":
            logging.info("Forcing method optimization method 'ols' for LZD.")
        fit_minimizer = params_fit_or_bin["fit_minimizer"]
        if isinstance(fit_minimizer, str):
            beta, _ = _ols_fit(None, design, dh, None)
        else:
            results = fit_minimizer(fit_func, init_offsets, loss=loss_func, **kwargs)
            beta = results.x
        err_beta = None
    else:
        errors = (None, None, None, None) if errors is None else errors
        beta, err_beta, covariance = _lzd_fit_gls_tls(
            x=x,
            y=y,
            z=z,
            dh=dh,
            gx=gradx,
            gy=grady,
            pixel_size=pixel_size,
            sig_h_other=errors[0],
            corr_h_other=errors[1],
            sig_h_grid=errors[2],
            corr_h_grid=errors[3],
            force_opti=force_opti,
            only_translation=only_translation,
            gls_method=gls_method,
            gls_neighbors=gls_neighbors,
            gls_rank=gls_rank,
            error_structure=error_structure,
            error_predictors=error_predictors,
            tls_method=tls_method,
        )

        if error_output is not None:
            error_output["fit_pcov"] = covariance

    # Mypy: having beta as "None" is impossible, but not understood through overloading of _bin_or_and_fit_nd...
    assert beta is not None
    # Build matrix out of optimized parameters
    matrix = matrix_from_translations_rotations(*beta, use_degrees=False)  # type: ignore

    return matrix, err_beta


def _lzd_fit(
    matrix: NDArrayf,
    sub_rst: RasterBase,
    trans_pts_epc: NDArrayf,
    centroid: tuple[float, float, float],
    sub_gradx: RasterBase,
    sub_grady: RasterBase,
    params_fit_or_bin: Any,  # InFitOrBinDict
    only_translation: bool,
    sub_errors: _SampledErrors | None,
    pixel_size: float | tuple[float, float],
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    linearized: bool = True,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    error_structure: tuple[gu.ErrorStructure | None, gu.ErrorStructure | None] | None = None,
    error_predictors: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None] = (None, None),
    tls_method: Literal["spatial", "independent"] = "independent",
    error_output: dict[str, Any] | None = None,
    mp_config: MultiprocConfig | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, NDArrayf | None]:
    """
    Fit dispatcher for LZD iteration step.

    This function:
    1) Applies the current matrix to the point cloud.
    2) Builds the residual inputs required by the selected solver.
    3) Solves for a step transform matrix (and optionally parameter uncertainties for linearized GLS/TLS).

    :param matrix: Current affine transform matrix of the iteration.
    :param sub_rst: Reference raster sampled during optimization.
    :param sub_pts: Transformed elevation point cloud for this step.
    :param centroid: Centroid used as rotation center for _apply_matrix_pts_mat.
    :param sub_gradx: Raster of the gradient along X.
    :param sub_grady: Raster of the gradient along Y.
    :param params_fit_or_bin: Fit configuration dictionary.
    :param only_translation: Whether to solve only for translation.
    :param sub_errors: Error inputs (used only for linearized GLS/TLS).
    :param pixel_size: Pixel size in meters.
    :param force_opti: Force optimization method in linearized solver ("ols", "gls", "tls").
    :param linearized: Whether solver is "linearized" (R&T 1988 small-rotation) or not (exact vertical residual).
    :param kwargs: Extra keyword arguments forwarded to the fit minimizer.
    :param mp_config: Worker settings for interpolating the raster values.

    :return: (step_matrix, err_beta) where err_beta is only returned for the linearized GLS/TLS path.
    """

    # Nonlinear solve: optimize dh residuals directly
    if not linearized:
        if sub_errors is not None or force_opti is not None:
            # Nonlinear path currently ignores GLS/TLS error propagation
            logging.info("Nonlinear LZD does not support error propagation; using residual+loss only.")

        # Check the same terrain geometry as the linearized solve before nonlinear optimization
        x, y, z = trans_pts_epc
        gradx = np.asarray(sub_gradx.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config))
        grady = np.asarray(sub_grady.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config))
        sampled_elevations = np.asarray(
            sub_rst.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config)
        )
        valid = np.isfinite(gradx) & np.isfinite(grady) & np.isfinite(sampled_elevations) & np.isfinite(z)
        if params_fit_or_bin.get("trim_residuals", False):
            # Select finite residuals before trimming the current point sample
            residuals = sampled_elevations[valid] - z[valid]
            trimmed = index_trimmed(
                residuals,
                central_estimator=params_fit_or_bin["trim_central_statistic"],
                spread_estimator=params_fit_or_bin["trim_spread_statistic"],
                spread_coverage=params_fit_or_bin["trim_spread_coverage"],
                iterative=params_fit_or_bin["trim_iterative"],
            )
            valid[np.flatnonzero(valid)[trimmed]] = False
        _check_lzd_rank(
            x[valid] - centroid[0],
            y[valid] - centroid[1],
            z[valid] - centroid[2],
            gradx[valid],
            grady[valid],
            only_translation,
        )
        step_matrix = _lzd_fit_nonlinear(
            sub_rst=sub_rst,
            pts_epc=trans_pts_epc[:, valid],
            centroid=centroid,
            params_fit_or_bin=params_fit_or_bin,
            only_translation=only_translation,
            mp_config=mp_config,
            **kwargs,
        )
        err_beta = None
        return step_matrix, err_beta

    # Linearized solve: follow Rosenholm & Torlegård (1988)
    else:
        x = trans_pts_epc[0, :].copy()
        y = trans_pts_epc[1, :].copy()
        z = trans_pts_epc[2, :].copy()

        # Evaluate dh and gradients at transformed coordinates
        dh = np.asarray(sub_rst.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config)) - z
        gradx = np.asarray(sub_gradx.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config))
        grady = np.asarray(sub_grady.interp_at_points((x, y), method="linear", as_array=True, mp_config=mp_config))

        errors = sub_errors

        # Remove centroid before fit for better numerical conditioning
        x -= centroid[0]
        y -= centroid[1]
        z -= centroid[2]

        # Remove invalid values sampled by interpolators
        valids = np.logical_and.reduce((np.isfinite(dh), np.isfinite(z), np.isfinite(gradx), np.isfinite(grady)))
        if errors is not None:
            if errors[0] is not None:
                valids = np.logical_and(valids, np.isfinite(errors[0]))
            if errors[2] is not None:
                valids = np.logical_and(valids, np.isfinite(errors[2]))

        if np.count_nonzero(valids) == 0:
            raise ValueError(
                "The subsample contains no more valid values. This can happen if the affine transformation to "
                "correct is larger than the data extent, or if the algorithm diverged. To ensure all possible points "
                "can be used at any iteration step, use subsample=1."
            )

        # Apply validity mask to all variables potentially loaded
        x = x[valids]
        y = y[valids]
        z = z[valids]
        dh = np.asarray(dh)[valids]
        gradx = np.asarray(gradx)[valids]
        grady = np.asarray(grady)[valids]

        if errors is not None:
            err_other, corr_other, err_grid, corr_grid = errors
            err_other = err_other[valids] if err_other is not None else None
            err_grid = err_grid[valids] if err_grid is not None else None
            errors = (err_other, corr_other, err_grid, corr_grid)
        sampled_predictors = tuple(
            {name: np.asarray(value)[valids] if np.ndim(value) else value for name, value in (predictors or {}).items()}
            for predictors in error_predictors
        )

        step_matrix, err_beta = _lzd_fit_linearized(
            x=x,
            y=y,
            z=z,
            dh=dh,
            gradx=gradx,
            grady=grady,
            params_fit_or_bin=params_fit_or_bin,
            only_translation=only_translation,
            errors=errors,
            pixel_size=pixel_size,
            force_opti=force_opti,
            gls_method=gls_method,
            gls_neighbors=gls_neighbors,
            gls_rank=gls_rank,
            error_structure=error_structure,
            error_predictors=(sampled_predictors[0], sampled_predictors[1]),
            tls_method=tls_method,
            error_output=error_output,
            **kwargs,
        )
        return step_matrix, err_beta


def _lzd_iteration_step(
    matrix: NDArrayf,
    sub_rst: RasterBase,
    sub_pts: NDArrayf,
    sub_coords: tuple[NDArrayf, NDArrayf],
    centroid: tuple[float, float, float],
    sub_gradx: RasterBase,
    sub_grady: RasterBase,
    params_fit_or_bin: InFitOrBinDict,
    only_translation: bool,
    linearized: bool,
    sub_errors: _SampledErrors | None,
    pixel_size: float | tuple[float, float],
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    fit_kwargs: dict[str, Any] | None = None,
    mp_config: MultiprocConfig | None = None,
) -> tuple[NDArrayf, dict[str, float], NDArrayf | None]:
    """
    Iteration step of Least Z-difference coregistration from Rosenholm and Torlegård (1988).

    The function uses the DEM input and its gradient rasters, computed only once outside iteration
    loops, to optimize computing time.

    Returns optimized affine matrix and statistics (mostly offsets) to compare to tolerances for this iteration step.

    :param matrix: Affine transform matrix.
    :param sub_rst: DEM raster sampled during each iteration.
    :param sub_pts: Subsampled elevation for other elevation data (DEM or point) as 1D array.
    :param sub_coords: Subsampled X/Y coordinates arrays for point or second DEM input as 1D arrays.
    :param centroid: Centroid removed from point or second DEM input (to facilitate numerical convergence).
    :param sub_gradx: Raster of the DEM gradient along X.
    :param sub_grady: Raster of the DEM gradient along Y.
    :param params_fit_or_bin: Dictionary of fitting and binning parameters.
    :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
        rotation as default.
    :param sub_errors: Input errors.
    :param pixel_size: Pixel size in meters.
    :param fit_kwargs: Additional arguments for the fit minimizer.
    :param mp_config: Worker settings for interpolating the raster values.

    :return Affine matrix, Iteration statistics to compare to tolerances, Error outputs.
    """

    # Apply transform matrix from previous steps
    pts_epc = np.vstack((sub_coords[0], sub_coords[1], sub_pts))
    trans_pts_epc = _apply_matrix_pts_mat(pts_epc, matrix=matrix, centroid=centroid)

    # Apply step fit
    step_matrix, err_beta = _lzd_fit(
        matrix=matrix,
        sub_rst=sub_rst,
        trans_pts_epc=trans_pts_epc,
        centroid=centroid,
        sub_gradx=sub_gradx,
        sub_grady=sub_grady,
        params_fit_or_bin=params_fit_or_bin,
        only_translation=only_translation,
        sub_errors=sub_errors,
        pixel_size=pixel_size,
        force_opti=force_opti,
        linearized=linearized,
        mp_config=mp_config,
        **(fit_kwargs or {}),
    )

    # Increment transformation matrix by step
    new_matrix = step_matrix @ matrix

    # Compute statistics to know if they reached tolerance
    # (offsets in translation/rotation, but can also be other statistics)
    translations = step_matrix[:3, 3]
    offset_translation = np.sqrt(np.sum(translations**2))
    rotations = step_matrix[:3, :3]
    offset_rotation = np.rad2deg(np.arccos(np.clip((np.trace(rotations) - 1) / 2, -1, 1)))

    step_statistics = {"translation": offset_translation, "rotation": offset_rotation}

    return new_matrix, step_statistics, err_beta


def lzd(
    ref_elev: RasterBase | PointCloudBase,
    tba_elev: RasterBase | PointCloudBase,
    inlier_mask: Any,
    max_iterations: int,
    tolerance_translation: float | None,
    tolerance_rotation: float | None,
    params_random: InRandomDict,
    params_fit_or_bin: InFitOrBinDict,
    only_translation: bool,
    linearized: bool = True,
    sig_ref: NDArrayf | gpd.GeoDataFrame | None = None,
    sig_tba: NDArrayf | gpd.GeoDataFrame | None = None,
    corr_ref: _CorrelationModel | None = None,
    corr_tba: _CorrelationModel | None = None,
    force_opti: Literal["ols", "gls", "tls"] | None = None,
    gls_method: Literal["approximate", "exact", "inducing"] = "approximate",
    gls_neighbors: int | None = None,
    gls_rank: int | None = None,
    error_structure: gu.ErrorStructure | Mapping[str, gu.ErrorStructure] | None = None,
    error_predictors: Mapping[str, Mapping[str, Any]] | None = None,
    tls_method: Literal["spatial", "independent"] | None = None,
    error_output: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[NDArrayf, tuple[float, float, float], int, OutIterativeDict, NDArrayf | None]:
    """
    Least Z-differences coregistration.
    See Rosenholm and Torlegård (1988),
    https://www.asprs.org/wp-content/uploads/pers/1988journal/oct/1988_oct_1385-1389.pdf.

    This function subsamples input data, then runs LZD iteration steps to optimize its fit function until
    convergence or a maximum of iterations is reached.

    The function assumes we have two DEMs, or a DEM and an elevation point cloud, in the same CRS.
    """

    mp_config = kwargs.pop("mp_config", None)
    temporary_files = kwargs.pop("temporary_files", None)
    ref_elev, tba_elev = _prepare_affine_inputs(ref_elev, tba_elev, mp_config, temporary_files)

    models, predictors = _coreg_error_inputs(error_structure, error_predictors)
    legacy_errors = any(value is not None for value in (sig_ref, sig_tba, corr_ref, corr_tba))
    tls_method = _check_gls_tls_options(
        models, legacy_errors, force_opti, gls_method, gls_neighbors, gls_rank, tls_method
    )
    if models:
        if (
            not linearized
            or dict(params_fit_or_bin).get("fit_loss_func") != "linear"
            or params_fit_or_bin.get("trim_residuals", False)
        ):
            raise NotImplementedError("LZD error models require a linearized fit with linear loss and no trimming.")
        if any(
            elevation.transform.b != 0 or elevation.transform.d != 0
            for elevation in (ref_elev, tba_elev)
            if _is_raster(elevation)
        ):
            raise NotImplementedError("Analytical LZD requires north-up raster grids.")

    logging.info("Running LZD coregistration")

    # Estimate centroid to use
    centroid = _get_centroid_scale(ref_elev=ref_elev if _is_raster(ref_elev) else tba_elev, mp_config=mp_config)[0]

    pixel_size = (ref_elev if _is_raster(ref_elev) else tba_elev).res
    continuous_grid = "reference" if _is_raster(ref_elev) else "to-be-aligned"
    logging.info(f"Using {continuous_grid} as continuous grid for deriving gradients.")

    # Check that DEM CRS is projected, otherwise slope is not correctly calculated
    if not ref_elev.crs.is_projected:
        raise NotImplementedError(
            f"LZD coregistration only works with a projected CRS, current CRS is {ref_elev.crs}. Reproject "
            f"your DEMs with DEM.reproject() in a local projected CRS such as UTM, that you can find "
            f"using DEM.get_metric_crs()."
        )

    # First, derive auxiliary variables of Nuth and Kääb (slope tangent, and aspect) for any point-raster input
    grid_dem = ref_elev if _is_raster(ref_elev) else tba_elev
    gradients = _dem_geometry(grid_dem, False, mp_config, temporary_files)
    gradx, grady = gradients["gradient_x"], gradients["gradient_y"]

    # Bind every auxiliary to the elevation input whose observations it describes
    grid_name = "ref" if _is_raster(ref_elev) else "tba"
    other_name = "tba" if grid_name == "ref" else "ref"
    auxiliaries: dict[str, Any] = {"gradient_x": gradx, "gradient_y": grady}
    owners = dict.fromkeys(auxiliaries, grid_name)
    for name, values in (("ref", sig_ref), ("tba", sig_tba)):
        if values is not None:
            auxiliaries[f"sigma_{name}"] = values
            owners[f"sigma_{name}"] = name
    for side, values in predictors.items():
        for name, values_at_source in values.items():
            if _is_raster(values_at_source) or _is_pointcloud(values_at_source) or np.ndim(values_at_source):
                auxiliaries[f"error_{side}_{name}"] = values_at_source
                owners[f"error_{side}_{name}"] = side

    # Then, perform preprocessing: subsampling and interpolation of inputs and auxiliary vars at same points
    sub_ref, sub_tba, sub_aux = _sample_coreg_inputs(
        mp_config=mp_config,
        subsample=params_random["subsample"],
        random_state=params_random["random_state"],
        ref_elev=ref_elev,
        tba_elev=tba_elev,
        inlier_mask=inlier_mask,
        sampling_strategy="same_xy",  # This sampling needs to be enforced for LZD
        aux_vars=auxiliaries,
        aux_tied_to=owners,
    )
    # Simplify output given that the X/Y coordinates are the same
    sub_coords = (sub_ref[0, :], sub_ref[1, :])
    sub_ref = sub_ref[2, :]
    sub_tba = sub_tba[2, :]

    # Define inputs of methods, depending on if they are point or raster data
    if _is_raster(ref_elev):
        ref = "rst"
        sub_pts = sub_tba
        sub_rst = _prepare_interpolation_raster(ref_elev)
    else:
        ref = "pts"
        sub_pts = sub_ref
        sub_rst = _prepare_interpolation_raster(tba_elev)
    # We use rasters of gradx and grady in any case
    sub_gradx, sub_grady = gradx, grady

    # Read error predictors and magnitudes from the same valid observation sample
    assert sub_aux is not None
    sampled_predictors = {}
    for side, values in predictors.items():
        sampled_predictors[side] = {name: sub_aux.get(f"error_{side}_{name}", value) for name, value in values.items()}
    sub_errors = None
    if any(value is not None for value in (sig_ref, sig_tba, corr_ref, corr_tba)):
        correlations = {"ref": corr_ref, "tba": corr_tba}
        sub_errors = (
            sub_aux.get(f"sigma_{other_name}"),
            correlations[other_name],
            sub_aux.get(f"sigma_{grid_name}"),
            correlations[grid_name],
        )
    fit_models = (models.get(other_name), models.get(grid_name)) if models else None
    fit_predictors = (sampled_predictors.get(other_name, {}), sampled_predictors.get(grid_name, {}))

    logging.info("Iteratively estimating rigid transformation:")
    # Iterate through method until tolerance or max number of iterations is reached
    init_matrix = np.eye(4)  # Initial matrix is the identity transform
    constant_inputs = (
        sub_rst,
        sub_pts,
        sub_coords,
        centroid,
        sub_gradx,
        sub_grady,
        params_fit_or_bin,
        only_translation,
        linearized,
        sub_errors,
        pixel_size,
        force_opti,
        dict(
            kwargs,
            gls_method=gls_method,
            gls_neighbors=gls_neighbors,
            gls_rank=gls_rank,
            error_structure=fit_models,
            error_predictors=fit_predictors,
            tls_method=tls_method,
            error_output=error_output,
        ),
        mp_config,
    )
    final_matrix, _, output_iterative, err_beta = _iterate_method(
        method=_lzd_iteration_step,
        iterating_input=init_matrix,
        constant_inputs=constant_inputs,
        tolerances={"translation": tolerance_translation, "rotation": tolerance_rotation},
        max_iterations=max_iterations,
    )

    # Save the covariance in the original input order
    if error_output is not None and "fit_pcov" in error_output:
        if not output_iterative["converged"]:
            raise ValueError("Analytical LZD requires a converged fit.")
        count = len(error_output["fit_pcov"])
        covariance = _transform_parameter_covariance(
            final_matrix, error_output["fit_pcov"], local_increments=True, invert_output=ref == "pts"
        )[:count, :count]
        error_output["fit_pcov"] = covariance
        err_beta = np.sqrt(np.maximum(np.diag(covariance), 0))

    # Invert matrix if reference was the point data
    if ref == "pts":
        final_matrix = invert_matrix(final_matrix)

    subsample_final = len(sub_pts)

    return final_matrix, centroid, subsample_final, output_iterative, err_beta


##################################
# Affine coregistration subclasses
##################################

AffineCoregType = TypeVar("AffineCoregType", bound="AffineCoreg")


class AffineCoreg(Coreg):
    """
    Generic affine coregistration class.

    Builds additional common affine methods on top of the generic Coreg class.
    Made to be subclassed.
    """

    _fit_called: bool = False  # Flag to check if the .fit() method has been called.
    _is_affine: bool | None = None
    _is_translation: bool | None = None

    def __init__(
        self,
        subsample: float | int = 1.0,
        matrix: NDArrayf | None = None,
        meta: dict[str, Any] | None = None,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
    ) -> None:
        """Instantiate a generic AffineCoreg method."""

        if meta is None:
            meta = {}
        # Define subsample size
        meta.update({"subsample": subsample})

        # Define initial shift and test its consistency
        if initial_shift is not None:
            if not (
                isinstance(initial_shift, tuple)
                and (len(initial_shift) == 2 or len(initial_shift) == 3)
                and all(isinstance(val, (float, int)) for val in initial_shift)
            ):
                raise TypeError("Argument `initial_shift` must be a tuple of exactly two or three numerical values.")

            if len(initial_shift) == 2:
                initial_shift += (0,)
            elif initial_shift[2] != 0:  # initial z shift is not taken into account
                initial_shift = (*initial_shift[:2], 0)
                warnings.warn(
                    "Initial shift in altitude is currently work in progress.",
                    category=UserWarning,
                )
            meta.update({"initial_shift": initial_shift})
        super().__init__(meta=meta)

        if matrix is not None:
            valid_matrix = _make_matrix_valid(matrix)
            self._meta["outputs"]["affine"] = {"matrix": valid_matrix}

        self._is_affine = True

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError("This method is meant to be subclassed.")

    def _fit_rst_rst(
        self,
        ref_elev: RasterBase,
        tba_elev: RasterBase,
        inlier_mask: Any,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # We re-direct to a common _fit_any_rst_pts for that subclass
        # The subclass will raise an error if a certain input type is not supported
        # Affine registration need the original raster data without reprojection as overlap is not required
        self._fit_any_rst_pts(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            weights=weights,
            bias_vars=bias_vars,
            **kwargs,
        )

    def _fit_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # We re-direct to a common _fit_any_rst_pts for that subclass
        # The subclass will raise an error if a certain input type is not supported
        # Affine registration need the original raster data without reprojection as overlap is not required
        self._fit_any_rst_pts(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            weights=weights,
            bias_vars=bias_vars,
            **kwargs,
        )

    def _fit_pts_pts(
        self,
        ref_elev: PointCloudBase,
        tba_elev: PointCloudBase,
        inlier_mask: Any,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # We re-direct to a common _fit_any_rst_pts for that subclass
        # The subclass will raise an error if a certain input type is not supported
        # Affine registration need the original raster data without reprojection as overlap is not required
        self._fit_any_rst_pts(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            weights=weights,
            bias_vars=bias_vars,
            **kwargs,
        )

    def _apply(
        self,
        elev: RasterBase | PointCloudBase,
        resample: bool = True,
        resampling: str | rio.warp.Resampling | Interpolator | Reducer = "bilinear",
        **kwargs: Any,
    ) -> tuple[RasterLike | PointCloudLike, affine.Affine | None]:
        """Apply the fitted affine matrix to a raster or point cloud."""

        # Check options shared by affine rasters and point clouds
        if kwargs.get("bias_vars") is not None:
            warnings.warn("This coregistration method is affine, ignoring `bias_vars` passed to apply().")
        if _is_raster(elev) and not self.is_translation and not resample:
            raise NotImplementedError(
                f"Option `resample=False` not supported by {self.__class__},"
                " only available for translation coregistrations such as NuthKaab."
            )

        # Normalize Rasterio resampling names before calling apply_matrix()
        interpolation = resampling.name if isinstance(resampling, rio.warp.Resampling) else resampling
        interpolation = "linear" if interpolation == "bilinear" else interpolation
        apply_options: dict[str, Any] = dict(
            centroid=self.centroid(),
            mp_config=kwargs.get("mp_config"),
            resample=resample,
            resampling=interpolation,
            out_transform=kwargs.get("out_transform"),
            out_shape=kwargs.get("out_shape"),
            force_regrid_method=kwargs.get("force_regrid_method"),
            gridding_options=kwargs.get("gridding_options"),
        )

        result = apply_matrix(elev, self.to_matrix(), **apply_options)
        return result, kwargs.get("transform")

    def to_matrix(self) -> NDArrayf:
        """Convert the transform to a 4x4 transformation matrix."""
        return self._to_matrix_func()

    def to_translations(self) -> tuple[float, float, float]:
        """
        Extract X/Y/Z translations from the affine transformation matrix.

        :return: Easting, northing and vertical translations (in georeferenced unit).
        """

        matrix = self.to_matrix()
        shift_x, shift_y, shift_z = translations_rotations_from_matrix(matrix)[:3]

        return shift_x, shift_y, shift_z

    def to_rotations(self, return_degrees: bool = True) -> tuple[float, float, float]:
        """
        Extract X/Y/Z euler rotations (extrinsic convention) from the affine transformation matrix.

        Warning: This function only works for a rigid transformation (rotation and translation).

        :param return_degrees: Whether to return degrees, otherwise radians.

        :return: Extrinsic Euler rotations along easting, northing and vertical directions (degrees).
        """

        matrix = self.to_matrix()
        alpha1, alpha2, alpha3 = translations_rotations_from_matrix(matrix, return_degrees=return_degrees)[3:]

        return alpha1, alpha2, alpha3

    def centroid(self) -> tuple[float, float, float] | None:
        """Get the centroid of the coregistration, if defined."""
        meta_centroid = self._meta["outputs"]["affine"].get("centroid")

        if meta_centroid is None:
            return None

        # Unpack the centroid in case it is in an unexpected format (an array, list or something else).
        return meta_centroid[0], meta_centroid[1], meta_centroid[2]

    @classmethod
    def from_matrix(cls, matrix: NDArrayf) -> AffineCoreg:
        """
        Instantiate a generic Coreg class from a transformation matrix.

        :param matrix: A 4x4 transformation matrix. Shape must be (4,4).

        :raises ValueError: If the matrix is incorrectly formatted.

        :returns: The instantiated generic Coreg class.
        """
        if np.any(~np.isfinite(matrix)):
            raise ValueError(f"Matrix has non-finite values:\n{matrix}")

        valid_matrix = _make_matrix_valid(matrix)

        return cls(matrix=valid_matrix)

    @classmethod
    def from_translations(cls, x_off: float = 0.0, y_off: float = 0.0, z_off: float = 0.0) -> AffineCoreg:
        """
        Instantiate a generic Coreg class from a X/Y/Z translation.

        :param x_off: The offset to apply in the X (west-east) direction.
        :param y_off: The offset to apply in the Y (south-north) direction.
        :param z_off: The offset to apply in the Z (vertical) direction.

        :raises ValueError: If the given translation contained invalid values.

        :returns: An instantiated generic Coreg class.
        """
        matrix = matrix_from_translations_rotations(t1=x_off, t2=y_off, t3=z_off, alpha1=0.0, alpha2=0.0, alpha3=0.0)

        return cls.from_matrix(matrix)

    @classmethod
    def from_rotations(
        cls, x_rot: float = 0.0, y_rot: float = 0.0, z_rot: float = 0.0, use_degrees: bool = True
    ) -> AffineCoreg:
        """
        Instantiate a generic Coreg class from a X/Y/Z rotation.

        :param x_rot: The rotation to apply around the X (west-east) direction.
        :param y_rot: The rotation to apply around the Y (south-north) direction.
        :param z_rot: The rotation to apply around the Z (vertical) direction.
        :param use_degrees: Whether to use degrees for input angles, otherwise radians.

        :raises ValueError: If the given rotation contained invalid values.

        :returns: An instantiated generic Coreg class.
        """

        matrix = matrix_from_translations_rotations(
            t1=0.0, t2=0.0, t3=0.0, alpha1=x_rot, alpha2=y_rot, alpha3=z_rot, use_degrees=use_degrees
        )

        return cls.from_matrix(matrix)

    def _to_matrix_func(self) -> NDArrayf:
        # FOR DEVELOPERS: This function needs to be implemented if the `self._meta['matrix']` keyword is not None.

        # Try to see if a matrix exists.
        meta_matrix = self._meta["outputs"]["affine"].get("matrix")
        if meta_matrix is not None:
            assert meta_matrix.shape == (4, 4), f"Invalid _meta matrix shape. Expected: (4, 4), got {meta_matrix.shape}"
            return meta_matrix

        raise NotImplementedError("This should be implemented by subclassing")


class VerticalShift(AffineCoreg):
    """
    Vertical translation alignment.

    Estimates the mean vertical offset between two elevation datasets based on a reductor function (median, mean, or
    any custom reductor function).

    The estimated vertical shift is stored in the `self.meta["outputs"]["affine"]` key "shift_z" (in unit of the
    elevation dataset inputs, typically meters).
    """

    def __init__(
        self,
        vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]] = np.median,
        subsample: float | int = 1.0,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
    ) -> None:  # pylint:
        # disable=super-init-not-called
        """
        Instantiate a vertical shift alignment object.

        :param vshift_reduc_func: Reductor function to estimate the central tendency of the vertical shift.
            Defaults to the median.
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """
        self._meta: CoregDict = {}  # All __init__ functions should instantiate an empty dict.

        super().__init__(
            meta={"vshift_reduc_func": vshift_reduc_func}, subsample=subsample, initial_shift=initial_shift
        )

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:
        """Estimate the vertical shift using the vshift_func."""

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]

        vshift, subsample_final = vertical_shift(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            params_random=params_random,
            vshift_reduc_func=self._meta["inputs"]["affine"]["vshift_reduc_func"],
            weights=weights,
            **kwargs,
        )

        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}
        self._meta["outputs"]["affine"] = {"shift_z": vshift}

    def _to_matrix_func(self) -> NDArrayf:
        """Convert the vertical shift to a transform matrix."""
        empty_matrix = np.diag(np.ones(4, dtype=float))

        empty_matrix[2, 3] = self._meta["outputs"]["affine"]["shift_z"]

        return empty_matrix


class ICP(AffineCoreg):
    """
    Iterative closest point registration.

    Estimates a rigid transform (rotation + translation) between two elevation datasets.

    The ICP method can be:

     - Point-to-point of Besl and McKay (1992), https://doi.org/10.1117/12.57955, where the loss function is computed
       on the 3D distances of closest points (original method),
     - Point-to-plane of Chen and Medioni (1992), https://doi.org/10.1016/0262-8856(92)90066-C where the loss function
       is computed on the 3D distances of closest points projected on the plane normals (generally faster and more
       accurate, particularly for point clouds representing contiguous surfaces).


    Other ICP options are:

    - Linearized approximation of the point-to-plane least-square optimization of Low (2004),
      https://www.cs.unc.edu/techreports/04-004.pdf (faster, only for rotations below 30° degrees),
    - Picky ICP of Zinsser et al. (2003), https://doi.org/10.1109/ICIP.2003.1246775, where closest point pairs matched
      to the same point in the reference point cloud are removed, keeping only the pair with the minimum distance
      (useful for datasets with different extents that won't exactly overlap).

    The estimated transform is stored in the `self.meta["outputs"]["affine"]` key "matrix", with rotation centered
    on the coordinates in the key "centroid". The translation parameters are also stored individually in the
    keys "shift_x", "shift_y" and "shift_z" (in georeferenced units for horizontal shifts, and unit of the
    elevation dataset inputs for the vertical shift).
    """

    def __init__(
        self,
        method: Literal["point-to-point", "point-to-plane"] = "point-to-plane",
        picky: bool = True,
        linearized: bool = True,
        only_translation: bool = False,
        anisotropic: Literal["xy_vs_z", "per_axis"] | None = "xy_vs_z",
        fit_minimizer: Callable[..., Any] | Literal["ols"] | None = None,
        fit_loss_func: Callable[[NDArrayf], np.floating[Any]] | str = "linear",
        max_iterations: int = 20,
        tolerance_translation: float | None = 0.01,
        tolerance_rotation: float | None = 0.001,
        sampling_strategy: Literal["independent", "same_xy", "nearest_xy"] = "nearest_xy",
        standardize: bool = True,
        subsample: float | int = 5e5,
        trim_residuals: bool = False,
        trim_central_statistic: Callable[[NDArrayf], np.floating[Any]] = np.nanmedian,
        trim_spread_statistic: Callable[[NDArrayf], np.floating[Any]] = nmad,
        trim_spread_coverage: float = 3,
        trim_iterative: bool = False,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
        *,
        iterative_sampling: bool = False,
    ) -> None:
        """
        Instantiate an ICP coregistration object.

        :param method: Method of iterative closest point registration, either "point-to-point" of Besl and McKay (1992)
            that minimizes 3D distances, or "point-to-plane" of Chen and Medioni (1992) that minimizes 3D distances
            projected on normals.
        :param picky: Whether to use the duplicate removal for pairs of closest points of Zinsser et al. (2003).
        :param linearized: Whether to use linearized rotation approximation of Low (2004) (only available for
            "point-to-plane").
        :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
            rotation as default.
        :param fit_minimizer: Minimizer for the coregistration function. If None, use direct OLS for linearized
            point-to-plane fits with a linear loss, and scipy.optimize.least_squares otherwise. Pass "ols" to select
            the direct solve explicitly, or a callable to use a different minimizer.
        :param fit_loss_func: Loss function for the minimization of residuals.
        :param max_iterations: Maximum allowed iterations before stopping.
        :param tolerance_translation: Magnitude of iteration translation (in georeferenced unit) at which to stop the
            iterations (once other tolerances are also reached, if any).
        :param tolerance_rotation: Magnitude of iteration rotation (in degrees) at which to stop the iterations (once
            other tolerances are also reached, if any)
        :param sampling_strategy: "nearest_xy" (default) samples target X/Y coordinates and selects the nearest
            original observations in the other input. A point cloud defines the target for a raster and point cloud
            pair, otherwise the reference defines it. "same_xy" interpolates rasters at common X/Y coordinates and
            requires at least one raster. "independent" samples each input separately.
        :param iterative_sampling: Whether to update the moving input and select the point samples again after each
            optimization step. Defaults to False, which uses a fixed sample throughout fitting. The same random state
            is used for each sample, and max_iterations counts the total optimization steps in either case.
        :param standardize: Whether to standardize input point clouds to the unit sphere for numerical convergence
            (tolerance is also standardized by the same factor).
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """

        if tolerance_rotation is None and tolerance_translation is None:
            raise ValueError("At least one tolerance must be defined.")

        fit_minimizer = _resolve_fit_minimizer(
            fit_minimizer, fit_loss_func, linearized=linearized and method == "point-to-plane"
        )

        meta: dict[str, Any] = {
            "icp_method": method,
            "icp_picky": picky,
            "linearized": linearized,
            "fit_minimizer": fit_minimizer,
            "fit_loss_func": fit_loss_func,
            "max_iterations": max_iterations,
            "tolerance_translation": tolerance_translation,
            "tolerance_rotation": tolerance_rotation,
            "only_translation": only_translation,
            "sampling_strategy": sampling_strategy,
            "iterative_sampling": iterative_sampling,
            "standardize": standardize,
            "anisotropic": anisotropic,
        }
        if trim_residuals:
            meta_input_filtering = {
                "trim_residuals": trim_residuals,
                "trim_spread_statistic": trim_spread_statistic,
                "trim_spread_coverage": trim_spread_coverage,
                "trim_central_statistic": trim_central_statistic,
                "trim_iterative": trim_iterative,
            }
            meta.update(meta_input_filtering)

        super().__init__(subsample=subsample, meta=meta, initial_shift=initial_shift)

    def _check_analytical_uncertainty(self) -> None:
        """Check ICP settings before fitting with analytical uncertainty."""

        settings = self.meta["inputs"]
        loss = settings["fitorbin"]["fit_loss_func"]
        if (
            settings["specific"]["icp_method"] != "point-to-plane"
            or not settings["affine"]["linearized"]
            or not isinstance(loss, str)
            or loss != "linear"
        ):
            raise NotImplementedError("Analytical ICP requires linearized point-to-plane fitting with a linear loss.")
        if settings["fitorbin"].get("trim_residuals", False):
            raise NotImplementedError("Analytical ICP does not support residual trimming. Use numerical propagation.")
        if settings["specific"]["iterative_sampling"]:
            raise NotImplementedError(
                "Analytical ICP requires a fixed sample. Use numerical propagation for iterative sampling."
            )

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        error_structure = kwargs.get("error_structure")
        if error_structure is not None:
            self._check_analytical_uncertainty()

        if {"predictors", "error_applied_to"} & kwargs.keys():
            raise TypeError("Use error_structure and error_predictors mappings keyed by 'ref' and 'tba'.")

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]
        params_fit_or_bin = self._meta["inputs"]["fitorbin"]

        # Call method
        matrix, centroid, subsample_final, output_iterative, covariance = icp(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            params_random=params_random,
            params_fit_or_bin=params_fit_or_bin,
            max_iterations=self._meta["inputs"]["iterative"]["max_iterations"],
            tolerance_translation=self._meta["inputs"]["iterative"]["tolerance_translation"],
            tolerance_rotation=self._meta["inputs"]["iterative"]["tolerance_rotation"],
            method=self._meta["inputs"]["specific"]["icp_method"],
            picky=self._meta["inputs"]["specific"]["icp_picky"],
            linearized=self._meta["inputs"]["affine"]["linearized"],
            only_translation=self._meta["inputs"]["affine"]["only_translation"],
            sampling_strategy=self._meta["inputs"]["specific"]["sampling_strategy"],
            iterative_sampling=self._meta["inputs"]["specific"]["iterative_sampling"],
            standardize=self._meta["inputs"]["affine"]["standardize"],
            anisotropic=self._meta["inputs"]["affine"]["anisotropic"],
            error_structure=error_structure,
            error_predictors=kwargs.get("error_predictors"),
            sig_ref=kwargs.get("sig_ref"),
            corr_ref=kwargs.get("corr_ref"),
            sig_tba=kwargs.get("sig_tba"),
            corr_tba=kwargs.get("corr_tba"),
            force_opti=kwargs.get("force_opti"),
            gls_method=kwargs.get("gls_method", "approximate"),
            gls_neighbors=kwargs.get("gls_neighbors"),
            gls_rank=kwargs.get("gls_rank"),
            tls_method=kwargs.get("tls_method"),
            mp_config=kwargs.get("mp_config"),
            temporary_files=kwargs["temporary_files"],
        )

        # Write output to class
        # (Mypy does not pass with normal dict, requires "OutAffineDict" here for some reason...)
        output_affine = OutAffineDict(
            centroid=centroid,
            matrix=matrix,
            shift_x=matrix[0, 3],
            shift_y=matrix[1, 3],
            shift_z=matrix[2, 3],
        )
        self._meta["outputs"]["affine"] = output_affine
        self._meta["outputs"]["iterative"] = output_iterative
        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}
        self._meta["outputs"]["fitorbin"] = {}
        if covariance is not None:
            self._meta["outputs"]["fitorbin"] = {
                "fit_perr": np.sqrt(np.maximum(np.diag(covariance), 0)),
                "fit_pcov": covariance,
            }


class CPD(AffineCoreg):
    """
    Coherent Point Drift coregistration, based on Myronenko and Song (2010), https://doi.org/10.1109/TPAMI.2010.46.

    Supports "local surface geometry" variant from Liu et al. (2021), https://doi.org/10.1109/ICCV48922.2021.0150, that
    relies on normals.

    Estimate translations and rotations.

    The estimated transform is stored in the `self.meta["outputs"]["affine"]` key "matrix", with rotation centered
    on the coordinates in the key "centroid". The translation parameters are also stored individually in the
    keys "shift_x", "shift_y" and "shift_z" (in georeferenced units for horizontal shifts, and unit of the
    elevation dataset inputs for the vertical shift).
    """

    def __init__(
        self,
        weight: float = 0,
        only_translation: bool = False,
        lsg: bool = True,
        anisotropic: Literal["xy_vs_z", "per_axis"] | None = "xy_vs_z",
        estep_knearest: int | None = 64,
        max_iterations: int = 100,
        fit_minimizer: Callable[..., tuple[NDArrayf, Any]] = scipy.optimize.least_squares,
        fit_loss_func: Callable[[NDArrayf], np.floating[Any]] | str = "linear",
        tolerance_translation: float | None = 0.01,
        tolerance_rotation: float | None = 0.001,
        tolerance_objective_func: float | None = 0.001,
        sampling_strategy: Literal["independent", "same_xy", "nearest_xy"] = "nearest_xy",
        standardize: bool = True,
        subsample: int | float = 5e3,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
        *,
        iterative_sampling: bool = False,
    ) -> None:
        """
        Instantiate a CPD coregistration object.

        :param weight: Weight contribution of the uniform distribution to account for outliers, from 0 (inclusive) to
            1 (exclusive).
        :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
            rotation as default.
        :param lsg: Whether to use local surface geometry (LSG) variant using normals from Liu et al. (2021).
        :param max_iterations: Maximum allowed iterations before stopping.
        :param fit_minimizer: Minimizer for the coregistration function.
        :param fit_loss_func: Loss function for the minimization of residuals.
        :param tolerance_translation: Magnitude of iteration translation (in georeferenced unit) at which to stop the
            iterations (once other tolerances are also reached, if any).
        :param tolerance_rotation: Magnitude of iteration rotation (in degrees) at which to stop the iterations (once
            other tolerances are also reached, if any)
        :param tolerance_objective_func: Magnitude of iteration objective function value (see Q in Myronenko and Song
            (2010)) at which to stop the iterations (once other tolerances are also reached, if any).
        :param sampling_strategy: "nearest_xy" (default) samples target X/Y coordinates and selects the nearest
            original observations in the other input. A point cloud defines the target for a raster and point cloud
            pair, otherwise the reference defines it. "same_xy" interpolates rasters at common X/Y coordinates and
            requires at least one raster. "independent" samples each input separately.
        :param iterative_sampling: Whether to update the moving input and select the point samples again after each
            optimization step. Defaults to False, which uses a fixed sample throughout fitting. The same random state
            is used for each sample, and max_iterations counts the total optimization steps in either case.
        :param standardize: Whether to standardize input point clouds to the unit sphere for numerical convergence
            (tolerance is also standardized by the same factor).
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """

        if tolerance_objective_func is None and tolerance_rotation is None and tolerance_translation is None:
            raise ValueError("At least one tolerance must be defined.")

        meta_cpd = {
            "max_iterations": max_iterations,
            "tolerance_objective_func": tolerance_objective_func,
            "tolerance_translation": tolerance_translation,
            "tolerance_rotation": tolerance_rotation,
            "cpd_weight": weight,
            "fit_minimizer": fit_minimizer,
            "fit_loss_func": fit_loss_func,
            "cpd_lsg": lsg,
            "only_translation": only_translation,
            "sampling_strategy": sampling_strategy,
            "iterative_sampling": iterative_sampling,
            "standardize": standardize,
            "anisotropic": anisotropic,
            "cpd_estep_knearest": estep_knearest,
        }

        super().__init__(subsample=subsample, meta=meta_cpd, initial_shift=initial_shift)  # type: ignore

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]
        params_fitorbin = self._meta["inputs"]["fitorbin"]
        # Call method
        matrix, centroid, subsample_final, output_iterative = cpd(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            params_random=params_random,
            lsg=self._meta["inputs"]["specific"]["cpd_lsg"],
            weight_cpd=self._meta["inputs"]["specific"]["cpd_weight"],
            max_iterations=self._meta["inputs"]["iterative"]["max_iterations"],
            tolerance_translation=self._meta["inputs"]["iterative"]["tolerance_translation"],
            tolerance_rotation=self._meta["inputs"]["iterative"]["tolerance_rotation"],
            tolerance_q=self._meta["inputs"]["iterative"]["tolerance_objective_func"],
            sampling_strategy=self._meta["inputs"]["specific"]["sampling_strategy"],
            iterative_sampling=self._meta["inputs"]["specific"]["iterative_sampling"],
            only_translation=self._meta["inputs"]["affine"]["only_translation"],
            standardize=self._meta["inputs"]["affine"]["standardize"],
            anisotropic=self._meta["inputs"]["affine"]["anisotropic"],
            estep_knn_k=self._meta["inputs"]["specific"]["cpd_estep_knearest"],
            params_fit_or_bin=params_fitorbin,
            mp_config=kwargs.get("mp_config"),
            temporary_files=kwargs["temporary_files"],
        )

        # Write output to class
        # (Mypy does not pass with normal dict, requires "OutAffineDict" here for some reason...)
        output_affine = OutAffineDict(
            centroid=centroid,
            matrix=matrix,
            shift_x=matrix[0, 3],
            shift_y=matrix[1, 3],
            shift_z=matrix[2, 3],
        )
        self._meta["outputs"]["affine"] = output_affine
        self._meta["outputs"]["iterative"] = output_iterative
        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}


class NuthKaab(AffineCoreg):
    """
    Nuth and Kääb (2011) coregistration, https://doi.org/10.5194/tc-5-271-2011.

    Estimate horizontal and vertical translations by iterative slope/aspect alignment.

    The translation parameters are stored in the `self.meta["outputs"]["affine"]` keys "shift_x", "shift_y" and
    "shift_z" (in georeferenced units for horizontal shifts, and unit of the elevation dataset inputs for the
    vertical shift), as well as in the "matrix" transform.
    """

    _fit_linear = True

    def __init__(
        self,
        max_iterations: int = 20,
        tolerance_translation: float = 0.001,
        bin_before_fit: bool = True,
        fit_optimizer: Callable[..., tuple[NDArrayf, Any]] | Literal["ols"] | None = None,
        bin_sizes: int | dict[str, int | Iterable[float]] = 72,
        bin_statistic: Callable[[NDArrayf], np.floating[Any]] = np.nanmedian,
        subsample: int | float = 5e5,
        trim_residuals: bool = False,
        trim_central_statistic: Callable[[NDArrayf], np.floating[Any]] = np.nanmedian,
        trim_spread_statistic: Callable[[NDArrayf], np.floating[Any]] = nmad,
        trim_spread_coverage: float = 3,
        trim_iterative: bool = False,
        vertical_shift: bool = True,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
        *,
        min_slope: float = 1.0,
        vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]] = np.median,
    ) -> None:
        """
        Instantiate a new Nuth and Kääb (2011) coregistration object.

        :param max_iterations: Maximum allowed iterations before stopping.
        :param tolerance_translation: Magnitude of iteration translation (in georeferenced unit) at which to stop the
            iterations.
        :param bin_before_fit: Whether to bin data before fitting the coregistration function. For the Nuth and Kääb
            (2011) algorithm, this corresponds to bins of aspect to compute statistics on dh/tan(slope).
        :param fit_optimizer: Optimizer to minimize the coregistration function. If None, use ordinary least squares
            on the linearized Nuth and Kääb model.
        :param bin_sizes: Size (if integer) or edges (if iterable) for binning variables later passed in .fit().
        :param bin_statistic: Statistic of central tendency (e.g., mean) to apply during the binning.
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param min_slope: Minimum terrain slope to consider during the fit, in degrees. Defaults to 1 degree. This
            parameter is necessary for Nuth and Kääb, because the function to optimize divides by the slope tangent,
            which becomes undefined near zero.
        :param vshift_reduc_func: Reductor function to estimate the central tendency of the vertical shift.
            Defaults to the median.
        :param vertical_shift: Whether to apply the vertical shift or not (default is True).
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """

        self.vertical_shift = vertical_shift

        # Check the slope threshold, vertical statistic and binning options
        if (
            not isinstance(min_slope, (int, float, np.integer, np.floating))
            or not np.isfinite(min_slope)
            or not 0 <= min_slope < 90
        ):
            raise ValueError("min_slope must be a finite angle in degrees between 0 (inclusive) and 90 (exclusive).")
        if not callable(vshift_reduc_func):
            raise TypeError("vshift_reduc_func must be callable.")
        _check_inputs_bin_before_fit(
            bin_before_fit=bin_before_fit, fit_optimizer=fit_optimizer, bin_sizes=bin_sizes, bin_statistic=bin_statistic
        )

        # Define iterative parameters and vertical shift
        meta_input_iterative: dict[str, Any] = {
            "max_iterations": max_iterations,
            "tolerance_translation": tolerance_translation,
            "apply_vshift": vertical_shift,
            "min_slope": float(min_slope),
            "vshift_reduc_func": vshift_reduc_func,
        }
        if trim_residuals:
            meta_input_filtering = {
                "trim_residuals": trim_residuals,
                "trim_spread_statistic": trim_spread_statistic,
                "trim_spread_coverage": trim_spread_coverage,
                "trim_central_statistic": trim_central_statistic,
                "trim_iterative": trim_iterative,
            }
            meta_input_iterative.update(meta_input_filtering)

        # Define parameters exactly as in BiasCorr, but with only "fit" or "bin_and_fit" as option, so a bin_before_fit
        # boolean, no bin apply option, and fit_func is predefined
        if not bin_before_fit:
            meta_fit = {
                "fit_or_bin": "fit",
                "fit_func": _nuth_kaab_fit_func,
                "fit_optimizer": fit_optimizer,
            }
            meta_fit.update(meta_input_iterative)
            super().__init__(subsample=subsample, meta=meta_fit, initial_shift=initial_shift)  # type: ignore
        else:
            meta_bin_and_fit = {
                "fit_or_bin": "bin_and_fit",
                "fit_func": _nuth_kaab_fit_func,
                "fit_optimizer": fit_optimizer,
                "bin_sizes": bin_sizes,
                "bin_statistic": bin_statistic,
            }
            meta_bin_and_fit.update(meta_input_iterative)
            # fmt: off
            super().__init__(
                subsample=subsample, meta=meta_bin_and_fit, initial_shift=initial_shift
            )  # t)  # type: ignore
            # fmt: on

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]
        params_fit_or_bin = self._meta["inputs"]["fitorbin"]

        # Call method
        (easting_offset, northing_offset, vertical_offset), subsample_final, output_iterative = nuth_kaab(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            weights=weights,
            params_random=params_random,
            min_slope=self._meta["inputs"]["specific"]["min_slope"],
            vshift_reduc_func=self._meta["inputs"]["affine"]["vshift_reduc_func"],
            params_fit_or_bin=params_fit_or_bin,
            max_iterations=self._meta["inputs"]["iterative"]["max_iterations"],
            tolerance_translation=self._meta["inputs"]["iterative"]["tolerance_translation"],
            **kwargs,
        )

        # Write output to class
        # (Mypy does not pass with normal dict, requires "OutAffineDict" here for some reason...)
        output_affine = OutAffineDict(
            shift_x=-easting_offset, shift_y=-northing_offset, shift_z=vertical_offset * self.vertical_shift
        )
        self._meta["outputs"]["affine"] = output_affine
        self._meta["outputs"]["iterative"] = output_iterative
        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}

    def _to_matrix_func(self) -> NDArrayf:
        """Return a transformation matrix from the estimated offsets."""

        # We add a translation, on the last column
        matrix = np.diag(np.ones(4, dtype=float))
        matrix[0, 3] += self._meta["outputs"]["affine"]["shift_x"]
        matrix[1, 3] += self._meta["outputs"]["affine"]["shift_y"]
        matrix[2, 3] += self._meta["outputs"]["affine"]["shift_z"]

        return matrix


class LZD(AffineCoreg):
    """
    Least Z-difference coregistration.

    See Rosenholm and Torlegård (1988),
    https://www.asprs.org/wp-content/uploads/pers/1988journal/oct/1988_oct_1385-1389.pdf.

    Estimates a rigid transform (rotation + translation) between two elevation datasets.

    By default, each step uses the linearized Rosenholm and Torlegård model. Set linearized=False to minimize
    elevation residuals directly, including rotations, with scipy.optimize.least_squares by default.

    The estimated transform is stored in the `self.meta["outputs"]["affine"]` key "matrix", with rotation centered
    on the coordinates in the key "centroid". The translation parameters are also stored individually in the
    keys "shift_x", "shift_y" and "shift_z" (in georeferenced units for horizontal shifts, and unit of the
    elevation dataset inputs for the vertical shift).
    """

    def __init__(
        self,
        only_translation: bool = False,
        linearized: bool = True,
        fit_minimizer: Callable[..., Any] | Literal["ols"] | None = None,
        fit_loss_func: Callable[[NDArrayf], np.floating[Any]] | str = "linear",
        max_iterations: int = 20,
        tolerance_translation: float | None = 0.01,
        tolerance_rotation: float | None = 0.001,
        subsample: float | int = 5e5,
        trim_residuals: bool = False,
        trim_central_statistic: Callable[[NDArrayf], np.floating[Any]] = np.nanmedian,
        trim_spread_statistic: Callable[[NDArrayf], np.floating[Any]] = nmad,
        trim_spread_coverage: float = 3,
        trim_iterative: bool = False,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
    ) -> None:
        """
        Instantiate an LZD coregistration object.

        :param only_translation: Whether to solve only for a translation, otherwise solves for both translation and
            rotation as default.
        :param linearized: Use the linearized surface model. If False, evaluate elevation residuals after an exact
            rigid transform, allowing larger rotations.
        :param fit_minimizer: Minimizer accepting a residual function, initial parameters, and a loss keyword,
            and returning an object with optimized parameters in its x attribute. Extra minimizer arguments can
            be passed to fit(). If None, use direct OLS for a linearized model with a linear loss, and
            scipy.optimize.least_squares otherwise. Pass "ols" to select the direct solve explicitly.
        :param fit_loss_func: Loss accepted by the selected minimizer, passed as its loss keyword.
        :param max_iterations: Maximum allowed iterations before stopping.
        :param tolerance_translation: Magnitude of iteration translation (in georeferenced unit) at which to stop the
            iterations (once other tolerances are also reached, if any).
        :param tolerance_rotation: Magnitude of iteration rotation (in degrees) at which to stop the iterations (once
            other tolerances are also reached, if any).
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """

        if tolerance_rotation is None and tolerance_translation is None:
            raise ValueError("At least one tolerance must be defined.")

        fit_minimizer = _resolve_fit_minimizer(fit_minimizer, fit_loss_func, linearized=linearized)

        meta: dict[str, Any] = {
            "fit_minimizer": fit_minimizer,
            "fit_loss_func": fit_loss_func,
            "max_iterations": max_iterations,
            "tolerance_translation": tolerance_translation,
            "tolerance_rotation": tolerance_rotation,
            "only_translation": only_translation,
            "linearized": linearized,
        }
        if trim_residuals:
            meta_input_filtering = {
                "trim_residuals": trim_residuals,
                "trim_spread_statistic": trim_spread_statistic,
                "trim_spread_coverage": trim_spread_coverage,
                "trim_central_statistic": trim_central_statistic,
                "trim_iterative": trim_iterative,
            }
            meta.update(meta_input_filtering)
        super().__init__(subsample=subsample, meta=meta, initial_shift=initial_shift)

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        if {"predictors", "error_applied_to"} & kwargs.keys():
            raise TypeError("Use error_structure and error_predictors mappings keyed by 'ref' and 'tba'.")

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]
        params_fit_or_bin = self._meta["inputs"]["fitorbin"]

        # Call method
        error_output: dict[str, Any] = {}
        matrix, centroid, subsample_final, output_iterative, err_beta = lzd(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            params_random=params_random,
            params_fit_or_bin=params_fit_or_bin,
            max_iterations=self._meta["inputs"]["iterative"]["max_iterations"],
            tolerance_translation=self._meta["inputs"]["iterative"]["tolerance_translation"],
            tolerance_rotation=self._meta["inputs"]["iterative"]["tolerance_rotation"],
            only_translation=self._meta["inputs"]["affine"]["only_translation"],
            linearized=self._meta["inputs"]["affine"]["linearized"],
            error_output=error_output,
            **kwargs,
        )

        # Write output to class
        # (Mypy does not pass with normal dict, requires "OutAffineDict" here for some reason...)
        output_affine = OutAffineDict(
            centroid=centroid,
            matrix=matrix,
            shift_x=matrix[0, 3],
            shift_y=matrix[1, 3],
            shift_z=matrix[2, 3],
        )
        self._meta["outputs"]["affine"] = output_affine
        self._meta["outputs"]["iterative"] = output_iterative
        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}
        self._meta["outputs"]["fitorbin"] = {}
        if err_beta is not None:
            self._meta["outputs"]["fitorbin"] = {"fit_perr": err_beta}
            if "fit_pcov" in error_output:
                self._meta["outputs"]["fitorbin"]["fit_pcov"] = error_output["fit_pcov"]


class DhMinimize(AffineCoreg):
    """
    Elevation difference minimization coregistration.

    Estimates vertical and horizontal translations.

    .. warning::

        DhMinimize is deprecated. Use LZD with linearized=False and only_translation=True instead.

    The translation parameters are stored in the `self.meta["outputs"]["affine"]` keys "shift_x", "shift_y" and
    "shift_z" (in georeferenced units for horizontal shifts, and unit of the elevation dataset inputs for the
    vertical shift), as well as in the "matrix" transform.
    """

    def __init__(
        self,
        fit_minimizer: Callable[..., tuple[NDArrayf, Any]] = scipy.optimize.minimize,
        fit_loss_func: Callable[[NDArrayf], np.floating[Any]] = nmad,
        subsample: int | float = 5e5,
        initial_shift: tuple[Number, Number] | tuple[Number, Number, Number] | None = None,
    ) -> None:
        """
        Instantiate dh minimization object.

        :param fit_minimizer: Minimizer for the coregistration function.
        :param fit_loss_func: Loss function for the minimization of residuals.
        :param subsample: Subsample the input for speed-up. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param initial_shift: Tuple containing x, y and z shifts (in georeferenced units).
            These shifts are applied before the fit() part.
        """

        warnings.warn(
            message="DhMinimize is deprecated. Use LZD with linearized=False, only_translation=True. "
            "To reproduce its fitting strategy, supply a custom fit_minimizer wrapping Nelder-Mead with "
            "fit_loss_func=nmad and estimate the Z shift separately from the median residual. "
            "See the DhMinimize documentation for an example.",
            category=DeprecationWarning,
            stacklevel=2,
        )

        meta_fit = {"fit_or_bin": "fit", "fit_minimizer": fit_minimizer, "fit_loss_func": fit_loss_func}
        super().__init__(subsample=subsample, meta=meta_fit, initial_shift=initial_shift)  # type: ignore

    def _fit_any_rst_pts(
        self,
        ref_elev: RasterBase | PointCloudBase,
        tba_elev: RasterBase | PointCloudBase,
        inlier_mask: Any = None,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:

        # Get parameters stored in class
        params_random = self._meta["inputs"]["random"]
        params_fit_or_bin = self._meta["inputs"]["fitorbin"]

        # Call method
        (easting_offset, northing_offset, vertical_offset), subsample_final = dh_minimize(
            ref_elev=ref_elev,
            tba_elev=tba_elev,
            inlier_mask=inlier_mask,
            weights=weights,
            params_random=params_random,
            params_fit_or_bin=params_fit_or_bin,
            **kwargs,
        )

        # Write output to class
        # (Mypy does not pass with normal dict, requires "OutAffineDict" here for some reason...)
        output_affine = OutAffineDict(shift_x=easting_offset, shift_y=northing_offset, shift_z=vertical_offset)
        self._meta["outputs"]["affine"] = output_affine
        self._meta["outputs"]["random"] = {"subsample_final": subsample_final}

    def _to_matrix_func(self) -> NDArrayf:
        """Return a transformation matrix from the estimated offsets."""

        matrix = np.diag(np.ones(4, dtype=float))
        matrix[0, 3] += self._meta["outputs"]["affine"]["shift_x"]
        matrix[1, 3] += self._meta["outputs"]["affine"]["shift_y"]
        matrix[2, 3] += self._meta["outputs"]["affine"]["shift_z"]

        return matrix
