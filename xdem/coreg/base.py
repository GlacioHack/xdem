# Copyright (c) 2024 xDEM developers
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

"""Base coregistration classes to define generic methods and pre/post-processing of input data."""

from __future__ import annotations

import collections.abc
import copy
import inspect
import logging
import sys
import warnings
from collections.abc import Mapping
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Literal,
    TypedDict,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

import affine
import geopandas as gpd
import geoutils as gu
import numpy as np
import pandas as pd
import rasterio as rio
import rasterio.warp  # pylint: disable=unused-import
import scipy
import scipy.interpolate
import scipy.optimize
from geoutils import profiler
from geoutils.interface.gridding import _grid_pointcloud
from geoutils.interface.resampling import _interp_points_base
from geoutils.operators.interpolator import _interpn_interpolator
from geoutils.pointcloud.pointcloud import PointCloud, PointCloudType
from geoutils.raster import Raster, RasterType, raster
from geoutils.raster.array import get_array_and_mask
from geoutils.raster.referencing import _cast_pixel_interpretation, _coords
from geoutils.raster.transformation import _resampling_method_from_str, _translate

import xdem
from xdem._typing import MArrayf, NDArrayb, NDArrayf
from xdem.fit import (
    polynomial_1d,
    robust_nfreq_sumsin_fit,
    robust_norder_polynomial_fit,
    sumsin_1d,
)

if TYPE_CHECKING:
    from xdem.coreg.pipeline import CoregPipeline

# Map each workflow name to a function and optimizer
fit_workflows = {
    "norder_polynomial": {"func": polynomial_1d, "optimizer": robust_norder_polynomial_fit},
    "nfreq_sumsin": {"func": sumsin_1d, "optimizer": robust_nfreq_sumsin_fit},
}

# Map each key name to a descriptor string
dict_key_to_str = {
    "subsample": "Subsample size requested",
    "random_state": "Random generator",
    "subsample_final": "Subsample size drawn from valid values",
    "fit_or_bin": "Fit, bin or bin+fit",
    "fit_func": "Function to fit",
    "fit_optimizer": "Optimizer for fitting",
    "fit_minimizer": "Minimizer of method",
    "fit_loss_func": "Loss function of method",
    "bin_statistic": "Binning statistic",
    "bin_sizes": "Bin sizes or edges",
    "bin_apply_method": "Bin apply method",
    "bias_var_names": "Names of bias variables",
    "nd": "Number of dimensions of binning and fitting",
    "fit_params": "Optimized function parameters",
    "fit_perr": "Error on optimized function parameters",
    "fit_pcov": "Covariance of optimized function parameters",
    "bin_dataframe": "Binning output dataframe",
    "max_iterations": "Maximum number of iterations",
    "tolerance_translation": "Tolerance in translation (georeferenced unit)",
    "tolerance_rotation": "Tolerance in rotation (degrees)",
    "tolerance_objective_func": "Tolerance in objective function",
    "trim_residuals": "Residuals are trimmed for outliers",
    "trim_central_statistic": "Central statistic for trimming",
    "trim_spread_statistic": "Spread statistic for trimming",
    "trim_spread_coverage": "Spread coverage for trimming",
    "trim_iterative": "Trimming statistics are updated iteratively until no more value is excluded",
    "last_iteration": "Iteration at which algorithm stopped",
    "iteration_stats": "Statistics compared to tolerances at each iteration",
    "converged": "All stopping tolerances satisfied",
    "terrain_attribute": "Terrain attribute used for correction",
    "angle": "Angle of directional correction",
    "poly_order": "Polynomial order",
    "best_poly_order": "Best polynomial order",
    "best_nb_sin_freq": "Best number of sinusoid frequencies",
    "vshift_reduc_func": "Reduction function used to remove vertical shift",
    "apply_vshift": "Vertical shift activated",
    "centroid": "Centroid found for affine rotation",
    "shift_x": "Eastward shift estimated (georeferenced unit)",
    "shift_y": "Northward shift estimated (georeferenced unit)",
    "shift_z": "Vertical shift estimated (elevation unit)",
    "initial_shift": "Estimated initial shift (georeferenced unit)",
    "matrix": "Affine transformation matrix estimated",
    "only_translation": "Only translations are considered",
    "standardize": "Input data was standardized",
    "icp_method": "Type of ICP method",
    "icp_picky": "Picky ICP variant keeping only closest pairs",
    "linearized": "Rotation linearized during optimization",
    "anisotropic": "Weights axis distances separately",
    "sampling_strategy": "Sampling strategy for point-point registration",
    "cpd_weight": "Weight of CPD outlier removal",
    "cpd_lsg": "CPD variant LSG using normals",
    "cpd_estep_knearest": "Number of nearest neighbours used by CPD",
}


###########################################
# Generic functions for preprocessing
###########################################


def _as_eager_elevation(elev: Any) -> Any:
    """Normalize eager elevation accessors for coregistration and uncertainty without computing Dask inputs."""

    import xarray as xr
    from geoutils._dispatch import (
        _get_pointcloud_interface,
        _get_raster_interface,
        is_dask_array,
        is_dask_dataframe,
    )
    from geoutils.pointcloud.base import PointCloudBase
    from geoutils.raster.base import RasterBase

    # Inspect metadata first so unsupported lazy data are rejected before any computation
    if isinstance(elev, xr.Dataset):
        raise TypeError("Select an elevation DataArray from the Dataset before coregistration or uncertainty analysis.")
    if isinstance(elev, xr.DataArray):
        raster = _get_raster_interface(elev)
        elev = raster if raster is not None else _get_pointcloud_interface(elev)
    if isinstance(elev, RasterBase):
        if elev._chunks is not None:
            raise NotImplementedError("Dask coregistration and uncertainty analysis are not supported yet.")
        return elev.to_geoutils() if elev._is_xr else elev
    if isinstance(elev, PointCloudBase):
        if elev._is_dask:
            raise NotImplementedError("Dask coregistration and uncertainty analysis are not supported yet.")
        source = elev.to_geoutils() if elev._is_pd or elev._is_xr else elev
        if source.data_name is None:
            # Coregistration works with 2D geometry and an elevation column, including for native 3D points
            frame = source.ds.copy()
            column = "_xdem_elevation"
            while column in frame.columns:
                column += "_"
            frame[column] = source.data
            frame.geometry = gpd.points_from_xy(frame.geometry.x, frame.geometry.y, crs=frame.crs)
            source = PointCloud(frame, data_column=column)
        return source
    if is_dask_array(elev) or is_dask_dataframe(elev):
        raise NotImplementedError("Dask coregistration and uncertainty analysis are not supported yet.")

    # Preserve an accessor's selected elevation column when a raw dataframe is supplied as reference
    if isinstance(elev, gpd.GeoDataFrame):
        if elev.attrs.get("data_name") is not None or (elev.geom_type.eq("Point").all() and elev.has_z.all()):
            return _as_eager_elevation(PointCloud(elev, data_column=elev.attrs.get("data_name")))
    return elev


def _preprocess_coreg_fit_raster_raster(
    reference_dem: NDArrayf | MArrayf | RasterType,
    dem_to_be_aligned: NDArrayf | MArrayf | RasterType,
    inlier_mask: NDArrayb | Raster | None = None,
    transform: rio.transform.Affine | None = None,
    crs: rio.crs.CRS | None = None,
    area_or_point: Literal["Area", "Point"] | None = None,
    reproj_same_grid: bool = True,
) -> tuple[NDArrayf, NDArrayf, NDArrayb, affine.Affine, affine.Affine, rio.crs.CRS, Literal["Area", "Point"] | None]:
    """Pre-processing and checks of fit() for two raster input."""

    # Validate that both inputs are valid array-like (or Raster) types.
    if not all(isinstance(dem, (np.ndarray, gu.Raster)) for dem in (reference_dem, dem_to_be_aligned)):
        raise ValueError(
            "Both DEMs need to be array-like (implement a numpy array interface)."
            f"'reference_dem': {reference_dem}, 'dem_to_be_aligned': {dem_to_be_aligned}"
        )

    ref_transform: rio.transform.Affine | None = None
    tba_transform: rio.transform.Affine | None = None
    ref_crs: rio.crs.CRS | None = None
    tba_crs: rio.crs.CRS | None = None
    ref_aop: Literal["Area", "Point"] | None = None
    tba_aop: Literal["Area", "Point"] | None = None

    # If raster objects are provided, they define their own grid/CRS/pixel interpretation.
    if isinstance(reference_dem, gu.Raster):
        ref_transform = reference_dem.transform
        ref_crs = reference_dem.crs
        ref_aop = reference_dem.area_or_point
    if isinstance(dem_to_be_aligned, gu.Raster):
        tba_transform = dem_to_be_aligned.transform
        tba_crs = dem_to_be_aligned.crs
        tba_aop = dem_to_be_aligned.area_or_point

    if inlier_mask is not None:
        # Align spatial masks even when their shape matches a different grid
        if isinstance(inlier_mask, gu.Raster):
            ref = reference_dem
            if not isinstance(ref, gu.Raster):
                ref = Raster.from_array(data=reference_dem, transform=transform, crs=crs)
            if not inlier_mask.georeferenced_grid_equal(ref):
                inlier_mask = inlier_mask.reproject(ref, resampling=rio.warp.Resampling.nearest)
        elif reference_dem.shape != inlier_mask.shape:
            raise ValueError("Input mask array can't be a different size array as input elevation.")

    # If both DEMs are Rasters, validate that 'dem_to_be_aligned' is in the right grid. Then extract its data.
    if isinstance(dem_to_be_aligned, gu.Raster) and isinstance(reference_dem, gu.Raster):
        # Only reproject to the same grid if required, otherwise simply reproject to the same CRS
        if reproj_same_grid:
            dem_to_be_aligned = dem_to_be_aligned.reproject(reference_dem, silent=True)
            # TBA now lies on the reference grid
            tba_transform = reference_dem.transform
            tba_crs = reference_dem.crs
            tba_aop = reference_dem.area_or_point
        else:
            dem_to_be_aligned = dem_to_be_aligned.reproject(crs=reference_dem.crs, silent=True)
            # TBA keeps its own grid but CRS matches reference
            tba_transform = dem_to_be_aligned.transform
            tba_crs = dem_to_be_aligned.crs
            tba_aop = dem_to_be_aligned.area_or_point

    # If both inputs are raster, cast their pixel interpretation and override any individual interpretation
    indiv_check = True
    new_aop = None
    if isinstance(reference_dem, gu.Raster) and isinstance(dem_to_be_aligned, gu.Raster):
        # Casts pixel interpretation, raises a warning if they differ (can be silenced with global config)
        new_aop = _cast_pixel_interpretation(reference_dem.area_or_point, dem_to_be_aligned.area_or_point)
        if area_or_point is not None:
            warnings.warn("Pixel interpretation cast from the two input rasters overrides the given 'area_or_point'.")
        area_or_point = new_aop
        indiv_check = False

    # If any input is a Raster, use its transform if 'transform is None'
    # If 'transform' was given and any input is a Raster, trigger a warning
    # Finally, extract only the data of the raster

    # For array-like inputs, we assume the provided 'transform/crs/area_or_point' apply to BOTH inputs
    # If you need two different grids for two array-like DEMs, pass them as Raster objects instead
    for name, dem in [("reference_dem", reference_dem), ("dem_to_be_aligned", dem_to_be_aligned)]:
        if isinstance(dem, gu.Raster):
            # If a raster was passed and the user provided 'transform', warn that the raster overrides it
            if transform is not None:
                warnings.warn(f"'{name}' of type {type(dem)} overrides the given 'transform'")
            if crs is not None:
                warnings.warn(f"'{name}' of type {type(dem)} overrides the given 'crs'")
            # Same for pixel interpretation, only if both inputs aren't rasters (which requires casting, see above)
            if indiv_check and area_or_point is not None:
                warnings.warn(f"'{name}' of type {type(dem)} overrides the given 'area_or_point'")

    # Resolve array-like metadata
    if not isinstance(reference_dem, gu.Raster) or not isinstance(dem_to_be_aligned, gu.Raster):
        # At least one input is array-like => require transform/crs
        if transform is None:
            raise ValueError("'transform' must be given if any DEM is array-like.")
        if crs is None:
            raise ValueError("'crs' must be given if any DEM is array-like.")

        # NEW: for array-like inputs, we cannot represent two distinct grids with this signature,
        # so we assume both array-like DEMs share the provided transform/crs/aop.
        if not isinstance(reference_dem, gu.Raster):
            ref_transform = transform
            ref_crs = crs
            if indiv_check and area_or_point is not None:
                ref_aop = area_or_point
        if not isinstance(dem_to_be_aligned, gu.Raster):
            tba_transform = transform
            tba_crs = crs
            if indiv_check and area_or_point is not None:
                tba_aop = area_or_point

    # Override CRS and pixel interpretation
    # CRS: coreg assumes both inputs are in the same CRS after reprojection (if any).
    final_crs = ref_crs if ref_crs is not None else tba_crs
    if final_crs is None:
        raise ValueError("'crs' must be given if both DEMs are array-like.")

    if new_aop is not None:
        area_or_point = new_aop
    else:
        # If not cast above, set from reference if available, otherwise from tba, otherwise keep user input
        if area_or_point is None:
            area_or_point = ref_aop if ref_aop is not None else tba_aop

    if ref_transform is None:
        raise ValueError("'transform' must be given if 'reference_dem' is array-like.")
    if tba_transform is None:
        raise ValueError("'transform' must be given if 'dem_to_be_aligned' is array-like.")

    # Get a NaN array covering nodatas from the raster, masked array or integer-type array
    with warnings.catch_warnings():
        warnings.filterwarnings(action="ignore", category=UserWarning)
        ref_dem, ref_mask = get_array_and_mask(reference_dem, copy=True)
        tba_dem, tba_mask = get_array_and_mask(dem_to_be_aligned, copy=True)

    # Make sure that the mask has an expected format.
    if inlier_mask is not None:
        if isinstance(inlier_mask, Raster):
            inlier_mask = inlier_mask.data.filled(False).squeeze()
        else:
            inlier_mask = np.asarray(inlier_mask).squeeze()
            assert inlier_mask.dtype == bool, f"Invalid mask dtype: '{inlier_mask.dtype}'. Expected 'bool'"

        if np.all(~inlier_mask):
            raise ValueError("'inlier_mask' had no inliers.")
    else:
        inlier_mask = np.ones(np.shape(ref_dem), dtype=bool)

    if np.all(ref_mask):
        raise ValueError("'reference_dem' had only NaNs")
    if np.all(tba_mask):
        raise ValueError("'dem_to_be_aligned' had only NaNs")

    # Isolate all invalid values
    invalid_mask = ~inlier_mask | ref_mask
    if ref_transform == tba_transform and ref_dem.shape == tba_dem.shape:
        invalid_mask |= tba_mask

    if np.all(invalid_mask):
        raise ValueError("All values of the inlier mask are NaNs in either 'reference_dem' or 'dem_to_be_aligned'.")

    return ref_dem, tba_dem, inlier_mask, ref_transform, tba_transform, final_crs, area_or_point


def _preprocess_coreg_fit_raster_point(
    raster_elev: NDArrayf | MArrayf | RasterType,
    point_elev: gpd.GeoDataFrame,
    inlier_mask: NDArrayb | Raster | None = None,
    transform: rio.transform.Affine | None = None,
    crs: rio.crs.CRS | None = None,
    area_or_point: Literal["Area", "Point"] | None = None,
    z_name: str | None = None,
) -> tuple[NDArrayf, gpd.GeoDataFrame, NDArrayb, affine.Affine, rio.crs.CRS, Literal["Area", "Point"] | None]:
    """Pre-processing and checks of fit for raster-point input."""

    if inlier_mask is not None:
        # Align spatial masks even when their shape matches a different grid
        if isinstance(inlier_mask, gu.Raster):
            raster_rst = raster_elev
            if not isinstance(raster_rst, gu.Raster):
                raster_rst = Raster.from_array(data=raster_elev, transform=transform, crs=crs)
            if not inlier_mask.georeferenced_grid_equal(raster_rst):
                inlier_mask = inlier_mask.reproject(raster_rst, resampling=rio.warp.Resampling.nearest)
        elif raster_elev.shape != inlier_mask.shape:
            raise ValueError("Input mask array can't be a different size array as input elevation.")

    # TODO: Convert to point cloud once class is done
    # TODO: Raise warnings consistently with raster-raster function, see Amelie's Dask PR? #525
    if isinstance(raster_elev, gu.Raster):
        rst_elev = raster_elev.data
        crs = raster_elev.crs
        transform = raster_elev.transform
        area_or_point = raster_elev.area_or_point
    else:
        rst_elev = raster_elev
        crs = crs
        transform = transform
        area_or_point = area_or_point

    if transform is None:
        raise ValueError("'transform' must be given if both DEMs are array-like.")

    if crs is None:
        raise ValueError("'crs' must be given if both DEMs are array-like.")

    if z_name is None:
        raise ValueError("'z_name' must be given if an elevation point cloud is used as elevation input.")

    if z_name not in point_elev.columns:
        raise ValueError(
            f"'z_name' {z_name} is not a column of the elevation point cloud dataframe; those are {point_elev.columns}."
        )

    # Make sure that the mask has an expected format.
    if inlier_mask is not None:
        if isinstance(inlier_mask, Raster):
            inlier_mask = inlier_mask.data.filled(False).squeeze()
        else:
            inlier_mask = np.asarray(inlier_mask).squeeze()
            assert inlier_mask.dtype == bool, f"Invalid mask dtype: '{inlier_mask.dtype}'. Expected 'bool'"

        if np.all(~inlier_mask):
            raise ValueError("'inlier_mask' had no inliers.")
    else:
        inlier_mask = np.ones(np.shape(rst_elev), dtype=bool)

    # TODO: Convert to point cloud?
    # Convert geodataframe to vector
    point_elev = point_elev.to_crs(crs=crs)

    return rst_elev, point_elev, inlier_mask, transform, crs, area_or_point


def _preprocess_coreg_fit_point_point(
    reference_elev: gpd.GeoDataFrame,
    to_be_aligned_elev: gpd.GeoDataFrame,
    z_name: str | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Pre-processing and checks of fit for point-point input."""

    if z_name is None:
        raise ValueError("'z_name' must be given if an elevation point cloud is used as elevation input.")

    if z_name not in reference_elev.columns:
        raise ValueError(f"'z_name' {z_name} is not a column of the reference elevation point cloud geodataframe.")

    if z_name not in to_be_aligned_elev.columns:
        raise ValueError(f"'z_name' {z_name} is not a column of the to-be-aligned elevation point cloud geodataframe.")

    ref_elev = reference_elev
    tba_elev = to_be_aligned_elev.to_crs(crs=reference_elev.crs)

    return ref_elev, tba_elev


def _preprocess_coreg_fit(
    reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
    to_be_aligned_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
    inlier_mask: NDArrayb | Raster | None = None,
    transform: rio.transform.Affine | None = None,
    crs: rio.crs.CRS | None = None,
    area_or_point: Literal["Area", "Point"] | None = None,
    z_name: str | None = None,
    reproj_same_grid: bool = True,
) -> dict[str, NDArrayf | gpd.GeoDataFrame | affine.Affine | rio.crs.CRS | Literal["Area", "Point"] | None]:
    """Pre-processing and checks of fit for any input."""

    for elev in (reference_elev, to_be_aligned_elev):
        if not isinstance(elev, (np.ndarray, gu.Raster, gpd.GeoDataFrame, gu.PointCloud)):
            raise ValueError(
                f"Input elevation data should be a raster, array, geodataframe or point cloud, got {type(elev)}."
            )

    # If both inputs are raster or arrays, reprojection on the same grid is needed for raster-raster methods
    if all(isinstance(elev, (np.ndarray, gu.Raster)) for elev in (reference_elev, to_be_aligned_elev)):
        ref_elev, tba_elev, inlier_mask, ref_transform, tba_transform, crs, area_or_point = (
            _preprocess_coreg_fit_raster_raster(
                reference_dem=reference_elev,
                dem_to_be_aligned=to_be_aligned_elev,
                inlier_mask=inlier_mask,
                transform=transform,
                crs=crs,
                area_or_point=area_or_point,
                reproj_same_grid=reproj_same_grid,
            )
        )

        # Arguments required for _fit_rst_rst from outputs of this function
        main_args = {
            "ref_elev": ref_elev,
            "tba_elev": tba_elev,
            "inlier_mask": inlier_mask,
            "ref_transform": ref_transform,
            "tba_transform": tba_transform,
            "crs": crs,
            "area_or_point": area_or_point,
        }

    # If one input is raster, and the other is point, we reproject the point data to the same CRS
    elif any(isinstance(dem, (np.ndarray, gu.Raster)) for dem in (reference_elev, to_be_aligned_elev)):
        if isinstance(reference_elev, (np.ndarray, gu.Raster)):
            raster_elev = reference_elev
            point_elev = (
                to_be_aligned_elev if isinstance(to_be_aligned_elev, gpd.GeoDataFrame) else to_be_aligned_elev.ds  # type: ignore
            )
            z_name = (
                z_name if isinstance(to_be_aligned_elev, gpd.GeoDataFrame) else to_be_aligned_elev.data_name  # type: ignore
            )
            ref = "raster"
        else:
            raster_elev = to_be_aligned_elev
            point_elev = reference_elev if isinstance(reference_elev, gpd.GeoDataFrame) else reference_elev.ds
            z_name = z_name if isinstance(reference_elev, gpd.GeoDataFrame) else reference_elev.data_name
            ref = "point"

        raster_elev, point_elev, inlier_mask, transform, crs, area_or_point = _preprocess_coreg_fit_raster_point(
            raster_elev=raster_elev,
            point_elev=point_elev,
            inlier_mask=inlier_mask,
            transform=transform,
            crs=crs,
            area_or_point=area_or_point,
            z_name=z_name,
        )

        if ref == "raster":
            ref_elev = raster_elev
            tba_elev = point_elev
        else:
            ref_elev = point_elev
            tba_elev = raster_elev

        # Arguments required for _fit_rst_pts from outputs of this function
        main_args = {
            "ref_elev": ref_elev,
            "tba_elev": tba_elev,
            "inlier_mask": inlier_mask,
            "transform": transform,
            "crs": crs,
            "area_or_point": area_or_point,
            "z_name": z_name,
        }

    # If both inputs are points, simply reproject to the same CRS
    else:
        ref_elev = reference_elev if isinstance(reference_elev, gpd.GeoDataFrame) else reference_elev.ds  # type: ignore
        tba_elev = (
            to_be_aligned_elev if isinstance(to_be_aligned_elev, gpd.GeoDataFrame) else to_be_aligned_elev.ds  # type: ignore
        )
        z_name = (
            z_name if isinstance(to_be_aligned_elev, gpd.GeoDataFrame) else to_be_aligned_elev.data_name  # type: ignore
        )
        if isinstance(reference_elev, PointCloud) and reference_elev.data_name != z_name:
            ref_elev = ref_elev.copy()
            ref_elev[z_name] = reference_elev.data
        ref_elev, tba_elev = _preprocess_coreg_fit_point_point(
            reference_elev=ref_elev, to_be_aligned_elev=tba_elev, z_name=z_name
        )
        # Arguments required for _fit_pts_pts from outputs of this function
        main_args = {
            "ref_elev": ref_elev,
            "tba_elev": tba_elev,
            "inlier_mask": inlier_mask,
            "crs": ref_elev.crs,
            "z_name": z_name,
        }

    return main_args


def _preprocess_coreg_apply(
    elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
    transform: rio.transform.Affine | None = None,
    crs: rio.crs.CRS | None = None,
    z_name: str | None = None,
) -> tuple[NDArrayf | gpd.GeoDataFrame, affine.Affine, rio.crs.CRS, str | None]:
    """Pre-processing and checks of apply for any input."""

    if not isinstance(elev, (np.ndarray, Raster, gpd.GeoDataFrame, PointCloud)):
        raise ValueError(
            f"Input elevation data should be a raster, array, geodataframe or point cloud, got {type(elev)}."
        )

    # If input is geodataframe or point cloud
    if isinstance(elev, (gpd.GeoDataFrame, PointCloud)):
        if isinstance(elev, PointCloud):
            normalized = _as_eager_elevation(elev)
            elev_out = normalized.gdf
            z_name = normalized.data_name
        else:
            elev_out = elev
            z_name = z_name
        new_transform = None
        new_crs = None

    # If input is a raster or array
    else:
        # If input is raster
        if isinstance(elev, gu.Raster):
            if transform is not None:
                warnings.warn(f"DEM of type {type(elev)} overrides the given 'transform'")
            if crs is not None:
                warnings.warn(f"DEM of type {type(elev)} overrides the given 'crs'")
            new_transform = elev.transform
            new_crs = elev.crs

        # If input is an array
        else:
            if transform is None:
                raise ValueError("'transform' must be given if DEM is array-like.")
            if crs is None:
                raise ValueError("'crs' must be given if DEM is array-like.")
            new_transform = transform
            new_crs = crs

        # The array to provide the functions will be an ndarray with NaNs for masked out areas.
        elev_out, elev_mask = get_array_and_mask(elev)

        if np.all(elev_mask):
            raise ValueError("'dem' had only NaNs")

    return elev_out, new_transform, new_crs, z_name


def _postprocess_coreg_apply_pts(
    elev: gpd.GeoDataFrame | PointCloudType,
    applied_elev: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame | PointCloudType:
    """Post-processing and checks of apply for point input."""

    if isinstance(elev, PointCloud):
        if elev.data_name is None:
            normalized = _as_eager_elevation(elev)
            applied_elev.geometry = gpd.points_from_xy(
                applied_elev.geometry.x,
                applied_elev.geometry.y,
                applied_elev[normalized.data_name],
                crs=applied_elev.crs,
            )
            applied_elev = applied_elev.drop(columns=normalized.data_name)
        applied_elev = xdem.EPC(applied_elev, data_column=elev.data_name)
    else:
        applied_elev = applied_elev
    # TODO: Convert CRS back if the CRS did not match the one of the fit?
    return applied_elev


def _postprocess_coreg_apply_rst(
    elev: NDArrayf | gu.Raster,
    applied_elev: NDArrayf,
    transform: affine.Affine,
    out_transform: affine.Affine,
    crs: rio.crs.CRS,
    resample: bool,
    resampling: rio.warp.Resampling | None = None,
) -> tuple[NDArrayf | gu.Raster, affine.Affine]:
    """
    Post-processing and checks of apply for raster input.

    Here, "elev" and "transform" corresponds to user input, and are required to transform back the output that is
    composed of "applied_elev" and "out_transform".
    """

    # Ensure the dtype is OK
    applied_elev = applied_elev.astype("float32")

    # Set default dst_nodata
    if isinstance(elev, gu.Raster):
        nodata = elev.nodata
    else:
        nodata = raster._default_nodata(elev.dtype)

    # Resample the array on the original grid
    area_or_point = elev.area_or_point if isinstance(elev, gu.Raster) else None
    if resample:
        # TODO: Use this function for a translation only, for consistency with the rest of Coreg?
        #  (would require checking transform difference is only a translation)
        # applied_elev = _reproject_horizontal_shift_samecrs(raster_arr=applied_elev, src_transform=out_transform,
        #                                                    dst_transform=transform)

        # Reproject the DEM from its out_transform onto the transform
        applied_rst = gu.Raster.from_array(
            applied_elev,
            out_transform,
            crs=crs,
            nodata=nodata,
            area_or_point=area_or_point,
        )
        if not isinstance(elev, gu.Raster):
            match_rst = gu.Raster.from_array(elev, transform, crs=crs, nodata=nodata)
        else:
            match_rst = elev
        applied_rst = applied_rst.reproject(match_rst, resampling=resampling, silent=True)
        applied_elev = applied_rst.data
        # Now that the raster data is reprojected, the new out_transform is set as the original transform
        out_transform = transform

    # Calculate final mask
    final_mask = np.logical_or(~np.isfinite(applied_elev), applied_elev == nodata)

    # If the DEM was a masked_array, copy the mask to the new DEM
    if isinstance(elev, (np.ma.masked_array, gu.Raster)):
        applied_elev = np.ma.masked_array(applied_elev, mask=final_mask)  # type: ignore
    else:
        applied_elev[final_mask] = np.nan

    # If the input was a Raster, returns a Raster, else returns array and transform
    if isinstance(elev, gu.Raster):
        out_dem = elev.from_array(applied_elev, out_transform, crs, nodata=elev.nodata, area_or_point=area_or_point)
        return out_dem, out_transform
    else:
        return applied_elev, out_transform


def _postprocess_coreg_apply(
    elev: NDArrayf | gu.Raster | gpd.GeoDataFrame | PointCloudType,
    applied_elev: NDArrayf | gpd.GeoDataFrame,
    transform: affine.Affine,
    out_transform: affine.Affine,
    crs: rio.crs.CRS,
    resample: bool,
    resampling: rio.warp.Resampling | None = None,
) -> tuple[NDArrayf | gu.Raster | gpd.GeoDataFrame | gu.PointCloud, affine.Affine]:
    """
    Post-processing and checks of apply for any input.

    Here, "elev" and "transform" corresponds to user input, and are required to transform back the output that is
    composed of "applied_elev" and "out_transform".
    """

    # Define resampling
    resampling = resampling if isinstance(resampling, rio.warp.Resampling) else _resampling_method_from_str(resampling)

    # Distribute between raster and point apply methods
    if isinstance(applied_elev, np.ndarray):
        applied_elev, out_transform = _postprocess_coreg_apply_rst(
            elev=elev,
            applied_elev=applied_elev,
            transform=transform,
            crs=crs,
            out_transform=out_transform,
            resample=resample,
            resampling=resampling,
        )
    else:
        applied_elev = _postprocess_coreg_apply_pts(elev=elev, applied_elev=applied_elev)

    return applied_elev, out_transform


def _ols_fit(
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None,
    xdata: NDArrayf,
    ydata: NDArrayf,
    sigma: NDArrayf | None,
) -> tuple[NDArrayf, None]:
    """
    Solve a linear model with direct OLS via np.linalg.lstsq.

    A design matrix builder can normalize predictor coordinates before constructing poorly scaled columns. If the
    builder defines ``unnormalize_coeffs``, the fitted coefficients are converted back to the original coordinates.

    If design_matrix_func is None, xdata already contains the design matrix of shape (N, P).

    :param design_matrix_func: Callable that takes xdata and returns the design matrix (N, P).
    :param xdata: Predictor data passed to design_matrix_func.
    :param ydata: Observations to fit (N,).
    :param sigma: Optional per-observation standard deviations; used for weighted OLS.

    :returns: Tuple of (coefficients, None), mimicking the (popt, pcov) return of curve_fit.
    """
    # Build the linear system and apply optional inverse-standard-deviation weights
    design_matrix = xdata if design_matrix_func is None else design_matrix_func(xdata)
    if sigma is not None:
        inverse_sigma = 1.0 / sigma
        design_matrix = design_matrix * inverse_sigma[:, np.newaxis]
        ydata = ydata * inverse_sigma

    # Solve the system and restore coefficients from any internal coordinate normalization
    coeffs = np.linalg.lstsq(design_matrix, ydata, rcond=None)[0]
    if design_matrix_func is not None and hasattr(design_matrix_func, "unnormalize_coeffs"):
        coeffs = design_matrix_func.unnormalize_coeffs(coeffs)
    return coeffs, None


def _call_fit_optimizer(
    params_fit_or_bin: InFitOrBinDict,
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None,
    xdata: NDArrayf,
    ydata: NDArrayf,
    sigma: NDArrayf | None,
    **kwargs: Any,
) -> tuple[NDArrayf, Any]:
    """Fit observations with the optimizer selected when the coregistration was initialized."""

    fit_optimizer = params_fit_or_bin["fit_optimizer"]

    # Use the dedicated design matrix for a linear model
    if fit_optimizer == "ols":
        if design_matrix_func is None:
            raise ValueError("The 'ols' fit optimizer requires a design matrix function.")
        return _ols_fit(design_matrix_func, xdata, ydata, sigma)

    # Call user optimizers through the established curve_fit-compatible interface
    return fit_optimizer(
        f=params_fit_or_bin["fit_func"],
        xdata=xdata,
        ydata=ydata,
        sigma=sigma,
        absolute_sigma=True,
        **kwargs,
    )


@overload
def _bin_or_and_fit_nd(
    fit_or_bin: Literal["fit"],
    params_fit_or_bin: InFitOrBinDict,
    values: NDArrayf,
    bias_vars: None | dict[str, NDArrayf] = None,
    weights: None | NDArrayf = None,
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None = None,
    **kwargs: Any,
) -> tuple[None, tuple[NDArrayf, Any]]: ...


@overload
def _bin_or_and_fit_nd(
    fit_or_bin: Literal["bin"],
    params_fit_or_bin: InFitOrBinDict,
    values: NDArrayf,
    bias_vars: None | dict[str, NDArrayf] = None,
    weights: None | NDArrayf = None,
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, None]: ...


@overload
def _bin_or_and_fit_nd(
    fit_or_bin: Literal["bin_and_fit"],
    params_fit_or_bin: InFitOrBinDict,
    values: NDArrayf,
    bias_vars: None | dict[str, NDArrayf] = None,
    weights: None | NDArrayf = None,
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, tuple[NDArrayf, Any]]: ...


def _bin_or_and_fit_nd(
    fit_or_bin: Literal["fit", "bin", "bin_and_fit"],
    params_fit_or_bin: InFitOrBinDict,
    values: NDArrayf,
    bias_vars: None | dict[str, NDArrayf] = None,
    weights: None | NDArrayf = None,
    design_matrix_func: Callable[[NDArrayf], NDArrayf] | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame | None, tuple[NDArrayf, Any] | None]:
    """
    Generic binning and/or fitting method to model values along N variables for a coregistration/correction,
    used for all affine and bias-correction subclasses. Expects either 2D arrays for rasters, or 1D arrays for
    points.

    :param params_fit_or_bin: Dictionary of parameters for fitting and/or binning (bias variable names,
    optimizer, bin sizes, etc), see FitOrBinDict for details.
    :param values: Valid values to bin or fit.
    :param bias_vars: Auxiliary variables for certain bias correction classes, as raster or arrays.
    :param weights: Array of weights for the coregistration.
    :param design_matrix_func: Function that builds the design matrix when the selected optimizer is "ols".
    """

    if fit_or_bin is None:
        raise ValueError("This function should not be called for methods not supporting fit_or_bin logic.")

    # This is called by subclasses, so the bias_var should always be defined
    if bias_vars is None:
        raise ValueError("At least one `bias_var` should be passed to the fitting function, got None.")

    # Check number of variables
    nd = params_fit_or_bin["nd"]
    if nd is not None and len(bias_vars) != nd:
        raise ValueError(
            "A number of {} variable(s) has to be provided through the argument 'bias_vars', got {}.".format(
                nd, len(bias_vars)
            )
        )

    # If bias var names were explicitly passed at instantiation, check that they match the one from the dict
    if params_fit_or_bin["bias_var_names"] is not None:
        if not sorted(bias_vars.keys()) == sorted(params_fit_or_bin["bias_var_names"]):
            raise ValueError(
                "The keys of `bias_vars` do not match the `bias_var_names` defined during instantiation: {}.".format(
                    params_fit_or_bin["bias_var_names"]
                )
            )

    # Get number of variables
    nd = len(bias_vars)

    # Remove random_state if the selected optimizer does not accept it
    if fit_or_bin in ["fit", "bin_and_fit"]:
        fit_optimizer = params_fit_or_bin["fit_optimizer"]
        if fit_optimizer == "ols":
            kwargs.pop("random_state", None)
        else:
            fit_func_args = inspect.getfullargspec(fit_optimizer).args
            if "random_state" not in fit_func_args:
                kwargs.pop("random_state", None)

    # We need to sort the bin sizes in the same order as the bias variables if a dict is passed for bin_sizes
    if fit_or_bin in ["bin", "bin_and_fit"]:
        if isinstance(params_fit_or_bin["bin_sizes"], dict):
            var_order = list(bias_vars.keys())
            # Declare type to write integer or tuple to the variable
            bin_sizes: Any = tuple(params_fit_or_bin["bin_sizes"][var] for var in var_order)
        # Otherwise, write integer directly
        else:
            bin_sizes = params_fit_or_bin["bin_sizes"]

    # Option 1: Run fit and save optimized function parameters
    if fit_or_bin == "fit":
        logging.debug(
            "Estimating alignment along variables %s by fitting with function %s.",
            ", ".join(list(bias_vars.keys())),
            params_fit_or_bin["fit_func"].__name__,
        )

        xdata = np.array([var.flatten() for var in bias_vars.values()]).squeeze()
        ydata = values.flatten()
        sigma = weights.flatten() if weights is not None else None

        results = _call_fit_optimizer(
            params_fit_or_bin=params_fit_or_bin,
            design_matrix_func=design_matrix_func,
            xdata=xdata,
            ydata=ydata,
            sigma=sigma,
            **kwargs,
        )
        df = None

    # Option 2: Run binning and save dataframe of result
    elif fit_or_bin == "bin":
        logging.debug(
            "Estimating alignment along variables %s by binning with statistic %s.",
            ", ".join(list(bias_vars.keys())),
            params_fit_or_bin["bin_statistic"].__name__,
        )

        df = gu.stats.stats(
            {"bias": values},
            (params_fit_or_bin["bin_statistic"], "count"),
            by=bias_vars,
            bins=(
                dict.fromkeys(bias_vars, bin_sizes)
                if isinstance(bin_sizes, (int, np.integer))
                else dict(zip(bias_vars, bin_sizes))
            ),
            observed=False,
        )
        results = None

    # Option 3: Run binning, then fitting, and save both results
    else:
        logging.debug(
            "Estimating alignment along variables %s by binning with statistic %s and then fitting with function %s.",
            ", ".join(list(bias_vars.keys())),
            params_fit_or_bin["bin_statistic"].__name__,
            params_fit_or_bin["fit_func"].__name__,
        )

        df = gu.stats.stats(
            {"bias": values},
            (params_fit_or_bin["bin_statistic"], "count"),
            by=bias_vars,
            bins=(
                dict.fromkeys(bias_vars, bin_sizes)
                if isinstance(bin_sizes, (int, np.integer))
                else dict(zip(bias_vars, bin_sizes))
            ),
            observed=False,
        )

        # Now, we need to pass this new data to the fitting function and optimizer
        # Read the predictor centres and bias statistic from GeoUtils labelled groups
        new_vars = [pd.IntervalIndex(df.index.get_level_values(name)).mid.values for name in bias_vars]
        new_diff = df[("bias", params_fit_or_bin["bin_statistic"].__name__)].values
        # TODO: pass a new sigma based on "count" and original sigma (and correlation?)?
        #  sigma values would have to be binned above also

        # Valid values for the binning output
        ind_valid = np.logical_and.reduce((np.isfinite(new_diff), *(np.isfinite(var) for var in new_vars)))

        if np.all(~ind_valid):
            raise ValueError("Only NaN values after binning, did you pass the right bin edges?")

        xdata_bin = np.array([var[ind_valid].flatten() for var in new_vars]).squeeze()
        ydata_bin = new_diff[ind_valid].flatten()
        sigma_bin = weights[ind_valid].flatten() if weights is not None else None

        results = _call_fit_optimizer(
            params_fit_or_bin=params_fit_or_bin,
            design_matrix_func=design_matrix_func,
            xdata=xdata_bin,
            ydata=ydata_bin,
            sigma=sigma_bin,
            **kwargs,
        )
    logging.debug("%dD bias estimated.", nd)

    return df, results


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

    # Invert matrix if required
    if invert:
        matrix = invert_matrix(matrix)

    # First, get 4xN array, adding a column of ones for translations during matrix multiplication
    points = np.vstack([x, y, z, np.ones(len(x))])

    # Temporarily subtract centroid coordinates
    if centroid is not None:
        points[:3, :] -= np.array(centroid)[:, None]

    # Transform using matrix multiplication, and get only the first three columns
    transformed_points = (matrix @ points)[:3, :]

    # Add back centroid coordinates
    if centroid is not None:
        transformed_points += np.array(centroid)[:, None]

    return transformed_points[0, :], transformed_points[1, :], transformed_points[2, :]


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


def _iterate_affine_regrid_small_rotations(
    dem: NDArrayf,
    transform: rio.transform.Affine,
    matrix: NDArrayf,
    centroid: tuple[float, float, float] | None = None,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
) -> tuple[NDArrayf, rio.transform.Affine]:
    """
    Iterative process to find the best reprojection of affine transformation for small rotations.

    Faster than regridding point cloud by triangulation of points (for instance with scipy.interpolate.griddata).
    """

    # Convert DEM to elevation point cloud, keeping all exact grid coordinates X/Y even for NaNs
    dem_rst = gu.Raster.from_array(dem, transform=transform, crs=None, nodata=99999)
    epc = dem_rst.to_pointcloud(data_column_name="z", skip_nodata=False).ds

    # Exact affine transform of elevation point cloud (which yields irregular coordinates in 2D)
    tz0 = _apply_matrix_pts_arr(
        x=epc.geometry.x.values, y=epc.geometry.y.values, z=epc.z.values, matrix=matrix, centroid=centroid
    )[2]

    # We need to find the elevation Z of a transformed DEM at the exact grid coordinates X,Y
    # Which means we need to find coordinates X',Y',Z' of the original DEM that, after the exact affine transform,
    # fall exactly on regular X,Y coordinates

    # 1/ The elevation of the original DEM, Z', is simply a 2D interpolator function of X',Y' (bilinear, typically)
    # (We create the interpolator only once here for computational speed, instead of using Raster.interp_points)
    xycoords = dem_rst.coords(grid=False)
    z_interp = scipy.interpolate.RegularGridInterpolator(
        points=(np.flip(xycoords[1], axis=0), xycoords[0]), values=dem, method=resampling, bounds_error=False
    )

    # 2/ As a first guess of a transformed DEM elevation Z near the grid coordinates, we initialize with the elevations
    # of the nearest point from the transformed elevation point cloud

    # OLD METHOD
    # (Longest step computationally)
    # with warnings.catch_warnings():
    #     warnings.filterwarnings("ignore", category=UserWarning, message="Geometry is in a geographic CRS.*")
    #     nearest = gpd.sjoin_nearest(epc, trans_epc)
    #
    # # In case several points are found at exactly the same distance, take the mean of their elevations
    # new_z = nearest.groupby(by=nearest.index)["z_left"].mean().values

    # NEW METHOD: Use the transformed elevation instead of searching for a nearest neighbour,
    # is close enough for small rotations! (and only creates a couple more iterations instead of a full search)
    new_z = tz0

    # 3/ We then iterate between two steps until convergence:
    # a/ Use the Z guess to derive invert affine transform X',Y' coordinates for the original DEM,
    # b/ Interpolate Z' at new coordinates X',Y' on the original DEM, and apply affine transform to get updated Z guess

    # Start with full array of X/Y regular coordinates (subset during iterations to improve computational efficiency)
    x = epc.geometry.x.values
    y = epc.geometry.y.values

    # Initialize output z array, and array to store points that have converged
    zfinal = np.ones(len(x), dtype=dem.dtype)
    ind_converged = np.zeros(len(x), dtype=bool)

    # For small rotations, and large DEMs (elevation range smaller than the DEM extent), this converges fast
    max_niter = 20  # Maximum iteration number
    niter_check = 5  # Number of iterations between residual checks
    tolerance = 10 ** (-4)  # Tolerance in X/Y relative to resolution of X/Y
    res_x = dem_rst.res[0]  # Resolution in X
    res_y = dem_rst.res[1]  # Resolution in Y
    niter = 1  # Starting iteration
    while niter < max_niter:
        # Invert X,Y (exact grid coordinates) with Z guess to find X',Y' coordinates on original DEM
        tx, ty = _apply_matrix_pts_arr(x=x, y=y, z=new_z, matrix=matrix, invert=True, centroid=centroid)[:2]

        # Interpolate original DEM at X', Y' to get Z', and convert to point cloud
        tz = z_interp((ty, tx))

        # Transform to see if we fall back on our feet (on the regular grid), or if we need to iterate more
        x0, y0, z0 = _apply_matrix_pts_arr(x=tx, y=ty, z=tz, matrix=matrix, centroid=centroid)

        # Only check residuals after first iteration (to remove NaNs) then every 5 iterations to reduce computing time
        if niter == 1 or niter == niter_check:
            # Compute difference between exact grid coordinates and current coordinates, and stop if tolerance reached
            diff_x = x0 - x
            diff_y = y0 - y

            logging.debug(
                "Residual check at iteration number %d:\n    Mean diff x: %f\n    Mean diff y: %f",
                niter,
                np.nanmean(np.abs(diff_x)),
                np.nanmean(np.abs(diff_y)),
            )

            # Get index of points below tolerance in both X/Y for this subsample (all points before convergence update)
            # Nodata values are considered having converged
            subind_diff_x = np.logical_or(np.abs(diff_x) < (tolerance * res_x), ~np.isfinite(diff_x))
            subind_diff_y = np.logical_or(np.abs(diff_y) < (tolerance * res_y), ~np.isfinite(diff_y))
            subind_converged = np.logical_and(subind_diff_x, subind_diff_y)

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
    epc.z = zfinal  # We just replace the Z of the original grid to ensure exact coordinates
    transformed_dem = dem_rst.from_pointcloud_regular(
        epc, transform=transform, shape=dem.shape, data_column_name="z", nodata=-99999
    )

    return transformed_dem.data.filled(np.nan), transform


def _apply_matrix_rst(
    dem: NDArrayf,
    transform: rio.transform.Affine,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
    force_regrid_method: Literal["iterative", "griddata"] | None = None,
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
    :param resampling: Point interpolation method, one of 'nearest', 'linear', 'cubic', or 'quintic'. For more
    information, see scipy.ndimage.map_coordinates and scipy.interpolate.interpn. Default is linear.
    :param force_regrid_method: Force re-gridding method to convert 3D point cloud to 2.5 DEM, only for testing.

    :returns: Transformed DEM, Transform.
    """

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
    if np.array_equal(shift_z_only_matrix, matrix) and force_regrid_method is None:
        return dem + matrix[2, 3], transform

    # 2/ Check if the matrix contains only translations, in that case only shift the DEM only by translation
    if np.array_equal(shift_only_matrix, matrix) and force_regrid_method is None:
        new_transform = _translate(transform, xoff=matrix[0, 3], yoff=matrix[1, 3])
        return dem + matrix[2, 3], new_transform

    # 3/ If matrix contains only small rotations (less than 20 degrees), use the fast iterative reprojection
    rotations = translations_rotations_from_matrix(matrix)[3:]
    if all(np.abs(rot) < 20 for rot in rotations) and force_regrid_method is None or force_regrid_method == "iterative":
        new_dem, transform = _iterate_affine_regrid_small_rotations(
            dem=dem, transform=transform, matrix=matrix, centroid=centroid, resampling=resampling
        )
        return new_dem, transform

    # 4/ Otherwise, use a delauney triangulation interpolation of the transformed point cloud
    # Convert DEM to elevation point cloud, keeping all exact grid coordinates X/Y even for NaNs
    dem_rst = gu.Raster.from_array(dem, transform=transform, crs=None, nodata=99999)
    epc = dem_rst.to_pointcloud(data_column_name="z").ds
    trans_epc = _apply_matrix_pts(epc, matrix=matrix, centroid=centroid)

    new_dem = _grid_pointcloud(trans_epc, grid_coords=dem_rst.coords(grid=False), data_name="z", resampling=resampling)[
        0
    ]

    return new_dem, transform


@overload
def _reproject_horizontal_shift_samecrs(
    raster_arr: NDArrayf,
    src_transform: rio.transform.Affine,
    dst_transform: rio.transform.Affine = None,
    *,
    return_interpolator: Literal[False] = False,
    resampling: Literal["nearest", "linear", "cubic", "quintic", "slinear", "pchip", "splinef2d"] = "linear",
    area_or_point: Literal["Area", "Point"] | None = "Area",
) -> NDArrayf: ...


@overload
def _reproject_horizontal_shift_samecrs(
    raster_arr: NDArrayf,
    src_transform: rio.transform.Affine,
    dst_transform: rio.transform.Affine = None,
    *,
    return_interpolator: Literal[True],
    resampling: Literal["nearest", "linear", "cubic", "quintic", "slinear", "pchip", "splinef2d"] = "linear",
    area_or_point: Literal["Area", "Point"] | None = "Area",
) -> Callable[[tuple[NDArrayf, NDArrayf]], NDArrayf]: ...


def _reproject_horizontal_shift_samecrs(
    raster_arr: NDArrayf,
    src_transform: rio.transform.Affine,
    dst_transform: rio.transform.Affine = None,
    return_interpolator: bool = False,
    resampling: Literal["nearest", "linear", "cubic", "quintic", "slinear", "pchip", "splinef2d"] = "linear",
    area_or_point: Literal["Area", "Point"] | None = "Area",
) -> NDArrayf | Callable[[tuple[NDArrayf, NDArrayf]], NDArrayf]:
    """
    Reproject a raster only for a horizontal shift (transform update) in the same CRS.

    This function exists independently of Raster.reproject() because Rasterio has unexplained reprojection issues
    that can create non-negligible sub-pixel shifts that should be crucially avoided for coregistration.
    See https://github.com/rasterio/rasterio/issues/2052#issuecomment-2078732477.

    Here we use SciPy interpolation instead, modified for nodata propagation in geoutils.interp_points().
    """

    # Preserve the continuous linear interpolator used by iterative coregistration
    if return_interpolator and resampling == "linear" and src_transform.b == 0 and src_transform.d == 0:
        x, y = _coords(transform=src_transform, shape=raster_arr.shape, grid=False)
        values = np.ma.filled(raster_arr, np.nan) if np.ma.isMaskedArray(raster_arr) else raster_arr
        return _interpn_interpolator((np.flip(y), x), values, method="linear")

    # Reproject the raster relative to its pixel centers
    if not return_interpolator:
        coords_dst = _coords(transform=dst_transform, shape=raster_arr.shape)
        # Flatten the arrays (only 1D supported in rowcol/xy after Rasterio 1.4)
        coords_dst = (coords_dst[0].ravel(), coords_dst[1].ravel())
    # If we just want the interpolator, we don't need to coordinates of destination points
    else:
        coords_dst = None

    output = _interp_points_base(
        array=raster_arr,
        transform=src_transform,
        points=coords_dst,
        method=resampling,
        return_interpolator=return_interpolator,
    )

    # Reshape output
    if coords_dst is not None:
        output = output.reshape(np.shape(raster_arr))

    return output


@overload
def apply_matrix(
    elev: NDArrayf,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
    transform: rio.transform.Affine = None,
    z_name: str = "z",
    **kwargs: Any,
) -> tuple[NDArrayf, affine.Affine]: ...


@overload
def apply_matrix(
    elev: gu.Raster | gpd.GeoDataFrame,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
    transform: rio.transform.Affine = None,
    z_name: str = "z",
    **kwargs: Any,
) -> gu.Raster | gpd.GeoDataFrame: ...


def apply_matrix(
    elev: gu.Raster | NDArrayf | gpd.GeoDataFrame,
    matrix: NDArrayf,
    invert: bool = False,
    centroid: tuple[float, float, float] | None = None,
    resample: bool = True,
    resampling: Literal["nearest", "linear", "cubic", "quintic"] = "linear",
    transform: rio.transform.Affine = None,
    z_name: str = "z",
    **kwargs: Any,
) -> tuple[NDArrayf, affine.Affine] | gu.Raster | gpd.GeoDataFrame:
    """
    Apply a 3D affine transformation matrix to a 3D elevation point cloud or 2.5D DEM.

    For an elevation point cloud, the transformation is exact.

    For a DEM, it requires re-gridding because the affine-transformed point cloud of the DEM does not fall onto a
    regular grid anymore (except if the affine transformation only has translations). For this, this function uses the
    three following methods:

    1. For transformations with only translations, the transform is updated and vertical shift added to the array,

    2. For transformations with a small rotation (20 degrees or less for all axes), this function maps which 2D
    point coordinates will fall back exactly onto the original DEM grid coordinates after affine transformation by
    searching iteratively using the invert affine transformation and 2D point regular-grid interpolation on the
    original DEM (see geoutils.Raster.interp_points, or scipy.interpolate.interpn),

    3. For transformations with large rotations (20 degrees or more), scipy.interpolate.griddata is used to
    re-grid the irregular affine-transformed 3D point cloud using Delauney triangulation interpolation (slower).

    :param elev: Elevation point cloud or DEM to transform, either a 2D array (requires transform) or
        geodataframe (requires z_name).
    :param matrix: Affine (4x4) transformation matrix to apply to the DEM.
    :param invert: Whether to invert the transformation matrix.
    :param centroid: The X/Y/Z transformation centroid. Irrelevant for pure translations.
        Defaults to the midpoint (Z=0).
    :param resample: (For translations) If set to True, will resample output on the translated grid to match the input
        transform. Otherwise, only the transform will be updated and no resampling is done.
    :param resampling: Point interpolation method, one of 'nearest', 'linear', 'cubic', or 'quintic'. For more
        information, see scipy.ndimage.map_coordinates and scipy.interpolate.interpn. Default is linear.
    :param transform: Geotransform of the DEM, only for DEM passed as 2D array.
    :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.
    :param kwargs: Keywords passed to _apply_matrix_rst for testing.

    :return: Affine transformed elevation point cloud or DEM.
    """

    # Apply matrix to elevation point cloud
    if isinstance(elev, gpd.GeoDataFrame):
        return _apply_matrix_pts(epc=elev, matrix=matrix, invert=invert, centroid=centroid, z_name=z_name)
    # Or apply matrix to raster (often requires re-gridding)
    else:
        # First, we apply the affine matrix for the array/transform
        if isinstance(elev, gu.Raster):
            transform = elev.transform
            dem = elev.data.filled(np.nan)
        else:
            dem = elev
        applied_dem, out_transform = _apply_matrix_rst(
            dem=dem,
            transform=transform,
            matrix=matrix,
            invert=invert,
            centroid=centroid,
            resampling=resampling,
            **kwargs,
        )

        # Then, if resample is True, we reproject the DEM from its out_transform onto the transform
        if resample:
            applied_dem = _reproject_horizontal_shift_samecrs(
                applied_dem, src_transform=out_transform, dst_transform=transform, resampling=resampling
            )
            out_transform = transform

        # We return a raster if input was a raster
        if isinstance(elev, gu.Raster):
            applied_dem = gu.Raster.from_array(
                applied_dem,
                out_transform,
                elev.crs,
                elev.nodata,
                area_or_point=elev.area_or_point,
            )
            return applied_dem
        return applied_dem, out_transform


###########################################
# Generic coregistration processing classes
###########################################


class NotImplementedCoregFit(NotImplementedError):
    """
    Error subclass for not implemented coregistration fit methods; mainly to differentiate with NotImplementedError
    """


class NotImplementedCoregApply(NotImplementedError):
    """
    Error subclass for not implemented coregistration fit methods; mainly to differentiate with NotImplementedError
    """


class InRandomDict(TypedDict, total=False):
    """Keys and types of inputs associated with randomization and subsampling."""

    # Subsample size input by user
    subsample: int | float
    # Random state (for subsampling, but also possibly for some fitting methods)
    random_state: int | np.random.Generator | None


class OutRandomDict(TypedDict, total=False):
    """Keys and types of outputs associated with randomization and subsampling."""

    # Final subsample size available from valid data
    subsample_final: int


class InFitOrBinDict(TypedDict, total=False):
    """Keys and types of inputs associated with binning and/or fitting."""

    # Whether to fit, bin or bin then fit
    fit_or_bin: Literal["fit", "bin", "bin_and_fit"]

    # Fit parameters: function to fit and optimizer
    fit_func: Callable[..., NDArrayf]
    fit_optimizer: Callable[..., tuple[NDArrayf, Any]] | Literal["ols"]

    # For a minimization problem
    fit_minimizer: Callable[..., Any] | Literal["ols"] | Literal["lsq_approx"]
    fit_loss_func: Callable[[NDArrayf], np.floating[Any]] | str

    # Bin parameters: bin sizes, statistic and apply method
    bin_sizes: (
        int | dict[str, int | float | Iterable[int | float] | NDArrayf | tuple[NDArrayf, Any] | list[int | float]]
    )
    bin_statistic: Callable[[NDArrayf], np.floating[Any]]
    bin_apply_method: Literal["linear", "per_bin"]
    # Name of variables, and number of dimensions
    bias_var_names: list[str] | None
    nd: int | None

    # Whether to trim residuals, and related parameters
    trim_residuals: bool
    # Trimming statistics and coverage (always symmetric)
    trim_central_statistic: Callable[[NDArrayf], np.floating[Any]]
    trim_spread_statistic: Callable[[NDArrayf], np.floating[Any]]
    trim_spread_coverage: float | int
    # Whether to trim the residuals iteratively until trimming is over
    trim_iterative: bool


class OutFitOrBinDict(TypedDict, total=False):
    """Keys and types of outputs associated with binning and/or fitting."""

    # Optimized parameters for fitted function, and its error
    fit_params: NDArrayf
    fit_perr: NDArrayf
    fit_pcov: NDArrayf
    # Binning dataframe
    bin_dataframe: pd.DataFrame


class InIterativeDict(TypedDict, total=False):
    """Keys and types of inputs associated with iterative methods."""

    # Maximum number of iterations
    max_iterations: int
    # Tolerance at which to stop algorithm (unit specified in method)
    tolerance_translation: float | None
    tolerance_rotation: float | None
    tolerance_objective_func: float | None


class OutIterativeDict(TypedDict, total=False):
    """Keys and types of outputs associated with iterative methods."""

    # Iteration at which the algorithm stopped
    last_iteration: int
    # Statistics (often offsets) compared to tolerances at each iteration
    iteration_stats: pd.DataFrame
    # Whether the final iteration satisfied all stopping tolerances
    converged: bool


class InSpecificDict(TypedDict, total=False):
    """Keys and types of inputs associated with specific methods."""

    # (Using TerrainBias) Selected terrain attribute
    terrain_attribute: str
    # (Using DirectionalBias) Angle for directional correction
    angle: float
    # (Using Deramp) Polynomial order selected for deramping
    poly_order: int

    # (Using ICP) Method type to compute 3D distances
    icp_method: Literal["point-to-point", "point-to-plane"]
    # (Using ICP) Picky selection of closest pairs
    icp_picky: bool

    # (Using CPD) Weight for outlier removal
    cpd_weight: float | int
    # (Using CPD) Use local surface geometry method
    cpd_lsg: bool
    # (Using CPD) Use kNN to speed up E-step
    cpd_estep_knearest: int | None

    # (Using ICP or CPD or other point-point registration)
    sampling_strategy: Literal["independent", "same_xy", "iterative_same_xy"]


class OutSpecificDict(TypedDict, total=False):
    """Keys and types of outputs associated with specific methods."""

    # (Using multi-order polynomial fit) Best performing polynomial order
    best_poly_order: int
    # (Using multi-frequency sum of sinusoids fit) Best performing number of frequencies
    best_nb_sin_freq: int


class InAffineDict(TypedDict, total=False):
    """Keys and types of inputs associated with affine methods."""

    # Estimated initial shift (z currently always equal to zero)
    initial_shift: tuple[float | int, float | int] | tuple[float | int, float | int, float | int] | None
    # Vertical shift reduction function for methods focusing on translation coregistration
    vshift_reduc_func: Callable[[NDArrayf], np.floating[Any]]
    # Vertical shift activated
    apply_vshift: bool
    # Apply coregistration method only for translations
    only_translation: bool
    # Standardize input data for numerics
    standardize: bool
    # Linearize the rotation during optimization (if available)
    linearized: bool
    # Assign anisotropic weights based on X/Y/Z axis to account for unit differences
    anisotropic: Literal["xy_vs_z", "per_axis"] | None


class OutAffineDict(TypedDict, total=False):
    """Keys and types of outputs associated with affine methods."""

    # Output common to all affine transforms
    centroid: tuple[float, float, float]
    matrix: NDArrayf

    # For translation methods
    shift_x: float
    shift_y: float
    shift_z: float


class InputCoregDict(TypedDict, total=False):
    random: InRandomDict
    fitorbin: InFitOrBinDict
    iterative: InIterativeDict
    specific: InSpecificDict
    affine: InAffineDict


class OutputCoregDict(TypedDict, total=False):
    random: OutRandomDict
    fitorbin: OutFitOrBinDict
    iterative: OutIterativeDict
    specific: OutSpecificDict
    affine: OutAffineDict


class CoregDict(TypedDict, total=False):
    """
    Defining the type of each possible key in the metadata dictionary of Coreg classes.
    The parameter total=False means that the key are not required. In the recent PEP 655 (
    https://peps.python.org/pep-0655/) there is an easy way to specific Required or NotRequired for each key, if we
    want to change this in the future.
    """

    # For a classic coregistration
    inputs: InputCoregDict
    outputs: OutputCoregDict

    # For pipelines and blocks
    # TODO: Move out to separate TypedDict?
    step_meta: list[Any]
    pipeline: list[Any]


CoregType = TypeVar("CoregType", bound="Coreg")

PYTHON_TO_NUMPY = {
    float: np.floating,
    int: np.integer,
    complex: np.complexfloating,
    bool: np.bool_,
}


def validate_typed_dict(data: dict[Any, Any], typed_dict: type) -> bool:
    """
    Validate a dict data in comparison to a TypeDict typed_dict
    :param data: dict to check
    :param typed_dict: TypeDict to fit
    :return: if the dict correspond to the typed_dict or not
    """
    # Get all inputs in the dict and their type
    hints = get_type_hints(typed_dict)

    # Checks the type for each input if it exists in data
    for key, expected_type in hints.items():
        if key in data:
            # Stop the verification if type error
            if not _check_type(data[key], expected_type):
                raise TypeError(
                    f"Argument '{key}' invalid, must be a {string_format_type(expected_type)}, "
                    f"got {data[key]!r} ({type(data[key]).__name__})"
                )
    return True


def _check_type(value: Any, expected_type: Any) -> bool:
    """
    Validate if a value correspond to an expected_type
    :param value: value to check
    :param expected_type: TypeDict to fit
    :return: if the value correspond to the expected_type or not
    """

    # Any accepts everything
    if expected_type is Any:
        return True

    origin_type = get_origin(expected_type) or expected_type
    args = get_args(expected_type)

    # Get type of expected_type
    if origin_type in (Callable, collections.abc.Callable):
        return callable(value)

    # Expected type is a union of different types, iterate over them
    if origin_type in (Union, UnionType):
        return any(_check_type(value, arg) for arg in args)

    # Expected type need to be a Literal
    if origin_type is Literal:
        return value in args

    """def numpy_to_type(t):
        mapping = {
            np.floating: float,
            np.integer: int,
            np.complexfloating: complex,
            np.bool_: bool,
        }
        return mapping.get(t, t)"""

    import numpy as np

    def get_corresponging_type(t: type) -> type:
        if t in PYTHON_TO_NUMPY:
            return PYTHON_TO_NUMPY.get(t, t)
        else:
            return {value: key for key, value in PYTHON_TO_NUMPY.items()}.get(t, t)

    # Expected type need to be a list
    if origin_type is list:
        if isinstance(value, np.ndarray):
            value = value.tolist()

        if not isinstance(value, list):
            return False

        if not args:
            return True

        return all(_check_type(item, args[0]) for item in value)

    if sys.version_info.minor >= 9:
        from numpy.typing import NDArray

        if origin_type is NDArray:
            args = get_args(expected_type)
            return isinstance(value, (list, np.ndarray)) and all(_check_type(v, get_origin(args[0])) for v in value)

    # Expected type need to be a tuple
    if origin_type is tuple:
        if not args:
            return True
        return (
            isinstance(value, tuple) and len(args) == len(value) and all(_check_type(v, t) for v, t in zip(value, args))
        )

    # Expected type need to be an Iterable
    if origin_type is collections.abc.Iterable:
        args = get_args(expected_type)
        return isinstance(value, collections.abc.Iterator) and all(_check_type(v, args) for v in value)

    # Expected type need to be another dict
    if origin_type is dict:
        if not isinstance(value, dict):
            return False
        if not args:
            return True

        key_type, val_type = args
        return all(_check_type(k, key_type) and _check_type(v, val_type) for k, v in value.items())

    # Expected type need to be another dict
    if isinstance(expected_type, type) and hasattr(expected_type, "__annotations__") and isinstance(value, dict):
        return validate_typed_dict(value, expected_type)

    # Expected type need to be a ndarray
    if origin_type is np.ndarray:
        if not isinstance(value, (list, np.ndarray)):
            return False
        if not isinstance(value, np.ndarray):
            value = np.array(value)
        return np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating)

    return (
        isinstance(value, expected_type)
        or isinstance(value, get_corresponging_type(expected_type))
        or type(value) is expected_type
    )


def string_format_type(expected_type: tuple[Any, ...]) -> str:
    """
    Return expected_type in a understable string format
    :param expected_type: TypeDict to fit
    :return: string
    """
    origin_type = get_origin(expected_type)

    if origin_type in (Union, UnionType):
        return " or ".join(string_format_type(t) for t in get_args(expected_type))

    if origin_type is list:
        return f"list of {string_format_type(get_args(expected_type)[0])}"

    if origin_type is dict:
        key_t, val_t = get_args(expected_type)
        return f"dict[{string_format_type(key_t)}, {string_format_type(val_t)}]"

    if origin_type is tuple:
        return f"({', '.join(string_format_type(t) for t in get_args(expected_type))})"

    if origin_type is Literal:
        return f"one of these values {get_args(expected_type)}"

    if origin_type in (Callable, collections.abc.Callable):
        return "function (callable)"

    if hasattr(expected_type, "__name__"):
        return expected_type.__name__

    return str(expected_type)


class Coreg:
    """
    Generic co-registration processing class.

    Used to implement methods common to all processing steps (rigid alignment, bias corrections, filtering).
    Those are: instantiation, copying and addition (which casts to a Pipeline object).

    Made to be subclassed.
    """

    _fit_called: bool = False  # Flag to check if the .fit() method has been called.
    _is_affine: bool | None = None
    _is_translation: bool | None = None
    _needs_vars: bool = False
    _fit_linear: bool = False
    _design_matrix_func: Callable[[NDArrayf], NDArrayf] | None = None
    _meta: CoregDict

    def __init__(self, meta: dict[str, Any] | None = None) -> None:
        """Instantiate a generic processing step method."""

        # Automatically sort input keys into their appropriate nested level using only the TypedDicts defined
        # above which make up the CoregDict altogether
        dict_meta = CoregDict(inputs={}, outputs={})
        if meta is not None:
            meta = meta.copy()

            # Resolve the default once so metadata and info() expose the optimizer that will run
            if (
                meta.get("fit_or_bin") in ["fit", "bin_and_fit"]
                and "fit_optimizer" in meta
                and meta["fit_optimizer"] is None
            ):
                meta["fit_optimizer"] = "ols" if self._fit_linear else scipy.optimize.curve_fit

            # First, we get the typed dictionary keys ("random", "fitorbin", etc),
            # this is a typing class so requires to get its keys in __annotations__
            list_input_levels = list(InputCoregDict.__annotations__.keys())
            # Then the list of keys per level, getting the nested class value for each key (via __forward_arg__)
            keys_per_level = [
                list(globals()[InputCoregDict.__annotations__[lv].__forward_arg__].__annotations__.keys())
                for lv in list_input_levels
            ]

            # Join all keys for input check
            all_keys = [k for lv in keys_per_level for k in lv]
            for k in meta.keys():
                if k not in all_keys:
                    raise ValueError(
                        f"Coregistration metadata key {k} is not supported. Should be one of {', '.join(all_keys)}"
                    )

            # Add keys to inputs
            for k, v in meta.items():
                for i, lv in enumerate(list_input_levels):
                    # If level does not exist, create it
                    if lv not in dict_meta["inputs"]:
                        dict_meta["inputs"].update({lv: {}})  # type: ignore
                    # If key exist, write and continue
                    if k in keys_per_level[i]:
                        dict_meta["inputs"][lv][k] = v  # type: ignore
                        continue

        validate_typed_dict(dict_meta, CoregDict)  # type: ignore

        self._meta: CoregDict = dict_meta

    def copy(self: CoregType) -> CoregType:
        """Return an identical copy of the class."""
        new_coreg = self.__new__(type(self))

        # Need a deepcopy for dictionaries, or it would just point towards the copied coreg
        new_coreg.__dict__ = {key: copy.deepcopy(value) for key, value in self.__dict__.items()}

        return new_coreg

    def __add__(self, other: CoregType) -> CoregPipeline:
        """Return a pipeline consisting of self and the other processing function."""

        from xdem.coreg.pipeline import (
            CoregPipeline,  # Local import to avoid circularity
        )

        if not isinstance(other, Coreg):
            raise ValueError(f"Incompatible add type: {type(other)}. Expected 'Coreg' subclass")

        return CoregPipeline([self, other])

    @property
    def is_affine(self) -> bool:
        """Check if the transform be explained by a 3D affine transform."""
        # _is_affine is found by seeing if to_matrix() raises an error.
        # If this hasn't been done yet, it will be None
        if self._is_affine is None:
            try:  # See if to_matrix() raises an error.
                self.to_matrix()
                self._is_affine = True
            except (AttributeError, ValueError, NotImplementedError):
                self._is_affine = False

        return self._is_affine

    @property
    def is_translation(self) -> bool | None:
        # If matrix exists in keys, or can be derived from to_matrix(), we conclude
        if "matrix" in self._meta["outputs"]["affine"].keys():
            matrix = self._meta["outputs"]["affine"]["matrix"]
        else:
            try:
                matrix = self.to_matrix()
            # Otherwise we can't yet and return None
            except (AttributeError, ValueError, NotImplementedError):
                self._is_translation = None
                return None

        # If the 3x3 rotation sub-matrix is the identity matrix, we have a translation
        return np.allclose(matrix[:3, :3], np.diag(np.ones(3)), rtol=10e-3)

    @property
    def meta(self) -> CoregDict:
        """Metadata dictionary of the coregistration."""

        return self._meta

    @overload
    def info(self, as_str: Literal[False] = ...) -> None: ...

    @overload
    def info(self, as_str: Literal[True]) -> str: ...

    def info(self, as_str: bool = False) -> None | str:
        """Summarize information about this coregistration."""

        # Define max tabulation: longest name + 2 spaces
        tab = np.max([len(v) for v in dict_key_to_str.values()]) + 2

        # Get list of existing deepest level keys in this coreg metadata
        def recursive_items(dictionary: Mapping[str, Any]) -> Iterable[tuple[str, Any]]:
            for key, value in dictionary.items():
                if type(value) is dict:
                    yield from recursive_items(value)
                else:
                    yield (key, value)

        existing_deep_keys = [k for k, v in recursive_items(self._meta)]

        # Formatting function for key values, rounding up digits for numbers and returning function names
        def format_coregdict_values(val: Any, tab: int) -> str:
            """
            Format coregdict values for printing.

            :param val: Input value.
            :param tab: Tabulation (if value is printed on multiple lines).

            :return: String representing input value.
            """

            # Function to get decimal to round to a certain number of digits relative to magnitude, for floating numbers
            def dec_round_to_n(x: float | np.floating[Any], n: int) -> int:
                return -int(np.floor(np.log10(np.abs(x)))) + (n - 1)

            # Different formatting to string depending on key value type
            if isinstance(val, (float, np.floating)):
                if np.isfinite(val):
                    str_val = str(round(val, dec_round_to_n(val, 3)))
                else:
                    str_val = str(val)
            elif isinstance(val, np.ndarray):
                min_val = np.min(val)
                str_val = str(np.round(val, decimals=dec_round_to_n(min_val, 3)))
            elif callable(val):
                str_val = val.__name__
            else:
                str_val = str(val)

            # Add tabulation if string has a return to line
            if "\n" in str_val:
                str_val = "\n".ljust(tab).join(str_val.split("\n"))

            return str_val

        # Sublevels of metadata to show
        sublevels = {
            "random": "Randomization",
            "fitorbin": "Fitting and binning",
            "affine": "Affine",
            "iterative": "Iterative",
            "specific": "Specific",
        }

        header_str = [
            "Generic coregistration information \n",
            f"  Method:       {self.__class__.__name__} \n",
            f"  Is affine?    {self.is_affine} \n",
            f"  Fit called?   {self._fit_called} \n",
        ]

        # Add lines for inputs
        inputs_str = [
            "Inputs\n",
        ]
        for lk, lv in sublevels.items():
            if lk in self._meta["inputs"].keys():
                existing_level_keys = [
                    (k, v)
                    for k, v in self._meta["inputs"][lk].items()  # type: ignore
                    if k in existing_deep_keys
                ]
                if len(existing_level_keys) > 0:
                    inputs_str += [f"  {lv}\n"]
                    inputs_str += [
                        f"    {dict_key_to_str[k]}:".ljust(tab) + f"{format_coregdict_values(v, tab)}\n"
                        for k, v in existing_level_keys
                    ]

        # And for outputs
        outputs_str = ["Outputs\n"]
        # If dict not empty
        if self._meta["outputs"]:
            for lk, lv in sublevels.items():
                if lk in self._meta["outputs"].keys():
                    existing_level_keys = [
                        (k, v)
                        for k, v in self._meta["outputs"][lk].items()  # type: ignore
                        if k in existing_deep_keys
                    ]
                    if len(existing_level_keys) > 0:
                        outputs_str += [f"  {lv}\n"]
                        outputs_str += [
                            f"    {dict_key_to_str[k]}:".ljust(tab) + f"{format_coregdict_values(v, tab)}\n"
                            for k, v in existing_level_keys
                        ]
        elif not self._fit_called:
            outputs_str += ["  None yet (fit not called)"]
        # Not sure this case can happen, but just in case
        else:
            outputs_str += ["  None"]

        # Combine into final string
        final_str = header_str + inputs_str + outputs_str

        # Return as string or print (default)
        if as_str:
            return "".join(final_str)
        else:
            print("".join(final_str))
            return None

    def fit(
        self: CoregType,
        reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        to_be_aligned_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        inlier_mask: NDArrayb | Raster | None = None,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        weights: NDArrayf | None = None,
        subsample: float | int | None = None,
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        area_or_point: Literal["Area", "Point"] | None = None,
        z_name: str | None = None,
        random_state: int | np.random.Generator | None = None,
        **kwargs: Any,
    ) -> CoregType:  # type: ignore
        """
        Estimate the coregistration transform on the given DEMs.

        :param reference_elev: Reference elevation, either a DEM or an elevation point cloud.
        :param to_be_aligned_elev: To-be-aligned elevation, either a DEM or an elevation point cloud.
        :param inlier_mask: Raster or boolean array of areas to include (inliers=True).
        :param bias_vars: Auxiliary variables for certain bias correction classes, as raster or arrays.
        :param weights: Array of weights for the coregistration.
        :param subsample: Subsample the input to increase performance. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param transform: Transform of the reference elevation, only if provided as 2D array.
        :param crs: CRS of the reference elevation, only if provided as 2D array.
        :param area_or_point: Pixel interpretation of the DEMs, only if provided as 2D arrays.
        :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.
        :param random_state: Random state or seed number to use for calculations (to fix random sampling).
        """

        if weights is not None:
            raise NotImplementedError("Weights have not yet been implemented")

        if not isinstance(reference_elev, gpd.GeoDataFrame):
            reference_elev = _as_eager_elevation(reference_elev)
        if not isinstance(to_be_aligned_elev, gpd.GeoDataFrame):
            to_be_aligned_elev = _as_eager_elevation(to_be_aligned_elev)

        # Override subsample argument of instantiation if passed to fit
        if subsample is not None:
            # Check if subsample argument was also defined at instantiation (not default value), and raise warning
            argspec = inspect.getfullargspec(self.__class__)
            sub_meta = self._meta["inputs"]["random"]["subsample"]
            if argspec.defaults is None or "subsample" not in argspec.args:
                raise ValueError("The subsample argument and default need to be defined in this Coreg class.")
            sub_is_default = argspec.defaults[argspec.args.index("subsample") - 1] == sub_meta  # type: ignore
            if not sub_is_default:
                warnings.warn(
                    "Subsample argument passed to fit() will override non-default subsample value defined at "
                    "instantiation. To silence this warning: only define 'subsample' in either fit(subsample=...) or "
                    "instantiation e.g. VerticalShift(subsample=...)."
                )

            # In any case, override!
            self._meta["inputs"]["random"]["subsample"] = subsample

        # Save random_state if a subsample is used
        # TODO: Always save a random state?
        # if self._meta["inputs"]["random"]["subsample"] != 1:
        self._meta["inputs"]["random"]["random_state"] = random_state

        # Apply the shift to the source dem if given
        initial_shift_apply = False
        if self._meta["inputs"]["affine"].get("initial_shift") is not None:
            shift_x = self._meta["inputs"]["affine"]["initial_shift"][0]  # type: ignore
            shift_y = self._meta["inputs"]["affine"]["initial_shift"][1]  # type: ignore

            # shift_z is currently always equal to zero
            if isinstance(reference_elev, gpd.GeoDataFrame):
                reference_elev = reference_elev.copy()
                reference_elev.geometry = reference_elev.geometry.translate(-shift_x, -shift_y)
                initial_shift_apply = True
            elif isinstance(reference_elev, (gu.Raster, gu.PointCloud)):
                reference_elev = reference_elev.translate(-shift_x, -shift_y)  # type: ignore
                initial_shift_apply = True
            else:
                transform = _translate(transform, xoff=-shift_x, yoff=-shift_y)
                initial_shift_apply = True

        # Pre-process the inputs, by reprojecting and converting to arrays
        # For an affine alignment, overlap is not necessary, so rasters are not reprojected to the same grid
        if self._is_affine:
            # TODO: CHANGE THIS TO FALSE AND ADAPT
            reproj_same_grid = False
        else:
            reproj_same_grid = True

        # Get main arguments
        main_args = _preprocess_coreg_fit(
            reference_elev=reference_elev,
            to_be_aligned_elev=to_be_aligned_elev,
            inlier_mask=inlier_mask,
            transform=transform,
            crs=crs,
            area_or_point=area_or_point,
            z_name=z_name,
            reproj_same_grid=reproj_same_grid,
        )

        # If bias_vars are defined, update dictionary content to array
        if bias_vars is not None:
            # Check if the current class actually requires bias_vars
            if self._is_affine:
                warnings.warn("This coregistration method is affine, ignoring `bias_vars` passed to fit().")

            for var in bias_vars.keys():
                bias_vars[var] = gu.raster.get_array_and_mask(bias_vars[var])[0]

            main_args.update({"bias_vars": bias_vars})

        # Run the associated fitting function, which has fallback logic for "raster-raster", "raster-point" or
        # "point-point" depending on what is available for a certain Coreg function
        self._fit_func(
            **main_args,
            **kwargs,
        )

        # Unapply the shift to the source dem if apply before
        if initial_shift_apply and "outputs" in self.meta and "affine" in self.meta["outputs"]:
            if "matrix" in self.meta["outputs"]["affine"]:
                matrix = self.meta["outputs"]["affine"]["matrix"]
                matrix[:2, 3] += (shift_x, shift_y)
            if "shift_x" in self.meta["outputs"]["affine"]:
                self.meta["outputs"]["affine"]["shift_x"] += shift_x
                logging.debug(f"Updated shift_x by {shift_x} in {self}")
            if "shift_y" in self.meta["outputs"]["affine"]:
                self.meta["outputs"]["affine"]["shift_y"] += shift_y
                logging.debug(f"Updated shift_y by {shift_y} in {self}")

        # Flag that the fitting function has been called.
        self._fit_called = True

        return self

    @overload
    def apply(
        self,
        elev: MArrayf,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        z_name: str | None = None,
        **kwargs: Any,
    ) -> tuple[MArrayf, rio.transform.Affine]: ...

    @overload
    def apply(
        self,
        elev: NDArrayf,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        z_name: str | None = None,
        **kwargs: Any,
    ) -> tuple[NDArrayf, rio.transform.Affine]: ...

    @overload
    def apply(
        self,
        elev: RasterType | gpd.GeoDataFrame | PointCloudType,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        z_name: str | None = None,
        **kwargs: Any,
    ) -> RasterType | gpd.GeoDataFrame | PointCloudType: ...

    def apply(
        self,
        elev: MArrayf | NDArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        z_name: str | None = None,
        **kwargs: Any,
    ) -> (
        RasterType
        | gpd.GeoDataFrame
        | PointCloudType
        | tuple[NDArrayf, rio.transform.Affine]
        | tuple[MArrayf, rio.transform.Affine]
    ):
        """
        Apply the estimated transform to a DEM.

        :param elev: Elevation to apply the transform to, either a DEM or an elevation point cloud.
        :param bias_vars: Only for some bias correction classes. 2D array of bias variables used.
        :param resample: If set to True, will reproject output Raster on the same grid as input. Otherwise, \
            only the transform might be updated and no resampling is done.
        :param resampling: Resampling method if resample is used. Defaults to "bilinear".
        :param transform: Geotransform of the elevation, only if provided as 2D array.
        :param crs: CRS of elevation, only if provided as 2D array.
        :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.
        :param kwargs: Any optional arguments to be passed to either self._apply_rst or apply_matrix.

        :returns: The transformed DEM.
        """
        if not self._fit_called and self._meta["outputs"]["affine"].get("matrix") is None:
            raise AssertionError(".fit() does not seem to have been called yet")

        elev_array, transform, crs, z_name = _preprocess_coreg_apply(
            elev=elev, transform=transform, crs=crs, z_name=z_name
        )

        main_args = {"elev": elev_array, "transform": transform, "crs": crs, "resample": resample, "z_name": z_name}

        # If bias_vars are defined, update dictionary content to array
        if bias_vars is not None:
            # Check if the current class actually requires bias_vars
            if self._is_affine:
                warnings.warn("This coregistration method is affine, ignoring `bias_vars` passed to apply().")

            for var in bias_vars.keys():
                bias_vars[var] = gu.raster.get_array_and_mask(bias_vars[var])[0]

            main_args.update({"bias_vars": bias_vars})

        # Call _apply_func to choose method depending on point/raster input and if specific apply method exists
        applied_elev, out_transform = self._apply_func(**main_args, **kwargs)

        # Post-process output depending on input type
        applied_elev, out_transform = _postprocess_coreg_apply(
            elev=elev,
            applied_elev=applied_elev,
            transform=transform,
            out_transform=out_transform,
            crs=crs,
            resample=resample,
            resampling=resampling,
        )

        # Only return object if raster or geodataframe, also return transform if object was an array
        if isinstance(applied_elev, (Raster, gpd.GeoDataFrame, PointCloud)):
            return applied_elev
        else:
            return applied_elev, out_transform

    @overload
    def fit_and_apply(
        self,
        reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        to_be_aligned_elev: MArrayf,
        inlier_mask: NDArrayb | Raster | None = None,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        weights: NDArrayf | None = None,
        subsample: float | int | None = None,
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        area_or_point: Literal["Area", "Point"] | None = None,
        z_name: str = "z",
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        random_state: int | np.random.Generator | None = None,
        fit_kwargs: dict[str, Any] | None = None,
        apply_kwargs: dict[str, Any] | None = None,
    ) -> tuple[MArrayf, rio.transform.Affine]: ...

    @overload
    def fit_and_apply(
        self,
        reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        to_be_aligned_elev: NDArrayf,
        inlier_mask: NDArrayb | Raster | None = None,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        weights: NDArrayf | None = None,
        subsample: float | int | None = None,
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        area_or_point: Literal["Area", "Point"] | None = None,
        z_name: str = "z",
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        random_state: int | np.random.Generator | None = None,
        fit_kwargs: dict[str, Any] | None = None,
        apply_kwargs: dict[str, Any] | None = None,
    ) -> tuple[NDArrayf, rio.transform.Affine]: ...

    @overload
    def fit_and_apply(
        self,
        reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        to_be_aligned_elev: RasterType | gpd.GeoDataFrame | PointCloudType,
        inlier_mask: NDArrayb | Raster | None = None,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        weights: NDArrayf | None = None,
        subsample: float | int | None = None,
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        area_or_point: Literal["Area", "Point"] | None = None,
        z_name: str = "z",
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        random_state: int | np.random.Generator | None = None,
        fit_kwargs: dict[str, Any] | None = None,
        apply_kwargs: dict[str, Any] | None = None,
    ) -> RasterType | gpd.GeoDataFrame: ...

    @profiler.profile("xdem.coreg.base.fit_and_apply", memprof=True)
    def fit_and_apply(
        self,
        reference_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        to_be_aligned_elev: NDArrayf | MArrayf | RasterType | gpd.GeoDataFrame | PointCloudType,
        inlier_mask: NDArrayb | Raster | None = None,
        bias_vars: dict[str, NDArrayf | MArrayf | RasterType] | None = None,
        weights: NDArrayf | None = None,
        subsample: float | int | None = None,
        transform: rio.transform.Affine | None = None,
        crs: rio.crs.CRS | None = None,
        area_or_point: Literal["Area", "Point"] | None = None,
        z_name: str = "z",
        resample: bool = True,
        resampling: str | rio.warp.Resampling = "bilinear",
        random_state: int | np.random.Generator | None = None,
        fit_kwargs: dict[str, Any] | None = None,
        apply_kwargs: dict[str, Any] | None = None,
    ) -> RasterType | gpd.GeoDataFrame | tuple[NDArrayf, rio.transform.Affine] | tuple[MArrayf, rio.transform.Affine]:
        """Estimate and apply the coregistration to a pair of elevation data.

        :param reference_elev: Reference elevation, either a DEM or an elevation point cloud.
        :param to_be_aligned_elev: To-be-aligned elevation, either a DEM or an elevation point cloud.
        :param inlier_mask: Raster or boolean array of areas to include (inliers=True).
        :param bias_vars: Auxiliary variables for certain bias correction classes, as raster or arrays.
        :param weights: Array of weights for the coregistration.
        :param subsample: Subsample the input to increase performance. <1 is parsed as a fraction. >1 is a pixel count.
            A value of 1 selects all valid observations.
        :param transform: Transform of the reference elevation, only if provided as 2D array.
        :param crs: CRS of the reference elevation, only if provided as 2D array.
        :param area_or_point: Pixel interpretation of the DEMs, only if provided as 2D arrays.
        :param z_name: Column name to use as elevation, only for point elevation data passed as geodataframe.
        :param resample: If set to True, will reproject output Raster on the same grid as input. Otherwise, \
            only the transform might be updated and no resampling is done.
        :param resampling: Resampling method if resample is used. Defaults to "bilinear".
        :param random_state: Random state or seed number to use for calculations (to fix random sampling).
        :param fit_kwargs: Keyword arguments to be passed to fit.
        :param apply_kwargs: Keyword argument to be passed to apply.
        """

        if fit_kwargs is None:
            fit_kwargs = {}
        if apply_kwargs is None:
            apply_kwargs = {}

        self.fit(
            reference_elev=reference_elev,
            to_be_aligned_elev=to_be_aligned_elev,
            inlier_mask=inlier_mask,
            bias_vars=bias_vars,
            weights=weights,
            subsample=subsample,
            transform=transform,
            crs=crs,
            area_or_point=area_or_point,
            z_name=z_name,
            random_state=random_state,
            **fit_kwargs,
        )
        aligned_dem = self.apply(
            elev=to_be_aligned_elev,
            bias_vars=bias_vars,
            resample=resample,
            resampling=resampling,
            transform=transform,
            crs=crs,
            z_name=z_name,
            **apply_kwargs,
        )

        return aligned_dem

    def _fit_func(
        self,
        **kwargs: Any,
    ) -> None:
        """
        Distribute to _fit_rst_rst, fit_rst_pts or fit_pts_pts depending on input and method availability.
        Needs to be _fit_func of the main class to simplify calls from CoregPipeline and BlockwiseCoreg.
        """

        if all(isinstance(dem, np.ndarray) for dem in (kwargs["ref_elev"], kwargs["tba_elev"])):
            self._fit_rst_rst(**kwargs)
        elif all(isinstance(dem, gpd.GeoDataFrame) for dem in (kwargs["ref_elev"], kwargs["tba_elev"])):
            self._fit_pts_pts(**kwargs)
        else:
            self._fit_rst_pts(**kwargs)

        # OLD FALLBACK LOGIC: NOT USEFUL RIGHT NOW SINCE POINT-RASTER IS DEALT WITHIN AFFINE METHODS...
        # BUT KEEPING IN CASE IT'D BE A BETTER STRUCTURE FOR THAT RASTER-POINT SAMPLING MECHANISM IN THE FUTURE?
        # (FOR EX, REMOVING _subsample() FROM INSIDE LZD/ICP/CPD?)
        # FACTORS TO DECIDE THIS ARE:
        # 1/ WOULD IT BE COMPATIBLE WITH OUT-OF-MEM OPS?
        # 2/ WOULD IT BE COMPATIBLE WITH ITERATIVE RESAMPLING?

        # # Determine if input is raster-raster, raster-point or point-point
        # if all(isinstance(dem, np.ndarray) for dem in (kwargs["ref_elev"], kwargs["tba_elev"])):
        #     rop = "r-r"
        # elif all(isinstance(dem, gpd.GeoDataFrame) for dem in (kwargs["ref_elev"], kwargs["tba_elev"])):
        #     rop = "p-p"
        # else:
        #     rop = "r-p"

        # # Fallback logic is always the same: 1/ raster-raster, 2/ raster-point, 3/ point-point
        # try_rp = False
        # try_pp = False

        # # For raster-raster
        # if rop == "r-r":
        #     # Check if raster-raster function exists, if yes run it and stop
        #     try:
        #         self._fit_rst_rst(**kwargs)
        #     # Otherwise, convert the tba raster to points and try raster-points
        #     except NotImplementedCoregFit:
        #         warnings.warn(
        #             f"No raster-raster method found for coregistration {self.__class__.__name__}, "
        #             f"trying raster-point method by converting to-be-aligned DEM to points.",
        #             UserWarning,
        #         )
        #         tba_elev_pts = (
        #             gu.Raster.from_array(
        #                 data=kwargs["tba_elev"], transform=kwargs["tba_transform"], crs=kwargs["crs"]
        #             )
        #             .to_pointcloud()
        #             .ds
        #         )
        #         kwargs.update({"tba_elev": tba_elev_pts})
        #         try_rp = True

        # # For raster-point
        # if rop == "r-p" or try_rp:
        #     try:
        #         self._fit_rst_pts(**kwargs)
        #     except NotImplementedCoregFit:
        #         warnings.warn(
        #             f"No raster-point method found for coregistration {self.__class__.__name__}, "
        #             f"trying point-point method by converting all elevation data to points.",
        #             UserWarning,
        #         )
        #         ref_elev_pts = (
        #             gu.Raster.from_array(data=kwargs["ref_elev"], transform=kwargs["transform"], crs=kwargs["crs"])
        #             .to_pointcloud()
        #             .ds
        #         )
        #         kwargs.update({"ref_elev": ref_elev_pts})
        #         try_pp = True

        # # For point-point
        # if rop == "p-p" or try_pp:
        #     try:
        #         self._fit_pts_pts(**kwargs)
        #     except NotImplementedCoregFit:
        #         if try_pp and try_rp:
        #             raise NotImplementedCoregFit(
        #                 f"No raster-raster, raster-point or point-point method found for "
        #                 f"coregistration {self.__class__.__name__}."
        #             )
        #         elif try_pp:
        #             raise NotImplementedCoregFit(
        #                 f"No raster-point or point-point method found for coregistration {self.__class__.__name__}."
        #             )
        #         else:
        #             raise NotImplementedCoregFit(
        #                 f"No point-point method found for coregistration {self.__class__.__name__}."
        #             )

    def _apply_func(self, **kwargs: Any) -> tuple[NDArrayf | gpd.GeoDataFrame, affine.Affine]:
        """Distribute to _apply_rst and _apply_pts based on input and method availability."""

        # If input is a raster
        if isinstance(kwargs["elev"], np.ndarray):
            # See if a _apply_rst exists
            try:
                # Run the associated apply function
                applied_elev, out_transform = self._apply_rst(**kwargs)  # pylint: disable=assignment-from-no-return

            # If it doesn't exist, use apply_matrix()
            except NotImplementedCoregApply:
                if self.is_affine:  # This only works for affine, however.
                    # Not resampling is only possible for translation methods, fail with warning if passed by user
                    if not self.is_translation:
                        if not kwargs["resample"]:
                            raise NotImplementedError(
                                f"Option `resample=False` not supported by {self.__class__},"
                                f" only available for translation coregistrations such as NuthKaab."
                            )

                    # Apply the matrix around the centroid (if defined, otherwise just from the center).
                    transform = kwargs.pop("transform")
                    applied_elev, out_transform = _apply_matrix_rst(
                        dem=kwargs.pop("elev"),
                        transform=transform,
                        matrix=self.to_matrix(),
                        centroid=self._meta["outputs"]["affine"].get("centroid"),
                    )
                else:
                    raise ValueError("Cannot transform, Coreg method is non-affine and has no implemented _apply_rst.")

        # If input is a point
        else:
            out_transform = None

            # See if an _apply_pts_func exists
            try:
                applied_elev = self._apply_pts(**kwargs)

            # If it doesn't exist, use apply_matrix()
            except NotImplementedCoregApply:
                if self.is_affine:
                    applied_elev = _apply_matrix_pts(
                        epc=kwargs["elev"],
                        matrix=self.to_matrix(),
                        centroid=self._meta["outputs"]["affine"].get("centroid"),
                        z_name=kwargs.pop("z_name"),
                    )

                else:
                    raise ValueError("Cannot transform, Coreg method is non-affine and has no implemented _apply_pts.")

        return applied_elev, out_transform

    def _bin_or_and_fit_nd(  # type: ignore
        self,
        values: NDArrayf,
        bias_vars: None | dict[str, NDArrayf] = None,
        weights: None | NDArrayf = None,
        **kwargs,
    ) -> None:
        """
        Generic binning and/or fitting method to model values along N variables for a coregistration/correction,
        used for all affine and bias-correction subclasses. Expects either 2D arrays for rasters, or 1D arrays for
        points.

        Should only be called through subclassing.
        """

        # Store bias variable names from the dictionary if undefined
        if self._meta["inputs"]["fitorbin"]["bias_var_names"] is None and bias_vars is not None:
            self._meta["inputs"]["fitorbin"]["bias_var_names"] = list(bias_vars.keys())

        # Run the fit or bin, passing the dictionary of parameters
        params_fit_or_bin = self._meta["inputs"]["fitorbin"]
        df, results = _bin_or_and_fit_nd(
            fit_or_bin=self._meta["inputs"]["fitorbin"]["fit_or_bin"],
            params_fit_or_bin=params_fit_or_bin,
            values=values,
            bias_vars=bias_vars,
            weights=weights,
            design_matrix_func=self._design_matrix_func,
            **kwargs,
        )

        # Initialize output dictionary
        self.meta["outputs"]["fitorbin"] = {}

        # Save results if fitting was performed
        if self._meta["inputs"]["fitorbin"]["fit_or_bin"] in ["fit", "bin_and_fit"] and results is not None:
            # Write the results to metadata in different ways depending on optimizer returns
            fit_optimizer = self._meta["inputs"]["fitorbin"]["fit_optimizer"]
            if callable(fit_optimizer) and fit_optimizer in (w["optimizer"] for w in fit_workflows.values()):
                params = results[0]
                order_or_freq = results[1]
                if fit_optimizer == robust_norder_polynomial_fit:
                    self._meta["outputs"]["specific"] = {"best_poly_order": order_or_freq}
                else:
                    self._meta["outputs"]["specific"] = {"best_nb_sin_freq": order_or_freq}

            elif fit_optimizer == scipy.optimize.curve_fit:
                params = results[0]
                # Calculate parameter errors from the covariance returned by scipy.optimize.curve_fit
                perr = np.sqrt(np.diag(results[1]))
                self._meta["outputs"]["fitorbin"].update({"fit_perr": perr})

            else:
                params = results[0]

            self._meta["outputs"]["fitorbin"].update({"fit_params": params})

        # Save results of binning if it was performed
        elif self._meta["inputs"]["fitorbin"]["fit_or_bin"] in ["bin", "bin_and_fit"] and df is not None:
            self._meta["outputs"]["fitorbin"].update({"bin_dataframe": df})

    def _fit_rst_rst(
        self,
        ref_elev: NDArrayf,
        tba_elev: NDArrayf,
        inlier_mask: NDArrayb,
        ref_transform: rio.transform.Affine,
        tba_transform: rio.transform.Affine,
        crs: rio.crs.CRS,
        area_or_point: Literal["Area", "Point"] | None,
        z_name: str,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:
        # FOR DEVELOPERS: This function needs to be implemented by subclassing.
        raise NotImplementedCoregFit("This step has to be implemented by subclassing.")

    def _fit_rst_pts(
        self,
        ref_elev: NDArrayf | gpd.GeoDataFrame,
        tba_elev: NDArrayf | gpd.GeoDataFrame,
        inlier_mask: NDArrayb,
        transform: rio.transform.Affine,
        crs: rio.crs.CRS,
        area_or_point: Literal["Area", "Point"] | None,
        z_name: str,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:
        # FOR DEVELOPERS: This function needs to be implemented by subclassing.
        raise NotImplementedCoregFit("This step has to be implemented by subclassing.")

    def _fit_pts_pts(
        self,
        ref_elev: gpd.GeoDataFrame,
        tba_elev: gpd.GeoDataFrame,
        inlier_mask: NDArrayb,
        crs: rio.crs.CRS,
        z_name: str,
        weights: NDArrayf | None = None,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> None:
        # FOR DEVELOPERS: This function needs to be implemented by subclassing.
        raise NotImplementedCoregFit("This step has to be implemented by subclassing.")

    def _apply_rst(
        self,
        elev: NDArrayf,
        transform: rio.transform.Affine,
        crs: rio.crs.CRS,
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> tuple[NDArrayf, rio.transform.Affine]:
        # FOR DEVELOPERS: This function needs to be implemented by subclassing.
        raise NotImplementedCoregApply("This should have been implemented by subclassing.")

    def _apply_pts(
        self,
        elev: gpd.GeoDataFrame,
        z_name: str = "z",
        bias_vars: dict[str, NDArrayf] | None = None,
        **kwargs: Any,
    ) -> gpd.GeoDataFrame:
        # FOR DEVELOPERS: This function needs to be implemented by subclassing.
        raise NotImplementedCoregApply("This should have been implemented by subclassing.")


########################################
# Sampling policy for coregistration
########################################


def _sample_coreg_inputs(
    ref_elev: NDArrayf | gpd.GeoDataFrame,
    tba_elev: NDArrayf | gpd.GeoDataFrame,
    inlier_mask: Any,
    ref_transform: Any,
    tba_transform: Any,
    crs: Any,
    area_or_point: Any,
    z_name: str | None,
    subsample: int | float,
    random_state: Any,
    aux_vars: Mapping[str, Any] | None,
    aux_tied_to: str | Mapping[str, str],
    independent: bool,
    sample_common_xy: bool = False,
) -> list[Any]:
    """Apply coregistration's common or independent sampling policy through GeoUtils."""

    # Reattach the spatial metadata removed by Coreg.fit preprocessing
    inputs = []
    for values, transform in ((ref_elev, ref_transform), (tba_elev, tba_transform)):
        if isinstance(values, gpd.GeoDataFrame):
            inputs.append(PointCloud(values.reset_index(drop=True), data_column=z_name))
        else:
            inputs.append(
                Raster.from_array(
                    np.ma.masked_invalid(values),
                    transform=transform,
                    crs=crs,
                    area_or_point=area_or_point,
                    nodata=np.nan if np.issubdtype(values.dtype, np.floating) else None,
                )
            )

    # Use an available raster grid to locate a plain inlier mask in mixed raster and point comparisons
    first, second = inputs
    raster = first if isinstance(first, Raster) else second if isinstance(second, Raster) else None
    mask = None if np.all(inlier_mask) else inlier_mask
    if isinstance(mask, np.ndarray) and mask.ndim == 2 and raster is not None:
        mask = Raster.from_array(
            mask.astype(bool), transform=raster.transform, crs=raster.crs, area_or_point=area_or_point
        )

    # Bind array auxiliaries to their native grid before GeoUtils interpolates or masks them
    owners = dict(aux_tied_to) if isinstance(aux_tied_to, Mapping) else dict.fromkeys(aux_vars or {}, aux_tied_to)
    auxiliary = {}
    for name, values in (aux_vars or {}).items():
        owner = first if owners[name] == "ref" else second
        if isinstance(values, (Raster, PointCloud)):
            auxiliary[name] = values
        elif np.ndim(values) == 2:
            grid = owner if isinstance(owner, Raster) else raster
            if grid is None:
                raise ValueError("A raster auxiliary requires a raster input defining its grid.")
            auxiliary[name] = Raster.from_array(
                np.ma.masked_invalid(values),
                transform=grid.transform,
                crs=grid.crs,
                area_or_point=area_or_point,
                nodata=np.nan if np.issubdtype(values.dtype, np.floating) else None,
            )
        else:
            auxiliary[name] = values

    # Retain the coregistration policy of silently capping oversized sample budgets
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Argument ``subsample``.*is larger than the number of valid pixels.*",
            category=UserWarning,
        )
        # Draw separately for algorithms such as ICP, preserving each dataset's own valid population
        if independent:
            samples = []
            for index, value in enumerate(inputs):
                side = "ref" if index == 0 else "tba"
                selected_auxiliary = {name: values for name, values in auxiliary.items() if owners[name] == side}
                samples.append(
                    value.cosample(
                        value,
                        auxiliary=selected_auxiliary,
                        auxiliary_at="self",
                        mask=mask,
                        subsample=1 if sample_common_xy and index == 1 else subsample,
                        random_state=random_state,
                        align="reproject",
                        **({"strategy": "sequential"} if isinstance(value, Raster) else {}),
                    )
                )
        else:
            samples = [
                first.cosample(
                    second,
                    auxiliary=auxiliary,
                    auxiliary_at={name: "self" if owner == "ref" else "other" for name, owner in owners.items()},
                    mask=mask,
                    subsample=subsample,
                    random_state=random_state,
                    align="reproject",
                    **({"strategy": "sequential"} if isinstance(first, Raster) else {}),
                )
            ]

    return samples


def _subsample_rst_pts(
    ref_elev: NDArrayf | gpd.GeoDataFrame,
    tba_elev: NDArrayf | gpd.GeoDataFrame,
    inlier_mask: NDArrayb,
    ref_transform: Any,
    tba_transform: Any,
    crs: Any,
    area_or_point: Any,
    z_name: str | None,
    subsample: int | float = 1,
    random_state: Any = None,
    sampling_strategy: str = "same_xy",
    aux_vars: Mapping[str, Any] | None = None,
    aux_tied_to: str | Mapping[str, str] = "ref",
    preserve_coordinates: bool = False,
) -> tuple[NDArrayf, NDArrayf, dict[str, NDArrayf] | None]:
    """Return the 3-by-N coordinate arrays required by coregistration optimizers."""

    # Validate algorithm policy independently of the generic GeoUtils sampling API
    if sampling_strategy not in {"same_xy", "independent"}:
        raise ValueError("sampling_strategy must be 'same_xy' or 'independent'.")
    owners = aux_tied_to.values() if isinstance(aux_tied_to, Mapping) else (aux_tied_to,)
    if any(owner not in {"ref", "tba"} for owner in owners):
        raise ValueError("aux_tied_to must select 'ref' or 'tba' for each auxiliary.")

    # Delegate alignment, masks and pair selection to the shared GeoUtils sampling interface
    samples = _sample_coreg_inputs(
        ref_elev,
        tba_elev,
        inlier_mask,
        ref_transform,
        tba_transform,
        crs,
        area_or_point,
        z_name,
        subsample,
        random_state,
        aux_vars,
        aux_tied_to,
        sampling_strategy == "independent" or preserve_coordinates,
        sample_common_xy=preserve_coordinates and sampling_strategy == "same_xy",
    )

    # Read native spatial outputs in grid or point order, as the original sampling masks did
    primary_xyz = []
    auxiliary_values = []
    for sample in samples:
        if isinstance(sample, Raster):
            valid = ~np.ma.getmaskarray(sample.data[0])
            coordinates = sample.ij2xy(*np.where(valid))
            values = dict(zip(sample.tags["long_name"], sample.data[:, valid].data))
        else:
            coordinates = (sample.ds.geometry.x.to_numpy(), sample.ds.geometry.y.to_numpy())
            values = {name: sample.ds[name].to_numpy() for name in sample.ds if name != "geometry"}

        # Keep the coordinate orientation consumed by the existing fitting algorithms
        reference_xyz = np.vstack((*coordinates, values["self"]))
        other_xyz = np.vstack((*coordinates, values["other"]))
        primary_xyz.append((reference_xyz, other_xyz))
        auxiliary_values.append({name: values[name] for name in values if name not in {"self", "other"}})

    # Use the same locations for paired fitting or each dataset's own sample for independent fitting
    if sampling_strategy == "same_xy" and not preserve_coordinates:
        reference, aligned = primary_xyz[0]
        auxiliary = auxiliary_values[0]
    else:
        reference, aligned = primary_xyz[0][0], primary_xyz[1][0]
        if sampling_strategy == "same_xy" and (subsample != 1 or reference.shape[1] != aligned.shape[1]):
            # Match nearby native points without replacing their horizontal coordinates
            tree = scipy.spatial.cKDTree(aligned[:2].T)
            indexes = tree.query(reference[:2].T)[1]
            aligned = aligned[:, indexes]
            auxiliary_values[1] = {name: values[indexes] for name, values in auxiliary_values[1].items()}
        auxiliary = {**auxiliary_values[0], **auxiliary_values[1]}
    return reference, aligned, auxiliary if aux_vars is not None else None


def _get_subsample_mask_pts_rst(
    ref_elev: NDArrayf | gpd.GeoDataFrame,
    tba_elev: NDArrayf | gpd.GeoDataFrame,
    inlier_mask: NDArrayb,
    ref_transform: Any,
    tba_transform: Any,
    crs: Any,
    z_name: str | None,
    area_or_point: Any,
    subsample: int | float = 1,
    random_state: Any = None,
    aux_vars: Mapping[str, Any] | None = None,
) -> NDArrayb:
    """Select locations for iterative interpolators using GeoUtils common sampling."""

    # Match the finite point population used by the existing iterative interpolators
    if isinstance(ref_elev, gpd.GeoDataFrame):
        ref_elev = ref_elev[np.isfinite(ref_elev[z_name])]
        crs = ref_elev.crs
    if isinstance(tba_elev, gpd.GeoDataFrame):
        tba_elev = tba_elev[np.isfinite(tba_elev[z_name])]
        crs = tba_elev.crs

    # Select common valid observations after removing unusable elevation rows
    sample = _sample_coreg_inputs(
        ref_elev,
        tba_elev,
        inlier_mask,
        ref_transform,
        tba_transform,
        crs,
        area_or_point,
        z_name,
        subsample,
        random_state,
        aux_vars,
        "ref",
        False,
    )[0]

    # Read the common raster mask directly or place selected point rows in the original point population
    if isinstance(sample, Raster):
        return ~np.ma.getmaskarray(sample.data[0])
    support = ref_elev if isinstance(ref_elev, gpd.GeoDataFrame) else tba_elev
    selected = np.zeros(len(support), dtype=bool)
    selected[sample.ds.index.to_numpy()] = True
    return selected
