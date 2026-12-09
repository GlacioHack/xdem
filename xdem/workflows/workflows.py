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
"""
Workflow class
"""

import csv
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Union

import geoutils as gu
import numpy as np
import pyogrio.errors
import rasterio.errors
from geoutils import Raster
from geoutils.raster import RasterType

import xdem
from xdem import DEM
from xdem._misc import import_optional
from xdem.coreg.base import InputCoregDict, OutputCoregDict
from xdem.examples import _FILEPATHS_ALL
from xdem.vcrs import vertical_unit_symbol
from xdem.workflows.schemas import validate_configuration

# Inheritance of optional dependencies
try:
    from yaml.dumper import SafeDumper  # type: ignore

    _HAS_YAML = True
except ImportError:
    SafeDumper = object
    _HAS_YAML = False

try:
    import plutoprint

    _HAS_PLUTOPRINT = True
except ImportError:
    _HAS_PLUTOPRINT = False


_ALIAS = {
    "mean": "Mean",
    "median": "Median",
    "max": "Maximum",
    "min": "Minimum",
    "sum": "Sum",
    "sumofsquares": "Sum of squares",
    "90thpercentile": "90th percentile",
    "le90": "LE90",
    "nmad": "NMAD",
    "rmse": "RMSE",
    "std": "Standard deviation",
    "standarddeviation": "Standard deviation",
    "validcount": "Valid count",
    "totalcount": "Total count",
    "percentagevalidpoints": "Percentage valid points",
}


class Workflows(ABC):
    """
    Abstract Class for workflows
    """

    def __init__(self, user_config: str | Dict[str, Any], output: str | None = None) -> None:
        """
        Initialize the workflows class

        :param user_config: Path to a config file or dict as config.

        :return: None
        """

        mpl = import_optional("matplotlib")

        # Default parameters for plots
        mpl.rcParams["font.size"] = "10"

        # Load configuration
        if isinstance(user_config, str):
            if not os.path.isfile(user_config):
                raise FileNotFoundError(f"{user_config} does not exist")
            self.config_path = user_config
            config_not_verify = self.load_config()
        elif isinstance(user_config, dict):
            config_not_verify = user_config
        else:
            raise ValueError(
                "The configuration should be provided either as a path to the configuration file"
                " or as a dictionary containing the configuration details."
            )

        self.config = validate_configuration(config_not_verify, self.schema)
        self.level = self.config["outputs"]["level"]

        # If output folder was forced by user CLI argument, override the one in the config file
        if output is not None:
            self.outputs_folder = Path(output)
        else:
            self.outputs_folder = Path(self.config["outputs"]["path"])

        logging.info(f"Outputs folder: {self.outputs_folder.absolute()}")
        self.outputs_folder.mkdir(parents=True, exist_ok=True)

    def create_output_dir(self, sub_dir: Path | None = None) -> None:
        """
        Create sub directories table/rasters/tables

        :param sub_dir: path to replace outputs_folder
        :return: None
        """
        if sub_dir:
            self.outputs_folder = sub_dir
            self.outputs_folder.mkdir(parents=True, exist_ok=True)
        logging.info(f"Outputs will be saved at {self.outputs_folder}")

        for folder in ["plots", "rasters", "tables"]:
            Path(self.outputs_folder / folder).mkdir(parents=True, exist_ok=True)

    class NoAliasDumper(SafeDumper):  # type: ignore
        """
        NoAliasDumper to avoid id in YAML file
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if not _HAS_YAML:
                import_optional("yaml", package_name="pyyaml")
            super().__init__(*args, **kwargs)

        def ignore_aliases(self, data: Any) -> bool:
            """
            Avoid id in YAML file
            """
            return True

    def load_config(self) -> Dict[str, Any]:
        """
        Load a configuration file
        Note: all null values in the .yaml are translated to None in the dict
        :return: Configuration dictionary
        """
        yaml = import_optional("yaml", package_name="pyyaml")

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"File not found : {self.config_path}")

        if Path(self.config_path).suffix not in [".yaml", ".yml"]:
            raise ValueError("Unsupported configuration file format. Please use .yaml, or .yml file.")

        with open(self.config_path) as f:
            config_dict = yaml.safe_load(f)

            def replace_none_str_with_none_type(some_dict: Dict[str, Any]) -> Dict[str, Any]:
                """Replace all "None" (None after serialization) values to None"""
                for k, v in some_dict.items():
                    if isinstance(v, dict):
                        some_dict[k] = replace_none_str_with_none_type(v)
                    elif v == "None":
                        some_dict[k] = None
                    else:
                        some_dict[k] = v
                return some_dict

            return replace_none_str_with_none_type(config_dict)

    def generate_plot(
        self,
        dem: RasterType,
        title: str,
        filename: str,
        dem_right: str = None,
        title_dem_right: str = None,
        **kwargs: Any,
    ) -> None:
        """
        Generate plot from a DEM.

        :param dem: Input digital elevation model (left)
        :param title: Title of dem plot (left)
        :param filename: Filename of figure.
        :param dem_right: Input digital elevation model (right)
        :param title_dem_right: Title of dem_right plot (right)
        :param mask_path: Path to mask file.
        :return: None
        """
        import_optional("matplotlib")
        import matplotlib.pyplot as plt

        size_font = 6
        plt.rc("font", size=size_font)
        plt.rc("axes", titlesize=size_font)
        plt.rc("axes", labelsize=size_font)
        plt.rc("xtick", labelsize=size_font)
        plt.rc("ytick", labelsize=size_font)
        plt.rc("legend", fontsize=size_font)
        plt.rc("figure", titlesize=size_font)

        # Apply default cmap if not given in inputs
        if "cmap" in kwargs:
            cmap = plt.get_cmap(name=kwargs["cmap"])
        else:
            cmap = plt.get_cmap(name="terrain")
        cmap.set_bad(color="k", alpha=None)
        kwargs["cmap"] = cmap

        # Add colormap
        vunit = vertical_unit_symbol(dem.crs)
        kwargs.setdefault("cbar_title", f"Elevation differences ({vunit})" if vunit else "Elevation differences")

        # Force figsize with the good ratio to prevent larger right axe if not filled
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[6.4, 2.4])

        # Add the first image to the figure (left position)
        dem.plot(ax=ax1, **kwargs)
        plt.title(title)

        # If exists, add the second image to the figure
        if dem_right is not None:
            dem_right.plot(ax=ax2, **kwargs)
            plt.title(title_dem_right)
        else:
            ax2.set_axis_off()

        plt.savefig(self.outputs_folder / "plots" / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close()

    def generate_plot_with_profiles(
        self,
        dem: RasterType,
        title: str,
        filename: str,
        **kwargs: Any,
    ) -> None:
        """
        Generate plot from a DEM with profiles.

        :param dem: Input digital elevation model
        :param title: Title of dem plot
        :param filename: Filename of figure
        """

        import_optional("matplotlib")
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        vunit = vertical_unit_symbol(dem.crs)
        unit_label = f" ({vunit})" if vunit else ""

        # Raster data
        data = dem.data
        ny, nx = data.shape

        # Initial min/max for mean profiles
        profile_cols = data.mean(axis=0)
        profile_cols_stats = [profile_cols.min(), profile_cols.max()]
        profile_rows = data.mean(axis=1)
        profile_rows_stats = [profile_rows.min(), profile_rows.max()]

        # Keep profiles with at least more than 50% of valid values
        nb_valid_rows, nb_valid_cols = data.count(axis=1), data.count(axis=0)
        min_valid_rows, min_valid_cols = data.shape[1] / 2.0, data.shape[0] / 2.0

        # Update profiles values according to valid values
        profile_rows = np.ma.masked_where(nb_valid_rows < min_valid_rows, data.mean(axis=1))
        profile_cols = np.ma.masked_where(nb_valid_cols < min_valid_cols, data.mean(axis=0))

        # Force figsize with the same size as generate_plot function
        size_font = 6
        plt.rc("font", size=size_font)
        plt.rc("axes", titlesize=size_font)
        plt.rc("axes", labelsize=size_font)
        plt.rc("xtick", labelsize=size_font)
        plt.rc("ytick", labelsize=size_font)
        plt.rc("legend", fontsize=size_font)
        plt.rc("figure", titlesize=size_font)

        gs = GridSpec(2, 3, width_ratios=[1.2, 4, 0.3], height_ratios=[4, 1.2])  # 1 for the colobar

        fig = plt.figure()
        ax_left = fig.add_subplot(gs[0, 0])
        ax_map = fig.add_subplot(gs[0, 1])
        cax = fig.add_subplot(gs[0, 2])
        ax_bottom = fig.add_subplot(gs[1, 1])

        # Apply default cmap if not given in inputs
        if "cmap" in kwargs:
            cmap = plt.get_cmap(name=kwargs["cmap"])
        else:
            cmap = plt.get_cmap(name="terrain")
        cmap.set_bad(color="k", alpha=None)
        kwargs["cmap"] = cmap

        # Plot DEM with colorbar
        im = ax_map.imshow(data, aspect="auto", **kwargs)
        ax_map.text(0.5, 1.12, title, transform=ax_map.transAxes, ha="center", va="top")
        fig.colorbar(im, cax=cax).set_label(f"Elevation differences{unit_label}")

        # Lines profiles
        y = np.arange(ny)
        ax_left.plot(profile_rows, y, color="black")
        ax_left.set_ylim(ax_map.get_ylim())
        ax_left.invert_xaxis()
        ax_left.yaxis.tick_left()
        ax_left.yaxis.set_label_position("left")
        ax_left.set_xlabel(
            f"Mean along lines{unit_label}\n"
            f"Min: {np.round(profile_rows_stats[0], 2)} / Max: {np.round(profile_rows_stats[1], 2)}"
        )

        # Columns profiles
        x = np.arange(nx)
        ax_bottom.plot(x, profile_cols, color="black")
        ax_bottom.set_xlim(ax_map.get_xlim())
        ax_bottom.yaxis.tick_left()
        ax_bottom.xaxis.set_label_position("bottom")
        ax_bottom.set_xlabel(
            f"Mean along columns{unit_label}\n"
            f"Min: {np.round(profile_cols_stats[0], 2)} / Max: {np.round(profile_cols_stats[1], 2)}"
        )

        plt.savefig(self.outputs_folder / "plots" / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close()

    def floats_process(
        self, dict_with_floats: Dict[str, Any] | InputCoregDict | OutputCoregDict | Any
    ) -> Dict[str, Any]:  # type: ignore
        """
        Allows rounding all floats present in a dictionary to two decimal places
        :param dict_with_floats: Dictionary with float
        :return: Dictionary with floats
        """
        if isinstance(dict_with_floats, dict):
            return {k: self.floats_process(v) for k, v in dict_with_floats.items()}
        elif isinstance(dict_with_floats, list):
            return [self.floats_process(elem) for elem in dict_with_floats]  # type: ignore
        elif isinstance(dict_with_floats, tuple):
            return tuple(self.floats_process(elem) for elem in dict_with_floats)  # type: ignore
        elif isinstance(dict_with_floats, (float, np.floating)):
            return round(float(dict_with_floats), 2)  # type: ignore
        else:
            return dict_with_floats

    @staticmethod
    def load_dem(
        config_dem: Dict[str, Any] | None,
    ) -> tuple[DEM, Raster, list[str | None] | None]:
        """
        Generate DEM and inlier mask from user configuration dictionary.

        :param config_dem: Configuration dictionary.

        :return: DEM, combined inlier mask, and mask path(s).
        """
        masks_path = None

        if config_dem is not None and "path_to_elev" in config_dem and config_dem["path_to_elev"] is not None:
            path_to_elev = config_dem["path_to_elev"]
            # If alias, get its path
            if path_to_elev in list(_FILEPATHS_ALL.keys()):
                path_to_elev = xdem.examples.get_path(path_to_elev)

            # Get default value
            config_dem["downsample"] = config_dem.get("downsample", 1)

            dem = xdem.DEM(path_to_elev, downsample=config_dem["downsample"])
            inlier_mask = None

            force_vcrs = config_dem.get("force_vcrs", None)
            if force_vcrs:
                dem.set_vcrs(force_vcrs)

            if config_dem.get("force_source_nodata") is not None:
                dem.set_nodata(config_dem["force_source_nodata"], update_array=False, update_mask=False)

            if config_dem.get("path_to_mask") is not None:
                masks_path = config_dem["path_to_mask"]
                masks_path = masks_path if isinstance(masks_path, list) else [masks_path]

                for i in range(len(masks_path)):
                    if masks_path[i] is None:
                        continue
                    if masks_path[i] in _FILEPATHS_ALL:
                        masks_path[i] = xdem.examples.get_path(masks_path[i])

                    try:
                        mask = gu.Vector(masks_path[i])
                        valid_mask = ~mask.create_mask(dem)
                    except pyogrio.errors.DataSourceError as vector_error:
                        try:
                            raster_mask = gu.Raster(masks_path[i])
                            mask_data = np.ma.filled(raster_mask.data, 1)
                            valid_mask = raster_mask.astype(bool)
                            valid_mask.data = mask_data != 0
                            valid_mask = valid_mask.reproject(dem, silent=True)
                        except rasterio.errors.RasterioIOError as raster_error:
                            raise ValueError(
                                f"You provided a 'path_to_mask' value that is not recognised as"
                                f" a mask: {masks_path[i]}. "
                                f"Vector error: {vector_error}. "
                                f"Raster error: {raster_error}."
                            ) from raster_error

                    valid_mask.data = np.ma.filled(valid_mask.data, True)
                    inlier_mask = valid_mask if inlier_mask is None else inlier_mask & valid_mask

            return dem, inlier_mask, masks_path
        else:
            raise ValueError("No DEM configuration provided.")

    def remove_none(self, dico: Union[Dict[str, Any], List[Any]]) -> Union[Dict[str, Any], List[Any]]:
        """
        Recursively remove all keys whose values are None from a dictionary, except for the key 'statistics'.

        :param dico: Dictionary to clean.

        :return: Cleaned dictionary.
        """
        if isinstance(dico, dict):
            cleaned_dict = {}
            for k, v in dico.items():
                if k == "statistics":
                    cleaned_dict[k] = v
                    continue

                cleaned_value = self.remove_none(v) if v is not None else None
                if cleaned_value is not None:
                    cleaned_dict[k] = cleaned_value

            return cleaned_dict

        elif isinstance(dico, list):
            cleaned_list = [self.remove_none(v) for v in dico if v is not None]
            return [v for v in cleaned_list if v is not None]

        else:
            return dico

    @abstractmethod
    def create_html(self, list_dict: list[tuple[str, dict[str, Any]]]) -> None:
        """
        Create HTML page from png files and table.

        :param list_dict: List containing tuples of title and various dictionaries.
        :return: None
        """

    def generate_pdf(self) -> None:
        """
        Create PDF report page from HTML page.

        :return: None
        """
        if self.config["outputs"]["generate_pdf"] and _HAS_PLUTOPRINT:
            book = plutoprint.Book(plutoprint.PAGE_SIZE_A4, plutoprint.PAGE_MARGINS_NARROW)
            book.load_url((self.outputs_folder / "report.html").resolve().as_uri())

            # Export the entire document to PDF
            book.write_to_pdf(str(self.outputs_folder / "report.pdf"))
            logging.info("Report generated in " + str(self.outputs_folder / "report.pdf"))

    def save_stat_as_csv(self, data: dict[str, float], file_name: str) -> None:
        """
        Save the statistics into a CSV file.

        :param data: Statistics dictionary.
        :param file_name: Name of csv file.
        """
        cleaned_data = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v for k, v in data.items()}

        fieldnames = list(cleaned_data.keys())
        filename = self.outputs_folder / "tables" / f"{file_name}_stats.csv"

        with filename.open(mode="w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(cleaned_data)

    def format_values_stats(self, key: str, val: Union[float, int]) -> str:
        """Format values for the statistics."""
        if "count" in key.lower():
            return str(int(val))
        if "percentage" in key.lower():
            return f"{val:.2f}" + "%"
        elif abs(val) > 10e4:
            return np.format_float_scientific(val, precision=3)
        elif abs(val) < 10e-4:
            return np.format_float_scientific(val, precision=3)
        else:
            return f"{val:.3f}"
