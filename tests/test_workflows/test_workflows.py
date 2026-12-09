# Copyright (c) 2025 Centre National d'Etudes Spatiales (CNES).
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

test for workflow class
"""

# mypy: disable-error-code=no-untyped-def
import csv
import re
from pathlib import Path

import geoutils as gu
import numpy as np
import pytest

import xdem
from xdem.workflows.accuracy import Accuracy
from xdem.workflows.schemas import (
    COMPLETE_CONFIG_ACCURACY,
    COMPLETE_CONFIG_TOPO,
    MIN_STATS,
    TERRAIN_ATTRIBUTES_DEFAULT,
)
from xdem.workflows.topo import Topo
from xdem.workflows.workflows import Workflows

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

pytest.importorskip("cerberus")

import yaml  # type: ignore  # noqa


def test_workflows_init_wrong_config():
    """
    Test workflows class initialization
    """
    user_config = 2
    with pytest.raises(ValueError, match="The configuration should be provided either as a path"):
        _ = Topo(user_config)  # type: ignore


@pytest.mark.parametrize("level", [1, 2])
def test_workflows_init(get_topo_inputs_config_list, tmp_path, level):
    """
    Test workflows class initialization
    """
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path), "level": level}
    workflows = Topo(user_config)
    workflows.run()

    assert isinstance(workflows, Workflows)
    assert isinstance(workflows, Topo)


@pytest.mark.parametrize(
    "input_data,expected",
    [
        ({"a": 1, "b": None, "c": 3}, {"a": 1, "c": 3}),
        ({"a": 1, "statistics": None, "c": 3}, {"a": 1, "statistics": None, "c": 3}),
        ({"a": {"x": None, "y": 2}, "b": None}, {"a": {"y": 2}}),
        ([1, None, 2, None, 3], [1, 2, 3]),
        ([{"a": 1, "b": None}, {"c": None}, None, {"d": 4}], [{"a": 1}, {}, {"d": 4}]),
        (
            {"a": [1, None, {"b": None, "c": 3}], "d": None, "e": {"f": None, "g": [None, 7]}},
            {"a": [1, {"c": 3}], "e": {"g": [7]}},
        ),
        ({}, {}),
        ([], []),
        ({"a": 1, "b": [2, 3], "c": {"d": 4}}, {"a": 1, "b": [2, 3], "c": {"d": 4}}),
    ],
)
def test_remove_none_cases(get_topo_inputs_config_list, tmp_path, input_data, expected):
    """
    Test remove_none from dictionary
    """
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path)}
    workflows = Topo(user_config)
    assert workflows.remove_none(input_data) == expected


def test_load_config(get_topo_inputs_config_list, tmp_path):
    """
    Test load_config function
    """
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path)}

    # Succeed
    with open(tmp_path / "temp_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(user_config, f, allow_unicode=True, default_flow_style=False)

    workflows = Topo(str(tmp_path / "temp_config.yaml"))
    assert workflows.load_config() == user_config

    # Fail
    missing_config = tmp_path / "tempconfig.yaml"
    with pytest.raises(FileNotFoundError, match=re.escape(f"{missing_config} does not exist")):
        _ = Topo(str(missing_config))


def test_load_config_none(get_topo_inputs_config_list, get_accuracy_inputs_test, tmp_path):
    """
    Test None values in yaml reading function
    """
    # Change values
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["inputs"][0]["force_vcrs"] = None

    # Read working config
    yaml_str = yaml.dump(user_config, allow_unicode=True)
    Path(tmp_path / "temp_config.yaml").write_text(yaml_str, encoding="utf-8")
    workflow_topo = Topo(str(tmp_path / "temp_config.yaml"))
    assert isinstance(workflow_topo, Workflows)
    assert isinstance(workflow_topo, Topo)
    config_output = workflow_topo.load_config()
    assert config_output["inputs"][0]["force_vcrs"] is None

    # Accuracy workflow

    # Change values
    cfg = get_accuracy_inputs_test
    cfg["inputs"]["reference_elev"]["force_vcrs"] = "None"
    cfg["inputs"]["sampling_grid"] = "None"
    cfg["coregistration"] = {}
    cfg["coregistration"]["process"] = False

    # Read working config
    yaml_str = yaml.dump(cfg, allow_unicode=True)
    Path(tmp_path / "temp_config.yaml").write_text(yaml_str, encoding="utf-8")
    workflow_accuracy = Accuracy(str(tmp_path / "temp_config.yaml"))
    assert isinstance(workflow_accuracy, Workflows)
    assert isinstance(workflow_accuracy, Accuracy)
    config_output = workflow_accuracy.load_config()
    assert config_output["inputs"]["reference_elev"]["force_vcrs"] is None
    assert config_output["inputs"]["sampling_grid"] is None


def test_pipeline_accuracy_default_values(get_accuracy_inputs_test, tmp_path):
    """
    Test valid VCRS function for 'from' and 'to'
    """
    accuracy_config = get_accuracy_inputs_test
    yaml_str = yaml.dump(accuracy_config, allow_unicode=True)

    Path(tmp_path / "temp_config.yaml").write_text(yaml_str, encoding="utf-8")
    workflow_accuracy = Accuracy(str(tmp_path / "temp_config.yaml"))
    assert isinstance(workflow_accuracy, Workflows)
    assert isinstance(workflow_accuracy, Accuracy)
    pipeline_accuracy_test = workflow_accuracy.config

    for elev in ["reference_elev", "to_be_aligned_elev"]:
        input_elev = pipeline_accuracy_test["inputs"][elev]
        input_elev_input = accuracy_config["inputs"][elev]
        assert input_elev["path_to_elev"] == input_elev_input["path_to_elev"]
        if "path_to_mask" in input_elev_input:
            assert input_elev["path_to_mask"] == input_elev_input["path_to_mask"]

        assert "force_vcrs" not in input_elev
        assert input_elev["downsample"] == 1

    assert pipeline_accuracy_test["inputs"]["sampling_grid"] == "reference_elev"

    pipeline_corg = pipeline_accuracy_test["coregistration"]
    assert list(pipeline_corg.keys()) == ["step_one", "process"]
    assert pipeline_corg["step_one"] == COMPLETE_CONFIG_ACCURACY["coregistration"]["step_one"]  # type: ignore
    assert pipeline_accuracy_test["coregistration"]["process"]

    assert pipeline_accuracy_test["statistics"] == COMPLETE_CONFIG_ACCURACY["statistics"]
    assert pipeline_accuracy_test["outputs"] == COMPLETE_CONFIG_ACCURACY["outputs"]


def test_pipeline_topo_default_values(get_topo_inputs_config_list, tmp_path):
    """
    Test valid VCRS function for 'from' and 'to'
    """
    topo_config = dict()
    topo_config["inputs"] = get_topo_inputs_config_list
    yaml_str = yaml.dump(topo_config, allow_unicode=True)
    Path(tmp_path / "temp_config.yaml").write_text(yaml_str, encoding="utf-8")
    workflow_topo = Topo(str(tmp_path / "temp_config.yaml"))
    assert isinstance(workflow_topo, Workflows)
    assert isinstance(workflow_topo, Topo)
    pipeline_topo_test = workflow_topo.config

    assert len(pipeline_topo_test["inputs"]) == len(topo_config["inputs"])
    for k, input_elev in enumerate(pipeline_topo_test["inputs"]):
        assert input_elev["path_to_elev"] == topo_config["inputs"][k]["path_to_elev"]
        if "path_to_mask" in topo_config["inputs"][k]:
            assert input_elev["path_to_mask"] == topo_config["inputs"][k]["path_to_mask"]

        assert "force_vcrs" not in input_elev
        assert "downsample" not in input_elev  # default value not taken in "anyof" schema

    assert pipeline_topo_test["statistics"] == MIN_STATS
    assert pipeline_topo_test["terrain_attributes"] == TERRAIN_ATTRIBUTES_DEFAULT
    assert pipeline_topo_test["outputs"] == COMPLETE_CONFIG_TOPO["outputs"]


def test_generate_graph(get_topo_inputs_config_list, tmp_path):
    """
    Test generate_plot function
    """
    dem = xdem.DEM(xdem.examples.get_path_test("longyearbyen_tba_dem"))
    filename = "test_generate_graph"
    title = "Test graph"

    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path)}
    workflows = Topo(user_config)
    workflows.create_output_dir()
    workflows.generate_plot(dem, filename=filename, title=title)
    out = tmp_path / "plots" / f"{filename}.png"
    assert out.exists()


@pytest.mark.parametrize(
    "inputs, expected",
    [
        pytest.param({"a": 1.2345, "b": 2.9876}, {"a": 1.23, "b": 2.99}, id="test_flat_dict"),
        pytest.param(
            {"a": {"b": 3.14159, "c": [1.6666, 2.5555]}}, {"a": {"b": 3.14, "c": [1.67, 2.56]}}, id="test_nested_dict"
        ),
        pytest.param({"a": (1.23456, 9.8765)}, {"a": (1.23, 9.88)}, id="test_tuple_values"),
        pytest.param(
            {"a": 5.678, "b": "string", "c": 42, "d": [3.3333, "text"]},
            {"a": 5.68, "b": "string", "c": 42, "d": [3.33, "text"]},
            id="test_mixed_types",
        ),
        pytest.param({"a": np.float64(2.71828)}, {"a": 2.72}, id="test_numpy_float"),
    ],
)
def test_floats_process(get_topo_inputs_config_list, tmp_path, inputs, expected):
    """
    Test floats_process function
    """
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path)}
    workflows = Topo(user_config)

    assert workflows.floats_process(inputs) == expected


def test_save_stat_as_csv(get_topo_inputs_config_list, tmp_path):
    """
    Test save_stat_as_csv function
    """
    user_config = dict()
    user_config["inputs"] = get_topo_inputs_config_list[:1]
    user_config["outputs"] = {"path": str(tmp_path)}
    workflows = Topo(user_config)
    workflows.create_output_dir()

    data = {"a": 1.2345, "b": 2.9876}
    title = "test_save_stat_as_csv"
    workflows.save_stat_as_csv(data, title)
    out = tmp_path / "tables" / f"{title}_stats.csv"
    assert out.exists()

    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        final_dict = list(reader)

    assert final_dict == [{"a": "1.2345", "b": "2.9876"}]


@pytest.mark.parametrize("data", ["longyearbyen_ref_dem", "giza_dem"])
@pytest.mark.parametrize("force_vcrs", [None, "Ellipsoid", "EGM96"])
def test_load_dem(data, force_vcrs):
    config_dem = dict()
    config_dem["path_to_elev"] = xdem.examples.get_path(data)

    if data == "longyearbyen_ref_dem":
        config_dem["path_to_mask"] = "longyearbyen_glacier_outlines"

    config_dem["force_vcrs"] = force_vcrs
    output_dem, inlier_mask, mask_path = Workflows.load_dem(config_dem)

    dem = xdem.DEM(config_dem["path_to_elev"])

    # VCRS
    if force_vcrs is None:
        assert output_dem.vcrs == dem.vcrs
    else:
        dem.set_vcrs(force_vcrs)
        assert output_dem.vcrs == dem.vcrs

    # DEM
    assert dem.georeferenced_grid_equal(output_dem)


def test_load_dem_alias():
    """
    Test load_dem function with alias
    """

    # Test with no mask
    config_dem = dict()
    config_dem["path_to_elev"] = "longyearbyen_ref_dem"
    output_dem, inlier_mask, mask_path = Workflows.load_dem(config_dem)

    assert output_dem.raster_equal(xdem.DEM(xdem.examples.get_path(config_dem["path_to_elev"])))
    assert inlier_mask is None
    assert mask_path is None

    # Test with mask
    config_dem = dict()
    config_dem["path_to_elev"] = "longyearbyen_tba_dem"
    config_dem["path_to_mask"] = "longyearbyen_glacier_outlines"
    output_dem, inlier_mask, mask_path = Workflows.load_dem(config_dem)

    assert output_dem.raster_equal(xdem.DEM(xdem.examples.get_path(config_dem["path_to_elev"])))
    assert isinstance(mask_path, list)
    assert len(mask_path) == 1
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(~gu.Vector(mask_path[0]).create_mask(output_dem))
    assert mask_path[0] == xdem.examples.get_path("longyearbyen_glacier_outlines")


@pytest.mark.parametrize(
    "config_dem",
    [None, {"path_to_elev": None}, {"not_path_to_elev": "longyearbyen_ref_dem"}],
)
def test_load_dem_without_config(config_dem):
    with pytest.raises(ValueError, match="No DEM configuration provided"):
        Workflows.load_dem(config_dem)


def test_load_dem_mask(tmp_path):
    """
    Test load_dem function with different path_to_mask possibilities
    """

    # No path_to_mask
    config_dem: dict[str, str | Path | list[str | Path]] = {"path_to_elev": "longyearbyen_ref_dem"}
    output_dem, inlier_mask, mask_path = Workflows.load_dem(config_dem)
    assert mask_path is None
    assert inlier_mask is None

    # path_to_mask = shapefile path

    config_dem["path_to_mask"] = xdem.examples.get_path("longyearbyen_glacier_outlines")
    output_dem, inlier_mask, mask_path = Workflows.load_dem(config_dem)
    assert isinstance(inlier_mask, gu.Raster)
    assert output_dem.raster_equal(xdem.DEM(xdem.examples.get_path("longyearbyen_ref_dem")))
    assert isinstance(mask_path, list) and len(mask_path) == 1
    assert inlier_mask.raster_equal(~gu.Vector(mask_path[0]).create_mask(inlier_mask))
    assert isinstance(mask_path, list) and len(mask_path) == 1 and mask_path[0] == config_dem["path_to_mask"]

    # path_to_mask = shapefile alias
    config_dem["path_to_mask"] = "longyearbyen_glacier_outlines"
    path_mask_0 = xdem.examples.get_path("longyearbyen_glacier_outlines")
    _, inlier_mask, mask_path = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert mask_path is not None
    assert inlier_mask.raster_equal(~gu.Vector(mask_path[0]).create_mask(inlier_mask))
    assert isinstance(mask_path, list) and len(mask_path) == 1 and mask_path[0] == path_mask_0

    # path_to_mask = raster path, fitting dem
    mask1 = ~gu.Vector(mask_path[0]).create_mask(output_dem)
    mask1.to_file(tmp_path / "mask.tif")
    config_dem["path_to_mask"] = tmp_path / "mask.tif"
    _, inlier_mask, mask_path = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(mask1)
    assert isinstance(mask_path, list) and len(mask_path) == 1 and mask_path[0] == config_dem["path_to_mask"]

    # path_to_mask = raster path, not fitting dem
    mask_crop = mask1.icrop((0, 0, 500, 600))
    mask_crop.to_file(tmp_path / "mask_crop.tif")
    config_dem["path_to_mask"] = tmp_path / "mask_crop.tif"
    _, inlier_mask, mask_path = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    expected_mask = mask_crop.reproject(output_dem, silent=True)
    expected_mask.data = np.ma.filled(expected_mask.data, True)
    assert inlier_mask.raster_equal(expected_mask)
    assert isinstance(mask_path, list) and len(mask_path) == 1 and mask_path[0] == config_dem["path_to_mask"]

    # path_to_mask  = raster that not exists
    config_dem["path_to_mask"] = tmp_path / "notexist.tif"
    with pytest.raises(ValueError, match="not recognised as a mask"):
        Workflows.load_dem(config_dem)

    # path_to_mask = shapefile that not exists
    config_dem["path_to_mask"] = tmp_path / "notexist.shp"
    with pytest.raises(ValueError, match="not recognised as a mask"):
        Workflows.load_dem(config_dem)

    # path_to_mask = text file
    with open(tmp_path / "example.txt", "w") as f:
        f.write("some text")
    config_dem["path_to_mask"] = tmp_path / "example.txt"
    with pytest.raises(ValueError, match="not recognised as a mask"):
        Workflows.load_dem(config_dem)

    # path_to_mask = []
    config_dem["path_to_mask"] = []
    _, mask, paths = Workflows.load_dem(config_dem)
    assert mask is None
    assert paths == []

    # path_to_mask = [vector, vector]
    config_dem["path_to_mask"] = [
        xdem.examples.get_path("longyearbyen_glacier_outlines"),
        xdem.examples.get_path("longyearbyen_glacier_outlines_2010"),
    ]
    _, inlier_mask, mask_paths = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert mask_paths is not None
    mask_vector = ~gu.Vector(mask_paths[0]).create_mask(output_dem)
    mask_vector_2010 = ~gu.Vector(mask_paths[1]).create_mask(output_dem)
    mask_vector.data = np.ma.filled(mask_vector.data, True)
    mask_vector_2010.data = np.ma.filled(mask_vector_2010.data, True)
    assert inlier_mask.raster_equal(mask_vector & mask_vector_2010)
    assert isinstance(mask_paths, list) and len(mask_paths) == 2
    assert mask_paths == [
        xdem.examples.get_path("longyearbyen_glacier_outlines"),
        xdem.examples.get_path("longyearbyen_glacier_outlines_2010"),
    ]

    mask_vector.to_file(tmp_path / "mask.tif")

    # path_to_mask = [vector, raster]
    config_dem["path_to_mask"] = [xdem.examples.get_path("longyearbyen_glacier_outlines_2010"), tmp_path / "mask.tif"]
    _, inlier_mask, mask_paths = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(mask_vector & mask_vector_2010)
    assert isinstance(mask_paths, list) and len(mask_paths) == 2
    assert mask_paths == [xdem.examples.get_path("longyearbyen_glacier_outlines_2010"), tmp_path / "mask.tif"]

    # path_to_mask = [raster, vector]
    config_dem["path_to_mask"] = [tmp_path / "mask.tif", xdem.examples.get_path("longyearbyen_glacier_outlines_2010")]
    _, inlier_mask, mask_paths = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(mask_vector & mask_vector_2010)
    assert isinstance(mask_paths, list) and len(mask_paths) == 2
    assert mask_paths == [tmp_path / "mask.tif", xdem.examples.get_path("longyearbyen_glacier_outlines_2010")]

    # path_to_mask = [raster, raster]
    mask_vector.data[0, 0], mask_vector_2010.data[0, 0] = False, False
    mask_vector.data[0, 1], mask_vector_2010.data[0, 1] = False, True
    mask_vector.data[0, 2], mask_vector_2010.data[0, 2] = True, False
    mask_vector.data[0, 3], mask_vector_2010.data[0, 3] = True, True
    mask_vector.to_file(tmp_path / "mask.tif")
    mask_vector_2010.to_file(tmp_path / "mask_2010.tif")

    config_dem["path_to_mask"] = [tmp_path / "mask.tif", tmp_path / "mask_2010.tif"]
    _, inlier_mask, mask_paths = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(mask_vector & mask_vector_2010)
    assert isinstance(mask_paths, list) and len(mask_paths) == 2
    assert mask_paths == [tmp_path / "mask.tif", tmp_path / "mask_2010.tif"]

    # path_to_mask = [raster_cropped, raster]
    mask_crop = mask_vector.icrop((0, 0, 500, 600))
    mask_crop.to_file(tmp_path / "mask2.tif")
    config_dem["path_to_mask"] = [tmp_path / "mask.tif", tmp_path / "mask2.tif"]
    _, inlier_mask, mask_paths = Workflows.load_dem(config_dem)
    assert inlier_mask is not None
    assert inlier_mask.raster_equal(mask_vector)
