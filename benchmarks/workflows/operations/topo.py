"""Define topo benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from benchmarks.workflows.config import (
    DEM_CHUNK_SIZES,
    DEM_SIZES,
    RuntimeConfig,
    dem_size_config,
)
from benchmarks.workflows.core import (
    Case,
    Operation,
    comparison,
    execution_cases,
    parameter_config,
)
from benchmarks.workflows.io import write_curved_dem
from xdem.workflows.topo import Topo

ORDER = 30

COMPLETE_CONFIG_TOPO = {
    "inputs": {
        "path_to_elev": "",
        "force_source_nodata": None,
        "force_vcrs": None,
        "path_to_mask": None,
        "downsample": 1,
    },
    "reproject": {"crs": None},
    "outputs": {"level": 1, "path": "outputs", "generate_pdf": True},
    "statistics": ["mean"],
    "terrain_attributes": ["slope", "aspect", "max_curvature"],
}


def topo_options(case: Case, config: RuntimeConfig) -> Mapping[str, Any]:
    """Define workflow options."""

    return {}


def prepare_topo(runner: Any, case: Case) -> None:
    """Prepare the DEM and workflow configuration."""

    write_curved_dem(runner.path("source-dem.tif"), runner.config)
    config = deepcopy(COMPLETE_CONFIG_TOPO)
    config["inputs"]["path_to_elev"] = runner.path("source-dem.tif")
    config["outputs"]["path"] = runner.path("topo-output")
    with open(runner.path("topo-config.yml"), "w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(config, yaml_file, sort_keys=False, allow_unicode=True)


def run_topo(runner: Any, case: Case) -> float:
    """Run the workflow and return its elapsed time."""

    workflow = Topo(runner.path("topo-config.yml"))
    workflow.run()
    if workflow.elapsed is None or not Path(workflow.outputs_folder, "report.html").is_file():
        raise RuntimeError("Topo workflow did not produce its report")

    return workflow.elapsed


TOPO = Operation(
    "topo",
    prepare_topo,
    run_topo,
    topo_options,
    label="Topo",
    order=5,
)
OPERATIONS = (TOPO,)


#####################################
# Define benchmarks and comparisons
#####################################


CASES = execution_cases(
    None,
    "scipy",
    executions=("inmem",),
    labels={"engine": "SciPy"},
)

"""CASES_CHUNKS = execution_cases(
    None,
    "scipy",
    executions=("dask", "multiprocessing"),
    labels={"engine": "SciPy"},
)
"""


def chunk_size(parameter: int | float | None, case: Case) -> Mapping[str, Any]:
    assert parameter is not None
    size = int(parameter)
    return {"chunks": (size, size)}


BENCHMARKS = (
    parameter_config(
        "dem_size",
        DEM_SIZES,
        TOPO,
        CASES,
        dem_size_config,
        parameter_label="Size of dem (pixels per side)",
        parameter_title="dem size",
    ),
    # parameter_config(
    #     "chunk_size",
    #     DEM_CHUNK_SIZES,
    #     TOPO,
    #     CASES_CHUNKS,
    #     chunk_size,
    #     parameter_label="Size of chunks (pixels per side)",
    #     parameter_title="chunk size",
    # ),
)


COMPARISONS = (
    comparison(BENCHMARKS[0], by="execution"),
    # comparison(BENCHMARKS[1], by="execution"),
)
