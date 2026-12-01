"""Benchmark DEM coregistration methods."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import xdem
import xdem.examples
from benchmarks.workflows.config import (
    COREG_ROTATION,
    COREG_TRANSLATION,
    DEM_CHUNK_SIZES,
    DEM_SIZES,
    RuntimeConfig,
    dem_size_config,
)
from benchmarks.workflows.core import Case, Operation, comparison, execution_cases, parameter_config
from benchmarks.workflows.io import write_constant_dem, write_transformed_dem
from xdem.coreg import NuthKaab, VerticalShift
from xdem.coreg.base import Coreg

ORDER = 60

COREG_METHODS: dict[str, type[Coreg]] = {
    "vertical_shift": VerticalShift,
    "nuth_kaab": NuthKaab,
    # "lzd": LZD,
    # "dh_minimize": DhMinimize,
    # "icp": ICP,
    # "cpd": CPD,
}

"""SAMPLING_STRATEGIES = (
    "same_xy",
    "nearest_xy",
    "independent",
)"""

TRANSFORMATIONS = {1: "translation", 2: "rotation", 3: "translation + rotation"}
transformation_note = "(1: translation, 2: rotation, 3: translation + rotation)"


def transformation_config(parameter: int | float | None, case: Case) -> Mapping[str, Any]:
    """Configure translation (1), rotation (2), or both (3) for the moving DEM."""

    translation = COREG_TRANSLATION if parameter in (1, 3) else (0.0, 0.0, 0.0)
    rotation = COREG_ROTATION if parameter in (2, 3) else (0.0, 0.0, 0.0)
    return {
        "x_offset": translation[0],
        "y_offset": translation[1],
        "z_offset": translation[2],
        "x_rotation": rotation[0],
        "y_rotation": rotation[1],
        "z_rotation": rotation[2],
    }


def chunk_size(parameter: int | float | None, case: Case) -> Mapping[str, Any]:
    """Return the chunk size configuration for the given parameter and case."""
    assert parameter is not None
    size = int(parameter)
    return {"chunks": (size, size)}


def coregistration_options(case: Case, config: RuntimeConfig) -> Mapping[str, Any]:
    """Return the coregistration options for the given case and configuration."""
    return {"coreg_method": COREG_METHODS[case.coreg_method](), "random_state": 42}


def prepare_coregistration(runner: Any, case: Case) -> None:
    """Prepare the reference and to-be-aligned DEMs."""
    reference = runner.path("ref-dem.tif")
    write_constant_dem(reference, runner.config, longyearbyen=True)
    write_transformed_dem(reference, runner.path("tba-dem.tif"), runner.config)


def load_coregistration_inputs(runner: Any) -> tuple[Any, Any]:
    """Load and return the reference and to-be-aligned DEMs."""
    ref = runner.make_dem(runner.path("ref-dem.tif"))
    tba = runner.make_dem(runner.path("tba-dem.tif"))
    return (ref.dem, tba.dem) if runner.backend == "dask" else (ref, tba)


def run_coreg_fit(runner: Any, case: Case) -> None:
    """Run the coregistration fit."""
    ref, tba = load_coregistration_inputs(runner)
    options = coregistration_options(case, runner.config)
    coreg = options["coreg_method"]
    if runner.backend == "dask":
        coreg.fit(ref, tba, random_state=options["random_state"])
    else:
        coreg.fit(ref, tba, random_state=options["random_state"])


def prepare_coreg_apply(runner: Any, case: Case) -> None:
    """Prepare the coregistration fit for later application."""
    prepare_coregistration(runner, case)
    options = coregistration_options(case, runner.config)
    ref = xdem.DEM(runner.path("ref-dem.tif"))
    tba = xdem.DEM(runner.path("tba-dem.tif"))
    runner.coreg_fitted = options["coreg_method"].fit(ref, tba, random_state=options["random_state"])


def run_coreg_apply(runner: Any, case: Case) -> float:
    """Apply the prepared transform and compute the result."""
    _, tba = load_coregistration_inputs(runner)
    return runner._compute_dem(runner.coreg_fitted.apply(tba))


COREG_FIT = Operation(
    "coreg_fit",
    prepare_coregistration,
    run_coreg_fit,
    coregistration_options,
    ("coreg_method",),
    call_name=".fit",
    label="Coregistration fit",
)
COREG_APPLY = Operation(
    "coreg_apply",
    prepare_coreg_apply,
    run_coreg_apply,
    coregistration_options,
    ("coreg_method",),
    call_name=".apply",
    label="Coregistration apply",
)
OPERATIONS = (COREG_FIT, COREG_APPLY)

CASES = tuple(
    case
    for method, coreg_class in COREG_METHODS.items()
    for case in execution_cases(
        None,
        None,
        executions=("inmem", "dask"),
        coreg_method=method,
        labels={
            "coreg_method": coreg_class.__name__,
        },
    )
)

CHUNK_CASES = tuple(case for case in CASES if case.coreg_method == "nuth_kaab" and case.execution == "dask")

BENCHMARKS = (
    *(
        parameter_config(
            "dem_size",
            DEM_SIZES,
            operation,
            CASES,
            dem_size_config,
            parameter_label="Size of dem (pixels per side)",
            parameter_title="DEM size",
        )
        for operation in OPERATIONS
    ),
    *(
        parameter_config(
            "transformation",
            tuple(TRANSFORMATIONS),
            operation,
            CASES,
            transformation_config,
            parameter_label=f"Transformation {transformation_note}",
            parameter_title="transformation",
        )
        for operation in OPERATIONS
    ),
)

CHUNK_BENCHMARKS = tuple(
    parameter_config(
        "chunk_size",
        DEM_CHUNK_SIZES,
        operation,
        CHUNK_CASES,
        chunk_size,
        parameter_label="Size of chunks (pixels per side)",
        parameter_title="Chunk size",
    )
    for operation in OPERATIONS
)

COMPARISONS = (
    *(
        comparison(
            benchmark,
            by="coreg_method",
            cases=tuple(case for case in CASES if case.execution == execution),
            slug=f"{benchmark.operation.name.replace('_', '-')}-{execution}-methods-{benchmark.parameter_name.replace('_', '-')}",
        )
        for benchmark in BENCHMARKS
        for execution in ("inmem", "dask")
    ),
    *(
        comparison(
            benchmark,
            by="execution",
            cases=tuple(case for case in CASES if case.coreg_method == method),
            slug=f"{benchmark.operation.name.replace('_', '-')}-{method.replace('_', '-')}-{benchmark.parameter_name.replace('_', '-')}",
        )
        for benchmark in BENCHMARKS
        for method in COREG_METHODS
    ),
    *(comparison(benchmark, by="execution", summary=False) for benchmark in CHUNK_BENCHMARKS),
)

BENCHMARKS = (*BENCHMARKS, *CHUNK_BENCHMARKS)
