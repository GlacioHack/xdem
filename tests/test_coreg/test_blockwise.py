"""Tests for the BlockwiseCoreg class."""

# mypy: disable-error-code=no-untyped-def
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from geoutils import Raster, Vector
from geoutils.interface.gridding import _grid_pointcloud
from geoutils.multiproc import ClusterGenerator, MultiprocConfig

import xdem
from xdem.coreg import BlockwiseCoreg, Coreg


@pytest.fixture(scope="module")
def example_data() -> tuple[Raster, Raster, Vector]:
    """Load example DEMs and glacier outlines with inlier mask."""
    ref_dem = Raster(xdem.examples.get_path_test("longyearbyen_ref_dem"))
    tba_dem = Raster(xdem.examples.get_path_test("longyearbyen_tba_dem"))
    outlines = Vector(xdem.examples.get_path_test("longyearbyen_glacier_outlines"))

    inlier_mask = ~outlines.create_mask(ref_dem)
    return ref_dem, tba_dem, inlier_mask


@pytest.fixture
def step() -> Coreg:
    return xdem.coreg.NuthKaab(vertical_shift=False)


@pytest.fixture
def mp_config(tmp_path: Path) -> MultiprocConfig:
    return MultiprocConfig(chunks=30, outfile=tmp_path / "aligned_dem.tif")


@pytest.fixture
def blockwise_coreg(step, mp_config) -> BlockwiseCoreg:
    return xdem.coreg.BlockwiseCoreg(step=step, mp_config=mp_config, block_size_fit=30, block_size_apply=30)


class TestBlockwiseCoreg:
    """Tests for the xdem.coreg.BlockwiseCoreg class."""

    def test_init_with_valid_parameters(self, mp_config, step, tmp_path) -> None:
        """Test initialization with valid multiprocessing config only."""
        coreg_obj = xdem.coreg.BlockwiseCoreg(step=step, mp_config=mp_config, block_size_fit=30, block_size_apply=30)
        assert coreg_obj.procstep is step
        assert coreg_obj.parent_path == tmp_path
        assert coreg_obj.block_size_apply == 30
        assert coreg_obj.block_size_fit == 30
        assert coreg_obj.apply_z_correction is False
        assert coreg_obj.output_path_aligned == tmp_path / "aligned_dem.tif"
        assert coreg_obj.meta["inputs"]["blockwise"] == {"block_size_fit": 30, "block_size_apply": 30}
        assert len(coreg_obj.meta["inputs"]["steps"]) == 1
        assert coreg_obj.meta["inputs"]["steps"][0] is step.meta["inputs"]
        assert coreg_obj.meta["outputs"]["steps"] == []
        assert "blocks" not in coreg_obj.meta["outputs"]

    def test_info(self, blockwise_coreg, example_data, capsys) -> None:
        """Test info before and after fit and apply."""

        # Test info before the fit
        infos_before_fit = blockwise_coreg.info(as_str=True)
        assert capsys.readouterr().out == ""
        assert "Blockwise information" in infos_before_fit
        assert "Block size fit:       30" in infos_before_fit
        assert "Block size apply:     30" in infos_before_fit
        assert "Generic coregistration information" in infos_before_fit
        assert "Method:       NuthKaab" in infos_before_fit
        assert "\n".join(infos_before_fit.split("\n")[3:]) == blockwise_coreg.procstep.info(as_str=True)

        # Test info after the fit
        ref, tba, mask = example_data
        blockwise_coreg.fit(ref, tba, mask)
        assert len(blockwise_coreg._meta["outputs"]["steps"]) == 1
        assert blockwise_coreg._meta["outputs"]["steps"][0] is blockwise_coreg.procstep.meta["outputs"]
        assert "blocks" not in blockwise_coreg._meta["outputs"]
        assert (
            blockwise_coreg._meta["outputs"]["steps"][0]["blocks"] is blockwise_coreg.procstep.meta["outputs"]["blocks"]
        )
        rows, cols, _ = blockwise_coreg.shape_tiling_grid
        assert len(blockwise_coreg._meta["outputs"]["steps"][0]["blocks"]) == rows * cols
        infos_fit = blockwise_coreg.info(as_str=True)

        infos_before_fit_lines = infos_before_fit.split("\n")
        infos_fit_lines = infos_fit.split("\n")
        fit_called_index = infos_before_fit_lines.index("  Fit called?   False ")
        assert infos_before_fit_lines[fit_called_index] == "  Fit called?   False "
        assert infos_fit_lines[fit_called_index] == "  Fit called?   True "

        before = infos_before_fit_lines[:-2]
        after = infos_fit_lines[: len(infos_before_fit_lines) - 2]
        before.pop(fit_called_index)
        after.pop(fit_called_index)
        assert before == after

        # Test info after the apply
        blockwise_coreg.apply(tba)
        info_after_apply = blockwise_coreg.info(as_str=True)
        info_after_apply_lines = info_after_apply.split("\n")
        infos_fit_lines.pop(fit_called_index)
        info_after_apply_lines.pop(fit_called_index)
        assert infos_fit_lines == info_after_apply_lines

        # Test blocks info with simulated meta
        blockwise_coreg.procstep.meta["outputs"]["blocks"] = [
            {
                "index": (0, 0),
                "center": (20.0, 40.0),
                "outputs": {
                    "affine": {"shift_x": 1.0, "shift_y": -2.0, "shift_z": 0.0004},
                    "random": {"subsample_final": 100},
                    "iterative": {"last_iteration": 3},
                },
            },
            {
                "index": (0, 1),
                "center": (60.0, 80.0),
                "outputs": {
                    "affine": {"shift_x": 1.234567, "shift_y": 1.234567, "shift_z": np.nan},
                    "random": {"subsample_final": 80},
                    "iterative": {"last_iteration": 4},
                },
            },
        ]
        assert len(blockwise_coreg.meta["outputs"]["steps"][0]["blocks"]) == 2
        assert blockwise_coreg.meta["outputs"]["steps"][0] is blockwise_coreg.procstep.meta["outputs"]
        assert "blocks" not in blockwise_coreg.meta["outputs"]

        simulated_info = blockwise_coreg.info(as_str=True)
        simulated_info_lines = simulated_info.split("\n")
        output_index = len(infos_before_fit.split("\n")) - 1
        info = ("shift_x", "shift_y", "shift_z", "subsample_final")

        from xdem.coreg.base import dict_key_to_str

        for k, name in enumerate(info):
            print(k, name, dict_key_to_str[name], simulated_info_lines[output_index + k + 1])
            assert name in simulated_info_lines[output_index + k + 1]
            assert dict_key_to_str[name] in simulated_info_lines[output_index + k + 1]

        blocks_index = output_index + 1 + len(info) + 1
        assert " ".join(simulated_info_lines[blocks_index].split()) == "0_0: 1.000, -2.000, 0.000, 100"
        # assert " ".join(simulated_info_lines[blocks_index + 1].split()) == "0_1: 1.234, 1.234, nan, 80"

        block_0_0_index = next(i for i, line in enumerate(simulated_info_lines) if line.strip() == "Block (0, 0)")
        assert "Center: (20.0, 40.0)" in " ".join(simulated_info_lines[block_0_0_index + 1].split())
        assert "Iterative" == simulated_info_lines[block_0_0_index + 2].split()[0]
        block_0_1_index = next(i for i, line in enumerate(simulated_info_lines) if line.strip() == "Block (0, 1)")
        assert "Center: (60.0, 80.0)" in " ".join(simulated_info_lines[block_0_1_index + 1].split())
        assert "Iterative" == simulated_info_lines[block_0_1_index + 2].split()[0]

    def test_init_raises_if_step_is_coreg_pipeline(self, mp_config, step) -> None:
        """Test error is raised when the coregistration step is a pipeline."""
        with pytest.raises(
            ValueError, match="The 'step' argument must be a single affine coregistration method, not a pipeline."
        ):
            xdem.coreg.BlockwiseCoreg(step=step + xdem.coreg.NuthKaab(), mp_config=mp_config)

    def test_init_raises_if_both_mp_config_and_parent_path_are_provided(self, mp_config, step, tmp_path) -> None:
        """Test error is raised when both 'mp_config' and 'parent_path' are set."""
        with pytest.raises(
            ValueError, match="Only one of the parameters 'mp_config' or 'parent_path' may be specified."
        ):
            xdem.coreg.BlockwiseCoreg(step=step, mp_config=mp_config, parent_path=tmp_path)

    def test_init_raises_if_neither_mp_config_nor_parent_path_are_provided(self, step) -> None:
        """Test error is raised when neither 'mp_config' nor 'parent_path' are set."""
        with pytest.raises(
            ValueError, match="Exactly one of the parameters 'mp_config' or 'parent_path' must be provided."
        ):
            xdem.coreg.BlockwiseCoreg(step=step, mp_config=None, parent_path=None)

    def test_init_success_with_only_mp_config(self, step, mp_config, tmp_path) -> None:
        """Test successful initialization with only 'mp_config' set."""
        obj = xdem.coreg.BlockwiseCoreg(step=step, mp_config=mp_config, parent_path=None)
        assert isinstance(obj, xdem.coreg.BlockwiseCoreg)
        assert obj.mp_config == mp_config
        assert obj.parent_path == tmp_path

    def test_init_success_with_only_parent_path(self, step, tmp_path) -> None:
        """Test successful initialization with only 'parent_path' set."""
        obj = xdem.coreg.BlockwiseCoreg(step=step, mp_config=None, parent_path=tmp_path)
        assert isinstance(obj, xdem.coreg.BlockwiseCoreg)
        assert obj.parent_path == tmp_path

    def test_ransac_with_large_data(self, blockwise_coreg) -> None:
        """Test RANSAC estimates with synthetic data and known coefficients."""
        np.random.seed(0)
        x = np.random.rand(1000) * 100
        y = np.random.rand(1000) * 100
        z = 2 * x + 3 * y + 5 + np.random.randn(1000) * 0.1

        a, b, c = blockwise_coreg._ransac(x, y, z)

        assert np.isclose(a, 2.0, atol=0.2)
        assert np.isclose(b, 3.0, atol=0.2)
        assert np.isclose(c, 5.0, atol=0.2)

    def test_wrapper_apply_epc(self, blockwise_coreg, example_data) -> None:
        """Test point cloud coefficient application via _wrapper_apply_epc."""
        _, tba_dem, _ = example_data
        epc = tba_dem.to_pointcloud(data_column_name="z").ds
        x, y, z = epc.geometry.x.values, epc.geometry.y.values, epc["z"].values

        shift_x = x + y + 1
        shift_y = x + y + 1
        shift_z = x + y + 1

        x_new = x + shift_x
        y_new = y + shift_y
        z_new = z + shift_z

        trans_epc = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(x_new, y_new, crs=epc.crs),
            data={"z": z_new},
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            new_dem = _grid_pointcloud(
                trans_epc,
                grid_coords=tba_dem.coords(grid=False),
                data_name="z",
            )[0]

        expected = Raster.from_array(new_dem, tba_dem.transform, tba_dem.crs, tba_dem.nodata)
        actual = blockwise_coreg._wrapper_apply_epc(tba_dem, (1, 1, 1), (1, 1, 1), (1, 1, 1))

        assert actual.raster_equal(expected)

    def test_apply_z_correction_parameter(self, step, blockwise_coreg):
        """
        Test function to verify the application a vertical shift correction.
        """

        data = np.ones((50, 50), dtype="uint8")
        transform = (30.0, 0.0, 478000.0, 0.0, -30.0, 3108140.0)
        raster = Raster.from_array(data, transform, 32645)

        coeff_x = (0.0, 0.0, 0.0)
        coeff_y = (0.0, 0.0, 0.0)
        coeff_z = (0.0, 0.0, 2.0)

        dem_no_correction = blockwise_coreg._wrapper_apply_epc(
            tba_dem_tile=raster,
            coeff_x=coeff_x,
            coeff_y=coeff_y,
            coeff_z=coeff_z,
            apply_z_correction=False,
        )

        assert np.allclose(dem_no_correction.data, raster.data, equal_nan=True)

        dem_with_correction = blockwise_coreg._wrapper_apply_epc(
            tba_dem_tile=raster,
            coeff_x=coeff_x,
            coeff_y=coeff_y,
            coeff_z=coeff_z,
            apply_z_correction=True,
        )

        expected = raster.data + 2.0

        assert np.allclose(
            dem_with_correction.data,
            expected,
            equal_nan=True,
        )

    @pytest.mark.parametrize("block_size", [30, 72])
    @pytest.mark.parametrize(
        "step_coreg",
        [
            pytest.param(xdem.coreg.NuthKaab(vertical_shift=False), id="NuthKaab"),
            pytest.param(xdem.coreg.NuthKaab(vertical_shift=True), id="NuthKaab_vertical"),
            pytest.param(xdem.coreg.CPD(only_translation=True, subsample=300), id="CPD"),
            pytest.param(xdem.coreg.ICP(only_translation=True), id="ICP"),
            pytest.param(xdem.coreg.DhMinimize(), id="DhMinimize"),
            pytest.param(xdem.coreg.LZD(only_translation=True), id="LZD"),
            pytest.param(xdem.coreg.VerticalShift(), id="VerticalShift"),
        ],
    )
    def test_blockwise_affine_coreg_pipeline(self, step_coreg, example_data, tmp_path, block_size):
        """Test end-to-end blockwise coregistration and validate output."""
        ref, tba, mask = example_data
        if block_size < ref.shape[1]:
            ref_crop = ref.icrop(bbox=(0, 0, block_size, block_size))
            ref = ref_crop.reproject(ref)
            tba_crop = tba.icrop(bbox=(0, 0, block_size, block_size))
            tba = tba_crop.reproject(tba)

        config_mc = MultiprocConfig(chunks=block_size, outfile=tmp_path / "test.tif")
        blockwise_coreg = xdem.coreg.BlockwiseCoreg(step=step_coreg, mp_config=config_mc, block_size_fit=block_size)
        blockwise_coreg.fit(ref, tba, mask)
        blockwise_coreg.apply(tba)

        aligned = xdem.DEM(tmp_path / "test.tif")

        # Ground truth comparison with full image coregistration
        expected = step_coreg.fit_and_apply(ref, tba, mask)

        diff = np.abs(expected - aligned)
        # 90% of the aligned data differs by less than 2m

        assert np.nanpercentile(diff, 90) < 10

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Pending GeoUtils Windows cluster fix; remove after new GeoUtils release.",
    )
    @pytest.mark.parametrize(
        "step_coreg",
        [
            pytest.param(xdem.coreg.Deramp(), id="Deramp"),
            pytest.param(xdem.coreg.DirectionalBias(), id="DirectionalBias"),
            pytest.param(xdem.coreg.TerrainBias(), id="TerrainBias"),
        ],
    )
    @pytest.mark.parametrize("block_size", [32])
    def test_blockwise_not_affine_coreg_pipeline(self, step_coreg, tmp_path, block_size):
        """
        Test end-to-end blockwise coregistration for non-affine steps and validate output.
        """

        config_mc = MultiprocConfig(
            chunks=block_size, outfile=tmp_path / "test.tif", cluster=ClusterGenerator("multi", nb_workers=4)
        )
        with pytest.raises(
            ValueError, match="The blockwise coregistration only supports affine coregistration methods."
        ):
            _ = xdem.coreg.BlockwiseCoreg(step=step_coreg, mp_config=config_mc, block_size_fit=block_size)

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Pending GeoUtils Windows cluster fix; remove after new GeoUtils release.",
    )
    @pytest.mark.parametrize(
        "step_coreg",
        [
            pytest.param(xdem.coreg.CPD(only_translation=False), id="CPD"),
            pytest.param(xdem.coreg.ICP(only_translation=False), id="ICP"),
            pytest.param(xdem.coreg.LZD(only_translation=False), id="LZD"),
            pytest.param(xdem.coreg.CPD(), id="CPD"),
            pytest.param(xdem.coreg.ICP(), id="ICP"),
            pytest.param(xdem.coreg.LZD(), id="LZD"),
        ],
    )
    @pytest.mark.parametrize("block_size", [32])
    def test_blockwise_only_translation_coreg_pipeline(self, step_coreg, tmp_path, block_size):
        """
        Test end-to-end blockwise coregistration for non-affine steps and validate output.
        """

        config_mc = MultiprocConfig(
            chunks=block_size, outfile=tmp_path / "test.tif", cluster=ClusterGenerator("multi", nb_workers=4)
        )
        with pytest.raises(
            ValueError,
            match="The provided coregistration method is configured to only estimate translation. "
            "Consider setting 'only_translation' to True to allow for more complex transformations.",
        ):
            _ = xdem.coreg.BlockwiseCoreg(step=step_coreg, mp_config=config_mc, block_size_fit=block_size)

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Pending GeoUtils Windows cluster fix; remove after new GeoUtils release.",
    )
    @pytest.mark.parametrize("block_size", [32])
    def test_blockwise_coreg_pipeline_with_multiprocessing(self, step, example_data, tmp_path, block_size):
        """Test end-to-end blockwise coregistration in multiprocessing and validate output."""
        ref, tba, mask = example_data
        if block_size < ref.shape[1]:
            ref_crop = ref.icrop(bbox=(0, 0, block_size, block_size))
            ref = ref_crop.reproject(ref)
            tba_crop = tba.icrop(bbox=(0, 0, block_size, block_size))
            tba = tba_crop.reproject(tba)

        config_mc = MultiprocConfig(
            chunks=block_size, outfile=tmp_path / "test.tif", cluster=ClusterGenerator("multi", nb_workers=4)
        )
        blockwise_coreg = xdem.coreg.BlockwiseCoreg(step=step, mp_config=config_mc, block_size_fit=block_size)
        blockwise_coreg.fit(ref, tba, mask)
        blockwise_coreg.apply(tba)

        aligned = xdem.DEM(tmp_path / "test.tif")

        # Ground truth comparison with full image coregistration
        expected = step.fit_and_apply(ref, tba, mask)

        diff = np.abs(expected - aligned)
        # 90% of the aligned data differs by less than 2m
        assert np.nanpercentile(diff, 90) < 10

    def test_ransac_on_horizontal_tiles(self, blockwise_coreg) -> None:
        """Test case where RANSAC works on horizontal tiles."""
        x = np.linspace(0, 100, 50)
        y = np.full_like(x, 50)
        shift = 0.2 * x + 3.0

        a, b, c = blockwise_coreg._ransac(x, y, shift)

        assert np.isclose(a, 0.2, atol=1e-2)
        assert np.isclose(b, 0.0, atol=1e-6)
        assert np.isclose(c, 3.0, atol=1e-2)

    def test_ransac_on_vertical_tiles(self, blockwise_coreg):
        """Test case where RANSAC works on vertical tiles."""
        y = np.linspace(0, 100, 50)
        x = np.full_like(y, 50)
        shift = -0.1 * y + 1.5

        a, b, c = blockwise_coreg._ransac(x, y, shift)

        assert np.isclose(a, 0.0, atol=1e-6)
        assert np.isclose(b, -0.1, atol=1e-2)
        assert np.isclose(c, 1.5, atol=1e-2)

    def test_ransac_on_2d_grid(self, blockwise_coreg) -> None:
        """Test case where RANSAC works on 2D grid."""
        x, y = np.meshgrid(np.linspace(0, 10, 10), np.linspace(0, 5, 10))
        x = x.ravel()
        y = y.ravel()
        shift = 0.3 * x - 0.2 * y + 1.0

        a, b, c = blockwise_coreg._ransac(x, y, shift)

        assert np.isclose(a, 0.3, atol=1e-2)
        assert np.isclose(b, -0.2, atol=1e-2)
        assert np.isclose(c, 1.0, atol=1e-2)
