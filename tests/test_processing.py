"""
test_processing.py

Description:
This module includes unit tests for processing utility functions.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
import re
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr

from nemo_cookbook import processing


@pytest.fixture
def create_child_dataset():
    """Fixture factory used to generate example NEMO child domain datasets."""
    def _create_child_dataset(grid: str):
        # Define coordinate names and values based on grid type:
        if ('gridT' in grid) or ('gridW' in grid):
            i_values = np.arange(1, 81)
            j_values = np.arange(1, 81)
        elif 'gridU' in grid:
            i_values = np.arange(1, 81) + 0.5
            j_values = np.arange(1, 81)
        elif 'gridV' in grid:
            i_values = np.arange(1, 81)
            j_values = np.arange(1, 81) + 0.5
        elif 'gridF' in grid:
            i_values = np.arange(1, 81) + 0.5
            j_values = np.arange(1, 81) + 0.5
        else:
            raise ValueError(f"Unrecognised grid type: {grid}")

        # Define example xr.Dataset:
        ds = xr.Dataset(
            coords={
                "i2": ("i2", i_values),
                "j2": ("j2", j_values),
            },
            attrs={
                'rx': 2,
                'ry': 2,
                'imin': 10,
                'imax': 50,
                'jmin': 10,
                'jmax': 50,
                }
        )
        return ds

    return _create_child_dataset


@pytest.mark.parametrize("grid", ['gridT', 'gridU', 'gridV', 'gridW', 'gridF'])
def test_add_child_parent_indices(create_child_dataset, grid):
    # -- Create example child dataset -- #
    ds = create_child_dataset(grid=grid)
    ds_out = processing._add_parent_indices(ds=ds, grid=grid, parent="/", label='2')
    # -- Verify type -- #
    assert isinstance(ds_out, xr.Dataset)
    # -- Verify coords -- #
    assert 'i_i2' in ds_out.coords
    assert 'j_j2' in ds_out.coords
    # -- Verify coord values -- #
    if ('gridT' in grid) or ('gridW' in grid):
        assert all(ds_out['i_i2'] % 1 == 0)
        assert all(ds_out['j_j2'] % 1 == 0)
    elif 'gridU' in grid:
        assert all(ds_out['i_i2'] % 1 == 0.5)
        assert all(ds_out['j_j2'] % 1 == 0)
    elif 'gridV' in grid:
        assert all(ds_out['i_i2'] % 1 == 0)
        assert all(ds_out['j_j2'] % 1 == 0.5)
    elif 'gridF' in grid:
        assert all(ds_out['i_i2'] % 1 == 0.5)
        assert all(ds_out['j_j2'] % 1 == 0.5)

@pytest.mark.parametrize("grid", ['gridT', 'gridU', 'gridV', 'gridW', 'gridF'])
def test_add_grandchild_parent_indices(create_child_dataset, grid):
    # -- Create example grandchild dataset -- #
    ds = create_child_dataset(grid=grid)
    ds_out = processing._add_parent_indices(ds=ds, grid=grid, parent="1", label='2')
    # -- Verify type -- #
    assert isinstance(ds_out, xr.Dataset)
    # -- Verify coords -- #
    assert 'i1_i2' in ds_out.coords
    assert 'j1_j2' in ds_out.coords
    # -- Verify coord values -- #
    if ('gridT' in grid) or ('gridW' in grid):
        assert all(ds_out['i1_i2'] % 1 == 0)
        assert all(ds_out['j1_j2'] % 1 == 0)
    elif 'gridU' in grid:
        assert all(ds_out['i1_i2'] % 1 == 0.5)
        assert all(ds_out['j1_j2'] % 1 == 0)
    elif 'gridV' in grid:
        assert all(ds_out['i1_i2'] % 1 == 0)
        assert all(ds_out['j1_j2'] % 1 == 0.5)
    elif 'gridF' in grid:
        assert all(ds_out['i1_i2'] % 1 == 0.5)
        assert all(ds_out['j1_j2'] % 1 == 0.5)


@pytest.mark.parametrize("grid", ['gridT', 'gridU', 'gridV', 'gridW', 'gridF'])
@pytest.mark.parametrize("offset_i, offset_j", [(0, 0), (0, 1), (1, 1)])
def test_add_parent_indices_values(create_child_dataset, grid, offset_i, offset_j):
    # -- Create example child dataset (imin=10, imax=50, jmin=10, jmax=50, rx=ry=2) -- #
    ds = create_child_dataset(grid=grid)
    ds_out = processing._add_parent_indices(ds=ds, grid=grid, parent="/", label='2',
                                            offset_i=offset_i, offset_j=offset_j
                                            )
    # -- Verify child covers parent cells (imin + offset_i, ..., imax - 1 + offset_i) -- #
    di = 0.5 if grid in ['gridU', 'gridF'] else 0
    dj = 0.5 if grid in ['gridV', 'gridF'] else 0
    i_expected = np.repeat(np.arange(10, 50) + offset_i + di, 2)
    j_expected = np.repeat(np.arange(10, 50) + offset_j + dj, 2)
    np.testing.assert_array_equal(ds_out['i_i2'].values, i_expected)
    np.testing.assert_array_equal(ds_out['j_j2'].values, j_expected)


@pytest.mark.parametrize("nx, ny, expected", [(80, 80, (0, 0)), (88, 88, (4, 4)), (82, 88, (1, 4))])
def test_infer_child_nbghost(nx, ny, expected):
    # -- Verify number of ghost cells inferred from child domain size -- #
    nbghost = processing._infer_child_nbghost(nx=nx, ny=ny, imin=10, imax=50, jmin=10, jmax=50, rx=2, ry=2)
    assert nbghost == expected


@pytest.mark.parametrize("nx, ny", [(79, 80), (80, 81), (78, 80)])
def test_infer_child_nbghost_errors(nx, ny):
    # -- Verify ValueError for child domain sizes inconsistent with nest properties -- #
    with pytest.raises(ValueError, match="is inconsistent with the nest properties"):
        processing._infer_child_nbghost(nx=nx, ny=ny, imin=10, imax=50, jmin=10, jmax=50, rx=2, ry=2)


def test_get_child_indices():
    # -- Create example child indices -- #
    indices = processing._get_child_indices(imin=10, imax=50, jmin=10, jmax=50,
                                            rx=2, ry=2, nbghost_child=4
                                            )
    # -- Verify type -- #
    assert isinstance(indices, tuple)
    assert all(isinstance(i, int) for i in indices)
    # -- Verify values -- #
    assert len(indices) == 4
    assert indices == (4, 83, 4, 83)


class TestCheckGridDims():
    def test_check_domain_grid_dims(self):
        # -- Create example dataset -- #
        ds = xr.Dataset(coords={"z": ("z", np.arange(1, 51))})
        # -- Verify KeyError -- #
        core_dims = ['nav_lev', 'y', 'x']
        expected_str = f"is missing or exceeding required dimensions {tuple(core_dims)} expected for domain dataset."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._check_grid_dims(ds=ds, grid="domain")


    def test_check_2d_grid_dims(self):
        # -- Create example dataset -- #
        ds = xr.Dataset()
        # -- Verify KeyError -- #
        grid = "gridT"
        core_dims = ['time_counter', 'y', 'x']
        expected_str = f"missing one or more required dimensions {tuple(core_dims)} in {grid} dataset."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._check_grid_dims(ds=ds, grid=grid)


    def test_check_3d_grid_dims(self):
        # -- Create example dataset -- #
        ds = xr.Dataset(coords={"deptht": ("deptht", np.arange(1, 51))})
        # -- Verify KeyError -- #
        grid = "gridT"
        core_dims = ['time_counter', 'deptht', 'y', 'x']
        expected_str = f"missing one or more required dimensions {tuple(core_dims)} in {grid} dataset."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._check_grid_dims(ds=ds, grid=grid)


class TestCheckGridDatasets():
    def test_check_missing_domain_dataset(self):
        # -- Create example datatree dict -- #
        d_example = {
            "gridT": xr.Dataset(),
        }
        # -- Verify KeyError -- #
        expected_str = "missing 'domain': xarray Dataset in dictionary."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._check_grid_datasets(d=d_example)

    def test_check_incompatible_dataset(self):
        # -- Create example datatree dict -- #
        d_example = {
            "domain": xr.Dataset(),
            "gridX": xr.Dataset(),
        }
        # -- Verify ValueError -- #
        grid_keys = ['domain', 'gridT', 'gridU', 'gridV', 'gridW', 'gridF', 'icemod']
        expected_str = f"incompatible key in {d_example.keys()}. Expecting {grid_keys}."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._check_grid_datasets(d=d_example)

    def test_check_dataset_types(self):
        # -- Create example datatree dict -- #
        d_example = {
            "domain": xr.Dataset(),
            "gridT": "not a dataset",
        }
        # -- Verify TypeError -- #
        expected_str = "input dictionary should contain only (str: xarray Dataset) entries."
        with pytest.raises(TypeError, match=re.escape(expected_str)):
            processing._check_grid_datasets(d=d_example)

    def test_fill_missing_grids(self, mocker):
        mocker.patch("nemo_cookbook.processing._check_grid_dims", MagicMock())
        # -- Create example datatree dict -- #
        d_example = {
            "domain": xr.Dataset(),
            "gridT": xr.Dataset(),
        }
        # -- Verify missing grid types -- #
        result = processing._check_grid_datasets(d_example)
        grid_keys = ['domain', 'gridT', 'gridU', 'gridV', 'gridW', 'gridF', 'icemod']
        assert set(result.keys()) == set(grid_keys)
        for key in grid_keys:
            assert isinstance(result[key], xr.Dataset)

class TestMergeIcemod():
    def test_merge_icemod(self):
        # -- Create example T-grid & icemod datasets with identical time_counter -- #
        ds_gridT = xr.Dataset({"tos": ("time_counter", [1.0, 2.0])}, coords={"time_counter": [0, 1]})
        ds_icemod = xr.Dataset({"siconc": ("time_counter", [0.1, 0.2])}, coords={"time_counter": [0, 1]})
        # -- Verify sea ice variables are merged into T-grid dataset -- #
        result = processing._merge_icemod(ds_gridT=ds_gridT, ds_icemod=ds_icemod)
        assert set(result.data_vars) == {"tos", "siconc"}
        np.testing.assert_array_equal(result["time_counter"].values, [0, 1])
        np.testing.assert_allclose(result["siconc"].values, [0.1, 0.2])

    def test_merge_icemod_time_mismatch(self):
        # -- Create example T-grid & icemod datasets with mismatched time_counter -- #
        ds_gridT = xr.Dataset({"tos": ("time_counter", [1.0, 2.0])}, coords={"time_counter": [0, 1]})
        ds_icemod = xr.Dataset({"siconc": ("time_counter", [0.1, 0.2])}, coords={"time_counter": [1, 2]})
        # -- Verify ValueError rather than silently relabelling sea ice variables -- #
        with pytest.raises(ValueError, match=re.escape("icemod and gridT datasets must share identical index coordinates")):
            processing._merge_icemod(ds_gridT=ds_gridT, ds_icemod=ds_icemod)


class TestOpenGridDatasets():
    def test_missing_domain_key(self):
        # -- Create example paths dict -- #
        d_in = {'gridT': 'gridT.nc'}
        # -- Verify KeyError -- #
        expected_str = "missing 'domain' key in paths dictionary"
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._open_grid_datasets(d_in=d_in)
 
    def test_invalid_domain_path(self, mocker):
        mocker.patch("nemo_cookbook.processing.xr.open_dataset", side_effect=FileNotFoundError("/invalid/path/to/domain.nc"))
        mocker.patch("nemo_cookbook.processing._check_grid_dims", MagicMock())
        # -- Create example paths dict -- #
        d_in = {"domain": "/invalid/path/to/domain.nc"}
        # -- Verify FileNotFoundError -- #
        with pytest.raises(FileNotFoundError, match="could not open domain configuration file"):
            processing._open_grid_datasets(d_in=d_in)

    def test_grid_file_not_found(self, mocker):
        mocker.patch("nemo_cookbook.processing.xr.open_dataset", side_effect=[xr.Dataset(), FileNotFoundError("gridT.nc")])
        mocker.patch("nemo_cookbook.processing.glob.glob", return_value=['gridT.nc'])
        mocker.patch("nemo_cookbook.processing._check_grid_dims", MagicMock())
        # -- Create example paths dict -- #
        d_in = {'domain': '/path/to/domain.nc', 'gridT': '/path/to/gridT.nc'}
        # -- Verify FileNotFoundError -- #
        with pytest.raises(FileNotFoundError, match="could not open gridT file"):
            processing._open_grid_datasets(d_in=d_in)

    def test_grid_datasets_type(self, mocker):
        mocker.patch("nemo_cookbook.processing.xr.open_dataset", return_value=xr.Dataset())
        mocker.patch("nemo_cookbook.processing.glob.glob", return_value=['/path/to/gridT.nc'])
        mocker.patch("nemo_cookbook.processing._check_grid_dims", MagicMock())
        # -- Create example paths dict -- #
        d_in = {'domain': '/path/to/domain.nc', 'gridT': '/path/to/gridT.nc'}
        # -- Verify types -- #
        result = processing._open_grid_datasets(d_in=d_in)
        assert isinstance(result, dict)
        assert all(isinstance(ds, xr.Dataset) for ds in result.values())
        assert result.keys() == {'domain', 'gridT', 'gridU', 'gridV', 'gridW', 'gridF'}

    def test_grid_mfdatasets_type(self, mocker):
        mocker.patch("nemo_cookbook.processing.xr.open_dataset", return_value=xr.Dataset())
        mocker.patch("nemo_cookbook.processing.glob.glob", return_value=['/path/to/1_gridT.nc', '/path/to/2_gridT.nc'])
        mocker.patch("nemo_cookbook.processing.xr.open_mfdataset", return_value=xr.Dataset())
        mocker.patch("nemo_cookbook.processing._check_grid_dims", MagicMock())
        # -- Create example paths dict -- #
        d_in = {'domain': '/path/to/domain.nc', 'gridT': '/path/to/*_gridT.nc'}
        # -- Verify types -- #
        result = processing._open_grid_datasets(d_in=d_in)
        assert isinstance(result, dict)
        assert all(isinstance(ds, xr.Dataset) for ds in result.values())
        assert result.keys() == {'domain', 'gridT', 'gridU', 'gridV', 'gridW', 'gridF'}


class TestCreateDatatreeDictNests():
    NEST = {"parent": "/", "rx": 3, "ry": 3, "imin": 2, "imax": 5, "jmin": 2, "jmax": 5, "iperio": False}

    @pytest.mark.parametrize("d_child, d_grandchild", [({"1": {}}, None), (None, {"2": {}})])
    def test_missing_nests(self, d_child, d_grandchild):
        # -- Verify ValueError when nests dict is missing -- #
        expected_str = "`nests` dictionary must be provided when defining NEMO child or grandchild domains."
        with pytest.raises(ValueError, match=re.escape(expected_str)):
            processing.create_datatree_dict(d_parent={}, d_child=d_child, d_grandchild=d_grandchild, nests=None)

    def test_grandchild_without_child(self):
        # -- Verify ValueError when grandchild domain has no child domain -- #
        expected_str = "NEMO grandchild domains require their parent child domains to be defined."
        with pytest.raises(ValueError, match=re.escape(expected_str)):
            processing.create_datatree_dict(d_parent={}, d_grandchild={"2": {}}, nests={"2": self.NEST})

    @pytest.mark.parametrize("key", ["10", "0", "a"])
    def test_invalid_nest_number(self, key):
        # -- Verify ValueError for nested domains not numbered with a single digit (1-9) -- #
        expected_str = f"NEMO nested domain '{key}' must be numbered with a single digit (1-9)."
        with pytest.raises(ValueError, match=re.escape(expected_str)):
            processing.create_datatree_dict(d_parent={}, d_child={key: {}}, nests={key: self.NEST})

    def test_nest_not_found(self):
        # -- Verify KeyError when nested domain is missing from nests dict -- #
        with pytest.raises(KeyError, match=re.escape("nested domain '1' not found in nests dict.")):
            processing.create_datatree_dict(d_parent={}, d_child={"1": {}}, nests={"2": self.NEST})

    @pytest.mark.parametrize("missing", ["parent", "rx", "iperio"])
    def test_nest_missing_keys(self, missing):
        # -- Verify KeyError when nests dict is missing required keys -- #
        nest = {key: value for key, value in self.NEST.items() if key != missing}
        with pytest.raises(KeyError, match=re.escape(f"nests dict '1' is missing required keys ['{missing}'].")):
            processing.create_datatree_dict(d_parent={}, d_child={"1": {}}, nests={"1": nest})


class TestAddScaleFactorsAndCoords():
    @staticmethod
    def _domain(drop: str | None = None) -> xr.Dataset:
        """Create a synthetic domain dataset with T-grid scale factors & coordinates."""
        ds = xr.Dataset({var: (("y", "x"), np.ones((2, 3))) for var in ["e1t", "e2t", "glamt", "gphit"]})
        ds["gdept_1d"] = ("nav_lev", np.arange(4.0))
        return ds.drop_vars(drop) if drop is not None else ds

    def test_add_scale_factors_and_coords(self):
        # -- Verify T-grid scale factors & coordinates are added -- #
        result = processing._add_scale_factors_and_coords(grid_type="t", ds_grid=xr.Dataset(), ds_domain=self._domain())
        assert {"e1t", "e2t"}.issubset(result.data_vars)
        assert {"glamt", "gphit", "deptht"}.issubset(result.coords)

    @pytest.mark.parametrize("var", ["e1t", "e2t", "glamt", "gphit"])
    def test_missing_scale_factor_or_coord(self, var):
        # -- Verify KeyError naming the missing domain variable -- #
        expected_str = "missing required T-grid scale factor or coordinate in domain dataset"
        with pytest.raises(KeyError, match=re.escape(expected_str)) as exc:
            processing._add_scale_factors_and_coords(grid_type="t", ds_grid=xr.Dataset(), ds_domain=self._domain(drop=var))
        assert var in str(exc.value)

    def test_missing_3d_vertical_coord(self):
        # -- Verify specific KeyError for missing 3-dimensional vertical reference coordinates -- #
        expected_str = "missing required 3-dimensional vertical reference coordinate 'gdept_0' in domain dataset."
        with pytest.raises(KeyError, match=re.escape(expected_str)):
            processing._add_scale_factors_and_coords(grid_type="t", ds_grid=xr.Dataset(), ds_domain=self._domain(), vco="3d")
