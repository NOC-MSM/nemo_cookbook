"""
test_nemodataarray_core.py

Description:
This module includes unit tests for the NEMODataArray class core
operation methods using the idealised global and regional NEMODataTree
fixtures from conftest.py.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
import re

import cartopy
import numpy as np
import pytest
import xarray as xr

from nemo_cookbook.nemodataarray import NEMODataArray


# Define utility function to select the appropriate NEMODataTree fixture:
def _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree):
    match dom_type:
        case "global":
            return example_global_nemodatatree
        case "regional":
            return example_regional_nemodatatree
        case _:
            raise ValueError("dom_type must be 'global' or 'regional'")


class TestNEMODataArrayApplyMask:
    """
    Test NEMODataArray.apply_mask() Input Validation and Behaviour.
    """
    @pytest.mark.parametrize("mask_error", [[True, False], np.ones((10, 10), dtype=bool), 1])
    def test_mask_type_error(self, mask_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("mask must be specified as an xarray.DataArray, NEMODataArray, or None.")):
            nda.apply_mask(mask=mask_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_apply_lsm_only(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test default behaviour of apply_mask(mask=None) -> applies land-sea mask only:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        result = nda.apply_mask()
        assert isinstance(result, NEMODataArray)
        expected = nemo["gridT"]["tos_con"].where(nemo["gridT"]["tmaskutil"])
        assert result.data.equals(expected)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_apply_lsm_subset_only(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test apply_mask(mask=None) for subset of NEMO model grid:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"].sel(i=slice(2, 6), j=slice(2, 6), k=1)
        result = nda.apply_mask()
        assert isinstance(result, NEMODataArray)
        assert ("i" in result.dims) and ("j" in result.dims)
        assert ("k" not in result.dims)
        assert (result.data['i'].size == 5) and (result.data['j'].size == 5)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_apply_custom_DataArray_mask(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test custom mask is combined with land-sea mask.
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        # Define custom mask (e.g. mask where SST is greater than 5 degC):
        custom_mask = nemo['gridT']['tos_con'] > 5
        result = nda.apply_mask(mask=custom_mask)
        expected = nemo["gridT"]["tos_con"].where(nemo["gridT"]["tmaskutil"] & custom_mask)
        assert isinstance(result, NEMODataArray)
        assert result.data.equals(expected)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_apply_custom_NEMODataArray_mask(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test custom mask is combined with land-sea mask.
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        # Define custom mask (e.g. mask where SST is greater than 5 degC):
        custom_mask = nemo['gridT/tos_con'] > 5
        result = nda.apply_mask(mask=custom_mask)
        expected = nemo["gridT"]["tos_con"].where(nemo["gridT"]["tmaskutil"] & custom_mask.data)
        assert isinstance(result, NEMODataArray)
        assert result.data.equals(expected)

class TestNEMODataArrayClip():
    @pytest.mark.parametrize("bbox", [[0, 1, 0, 2], (0, 1), "0 1 2 3"])
    def test_bbox_type(self, bbox, example_global_nemodatatree):
        # -- Verify ValueError is raised for invalid bbox -- #
        nemo = example_global_nemodatatree
        with pytest.raises(ValueError, match=re.escape("bounding box must be a tuple (lon_min, lon_max, lat_min, lat_max).")):
            nemo["gridT/tos_con"].clip(bbox=bbox)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_clip(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
                bbox = (40, 62, -50, -32)
            case "global":
                nemo = example_global_nemodatatree
                bbox = (-45, 60, -25, 30)
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Clip NEMODataArray-- #
        nda_clipped = nemo["gridT/tos_con"].clip(bbox=bbox)

        # -- Validate Clipped NEMODataArray -- #
        # Expect NEMODataArray is returned:
        assert isinstance(nda_clipped, NEMODataArray)

        # Expect clipped grid dims sizes to be <= original NEMO model grid:
        assert nda_clipped.sizes["i"] <= nemo["gridT/tos_con"].sizes["i"]
        assert nda_clipped.sizes["j"] <= nemo["gridT/tos_con"].sizes["j"]

        # Expect all grid coordinates to be within bounding box:
        assert nda_clipped["glamt"].min() >= bbox[0]
        assert nda_clipped["glamt"].max() <= bbox[1]
        assert nda_clipped["gphit"].min() >= bbox[2]
        assert nda_clipped["gphit"].max() <= bbox[3]


class TestNEMODataArraySelLike:
    """
    Test NEMODataArray.sel_like() Input Validation and Behaviour.
    """
    @pytest.mark.parametrize("other_error", [[1, 2], np.ones((10, 10)), 1])
    def test_other_type_error(self, other_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("other must be specified as a NEMODataArray or xarray.DataArray.")):
            nda.sel_like(other_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_nemodataarray_sel_like(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test default behaviour of sel_like(other) -> selects data based on another NEMODataArray:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        # Use NEMODataArray as 'other':
        expected = nda.isel(time_counter=0, k=0)
        result = nda.sel_like(nda.isel(time_counter=0, k=0))
        assert isinstance(result, NEMODataArray)
        assert ("i" in result.dims) and ("j" in result.dims)
        assert ("time_counter" not in result.dims) and ("k" not in result.dims)
        assert result.data.equals(expected.data)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_dataarray_sel_like(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test default behaviour of sel_like(other) -> selects data based on another NEMODataArray:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        # Use xarray.DataArray as 'other':
        expected = nda.isel(time_counter=0, k=0).data
        result = nda.sel_like(nda.isel(time_counter=0, k=0))
        assert isinstance(result, NEMODataArray)
        assert ("i" in result.dims) and ("j" in result.dims)
        assert ("time_counter" not in result.dims) and ("k" not in result.dims)
        assert result.data.equals(expected)

class TestNEMODataArrayWeightedMean:
    """
    Test NEMODataArray.weighted_mean() Input Validation and Behaviour.
    """
    @pytest.mark.parametrize("dims_error", ["j", ("j",), {"j"}, None])
    def test_dims_type_error(self, dims_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("dims must be specified as a list.")):
            nda.weighted_mean(dims=dims_error)

    @pytest.mark.parametrize("skipna_error", [1, 0, "True", 1.0])
    def test_skipna_type_error(self, skipna_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("skipna must be specified as a boolean or None.")):
            nda.weighted_mean(dims=["j"], skipna=skipna_error)

    @pytest.mark.parametrize("mask_error", ["mask", np.array([]), [1,0,1]])
    def test_mask_type_error(self, mask_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("mask must be an xarray.DataArray.")):
            nda.weighted_mean(dims=["j"], mask=mask_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_mask_dim_error(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        mask = xr.DataArray(np.ones((10, 10)), dims=["j", "x"])
        with pytest.raises(ValueError, match=re.escape("mask must have dimensions subset from")):
            nda.weighted_mean(dims=["i"], mask=mask)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_weighted_mean_returns_nemodataarray(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        result = nda.weighted_mean(dims=["k"])
        assert isinstance(result, NEMODataArray)
        assert result.name == "wmean_k(thetao_con)"

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_weighted_mean_uniform_field(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Uniform field with uniform weights -> weighted mean equals original field:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        result = nda.weighted_mean(dims=["k"])
        # All non-NaN values are 10; uniform weights (e1t=e2t=1) -> weighted mean = 10
        assert float(result.data.mean()) == pytest.approx(10.0, rel=1e-5)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_weighted_mean_subset(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Subset of uniform field with uniform weights:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"].isel(i=slice(2, 6), j=slice(2, 6))
        result = nda.weighted_mean(dims=["k"])
        # Output Dimensions -> time_counter: 3, i: 4, j: 4
        assert result.data.shape == (3, 4, 4)
        assert ("time_counter" in result.dims) and ("i" in result.dims) and ("j" in result.dims)

class TestNEMODataArrayDiff:
    """
    Test NEMODataArray.diff() Input Validation and C-grid stagger logic.
    """
    @pytest.mark.parametrize("dim_error", [[True, False], None, 1])
    def test_dim_type_error(self, dim_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match="dim must be a string"):
            nda.diff(dim=dim_error)

    def test_dim_key_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(KeyError, match="dimension 'x' not found in"):
            nda.diff(dim="x")

    def test_dim_not_in_2d_var(self, example_global_nemodatatree):
        # Test dimension error -> k not a dimension of the 2-D variable:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(KeyError, match="dimension 'k' not found in"):
            nda.diff(dim="k")

    @pytest.mark.parametrize("dom_type,grid,var,diff_dim,expected_grid_suffix", [
        # T + diff_i → U-grid:
        ("global", "gridT", "thetao_con", "i", "u"),
        ("regional", "gridT", "thetao_con", "i", "u"),
        # T + diff_j → V-grid:
        ("global", "gridT", "thetao_con", "j", "v"),
        ("regional", "gridT", "thetao_con", "j", "v"),
        # T + diff_k → W-grid:
        ("global", "gridT", "thetao_con", "k", "w"),
        # U + diff_j → F-grid:
        ("global", "gridU", "uo", "j", "f"),
        ("regional", "gridU", "uo", "j", "f"),
        # V + diff_i → F-grid:
        ("global", "gridV", "vo", "i", "f"),
        ("regional", "gridV", "vo", "i", "f"),
        # U + diff_i → T-grid:
        ("global", "gridU", "uo", "i", "t"),
        ("regional", "gridU", "uo", "i", "t"),
        # V + diff_j → T-grid:
        ("global", "gridV", "vo", "j", "t"),
        ("regional", "gridV", "vo", "j", "t"),
    ])
    def test_diff_output_grid_type(
        self, dom_type, grid, var, diff_dim, expected_grid_suffix,
        example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo[f"{grid}/{var}"]
        result = nda.diff(dim=diff_dim)
        assert isinstance(result, NEMODataArray)
        assert result.grid_type == expected_grid_suffix
        assert result.name == f"diff_{diff_dim}({var})"

    def test_diff_iperio_global_no_nans(self, example_global_nemodatatree):
        # Test Case: No NaNs at the wraparound column when differencing global (iperio=True) T-grid:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        result = nda.diff(dim="i")
        interior_row = result.data.isel(time_counter=0, k=0, j=5)
        assert all(val == pytest.approx(0.0) for val in interior_row.values)

    def test_diff_iperio_regional_boundary_nan(self, example_regional_nemodatatree):
        # Test Case: NaN in (i_end-1) column when differencing regional (iperio=False) T-grid. Land T-points are zero-filled before
        # differencing, so the NaN at U-point i=9.5 (between wet T[i=9]
        # and land T[i=10]) must come from the target-grid umask.
        nemo = example_regional_nemodatatree
        nda = nemo["gridT/tos_con"]
        result = nda.diff(dim="i")
        interior_row = result.data.sel(j=5)
        val = float(interior_row.isel(time_counter=0, i=-2))
        assert np.isnan(val)

    def test_diff_regional_gradient_matches_umask(self, example_regional_nemodatatree):
        # Test Case: diff_i of tos_con (10 + 1 degC per i-index)
        # -> +1 degC at wet U-points and NaN exactly where
        # umaskutil is False (incl. U-points adjacent to land T-points):
        nemo = example_regional_nemodatatree
        result = nemo["gridT/tos_con"].diff(dim="i").data.isel(time_counter=0)
        umask = nemo["gridU/umaskutil"].sel(i=result["i"], j=result["j"]).values
        np.testing.assert_array_equal(np.isnan(result.values), ~umask)
        # Exact in float64 since tos_con values are small integers:
        np.testing.assert_allclose(result.values[umask], 1.0, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_diff_uniform_field_zero(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Difference of a uniform interior field is zero at all sea points.
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        # Select 0.5m depth uniform (10 degC) field:
        nda = nemo["gridT/thetao_con"].isel(k=0)
        result = nda.diff(dim="j").data
        # Non-NaN values of a uniform (10 degC) field -> diff_j(thetao_con) -> 0:
        non_nan_vals = result.values[~np.isnan(result.values)]
        assert np.allclose(non_nan_vals, 0.0)

    # -- Subset coordinate labels -- #
    @pytest.mark.parametrize("grid, var, diff_dim, subset, offset", [
        # Forward differences -> labels shifted by +0.5:
        ("gridT", "thetao_con", "i", slice(3, 8), 0.5),   # T -> U
        ("gridT", "thetao_con", "j", slice(3, 8), 0.5),   # T -> V
        ("gridU", "uo", "j", slice(3, 8), 0.5),           # U -> F
        ("gridV", "vo", "i", slice(3, 8), 0.5),           # V -> F
        ("gridW", "wo", "k", slice(1, 4), 0.5),           # W -> T
        # Backward differences -> labels shifted by -0.5:
        ("gridT", "thetao_con", "k", slice(1, 4), -0.5),  # T -> W
        ("gridU", "uo", "i", slice(3, 8), -0.5),          # U -> T
        ("gridV", "vo", "j", slice(3, 8), -0.5),          # V -> T
    ])
    def test_diff_subset_labels(self, grid, var, diff_dim, subset, offset, example_global_nemodatatree):
        # Test Case: Output labels of a subset not starting at the domain edge are the
        # input labels +/- 0.5 (i.e., no hard-coded labels at the lower boundary):
        nemo = example_global_nemodatatree
        nda = nemo[f"{grid}/{var}"].isel({diff_dim: subset})
        result = nda.diff(dim=diff_dim)
        # Exact since labels are half-integers:
        np.testing.assert_allclose(result.data[diff_dim].values,
                                   nda.data[diff_dim].values + offset,
                                   rtol=0, atol=0)
        assert np.all(np.diff(result.data[diff_dim].values) > 0)

    def test_diff_w_to_t_full_domain_labels(self, example_global_nemodatatree):
        # Test Case: Regression for W -> T k-labels on the full domain. The final T-point
        # [k=Nk] must be labelled Nk (previously, a NaN label cast to int gave 0):
        nemo = example_global_nemodatatree
        result = nemo["gridW/wo"].diff(dim="k")
        np.testing.assert_array_equal(result.data["k"].values, nemo["gridT"]["k"].values)

    @pytest.mark.parametrize("grid, var, diff_dim", [
        ("gridU", "uo", "i"),   # U -> T
        ("gridV", "vo", "j"),   # V -> T
    ])
    def test_diff_backward_subset_first_point_nan(self, grid, var, diff_dim, example_regional_nemodatatree):
        # Test Case: The first T-point of a backward difference requires a U/V-point outside
        # the subset, so it is unknown (NaN) rather than differenced against zero:
        nemo = example_regional_nemodatatree
        nda = nemo[f"{grid}/{var}"].isel({diff_dim: slice(3, 8)})
        result = nda.diff(dim=diff_dim).data.isel({diff_dim: 0})
        assert np.all(np.isnan(result.values))

    # -- North fold (psgn) -- #
    @pytest.mark.parametrize("psgn_error", [0, 2, 1.5, "1", True])
    def test_psgn_value_error(self, psgn_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match="psgn must be 1"):
            nda.diff(dim="j", psgn=psgn_error)

    def test_diff_j_fold_row_nan_without_psgn(self, example_ORCA2_nemodatatree):
        # Test Case: Default (psgn=None) leaves the northernmost V-point row NaN:
        nemo = example_ORCA2_nemodatatree()
        result = nemo["gridT/tos"].diff(dim="j").data.isel(j=-1)
        assert np.all(np.isnan(result.values))

    def test_diff_j_fold_row_matches_vmask(self, example_ORCA2_nemodatatree):
        # Test Case: With psgn=1, the northernmost V-point row is finite exactly where
        # vmaskutil is True (ORCA2 has ocean V-points on the north fold row):
        nemo = example_ORCA2_nemodatatree()
        result = nemo["gridT/tos"].diff(dim="j", psgn=1).data.isel(time_counter=0, j=-1)
        vmask = nemo["gridV/vmaskutil"].isel(j=-1).values
        assert vmask.sum() > 0
        np.testing.assert_array_equal(np.isfinite(result.values), vmask)

    def test_diff_j_fold_interior_unchanged(self, example_ORCA2_nemodatatree):
        # Test Case: psgn only modifies the northernmost V-point row:
        nemo = example_ORCA2_nemodatatree()
        result = nemo["gridT/tos"].diff(dim="j", psgn=1).data.isel(j=slice(None, -1))
        expected = nemo["gridT/tos"].diff(dim="j").data.isel(j=slice(None, -1))
        xr.testing.assert_identical(result, expected)

    def test_diff_j_fold_northern_subset(self, example_ORCA2_nemodatatree):
        # Test Case: A subset including the northernmost j-row gives identical
        # results to the full domain (including the north fold row):
        nemo = example_ORCA2_nemodatatree()
        result = nemo["gridT/tos"].isel(j=slice(100, None)).diff(dim="j", psgn=1).data
        expected = nemo["gridT/tos"].diff(dim="j", psgn=1).data.isel(j=slice(100, None))
        xr.testing.assert_identical(result, expected)

    def test_diff_j_fold_i_subset_error(self, example_global_nemodatatree):
        # Test Case: north fold requested (psgn given) but i-dimension is a subset -> raise:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(i=slice(1, None))
        with pytest.raises(ValueError, match="full 'i'"):
            nda.diff(dim="j", psgn=1)

    @pytest.mark.parametrize("grid, var, diff_dim, subset", [
        # j-subset excluding the northernmost row -> no north fold:
        ("gridT", "tos", "j", {"j": slice(None, 100)}),
        # V-point source -> backward j-difference never crosses the north fold:
        ("gridV", "vos", "j", {}),
        # i-difference -> handled by zonal periodicity, not the north fold:
        ("gridT", "tos", "i", {}),
    ])
    def test_diff_psgn_ignored_without_fold(self, grid, var, diff_dim, subset, example_ORCA2_nemodatatree):
        # Test Case: psgn has no effect where the north fold is not required:
        nemo = example_ORCA2_nemodatatree()
        nda = nemo[f"{grid}/{var}"].isel(subset)
        xr.testing.assert_identical(nda.diff(dim=diff_dim, psgn=1).data, nda.diff(dim=diff_dim).data)

    def test_diff_psgn_ignored_regional(self, example_regional_nemodatatree):
        # Test Case: psgn has no effect for regional domains (nftype=None):
        nemo = example_regional_nemodatatree
        nda = nemo["gridT/tos_con"]
        xr.testing.assert_identical(nda.diff(dim="j", psgn=1).data, nda.diff(dim="j").data)

class TestNEMODataArrayDerivative:
    """
    Test NEMODataArray.derivative() Input Validation and Behaviour.
    """
    @pytest.mark.parametrize("dim_error", [[True, False], None, 1])
    def test_dim_type_error(self, dim_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match="dim must be a string"):
            nda.derivative(dim=dim_error)

    def test_dim_key_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(KeyError, match="dimension 'x' not found in"):
            nda.derivative(dim="x")

    def test_dim_not_in_2d_var(self, example_global_nemodatatree):
        # Test dimension error -> k not a dimension of the 2-D variable:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(KeyError, match="dimension 'k' not found in"):
            nda.derivative(dim="k")

    @pytest.mark.parametrize("dom_type,grid,var,diff_dim,expected_grid_suffix", [
        # T + diff_i → U-grid:
        ("global", "gridT", "thetao_con", "i", "u"),
        ("regional", "gridT", "thetao_con", "i", "u"),
        # T + diff_j → V-grid:
        ("global", "gridT", "thetao_con", "j", "v"),
        ("regional", "gridT", "thetao_con", "j", "v"),
        # T + diff_k → W-grid:
        ("global", "gridT", "thetao_con", "k", "w"),
        # U + diff_j → F-grid:
        ("global", "gridU", "uo", "j", "f"),
        ("regional", "gridU", "uo", "j", "f"),
        # V + diff_i → F-grid:
        ("global", "gridV", "vo", "i", "f"),
        ("regional", "gridV", "vo", "i", "f"),
        # U + diff_i → T-grid:
        ("global", "gridU", "uo", "i", "t"),
        ("regional", "gridU", "uo", "i", "t"),
        # V + diff_j → T-grid:
        ("global", "gridV", "vo", "j", "t"),
        ("regional", "gridV", "vo", "j", "t"),
    ])
    def test_derivative_output_grid_type(
        self, dom_type, grid, var, diff_dim, expected_grid_suffix,
        example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo[f"{grid}/{var}"]
        result = nda.derivative(dim=diff_dim)
        assert isinstance(result, NEMODataArray)
        assert result.grid_type == expected_grid_suffix
        assert result.name == f"d({var})/d{diff_dim}"

    def test_weights_key_error(self, example_global_nemodatatree):
        # Verify that KeyError is raised when required e3uw grid scale factors are missing from the NEMO model U-grid:
        nemo = example_global_nemodatatree
        nda = nemo["gridU/uo"]
        with pytest.raises(KeyError, match=re.escape("NEMO model grid: 'gridUW' does not contain grid scale factor 'e3uw' required to calculate derivatives along the k-dimension.")):
            nda.derivative(dim="k")

    def test_derivative_j_fold_row(self, example_ORCA2_nemodatatree):
        # Test Case: psgn is passed through to diff(), so the north fold row of the
        # derivative equals diff(psgn=1) / e2v and is finite where vmaskutil is True:
        nemo = example_ORCA2_nemodatatree()
        result = nemo["gridT/tos"].derivative(dim="j", psgn=1).data
        expected = nemo["gridT/tos"].diff(dim="j", psgn=1).data / nemo["gridV"]["e2v"]
        # Identical operations -> agreement to round-off:
        xr.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)
        vmask = nemo["gridV/vmaskutil"].isel(j=-1).values
        np.testing.assert_array_equal(np.isfinite(result.isel(time_counter=0, j=-1).values), vmask)


class TestNEMODataArrayIntegral:
    """
    Test NEMODataArray.integral() Input Validation and Behavior.
    """
    def test_cum_dim_not_in_dims_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(ValueError, match=re.escape("cumulative integration dimension 'k' not included in `dims`.")):
            nda.integral(dims=["j"], cum_dims=["k"], dir="+1")

    @pytest.mark.parametrize("dir_error", ["0", "up", None, 1])
    def test_invalid_dir_error(self, dir_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(ValueError, match="invalid direction of cumulative integration"):
            nda.integral(dims=["k"], cum_dims=["k"], dir=dir_error)

    @pytest.mark.parametrize("mask_error", [np.ones((10, 10), dtype=bool), [True, False], 5])
    def test_mask_type_error(self, mask_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(ValueError, match=re.escape("mask must be an xarray.DataArray.")):
            nda.integral(dims=["k"], mask=mask_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_integral_over_k_returns_nemodataarray(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        result = nda.integral(dims=["k"])
        assert isinstance(result, NEMODataArray)
        assert result.name == "integral_k(thetao_con)"

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_integral_over_k_dims(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test full-integration over (k) removes (k) from dimensions:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/thetao_con"].integral(dims=["k"])
        assert "k" not in result.dims
        assert ("j" in result.dims) and ("i" in result.dims)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_integral_over_k_values(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Uniform field (10 degC) and uniform vertical scale factors e3 (50 m)
        # -> k-integral of unmasked column equals 10 * 50 * 5 = 2500.
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/thetao_con"].integral(dims=["k"])
        # Unmasked T-point (j=5, i=5) in both global and regional fixtures:
        val = float(result.data.sel(j=5, i=5).isel(time_counter=0))
        assert val == pytest.approx(2500.0, rel=1e-5)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_integral_over_k_subset(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: k-integral of spatial subset of uniform field:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"].isel(i=slice(2, 6), j=slice(2, 6))
        result = nda.integral(dims=["k"])
        # Output Dimensions -> time_counter: 3, i: 4, j: 4
        assert result.data.shape == (3, 4, 4)
        assert ("time_counter" in result.dims) and ("i" in result.dims) and ("j" in result.dims)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_integral_over_k_i_returns_nemodataarray(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test full-integration over (k, i) returns a NEMODataArray with remaining dimension (j):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/thetao_con"].integral(dims=["i", "k"])
        assert isinstance(result, NEMODataArray)
        assert result.name == "integral_ik(thetao_con)"
        assert "j" in result.dims
        assert ("k" not in result.dims) and ("i" not in result.dims)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_cumulative_integral_preserves_k(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test cumulative integral over (k) retains the (k) dimension:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridU/uo"].integral(dims=["k"], cum_dims=["k"], dir="+1")
        assert isinstance(result, NEMODataArray)
        assert "k" in result.dims

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_cumulative_integral_monotonic(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test cumulative integral (dir=+1) at an unmasked interior column is monotonically increasing:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridU/uo"].integral(dims=["k"], cum_dims=["k"], dir="+1")
        col = result.data.sel(j=5, i=5.5).isel(time_counter=0).values
        assert np.all(np.diff(col[~np.isnan(col)]) >= 0)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_cumulative_integral_reversed(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test cumulative integral (dir=-1) at an unmasked interior column is monotonically decreasing:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridU/uo"].integral(dims=["k"], cum_dims=["k"], dir="-1")
        # k dimension indexes are reversed:
        assert np.all(np.diff(result.data["k"]) < 0)
        col = result.data.sel(j=5, i=5.5).isel(time_counter=0).values
        # Values still increase monotonically since k order is reversed:
        assert np.all(np.diff(col[~np.isnan(col)]) >= 0)


class TestNEMODataArrayDepthIntegral:
    """
    Test NEMODataArray.depth_integral() Input Validation and Behavior.
    """
    @pytest.mark.parametrize("limits", [[0, 100], "0, 100", {"lower": 0, "upper": 100}])
    def test_limits_type_error(self, limits, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(TypeError, match=re.escape("depth limits of integration should be given by a tuple")):
            nda.depth_integral(limits=limits)

    @pytest.mark.parametrize("limits", [([0, 100], 500), (0, [100, 200])])
    def test_limits_multidim_type_error(self, limits, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(TypeError, match=re.escape("is multi-dimensional. Expected xarray.DataArray or NEMODataArray for multi-dimensional limits.")):
            nda.depth_integral(limits=limits)

    def test_limits_size_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(TypeError, match=re.escape("depth limits of integration should be given by a tuple")):
            nda.depth_integral(limits=(0, 100, 200))

    @pytest.mark.parametrize("limits", [(-1, 5), (0, -1), (-5, -1)])
    def test_limits_negative_error(self, limits, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(ValueError, match=re.escape("depth limits of integration must be non-negative.")):
            nda.depth_integral(limits=limits)

    def test_limits_order_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        with pytest.raises(ValueError, match=re.escape("lower depth limit must be less than upper depth limit.")):
            nda.depth_integral(limits=(100, 50))

    @pytest.mark.parametrize(
        "dom_type, limits",
        [
        ("global", (0, 100)),
        ("regional", (0, 100)),
        ("global", (25, 125)),
        ("regional", (25, 125)),
        ],
    )
    def test_depth_integral_value(
        self, dom_type, limits, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Uniform field (10 degC) & uniform vertical scale factors e3 (50 m) ->
        # Depth Integral = (upper_limit - lower_limit)*10:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        expected_data = (
            nemo["gridT/thetao_con"].data.isel(k=0).drop_vars(["k", "deptht"])
        )
        expected_data = (limits[1] - limits[0]) * expected_data
        result = nemo["gridT/thetao_con"].depth_integral(limits=limits)
        assert isinstance(result, NEMODataArray)
        assert result.name == "integral_z(thetao_con)"
        assert result.data.equals(expected_data)

    @pytest.mark.parametrize("dom_type",["global", "regional"])
    def test_depth_integral_dataarray(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Uniform field (10 degC) & random upper and lower DataArray depth limits ->
        # Depth Integral = (upper_limit - lower_limit)*10:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        expected_data = (
            nemo["gridT/thetao_con"].data.isel(k=0).drop_vars(["k", "deptht"])
        )
        depth_lower = xr.full_like(nemo["gridT/tos_con"].data, fill_value=0.0)
        depth_upper = xr.full_like(nemo["gridT/tos_con"].data, fill_value=0.0)
        depth_upper[:, :, :] = abs(np.random.randn(nemo["gridT"].dims["time_counter"],
                                                   nemo["gridT"].dims["j"],
                                                   nemo["gridT"].dims["i"]
                                                   ))
        limits = (depth_lower, depth_upper)
        expected_result = expected_data * (limits[1] - limits[0])
        result = nemo["gridT/thetao_con"].depth_integral(limits=limits)
        assert isinstance(result, NEMODataArray)
        assert result.name == "integral_z(thetao_con)"
        assert result.data.equals(expected_result)

    @pytest.mark.parametrize("dom_type",["global", "regional"])
    def test_depth_integral_nemodataarray(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Uniform field (10 degC) & random upper depth NEMODataArray limits ->
        # Depth Integral = (upper_limit - lower_limit)*10:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        expected_data = (
            nemo["gridT/thetao_con"].data.isel(k=0).drop_vars(["k", "deptht"])
        )
        depth_upper = xr.full_like(nemo["gridT/tos_con"].data, fill_value=0.0)
        depth_upper[:, :, :] = abs(np.random.randn(nemo["gridT"].dims["time_counter"],
                                                   nemo["gridT"].dims["j"],
                                                   nemo["gridT"].dims["i"]
                                                   ))
        nemo["gridT/mlotst"] = depth_upper
        limits = (0, nemo["gridT/mlotst"])
        expected_result = expected_data * (limits[1] - limits[0])
        result = nemo["gridT/thetao_con"].depth_integral(limits=limits)
        assert isinstance(result, NEMODataArray)
        assert result.name == "integral_z(thetao_con)"
        assert result.data.equals(expected_result)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_depth_integral_subset(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: depth-integral of spatial subset of uniform field:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"].isel(i=slice(2, 6), j=slice(2, 6))
        result = nda.depth_integral(limits=(0, 100))
        # Output Dimensions -> time_counter: 3, i: 4, j: 4
        assert result.data.shape == (3, 4, 4)
        assert ("time_counter" in result.dims) and ("i" in result.dims) and ("j" in result.dims)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_single_ts_depth_integral_preserves_dims(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test depth integral of variable with size(time_counter) = 1 preserves core dimensions from input:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        # Select single time-step & retain time_counter dimension:
        nda = nemo["gridT/thetao_con"].sel(time_counter=slice('2000-01-01', '2000-01-30'))
        result = nda.depth_integral(limits=(0, 100))
        # Core dimensions:
        assert ("time_counter" in result.dims) and ("j" in result.dims) and ("i" in result.dims)


class TestNEMODataArrayMaskedStatistic:
    """
    Test NEMODataArray.masked_statistic() Input Validation and Behavior.
    """
    def test_statistic_type_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("statistic must be specified as a string.")):
            nda.masked_statistic(lon_poly=[], lat_poly=[], statistic=None, dims=["j", "i"])

    def test_dims_type_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("dims must be specified as a list.")):
            nda.masked_statistic(lon_poly=[], lat_poly=[], statistic="mean", dims="j")

    @pytest.mark.parametrize("skipna_error", [1, 0, "True"])
    def test_skipna_type_error(self, skipna_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("skipna must be specified as a boolean or None.")):
            nda.masked_statistic(lon_poly=[], lat_poly=[], statistic="mean", dims=["j", "i"], skipna=skipna_error)


class TestNEMODataArrayInterpTo:
    """
    Test NEMODataArray.interp_to() Input Validation and Behavior.
    """
    @pytest.mark.parametrize("to_error", [1, None, ["V"], ("V",)])
    def test_to_type_error(self, to_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(TypeError, match=re.escape("'to' must be a string")):
            nda.interp_to(to=to_error)

    @pytest.mark.parametrize("to_value_error", ["W", "t", "u", "X", ""])
    def test_to_value_error(self, to_value_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match=re.escape("'to' must be one of ['T', 'U', 'V', 'F']")):
            nda.interp_to(to=to_value_error)

    @pytest.mark.parametrize("dom_type,source_grid,var,target_grid_suffix", [
        ("global", "gridT", "tos_con", "v"),
        ("regional", "gridT", "tos_con", "v"),
        ("global", "gridT", "thetao_con", "u"),
        ("regional", "gridT", "thetao_con", "u"),
        ("global", "gridU", "uo", "t"),
        ("regional", "gridV", "vo", "t"),
    ])
    def test_interp_to_grid_type(
        self, dom_type, source_grid, var, target_grid_suffix,
        example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo[f"{source_grid}/{var}"]
        result = nda.interp_to(to=target_grid_suffix.upper())
        assert isinstance(result, NEMODataArray)
        assert result.grid_type == target_grid_suffix

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_interp_to_returns_correct_grid_path(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/tos_con"].interp_to(to="V")
        assert result.grid == "gridV"

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_interp_to_returns_correct_coords(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/tos_con"].interp_to(to="V")
        assert 'gphiv' in result.data.coords
        assert 'glamv' in result.data.coords
        assert 'depthv' not in result.data.coords

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_interp_to_returns_correct_mask(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        result = nemo["gridT/tos_con"].interp_to(to="V")
        assert result.mask.equals(nemo["gridV"]["vmaskutil"])

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_interp_to_preserves_dims(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test transformed variable has same dimensions as the input:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        result = nda.interp_to(to="U")
        assert ("time_counter" in result.dims) and ("j" in result.dims) and ("i" in result.dims) and ("k" in result.dims)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_single_ts_interp_to_preserves_dims(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test transformed variable with size(time_counter) = 1 has same dimensions as the input:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        # Select single time-step & retain time_counter dimension:
        nda = nemo["gridT/thetao_con"].sel(time_counter=slice('2000-01-01', '2000-01-30'))
        result = nda.interp_to(to="U")
        assert ("time_counter" in result.dims) and ("j" in result.dims) and ("i" in result.dims) and ("k" in result.dims)

class TestNEMODataArrayTransformVerticalGrid:
    """
    Test NEMODataArray.transform_vertical_grid() Input Validation and Behavior.
    """
    def test_e3_new_dims_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        # 1-D input DataArray with invalid dimension name:
        e3_error = xr.DataArray(np.ones(5) * 60, dims=["z_new"])
        with pytest.raises(ValueError, match=re.escape("e3_new must be a 1-dimensional xarray.DataArray with dimension 'k_new'.")):
            nda.transform_vertical_grid(e3_new=e3_error)

    def test_e3_new_ndim_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        # 2-D input DataArray with invalid dimension:
        e3_error = xr.DataArray(np.ones((3, 5)) * 60, dims=["extra", "k_new"])
        with pytest.raises(ValueError, match=re.escape("e3_new must be a 1-dimensional xarray.DataArray with dimension 'k_new'.")):
            nda.transform_vertical_grid(e3_new=e3_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_e3_new_sum_error(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test sum(e3_new) < max(depth) returns ValueError:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridV/vo"]
        e3_error = xr.DataArray(np.ones(5) * 10.0, dims=["k_new"]) # 50 m < max. depth of 225 m.
        with pytest.raises(ValueError, match=re.escape("e3_new must sum to at least the maximum depth")):
            nda.transform_vertical_grid(e3_new=e3_error)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_transform_vertical_grid_output_type(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test transformation returns an xarray.Dataset:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        # Define sum(e3_new) = 300 m >= max. depth = 225 m:
        e3_new = xr.DataArray(np.ones(5) * 60.0, dims=["k_new"])
        result = nda.transform_vertical_grid(e3_new=e3_new)
        assert isinstance(result, xr.Dataset)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_transform_vertical_grid_output_variables(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        """Output Dataset contains the transformed variable and the new e3 scale factor."""
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"]
        e3_new = xr.DataArray(np.ones(10) * 30.0, dims=["k_new"])
        result = nda.transform_vertical_grid(e3_new=e3_new)
        # Variables:
        assert ("thetao_con" in result) and ("e3t_new" in result)
        assert "deptht_new" in result.coords
        # Dimensions:
        assert result["thetao_con"].dims == ("time_counter", "k_new", "j", "i")
        assert result["e3t_new"].dims == ("time_counter", "k_new", "j", "i")
        assert result["deptht_new"].dims == ("k_new",)
        # Sizes:
        assert result["thetao_con"].shape == (3, 10, 10, 10)
        assert result["e3t_new"].shape == (3, 10, 10, 10)
        assert result["deptht_new"].shape == (10,)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_transform_vertical_grid_subset(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test Case: Vertical grid transformation of single profile of a uniform field:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/thetao_con"].isel(time_counter=0, i=5, j=5)
        e3_new = xr.DataArray(np.ones(10) * 30.0, dims=["k_new"])
        result = nda.transform_vertical_grid(e3_new=e3_new)
        # Variables:
        assert ("thetao_con" in result) and ("e3t_new" in result)
        assert "deptht_new" in result.coords
        # Dimensions:
        assert result["thetao_con"].dims == ("k_new",)
        assert result["e3t_new"].dims == ("k_new",)
        assert result["deptht_new"].dims == ("k_new",)
        # Sizes:
        assert result["thetao_con"].shape == (10,)
        assert result["e3t_new"].shape == (10,)
        assert result["deptht_new"].shape == (10,)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_single_ts_transform_vertical_grid_preserves_dims(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        # Test transformed variable with size(time_counter) = 1 preserves core dimensions from input:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        # Select single time-step & retain time_counter dimension:
        nda = nemo["gridT/thetao_con"].sel(time_counter=slice('2000-01-01', '2000-01-30'))
        e3_new = xr.DataArray(np.ones(10) * 30.0, dims=["k_new"])
        result = nda.transform_vertical_grid(e3_new=e3_new)
        # Dimensions:
        assert ("time_counter" in result.dims) and ("j" in result.dims) and ("i" in result.dims) and ("k_new" in result.dims)


class TestNEMODataArrayGeoplot:
    """
    Test NEMODataArray.geoplot() Input Validation and Behavior.
    """
    def test_time_counter_dimension_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match=re.escape("NEMODataArray.geoplot() requires ('j', 'i') dimensions only")):
            nda.geoplot()

    def test_k_dimension_error(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"].isel(time_counter=0)
        with pytest.raises(ValueError, match=re.escape("NEMODataArray.geoplot() requires ('j', 'i') dimensions only")):
            nda.geoplot()

    @pytest.mark.parametrize("projection_error", ["Orthographic", ["PlateCarree"], ("PlateCarree",)])
    def test_projection_type_error(self, projection_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(time_counter=0)
        with pytest.raises(TypeError, match=re.escape("projection must be a cartopy.crs.Projection object.")):
            nda.geoplot(projection=projection_error)

    @pytest.mark.parametrize("transform_error", ["Orthographic", ["PlateCarree"], ("PlateCarree",)])
    def test_transform_type_error(self, transform_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(time_counter=0)
        with pytest.raises(TypeError, match=re.escape("transform must be a cartopy.crs.Projection object.")):
            nda.geoplot(transform=transform_error)

    @pytest.mark.parametrize("extent_error", [[-90, 0, 0, 90], (0, 90)])
    def test_extent_type_error(self, extent_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(time_counter=0)
        with pytest.raises(TypeError, match=re.escape("extent must be a tuple of the form (lon_min, lon_max, lat_min, lat_max).")):
            nda.geoplot(extent=extent_error)

    def test_return_type(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(time_counter=0)
        assert isinstance(nda.geoplot(), cartopy.mpl.geocollection.GeoQuadMesh)


class TestNEMODataArrayToXesmf:
    """
    Test NEMODataArray.to_xesmf() Input Validation and Behavior.
    """
    @pytest.mark.parametrize("mask_error", [[1,0,1], np.array([1, 0, 1]), "mask", None])
    def test_mask_error(self, mask_error, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        with pytest.raises(ValueError, match="mask must be specified as a boolean. Default is True."):
            nda.to_xesmf(mask=mask_error)

    @pytest.mark.parametrize("grid_path", ["gridU/e1u", "gridV/e1v", "gridF/e1f", "gridW/e1w"])
    def test_grid_error(self, grid_path, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo[grid_path]
        with pytest.raises(ValueError, match=re.escape("`to_xesmf()` accessor only supports variables defined on a NEMO model T-grid." \
            "Use `interp_to(to='T')` to linearly interpolate variables onto the T-grid first.")):
            nda.to_xesmf()

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_dataset_properties(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        # Test to_xesmf() returns an xarray.Dataset with expected variables and coordinates.
        result = nda.to_xesmf(mask=True)

        # Coordinates:
        assert isinstance(result, xr.Dataset)
        assert "lon" in result.coords
        assert "lat" in result.coords
        assert "lon_b" in result.coords
        assert "lat_b" in result.coords
        assert all(coord in result['lon_b'].coords for coord in ["j_b", "i_b"])
        assert all(coord in result['lat_b'].coords for coord in ["j_b", "i_b"])
        # Variables:
        assert "tos_con" in result.data_vars
        assert "mask" in result.data_vars

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_coord_sizes(
        self, dom_type, example_global_nemodatatree, example_regional_nemodatatree
    ):
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        # Test to_xesmf() returns an xarray.Dataset with expected coordinate sizes.
        result = nda.to_xesmf(mask=True)

        # Size of longitudes of grid cell corners (lon_b) > longitudes of grid cell centers (lon):
        assert result['lon_b'].shape[0] == result['lon'].shape[0] + 1
        assert result['lon_b'].shape[1] == result['lon'].shape[1] + 1
        # Size of latitudes of grid cell corners (lat_b) > latitudes of grid cell centers (lat):
        assert result['lat_b'].shape[0] == result['lat'].shape[0] + 1
        assert result['lat_b'].shape[1] == result['lat'].shape[1] + 1
        # Size of variables after clipping:
        if dom_type == "global":
            assert result["tos_con"].shape == (3, 9, 10)
            assert result["mask"].shape == (9, 10)
        else:
            assert result["tos_con"].shape == (3, 9, 9)
            assert result["mask"].shape == (9, 9)

    def test_subset_coord_sizes(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"].isel(i=slice(1, None))
        # Test to_xesmf() returns an xarray.Dataset with expected coordinate sizes.
        result = nda.to_xesmf(mask=True)

        # Size of longitudes of grid cell corners (lon_b) > longitudes of grid cell centers (lon):
        assert result['lon_b'].shape[0] == result['lon'].shape[0] + 1
        assert result['lon_b'].shape[1] == result['lon'].shape[1] + 1
        # Size of latitudes of grid cell corners (lat_b) > latitudes of grid cell centers (lat):
        assert result['lat_b'].shape[0] == result['lat'].shape[0] + 1
        assert result['lat_b'].shape[1] == result['lat'].shape[1] + 1 

        # Size of variables after clipping:
        assert result["tos_con"].shape == (3, 9, 8)
        assert result["mask"].shape == (9, 8)

class TestNEMODataArrayReductions:
    """
    Test wrapped reduction methods delegating to xr.DataArray and returning NEMODataArray.
    """
    @pytest.mark.parametrize("method", ["mean", "median", "var", "std", "min", "max", "sum", "prod"])
    def test_reduction_returns_nemodataarray(self, method, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        result = getattr(nda, method)()
        assert isinstance(result, NEMODataArray)

    @pytest.mark.parametrize("method", ["mean", "std", "min", "max", "sum"])
    def test_reduction_along_dim(self, method, example_global_nemodatatree):
        # Test reduction along time_counter removes that dimension:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        result = getattr(nda, method)(dim="time_counter")
        assert "time_counter" not in result.dims

    @pytest.mark.parametrize("method,expected_value", [
        ("mean", 10.0),
        ("min", 10.0),
        ("max", 10.0),
    ])
    def test_reduction_uniform_field_value(self, method, expected_value, example_global_nemodatatree):
        # Test Case: Uniform field (10 degC) reductions return original field value:
        nemo = example_global_nemodatatree
        nda = nemo["gridT/thetao_con"]
        result = getattr(nda, method)(skipna=True)
        assert float(result.data) == pytest.approx(expected_value, rel=1e-5)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_reduction_matches_xarray(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # Test reduction result is equivalent to calling xarray method directly:
        nemo = _get_nemodatatree(dom_type, example_global_nemodatatree, example_regional_nemodatatree)
        nda = nemo["gridT/tos_con"]
        result_nda = nda.mean(dim="time_counter")
        result_xr = nemo["gridT"]["tos_con"].mean(dim="time_counter")
        assert result_nda.data.equals(result_xr)


class TestNEMODataArrayGetattr:
    """
    Test __getattr__() delegation to the underlying xr.DataArray.
    """
    @pytest.mark.parametrize("attr", ["name", "dims", "shape", "ndim"])
    def test_attribute_delegation(self, attr, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        da = nemo["gridT"]["tos_con"]
        assert getattr(nda, attr) == getattr(da, attr)

    def test_values_delegation(self, example_global_nemodatatree):
        nemo = example_global_nemodatatree
        nda = nemo["gridT/tos_con"]
        da = nemo["gridT"]["tos_con"]
        np.testing.assert_array_equal(nda.values, da.values)


class TestNEMODataArrayNestedDomain:
    """
    Test NEMODataArray methods on a nested child domain (grid='gridT/1_gridT').
    """
    def test_nested_integral(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        result = nemo["gridT/1_gridT/thetao_con"].integral(dims=["k1"])
        assert isinstance(result, NEMODataArray)
        assert result.dims == ("time_counter", "j1", "i1")
        val = float(result.data.sel(j1=5, i1=5).isel(time_counter=0))
        assert val == pytest.approx(2500.0, rel=1e-5)

    def test_nested_transform_vertical_grid(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        e3_new = xr.DataArray(np.ones(10) * 30.0, dims=["k_new"])
        result = nemo["gridT/1_gridT/thetao_con"].transform_vertical_grid(e3_new=e3_new)
        assert isinstance(result, xr.Dataset)
        assert result["thetao_con"].dims == ("time_counter", "k_new", "j1", "i1")
        assert result["e3t_new"].dims == ("time_counter", "k_new", "j1", "i1")

    def test_nested_to_and_from_xesmf(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        ds_xesmf = nemo["gridT/1_gridT/tos_con"].to_xesmf(mask=True)
        assert isinstance(ds_xesmf, xr.Dataset)
        assert all(c in ds_xesmf.coords for c in ["lon", "lat", "lon_b", "lat_b"])
        assert ds_xesmf["tos_con"].dims == ("time_counter", "j1", "i1")
        nda_back = NEMODataArray.from_xesmf(da=ds_xesmf["tos_con"], tree=nemo, grid="gridT/1_gridT")
        assert isinstance(nda_back, NEMODataArray)
