"""
test_examples.py

Description:
This module includes unit tests for examples functions.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from nemo_cookbook import processing
from nemo_cookbook.examples import get_filepaths


class TestGetFilepaths():
    @pytest.mark.parametrize("invalid_example", [123, None, [], {}])
    def test_get_filepaths_TypeError(self, invalid_example: str):
        with pytest.raises(TypeError, match="`example` must be a string."):
            get_filepaths(example=invalid_example)

    @pytest.mark.parametrize("invalid_example", ["invalid_AMM", "invalid_AGRIF"])
    def test_get_filepaths_ValueError(self, invalid_example: str):
        with pytest.raises(ValueError, match="`example` must be one of"):
            get_filepaths(example=invalid_example)

    @pytest.mark.parametrize("example", ["AMM12", "AGRIF_DEMO", "IHO"])
    def test_get_valid_filepaths(self, example: str):
        # Define dictionary of example filepaths:
        d_example = get_filepaths(example=example)

        assert isinstance(d_example, dict)
        for filepath in d_example.values():
            # Verify that each file exists locally:
            fpath = Path(filepath)
            assert fpath.is_file()


class TestNEMODataTreeExamples():
    def test_example_nested_nemodatatree(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        nest_attrs = {"nftype": None, "iperio": False, "rx": 2, "ry": 2,
                      "imin": 4, "imax": 7, "jmin": 4, "jmax": 7}

        for grid in ["gridT", "gridU", "gridV", "gridW", "gridF"]:
            node = f"{grid}/1_{grid}"
            ds = nemo[node].to_dataset(inherit=False)

            # -- Verify nest attributes & child domain sizes -- #
            for key, value in nest_attrs.items():
                assert nemo[node].attrs[key] == value
            assert ds.sizes["i1"] == (7 - 4) * 2
            assert ds.sizes["j1"] == (7 - 4) * 2
            assert ds.sizes["k1"] == 5
            assert ds.sizes["time_counter"] == 3

            # -- Verify parent indices match NEMO Cookbook convention -- #
            # Zonally periodic parent domain: no western ghost cell, one southern ghost cell:
            ds_ref = processing._add_parent_indices(
                ds=ds.drop_vars(["i_i1", "j_j1"]), grid=grid, parent="/", label="1",
                offset_i=0, offset_j=1,
            )
            np.testing.assert_allclose(ds["i_i1"], ds_ref["i_i1"], rtol=0, atol=0)
            np.testing.assert_allclose(ds["j_j1"], ds_ref["j_j1"], rtol=0, atol=0)

        # -- Verify child cell area equals parent nest area (round-off only) -- #
        # Child covers parent T-cells i = imin, ..., imax - 1 and j = jmin + 1, ..., jmax:
        child_area = (nemo["gridT/1_gridT"]["e1t"] * nemo["gridT/1_gridT"]["e2t"]).sum()
        parent_area = (nemo["gridT"]["e1t"] * nemo["gridT"]["e2t"]).sel(
            i=slice(4, 6), j=slice(5, 7)
        ).sum()
        np.testing.assert_allclose(child_area, parent_area, rtol=1e-12)

        # -- Verify child boundary U/V-points coincide with parent (round-off only) -- #
        np.testing.assert_allclose(
            nemo["gridU/1_gridU"]["1_glamu"].sel(i1=6.5),
            nemo["gridU"]["glamu"].sel(i=6.5, j=5).item(),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            nemo["gridV/1_gridV"]["1_gphiv"].sel(j1=6.5),
            nemo["gridV"]["gphiv"].sel(j=7.5, i=4).item(),
            rtol=1e-12,
        )

        # Close files associated with NEMODataTree:
        nemo.close()


    def test_orca2_nemodatatree(self, example_ORCA2_nemodatatree):
        # -- Create example NEMODataTree for AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_nemodatatree(linssh=False, vco_ref=False, vco="1d", keep_dom_vars=None)

        # -- Verify grid nodes, scale factors & coordinates -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridW']:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            for factor in [f"e1{grid_suffix}", f"e2{grid_suffix}", f"e3{grid_suffix}"]:
                assert factor in nemo[node].data_vars
            for coord in [f"glam{grid_suffix}", f"gphi{grid_suffix}", f"depth{grid_suffix}"]:
                assert coord in nemo[node].coords

        # -- Tear down -- #
        # Close files associated with NEMODataTree:
        nemo.close()

    def test_orca2_linssh_nemodatatree(self, example_ORCA2_nemodatatree):
        # -- Create example linear free-surface NEMODataTree from AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_nemodatatree(linssh=True, vco_ref=False, vco="1d", keep_dom_vars=None)

        # -- Verify grid nodes, scale factors & coordinates -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridW']:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            for factor in [f"e1{grid_suffix}", f"e2{grid_suffix}", f"e3{grid_suffix}"]:
                assert factor in nemo[node].data_vars
            for coord in [f"glam{grid_suffix}", f"gphi{grid_suffix}", f"depth{grid_suffix}"]:
                assert coord in nemo[node].coords

        # -- Tear down -- #
        # Close files associated with NEMODataTree:
        nemo.close()

    def test_orca2_vco_ref_nemodatatree(self, example_ORCA2_nemodatatree):
        # -- Create example vco_ref NEMODataTree from AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_nemodatatree(linssh=False, vco_ref=True, vco="1d", keep_dom_vars=None)

        # -- Verify grid nodes, scale factors & coordinates -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridF']:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            assert f"e3{grid_suffix}_0" in nemo[node].data_vars
            assert f"h{grid_suffix}_0" in nemo[node].data_vars

        # -- Tear down -- #
        # Close files associated with NEMODataTree:
        nemo.close()

    def test_orca2_keep_dom_vars_nemodatatree(self, example_ORCA2_nemodatatree):
        # -- Create example NEMODataTree from AGRIF_DEMO configuration retained bathmetry variable -- #
        nemo = example_ORCA2_nemodatatree(linssh=False, vco_ref=False, vco="1d", keep_dom_vars=["bathy_metry"])

        # -- Verify grid nodes & domain_cfg variables -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridF']:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
        # Verify that the domain_cfg variable 'bathy_metry' has been retained:
        assert "bathy_metry" in nemo["gridT"].data_vars
        assert nemo["gridT/bathy_metry"].dims == ("j", "i")

        # -- Tear down -- #
        # Close files associated with NEMODataTree:
        nemo.close()

    def test_orca2_agrif_nemodatatree(self, example_ORCA2_AGRIF_nemodatatree):
        # -- Create example nested ORCA2 global NEMODataTree from AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_AGRIF_nemodatatree(nbghost_child=4)

        # -- Verify grid nodes & scale factors -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridW',
                     'gridT/1_gridT', 'gridU/1_gridU', 'gridV/1_gridV', 'gridW/1_gridW',
                     'gridT/1_gridT/2_gridT', 'gridU/1_gridU/2_gridU', 'gridV/1_gridV/2_gridV', 'gridW/1_gridW/2_gridW'
                     ]:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            for factor in [f"e1{grid_suffix}", f"e2{grid_suffix}", f"e3{grid_suffix}"]:
                assert factor in nemo[node].data_vars

            # -- Verify child domain sizes & coordinates -- #
            if "2_grid" in node:
                # Verify coords:
                for coord in [f"2_glam{grid_suffix}", f"2_gphi{grid_suffix}", f"2_depth{grid_suffix}"]:
                    assert coord in nemo[node].coords
                # Verify size(i2) = (imax - imin) * rx => (60 - 20) * 3 => 120
                assert nemo[node]["i2"].size == 120
                # Verify size(j2) = (jmax - jmin) * ry => (60 - 27) * 3 => 99
                assert nemo[node]["j2"].size == 99
            elif "1_grid" in node:
                # Verify coords:
                for coord in [f"1_glam{grid_suffix}", f"1_gphi{grid_suffix}", f"1_depth{grid_suffix}"]:
                    assert coord in nemo[node].coords
                # Verify size(i1) = (imax - imin) * rx => (146 - 121) * 4 => 100
                assert nemo[node]["i1"].size == 100
                # Verify size(j1) = (jmax - jmin) * ry => (133 - 113) * 4 => 80
                assert nemo[node]["j1"].size == 80

        # Close files associated with NEMODataTree:
        nemo.close()


    def test_orca2_agrif_nbghost_child_nemodatatree(self, example_ORCA2_AGRIF_nemodatatree):
        # -- Create example nested ORCA2 global NEMODataTree from AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_AGRIF_nemodatatree(nbghost_child=None)

        # -- Verify grid nodes & scale factors -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV', 'gridW',
                     'gridT/1_gridT', 'gridU/1_gridU', 'gridV/1_gridV', 'gridW/1_gridW',
                     'gridT/1_gridT/2_gridT', 'gridU/1_gridU/2_gridU', 'gridV/1_gridV/2_gridV', 'gridW/1_gridW/2_gridW'
                     ]:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            for factor in [f"e1{grid_suffix}", f"e2{grid_suffix}", f"e3{grid_suffix}"]:
                assert factor in nemo[node].data_vars

            # -- Verify child domain sizes & coordinates -- #
            if "2_grid" in node:
                # Verify coords:
                for coord in [f"2_glam{grid_suffix}", f"2_gphi{grid_suffix}", f"2_depth{grid_suffix}"]:
                    assert coord in nemo[node].coords
                # Verify size(i2) = (imax - imin) * rx + 2 * nbghost_child => (60 - 20) * 3 + 8 => 128
                assert nemo[node]["i2"].size == 128
                # Verify size(j2) = (jmax - jmin) * ry + 2 * nbghost_child => (60 - 27) * 3 + 8 => 107
                assert nemo[node]["j2"].size == 107
            elif "1_grid" in node:
                # Verify scale factors:
                for coord in [f"1_glam{grid_suffix}", f"1_gphi{grid_suffix}", f"1_depth{grid_suffix}"]:
                    assert coord in nemo[node].coords
                # Verify size(i1) = (imax - imin) * rx + 2 * nbghost_child => (146 - 121) * 4 + 8 => 108
                assert nemo[node]["i1"].size == 108
                # Verify size(j1) = (jmax - jmin) * ry + 2 * nbghost_child => (133 - 113) * 4 + 8 => 88
                assert nemo[node]["j1"].size == 88

            # -- Verify ghost cells have grid indices <= 0 or > N (interior is 1, ..., N) -- #
            if node in ["gridT/1_gridT", "gridT/1_gridT/2_gridT"]:
                dom = "2" if "2_grid" in node else "1"
                n_i, n_j = (120, 99) if dom == "2" else (100, 80)
                i_labels, j_labels = nemo[node][f"i{dom}"].values, nemo[node][f"j{dom}"].values
                np.testing.assert_array_equal(i_labels, np.arange(-3, n_i + 5))
                np.testing.assert_array_equal(j_labels, np.arange(-3, n_j + 5))

        # Close files associated with NEMODataTree:
        nemo.close()

    @pytest.mark.parametrize("nbghost_child", [4, None])
    def test_orca2_agrif_parent_indices(self, example_ORCA2_AGRIF_nemodatatree, nbghost_child):
        # -- Create example nested ORCA2 global NEMODataTree from AGRIF_DEMO configuration -- #
        nemo = example_ORCA2_AGRIF_nemodatatree(nbghost_child=nbghost_child)

        # -- Verify (grand)child domains are co-located with their parent domains -- #
        # (child, parent, child label, parent label, rx, ry, interior size):
        nests = [
            ("gridT/1_gridT", "gridT", "1", "", 4, 4, (100, 80)),
            ("gridT/1_gridT/2_gridT", "gridT/1_gridT", "2", "1", 3, 3, (120, 99)),
        ]
        for child, parent, lab, plab, rx, ry, (n_i, n_j) in nests:
            # Select interior (non-ghost) child T-points:
            ds_c = nemo[child].dataset.sel({f"i{lab}": slice(1, n_i), f"j{lab}": slice(1, n_j)})
            ds_p = nemo[parent].dataset
            dom = f"{plab}_" if plab else ""

            # Parent (i, j) indices of each block of rx x ry child T-points:
            i_p = ds_c[f"i{plab}_i{lab}"].values[::rx]
            j_p = ds_c[f"j{plab}_j{lab}"].values[::ry]

            # Mean child T-point coordinates should coincide with parent T-point coordinates.
            # Tolerance (0.05 deg) is well below the parent grid spacing (>= 1/6 deg), such that
            # a single parent cell offset in the mapping is detected:
            for coord in ["glamt", "gphit"]:
                c_mean = ds_c[f"{lab}_{coord}"].coarsen({f"i{lab}": rx, f"j{lab}": ry}).mean()
                p_coord = ds_p[f"{dom}{coord}"].sel({f"i{plab}": i_p, f"j{plab}": j_p})
                np.testing.assert_allclose(c_mean.values, p_coord.values, rtol=0, atol=0.05)

            # Child interior area should equal parent nest area (round-off only):
            child_area = (ds_c["e1t"] * ds_c["e2t"]).sum()
            parent_area = (ds_p["e1t"] * ds_p["e2t"]).sel({f"i{plab}": i_p, f"j{plab}": j_p}).sum()
            np.testing.assert_allclose(child_area, parent_area, rtol=1e-6)

        # Close files associated with NEMODataTree:
        nemo.close()

    @pytest.mark.parametrize("nbghost_child", [0, 3, 5])
    def test_orca2_agrif_nbghost_child_error(self, example_ORCA2_AGRIF_nemodatatree, nbghost_child):
        # -- Verify ValueError when nbghost_child does not match ghost cells in AGRIF_DEMO files (4) -- #
        with pytest.raises(ValueError, match="does not match the number of ghost cells"):
            example_ORCA2_AGRIF_nemodatatree(nbghost_child=nbghost_child)


    def test_amm12_nemodatatree(self, example_AMM12_nemodatatree):
        # -- Create example NEMODataTree for AMM12 configuration -- #
        nemo = example_AMM12_nemodatatree

        # -- Verify grid nodes, scale factors & coordinates -- #
        assert isinstance(nemo, xr.DataTree)
        nodes = [entry[0] for entry in list(nemo.subtree_with_keys)]
        for node in ['gridT', 'gridU', 'gridV']:
            assert node in nodes
            assert "nftype" in nemo[node].attrs
            assert "iperio" in nemo[node].attrs
            grid_suffix = node[-1].lower()
            for factor in [f"e1{grid_suffix}", f"e2{grid_suffix}"]:
                assert factor in nemo[node].data_vars
            for coord in [f"glam{grid_suffix}", f"gphi{grid_suffix}"]:
                assert coord in nemo[node].coords

        # Close files associated with NEMODataTree:
        nemo.close()
