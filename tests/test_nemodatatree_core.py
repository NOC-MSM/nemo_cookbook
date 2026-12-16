"""
test_nemodatatree_core.py

Description:
This module includes unit tests for the NEMODataTree class core
operation methods using the idealised global and regional NEMODataTree
fixtures from conftest.py.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
import re

import numpy as np
import pytest
import xarray as xr

from nemo_cookbook import NEMODataArray, NEMODataTree


class TestNEMODataTreeMerge():
    @pytest.mark.parametrize("trees", [["nemo", "nemo_other"], (xr.DataTree(), xr.DataTree())])
    def test_trees_errors(self, trees, example_global_nemodatatree):
        # -- Verify TypeError -- #
        expected_str = "trees must be a list of NEMODataTree objects to merge into a single NEMODataTree"
        with pytest.raises(TypeError, match=re.escape(expected_str)):
            example_global_nemodatatree.merge(trees)
    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_merge(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
                nemo_partial = example_regional_nemodatatree.copy()
            case "global":
                nemo = example_global_nemodatatree
                nemo_partial = example_global_nemodatatree.copy()
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Prepare partially complete NEMODataTrees for merge -- #
        nemo["gridT"] = nemo["gridT"].dataset.drop_vars(["tos_con"])
        nemo_partial["gridT"] = nemo_partial["gridT"].dataset.drop_vars(["thetao_con"])

        # -- Verify NEMODataTree is returned -- #
        nemo_merged = nemo.merge([nemo_partial], compat="no_conflicts")
        assert isinstance(nemo_merged, NEMODataTree)
        # Expect name of NEMODataTree to be retained:
        assert nemo.name is not None
        assert nemo_merged.name == nemo.name
        for node in nemo.groups:
            assert node in nemo_merged.groups

        # -- Verify variables have been correctly merged -- #
        assert "tos_con" in nemo_merged["gridT"].data_vars
        assert "thetao_con" in nemo_merged["gridT"].data_vars
        assert nemo["gridT"]["thetao_con"].equals(nemo_merged["gridT"]["thetao_con"])
        assert nemo_partial["gridT"]["tos_con"].equals(nemo_merged["gridT"]["tos_con"])

class TestNEMODataTreeConcat():
    @pytest.mark.parametrize("trees", [["nemo", "nemo_other"], (xr.DataTree(), xr.DataTree())])
    def test_trees_errors(self, trees, example_global_nemodatatree):
        # -- Verify TypeError -- #
        expected_str = "trees must be a list of NEMODataTree objects to concatenate along a given dimension"
        with pytest.raises(TypeError, match=re.escape(expected_str)):
            example_global_nemodatatree.concat(trees, dim="ens")
    @pytest.mark.parametrize("dim", [["ens"], {"ens": [1,2]}])
    def test_dim_error(self, dim, example_global_nemodatatree):
        # -- Verify TypeError -- #
        expected_str = "dim must be a string or an xarray.DataArray specifying the dimension to concatenate along"
        with pytest.raises(TypeError, match=re.escape(expected_str)):
            example_global_nemodatatree.concat(trees=[example_global_nemodatatree], dim=dim)
    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_concat(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Prepare new ensemble dimension for concatenation -- #
        ens = xr.DataArray(data=[1,2],
                           dims="ens",
                           coords={"ens": ("ens", [1,2])}
                           )

        # -- Verify NEMODataTree is returned -- #
        nemo_concat = nemo.concat([nemo], dim=ens)
        assert isinstance(nemo_concat, NEMODataTree)
        # Expect name of NEMODataTree to be retained:
        assert nemo.name is not None
        assert nemo_concat.name == nemo.name

        # -- Verify new ensemble dimension exists -- #
        for node in nemo.groups:
            assert node in nemo_concat.groups
            assert "ens" in nemo_concat[node].dims
            assert nemo_concat[node].sizes["ens"] == 2
        
class TestCellArea():
    @pytest.mark.parametrize(
            "dom_type, grid",
            [("global", "gridT"), ("regional", "gridT"), ("global", "gridU"), ("regional", "gridU"),
             ("global", "gridV"), ("regional", "gridV"), ("global", "gridW"), ("regional", "gridW"),
             ("global", "gridF"), ("regional", "gridF")
             ])
    def test_cell_area(self, dom_type, grid, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Define grid suffix -- #
        grid_suffix = grid[-1].lower()

        # -- Zonal grid cell face area -- #
        data = (
            nemo[grid][f"e3{grid_suffix}"].where(nemo[grid][f"{grid_suffix}mask"])
            * nemo[grid][f"e2{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            )
        areacello = nemo.cell_area(grid=grid, dim='i')

        assert isinstance(areacello, NEMODataArray)
        assert areacello.name == "areacello"
        assert areacello.equals(data)

        # -- Meridional grid cell face area -- #
        data = (
            nemo[grid][f"e3{grid_suffix}"].where(nemo[grid][f"{grid_suffix}mask"])
            * nemo[grid][f"e1{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            )
        areacello = nemo.cell_area(grid=grid, dim='j')

        assert isinstance(areacello, NEMODataArray)
        assert areacello.name == "areacello"
        assert areacello.equals(data)

        # -- Horizontal grid cell area -- #
        data = (
            nemo[grid][f"e1{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            * nemo[grid][f"e2{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            )
        areacello = nemo.cell_area(grid=grid, dim='k')

        assert isinstance(areacello, NEMODataArray)
        assert areacello.name == "areacello"
        assert areacello.equals(data)

class TestCellVolume():
    @pytest.mark.parametrize(
            "dom_type, grid",
            [("global", "gridT"), ("regional", "gridT"), ("global", "gridU"), ("regional", "gridU"),
             ("global", "gridV"), ("regional", "gridV"), ("global", "gridW"), ("regional", "gridW"),
             ("global", "gridF"), ("regional", "gridF")
             ])
    def test_cell_volume(self, dom_type, grid, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Define grid suffix -- #
        grid_suffix = grid[-1].lower()

        # -- Grid cell volume -- #
        data = (
            nemo[grid][f"e3{grid_suffix}"].where(nemo[grid][f"{grid_suffix}mask"])
            * nemo[grid][f"e2{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            * nemo[grid][f"e1{grid_suffix}"].where(nemo[grid][f"{grid_suffix}maskutil"])
            )
        volcello = nemo.cell_volume(grid=grid)

        # -- Verify equal dims, coords and data values -- #
        assert isinstance(volcello, NEMODataArray)
        assert volcello.name == "volcello"
        assert volcello.equals(data)

class TestDivergence():
    def test_divergence_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        div = nemo.divergence(uv_vars=["uo", "vo"], dom="1")
        assert isinstance(div, NEMODataArray)
        assert div.dims == ("time_counter", "k1", "j1", "i1")

class TestCurl():
    def test_curl_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        curl = nemo.curl(uv_vars=["uo", "vo"], dom="1")
        assert isinstance(curl, NEMODataArray)
        assert curl.dims == ("time_counter", "k1", "j1", "i1")

    def test_curl_fold_row_matches_fmask(self, example_ORCA2_nemodatatree):
        # Test Case: The northernmost F-point row of the curl is finite exactly where
        # fmaskutil is True (ORCA2 has ocean F-points on the north fold row).
        # NOTE: 2-D surface velocities (uos, vos) are used since 3-D U -> F differences
        # require depthf, which is not defined in the ORCA2 NEMODataTree.
        nemo = example_ORCA2_nemodatatree()
        curl = nemo.curl(uv_vars=["uos", "vos"]).data.isel(time_counter=0, j=-1)
        fmask = nemo["gridF/fmaskutil"].isel(j=-1).values
        assert fmask.sum() > 0
        np.testing.assert_array_equal(np.isfinite(curl.values), fmask)

class TestClipGrid():
    @pytest.mark.parametrize("bbox", [[0, 1, 0, 2], (0, 1), "0 1 2 3"])
    def test_bbox_type(self, bbox, example_global_nemodatatree):
        # -- Verify ValueError is raised for invalid bbox -- #
        with pytest.raises(ValueError, match=re.escape("bounding box must be a tuple (lon_min, lon_max, lat_min, lat_max).")):
            example_global_nemodatatree.clip_grid(grid="gridT", bbox=bbox)

    @pytest.mark.parametrize(
            "dom_type, grid",
            [("global", "gridT"), ("regional", "gridT"), ("global", "gridU"), ("regional", "gridU"),
             ("global", "gridV"), ("regional", "gridV"), ("global", "gridW"), ("regional", "gridW"),
             ("global", "gridF"), ("regional", "gridF")
             ])
    def test_clip_grid(self, dom_type, grid, example_global_nemodatatree, example_regional_nemodatatree):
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

        grid_suffix = grid[-1].lower()

        # -- Clip NEMO model grid -- #
        nemo_clipped = nemo.clip_grid(grid=grid, bbox=bbox)

        # -- Validate Clipped NEMODataTree -- #
        # Expect NEMODataTree is returned:
        assert isinstance(nemo_clipped, type(nemo))
        # Expect all NEMO model grid nodes are retained:
        assert nemo_clipped.groups == nemo.groups

        # Expect clipped grid dims sizes to be <= original NEMO model grid:
        assert nemo_clipped[grid].sizes["i"] <= nemo[grid].sizes["i"]
        assert nemo_clipped[grid].sizes["j"] <= nemo[grid].sizes["j"]

        # Expect all grid coordinates to be within bounding box:
        assert nemo_clipped[grid][f"glam{grid_suffix}"].min() >= bbox[0]
        assert nemo_clipped[grid][f"glam{grid_suffix}"].max() <= bbox[1]
        assert nemo_clipped[grid][f"gphi{grid_suffix}"].min() >= bbox[2]
        assert nemo_clipped[grid][f"gphi{grid_suffix}"].max() <= bbox[3]

        # Expect land-sea masks to remain boolean:
        assert nemo_clipped[grid][f"{grid_suffix}mask"].dtype == bool
        assert nemo_clipped[grid][f"{grid_suffix}maskutil"].dtype == bool

    @pytest.mark.parametrize("grid", ["gridT", "gridU", "gridV", "gridW", "gridF"])
    def test_clip_grid_read_int8_mask(self, grid, example_regional_nemodatatree):
        # -- Construct NEMODataTree from domain_cfg with int8 masks (as written by NEMO) -- #
        ds_domcfg = example_regional_nemodatatree.to_domain_cfg(dom=".", vco_ref=False)
        for var in ds_domcfg.data_vars:
            if "mask" in var:
                ds_domcfg[var] = ds_domcfg[var].astype(np.int8)

        nemo = NEMODataTree.from_datasets(datasets={"parent": {"domain": ds_domcfg}}, read_mask=True)
        grid_suffix = grid[-1].lower()
        mask = nemo[grid][f"{grid_suffix}mask"]
        assert mask.dtype == bool

        # -- Verify land-sea masks remain boolean & are False outside bbox -- #
        bbox = (40, 62, -50, -32)
        nemo_clipped = nemo.clip_grid(grid=grid, bbox=bbox)
        mask_clipped = nemo_clipped[grid][f"{grid_suffix}mask"]
        assert mask_clipped.dtype == bool
        assert nemo_clipped[grid][f"{grid_suffix}maskutil"].dtype == bool
        assert mask_clipped.sum() > 0
        assert mask_clipped.sum() <= mask.sum()

    @pytest.mark.parametrize(
            "bbox, expected_iperio, expected_nftype",
            [((-180, 180, -90, 20), True, None),  # All i-columns, excluding north fold.
             ((-180, 180, 0, 90), True, "T"),  # All i-columns, including north fold.
             ((-45, 60, -25, 30), False, None),  # Regional subset.
             ])
    def test_clip_grid_lbc_attrs(self, bbox, expected_iperio, expected_nftype, example_global_nemodatatree):
        # -- Verify lateral boundary conditions of clipped grid node -- #
        nemo_clipped = example_global_nemodatatree.clip_grid(grid="gridT", bbox=bbox)
        assert nemo_clipped["gridT"].attrs["iperio"] is expected_iperio
        assert nemo_clipped["gridT"].attrs["nftype"] == expected_nftype
        assert nemo_clipped["gridT/thetao_con"].nftype == expected_nftype
        assert nemo_clipped["gridT/thetao_con"].iperio is expected_iperio

class TestClipDomain():
    @pytest.mark.parametrize("bbox", [[0, 1, 0, 2], (0, 1), "0 1 2 3"])
    def test_bbox_type(self, bbox, example_global_nemodatatree):
        # -- Verify ValueError is raised for invalid bbox -- #
        with pytest.raises(ValueError, match=re.escape("bounding box must be a tuple (lon_min, lon_max, lat_min, lat_max).")):
            example_global_nemodatatree.clip_grid(grid="gridT", bbox=bbox)

    @pytest.mark.parametrize(
            "bbox, expected_iperio, expected_nftype",
            [((-180, 180, -90, 20), True, None),
             ((-180, 180, 0, 90), True, "T"),
             ((-45, 60, -25, 30), False, None),
             ])
    def test_clip_domain_lbc_attrs(self, bbox, expected_iperio, expected_nftype, example_global_nemodatatree):
        # -- Verify all grid nodes share lateral boundary conditions of clipped T-grid -- #
        nemo_clipped = example_global_nemodatatree.clip_domain(dom=".", bbox=bbox)
        for grid in ["gridT", "gridU", "gridV", "gridW", "gridF"]:
            assert nemo_clipped[grid].attrs["iperio"] is expected_iperio
            assert nemo_clipped[grid].attrs["nftype"] == expected_nftype

    def test_clip_domain_node_order(self, example_global_nemodatatree):
        # -- Create NEMODataTree with T-grid as the final grid node (e.g., alphabetical order from Zarr) -- #
        nemo = example_global_nemodatatree
        d_tree = nemo.to_dict()
        order = ["/", "/gridF", "/gridU", "/gridV", "/gridW", "/gridT"]
        nemo_reordered = NEMODataTree.from_dict({path: d_tree[path] for path in order})
        assert list(nemo_reordered._get_grid_paths(dom=".").values())[0] == "gridF"

        # -- Verify clipped domain is independent of grid node order -- #
        bbox = (-45, 60, -25, 30)
        nemo_clipped = nemo.clip_domain(dom=".", bbox=bbox)
        nemo_reordered_clipped = nemo_reordered.clip_domain(dom=".", bbox=bbox)
        for grid in ["gridT", "gridU", "gridV", "gridW", "gridF"]:
            assert nemo_reordered_clipped[grid].dataset.identical(nemo_clipped[grid].dataset)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_clip_domain(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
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

        # -- Clip NEMO model domain -- #
        nemo_clipped = nemo.clip_domain(dom='.', bbox=bbox)

        # -- Validate Clipped NEMODataTree -- #
        # Expect NEMODataTree is returned:
        assert isinstance(nemo_clipped, type(nemo))
        # Expect all NEMO model grid nodes are retained:
        assert nemo_clipped.groups == nemo.groups

        # Expect all T-grid coordinates to be within bounding box:
        assert nemo_clipped["gridT"]["glamt"].min() >= bbox[0]
        assert nemo_clipped["gridT"]["glamt"].max() <= bbox[1]
        assert nemo_clipped["gridT"]["gphit"].min() >= bbox[2]
        assert nemo_clipped["gridT"]["gphit"].max() <= bbox[3]

        grids = ["gridT", "gridU", "gridV", "gridW", "gridF"]
        # Expect clipped grid dims sizes to be <= original NEMO model grid:
        assert all(nemo_clipped[grid].sizes["i"] <= nemo[grid].sizes["i"] for grid in grids)
        assert all(nemo_clipped[grid].sizes["j"] <= nemo[grid].sizes["j"] for grid in grids)
    
        # Expect clipped grid dims sizes to be consistent across all grids:
        assert len(set([nemo_clipped[grid].sizes["i"] for grid in grids])) == 1
        assert len(set([nemo_clipped[grid].sizes["j"] for grid in grids])) == 1

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_clip_domain_sizes(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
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

        # -- Clip NEMO model domain -- #
        nemo_clipped = nemo.clip_domain(dom='.', bbox=bbox)

        # -- Validate Clipped NEMODataTree -- #
        grids = ["gridT", "gridU", "gridV", "gridW", "gridF"]
        # Expect clipped grid dims sizes to be consistent across all grids:
        assert len(set([nemo_clipped[grid].sizes["i"] for grid in grids])) == 1
        assert len(set([nemo_clipped[grid].sizes["j"] for grid in grids])) == 1

    def test_clip_domain_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        # Child T-points span lon = [-75.8, 18.9], lat = [-37.9, 9.5] => bbox lies inside
        # child domain & contains T-points i1, j1 = 2, ..., 5:
        bbox = (-60, 10, -30, 5)
        nemo_clipped = nemo.clip_domain(dom="1", bbox=bbox)
        assert isinstance(nemo_clipped, NEMODataTree)

        # Expect all child T-grid coordinates to be within bounding box:
        assert nemo_clipped["gridT/1_gridT"]["1_glamt"].min() >= bbox[0]
        assert nemo_clipped["gridT/1_gridT"]["1_glamt"].max() <= bbox[1]
        assert nemo_clipped["gridT/1_gridT"]["1_gphit"].min() >= bbox[2]
        assert nemo_clipped["gridT/1_gridT"]["1_gphit"].max() <= bbox[3]

        grids = ["gridT/1_gridT", "gridU/1_gridU", "gridV/1_gridV", "gridW/1_gridW", "gridF/1_gridF"]
        # Expect clipped child grid to be non-empty & smaller than original child grid:
        for dim in ["i1", "j1"]:
            assert all(0 < nemo_clipped[grid].sizes[dim] < nemo[grid].sizes[dim] for grid in grids)

        # Expect clipped grid dims sizes to be consistent across all grids:
        assert len({nemo_clipped[grid].sizes["i1"] for grid in grids}) == 1
        assert len({nemo_clipped[grid].sizes["j1"] for grid in grids}) == 1

class TestExtractSection():
    @pytest.mark.parametrize("lon", [[0, 1, 0], "glamt"])
    def test_lon_type(self, lon, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lon type -- #
        with pytest.raises(TypeError, match="lon must be a numpy array."):
            example_global_nemodatatree.extract_section(lon=lon, lat=np.array([0, 1]), uv_vars=["uo", "vo"], vars=None, dom=".")

    @pytest.mark.parametrize("lat", [[0, 1, 0], "gphit"])
    def test_lat_type(self, lat, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lat type -- #
        with pytest.raises(TypeError, match="lat must be a numpy array."):
            example_global_nemodatatree.extract_section(lon=np.array([0, 1]), lat=lat, uv_vars=["uo", "vo"], vars=None, dom=".")

    @pytest.mark.parametrize("uv_vars", [{"u": "uo", "v": "vo"}, "uo, vo", ["uo", "vo", "wo"]])
    def test_uv_vars_values(self, uv_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid uv_vars type -- #
        with pytest.raises(TypeError, match=re.escape("uv_vars must be a list of velocity variables to extract (e.g., ['uo', 'vo']).")):
            example_global_nemodatatree.extract_section(lon=np.array([0, 1]), lat=np.array([0, 1]), uv_vars=uv_vars, vars=None, dom=".")

    @pytest.mark.parametrize("vco", ["1d", "3d"])
    def test_extract_section(self, vco, example_global_nemodatatree):
        # -- Define NEMODataTree based on domain type -- #
        nemo = example_global_nemodatatree

        # -- Update depth coordinates using vco -- #
        if vco == "3d":
            for grid in [grid for grid in nemo.groups if "grid" in grid]:
                # Add 3-dimensional vertical reference (depth) coordinates to each grid node:
                depth = nemo[grid][f"depth{grid[-1].lower()}"].expand_dims({"j": nemo[grid]["j"], "i": nemo[grid]["i"]})
                nemo[grid] = nemo[grid].dataset.assign_coords({f"depth{grid[-1].lower()}": depth.transpose("k", "j", "i")})

        # -- Defining idealised section endpoints -- #
        lon_section = np.array([-50, 50])
        lat_section = np.array([-20, 40])
        
        # -- Extract mask boundary -- #
        ds_bdy = nemo.extract_section(lon=lon_section,
                                      lat=lat_section,
                                      uv_vars=["uo", "vo"],
                                      vars=["thetao_con"],
                                      dom="."
                                      )

        # -- Verify section properties -- #
        # Expect section to have 6 grid cell faces:
        assert ds_bdy['bdy'].size == 6
        # Expected section coordinates:
        for coord in ["gphib", "glamb", "depthb"]:
            assert coord in ds_bdy.coords

        # -- Verify section grid cell faces -- #
        expected_flux_types = ["U", "V", "U", "V", "U", "V"]
        assert ds_bdy['flux_type'].values.tolist() == expected_flux_types
        # Flux direction is defined as positive for northward/eastward fluxes:
        expected_flux_dir = [-1, 1, -1, 1, -1, 1]
        assert ds_bdy['flux_dir'].values.tolist() == expected_flux_dir

        # -- Verify section variables -- #
        # Expected section variables:
        for var in ["i_bdy", "j_bdy", "e1b", "e3b", "bmask"]:
             assert var in ds_bdy.data_vars

        # Expected velocity variable:
        assert "velocity" in ds_bdy.data_vars
        assert ds_bdy['velocity'].dims == ("time_counter", "k", "bdy")
        # Expected tracer variable:
        assert "thetao_con" in ds_bdy.data_vars
        assert ds_bdy['thetao_con'].dims == ("time_counter", "k", "bdy")

    def test_extract_section_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        ds_sec = nemo.extract_section(
            lon=np.array([-50, 10]), lat=np.array([-30, 5]), uv_vars=["uo", "vo"], vars=["thetao_con"], dom="1"
        )
        assert ds_sec["velocity"].dims == ("time_counter", "k1", "bdy")
        assert ds_sec["thetao_con"].dims == ("time_counter", "k1", "bdy")

class TestExtractMaskBoundary():
    @pytest.mark.parametrize("mask", [[0, 1, 0], "mask_name"])
    def test_mask_type(self, mask, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid mask type -- #
        with pytest.raises(TypeError, match="mask must be an xarray DataArray"):
            example_global_nemodatatree.extract_mask_boundary(mask=mask, uv_vars=["uo", "vo"], vars=None, dom=".")

    def test_mask_dims(self, example_global_nemodatatree):
        # -- Verify ValueError is raised for invalid mask dimensions -- #
        nemo = example_global_nemodatatree
        mask = np.zeros((10, 10), dtype=bool)
        mask[4:6, 4:6] = True
        da_mask = xr.DataArray(mask, dims=["y", "x"])
        with pytest.raises(ValueError, match=re.escape("mask must have dimensions 'i' and 'j'")):
            nemo.extract_mask_boundary(mask=da_mask, uv_vars=["uo", "vo"], vars=None, dom=".")

    @pytest.mark.parametrize("uv_vars", [{"u": "uo", "v": "vo"}, "uo, vo", ["uo", "vo", "wo"]])
    def test_uv_vars_values(self, uv_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid uv_vars type -- #
        with pytest.raises(TypeError, match=re.escape("uv_vars must be a list of velocity variables to extract (e.g., ['uo', 'vo']).")):
            example_global_nemodatatree.extract_mask_boundary(mask=xr.DataArray(), uv_vars=uv_vars, vars=None, dom=".")

    @pytest.mark.parametrize(
            "dom_type, vco",
            [("global", "1d"), ("global", "3d"), ("regional", "1d"), ("regional", "3d")]
            )
    def test_extract_mask_boundary(self, dom_type, vco, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Update depth coordinates using vco -- #
        if vco == "3d":
            for grid in [grid for grid in nemo.groups if "grid" in grid]:
                # Add 3-dimensional vertical reference (depth) coordinates to each grid node:
                depth = nemo[grid][f"depth{grid[-1].lower()}"].expand_dims({"j": nemo[grid]["j"], "i": nemo[grid]["i"]})
                nemo[grid] = nemo[grid].dataset.assign_coords({f"depth{grid[-1].lower()}": depth.transpose("k", "j", "i")})

        # -- Defining idealised mask -- #
        # Define 2x2 square mask at the domain centre:
        mask = np.zeros((10, 10), dtype=bool)
        mask[4:6, 4:6] = True
        da_mask = xr.DataArray(mask,
                               dims=["j", "i"],
                               coords={"j": nemo["gridT"]["j"], "i": nemo["gridT"]["i"]}
                               )
        
        # -- Extract mask boundary -- #
        ds_bdy = nemo.extract_mask_boundary(mask=da_mask,
                                            uv_vars=["uo", "vo"],
                                            vars=["thetao_con"],
                                            dom="."
                                            )

        # -- Verify boundary properties -- #
        # Expect boundary to have 8 grid cell faces:
        assert ds_bdy['bdy'].size == 8
        # Expected boundary coordinates:
        for coord in ["gphib", "glamb", "depthb"]:
            assert coord in ds_bdy.coords
        # Expected boundary variables:
        for var in ["i_bdy", "j_bdy", "e1b", "e3b", "bmask"]:
             assert var in ds_bdy.data_vars

        # -- Verify boundary grid cell faces -- #
        expected_flux_types = ["U", "U", "V", "V", "U", "U", "V", "V"]
        assert ds_bdy['flux_type'].values.tolist() == expected_flux_types
        # Flux direction is defined as the outward normal:
        expected_flux_dir = [1, 1, -1, -1, -1, -1, 1, 1]
        assert ds_bdy['flux_dir'].values.tolist() == expected_flux_dir

        # Expected velocity variable:
        assert "velocity" in ds_bdy.data_vars
        assert ds_bdy['velocity'].dims == ("time_counter", "k", "bdy")
        # Expected tracer variable:
        assert "thetao_con" in ds_bdy.data_vars
        assert ds_bdy['thetao_con'].dims == ("time_counter", "k", "bdy")

    def test_extract_mask_boundary_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        # Define 2x2 square mask at the child domain centre:
        mask = np.zeros((6, 6), dtype=bool)
        mask[2:4, 2:4] = True
        da_mask = xr.DataArray(
            mask,
            dims=["j1", "i1"],
            coords={"j1": nemo["gridT/1_gridT"]["j1"], "i1": nemo["gridT/1_gridT"]["i1"]},
        )
        ds_bdy = nemo.extract_mask_boundary(
            mask=da_mask, uv_vars=["uo", "vo"], vars=["thetao_con"], dom="1"
        )
        assert ds_bdy["velocity"].dims == ("time_counter", "k1", "bdy")
        assert ds_bdy["thetao_con"].dims == ("time_counter", "k1", "bdy")


class TestExtractMeridionalSection():
    @pytest.mark.parametrize("lon", [[-45], "-45.0", np.array([-45])])
    def test_lon_type(self, lon, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lon type -- #
        with pytest.raises(TypeError, match="Longitude must be a single numeric value."):
            example_global_nemodatatree.extract_meridional_section(lon=lon, lat_min=26, lat_max=60, v_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("lat_min", [[26], "26.0", np.array([26])])
    def test_lat_min_type(self, lat_min, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lat_min type -- #
        with pytest.raises(TypeError, match="Minimum latitude must be a single numeric value."):
            example_global_nemodatatree.extract_meridional_section(lon=-45, lat_min=lat_min, lat_max=60, v_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("lat_max", [[60], "60.0", np.array([60])])
    def test_lat_max_type(self, lat_max, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lat_max type -- #
        with pytest.raises(TypeError, match="Maximum latitude must be a single numeric value."):
            example_global_nemodatatree.extract_meridional_section(lon=-45, lat_min=26, lat_max=lat_max, v_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("v_vars", [{"v": "vo"}, "vo", ("uo", "vo")])
    def test_v_vars_type(self, v_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid v_vars type -- #
        with pytest.raises(TypeError, match="v_vars must be a list of variable names."):
            example_global_nemodatatree.extract_meridional_section(lon=-45, lat_min=26, lat_max=60, v_vars=v_vars, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("scalar_vars", [{"thetao": "thetao"}, "thetao", ("thetao", "so")])
    def test_scalar_vars_type(self, scalar_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid scalar_vars type -- #
        with pytest.raises(TypeError, match="scalar_vars must be a list of variable names."):
            example_global_nemodatatree.extract_meridional_section(lon=-45, lat_min=26, lat_max=60, v_vars=None, scalar_vars=scalar_vars, dom='.')
    @pytest.mark.parametrize("dom", [1, 0.5, ["."], {"dom": "."}])
    def test_dom_type(self, dom, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid dom type -- #
        with pytest.raises(TypeError, match="dom must be a string."):
            example_global_nemodatatree.extract_meridional_section(lon=-45, lat_min=26, lat_max=60, v_vars=None, scalar_vars=None, dom=dom)
    def test_longitude_error(self, example_regional_nemodatatree):
        # -- Verify ValueError is raised when specified longitude is outside of NEMO domain -- #
        with pytest.raises(ValueError, match="Longitude of meridional section is out of bounds of the grid longitude range"):
            example_regional_nemodatatree.extract_meridional_section(lon=-50, lat_min=10.0, lat_max=40.0, v_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize(
            "dom_type, vco",
            [("global", "1d"), ("global", "3d"), ("regional", "1d"), ("regional", "3d")]
            )
    def test_extract_meridional_section(self, dom_type, vco, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
                lon = 40
                lat_min, lat_max = -50, -30
                bdy_size_expected = 4
                i_bdy_expected = [3.5, 3.5, 3.5, 3.5]
                j_bdy_expected = [3, 4, 5, 6]
            case "global":
                nemo = example_global_nemodatatree
                lon = -45.0
                lat_min, lat_max = 0, 50
                bdy_size_expected = 3
                i_bdy_expected = [4.5, 4.5, 4.5]
                j_bdy_expected = [6, 7, 8]
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Update depth coordinates using vco -- #
        if vco == "3d":
            for grid in [grid for grid in nemo.groups if "grid" in grid]:
                # Add 3-dimensional vertical reference (depth) coordinates to each grid node:
                depth = nemo[grid][f"depth{grid[-1].lower()}"].expand_dims({"j": nemo[grid]["j"], "i": nemo[grid]["i"]})
                nemo[grid] = nemo[grid].dataset.assign_coords({f"depth{grid[-1].lower()}": depth.transpose("k", "j", "i")})

        
        # -- Extract meridional section -- #
        ds_bdy = nemo.extract_meridional_section(lon=lon,
                                                 lat_min=lat_min,
                                                 lat_max=lat_max,
                                                 v_vars=None,
                                                 scalar_vars=['thetao_con'],
                                                 dom='.'
                                                 )

        # -- Verify section properties -- #
        # Expect sect to consist of <bdy_size_expected> U-grid points:
        assert ds_bdy['bdy'].size == bdy_size_expected
        # Expected section coordinates:
        for coord in ["gphib", "glamb", "depthb"]:
            assert coord in ds_bdy.coords
        # Expected section variables:
        for var in ["i_bdy", "j_bdy", "e1b", "e3b", "bmask", "bmaskutil"]:
             assert var in ds_bdy.data_vars
        # Expected coordinates:
        assert ds_bdy['i_bdy'].values.tolist() == i_bdy_expected
        assert ds_bdy["j_bdy"].values.tolist() == j_bdy_expected

        # -- Verify latitudes are within specified bounds using a nearest neighbor search -- #
        j_bdy_min_expected = abs(nemo["gridU/gphiu"].sel(i=i_bdy_expected[0]).data - lat_min).argmin(dim="j") + 1
        assert ds_bdy["gphib"].min() == nemo["gridU/gphiu"].sel(i=i_bdy_expected[0], j=j_bdy_min_expected)

        j_bdy_max_expected = abs(nemo["gridU/gphiu"].sel(i=i_bdy_expected[0]).data - lat_max).argmin(dim="j") + 1
        assert ds_bdy["gphib"].max() == nemo["gridU/gphiu"].sel(i=i_bdy_expected[0], j=j_bdy_max_expected)

        # -- Verify section variables -- #
        assert "uo" in ds_bdy.data_vars
        assert ds_bdy['uo'].dims == ("time_counter", "k", "bdy")
        assert "thetao_con" in ds_bdy.data_vars
        assert ds_bdy['thetao_con'].dims == ("time_counter", "k", "bdy")

    def test_extract_meridional_section_clipped(self, example_regional_nemodatatree):
        # -- Clip NEMO model domain such that (i, j) labels no longer start at 1 -- #
        nemo = example_regional_nemodatatree
        nemo_clipped = nemo.clip_domain(dom=".", bbox=(35, 62, -55, -25))
        assert nemo_clipped["gridT"]["i"][0] > 1 and nemo_clipped["gridT"]["j"][0] > 1

        # -- Verify meridional section is unchanged by clipping -- #
        kwargs = dict(lon=40, lat_min=-50, lat_max=-30, v_vars=["vo"], scalar_vars=["thetao_con"], dom=".")
        ds_bdy = nemo.extract_meridional_section(**kwargs)
        ds_bdy_clipped = nemo_clipped.extract_meridional_section(**kwargs)
        np.testing.assert_array_equal(ds_bdy_clipped["i_bdy"].values, ds_bdy["i_bdy"].values)
        np.testing.assert_array_equal(ds_bdy_clipped["j_bdy"].values, ds_bdy["j_bdy"].values)
        for var in ["uo", "vo", "thetao_con"]:
            np.testing.assert_allclose(ds_bdy_clipped[var].values, ds_bdy[var].values, equal_nan=True)

    def test_extract_meridional_section_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        ds_merid = nemo.extract_meridional_section(
            lon=-20, lat_min=-30, lat_max=5, v_vars=["vo"], scalar_vars=["thetao_con"], dom="1"
        )
        assert ds_merid["uo"].dims == ("time_counter", "k1", "bdy")
        assert ds_merid["thetao_con"].dims == ("time_counter", "k1", "bdy")
        assert "1_glamb" in ds_merid.coords and "1_gphib" in ds_merid.coords and "1_depthb" in ds_merid.coords


class TestExtractZonalSection():
    @pytest.mark.parametrize("lat", [[45], "45.0", np.array([45])])
    def test_lat_type(self, lat, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lat type -- #
        with pytest.raises(TypeError, match="Latitude must be a single numeric value."):
            example_global_nemodatatree.extract_zonal_section(lat=lat, lon_min=-80.0, lon_max=10.0, u_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("lon_min", [[-80], "-80.0", np.array([-80])])
    def test_lon_min_type(self, lon_min, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lon_min type -- #
        with pytest.raises(TypeError, match="Minimum longitude must be a single numeric value."):
            example_global_nemodatatree.extract_zonal_section(lat=45.0, lon_min=lon_min, lon_max=10.0, u_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("lon_max", [[10], "10.0", np.array([10])])
    def test_lon_max_type(self, lon_max, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid lon_max type -- #
        with pytest.raises(TypeError, match="Maximum longitude must be a single numeric value."):
            example_global_nemodatatree.extract_zonal_section(lat=45.0, lon_min=-80.0, lon_max=lon_max, u_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("u_vars", [{"u": "uo"}, "uo", ("uo", "vo")])
    def test_u_vars_type(self, u_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid u_vars type -- #
        with pytest.raises(TypeError, match="u_vars must be a list of variable names."):
            example_global_nemodatatree.extract_zonal_section(lat=45.0, lon_min=-80.0, lon_max=10.0, u_vars=u_vars, scalar_vars=None, dom='.')
    @pytest.mark.parametrize("scalar_vars", [{"thetao": "thetao"}, "thetao", ("thetao", "so")])
    def test_scalar_vars_type(self, scalar_vars, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid scalar_vars type -- #
        with pytest.raises(TypeError, match="scalar_vars must be a list of variable names."):
            example_global_nemodatatree.extract_zonal_section(lat=45.0, lon_min=-80.0, lon_max=10.0, u_vars=None, scalar_vars=scalar_vars, dom='.')
    @pytest.mark.parametrize("dom", [1, 0.5, ["."], {"dom": "."}])
    def test_dom_type(self, dom, example_global_nemodatatree):
        # -- Verify TypeError is raised for invalid dom type -- #
        with pytest.raises(TypeError, match="dom must be a string."):
            example_global_nemodatatree.extract_zonal_section(lat=45.0, lon_min=-80.0, lon_max=10.0, u_vars=None, scalar_vars=None, dom=dom)
    def test_latitude_error(self, example_regional_nemodatatree):
        # -- Verify ValueError is raised when specified latitude is outside of NEMO domain -- #
        with pytest.raises(ValueError, match="Latitude of zonal section is out of bounds of the grid latitude range"):
            example_regional_nemodatatree.extract_zonal_section(lat=55, lon_min=-80.0, lon_max=10.0, u_vars=None, scalar_vars=None, dom='.')
    @pytest.mark.parametrize(
            "dom_type, vco",
            [("global", "1d"), ("global", "3d"), ("regional", "1d"), ("regional", "3d")]
            )
    def test_extract_zonal_section(self, dom_type, vco, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
                lat = -30
                lon_min, lon_max = 30, 50
                bdy_size_expected = 4
                i_bdy_expected = [2, 3, 4, 5]
                j_bdy_expected = [5.5, 5.5, 5.5, 5.5]
            case "global":
                nemo = example_global_nemodatatree
                lat = 55.0
                lon_min, lon_max = -80.0, 10.0
                bdy_size_expected = 3
                i_bdy_expected = [4, 5, 6]
                j_bdy_expected = [8.5, 8.5, 8.5]
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Update depth coordinates using vco -- #
        if vco == "3d":
            for grid in [grid for grid in nemo.groups if "grid" in grid]:
                # Add 3-dimensional vertical reference (depth) coordinates to each grid node:
                depth = nemo[grid][f"depth{grid[-1].lower()}"].expand_dims({"j": nemo[grid]["j"], "i": nemo[grid]["i"]})
                nemo[grid] = nemo[grid].dataset.assign_coords({f"depth{grid[-1].lower()}": depth.transpose("k", "j", "i")})

        
        # -- Extract zonal section -- #
        ds_bdy = nemo.extract_zonal_section(lat=lat,
                                            lon_min=lon_min,
                                            lon_max=lon_max,
                                            u_vars=None,
                                            scalar_vars=['thetao_con'],
                                            dom='.'
                                            )

        # -- Verify section properties -- #
        # Expect sect to consist of <bdy_size_expected> V-grid points:
        assert ds_bdy['bdy'].size == bdy_size_expected
        # Expected section coordinates:
        for coord in ["gphib", "glamb", "depthb"]:
            assert coord in ds_bdy.coords
        # Expected section variables:
        for var in ["i_bdy", "j_bdy", "e1b", "e3b", "bmask", "bmaskutil"]:
             assert var in ds_bdy.data_vars
        # Expected coordinates:
        assert ds_bdy['i_bdy'].values.tolist() == i_bdy_expected
        assert ds_bdy["j_bdy"].values.tolist() == j_bdy_expected

        # -- Verify longitudes are within specified bounds using a nearest neighbor search -- #
        i_bdy_min_expected = abs(nemo["gridV/glamv"].sel(j=j_bdy_expected[0]).data - lon_min).argmin(dim="i") + 1
        assert ds_bdy["glamb"].min() == nemo["gridV/glamv"].sel(i=i_bdy_min_expected, j=j_bdy_expected[0])

        i_bdy_max_expected = abs(nemo["gridV/glamv"].sel(j=j_bdy_expected[0]).data - lon_max).argmin(dim="i") + 1
        assert ds_bdy["glamb"].max() == nemo["gridV/glamv"].sel(i=i_bdy_max_expected, j=j_bdy_expected[0])

        # -- Verify section variables -- #
        assert "vo" in ds_bdy.data_vars
        assert ds_bdy['vo'].dims == ("time_counter", "k", "bdy")
        assert "thetao_con" in ds_bdy.data_vars
        assert ds_bdy['thetao_con'].dims == ("time_counter", "k", "bdy")

    def test_extract_zonal_section_clipped(self, example_regional_nemodatatree):
        # -- Clip NEMO model domain such that (i, j) labels no longer start at 1 -- #
        nemo = example_regional_nemodatatree
        nemo_clipped = nemo.clip_domain(dom=".", bbox=(28, 62, -55, -20))
        assert nemo_clipped["gridT"]["i"][0] > 1 and nemo_clipped["gridT"]["j"][0] > 1

        # -- Verify zonal section is unchanged by clipping -- #
        kwargs = dict(lat=-30, lon_min=30, lon_max=50, u_vars=["uo"], scalar_vars=["thetao_con"], dom=".")
        ds_bdy = nemo.extract_zonal_section(**kwargs)
        ds_bdy_clipped = nemo_clipped.extract_zonal_section(**kwargs)
        np.testing.assert_array_equal(ds_bdy_clipped["i_bdy"].values, ds_bdy["i_bdy"].values)
        np.testing.assert_array_equal(ds_bdy_clipped["j_bdy"].values, ds_bdy["j_bdy"].values)
        for var in ["uo", "vo", "thetao_con"]:
            np.testing.assert_allclose(ds_bdy_clipped[var].values, ds_bdy[var].values, equal_nan=True)

    def test_extract_zonal_section_nested(self, example_nested_nemodatatree):
        nemo = example_nested_nemodatatree
        ds_zonal = nemo.extract_zonal_section(
            lat=-10, lon_min=-60, lon_max=10, u_vars=["uo"], scalar_vars=["thetao_con"], dom="1"
        )
        assert ds_zonal["vo"].dims == ("time_counter", "k1", "bdy")
        assert ds_zonal["thetao_con"].dims == ("time_counter", "k1", "bdy")
        assert "1_glamb" in ds_zonal.coords and "1_gphib" in ds_zonal.coords and "1_depthb" in ds_zonal.coords


class TestNEMODataTreeToDomainCfg:
    @pytest.mark.parametrize("vco_ref", ["False", 0])
    def test_vco_ref_errors(self, example_global_nemodatatree, vco_ref):
        # -- Verify TypeError -- #
        nemo = example_global_nemodatatree
        with pytest.raises(TypeError, match=re.escape("reference vertical coordinates (`vco_ref`) must be a boolean.")):
            nemo.to_domain_cfg(dom=".", vco_ref=vco_ref)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_to_domain_cfg(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Verify coords, scale factors & masks in the domain_cfg dataset -- #
        ds_domcfg = nemo.to_domain_cfg(dom=".", vco_ref=False)
        assert isinstance(ds_domcfg, xr.Dataset)

        for coord in ["x", "y", "nav_lev"]:
            assert coord in ds_domcfg.coords
    
        for grid_suffix in ["t", "u", "v", "w", "f"]:
            for var in [
                f"e1{grid_suffix}", f"e2{grid_suffix}",
                f"glam{grid_suffix}", f"gphi{grid_suffix}",
                f"{grid_suffix}mask", f"{grid_suffix}maskutil"
                ]:
                assert var in ds_domcfg.data_vars
                assert isinstance(ds_domcfg[var], xr.DataArray)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_to_domain_cfg_vco_ref_error(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
            case "global":
                nemo = example_global_nemodatatree
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Verify ValueError is raised when vco_ref variable is missing -- #
        with pytest.raises(ValueError, match=re.escape("Missing variable e3t_0 in gridT")):
            nemo.to_domain_cfg(dom=".", vco_ref=True)

    @pytest.mark.parametrize("dom_type", ["global", "regional"])
    def test_to_domain_cfg_from_datasets(self, dom_type, example_global_nemodatatree, example_regional_nemodatatree):
        # -- Select NEMODataTree based on domain type -- #
        match dom_type:
            case "regional":
                nemo = example_regional_nemodatatree
                iperio = False
                nftype = None
            case "global":
                nemo = example_global_nemodatatree
                iperio = True
                nftype = "T"
            case _:
                raise ValueError("dom_type must be 'global' or 'regional'")

        # -- Verify that the NEMODataTree can be reconstructed from the domain_cfg dataset -- #
        ds_domcfg = nemo.to_domain_cfg(dom=".", vco_ref=False)
        nemo_domcfg = NEMODataTree.from_datasets(
            datasets={"parent": {"domain": ds_domcfg}},
            read_mask=True,
            iperio=iperio,
            nftype=nftype
            )
        assert isinstance(nemo_domcfg, NEMODataTree)


class TestBinnedStatistic():
    # Bin edges for kidx = k (1, ..., 5): each bin contains a single model level,
    # and the final bin (5.5, 6.5] is always empty.
    bins = np.arange(0.5, 7.0)

    @staticmethod
    def _add_kidx(nemo: NEMODataTree, lazy: bool = False) -> NEMODataTree:
        """Add binned variable kidx = k (model level) to gridT node."""
        thetao_con = nemo["gridT"].dataset["thetao_con"]
        kidx = xr.DataArray(
            np.broadcast_to(
                nemo["gridT"].dataset["k"].values[None, :, None, None], thetao_con.shape
            ).astype(float),
            dims=thetao_con.dims,
            coords=thetao_con.coords,
        )
        nemo["gridT"]["kidx"] = kidx.chunk() if lazy else kidx
        return nemo

    @staticmethod
    def _n_ocean(nemo: NEMODataTree, mask: xr.DataArray | None = None) -> np.ndarray:
        """Number of ocean T-points on each model level."""
        tmask = nemo["gridT"].dataset["tmask"]
        if mask is not None:
            tmask = tmask & mask
        return tmask.sum(dim=("j", "i")).values

    @pytest.mark.parametrize("lazy", [False, True])
    def test_binned_statistic(self, lazy, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree, lazy=lazy)
        n_ocean = self._n_ocean(nemo)
        nt = nemo["gridT"].sizes["time_counter"]

        results = {
            statistic: nemo.binned_statistic(
                grid="gridT",
                vars=["kidx"],
                values="thetao_con",
                bins=[self.bins],
                statistic=statistic,
                keep_dims=["time_counter"],
            ).transpose("time_counter", "kidx_bins").compute()
            for statistic in ["count", "nansum", "nanmean"]
        }
        np.testing.assert_allclose(results["count"]["kidx_bins"].values, np.arange(1.0, 7.0), rtol=0, atol=0)

        # thetao_con = 10 at all ocean points, so results are exact for each level:
        np.testing.assert_array_equal(results["count"].values[:, :-1], np.tile(n_ocean, (nt, 1)))
        np.testing.assert_allclose(results["nansum"].values[:, :-1], np.tile(10 * n_ocean, (nt, 1)), rtol=1e-12)
        np.testing.assert_allclose(results["nanmean"].values[:, :-1], 10.0, rtol=1e-12)

        # Empty bin uses identity of each reduction (NaN for mean):
        np.testing.assert_array_equal(results["count"].values[:, -1], 0)
        np.testing.assert_array_equal(results["nansum"].values[:, -1], 0.0)
        assert np.all(np.isnan(results["nanmean"].values[:, -1]))

    def test_binned_statistic_keep_dims_none(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        result = nemo.binned_statistic(
            grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], statistic="count"
        )
        assert result.dims == ("kidx_bins",)
        nt = nemo["gridT"].sizes["time_counter"]
        np.testing.assert_array_equal(result.values, np.append(nt * self._n_ocean(nemo), 0))

    def test_binned_statistic_mask(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        mask = nemo["gridT"].dataset["i"] > 5
        result = nemo.binned_statistic(
            grid="gridT",
            vars=["kidx"],
            values="thetao_con",
            bins=[self.bins],
            statistic="count",
            keep_dims=["time_counter"],
            mask=mask,
        ).transpose("time_counter", "kidx_bins")
        np.testing.assert_array_equal(result.values[0, :-1], self._n_ocean(nemo, mask=mask))

    def test_binned_statistic_nemodataarray_mask(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        mask = (nemo["gridT"].dataset["i"] > 5).broadcast_like(nemo["gridT"].dataset["tmaskutil"])
        nemo["gridT"]["mask_east"] = mask
        kwargs = dict(
            grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], statistic="count", keep_dims=["time_counter"]
        )
        result_nda = nemo.binned_statistic(mask=nemo["gridT/mask_east"], **kwargs)
        result_xr = nemo.binned_statistic(mask=mask, **kwargs)

        # Integer counts, so NEMODataArray & xr.DataArray masks must agree exactly:
        xr.testing.assert_identical(result_nda, result_xr)
        np.testing.assert_array_equal(
            result_nda.transpose("time_counter", "kidx_bins").values[0, :-1], self._n_ocean(nemo, mask=mask)
        )

    def test_binned_statistic_nemodataarray_mask_grid_error(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        with pytest.raises(ValueError, match=re.escape("mask must be defined on grid 'gridT', not 'gridU'")):
            nemo.binned_statistic(
                grid="gridT",
                vars=["kidx"],
                values="thetao_con",
                bins=[self.bins],
                statistic="count",
                mask=nemo["gridU/umaskutil"],
            )

    def test_binned_statistic_flox_options(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        kwargs = dict(grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], keep_dims=["time_counter"])

        # fill_value is passed to flox:
        count = nemo.binned_statistic(statistic="count", fill_value=np.nan, **kwargs)
        assert np.all(np.isnan(count.isel(kidx_bins=-1).values))

        # Additional kwargs (q) & engine are passed to flox:
        quantiles = nemo.binned_statistic(statistic="nanquantile", engine="flox", q=[0.1, 0.9], **kwargs)
        assert quantiles.sizes["quantile"] == 2
        np.testing.assert_allclose(quantiles.isel(kidx_bins=slice(0, -1)).values, 10.0, rtol=1e-12)

        # Finalize kwargs (ddof) are passed to flox: thetao_con is uniform in each bin.
        var = nemo.binned_statistic(statistic="nanvar", ddof=1, **kwargs)
        np.testing.assert_allclose(var.isel(kidx_bins=slice(0, -1)).values, 0.0, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(
        "overrides, error, match",
        [
            ({"grid": "gridX"}, KeyError, "grid 'gridX' not found"),
            ({"vars": "kidx"}, TypeError, "vars must be a list"),
            ({"values": 1}, TypeError, "values must be a variable name"),
            ({"vars": ["foo"]}, KeyError, "not found in grid"),
            ({"values": "foo"}, KeyError, "values 'foo' not found"),
            ({"keep_dims": ["foo"]}, KeyError, "not found in values"),
            ({"mask": np.ones((10, 10), dtype=bool)}, TypeError, "mask must be a NEMODataArray or xr.DataArray"),
            ({"statistic": "argmax"}, ValueError, "depends on the order"),
            ({"statistic": "foo"}, ValueError, "is not supported"),
            ({"bins": [np.array([2.0, 1.0])]}, ValueError, "strictly increasing"),
            ({"statistic": "nanquantile"}, TypeError, "requires quantile"),
        ],
    )
    def test_binned_statistic_errors(self, overrides, error, match, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        kwargs = dict(grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], statistic="count")
        kwargs.update(overrides)
        with pytest.raises(error, match=re.escape(match)):
            nemo.binned_statistic(**kwargs)

    def test_binned_statistic_mask_errors(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree)
        kwargs = dict(grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], statistic="count")
        with pytest.raises(TypeError, match="mask dtype must be boolean"):
            nemo.binned_statistic(mask=nemo["gridT"].dataset["i"].astype(int), **kwargs)
        with pytest.raises(ValueError, match="mask must have dimensions subset"):
            nemo.binned_statistic(mask=xr.DataArray(np.ones(3, dtype=bool), dims=("x",)), **kwargs)

    def test_binned_statistic_in_memory_only_with_dask(self, example_global_nemodatatree):
        nemo = self._add_kidx(example_global_nemodatatree, lazy=True)
        with pytest.raises(NotImplementedError, match="numpy-backed"):
            nemo.binned_statistic(
                grid="gridT", vars=["kidx"], values="thetao_con", bins=[self.bins], statistic="nanmedian"
            )
