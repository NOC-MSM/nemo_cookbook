"""
nemodatatree.py.

Description:
This module defines the NEMODataTree class, a hierarchical data structure
for analysing NEMO ocean general circulation outputs defining one or more
model domains.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""

import re
from typing import Any, Self

import icechunk
import numpy as np
import xarray as xr
from xarray.indexes import NDPointIndex
from xoak import SklearnGeoBallTreeAdapter

from nemo_cookbook.extract import (
    create_boundary_dataset,
    create_section_polygon,
    get_section_indexes,
    update_boundary_dataset,
)
from nemo_cookbook.masks import create_polygon_mask, get_mask_boundary
from nemo_cookbook.nemodataarray import NEMODataArray
from nemo_cookbook.processing import create_datatree_dict
from nemo_cookbook.stats import compute_binned_statistic
from nemo_cookbook.validation import validate_nemo_grid_node
from nemo_cookbook.virtualize import create_virtual_dataset_dict


class NEMODataTree(xr.DataTree):
    """
    Hierarchical data structure containing collections of NEMO ocean model outputs.

    This class extends `xarray.DataTree` to provide methods for processing
    and analysing NEMO output xarray objects defining one or more model domains.

    It supports NEMO discrete scalar and vector operators such as computing gradients,
    divergence, curl, weighted averages, integrals, cumulative integrals, and
    transforming variables between grids.
    """

    def __init__(self, *args, **kwargs):
        """
        Create a single node of a NEMODataTree.

        The node may optionally contain data in the form of data
        and coordinate variables, stored in the same way as data
        is stored in an `xarray.Dataset`.

        Parameters
        ----------
        *args : tuple
            Positional arguments to pass to the parent class.
        **kwargs : dict
            Keyword arguments to pass to the parent class.
        """
        super().__init__(*args, **kwargs)

    @classmethod
    def from_paths(
        cls,
        paths: dict[str, str],
        nests: dict[str, str] | None = None,
        name : str = "NEMO model",
        iperio: bool = False,
        nftype: str | None = None,
        read_mask: bool = False,
        maskcs: bool = False,
        linssh: bool = False,
        vco: str = "1d",
        vco_ref: bool = False,
        nbghost_child: int | None = 4,
        keep_dom_vars: list[str] | None = None,
        **open_kwargs: dict[str, any],
    ) -> Self:
        """
        Create a NEMODataTree from a dictionary of paths to NEMO model output files,
        organised into a hierarchy of domains (i.e., 'parent', 'child', 'grandchild').

        Parameters
        ----------
        paths : dict[str, str]
            Dictionary containing paths to NEMO grid files, structured as:
            {
                'parent': {'domain': 'path/to/domain.nc',
                           'gridT': 'path/to/gridT.nc',
                            ...,
                            'icemod': 'path/to/icemod.nc',
                            },
                'child': {'1': {'domain': 'path/to/child_domain.nc',
                                'gridT': 'path/to/child_gridT.nc',
                                ...,
                                'icemod': 'path/to/child_icemod.nc',
                                },
                          },
                'grandchild': {'2': {'domain': 'path/to/grandchild_domain.nc',
                                     'gridT': 'path/to/grandchild_gridT.nc',
                                     ...,
                                     'icemod': 'path/to/grandchild_icemod.nc',
                                     },
                               }
            }

        nests : dict[str, str], optional
            Dictionary describing the properties of nested domains, structured as:
            {
                "1": {
                    "parent": "/",
                    "rx": rx,
                    "ry": ry,
                    "imin": imin,
                    "imax": imax,
                    "jmin": jmin,
                    "jmax": jmax,
                    "iperio": iperio,
                    },
            }
            where `rx` and `ry` are the horizontal refinement factors, and `imin`, `imax`, `jmin`, `jmax`
            define the indices of the child (grandchild) domain within the parent (child) domain. Zonally
            periodic nested domains should be specified with `iperio=True`.

        name: str, optional
            Name of the NEMODataTree. Default is "NEMO model".

        iperio: bool = False
            Zonal periodicity of the parent domain. Default is False.

        nftype: str, optional
            Type of north fold lateral boundary condition to apply. Options are 'T' for T-point pivot or 'F' for F-point
            pivot. By default, no north fold lateral boundary condition is applied (None).

        read_mask: bool = False
            If True, read NEMO model land/sea mask from domain files. Default is False, meaning masks are computed from top_level and
            bottom_level domain variables.

        maskcs: bool = False
            If True, all closed seas are masked using mask_opensea variables from domain files. Default is False.

        linssh: bool = False
            Linear free-surface approximation. If True, vertical coordinates are time-independent and given by (e3t_0, e3u_0, e3v_0, e3w_0, e3f_0) in domain_cfg.
            If False, vertical coordinates are time-dependent and must be specified in NEMO model grid datasets. Default is False.

        vco : str = "1d"
            Vertical reference variables. Options are '1d' to use 1-dimensional vertical reference coordinates or '3d' to use 3-dimensional vertical reference coordinates (deptht, depthu, depthv, depthw, depthf). Default is '1d'.

        vco_ref: bool = False
            If True, add reference vertical scale factors and compute reference water column heights from domain files. Default is False.

        nbghost_child : int | None = 4
            Number of ghost cells to remove from the lateral boundaries (west, east, south, north) of the (grand)child domains. Must equal the number of ghost cells present in the (grand)child output files. Default is 4. If None, no ghost cells are removed and the full (grand)child domain is used.

        keep_dom_vars: list[str] | None = None
            List of domain_cfg variables defined on T-points to include in NEMODataTree. Default is None, meaning no additional domain_cfg variables are retained.

        **open_kwargs : dict, optional
            Additional keyword arguments to pass to `xarray.open_dataset` or `xr.open_mfdataset` when opening NEMO model output files.

        Returns
        -------
        NEMODataTree
            A hierarchical DataTree storing NEMO model outputs.

        Examples
        --------
        Create a zonally periodic `NEMODataTree` with north folding on T-points from a dictionary of paths to local netCDF files:

        >>> from nemo_cookbook import NEMODataTree
        >>> paths = {"parent": {
        ...          "domain": "path/to/domain_cfg.nc",
        ...          "gridT": "path/to/*_gridT.nc",
        ...          "gridU": "path/to/*_gridU.nc",
        ...          "gridV": "path/to/*_gridV.nc",
        ...          "gridW": "path/to/*_gridW.nc",
        ...          "icemod": "path/to/*_icemod.nc",
        ...          }}
        >>> nemo = NEMODataTree.from_paths(paths, name="My NEMO model", iperio=True, nftype="T")

        Create a regional `NEMODataTree` using a linear free-surface approximation from a dictionary of paths to local netCDF files:

        >>> nemo = NEMODataTree.from_paths(paths, name="My NEMO model", iperio=False, nftype=None, linssh=True)

        See Also
        --------
        from_datasets
        """
        # -- Validate Inputs -- #
        if not isinstance(paths, dict):
            raise TypeError("`paths` must be a dictionary or nested dictionary.")
        if not isinstance(nests, (dict, type(None))):
            raise TypeError("`nests` must be a dictionary or None.")
        if not isinstance(name, str):
            raise TypeError("`name` must be a string.")
        if not isinstance(iperio, bool):
            raise TypeError("zonal periodicity (`iperio`) of parent domain must be a boolean.")
        if nftype is not None and nftype not in ("T", "F"):
            raise ValueError(
                "north fold type (`nftype`) of parent domain must be 'T' (T-pivot fold), 'F' (F-pivot fold), or None."
            )
        if not isinstance(read_mask, bool):
            raise TypeError("reading land-sea masks from domain_cfg (`read_mask`) must be a boolean.")
        if not isinstance(maskcs, bool):
            raise TypeError("masking of closed seas (`maskcs`) must be a boolean.")
        if not isinstance(linssh, bool):
            raise TypeError("linear free-surface approximation (`linssh`) must be a boolean.")
        if not isinstance(vco, str):
            raise TypeError("vertical reference coordinates (`vco`) must be a string.")
        if vco not in ("1d", "3d"):
            raise ValueError(
                "vertical reference coordinates (`vco`) must be '1d' (1-dimensional) or '3d' (3-dimensional)."
            )
        if not isinstance(vco_ref, bool):
            raise TypeError("reference vertical coordinates (`vco_ref`) must be a boolean.")
        if isinstance(nbghost_child, bool) or not isinstance(nbghost_child, (int, type(None))):
            raise TypeError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be an integer or None."
            )
        if nbghost_child is not None and nbghost_child < 0:
            raise ValueError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be a non-negative integer or None."
            )
        if not isinstance(keep_dom_vars, (list, type(None))):
            raise TypeError("`keep_dom_vars` must be a list of strings or None.")
        if not isinstance(open_kwargs, dict):
            raise TypeError("`open_kwargs` must be a dictionary.")

        # -- Define parent, child, grandchild filepath collections -- #
        d_child, d_grandchild = None, None
        if "parent" in paths.keys() and isinstance(paths["parent"], dict):
            for key in paths.keys():
                if key not in ("parent", "child", "grandchild"):
                    raise KeyError(f"Unexpected key '{key}' in `paths` dictionary.")
                if key == "parent":
                    d_parent = paths["parent"]
                elif key == "child":
                    if nests is None:
                        raise ValueError(
                            "`nests` dictionary must be provided when defining NEMO child domains."
                        )
                    else:
                        d_child = paths["child"]
                elif key == "grandchild":
                    d_grandchild = paths["grandchild"]
        else:
            raise ValueError(
                "Invalid `paths` structure. Expected a nested dictionary defining NEMO 'parent', 'child' and 'grandchild' domains."
            )

        # -- Construct DataTree from parent / child / grandchild domains -- #
        d_tree = create_datatree_dict(
            d_parent=d_parent,
            d_child=d_child,
            d_grandchild=d_grandchild,
            nests=nests,
            iperio=iperio,
            nftype=nftype,
            read_mask=read_mask,
            maskcs=maskcs,
            nbghost_child=nbghost_child,
            linssh=linssh,
            vco=vco,
            vco_ref=vco_ref,
            keep_dom_vars=keep_dom_vars,
            open_kwargs=dict(**open_kwargs),
        )

        nemo = super().from_dict(d_tree)
        nemo.name = name

        return nemo

    @classmethod
    def from_datasets(
        cls,
        datasets: dict[str, dict[str, xr.Dataset]],
        nests: dict[str, dict[str, str]] | None = None,
        name : str = "NEMO model",
        iperio: bool = False,
        nftype: str | None = None,
        read_mask: bool = False,
        linssh: bool = False,
        vco: str = "1d",
        vco_ref: bool = False,
        maskcs: bool = False,
        nbghost_child: int | None = 4,
        keep_dom_vars: list[str] | None = None,
    ) -> Self:
        """
        Create a NEMODataTree from a dictionary of `xarray.Dataset` objects created from NEMO model output files,
        organised into a hierarchy of domains (i.e., 'parent', 'child', 'grandchild').

        Parameters
        ----------
        datasets : dict[str, dict[str, xr.Dataset]]
            Dictionary containing `xarray.Datasets` created from NEMO grid files, structured as:
            {
                'parent': {'domain': ds_domain, 'gridT': ds_gridT, ..., 'icemod': ds_icemod},
                'child': {'1': {'domain': ds_domain_1, 'gridT': ds_gridT_1, ...}},
                'grandchild': {'2': {'domain': ds_domain_2, 'gridT': ds_gridT_2, ...}}
            }

        nests : dict[str, dict[str, Any]], optional
            Dictionary describing the properties of nested domains, structured as:
            {
                "1": {
                    "parent": "/",
                    "rx": rx,
                    "ry": ry,
                    "imin": imin,
                    "imax": imax,
                    "jmin": jmin,
                    "jmax": jmax,
                    "iperio": iperio,
                    },
            }
            where `rx` and `ry` are the horizontal refinement factors, and `imin`, `imax`, `jmin`, `jmax`
            define the indices of the child (grandchild) domain within the parent (child) domain. Zonally
            periodic nested domains should be specified with `iperio=True`.

        name: str, optional
            Name of the NEMODataTree. Default is "NEMO model".

        iperio: bool = False
            Zonal periodicity of the parent domain. Default is False.

        nftype: str, optional
            Type of north fold lateral boundary condition to apply. Options are 'T' for T-point pivot or 'F' for F-point
            pivot. By default, no north fold lateral boundary condition is applied (None).

        read_mask: bool = False
            If True, read NEMO model land/sea mask from domain files. Default is False, meaning masks are computed from top_level and bottom_level
            domain variables.

        linssh: bool = False
            Linear free-surface approximation. If True, vertical coordinates are time-independent and given by (e3t_0, e3u_0, e3v_0, e3w_0, e3f_0) in domain_cfg.
            If False, vertical coordinates are time-dependent and must be specified in NEMO model grid datasets. Default is False.

        vco : str = "1d"
            Vertical reference variables. Options are '1d' to use 1-dimensional vertical reference coordinates or '3d' to use 3-dimensional vertical reference coordinates (deptht, depthu, depthv, depthw, depthf). Default is '1d'.

        vco_ref: bool = False
            If True, add reference vertical scale factors and compute reference water column heights from domain files. Default is False.

        maskcs: bool = False
            If True, all closed seas are masked using mask_opensea variables from domain files. Default is False.

        nbghost_child : int | None = 4
            Number of ghost cells to remove from the lateral boundaries (west, east, south, north) of the (grand)child domains. Must equal the number of ghost cells present in the (grand)child output datasets. Default is 4. If None, no ghost cells are removed and the full (grand)child domain is used.

        keep_dom_vars: list[str] | None = None
            List of domain_cfg variables defined on T-points to include in NEMODataTree. Default is None, meaning no additional domain_cfg variables are retained.

        Returns
        -------
        NEMODataTree
            Hierarchical DataTree of NEMO model outputs.

        Examples
        --------
        Create a zonally periodic `NEMODataTree` with north folding on T-points from a dictionary of xarray.Dataset objects:

        >>> import xarray as xr
        >>> from nemo_cookbook import NEMODataTree
        >>> ds_domain = xr.open_zarr("https://some_remote_data/domain_cfg.zarr")
        >>> ds_gridT = xr.open_zarr("https://some_remote_data/my_model_gridT.zarr")
        >>> datasets = {"parent": {"domain": ds_domain, "gridT": ds_gridT}}
        >>> nemo = NEMODataTree.from_datasets(datasets=datasets, name="My NEMO Model", iperio=True, nftype="T")

        Create a regional `NEMODataTree` using a linear free-surface approximation from a dictionary of xarray.Dataset objects:

        >>> nemo = NEMODataTree.from_datasets(datasets=datasets, name="My NEMO Model", iperio=False, nftype=None, linssh=True)

        See Also
        --------
        from_paths
        """
        # -- Validate Inputs -- #
        if not isinstance(datasets, dict):
            raise TypeError("`datasets` must be a dictionary or nested dictionary.")
        if not isinstance(nests, (dict, type(None))):
            raise TypeError("`nests` must be a dictionary or None.")
        if not isinstance(name, str):
            raise TypeError("`name` must be a string.")
        if not isinstance(iperio, bool):
            raise TypeError("zonal periodicity (`iperio`) of parent domain must be a boolean.")
        if nftype is not None and nftype not in ("T", "F"):
            raise ValueError(
                "north fold type (`nftype`) of parent domain must be 'T' (T-pivot fold), 'F' (F-pivot fold), or None."
            )
        if not isinstance(read_mask, bool):
            raise TypeError("reading land-sea masks from domain_cfg (`read_mask`) must be a boolean.")
        if not isinstance(maskcs, bool):
            raise TypeError("masking of closed seas (`maskcs`) must be a boolean.")
        if not isinstance(linssh, bool):
            raise TypeError("linear free-surface approximation (`linssh`) must be a boolean.")
        if not isinstance(vco, str):
            raise TypeError("vertical reference coordinates (`vco`) must be a string.")
        if vco not in ("1d", "3d"):
            raise ValueError(
                "vertical reference coordinates (`vco`) must be '1d' (1-dimensional) or '3d' (3-dimensional)."
            )
        if not isinstance(vco_ref, bool):
            raise TypeError("reference vertical coordinates (`vco_ref`) must be a boolean.")
        if not isinstance(keep_dom_vars, (list, type(None))):
            raise TypeError("`keep_dom_vars` must be a list of strings or None.")
        if isinstance(nbghost_child, bool) or not isinstance(nbghost_child, (int, type(None))):
            raise TypeError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be an integer or None."
            )
        if nbghost_child is not None and nbghost_child < 0:
            raise ValueError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be a non-negative integer or None."
            )

        # -- Define parent, child, grandchild dataset collections -- #
        d_child, d_grandchild = None, None
        if "parent" in datasets.keys() and isinstance(datasets["parent"], dict):
            for key in datasets.keys():
                if key not in ("parent", "child", "grandchild"):
                    raise KeyError(f"Unexpected key '{key}' in `datasets` dictionary.")
                if key == "parent":
                    d_parent = datasets["parent"]
                elif key == "child":
                    if nests is None:
                        raise ValueError(
                            "`nests` dictionary must be provided when defining NEMO child domains."
                        )
                    else:
                        d_child = datasets["child"]
                elif key == "grandchild":
                    d_grandchild = datasets["grandchild"]
        else:
            raise ValueError(
                "Invalid `datasets` structure. Expected a nested dictionary defining NEMO 'parent', 'child' and 'grandchild' domains."
            )

        # -- Construct DataTree from parent / child / grandchild domains -- #
        d_tree = create_datatree_dict(
            d_parent=d_parent,
            d_child=d_child,
            d_grandchild=d_grandchild,
            nests=nests,
            iperio=iperio,
            nftype=nftype,
            read_mask=read_mask,
            maskcs=maskcs,
            linssh=linssh,
            vco=vco,
            vco_ref=vco_ref,
            keep_dom_vars=keep_dom_vars,
            nbghost_child=nbghost_child,
        )

        nemo = super().from_dict(d_tree)
        nemo.name = name

        return nemo

    @classmethod
    def from_icechunk(
        cls,
        repo: icechunk.repository.Repository,
        name: str = "NEMO model",
        iperio: bool | None = None,
        nftype: str | None = None,
        open_kwargs: dict[str, any] | None = None,
        **session_kwargs: dict[str, any],
    ) -> Self:
        """
        Create a NEMODataTree from an Icechunk repository storing NEMO model outputs
        organised into a hierarchy of domains (i.e., 'parent', 'child', 'grandchild').

        Parameters
        ----------
        repo : icechunk.repository.Repository
            Icechunk repository containing NEMO model outputs organised into a
            hierarchy of domains.

        name : str, optional
            Name of the NEMODataTree. Default is "NEMO model".
        
        iperio: bool, optional
            Zonal periodicity of the parent domain. Default is None, meaning iperio
            will be inferred from the root group global attributes, otherwise False.

        nftype: str, optional
            Type of north fold lateral boundary condition to apply. Default is None,
            meaning nftype will be inferred from the root group global attributes,
            otherwise None. Options are 'T' for T-point pivot, 'F' for F-point pivot or
            None.

        open_kwargs : dict[str, Any], optional
            Additional keyword arguments to pass to `xarray.open_datatree`.
            Default is None.

        **session_kwargs : dict[str, Any], optional
            Additional keyword arguments to pass to Icechunk `repo.readonly_session`.

        Returns
        -------
        NEMODataTree
            Hierarchical DataTree of NEMO model outputs.

        Examples
        --------
        Create a zonally periodic `NEMODataTree` with north folding on F-points from the main branch of an Icechunk repository:

        >>> from nemo_cookbook import NEMODataTree
        >>> nemo = NEMODataTree.from_icechunk(repo=repo, branch="main", iperio=True, nftype="F")

        See Also
        --------
        from_zarr
        """
        # -- Validate Inputs -- #
        if not hasattr(repo, "readonly_session"):
            raise TypeError("`repo` must implement readonly_session().")
        if not isinstance(name, str):
            raise TypeError("`name` must be a string.")
        if iperio is not None and not isinstance(iperio, bool):
            raise TypeError("zonal periodicity (`iperio`) of parent domain must be a boolean.")
        if nftype is not None and nftype not in ("T", "F"):
            raise ValueError(
                "north fold type (`nftype`) of parent domain must be 'T' (T-pivot fold), 'F' (F-pivot fold), or None."
            )

        # -- Create NEMODataTree from Icechunk repository -- #:
        session = repo.readonly_session(**session_kwargs)
        datatree = xr.open_datatree(session.store, engine="zarr", **(open_kwargs or {"chunks": {}}))
        nemo = super().from_dict(datatree.to_dict())

        # -- Update NEMODataTree properties -- #
        if nftype is None:
            nftype = datatree["/"].attrs.get("nftype", None)
        if iperio is None:
            iperio = datatree["/"].attrs.get("iperio", False)

        # Update root & parent domain grid nodes (read by NEMODataArray):
        nemo["/"].attrs.update({"nftype": nftype, "iperio": iperio})
        for path in nemo._get_grid_paths(dom=".").values():
            nemo[path].attrs.update({"nftype": nftype, "iperio": iperio})
        nemo.name = name

        # -- Validate NEMO grid node Datasets -- #
        for key in [grid for grid in nemo.groups if grid.startswith("grid")]:
            validate_nemo_grid_node(key=key, value=nemo[key])

        return nemo

    @classmethod
    def from_zarr(
        cls,
        store: str,
        name: str = "NEMO model",
        iperio: bool | None = None,
        nftype: str | None = None,
        **open_kwargs: dict[str, any],
    ) -> Self:
        """
        Create a NEMODataTree from Zarr store groups storing NEMO model outputs
        organised into a hierarchy of domains (i.e., 'parent', 'child', 'grandchild').

        Parameters
        ----------
        store : str
            Path to the Zarr store containing NEMO model outputs in hierarchical groups.

        name : str, optional
            Name of the NEMODataTree. Default is "NEMO model".

        iperio: bool, optional
            Zonal periodicity of the parent domain. Default is None, meaning iperio
            will be inferred from the root group global attributes, otherwise False.

        nftype: str, optional
            Type of north fold lateral boundary condition to apply. Default is None,
            meaning nftype will be inferred from the root group global attributes,
            otherwise None. Options are 'T' for T-point pivot, 'F' for F-point pivot or
            None.

        **open_kwargs : dict[str, Any], optional
            Additional keyword arguments to pass to `xarray.open_datatree`.
            Default is None.

        Returns
        -------
        NEMODataTree
            Hierarchical DataTree of NEMO model outputs.

        Examples
        --------
        Create a zonally periodic `NEMODataTree` with north folding on T-points from a hierarchical Zarr store:

        >>> from nemo_cookbook import NEMODataTree
        >>> nemo = NEMODataTree.from_zarr(store="path/to/zarr/store", iperio=True, nftype="T")

        See Also
        --------
        from_icechunk
        """
        # -- Validate Inputs -- #
        if not isinstance(store, str):
            raise TypeError("`store` must be a string.")
        if not isinstance(name, str):
            raise TypeError("`name` must be a string.")
        if iperio is not None and not isinstance(iperio, bool):
            raise TypeError("zonal periodicity (`iperio`) of parent domain must be a boolean.")
        if nftype is not None and nftype not in ("T", "F"):
            raise ValueError(
                "north fold type (`nftype`) of parent domain must be 'T' (T-pivot fold), 'F' (F-pivot fold), or None."
            )

        # -- Create NEMODataTree from Zarr store -- #:
        datatree = xr.open_datatree(store, engine="zarr", **(open_kwargs or {"chunks": {}}))
        nemo = super().from_dict(datatree.to_dict())

        # -- Update NEMODataTree properties -- #
        if nftype is None:
            nftype = datatree["/"].attrs.get("nftype", None)
        if iperio is None:
            iperio = datatree["/"].attrs.get("iperio", False)

        # Update root & parent domain grid nodes (read by NEMODataArray):
        nemo["/"].attrs.update({"nftype": nftype, "iperio": iperio})
        for path in nemo._get_grid_paths(dom=".").values():
            nemo[path].attrs.update({"nftype": nftype, "iperio": iperio})
        nemo.name = name

        # -- Validate NEMO grid node Datasets -- #
        for key in [grid for grid in nemo.groups if grid.startswith("grid")]:
            validate_nemo_grid_node(key=key, value=nemo[key])

        return nemo

    @classmethod
    def virtualize_from_paths(
        cls,
        prefix: str,
        paths: dict[str, str],
        nests: dict[str, str] | None = None,
        drop_vars: list[str] | None = None,
        loadable_vars: list[str] | None = None,
        name : str = "NEMO model",
        iperio: bool = False,
        nftype: str | None = None,
        linssh: bool = False,
        vco: str = "1d",
        nbghost_child: int | None = 4,
    ) -> Self:
        """
        Create a virtual NEMODataTree from a dictionary of paths to NEMO model output files,
        organised into a hierarchy of domains (i.e., 'parent', 'child', 'grandchild').

        Parameters
        ----------
        prefix : str
            Prefix shared by the paths to all NEMO grid files.
        paths : dict[str, str]
            Dictionary containing paths to NEMO grid files, structured as:
            {
                'parent': {'domain': 'path/to/domain.nc',
                            'gridT': 'path/to/gridT.nc',
                            ...,
                            'icemod': 'path/to/icemod.nc',
                            },
                'child': {'1': {'domain': 'path/to/child_domain.nc',
                                'gridT': 'path/to/child_gridT.nc',
                                ...,
                                'icemod': 'path/to/child_icemod.nc',
                                },
                            },
                'grandchild': {'2': {'domain': 'path/to/grandchild_domain.nc',
                                        'gridT': 'path/to/grandchild_gridT.nc',
                                        ...,
                                        'icemod': 'path/to/grandchild_icemod.nc',
                                        },
                                }
            }

        nests : dict[str, str], optional
            Dictionary describing the properties of nested domains, structured as:
            {
                "1": {
                    "parent": "/",
                    "rx": rx,
                    "ry": ry,
                    "imin": imin,
                    "imax": imax,
                    "jmin": jmin,
                    "jmax": jmax,
                    "iperio": iperio,
                    },
            }
            where `rx` and `ry` are the horizontal refinement factors, and `imin`, `imax`, `jmin`, `jmax`
            define the indices of the child (grandchild) domain within the parent (child) domain. Zonally
            periodic nested domains should be specified with `iperio=True`.

        drop_vars : list[str] | None, optional
            Variables to drop in the virtual datasets before creating the NEMODataTree.

        loadable_vars : list[str] | None, optional
            Variables to load as Dask/NumPy arrays instead of as virtual arrays before creating the NEMODataTree.

        name: str, optional
            Name of the Virtual NEMODataTree. Default is "NEMO model".

        iperio: bool = False
            Zonal periodicity of the parent domain. Default is False.

        nftype: str, optional
            Type of north fold lateral boundary condition to apply. Options are 'T' for T-point pivot or 'F' for F-point
            pivot. By default, no north fold lateral boundary condition is applied (None).

        linssh: bool = False
            Linear free-surface approximation. If True, vertical coordinates are time-independent and given by (e3t_0, e3u_0, e3v_0, e3w_0, e3f_0) in domain_cfg.
            If False, vertical coordinates are time-dependent and must be specified in NEMO model grid datasets. Default is False.

        vco : str = "1d"
            Vertical reference variables. Options are '1d' to use 1-dimensional vertical reference coordinates or '3d' to use 3-dimensional vertical reference coordinates (deptht, depthu, depthv, depthw, depthf). Default is '1d'.

        nbghost_child : int | None = 4
            Number of ghost cells to remove from the lateral boundaries (west, east, south, north) of the (grand)child domains. Must equal the number of ghost cells present in the (grand)child output files. Default is 4. If None, no ghost cells are removed and the full (grand)child domain is used.

        Returns
        -------
        NEMODataTree
            Virtual DataTree storing NEMO model outputs.

        Examples
        --------
        Create a zonally periodic virtual `NEMODataTree` with north folding on T-points from a dictionary of paths to local netCDF files:

        >>> from nemo_cookbook import NEMODataTree
        >>> paths = {"parent": {
        ...          "domain": "/prefix/domain_cfg.nc",
        ...          "gridT": "/prefix/*_gridT.nc",
        ...          "gridU": "/prefix/*_gridU.nc",
        ...          "gridV": "/prefix/*_gridV.nc",
        ...          "gridW": "/prefix/*_gridW.nc",
        ...          "icemod": "/prefix/*_icemod.nc",
        ...          }}
        >>> nemo = NEMODataTree.virtualize_from_paths(prefix="/prefix", paths=paths, name="My NEMO model", iperio=True, nftype="T")

        Create a regional virtual `NEMODataTree` using a linear free-surface approximation from a dictionary of paths to local netCDF files:

        >>> nemo = NEMODataTree.virtualize_from_paths(prefix="/prefix", paths=paths, name="My NEMO model", iperio=False, nftype=None, linssh=True)

        See Also
        --------
        from_paths
        """
        # -- Validate Inputs -- #
        if not isinstance(prefix, str):
            raise TypeError("`prefix` must be a string.")
        if not isinstance(paths, dict):
            raise TypeError("`paths` must be a dictionary or nested dictionary.")
        if not isinstance(nests, (dict, type(None))):
            raise TypeError("`nests` must be a dictionary or None.")
        if drop_vars is not None and not isinstance(drop_vars, list):
            raise TypeError("`drop_vars` must be a list of strings or None.")
        if loadable_vars is not None and not isinstance(loadable_vars, list):
            raise TypeError("`loadable_vars` must be a list of strings or None.")
        if not isinstance(name, str):
            raise TypeError("`name` must be a string.")
        if not isinstance(iperio, bool):
            raise TypeError("zonal periodicity (`iperio`) of parent domain must be a boolean.")
        if nftype is not None and nftype not in ("T", "F"):
            raise ValueError(
                "north fold type (`nftype`) of parent domain must be 'T' (T-pivot fold), 'F' (F-pivot fold), or None."
            )
        if not isinstance(linssh, bool):
            raise TypeError("linear free-surface approximation (`linssh`) must be a boolean.")
        if vco not in ("1d", "3d"):
            raise ValueError(
                "vertical reference coordinates (`vco`) must be '1d' (1-dimensional) or '3d' (3-dimensional)."
            )
        if isinstance(nbghost_child, bool) or not isinstance(nbghost_child, (int, type(None))):
            raise TypeError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be an integer or None."
            )
        if nbghost_child is not None and nbghost_child < 0:
            raise ValueError(
                "number of ghost cells along the western/southern boundaries (`nbghost_child`) must be a non-negative integer or None."
            )

        # -- Open Virtual Datasets -- #
        d_vds = create_virtual_dataset_dict(prefix=prefix,
                                            paths=paths,
                                            nests=nests,
                                            drop_vars=drop_vars,
                                            loadable_vars=loadable_vars,
                                            )

        # -- Create Virtual NEMODataTree -- #
        nemo = NEMODataTree.from_datasets(datasets=d_vds,
                                          nests=nests,
                                          name=name,
                                          iperio=iperio,
                                          nftype=nftype,
                                          read_mask=True,
                                          vco=vco,
                                          linssh=linssh,
                                          nbghost_child=nbghost_child,
                                          )

        return nemo

    def merge(self, trees: list[Self], **kwargs) -> Self:
        """
        Merge any number of NEMODataTree objects into a single NEMODataTree.

        Parameters
        ----------
        trees : list[NEMODataTree]
            Merge together all variables in these NEMODataTree objects.
        **kwargs
            Additional keyword arguments passed to xarray.merge.

        Returns
        -------
        NEMODataTree
            NEMODataTree with combined variables from the inputs.

        Examples
        --------
        Merge the variables from two NEMODataTree objects `nemo` and `nemo_other` into a single NEMODataTree `nemo_merged`:

        >>> nemo_merged = nemo.merge([nemo_other], compat="no_conflicts")

        See Also
        --------
        concat
        """
        # -- Validate Input -- #
        if not (isinstance(trees, list) and all(isinstance(tree, NEMODataTree) for tree in trees)):
            raise TypeError("trees must be a list of NEMODataTree objects to merge into a single NEMODataTree")

        # Merge NEMODataTree underyling xarray.DataTrees:
        datatree = xr.merge(objects=[self] + trees, **kwargs)

        # Convert the resulting xarray.DataTree into a NEMODataTree:
        nemo = super().from_dict(datatree.to_dict())

        # -- Update NEMODataTree properties -- #
        nemo["/"].attrs.update({"nftype": datatree["/"].attrs.get("nftype", None),
                                "iperio": datatree["/"].attrs.get("iperio", False)
                                })
        # Retain name of this NEMODataTree:
        nemo.name = self.name

        # -- Validate NEMO grid node Datasets -- #
        for key in [grid for grid in nemo.groups if grid.startswith("grid")]:
            validate_nemo_grid_node(key=key, value=nemo[key])

        return nemo

    def concat(self, trees: list[Self], dim: str | xr.DataArray, **kwargs) -> Self:
        """
        Concatenate any number of NEMODataTree objects along a new or existing dimension.

        Parameters
        ----------
        trees : list[NEMODataTree]
            Concatenate together all variables in these NEMODataTree objects.
        dim : str | xr.DataArray
            Dimension along which to concatenate the NEMODataTree objects. This can either be a new dimension name,
            in which case it is added along axis=0, or an existing dimension name, in which case the location of the
            dimension is unchanged. If dimension is provided as an xarray.DataArray, its name is used as the dimension
            to concatenate along and its values are added as a coordinate.
        **kwargs
            Additional keyword arguments passed to xarray.concat.

        Returns
        -------
        NEMODataTree
            NEMODataTree with concatenated variables from the inputs.

        Examples
        --------
        Concatenate two NEMODataTree objects `nemo` and `nemo_other` along an existing dimension `time_counter`:

        >>> nemo_concat = nemo.concat([nemo_other], dim="time_counter")

        Concatenate two NEMODataTree objects `nemo` and `nemo_other` representing ensemble members along a new dimension `ens`:

        >>> ens = xr.DataArray(data=[1,2],
        ...                    dims="ens",
        ...                    coords={"ens": ("ens", [1,2])}
        ...                    )
        >>> nemo_concat = nemo.concat([nemo_other], dim=ens)

        See Also
        --------
        merge
        """
        # -- Validate Input -- #
        if not (isinstance(trees, list) and all(isinstance(tree, NEMODataTree) for tree in trees)):
            raise TypeError("trees must be a list of NEMODataTree objects to concatenate along a given dimension")
        if not isinstance(dim, (str, xr.DataArray)):
            raise TypeError("dim must be a string or an xarray.DataArray specifying the dimension to concatenate along")

        # Concatenate NEMODataTree underlying xarray.DataTrees:
        datatree = xr.concat(objs=[self] + trees, dim=dim, **kwargs)

        # Convert the resulting xarray.DataTree into a NEMODataTree:
        nemo = super().from_dict(datatree.to_dict())

        # -- Update NEMODataTree properties -- #
        nemo["/"].attrs.update({"nftype": datatree["/"].attrs.get("nftype", None),
                                "iperio": datatree["/"].attrs.get("iperio", False)
                                })
        # Retain name of this NEMODataTree (DataTree names are not stored in attrs):
        nemo.name = self.name

        # -- Validate NEMO grid node Datasets -- #
        for key in [grid for grid in nemo.groups if grid.startswith("grid")]:
            validate_nemo_grid_node(key=key, value=nemo[key])

        return nemo
    
    def __setitem__(
            self,
            key: str,
            value: NEMODataArray | xr.DataArray | xr.Dataset,
            strict: bool = True
        ) -> None:
        """
        Set a child node or variable in this NEMODataTree.

        Overloads the __setitem__() method of xarray.DataTree to allow
        setting NEMODataArrays via variable paths (i.e, /grid/var).

        Optionally set strict=False to bypass validation of child grid nodes.

        Parameters
        ----------
        key : str
            Name of variable or child node, or unix-like path to variable
            within a child node.

        value : NEMODataArray | xarray.DataArray | xarray.Dataset
            Object to set at the specified key. If a NEMODataArray is provided,
            the underlying xarray.DataArray will be set at the specified key.

        strict : bool, optional
            Validate Datasets assigned to NEMO grid nodes to ensure they contain
            the required dimensions and coordinates. Default is True.

        Returns
        -------
        None
        """
        # -- Access DataArray from NEMODataArray -- #
        if isinstance(value, NEMODataArray):
            value = value.data

        if strict and isinstance(value, xr.Dataset):
            # -- Validate NEMO grid node Dataset -- #
            validate_nemo_grid_node(key=key, value=value)

        return super().__setitem__(key, value)

    def __getitem__(self, key: str) -> Self | NEMODataArray:
        """
        Access child nodes, variables, or coordinates stored in this NEMODataTree.

        Returned object will be either a NEMODataTree or NEMODataArray object depending
        on whether the key points to a child node or variable.

        Overloads the __getitem__() method of xarray.DataTree to return NEMODataArrays
        accessed via variable paths (i.e, /grid/var).

        Parameters
        ----------
        key : str
            Name of variable / child within this node, or unix-like path to variable
            / child within another node.

        Returns
        -------
        NEMODataTree | NEMODataArray
        """
        # -- Access child node or variable -- #
        item = super().__getitem__(key=key)
        is_gridpath = key.startswith("/grid") or key.startswith("grid")

        # -- Return NEMODataArray -- #
        if isinstance(item, xr.DataArray) and is_gridpath:
            # Define grid path relative to root (e.g., '/gridT/tos' -> 'gridT'):
            grid = key.lstrip("/").rsplit("/", 1)[0]
            item = NEMODataArray(da=item,
                                 tree=self,
                                 grid=grid
                                 )

        return item

    def _get_properties(
        self, dom: str | None = None, grid: str | None = None, infer_dom: bool = False
    ) -> str | tuple[str, ...]:
        """
        Get NEMO model domain and grid properties.

        The domain prefix & suffix (e.g., '1_', '1') are returned
        if only the NEMO model domain (`dom`) is specified.

        The grid suffix (e.g., 't', 'u', 'v', 'w', 'f') is returned if
        only the NEMO model grid (`grid`) is specified.

        The domain number, domain prefix & suffix, and grid suffix
        are returned if both the NEMO model grid (`grid`) and
        `infer_dom = True` are specified.

        Parameters
        ----------
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '.', '1', '2', '3', etc.).
        grid : str, optional
            Path to NEMO model grid (e.g., 'gridT').
        infer_dom : bool, optional
            Whether to infer the domain number & domain name from only the
            grid path. Default is False.

        Returns
        -------
        str | tuple[str, ...]
            NEMO model domain and grid properties.
        """
        if (grid is None) and (dom is not None):
            dom_prefix = "" if dom == "." else f"{dom}_"
            dom_suffix = "" if dom == "." else f"{dom}"
            return dom_prefix, dom_suffix
        else:
            grid_keys = list(dict(self.subtree_with_keys).keys())
            if grid not in grid_keys:
                raise KeyError(
                    f"grid '{grid}' not found in available NEMODataTree grids {grid_keys}."
                )
            grid_suffix = f"{grid.lower()[-1]}"

            if infer_dom:
                dom_inds = [char for char in grid if char.isdigit()]
                dom_prefix = f"{dom_inds[-1]}_" if len(dom_inds) != 0 else ""
                dom = dom_prefix[:-1] if dom_prefix != "" else "."
                dom_suffix = dom if dom != "." else ""
                return dom, dom_prefix, dom_suffix, grid_suffix
            else:
                return grid_suffix

    def _get_grid_paths(self, dom: str) -> dict[str, str]:
        """
        Get paths to NEMO model grids in a given domain.

        Parameters
        ----------
        dom : str
            Prefix of NEMO domain in the DataTree (e.g., '.', '1', '2', '3', etc.).

        Returns
        -------
        dict[str, str]
            Dictionary of NEMO model grid paths.
        """
        if dom == ".":
            grid_paths = [
                path for path in dict(self.subtree_with_keys) if ("_" not in path) and ("grid" in path)
            ]
        else:
            pattern = re.compile(pattern=rf"^[^/]+(?:/\d+_[^/]+)*/{dom}_[^/]+$")
            grid_paths = [path for path in dict(self.subtree_with_keys) if pattern.fullmatch(string=path)]

        d_paths = {path.split("/")[0]: path for path in grid_paths}

        return d_paths

    def _get_ijk_names(self, dom: str | None = None, grid: str | None = None) -> dict[str, str]:
        """
        Get (i, j, k) grid index names for given NEMO model domain.

        If path to NEMO model grid is provided, domain is inferred.

        Parameters
        ----------
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
        grid : str, optional
            Path to NEMO model grid (e.g., 'gridT').

        Returns
        -------
        dict[str, str]
            NEMO model grid index names.
        """
        if grid is not None:
            dom, _, dom_suffix, _ = self._get_properties(grid=grid, infer_dom=True)
        else:
            _, dom_suffix = self._get_properties(dom=dom)

        indexes = ["i", "j", "k"]
        if dom == ".":
            d_ijk = {index: index for index in indexes}
        else:
            d_ijk = {index: f"{index}{dom_suffix}" for index in indexes}

        return d_ijk

    def _get_weights(self, grid: str, dims: list, fillna: bool = True) -> xr.DataArray:
        """
        Get the weights (scale factors) for specified dimensions of a NEMO model grid.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid where weights are stored (e.g., 'gridT').
        dims : list
            Dimensions to collect weights for.
        fillna : bool, optional
            Fill NaN values in weights with zeros. Default is True.

        Returns
        -------
        NEMODataArray
            Weights (scale factors) for the specified dimensions of the NEMO model grid.
        """
        if any(dim not in ["i", "j", "k"] for dim in dims):
            raise ValueError(
                "dims must be a list containing one or more of the following dimensions: ['i', 'j', 'k']."
            )

        grid_suffix = self._get_properties(grid=grid)

        weights_dict = {
            "i": f"e1{grid_suffix}",
            "j": f"e2{grid_suffix}",
            "k": f"e3{grid_suffix}",
        }
        try:
            weights_list = [self[f"{grid}/{weights_dict[dim]}"] for dim in dims]
        except KeyError as e:
            raise KeyError(
                f"weights missing for dimensions {dims} of NEMO model grid {grid}"
            ) from e

        if len(weights_list) == 1:
            weights = weights_list[0]
        elif len(weights_list) == 2:
            weights = weights_list[0] * weights_list[1]
        elif len(weights_list) == 3:
            weights = weights_list[0] * weights_list[1] * weights_list[2]

        if fillna:
            weights = weights.fillna(value=0)

        return weights

    def add_geoindex(
        self,
        grid: str,
    ) -> Self:
        """
        Add geographical index variables to a given NEMO model grid.

        This enables users to index grid variables using geographical
        coordinates (e.g., glamt, gphit) in addition to their (i, j, k)
        dimensions.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid to add geographical indexes (e.g., 'gridT').

        Returns
        -------
        NEMODataTree
            NEMO DataTree with geographical indexes added to specified model grid.

        Examples
        --------
        Add glamt, gphit as geographical indexes to the T-grid of the NEMO parent domain:

        >>> nemo.add_geoindex(grid="gridT")

        """
        # -- Set geographical indexes -- #
        _, dom_prefix, _, grid_suffix = self._get_properties(grid=grid, infer_dom=True)
        lon_name = f"{dom_prefix}glam{grid_suffix}"
        lat_name = f"{dom_prefix}gphi{grid_suffix}"
        self_copy = self.copy()
        self_copy[grid] = (
            self_copy[grid]
            .dataset.assign_coords(
                {lat_name: self_copy[grid][lat_name], lon_name: self_copy[grid][lon_name]}
            )
            .set_xindex(
                (lat_name, lon_name),
                NDPointIndex,
                tree_adapter_cls=SklearnGeoBallTreeAdapter,
            )
        )

        return self_copy

    def cell_area(
        self,
        grid: str,
        dim: str,
    ) -> xr.DataArray:
        """
        Calculate grid cell areas orthogonal to a given dimension of a NEMO model grid.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid from which to calculate grid cell areas
            (e.g., 'gridT').
        dim : str
            Dimension orthogonal to grid cell area to
            calculate (e.g., 'k' returns e1 * e2).

        Returns
        -------
        NEMODataArray
            Grid cell areas (m^2) for the specified NEMO model grid.

        Examples
        --------
        Compute the horizontal area of each grid cell centered on a T-grid point
        in the NEMO parent domain:

        >>> nemo.cell_area(grid="gridT", dim="k")

        Note, `dim` represents the dimension orthogonal to the grid cell
        area to be computed.

        See Also
        --------
        cell_volume
        """
        grid_suffix = self._get_properties(grid=grid)

        if dim not in ["i", "j", "k"]:
            raise ValueError(f"dim {dim} must be one of ['i', 'j', 'k'].")

        match dim:
            case "i":
                cell_area = (
                    self[f"{grid}/e3{grid_suffix}"] * self[f"{grid}/e2{grid_suffix}"]
                )
            case "j":
                cell_area = (
                    self[f"{grid}/e3{grid_suffix}"] * self[f"{grid}/e1{grid_suffix}"]
                )
            case "k":
                cell_area = (
                    self[f"{grid}/e2{grid_suffix}"] * self[f"{grid}/e1{grid_suffix}"]
                )
        cell_area.data.name = "areacello"

        return cell_area.masked

    def cell_volume(self, grid: str) -> xr.DataArray:
        """
        Calculate grid cell volumes for a given NEMO model grid.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid to calculate grid cell volumes
            (e.g., 'gridT').

        Returns
        -------
        NEMODataArray
            Grid cell volumes for the specified NEMO model grid.

        Examples
        --------
        Compute the volume of each grid cell centered on a V-grid point
        in the NEMO parent domain:

        >>> nemo.cell_volume(grid="gridV")

        See Also
        --------
        cell_area
        """
        grid_suffix = self._get_properties(grid=grid)

        cell_volume = (
            self[f"{grid}/e3{grid_suffix}"]
            * self[f"{grid}/e1{grid_suffix}"]
            * self[f"{grid}/e2{grid_suffix}"]
        )
        cell_volume.data.name = "volcello"

        return cell_volume.masked

    def divergence(
        self,
        uv_vars: list[str],
        dom: str = ".",
    ) -> xr.DataArray:
        """
        Calculate the horizontal divergence of a vector field defined on NEMO model
        U and V-grids.

        Parameters
        ----------
        uv_vars : list[str]
            Name of vector variables given as a list of i and j components of the
            vector field, respectively (e.g., ['uo', 'vo']).
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        NEMODataArray
            Horizontal divergence of vector field defined on the NEMO model T-grid.

        Examples
        --------
        Compute the horizontal divergence of the seawater velocity field in the
        NEMO parent domain:

        >>> nemo.divergence(dom=".", uv_vars=["uo", "vo"])

        where `uv_vars` expects a list of the `i` and `j` components of the vector
        field, respectively.

        See Also
        --------
        curl
        """
        # -- Validate input -- #
        if not isinstance(uv_vars, list) or len(uv_vars) != 2:
            raise ValueError(
                "uv_vars must be a list of two strings (e.g., ['uo', 'vo'])."
            )
        if not isinstance(dom, str):
            raise ValueError(
                "dom must be a string specifying the prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)
        ijk_names = self._get_ijk_names(dom=dom)
        i_name, j_name = ijk_names["i"], ijk_names["j"]


        # -- Define i,j vector components -- #
        var_i, var_j = uv_vars[0], uv_vars[1]
        if var_i not in self[grid_paths["gridU"]].data_vars:
            raise KeyError(f"variable '{var_i}' not found in grid '{grid_paths['gridU']}'.")
        if var_j not in self[grid_paths["gridV"]].data_vars:
            raise KeyError(f"variable '{var_j}' not found in grid '{grid_paths['gridV']}'.")

        nda_i = self[f"{grid_paths['gridU']}/{var_i}"].masked
        nda_j = self[f"{grid_paths['gridV']}/{var_j}"].masked

        # -- Collect grid scale factors defined on U, V and T-points -- #
        e2u_e3u = nda_i.metrics["e3"] * nda_i.metrics["e2"]
        e1v_e3v = nda_j.metrics["e3"] * nda_j.metrics["e1"]
        e1t_e2t_e3t = self.cell_volume(grid=grid_paths["gridT"])

        # -- Calculate horizontal divergence on T-points -- #
        result = ((e2u_e3u * nda_i).diff(dim=i_name) + (e1v_e3v * nda_j).diff(dim=j_name))
        divergence = (1 / e1t_e2t_e3t) * result.masked

        # -- Update NEMODataArray properties -- #
        divergence.name = f"div({var_i}, {var_j})"

        return divergence

    def curl(
        self,
        uv_vars: list[str],
        dom: str = ".",
    ) -> xr.DataArray:
        """
        Calculate the vertical component of the curl of a vector field defined on
        NEMO model U and V-grids.

        Parameters
        ----------
        uv_vars : list[str]
            Name of vector variables given as a list of i and j components of the
            vector field, respectively (e.g., ['uo', 'vo']).
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        NEMODataArray
            Vertical component of the curl of a vector field, defined on the NEMO model
            F-grid.

        Examples
        --------
        Compute the vertical component of the curl of the seawater velocity field in
        the second NEMO nested child domain:

        >>> nemo.curl(dom="2", uv_vars=["uo", "vo"])

        where `uv_vars` expects a list of the `i` and `j` components of the vector field,
        respectively.

        For north folding NEMO parent domains, the northernmost F-point row is filled
        using the north fold lateral boundary condition applied to the `i` component of
        the vector field.

        See Also
        --------
        divergence
        """
        # -- Validate input -- #
        if not isinstance(uv_vars, list) or len(uv_vars) != 2:
            raise ValueError(
                "uv_vars must be a list of two strings (e.g., ['uo', 'vo'])."
            )
        if not isinstance(dom, str):
            raise ValueError(
                "dom must be a string specifying the prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)
        ijk_names = self._get_ijk_names(dom=dom)
        i_name, j_name = ijk_names["i"], ijk_names["j"]

        # -- Define i,j vector components -- #
        var_i, var_j = uv_vars[0], uv_vars[1]
        if var_i not in self[grid_paths["gridU"]].data_vars:
            raise KeyError(f"variable '{var_i}' not found in grid '{grid_paths['gridU']}'.")
        if var_j not in self[grid_paths["gridV"]].data_vars:
            raise KeyError(f"variable '{var_j}' not found in grid '{grid_paths['gridV']}'.")

        nda_i = self[f"{grid_paths['gridU']}/{var_i}"].masked
        nda_j = self[f"{grid_paths['gridV']}/{var_j}"].masked

        # -- Collect grid scale factors defined on U, V and F-points -- #
        e1u = nda_i.metrics["e1"]
        e2v = nda_j.metrics["e2"]
        e1f_e2f = self.cell_area(grid=grid_paths["gridF"], dim="k")

        # -- Calculate vertical component of the curl on F-points -- #
        # Here, (u * e1u) is a vector component (psgn = -1) across the north fold:
        result = ((nda_j * e2v).diff(dim=i_name) - (nda_i * e1u).diff(dim=j_name, psgn=-1))
        curl =  result.masked * (1 / e1f_e2f)

        # -- Update NEMODataArray properties -- #
        curl.name = f"curl({var_i}, {var_j})"

        return curl

    def clip_grid(
        self,
        grid: str,
        bbox: tuple,
    ) -> Self:
        """
        Clip a NEMO model grid to specified longitude and latitude range.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid to clip (e.g., 'gridT').
        bbox : tuple
            Bounding box to clip to (lon_min, lon_max, lat_min, lat_max).

        Returns
        -------
        NEMODataTree
            NEMO DataTree with specified model grid clipped to bounding box.

        Examples
        --------
        Clip T-grid in a NEMO parent domain in the bounding box (-80°E, 0°E, 40°N, 80°N):

        >>> bbox = (-80, 0, 40, 80)

        >>> nemo.clip_grid(grid="gridT", bbox=bbox)

        See Also
        --------
        clip_domain
        """
        # -- Validate input -- #
        if not isinstance(bbox, tuple) or len(bbox) != 4:
            raise ValueError(
                "bounding box must be a tuple (lon_min, lon_max, lat_min, lat_max)."
            )

        # -- Get NEMO model grid properties -- #
        dom, dom_prefix, _, grid_suffix = self._get_properties(grid=grid, infer_dom=True)
        ijk_names = self._get_ijk_names(dom=dom)

        # -- Clip the grid to given bounding box -- #
        # Indexing with a mask requires loading coords into memory:
        glam = self[grid][f"{dom_prefix}glam{grid_suffix}"]
        gphi = self[grid][f"{dom_prefix}gphi{grid_suffix}"]

        # Define bbox mask:
        mask = (
            (glam >= bbox[0])
            & (glam <= bbox[1])
            & (gphi >= bbox[2])
            & (gphi <= bbox[3])
            )

        # Find rows/columns containing at least one valid grid point:
        rows = mask.any(dim=ijk_names["i"])
        cols = mask.any(dim=ijk_names["j"])
        j_idx = np.where(rows.compute())[0]
        i_idx = np.where(cols.compute())[0]

        if len(j_idx) == 0 or len(i_idx) == 0:
            raise ValueError(f"No {grid[-1]}-grid points found inside specified bbox.")

        # Subset NEMO model grid to bounding box:
        grid_clipped = (self[grid].dataset
                        .where(mask, drop=False)
                        .isel({ijk_names["j"]: slice(j_idx.min(), j_idx.max() + 1),
                               ijk_names["i"]: slice(i_idx.min(), i_idx.max() + 1),
                               })
                        )

        # Restore integer & boolean (e.g., land-sea mask) dtypes promoted by .where():
        d_dtypes = {var: self[grid][var].dtype for var in self[grid].dataset.data_vars}
        for var, dtype in d_dtypes.items():
            if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
                grid_clipped[var] = grid_clipped[var].fillna(0).astype(dtype)

        # -- Update lateral boundary conditions of grid node -- #
        # Zonal periodicity requires all i-columns:
        is_iperio = (i_idx.min() == 0) and (i_idx.max() == self[grid].sizes[ijk_names["i"]] - 1)
        iperio = self[grid].attrs.get("iperio", False)

        # North folding requires the northernmost j-row of the original grid:
        is_nfolding = j_idx.max() == self[grid].sizes[ijk_names["j"]] - 1
        nftype = self[grid].attrs.get("nftype", self.attrs.get("nftype") if dom == "." else None)

        grid_clipped = grid_clipped.assign_attrs({
            "iperio": bool(iperio and is_iperio),
            "nftype": nftype if (is_iperio and is_nfolding) else None,
        })

        # -- Update shallow copy of NEMODataTree -- #
        self_copy = self.copy()
        self_copy[grid].dataset = grid_clipped

        return self_copy

    def clip_domain(
        self,
        dom: str,
        bbox: tuple,
    ) -> Self:
        """
        Clip a NEMO model domain to specified longitude and latitude range.

        Parameters
        ----------
        dom : str
            Prefix of NEMO domain in the DataTree (e.g., '.', '1', '2', '3', etc.).
        bbox : tuple
            Bounding box to clip to (lon_min, lon_max, lat_min, lat_max).

        Returns
        -------
        NEMODataTree
            NEMO DataTree with specified model domain clipped to bounding box.

        Examples
        --------
        Clip all model grids in a NEMO parent domain in the bounding box
        (-80°E, 0°E, 40°N, 80°N):

        >>> bbox = (-80, 0, 40, 80)

        >>> nemo.clip_domain(dom=".", bbox=bbox)

        See Also
        --------
        clip_grid
        """
        # -- Validate input -- #
        if not isinstance(dom, str):
            raise ValueError(
                "dom must be a string specifying the prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )
        if not isinstance(bbox, tuple) or len(bbox) != 4:
            raise ValueError(
                "bounding box must be a tuple: (lon_min, lon_max, lat_min, lat_max)."
            )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)
        ijk_names = self._get_ijk_names(dom=dom)
        i_name, j_name = ijk_names["i"], ijk_names["j"]

        # -- Clip grids to given bounding box -- #
        if not grid_paths:
            raise ValueError(f"NEMO model domain '{dom}' not found in the DataTree.")
        if "gridT" not in grid_paths:
            raise ValueError(f"NEMO model domain '{dom}' must include a T-grid to clip to a bounding box.")

        # Clip shallow copy of NEMODataTree T-grid using lon/lat bbox:
        self_copy = self.copy().clip_grid(grid=grid_paths["gridT"], bbox=bbox)
        # Store (i, j) coords & lateral boundary conditions of bbox on T-grid:
        i_bbox = self_copy[grid_paths["gridT"]][i_name]
        j_bbox = self_copy[grid_paths["gridT"]][j_name]
        d_lbc = {key: self_copy[grid_paths["gridT"]].attrs[key] for key in ("iperio", "nftype")}

        for grid in [path for key, path in grid_paths.items() if key != "gridT"]:
            # Clip adjacent horizontal grid using (i, j) coords of clipped T-grid:
            match self._get_properties(grid=grid):
                case "u":
                    grid_clipped = self[grid].dataset.sel({i_name: i_bbox + 0.5, j_name: j_bbox})
                case "v":
                    grid_clipped = self[grid].dataset.sel({i_name: i_bbox, j_name: j_bbox + 0.5})
                case "w":
                    grid_clipped = self[grid].dataset.sel({i_name: i_bbox, j_name: j_bbox})
                case "f":
                    grid_clipped = self[grid].dataset.sel({i_name: i_bbox + 0.5, j_name: j_bbox + 0.5})

            # Update lateral boundary conditions to match clipped T-grid:
            grid_clipped = grid_clipped.assign_attrs(d_lbc)
            # Update shallow copy of NEMODataTree:
            self_copy[grid].dataset = grid_clipped

        return self_copy

    def mask_with_polygon(
        self,
        grid: str,
        lon_poly: list | np.ndarray,
        lat_poly: list | np.ndarray,
    ):
        """
        Create mask of NEMO model grid points contained within a polygon.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid where longitude and latitude coordinates
            are stored (e.g., 'gridT').
        lon_poly : list | ndarray
            Longitudes of closed polygon.
        lat_poly : list | ndarray
            Latitudes of closed polygon.

        Returns
        -------
        xr.DataArray
            Boolean mask identifying NEMO model grid points which are inside
            the polygon.

        Examples
        --------
        Create a regional boolean mask using the geographical coordinates of a closed
        polygon `lon_poly` and `lat_poly` in a NEMO parent domain:


        >>> nemo.mask_with_polygon(grid="gridT",
        ...                        lon_poly=lon_poly,
        ...                        lat_poly=lat_poly,
        ...                        )

        See Also
        --------
        NEMODataArray.masked_statistic
        """
        # -- Validate input -- #
        if not isinstance(lon_poly, (np.ndarray, list)) or not isinstance(
            lat_poly, (np.ndarray, list)
        ):
            raise TypeError(
                "longitude & latitude coordinates of polygon must be numpy arrays or lists."
            )
        if (lon_poly[0] != lon_poly[-1]) or (lat_poly[0] != lat_poly[-1]):
            raise ValueError(
                "longitude & latitude coordinates must form a closed polygon."
            )

        # -- Get NEMO model grid properties -- #
        dom, dom_prefix, _, grid_suffix = self._get_properties(grid=grid, infer_dom=True)
        ijk_names = self._get_ijk_names(grid=grid)
        i_name, j_name = ijk_names["i"], ijk_names["j"]

        if dom == ".":
            lon_name = f"glam{grid_suffix}"
            lat_name = f"gphi{grid_suffix}"
        else:
            lon_name = f"{dom_prefix}glam{grid_suffix}"
            lat_name = f"{dom_prefix}gphi{grid_suffix}"

        # -- Create mask using polygon coordinates -- #
        mask = create_polygon_mask(
            lon_grid=self[grid][lon_name],
            lat_grid=self[grid][lat_name],
            lon_poly=lon_poly,
            lat_poly=lat_poly,
            dims=(j_name, i_name),
        )

        return mask

    def extract_mask_boundary(
        self,
        mask: xr.DataArray,
        uv_vars: list | None = None,
        vars: list | None = None,
        dom: str = ".",
    ) -> xr.Dataset:
        """
        Extract the piecewise boundary of a masked region defined on a NEMO model grid.

        The boundary of the region represents the staggered set of NEMO U- and V-grid
        cell faces which form a continuous section upon which normal velocities are
        defined. 

        Scalar variables defined on the NEMO model T-grid are linearly interpolated
        onto the appropriate U/V-grid cell face.

        Parameters
        ----------
        mask : xr.DataArray
            Boolean mask identifying NEMO model grid points which
            are inside the region of interest.
        uv_vars : list, optional
            Names of velocity variables to extract along the boundary.
            Default is ['uo', 'vo'].
        vars : list, optional
            Names of scalar variables to extract along the boundary.
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        xr.Dataset
            Dataset containing variables and NEMO model coordinates
            extracted along the boundary of the mask.

        Examples
        --------
        Extract normal velocities and absolute salinity along the boundary of
        a masked region in the NEMO parent domain:

        >>> nemo.extract_mask_boundary(mask=mask_osnap,
        ...                            uv_vars=["uo", "vo"],
        ...                            vars=["so_abs"],
        ...                            dom=".",
        ...                            )

        See Also
        --------
        extract_section
        """
        # -- Validate Input -- #
        if not isinstance(mask, xr.DataArray):
            raise TypeError("mask must be an xarray DataArray")
        if not isinstance(dom, str):
            raise TypeError(
                "dom must be a string specifying prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )
        if uv_vars is None:
            uv_vars = ["uo", "vo"]
        else:
            if not isinstance(uv_vars, list) or len(uv_vars) != 2:
                raise TypeError(
                    "uv_vars must be a list of velocity variables to extract (e.g., ['uo', 'vo'])."
                )

        # -- Get NEMO model grid properties -- #
        _, dom_suffix = self._get_properties(dom=dom)

        # -- Extract mask boundary -- #
        if f"i{dom_suffix}" not in mask.dims or f"j{dom_suffix}" not in mask.dims:
            raise ValueError(
                f"mask must have dimensions 'i{dom_suffix}' and 'j{dom_suffix}'"
            )
        i_bdy, j_bdy, flux_type, flux_dir = get_mask_boundary(mask)

        # -- Construct boundary dataset -- #
        # Neglecting final indices -> duplicate of the first indices:
        ds_bdy = create_boundary_dataset(
            nemo=self,
            dom=dom,
            i_bdy=i_bdy[:-1],
            j_bdy=j_bdy[:-1],
            flux_type=flux_type[:-1],
            flux_dir=flux_dir[:-1],
        )

        # -- Update boundary dataset with extracted section data -- #
        ds_bdy = update_boundary_dataset(
            ds_bdy=ds_bdy,
            nemo=self,
            dom=dom,
            sec_indexes=None,
            uv_vars=uv_vars,
            vars=vars,
        )

        return ds_bdy

    def extract_section(
        self,
        lon: np.ndarray,
        lat: np.ndarray,
        uv_vars: list | None = None,
        vars: list | None = None,
        dom: str = ".",
    ) -> xr.Dataset:
        """
        Extract a piecewise hydrographic section from a NEMODataTree.

        Hydrographic section represents the staggered set of NEMO U-
        and V-grid cell faces which form a continuous section upon which
        normal velocities are defined. 

        Scalar variables defined on the NEMO model T-grid are linearly
        interpolated onto the appropriate U/V-grid cell face.

        Parameters
        ----------
        lon : np.ndarray
            Longitudes defining the hydrographic section.
        lat : np.ndarray
            Latitudes defining the hydrographic section.
        uv_vars : list, optional
            Names of velocity variables to extract along the section.
            Default is ['uo', 'vo'].
        vars : list, optional
            Names of scalar variables to extract along the section.
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        xr.Dataset
            Dataset containing hydrographic section extracted from a NEMODataTree.

        Examples
        --------
        Extract normal velocities and potential density along the Overturning in the Subpolar
        North Atlantic (OSNAP) array defined by `lon_osnap` and `lat_osnap` coordinates in the
        NEMO parent domain:

        >>> nemo.extract_section(lon=lon_osnap,
        ...                      lat=lat_osnap,
        ...                      uv_vars=["uo", "vo"],
        ...                      vars=["sigma0"],
        ...                      dom=".",
        ...                      )

        See Also
        --------
        extract_mask_boundary
        """
        # -- Validate Input -- #
        if not isinstance(lon, np.ndarray):
            raise TypeError("lon must be a numpy array.")
        if not isinstance(lat, np.ndarray):
            raise TypeError("lat must be a numpy array.")
        if not isinstance(dom, str):
            raise TypeError(
                "dom must be a string specifying prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )
        if uv_vars is None:
            uv_vars = ["uo", "vo"]
        else:
            if not isinstance(uv_vars, list) or len(uv_vars) != 2:
                raise TypeError(
                    "uv_vars must be a list of velocity variables to extract (e.g., ['uo', 'vo'])."
                )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)

        # -- Define hydrographic section using polygon -- #
        lon_poly, lat_poly = create_section_polygon(
            lon_sec=lon,
            lat_sec=lat,
        )

        mask = self.mask_with_polygon(
            grid=grid_paths["gridT"], lon_poly=lon_poly, lat_poly=lat_poly
        )

        i_bdy, j_bdy, flux_type, flux_dir = get_mask_boundary(mask)

        # -- Create mask boundary dataset -- #
        ds_bdy = create_boundary_dataset(
            nemo=self,
            dom=dom,
            i_bdy=i_bdy,
            j_bdy=j_bdy,
            flux_type=flux_type,
            flux_dir=flux_dir,
        )

        # -- Get indexes of hydrographic section along mask boundary -- #
        dom_prefix, _ = self._get_properties(dom=dom)
        sec_indexes = get_section_indexes(
            lon_section=lon,
            lat_section=lat,
            gphib=ds_bdy[f"{dom_prefix}gphib"].values,
            glamb=ds_bdy[f"{dom_prefix}glamb"].values,
            bdy=ds_bdy["bdy"].values,
        )

        # -- Update boundary dataset with extracted section data -- #
        ds_bdy = update_boundary_dataset(
            ds_bdy=ds_bdy,
            nemo=self,
            dom=dom,
            sec_indexes=sec_indexes,
            uv_vars=uv_vars,
            vars=vars,
        )

        return ds_bdy

    def extract_meridional_section(
        self,
        lon: int | float,
        lat_min: int | float,
        lat_max: int | float,
        v_vars: list[str] | None = None,
        scalar_vars: list[str] | None = None,
        dom: str = '.',
    ) -> xr.Dataset:
        """
        Extract an approximately meridional section at a chosen longitude from a NEMODataTree.

        Hydrographic section will be located at the constant i-coordinate whose average
        longitude (following selection between lat_min and lat_max) is closest to the given
        longitude.

        Hydrographic section will be defined on the NEMO model U-grid.
        
        Scalar variables defined on the NEMO model T-grid and vector variables defined on
        the NEMO model V-grid are linearly interpolated onto the U-grid.

        Parameters
        ----------
        lon : int | float
            Longitude of meridional section.
        lat_min : int | float
            Minimum latitude of meridional section.
        lat_max : int | float
            Maximum latitude of meridional section.
        v_vars : list[str], optional
            List of NEMO V-grid variables to extract along
            meridional section.
        scalar_vars : list[str], optional
            List of scalar variable names to extract along
            meridional section.
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        xr.Dataset
            Dataset containing meridional hydrographic section extracted from a NEMODataTree.

        Examples
        --------
        Extract zonal velocities, conservative temperature and meridional wind stress along the Drake Passage located
        at -67°E in the NEMO parent domain:

        >>> nemo.extract_meridional_section(lon=-67,
        ...                                lat_min=-62,
        ...                                lat_max=-55,
        ...                                v_vars=["tauvo"],
        ...                                scalar_vars=["thetao_con"],
        ...                                dom=".",
        ...                                )

        See Also
        --------
        extract_section
        """
        # -- Validate Inputs -- #
        if not isinstance(lon, (int, float)):
            raise TypeError("Longitude must be a single numeric value.")
        if not isinstance(lat_min, (int, float)):
            raise TypeError("Minimum latitude must be a single numeric value.")
        if not isinstance(lat_max, (int, float)):
            raise TypeError("Maximum latitude must be a single numeric value.")
        if v_vars is not None and not isinstance(v_vars, list):
            raise TypeError("v_vars must be a list of variable names.")
        if scalar_vars is not None and not isinstance(scalar_vars, list):
            raise TypeError("scalar_vars must be a list of variable names.")
        if not isinstance(dom, str):
            raise TypeError(
                "dom must be a string specifying prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)
        dom_prefix, _ = self._get_properties(dom=dom)
        ijk_names = self._get_ijk_names(dom=dom)
        i_name, j_name, k_name = ijk_names["i"], ijk_names["j"], ijk_names["k"]

        # -- Validate longitude within longitude bounds of NEMODataTree -- #
        lon_min_grid = self[grid_paths["gridU"]][f"{dom_prefix}glamu"].min().values.item()
        lon_max_grid = self[grid_paths["gridU"]][f"{dom_prefix}glamu"].max().values.item()
        if (lon < lon_min_grid) or (lon > lon_max_grid):
            raise ValueError(f"Longitude of meridional section is out of bounds of the grid longitude range ({lon_min_grid}, {lon_max_grid}).")

        # -- Add geographical indexing to U-grid -- #
        nemo_geo = self.add_geoindex(grid=grid_paths["gridU"])

        # -- Determine (i, j) indices of meridional section endpoints -- #
        nemo_start = nemo_geo[grid_paths["gridU"]].dataset.sel({f"{dom_prefix}gphiu": lat_min, f"{dom_prefix}glamu": lon}, method='nearest')
        i_start = nemo_start[i_name].values.item()
        j_start = nemo_start[j_name].values.item()
        nemo_end = nemo_geo[grid_paths["gridU"]].dataset.sel({f"{dom_prefix}gphiu": lat_max, f"{dom_prefix}glamu": lon}, method='nearest')
        i_end = nemo_end[i_name].values.item()
        j_end = nemo_end[j_name].values.item()

        # Define i-index of meridional section:
        if i_start == i_end:
            i_sec = i_start
        else:
            i_list = np.arange(min([i_start, i_end]), max([i_start, i_end]) + 1)
            i_lons = []
            for i in i_list:
                i_lons.append(nemo_geo[grid_paths['gridU']][f"{dom_prefix}glamu"]
                              .sel({i_name: i, j_name: slice(j_start, j_end)})
                              .mean(dim=j_name).values.item()
                              )
            # Select i-index of meridional section closest to specified longitude:
            i_sec = i_list[np.argmin(np.abs(np.array(i_lons) - lon))]

        # Define j-index of meridional section:
        j_sec = [j_start, j_end]

        # -- Extract meridional section at specified latitude -- #
        # Select adjacent T/V-points required for interpolation using labels (e.g., i_sec ± 0.5):
        nemo_geo = nemo_geo.sel({i_name: slice(i_sec - 0.5, i_sec + 1),
                                 j_name: slice(j_sec[0], j_sec[1] + 1.5)
                                 })
        # Transform scalar T-grid variables to U-point grid:
        if scalar_vars is not None:
            for var in scalar_vars:
                nemo_geo[grid_paths["gridU"]][var] = nemo_geo[f"{grid_paths['gridT']}/{var}"].interp_to(to='U')
        # Transform V-grid variables to U-point grid:
        if v_vars is not None:
            for var in v_vars:
                nemo_geo[grid_paths["gridU"]][var] = nemo_geo[f"{grid_paths['gridV']}/{var}"].interp_to(to='U')

        # Extract meridional section & update dimensions & coordinate variables:
        ds_bdy = nemo_geo[grid_paths["gridU"]].dataset.sel({i_name: i_sec,
                                                            j_name: slice(j_sec[0], j_sec[1])
                                                            })
        ds_bdy = (ds_bdy
                  .rename_vars({f"{dom_prefix}glamu": f"{dom_prefix}glamb",
                                f"{dom_prefix}gphiu": f"{dom_prefix}gphib",
                                f"{dom_prefix}depthu": f"{dom_prefix}depthb",
                                "umask": "bmask",
                                "umaskutil": "bmaskutil",
                                "e1u": "e1b",
                                "e2u": "e2b",
                                "e3u": "e3b",
                                })
                  .rename_dims({j_name: "bdy"})
                  )

        if ("e3u_0" in ds_bdy.data_vars) and ("hu_0" in ds_bdy.data_vars):
            ds_bdy = ds_bdy.rename_vars({"e3u_0": "e3b_0",
                                         "hu_0": "hb_0"
                                         })

        # Add (i_bdy, j_bdy) indices of meridional section:
        ds_bdy["i_bdy"] = xr.DataArray(data=np.repeat(i_sec, ds_bdy["bdy"].size), dims=["bdy"])
        ds_bdy["j_bdy"] = xr.DataArray(data=np.arange(j_sec[0], j_sec[1]+1), dims=["bdy"])

        # Apply land-sea masks to all variables:
        for var in ds_bdy.data_vars:
            if ds_bdy[var].dims == ("time_counter", k_name, "bdy"):
                ds_bdy[var] = ds_bdy[var].where(ds_bdy["bmask"])
            elif ds_bdy[var].dims == ("time_counter", "bdy"):
                ds_bdy[var] = ds_bdy[var].where(ds_bdy["bmaskutil"])

        # Drop invalid global attributes from dataset:
        ds_bdy.attrs.pop("iperio", None)
        ds_bdy.attrs.pop("nftype", None)

        return ds_bdy

    def extract_zonal_section(
        self,
        lat: int | float,
        lon_min: int | float,
        lon_max: int | float,
        u_vars: list[str] | None = None,
        scalar_vars: list[str] | None = None,
        dom: str = '.',
    ) -> xr.Dataset:
        """
        Extract an approximately zonal section at a chosen latitude from a NEMODataTree.

        Hydrographic section will be located at the constant j-coordinate whose average
        latitude (following selection between lon_min and lon_max) is closest to the given
        latitude.

        Hydrographic section will be defined on the NEMO model V-grid.
        
        Scalar variables defined on the NEMO model T-grid and vector variables defined on
        the NEMO model U-grid are linearly interpolated onto the V-grid.

        Parameters
        ----------
        lat : int | float
            Latitude of zonal section.
        lon_min : int | float
            Minimum longitude of zonal section.
        lon_max : int | float
            Maximum longitude of zonal section.
        u_vars : list[str], optional
            List of NEMO U-grid variables to extract along
            zonal section.
        scalar_vars : list[str], optional
            List of scalar variable names to extract along
            zonal section.
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        Returns
        -------
        xr.Dataset
            Dataset containing zonal hydrographic section extracted from a NEMODataTree.

        Examples
        --------
        Extract meridional velocities, conservative temperature and zonal wind stress along the RAPID-MOCHA array located
        at 26.5°N in the NEMO parent domain:

        >>> nemo.extract_zonal_section(lat=26.5,
        ...                            lon_min=-81,
        ...                            lon_max=10,
        ...                            u_vars=["tauuo"],
        ...                            scalar_vars=["thetao_con"],
        ...                            dom=".",
        ...                            )

        See Also
        --------
        extract_section
        """
        # -- Validate Inputs -- #
        if not isinstance(lat, (int, float)):
            raise TypeError("Latitude must be a single numeric value.")
        if not isinstance(lon_min, (int, float)):
            raise TypeError("Minimum longitude must be a single numeric value.")
        if not isinstance(lon_max, (int, float)):
            raise TypeError("Maximum longitude must be a single numeric value.")
        if u_vars is not None and not isinstance(u_vars, list):
            raise TypeError("u_vars must be a list of variable names.")
        if scalar_vars is not None and not isinstance(scalar_vars, list):
            raise TypeError("scalar_vars must be a list of variable names.")
        if not isinstance(dom, str):
            raise TypeError(
                "dom must be a string specifying prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )

        # -- Get NEMO model grid properties -- #
        grid_paths = self._get_grid_paths(dom=dom)
        dom_prefix, _ = self._get_properties(dom=dom)
        ijk_names = self._get_ijk_names(dom=dom)
        i_name, j_name, k_name = ijk_names["i"], ijk_names["j"], ijk_names["k"]

        # -- Validate latitude within latitude bounds of NEMODataTree -- #
        lat_min_grid = self[grid_paths["gridV"]][f"{dom_prefix}gphiv"].min().values.item()
        lat_max_grid = self[grid_paths["gridV"]][f"{dom_prefix}gphiv"].max().values.item()
        if (lat < lat_min_grid) or (lat > lat_max_grid):
            raise ValueError(f"Latitude of zonal section is out of bounds of the grid latitude range ({lat_min_grid}, {lat_max_grid}).")

        # -- Add geographical indexing to V-grid -- #
        nemo_geo = self.add_geoindex(grid=grid_paths["gridV"])

        # -- Determine (i, j) indices of zonal section endpoints -- #
        nemo_start = nemo_geo[grid_paths["gridV"]].dataset.sel({f"{dom_prefix}gphiv": lat, f"{dom_prefix}glamv": lon_min}, method='nearest')
        i_start = nemo_start[i_name].values.item()
        j_start = nemo_start[j_name].values.item()
        nemo_end = nemo_geo[grid_paths["gridV"]].dataset.sel({f"{dom_prefix}gphiv": lat, f"{dom_prefix}glamv": lon_max}, method='nearest')
        i_end = nemo_end[i_name].values.item()
        j_end = nemo_end[j_name].values.item()

        # Define j-index of zonal section:
        if j_start == j_end:
            j_sec = j_start
        else:
            j_list = np.arange(min([j_start, j_end]), max([j_start, j_end]) + 1)
            j_lats = []
            for j in j_list:
                j_lats.append(nemo_geo[grid_paths['gridV']][f"{dom_prefix}gphiv"]
                              .sel({i_name: slice(i_start, i_end), j_name: j})
                              .mean(dim=i_name).values.item()
                              )
            # Select j-index of zonal section closest to specified latitude:
            j_sec = j_list[np.argmin(np.abs(np.array(j_lats) - lat))]

        # Define i-indices of zonal section:
        i_sec = [i_start, i_end]

        # -- Extract zonal section at specified latitude -- #
        # Select adjacent T/U-points required for interpolation using labels (e.g., j_sec ± 0.5):
        nemo_geo = nemo_geo.sel({i_name: slice(i_sec[0], i_sec[1] + 1.5),
                                 j_name: slice(j_sec - 0.5, j_sec + 1)
                                 })
        # Transform scalar T-grid variables to V-point grid:
        if scalar_vars is not None:
            for var in scalar_vars:
                nemo_geo[grid_paths["gridV"]][var] = nemo_geo[f"{grid_paths['gridT']}/{var}"].interp_to(to='V')
        # Transform U-grid variables to V-point grid:
        if u_vars is not None:
            for var in u_vars:
                nemo_geo[grid_paths["gridV"]][var] = nemo_geo[f"{grid_paths['gridU']}/{var}"].interp_to(to='V')

        # Extract zonal section & update dimensions & coordinate variables:
        ds_bdy = nemo_geo[grid_paths["gridV"]].dataset.sel({i_name: slice(i_sec[0], i_sec[1]),
                                                            j_name: j_sec
                                                            })
        ds_bdy = (ds_bdy
                  .rename_vars({f"{dom_prefix}glamv": f"{dom_prefix}glamb",
                                f"{dom_prefix}gphiv": f"{dom_prefix}gphib",
                                f"{dom_prefix}depthv": f"{dom_prefix}depthb",
                                "vmask": "bmask",
                                "vmaskutil": "bmaskutil",
                                "e1v": "e1b",
                                "e2v": "e2b",
                                "e3v": "e3b",
                                })
                  .rename_dims({i_name: "bdy"})
                  )

        if ("e3v_0" in ds_bdy.data_vars) and ("hv_0" in ds_bdy.data_vars):
            ds_bdy = ds_bdy.rename_vars({"e3v_0": "e3b_0",
                                         "hv_0": "hb_0"
                                         })

        # Add (i_bdy, j_bdy) indices of zonal section:
        ds_bdy["i_bdy"] = xr.DataArray(data=np.arange(i_sec[0], i_sec[1]+1), dims=["bdy"])
        ds_bdy["j_bdy"] = xr.DataArray(data=np.repeat(j_sec, ds_bdy["bdy"].size), dims=["bdy"])

        # Apply land-sea masks to all variables:
        for var in ds_bdy.data_vars:
            if ds_bdy[var].dims == ("time_counter", k_name, "bdy"):
                ds_bdy[var] = ds_bdy[var].where(ds_bdy["bmask"])
            elif ds_bdy[var].dims == ("time_counter", "bdy"):
                ds_bdy[var] = ds_bdy[var].where(ds_bdy["bmaskutil"])

        # Drop invalid global attributes from dataset:
        ds_bdy.attrs.pop("iperio", None)
        ds_bdy.attrs.pop("nftype", None)

        return ds_bdy

    def binned_statistic(
        self,
        grid: str,
        vars: list[str],
        values: str,
        bins: list[list | np.ndarray],
        statistic: str,
        keep_dims: list[str] | None = None,
        mask: NEMODataArray | xr.DataArray | None = None,
        method: str | None = "map-reduce",
        engine: str | None = "numbagg",
        reindex: bool | None = False,
        fill_value: Any = None,
        **kwargs,
    ) -> xr.DataArray:
        """
        Calculate binned statistic of a variable defined on a NEMO model grid.

        Land points are masked using the appropriate land-sea mask of `grid`
        prior to binning.

        Parameters
        ----------
        grid : str
            Path to NEMO model grid where variables and values are stored
            (e.g., 'gridT').
        vars : list[str]
            Names of variable(s) to be grouped in discrete bins.
        values : str
            Name of the values with which to calculate binned statistic.
        bins : list[list | np.ndarray]
            Bin edges used to group each of the variables in `vars`. Each element
            must be a 1-dimensional sequence of at least two strictly increasing
            bin edges.
        statistic : str
            Statistic to calculate. One of 'all', 'any', 'count', 'sum', 'nansum',
            'prod', 'nanprod', 'mean', 'nanmean', 'max', 'nanmax', 'min', 'nanmin',
            'var', 'nanvar', 'std', 'nanstd', 'median', 'nanmedian', 'quantile',
            'nanquantile', 'mode', 'nanmode'. 'median', 'quantile' and 'mode' (and
            their nan-variants) are only supported for numpy-backed (in-memory)
            variables. 'quantile' and 'nanquantile' require quantile(s) `q` to be
            passed as a keyword argument; multiple quantiles require engine='flox'
            or None.
        keep_dims : list[str] | None, optional
            Names of dimensions in values to keep as labels in binned statistic.
            Default is None.
        mask : NEMODataArray | xr.DataArray | None, optional
            Boolean mask identifying NEMO model grid points to be included (True)
            or neglected (False) from calculation. A NEMODataArray mask must be
            defined on `grid`. Default is None.
        method : str | None, optional
            Strategy for reduction of dask arrays ('map-reduce', 'blockwise',
            'cohorts' or None to use flox heuristics). Default is 'map-reduce'.
            See flox.xarray.xarray_reduce.
        engine : str | None, optional
            Algorithm used to compute grouped reductions on each block ('flox',
            'numpy', 'numba', 'numbagg' or None to use flox heuristics). Default is
            'numbagg'.
        reindex : bool | None, optional
            Whether to reindex blockwise intermediate results to all bins. Default is
            False, which reduces memory use at the cost of performance.
        fill_value : Any, optional
            Value assigned to empty bins. Default is None, which uses the identity of
            the reduction: 0 for 'count', 'sum' and 'nansum', 1 for 'prod' and
            'nanprod', True for 'all', False for 'any' and NaN otherwise.
        **kwargs
            Additional keyword arguments passed to flox.xarray.xarray_reduce
            (e.g., `q` for 'quantile', `ddof` for 'var' and 'std', `skipna`,
            `min_count`, `dtype`).

        Returns
        -------
        xr.DataArray
            Values of the selected statistic in each bin. Binned dimensions are
            named '{var}_bins' with coordinates given by bin mid-points.

        Examples
        --------
        Compute the mean depth associated with each isopycnal in discrete potential
        density `sigma0` coordinates:

        >>> sigma0_bins = np.arange(22, 29.05, 0.05)

        >>> nemo.binned_statistic(grid="gridT",
        ...                       vars=["sigma0"],
        ...                       values="deptht",
        ...                       keep_dims=["time_counter"],
        ...                       bins=[sigma0_bins],
        ...                       statistic="nanmean",
        ...                       )

        Compute the 10th and 90th percentiles of depth in each potential density
        bin for in-memory variables:

        >>> nemo.binned_statistic(grid="gridT",
        ...                       vars=["sigma0"],
        ...                       values="deptht",
        ...                       bins=[sigma0_bins],
        ...                       statistic="nanquantile",
        ...                       engine="flox",
        ...                       q=[0.1, 0.9],
        ...                       )

        See Also
        --------
        NEMODataArray.masked_statistic
        """
        # -- Validate input -- #
        # Statistic, bins and flox kwargs are validated in compute_binned_statistic().
        grid_keys = list(dict(self.subtree_with_keys).keys())
        if grid not in grid_keys:
            raise KeyError(
                f"grid '{grid}' not found in available NEMODataTree grids {grid_keys}."
            )
        if not isinstance(vars, list) or not all(isinstance(var, str) for var in vars):
            raise TypeError("vars must be a list of variable names (str).")
        if not isinstance(values, str):
            raise TypeError("values must be a variable name (str).")
        if any(var not in self[grid].data_vars for var in vars):
            raise KeyError(f"one or more variables {vars} not found in grid '{grid}'.")
        if values not in self[grid].data_vars:
            raise KeyError(f"values '{values}' not found in grid '{grid}'.")
        if keep_dims is not None:
            if any(dim not in self[grid][values].dims for dim in keep_dims):
                raise KeyError(
                    f"one or more dimensions {keep_dims} not found in values '{values}'."
                )
        if mask is not None:
            if not isinstance(mask, (NEMODataArray, xr.DataArray)):
                raise TypeError("mask must be a NEMODataArray or xr.DataArray.")
            if isinstance(mask, NEMODataArray):
                if mask._grid != grid:
                    raise ValueError(
                        f"mask must be defined on grid '{grid}', not '{mask._grid}'."
                    )
                mask = mask.data
            if mask.dtype != bool:
                raise TypeError("mask dtype must be boolean.")
            if any(dim not in self[grid].dims for dim in mask.dims):
                raise ValueError(
                    f"mask must have dimensions subset from {self[grid].dims}."
                )

        # -- Calculate binned statistics -- #
        values_data = self[f"{grid}/{values}"].masked.data
        var_data = [self[f"{grid}/{var}"].masked.data for var in vars]

        result = compute_binned_statistic(
            vars=var_data,
            values=values_data,
            keep_dims=keep_dims,
            bins=bins,
            statistic=statistic,
            mask=mask,
            method=method,
            engine=engine,
            reindex=reindex,
            fill_value=fill_value,
            **kwargs,
        )

        return result

    def to_domain_cfg(
        self,
        dom: str = ".",
        vco_ref: bool = False,
        ) -> xr.Dataset:
        """
        Create a domain_cfg dataset from the coordinates, grid scale factors
        and land-sea masks contained in a NEMODataTree.

        Parameters
        ----------
        dom : str, optional
            Prefix of NEMO domain in the DataTree (e.g., '1', '2', '3', etc.).
            Default is '.' for the parent domain.

        vco_ref : bool, optional
            If True, add reference vertical scale factors and compute reference water column heights to domain_cfg. Default is False.

        Returns
        -------
        xr.Dataset
            Dataset containing coordinates, grid scale factors and land-sea masks.

        Examples
        --------
        Return domain_cfg dataset from a NEMODataTree including reference vertical scale factors and water column heights:

        >>> nemo.to_domain_cfg(vco_ref=True)
        """
        # -- Validate Input -- #
        if not isinstance(dom, str):
            raise ValueError(
                "dom must be a string specifying the prefix of a NEMO domain (e.g., '.', '1', '2', etc.)."
            )
        if not isinstance(vco_ref, bool):
            raise TypeError("reference vertical coordinates (`vco_ref`) must be a boolean.")

        # -- Get NEMO model grid properties -- #
        dom_prefix, dom_suffix = self._get_properties(dom=dom)
        grid_paths = self._get_grid_paths(dom=dom)

        # -- Create NEMO domain_cfg Dataset -- #
        ds_domcfg = xr.Dataset()

        for grid_suffix in ["t", "u", "v", "w", "f"]:
            # Define list of scale factors, coords & masks:
            var_list = [
                f"e1{grid_suffix}",
                f"e2{grid_suffix}",
                f"{dom_prefix}glam{grid_suffix}",
                f"{dom_prefix}gphi{grid_suffix}",
                f"{grid_suffix}mask",
                f"{grid_suffix}maskutil"
                ]

            if vco_ref:
                # Add reference vertical scale factors and water column heights:
                var_list.extend([f"e3{grid_suffix}_0", f"h{grid_suffix}_0"])

            for var in var_list:
                if var in self[grid_paths[f"grid{grid_suffix.upper()}"]].variables:
                    # Add grid variables to domain_cfg dataset:
                    da = self[grid_paths[f"grid{grid_suffix.upper()}"]][var]
                    ds_domcfg[var] = da.drop_vars(da.coords.keys())
                else:
                    raise ValueError(f"Missing variable {var} in grid{grid_suffix.upper()}")

            if dom != ".":
                # Optionally rename (grand)child domain coordinates:
                ds_domcfg = ds_domcfg.rename(
                    name_dict={
                        f"{dom_prefix}glam{grid_suffix}": f"glam{grid_suffix}",
                        f"{dom_prefix}gphi{grid_suffix}": f"gphi{grid_suffix}",
                    }
                )

        # -- Update dims & coords to NEMO standard domain_cfg names -- #
        ds_domcfg = (
            ds_domcfg
            .rename_dims(dims_dict={f"i{dom_suffix}": "x", f"j{dom_suffix}": "y", f"k{dom_suffix}": "nav_lev"})
            .assign_coords(coords={
            "x": ds_domcfg[f"i{dom_suffix}"].data,
            "y": ds_domcfg[f"j{dom_suffix}"].data,
            "nav_lev": ds_domcfg[f"k{dom_suffix}"].data
            })
            )

        return ds_domcfg
