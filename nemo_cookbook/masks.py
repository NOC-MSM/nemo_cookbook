"""
masks.py.

Description:
This module includes functions to compute land/sea masks,
polygon masks and masked statistics for NEMO ocean general
circulation model domains.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""

import numpy as np
import xarray as xr
from matplotlib.path import Path
from skimage import measure

from nemo_cookbook.lbc import _apply_lbc_nfd


def _validate_mask_dtype(
        da: xr.DataArray,
        name: str
) -> xr.DataArray:
    """
    Verify a land/ocean mask read from source has an integer or boolean dtype.

    Integer masks are converted lazily to boolean following the NEMO convention
    of 0 = land and 1 = ocean (i.e., all non-zero values are True).

    Parameters
    ----------
    da : xr.DataArray
        Land/ocean mask read from source.
    name : str
        Name of mask variable (used in error messages).

    Returns
    -------
    xr.DataArray
        Boolean land/ocean mask (True = ocean).
    """
    if np.issubdtype(da.dtype, np.integer) or np.issubdtype(da.dtype, np.bool_):
        return da.astype(bool)

    raise TypeError(
        f"'{name}' must have an integer or boolean dtype, found {da.dtype}. "
        "If read from netCDF, xarray may have decoded a _FillValue attribute; "
        "open the domain dataset with xarray.open_dataset(..., mask_and_scale=False) "
        "and use NEMODataTree.from_datasets() instead."
    )


def read_dom_mask(
    ka: xr.DataArray,
    ds_domain: xr.Dataset,
    cd_nat: str,
    mask_opensea: xr.DataArray = None,
) -> xr.DataArray:
    """
    Read 3D land/ocean mask arrays at tracer points (t), velocity points (u, v, w) and vorticity points (f) from domain dataset.

    Expected dimensions are: (nav_lev, y, x) for the 3D mask array and (nav_lev) for the 1D vertical level array. All dimensions are expected to use zero-based indexing.

    Masks must have an integer (0 = land, 1 = ocean) or boolean dtype and are returned as boolean arrays.

    Parameters
    ----------
    ka : xr.DataArray
        1D array of vertical level indexes (zero-based indexing).
    ds_domain : xr.Dataset
        NEMO model domain dataset.
    cd_nat : str
        Nature of array grid-points to read land/sea mask for.
        Options are 'T', 'W', 'U', 'V' or 'F'.
    mask_opensea : xr.DataArray, optional
        All closed seas are masked using mask_opensea (integer or boolean dtype), by default no masking is applied.

    Returns
    -------
    xr.DataArray
        Boolean land/ocean mask (True = ocean) for the specified grid point type.
    """
    if not isinstance(ka, xr.DataArray):
        raise TypeError("ka must be an xarray DataArray")
    if ka.ndim != 1:
        raise ValueError("ka must be a 1D xarray DataArray")
    if not isinstance(ds_domain, xr.Dataset):
        raise TypeError("ds_domain must be an xarray Dataset")
    if cd_nat not in ["T", "U", "V", "W", "F"]:
        raise ValueError("cd_nat must be one of 'T', 'U', 'V', 'W', or 'F'")

    # -- Read mask from domain dataset -- #
    name = f"{cd_nat.lower()}mask"
    try:
        mask = ds_domain[name]
    except KeyError as e:
        raise KeyError(f"missing '{name}' variable in domain dataset") from e
    mask = _validate_mask_dtype(mask, name=name)

    # Update coordinates to use zero-based indexing:
    mask = mask.assign_coords({"nav_lev": ka, "y": mask["y"], "x": mask["x"]})

    if mask_opensea is not None:
        # Apply open-sea mask to mask closed seas:
        mask = mask & _validate_mask_dtype(mask_opensea, name="mask_opensea")

    return mask


def read_dom_maskutil(
    ds_domain: xr.Dataset,
    cd_nat: str,
    mask_opensea: xr.DataArray = None,
) -> xr.DataArray:
    """
    Read 2D surface/unique-point (`*maskutil`) land/ocean mask arrays at tracer points (t), velocity points (u, v, w) and vorticity points (f) from domain dataset.

    Expected dimensions are: (y, x) for 2D arrays. All dimensions are expected to use zero-based indexing.

    Masks must have an integer (0 = land, 1 = ocean) or boolean dtype and are returned as boolean arrays.

    Parameters
    ----------
    ds_domain : xr.Dataset
        NEMO model domain dataset.
    cd_nat : str
        Nature of array grid-points to read land/sea mask for.
        Options are 'T', 'W', 'U', 'V' or 'F'.
    mask_opensea : xr.DataArray, optional
        All closed seas are masked using mask_opensea (integer or boolean dtype), by default no masking is applied.

    Returns
    -------
    xr.DataArray
        Boolean land/ocean mask (True = ocean) for the specified grid point type.
    """
    if not isinstance(ds_domain, xr.Dataset):
        raise TypeError("ds_domain must be an xarray Dataset")
    if cd_nat not in ["T", "U", "V", "W", "F"]:
        raise ValueError("cd_nat must be one of 'T', 'U', 'V', 'W', or 'F'")

    # -- Read mask from domain dataset -- #
    name = f"{cd_nat.lower()}maskutil"
    try:
        mask = ds_domain[name]
    except KeyError as e:
        raise KeyError(f"missing '{name}' variable in domain dataset") from e
    mask = _validate_mask_dtype(mask, name=name)

    # Update coordinates to use zero-based indexing:
    mask = mask.assign_coords({"y": mask["y"], "x": mask["x"]})

    if mask_opensea is not None:
        # Apply open-sea mask to mask closed seas:
        mask = mask & _validate_mask_dtype(mask_opensea, name="mask_opensea")

    return mask


def create_dom_mask(
    ka: xr.DataArray,
    top_level: xr.DataArray,
    bottom_level: xr.DataArray,
    cd_nat: str,
    c_NFtype: str | None = None,
    iperio: bool = False,
    mask_opensea: xr.DataArray = None,
) -> xr.DataArray:
    """
    Compute 3D land/ocean mask arrays at tracer points (t), velocity points (u, v, w) and vorticity points (f).

    Expected dimensions are: (y, x) for 2D arrays and (nav_lev) for
    1D vertical level array. All dimensions are expected to use
    zero-based indexing.

    See p.36 of the NEMO manual (DOI: 10.5281/zenodo.1464186) for details
    on the mask computation.

    Parameters
    ----------
    ka : xr.DataArray
        1D array of vertical level indexes (zero-based indexing).
    top_level : xr.DataArray
        Top wet level in each grid column.
    bottom_level : xr.DataArray
        Bottom wet level in each grid column.
    cd_nat : str
        Nature of array grid-points to compute land/sea mask for.
        Options are 'T', 'W', 'U', 'V' or 'F'.
    c_NFtype : str, optional
        Type of North Fold boundary condition to apply.
        Options are 'T' for T-point pivot or 'F' for F-point pivot, by default
        no North Fold boundary condition is applied.
    iperio : bool, optional
        If True, the domain is zonally periodic, by default False.
    mask_opensea : xr.DataArray, optional
        All closed seas are masked using mask_opensea, by default no masking is
        applied.

    Returns
    -------
    xr.DataArray
        The computed land/ocean mask for the specified grid point type.
    """
    if not isinstance(ka, xr.DataArray):
        raise TypeError("ka must be an xarray DataArray")
    if ka.ndim != 1:
        raise ValueError("ka must be a 1D xarray DataArray")
    if "nav_lev" not in ka.dims:
        raise ValueError("ka must have a 'nav_lev' dimension")
    if not isinstance(top_level, xr.DataArray):
        raise TypeError("top_level must be an xarray DataArray")
    if "x" not in top_level.dims or "y" not in top_level.dims:
        raise ValueError("top_level must have dimensions 'x' and 'y'")
    if not isinstance(bottom_level, xr.DataArray):
        raise TypeError("bottom_level must be an xarray DataArray")
    if "x" not in bottom_level.dims or "y" not in bottom_level.dims:
        raise ValueError("bottom_level must have dimensions 'x' and 'y'")
    if cd_nat not in ["T", "U", "V", "W", "F"]:
        raise ValueError("cd_nat must be one of 'T', 'U', 'V', 'W', or 'F'")
    if c_NFtype not in ["T", "F", None]:
        raise ValueError("c_NFtype must be one of 'T', 'F', or None")
    if not isinstance(iperio, bool):
        raise TypeError("iperio must be a boolean")
    if mask_opensea is not None and not isinstance(mask_opensea, xr.DataArray):
        raise TypeError("mask_opensea must be an xarray DataArray or None")

    # -- Define t_mask from top/bottom_level -- #
    # Use Fortran-based indexing for (nav_lev, x, y) coordinates:
    top_level = top_level.assign_coords(
        {"x": top_level["x"] + 1, "y": top_level["y"] + 1}
    )
    bottom_level = bottom_level.assign_coords(
        {"x": bottom_level["x"] + 1, "y": bottom_level["y"] + 1}
    )

    # Mask closed seas:
    if mask_opensea is not None:
        # Use Fortran-based indexing for (nav_lev, x, y) coordinates:
        mask_opensea = mask_opensea.assign_coords(
            {"x": mask_opensea["x"] + 1, "y": mask_opensea["y"] + 1}
        )
        # Apply open-sea mask to top & bottom levels:
        top_level = top_level.where(mask_opensea)
        bottom_level = bottom_level.where(mask_opensea)

    # Calculate tmask from vertical level indexes:
    ka = (ka + 1).expand_dims({"x": top_level["x"], "y": top_level["y"]})
    ka = ka.assign_coords({"nav_lev": ka["nav_lev"] + 1})

    # 1. Exclude land points:
    mask_1 = ~(ka < top_level)
    # 2. Keep wet cells between top and bottom levels:
    mask_2 = (ka >= top_level) & (bottom_level >= ka)
    # 3. Exclude points below the sea floor:
    mask_3 = ~(bottom_level < ka)

    # Define tmask for interior domain only:
    t_mask = (mask_1 & mask_2 & mask_3).transpose("nav_lev", "y", "x")

    if c_NFtype is not None:
        # Add 1 halo to tmask (north fold & zonal periodicity):
        tmask = _apply_lbc_nfd(
            da=t_mask.rename({"x": "i", "y": "j"}),
            c_NFtype=c_NFtype,
            cd_nat="T",
            psgn=1,
            ihls=1,
        ).rename({"i": "x", "j": "y"})
    else:
        tmask = t_mask

    match cd_nat:
        case "T":
            mask = t_mask

        case "U":
            # NFold Domain:
            if c_NFtype is not None:
                # Calculate umask from tmask w halos (zonal periodicity applied):
                tmask_1 = tmask.isel({"x": slice(None, -1)})
                tmask_2 = tmask.isel({"x": slice(1, None)})
                tmask_2.coords["x"] = tmask_2.coords["x"] - 1

                # Select umask for interior domain only:
                mask = (tmask_1 * tmask_2).isel(x=slice(1, None), y=slice(None, -1))

            else:
                # Zonally Periodic Domain:
                if iperio:
                    tmask[:, :, -1] = tmask[:, :, 1]

                # Calculate umask from tmask w/o halos:
                tmask_1 = tmask.isel({"x": slice(None, -1)})
                tmask_2 = tmask.isel({"x": slice(1, None)})
                tmask_2.coords["x"] = tmask_2.coords["x"] - 1

                mask = (tmask_1 * tmask_2).pad(x=(0, 1), constant_values=0)
                mask["x"] = np.arange(1, mask["x"].size + 1)

        case "V":
            # Calculate vmask from tmask (w | w/o halos & nfd applied):
            tmask_1 = tmask.isel({"y": slice(None, -1)})
            tmask_2 = tmask.isel({"y": slice(1, None)})
            tmask_2.coords["y"] = tmask_2.coords["y"] - 1

            v_mask = (tmask_1 * tmask_2).pad(y=(0, 1), constant_values=0)
            v_mask["y"] = np.arange(1, v_mask["y"].size + 1)

            # NFold Domain:
            if c_NFtype is not None:
                # Select vmask for interior domain only:
                mask = v_mask.isel(x=slice(1, -1), y=slice(None, -1))

            else:
                mask = v_mask

        case "W":
            # Calculate wmask from tmask (w | w/o halos & nfd applied):
            wmask_1 = tmask.isel({"nav_lev": slice(None, -1)})
            wmask_2 = tmask.isel({"nav_lev": slice(1, None)})
            wmask_1.coords["nav_lev"] = wmask_1.coords["nav_lev"] + 1
            w_mask = wmask_1 * wmask_2

            # At k=1 -> sea surface, w_mask(i, j, 1) = tmask(i, j, 1)
            tmask_st = tmask.isel({"nav_lev": 0})
            tmask_st.coords["nav_lev"] = w_mask.coords["nav_lev"].min() - 1
            w_mask = xr.concat([tmask_st, w_mask], dim="nav_lev").transpose(
                "nav_lev", "y", "x"
            )

            # NFold Domain:
            if c_NFtype is not None:
                # Select wmask for interior domain only:
                mask = w_mask.isel(x=slice(1, -1), y=slice(None, -1))

            else:
                mask = w_mask

        case "F":
            # NFold Domain:
            if c_NFtype is not None:
                # Calculate fmask from tmask w halos (north fold & zonal periodicity):
                tmask_x1y1 = tmask.isel({"x": slice(None, -1), "y": slice(None, -1)})

                tmask_x2y1 = tmask.isel({"x": slice(1, None), "y": slice(None, -1)})
                tmask_x2y1.coords["x"] = tmask_x2y1.coords["x"] - 1

                tmask_x1y2 = tmask.isel({"y": slice(1, None), "x": slice(None, -1)})
                tmask_x1y2.coords["y"] = tmask_x1y2.coords["y"] - 1

                tmask_x2y2 = tmask.isel({"x": slice(1, None), "y": slice(1, None)})
                tmask_x2y2.coords["x"] = tmask_x2y2.coords["x"] - 1
                tmask_x2y2.coords["y"] = tmask_x2y2.coords["y"] - 1

                fmask_hls = tmask_x1y1 * tmask_x2y1 * tmask_x1y2 * tmask_x2y2

                # Select fmask for interior domain only:
                mask = fmask_hls.isel(x=slice(1, None))

            else:
                # Zonally Periodic Domain:
                if iperio:
                    tmask[:, :, -1] = tmask[:, :, 1]

                # Calculate fmask from tmask w/o halos:
                tmask_x1y1 = tmask.isel({"x": slice(None, -1), "y": slice(None, -1)})

                tmask_x2y1 = tmask.isel({"x": slice(1, None), "y": slice(None, -1)})
                tmask_x2y1.coords["x"] = tmask_x2y1.coords["x"] - 1

                tmask_x1y2 = tmask.isel({"y": slice(1, None), "x": slice(None, -1)})
                tmask_x1y2.coords["y"] = tmask_x1y2.coords["y"] - 1

                tmask_x2y2 = tmask.isel({"x": slice(1, None), "y": slice(1, None)})
                tmask_x2y2.coords["x"] = tmask_x2y2.coords["x"] - 1
                tmask_x2y2.coords["y"] = tmask_x2y2.coords["y"] - 1

                mask = (tmask_x1y1 * tmask_x2y1 * tmask_x1y2 * tmask_x2y2).pad(
                    x=(0, 1), y=(0, 1), constant_values=0
                )
                mask["x"] = np.arange(1, mask["x"].size + 1)
                mask["y"] = np.arange(1, mask["y"].size + 1)

    # Update coordinates to use zero-based indexing:
    mask = mask.astype(bool).assign_coords(
        {"nav_lev": mask["nav_lev"] - 1, "y": mask["y"] - 1, "x": mask["x"] - 1}
    )

    return mask


def create_polygon_mask(
    lon_grid: xr.DataArray,
    lat_grid: xr.DataArray,
    lon_poly: list | np.ndarray,
    lat_poly: list | np.ndarray,
    dims: tuple[str] = ("j", "i"),
):
    """
    Create a mask of NEMO model grid points contained within a polygon.

    Parameters
    ----------
    lon_grid : xr.DataArray
        Longitudes of NEMO model grid points.
    lat_grid : xr.DataArray
        Latitudes of NEMO model grid points.
    lon_poly : list | np.ndarray
        Longitudes of polygon.
    lat_poly : list | np.ndarray
        Latitudes of polygon.
    dims : tuple[str, str], optional
        Dimensions of the output mask. Default is ("j", "i").

    Returns
    -------
    mask : xr.DataArray
        Boolean mask identifying the model grid cell points which are
        contained (True) within the polygon.
    """
    # -- Validate Inputs -- #
    if not isinstance(lon_grid, xr.DataArray):
        raise TypeError("lon_grid must be an xarray DataArray")
    if not isinstance(lat_grid, xr.DataArray):
        raise TypeError("lat_grid must be an xarray DataArray")
    if not isinstance(lon_poly, (np.ndarray, list)):
        raise TypeError("lon_poly must be a numpy ndarray or list")
    if not isinstance(lat_poly, (np.ndarray, list)):
        raise TypeError("lat_poly must be a numpy ndarray or list")
    if not isinstance(dims, tuple) or len(dims) != 2:
        raise TypeError("dims must be a tuple of length 2")

    # Define model grid arrays:
    mdl_shape = lon_grid.shape
    lon_grid = lon_grid.values
    lat_grid = lat_grid.values

    # Prepare polygon:
    poly_coords = list(zip(lon_poly, lat_poly, strict=True))
    polygon = Path(poly_coords)

    # Define coords of polygon bbox:
    lon_min = np.nanmin(lon_poly)
    lon_max = np.nanmax(lon_poly)
    lat_min = np.nanmin(lat_poly)
    lat_max = np.nanmax(lat_poly)

    # Determine model coords within bbox:
    ind_bbox = np.argwhere(
        (lon_grid >= lon_min)
        & (lon_grid <= lon_max)
        & (lat_grid >= lat_min)
        & (lat_grid <= lat_max)
    )
    i_bbox = ind_bbox[:, 1]
    j_bbox = ind_bbox[:, 0]

    if i_bbox.size > 0:
        # Find model coordinates within bbox & polygon:
        lon_mdl = lon_grid[j_bbox, i_bbox]
        lat_mdl = lat_grid[j_bbox, i_bbox]
        mdl_coords = np.array(list(zip(lon_mdl, lat_mdl, strict=True)))
        mask_points = polygon.contains_points(mdl_coords)

        # Populate mask where model grid cells are within polygon:
        mask = np.zeros(mdl_shape, dtype=bool)
        mask[j_bbox[mask_points], i_bbox[mask_points]] = True
    else:
        mask = np.zeros(mdl_shape, dtype=bool)

    return xr.DataArray(data=mask, dims=dims)


def get_mask_boundary(mask: xr.DataArray) -> list[list[int]]:
    """
    Get the boundary coordinates of a mask.

    Parameters
    ----------
    mask : xr.DataArray
        Boolean mask identifying the model grid cells.

    Returns
    -------
    i_bdy : list[float]
        List of i-indexes along the mask boundary.
    j_bdy : list[float]
        List of j-indexes along the mask boundary.
    flux_type : list[str]
        List of flux types ('U' or 'V') along the mask boundary.
    flux_dir : list[int]
        List of flux directions (+1 or -1) along the mask boundary.
    """
    # -- Extract mask boundary -- #
    mask_data = mask.astype("int").values
    boundary = measure.find_contours(image=mask_data, level=0.5, fully_connected="high")

    # -- Classify boundary grid points -- #
    # Store (i, j) coordinates on NEMO model grid.
    i_bdy, j_bdy, flux_type, flux_dir = [], [], [], []
    if len(boundary) == 1:
        bdy_points = boundary[0]
    else:
        raise RuntimeError(
            "multiple mask boundaries identified. Only single mask boundaries are supported."
        )

    for point in bdy_points:
        jp, ip = point[0], point[1]
        # Classify grid cell face of point - zonal:
        if (jp % 1 == 0) and (ip % 1 != 0):
            flux_type.append("U")
            # Classify flux direction across grid cell face:
            i_w, i_e = int(ip - 0.5), int(ip + 0.5)
            if mask_data[int(jp), i_w] == 1:
                i_bdy.append(i_w + 1.5)
                j_bdy.append(jp + 1)
                flux_dir.append(1)
            elif mask_data[int(jp), i_e] == 1:
                i_bdy.append(i_w + 1.5)
                j_bdy.append(jp + 1)
                flux_dir.append(-1)
            else:
                raise RuntimeError(
                    "cannot determine flux direction across grid cell face"
                )

        # Classify grid cell face of point - meridional:
        elif (jp % 1 != 0) and (ip % 1 == 0):
            flux_type.append("V")
            # Classify flux direction across meridional grid cell face:
            j_s, j_n = int(jp - 0.5), int(jp + 0.5)
            if mask_data[int(j_s), int(ip)] == 1:
                i_bdy.append(ip + 1)
                j_bdy.append(j_s + 1.5)
                flux_dir.append(1)

            elif mask_data[int(j_n), int(ip)] == 1:
                i_bdy.append(ip + 1)
                j_bdy.append(j_s + 1.5)
                flux_dir.append(-1)
            else:
                raise RuntimeError(
                    "cannot determine flux direction across grid cell face"
                )
        else:
            raise RuntimeError("boundary coordinate is not on a grid cell face")

    return i_bdy, j_bdy, flux_type, flux_dir
