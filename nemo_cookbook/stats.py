"""
stats.py

Description:
This module includes functions to compute statistics from
NEMO ocean general circulation model grids.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""

from typing import Any

import numpy as np
import xarray as xr
from flox.xarray import xarray_reduce

# Aggregations supported by compute_binned_statistic():
SUPPORTED_STATISTICS = (
    "all",
    "any",
    "count",
    "sum",
    "nansum",
    "prod",
    "nanprod",
    "mean",
    "nanmean",
    "max",
    "nanmax",
    "min",
    "nanmin",
    "var",
    "nanvar",
    "std",
    "nanstd",
    "median",
    "nanmedian",
    "quantile",
    "nanquantile",
    "mode",
    "nanmode",
)

# Order-dependent flox aggregations which are not meaningful for binned statistics,
# since the members of each bin are reordered and flattened during grouping:
_REMOVED_STATISTICS = (
    "argmax",
    "nanargmax",
    "argmin",
    "nanargmin",
    "first",
    "nanfirst",
    "last",
    "nanlast",
)

# Aggregations which flox only supports for numpy-backed (in-memory) inputs when
# grouping by multi-dimensional variables:
_IN_MEMORY_ONLY_STATISTICS = (
    "median",
    "nanmedian",
    "quantile",
    "nanquantile",
    "mode",
    "nanmode",
)

# Default values of empty bins: the identity element of each reduction, matching
# flox's own empty-group values (all other statistics use NaN). These must be set
# explicitly since flox requires a fill_value when reindex=False.
_EMPTY_BIN_FILL_VALUES = {
    "count": 0,
    "sum": 0,
    "nansum": 0,
    "prod": 1,
    "nanprod": 1,
    "all": True,
    "any": False,
}

# Keyword arguments of flox.xarray.xarray_reduce set by compute_binned_statistic():
_RESERVED_KWARGS = ("func", "expected_groups", "isbin", "dim")


def compute_binned_statistic(
    vars: list[xr.DataArray],
    values: xr.DataArray,
    keep_dims: list[str] | None,
    bins: list[list | np.ndarray],
    statistic: str,
    mask: xr.DataArray | None,
    method: str | None = "map-reduce",
    engine: str | None = "numbagg",
    reindex: bool | None = False,
    fill_value: Any = None,
    **kwargs,
) -> xr.DataArray:
    """
    Compute multi-dimensional binned statistic of a variable.

    Parameters
    ----------
    vars : list[xr.DataArray]
        Variable(s) to be grouped in discrete bins.
    values : xr.DataArray
        Values with which to compute binned statistic.
    keep_dims : list[str] | None
        Name of dimensions in `values` to keep as labels in binned statistic.
    bins : list[list | np.ndarray]
        Bin edges used to group each of the variables in `vars`. Each element
        must be a 1-dimensional sequence of at least two strictly increasing
        bin edges.
    statistic : str
        Statistic to compute. Must be one of `SUPPORTED_STATISTICS`: 'all', 'any',
        'count', 'sum', 'nansum', 'prod', 'nanprod', 'mean', 'nanmean', 'max',
        'nanmax', 'min', 'nanmin', 'var', 'nanvar', 'std', 'nanstd', 'median',
        'nanmedian', 'quantile', 'nanquantile', 'mode', 'nanmode'.
        'median', 'quantile' and 'mode' (and their nan-variants) are only supported
        for numpy-backed (in-memory) inputs. 'quantile' and 'nanquantile' require
        quantile(s) `q` to be passed as a keyword argument; multiple quantiles
        require engine='flox' or None.
    mask : xr.DataArray | None
        Boolean mask identifying data to be included (True) or neglected (False)
        from computation.
    method : str | None, optional
        Strategy for reduction of dask arrays ('map-reduce', 'blockwise', 'cohorts'
        or None to use flox heuristics). Default is 'map-reduce'. See
        flox.xarray.xarray_reduce.
    engine : str | None, optional
        Algorithm used to compute grouped reductions on each block ('flox', 'numpy',
        'numba', 'numbagg' or None to use flox heuristics). Default is 'numbagg'.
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
        Values of the selected statistic in each bin. Binned dimensions are named
        '{var.name}_bins' with coordinates given by bin mid-points.

    Raises
    ------
    TypeError
        If inputs are of an invalid type, 'quantile' or 'nanquantile' are requested
        without `q`, `q` is passed with another statistic, or `kwargs` include
        arguments set internally ('func', 'expected_groups', 'isbin', 'dim').
    ValueError
        If `statistic` is not supported, `bins` are invalid or do not match the
        number of `vars`, or multiple quantiles are requested with an engine other
        than 'flox' or None.
    NotImplementedError
        If 'median', 'quantile' or 'mode' (or their nan-variants) are requested for
        dask-backed inputs.
    """
    # -- Validate input -- #
    if not isinstance(vars, list) or not all(
        isinstance(var, xr.DataArray) for var in vars
    ):
        raise TypeError("vars must be a list of xarray.DataArray objects.")
    if not isinstance(values, xr.DataArray):
        raise TypeError("values must be an xarray.DataArray object.")
    if keep_dims is not None:
        if not isinstance(keep_dims, list) or not all(
            isinstance(dim, str) for dim in keep_dims
        ):
            raise TypeError("keep_dims must be a list of strings or None.")
    if not isinstance(bins, list) or not all(
        isinstance(bin_edges, (list, np.ndarray)) for bin_edges in bins
    ):
        raise TypeError("bins must be a list of lists or ndarrays.")
    if mask is not None and not isinstance(mask, xr.DataArray):
        raise TypeError("mask must be an xarray.DataArray object or None.")
    if not isinstance(statistic, str):
        raise TypeError("statistic must be a string.")

    if statistic in _REMOVED_STATISTICS:
        raise ValueError(
            f"statistic '{statistic}' is not supported since it depends on the order "
            "of values within each bin, which is not preserved during binning. "
            f"Supported statistics are {SUPPORTED_STATISTICS}."
        )
    if statistic not in SUPPORTED_STATISTICS:
        raise ValueError(
            f"statistic '{statistic}' is not supported. "
            f"Supported statistics are {SUPPORTED_STATISTICS}."
        )

    if len(bins) != len(vars):
        raise ValueError(
            f"number of bins ({len(bins)}) must match number of vars ({len(vars)})."
        )
    for var, bin_edges in zip(vars, bins, strict=True):
        edges = np.asarray(bin_edges)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError(
                f"bins for variable '{var.name}' must be a 1-dimensional sequence "
                "of at least two bin edges."
            )
        if not np.all(np.diff(edges) > 0):
            raise ValueError(
                f"bins for variable '{var.name}' must be strictly increasing."
            )

    if statistic in ("quantile", "nanquantile") and "q" not in kwargs:
        raise TypeError(
            f"statistic '{statistic}' requires quantile(s) `q` to be specified "
            "(e.g., q=0.5 or q=[0.1, 0.9])."
        )
    if "q" in kwargs and statistic not in ("quantile", "nanquantile"):
        raise TypeError(
            f"`q` is only valid for 'quantile' or 'nanquantile', not '{statistic}'."
        )
    if "q" in kwargs and np.ndim(kwargs["q"]) > 0 and engine not in ("flox", None):
        raise ValueError(
            f"multiple quantiles are only supported with engine='flox' or None, "
            f"not engine='{engine}'."
        )
    reserved = [key for key in _RESERVED_KWARGS if key in kwargs]
    if reserved:
        raise TypeError(
            f"keyword argument(s) {reserved} are set by compute_binned_statistic() "
            "and cannot be specified."
        )

    is_lazy = (
        values.chunks is not None
        or any(var.chunks is not None for var in vars)
        or (mask is not None and mask.chunks is not None)
    )
    if is_lazy and statistic in _IN_MEMORY_ONLY_STATISTICS:
        raise NotImplementedError(
            f"statistic '{statistic}' is only supported for numpy-backed (in-memory) "
            "inputs, since flox cannot compute this statistic when grouping by "
            "multi-dimensional dask arrays. Consider loading a subset of the data "
            "into memory (e.g., .isel(time_counter=0).load()) before computing."
        )

    # -- Prepare data -- #
    if keep_dims is None:
        keep_dims = []
    if fill_value is None:
        fill_value = _EMPTY_BIN_FILL_VALUES.get(statistic, np.nan)

    values_data = values.where(mask) if mask is not None else values
    var_data = [var.where(mask) if mask is not None else var for var in vars]
    keep_vars_data = [values_data[dim] for dim in keep_dims]
    expected_groups = [None for _ in keep_dims]
    expected_groups.extend(bin_edges for bin_edges in bins)

    isbin = [False for _ in keep_dims]
    isbin.extend(True for _ in bins)

    # -- Calculate binned statistic -- #
    da = xarray_reduce(
        *[values_data, *keep_vars_data, *var_data],
        func=statistic,
        expected_groups=tuple(expected_groups),
        isbin=tuple(isbin),
        method=method,
        engine=engine,
        reindex=reindex,
        fill_value=fill_value,
        **kwargs,
    )

    # -- Update binned dimension coords -- #
    # Transform coords from pd.IntervalIndex to interval mid-points:
    coord_dict = {
        f"{var.name}_bins": np.array(
            [interval.mid for interval in da[f"{var.name}_bins"].values]
        )
        for var in vars
    }
    result = da.assign_coords(coord_dict)

    return result
