"""
test_stats.py

Description:
This module includes unit tests for the statistics functions in stats.py.

Binned statistics are verified using an idealised case where the binned variable
`x = k + 0.5` depends only on the vertical level k. Using unit-width bin edges
[0, 1, ..., NK + 1], each bin b < NK then contains exactly the grid points of level
k = b, so the expected binned statistic is the same statistic reduced over (j, i)
at each level. The final bin is always empty.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""

import numpy as np
import pytest
import xarray as xr

from nemo_cookbook.stats import compute_binned_statistic

# -- Idealised grid dimensions & bins -- #
NT, NK, NJ, NI = 2, 3, 4, 5
BINS = np.arange(0.0, NK + 2.0)  # NK + 1 bins: final bin is empty.
BIN_MIDS = BINS[:-1] + 0.5

# Relative tolerance for comparing grouped reductions (flox / numbagg) against
# xarray reductions of <= NJ * NI float64 values: differences arise only from
# summation order, so are O(1e-15).
RTOL = 1e-10


def _make_inputs(lazy: bool = False) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Create idealised values and binned variable `x = k + 0.5`.

    Parameters
    ----------
    lazy : bool, optional
        If True, return dask-backed DataArrays chunked along time_counter and k.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        Values (random normal) and binned variable x.
    """
    rng = np.random.default_rng(42)
    dims = ("time_counter", "k", "j", "i")
    shape = (NT, NK, NJ, NI)
    values = xr.DataArray(
        rng.normal(size=shape),
        dims=dims,
        coords={"time_counter": np.arange(NT)},
        name="values",
    )
    x = xr.DataArray(
        np.broadcast_to((np.arange(NK) + 0.5)[None, :, None, None], shape).copy(),
        dims=dims,
        name="x",
    )
    if lazy:
        values = values.chunk({"time_counter": 1, "k": 2})
        x = x.chunk({"time_counter": 1, "k": 2})
    return values, x


def _expected(values: xr.DataArray, reducer: str, **kwargs) -> np.ndarray:
    """Reduce values over (j, i) at each level: (time_counter, k)."""
    return getattr(values, reducer)(dim=("j", "i"), **kwargs).compute().values


class TestComputeBinnedStatistic:
    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "statistic, reducer",
        [
            ("count", "count"),
            ("sum", "sum"),
            ("nansum", "sum"),
            ("prod", "prod"),
            ("mean", "mean"),
            ("nanmean", "mean"),
            ("max", "max"),
            ("min", "min"),
            ("var", "var"),
            ("nanstd", "std"),
        ],
    )
    def test_statistic_matches_level_reduction(self, lazy, statistic, reducer):
        values, x = _make_inputs(lazy=lazy)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic=statistic,
            mask=None,
        ).transpose("time_counter", "x_bins")

        assert result.dims == ("time_counter", "x_bins")
        np.testing.assert_allclose(result["x_bins"].values, BIN_MIDS, rtol=0, atol=0)
        np.testing.assert_allclose(
            result.isel(x_bins=slice(0, NK)).values,
            _expected(values, reducer),
            rtol=RTOL,
        )

    @pytest.mark.parametrize(
        "statistic, reducer",
        [("median", "median"), ("nanmedian", "median")],
    )
    def test_in_memory_statistic_matches_level_reduction(self, statistic, reducer):
        values, x = _make_inputs(lazy=False)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic=statistic,
            mask=None,
        ).transpose("time_counter", "x_bins")
        np.testing.assert_allclose(
            result.isel(x_bins=slice(0, NK)).values,
            _expected(values, reducer),
            rtol=RTOL,
        )

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "statistic, expected_fill",
        [
            ("count", 0),
            ("sum", 0.0),
            ("nansum", 0.0),
            ("prod", 1.0),
            ("nanprod", 1.0),
            ("all", True),
            ("any", False),
            ("mean", np.nan),
            ("nanmax", np.nan),
            ("var", np.nan),
        ],
    )
    def test_empty_bin_default_fill_value(self, lazy, statistic, expected_fill):
        values, x = _make_inputs(lazy=lazy)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic=statistic,
            mask=None,
        )
        empty = result.isel(x_bins=-1).compute().values
        # Fill values are exact constants (not computed), so compare exactly:
        np.testing.assert_array_equal(empty, np.full(NT, expected_fill))

    def test_empty_bin_custom_fill_value(self):
        values, x = _make_inputs(lazy=True)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="count",
            mask=None,
            fill_value=-1,
        )
        np.testing.assert_array_equal(result.isel(x_bins=-1).values, np.full(NT, -1))

    def test_keep_dims_none(self):
        values, x = _make_inputs(lazy=True)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=None,
            bins=[BINS],
            statistic="count",
            mask=None,
        )
        assert result.dims == ("x_bins",)
        np.testing.assert_array_equal(result.values, [NT * NJ * NI] * NK + [0])

    def test_mask(self):
        values, x = _make_inputs(lazy=True)
        # Exclude the first row (j = 0) of every level:
        mask = xr.DataArray(
            np.broadcast_to((np.arange(NJ) > 0)[:, None], (NJ, NI)).copy(),
            dims=("j", "i"),
        )
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanmean",
            mask=mask,
        ).transpose("time_counter", "x_bins")
        np.testing.assert_allclose(
            result.isel(x_bins=slice(0, NK)).values,
            _expected(values.isel(j=slice(1, None)), "mean"),
            rtol=RTOL,
        )

    def test_missing_values(self):
        values, x = _make_inputs(lazy=False)
        values[0, 0, 0, 0] = np.nan
        count = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="count",
            mask=None,
        ).transpose("time_counter", "x_bins")
        nanmean = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanmean",
            mask=None,
        ).transpose("time_counter", "x_bins")
        assert count.isel(time_counter=0, x_bins=0).item() == NJ * NI - 1
        np.testing.assert_allclose(
            nanmean.isel(x_bins=slice(0, NK)).values,
            _expected(values, "mean", skipna=True),
            rtol=RTOL,
        )

    def test_multiple_vars(self):
        values, x = _make_inputs(lazy=True)
        y = xr.DataArray(
            np.broadcast_to(
                (np.arange(NJ) + 0.5)[None, None, :, None], (NT, NK, NJ, NI)
            ).copy(),
            dims=("time_counter", "k", "j", "i"),
            name="y",
        )
        y_bins = np.arange(0.0, NJ + 1.0)
        result = compute_binned_statistic(
            vars=[x, y],
            values=values,
            keep_dims=None,
            bins=[BINS, y_bins],
            statistic="count",
            mask=None,
        ).transpose("x_bins", "y_bins")
        expected = np.zeros((NK + 1, NJ), dtype=int)
        expected[:NK, :] = NT * NI
        np.testing.assert_array_equal(result.values, expected)
        np.testing.assert_allclose(
            result["y_bins"].values, y_bins[:-1] + 0.5, rtol=0, atol=0
        )

    def test_quantile(self):
        values, x = _make_inputs(lazy=False)
        median = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanmedian",
            mask=None,
        )
        q50 = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanquantile",
            mask=None,
            q=0.5,
        )
        np.testing.assert_allclose(q50.values, median.values, rtol=RTOL)

        q_range = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanquantile",
            mask=None,
            engine="flox",
            q=[0.1, 0.9],
        ).transpose("quantile", "time_counter", "x_bins")
        assert q_range.sizes["quantile"] == 2
        expected = values.quantile([0.1, 0.9], dim=("j", "i")).values
        np.testing.assert_allclose(
            q_range.isel(x_bins=slice(0, NK)).values, expected, rtol=RTOL
        )

    def test_finalize_kwargs(self):
        values, x = _make_inputs(lazy=True)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanvar",
            mask=None,
            ddof=1,
        ).transpose("time_counter", "x_bins")
        np.testing.assert_allclose(
            result.isel(x_bins=slice(0, NK)).values,
            _expected(values, "var", ddof=1),
            rtol=RTOL,
        )

    @pytest.mark.parametrize(
        "flox_kwargs",
        [
            {"engine": "numpy"},
            {"engine": "flox"},
            {"method": None, "engine": None, "reindex": None},
            {"reindex": True},
        ],
    )
    def test_flox_options(self, flox_kwargs):
        values, x = _make_inputs(lazy=True)
        result = compute_binned_statistic(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanmean",
            mask=None,
            **flox_kwargs,
        ).transpose("time_counter", "x_bins")
        np.testing.assert_allclose(
            result.isel(x_bins=slice(0, NK)).values,
            _expected(values, "mean"),
            rtol=RTOL,
        )


class TestComputeBinnedStatisticErrors:
    def _call(self, lazy: bool = False, **overrides):
        values, x = _make_inputs(lazy=lazy)
        kwargs = dict(
            vars=[x],
            values=values,
            keep_dims=["time_counter"],
            bins=[BINS],
            statistic="nanmean",
            mask=None,
        )
        kwargs.update(overrides)
        return compute_binned_statistic(**kwargs)

    def test_unsupported_statistic(self):
        with pytest.raises(ValueError, match="is not supported. Supported"):
            self._call(statistic="foo")

    @pytest.mark.parametrize("statistic", ["argmax", "nanargmin", "first", "nanlast"])
    def test_removed_statistic(self, statistic):
        with pytest.raises(ValueError, match="depends on the order"):
            self._call(statistic=statistic)

    def test_statistic_not_string(self):
        with pytest.raises(TypeError, match="statistic must be a string"):
            self._call(statistic=np.mean)

    def test_vars_type(self):
        with pytest.raises(TypeError, match="vars must be a list"):
            self._call(vars=_make_inputs()[1])

    def test_values_type(self):
        with pytest.raises(TypeError, match="values must be"):
            self._call(values=np.zeros(3))

    def test_keep_dims_type(self):
        with pytest.raises(TypeError, match="keep_dims must be"):
            self._call(keep_dims="time_counter")

    def test_bins_type(self):
        with pytest.raises(TypeError, match="bins must be"):
            self._call(bins=BINS)

    def test_mask_type(self):
        with pytest.raises(TypeError, match="mask must be"):
            self._call(mask=np.ones((NJ, NI), dtype=bool))

    def test_bins_vars_length_mismatch(self):
        with pytest.raises(ValueError, match="must match number of vars"):
            self._call(bins=[BINS, BINS])

    @pytest.mark.parametrize(
        "bins, match",
        [
            ([np.array([1.0])], "at least two bin edges"),
            ([np.ones((2, 2))], "1-dimensional"),
            ([np.array([3.0, 2.0, 1.0])], "strictly increasing"),
            ([np.array([0.0, 1.0, 1.0, 2.0])], "strictly increasing"),
            ([np.array([0.0, np.nan, 2.0])], "strictly increasing"),
        ],
    )
    def test_invalid_bin_edges(self, bins, match):
        with pytest.raises(ValueError, match=match):
            self._call(bins=bins)

    @pytest.mark.parametrize("statistic", ["quantile", "nanquantile"])
    def test_quantile_requires_q(self, statistic):
        with pytest.raises(TypeError, match="requires quantile"):
            self._call(statistic=statistic)

    @pytest.mark.parametrize("engine", ["numbagg", "numpy"])
    def test_multiple_quantiles_require_flox_engine(self, engine):
        with pytest.raises(ValueError, match="multiple quantiles"):
            self._call(statistic="nanquantile", q=[0.1, 0.9], engine=engine)

    def test_q_with_other_statistic(self):
        with pytest.raises(TypeError, match="`q` is only valid"):
            self._call(statistic="nanmean", q=0.5)

    @pytest.mark.parametrize("key", ["func", "expected_groups", "isbin", "dim"])
    def test_reserved_kwargs(self, key):
        with pytest.raises(TypeError, match="cannot be specified"):
            self._call(**{key: None})

    @pytest.mark.parametrize(
        "statistic, extra",
        [("nanmedian", {}), ("nanmode", {}), ("nanquantile", {"q": 0.5})],
    )
    def test_in_memory_only_statistic_with_dask(self, statistic, extra):
        with pytest.raises(NotImplementedError, match="numpy-backed"):
            self._call(lazy=True, statistic=statistic, **extra)

    def test_in_memory_only_statistic_with_dask_mask(self):
        mask = xr.DataArray(np.ones((NJ, NI), dtype=bool), dims=("j", "i")).chunk()
        with pytest.raises(NotImplementedError, match="numpy-backed"):
            self._call(statistic="nanmedian", mask=mask)
