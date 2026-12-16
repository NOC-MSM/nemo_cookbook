"""
test_masks.py

Description:
This module includes unit tests for reading NEMO land-sea masks
from domain datasets using small synthetic domains.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
import re

import numpy as np
import pytest
import xarray as xr

from nemo_cookbook.masks import read_dom_mask, read_dom_maskutil

# Define synthetic 3-D (nav_lev, y, x) land-sea mask (0 = land, 1 = ocean):
MASK_3D = np.array([
    [[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 0]],
    [[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    ]
)

# Define synthetic 2-D (y, x) open-sea mask (0 = closed sea, 1 = open sea):
MASK_OPENSEA = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]])

# Define synthetic vertical coordinate array for nav_lev dimension:
KA = xr.DataArray(np.arange(MASK_3D.shape[0]), dims="nav_lev")


def _domain(dtype) -> xr.Dataset:
    """
    Create a synthetic domain dataset with masks of the given dtype.
    """
    return xr.Dataset(
        data_vars={
            "tmask": (("nav_lev", "y", "x"), MASK_3D.astype(dtype)),
            "tmaskutil": (("y", "x"), MASK_3D[0, :, :].astype(dtype)),
            "mask_opensea": (("y", "x"), MASK_OPENSEA.astype(np.int32)),
        }
    )


class TestReadDomMask():
    @pytest.mark.parametrize("dtype", [np.int8, np.int32, bool])
    def test_read_dom_mask_dtype(self, dtype):
        # -- Verify integer & boolean masks are returned as boolean -- #
        mask = read_dom_mask(ka=KA, ds_domain=_domain(dtype), cd_nat="T")
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask.values, MASK_3D.astype(bool))

    @pytest.mark.parametrize("dtype", [np.int8, np.int32, bool])
    def test_read_dom_maskutil_dtype(self, dtype):
        # -- Verify integer & boolean masks are returned as boolean -- #
        mask = read_dom_maskutil(ds_domain=_domain(dtype), cd_nat="T")
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask.values, MASK_3D[0].astype(bool))

    def test_read_dom_mask_float_error(self):
        # -- Verify TypeError is raised for floating point masks -- #
        with pytest.raises(TypeError, match=re.escape("'tmask' must have an integer or boolean dtype, found float32")):
            read_dom_mask(ka=KA, ds_domain=_domain(np.float32), cd_nat="T")

    def test_read_dom_maskutil_float_error(self):
        # -- Verify TypeError is raised for floating point masks -- #
        with pytest.raises(TypeError, match=re.escape("'tmaskutil' must have an integer or boolean dtype, found float32")):
            read_dom_maskutil(ds_domain=_domain(np.float32), cd_nat="T")

    def test_read_dom_mask_opensea_float_error(self):
        # -- Verify TypeError is raised for floating point mask_opensea -- #
        ds_domain = _domain(np.int8)
        with pytest.raises(TypeError, match=re.escape("'mask_opensea' must have an integer or boolean dtype, found float64")):
            read_dom_mask(ka=KA, ds_domain=ds_domain, cd_nat="T", mask_opensea=ds_domain["mask_opensea"].astype(float))

    def test_read_dom_mask_missing(self):
        # -- Verify KeyError is raised for missing mask variables -- #
        with pytest.raises(KeyError, match=re.escape("missing 'umask' variable in domain dataset")):
            read_dom_mask(ka=KA, ds_domain=_domain(np.int8), cd_nat="U")
        with pytest.raises(KeyError, match=re.escape("missing 'umaskutil' variable in domain dataset")):
            read_dom_maskutil(ds_domain=_domain(np.int8), cd_nat="U")

    def test_read_dom_mask_opensea(self):
        # -- Verify closed seas are masked (False) and masks remain boolean -- #
        ds_domain = _domain(np.int8)
        expected_3d = MASK_3D.astype(bool) & MASK_OPENSEA.astype(bool)

        mask = read_dom_mask(ka=KA, ds_domain=ds_domain, cd_nat="T", mask_opensea=ds_domain["mask_opensea"])
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask.values, expected_3d)

        maskutil = read_dom_maskutil(ds_domain=ds_domain, cd_nat="T", mask_opensea=ds_domain["mask_opensea"])
        assert maskutil.dtype == bool
        np.testing.assert_array_equal(maskutil.values, expected_3d[0])
