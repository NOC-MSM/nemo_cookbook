"""
conftest.py

Description:
Defines NEMO Cookbook configuration and fixtures.

Author:
Ollie Tooth (oliver.tooth@noc.ac.uk)
"""
import numpy as np
import pytest
import xarray as xr

from nemo_cookbook import NEMODataTree
from nemo_cookbook.examples import get_filepaths


@pytest.fixture
def example_global_nemodatatree() -> NEMODataTree:
    """
    Fixture to create an example, idealised global NEMODataTree.
    The global model domain is zonally periodic (i.e., iperio = True).

    Returns
    -------
    NEMODataTree
        Example global NEMODataTree with idealised grid and variable data.
    """
    # -- Define grid dimensions -- #
    nt, nk, nj, ni = 3, 5, 10, 10

    # -- Define geographical coordinates -- #
    glam = np.tile(np.linspace(-180, 180, 2*ni), (nj, 1))
    gphi = np.tile(np.linspace(-90, 90, 2*nj), (ni, 1)).T

    # -- Define time coordinates -- #
    time_data = np.arange(np.datetime64('2000-01'), np.datetime64('2000-04'))

    # -- Vertical grid scale factors -- #
    # Time-dependent for QCO case:
    e3_data = 50 * np.ones((nt, nk, nj, ni))
    e3_dims = ("time_counter", "k", "j", "i")

    # -- Create Example NEMODataTree -- #
    nemo = NEMODataTree()

    # Add NEMODataTree attributes:
    nftype = "T"
    iperio = True
    nemo.attrs = {"nftype": nftype, "iperio": iperio}

    # T-points:
    ds_gridT = xr.Dataset(data_vars={
        'e1t': (("j", "i"), np.ones((nj, ni))),
        'e2t': (("j", "i"), np.ones((nj, ni))),
        'e3t': (e3_dims, e3_data),
        'tmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'tmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridT"] = (ds_gridT
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphit=(("j", "i"), gphi[::2, :]),
                                    glamt=(("j", "i"), glam[:, ::2]),
                                    deptht=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as T-points:
    nemo["gridT"]["tmask"][:, [0, -1], :] = False
    nemo["gridT"]["tmask"][:, 1, 4:6] = False
    # Add tmaskutil:
    nemo["gridT"]["tmaskutil"] = nemo["gridT"]["tmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridT"].dataset = nemo["gridT"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # U-points:
    ds_gridU = xr.Dataset(data_vars={
        'e1u': (("j", "i"), np.ones((nj, ni))),
        'e2u': (("j", "i"), np.ones((nj, ni))),
        'e3u': (e3_dims, e3_data),
        'umaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'umask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridU"] = (ds_gridU
                     .assign_coords(i=np.arange(1, ni + 1) + 0.5,
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphiu=(("j", "i"), gphi[::2, :]),
                                    glamu=(("j", "i"), glam[:, 1::2]),
                                    depthu=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as U-points:
    nemo["gridU"]["umask"][:, [0, -1], :] = False
    nemo["gridU"]["umask"][:, 1, 3:6] = False
    # Add umaskutil:
    nemo["gridU"]["umaskutil"] = nemo["gridU"]["umask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridU"].dataset = nemo["gridU"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # V-points:
    ds_gridV = xr.Dataset(data_vars={
        'e1v': (("j", "i"), np.ones((nj, ni))),
        'e2v': (("j", "i"), np.ones((nj, ni))),
        'e3v': (e3_dims, e3_data),
        'vmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'vmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridV"] = (ds_gridV
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1) + 0.5,
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphiv=(("j", "i"), gphi[1::2, :]),
                                    glamv=(("j", "i"), glam[:, ::2]),
                                    depthv=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as V-points:
    nemo["gridV"]["vmask"][:, 0, :] = False
    nemo["gridV"]["vmask"][:, -2:, :] = False
    nemo["gridV"]["vmask"][:, 1, 4:6] = False
    # Add vmaskutil:
    nemo["gridV"]["vmaskutil"] = nemo["gridV"]["vmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridV"].dataset = nemo["gridV"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # W-points:
    ds_gridW = xr.Dataset(data_vars={
        'e1w': (("j", "i"), np.ones((nj, ni))),
        'e2w': (("j", "i"), np.ones((nj, ni))),
        'e3w': (e3_dims, e3_data),
        'wmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'wmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridW"] = (ds_gridW
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1) - 0.5,
                                    time_counter=time_data,
                                    gphiw=(("j", "i"), gphi[::2, :]),
                                    glamw=(("j", "i"), glam[:, ::2]),
                                    depthw=(("k"), np.arange(0, 250, 50))
                                    )
                    )
    # Define land-sea mask as W-points:
    nemo["gridW"]["wmask"][:, [0, -1], :] = False
    nemo["gridW"]["wmask"][:, 1, 4:6] = False
    # Add wmaskutil:
    nemo["gridW"]["wmaskutil"] = nemo["gridW"]["wmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridW"].dataset = nemo["gridW"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # F-points:
    ds_gridF = xr.Dataset(data_vars={
        'e1f': (("j", "i"), np.ones((nj, ni))),
        'e2f': (("j", "i"), np.ones((nj, ni))),
        'e3f': (e3_dims, e3_data),
        'fmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'fmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridF"] = (ds_gridF
                     .assign_coords(i=np.arange(1, ni + 1) + 0.5,
                                    j=np.arange(1, nj + 1) + 0.5,
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphif=(("j", "i"), gphi[1::2, :]),
                                    glamf=(("j", "i"), glam[:, 1::2]),
                                    depthf=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as F-points:
    nemo["gridF"]["fmask"][:, 0, :] = False
    nemo["gridF"]["fmask"][:, -2:, :] = False
    nemo["gridF"]["fmask"][:, 1, 3:6] = False
    # Add fmaskutil:
    nemo["gridF"]["fmaskutil"] = nemo["gridF"]["fmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridF"].dataset = nemo["gridF"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # -- Add Example Scalar Variable -- #
    # Add conservative temperature (10 degC) field to T-grid:
    nemo['gridT']['thetao_con'] = xr.DataArray(data=10 * np.ones((nt, nk, nj, ni)),
                                               dims=('time_counter', 'k', 'j', 'i'),
                                               coords={'time_counter': time_data,
                                                       'k': nemo['gridT']['k'],
                                                       'j': nemo['gridT']['j'],
                                                       'i': nemo['gridT']['i']
                                                       }
                                                    )
    # Apply tmask to thetao_con:
    nemo['gridT']['thetao_con'] = nemo['gridT']['thetao_con'].where(nemo['gridT']['tmask'])

    # Add sea surface temperature (10 degC + 1 degC gradient along i-dimension) field to T-grid:
    tos_con_arr = np.arange(10) + 10
    nemo['gridT']['tos_con'] = xr.DataArray(data=tos_con_arr[None, None, :] * np.ones((nt, nj, ni)),
                                               dims=('time_counter', 'j', 'i'),
                                               coords={'time_counter': time_data,
                                                       'j': nemo['gridT']['j'],
                                                       'i': nemo['gridT']['i']
                                                       }
                                                    )
    # Apply tmaskutil to tos_con:
    nemo['gridT']['tos_con'] = nemo['gridT']['tos_con'].where(nemo['gridT']['tmaskutil'])

    # -- Add Example Vector Variables -- #
    # Add zonal velocity (2 m/s) field to U-grid:
    nemo['gridU']['uo'] = xr.DataArray(data=2 * np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridU']['k'],
                                               'j': nemo['gridU']['j'],
                                               'i': nemo['gridU']['i']
                                               }
                                            )
    # Apply umask to vo:
    nemo['gridU']['uo'] = nemo['gridU']['uo'].where(nemo['gridU']['umask'])

    # Add meridional velocity (2 m/s) field to V-grid:
    nemo['gridV']['vo'] = xr.DataArray(data=2 * np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridV']['k'],
                                               'j': nemo['gridV']['j'],
                                               'i': nemo['gridV']['i']
                                               }
                                            )
    # Apply vmask to vo:
    nemo['gridV']['vo'] = nemo['gridV']['vo'].where(nemo['gridV']['vmask'])

    # Add scalar vorticity (1 s^-1) field to F-grid:
    nemo['gridF']['fo'] = xr.DataArray(data=np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridF']['k'],
                                               'j': nemo['gridF']['j'],
                                               'i': nemo['gridF']['i']
                                               }
                                            )
    # Apply fmask to fo:
    nemo['gridF']['fo'] = nemo['gridF']['fo'].where(nemo['gridF']['fmask'])

    # Add vertical velocity (1 m/s) field to W-grid:
    nemo['gridW']['wo'] = xr.DataArray(data=np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridW']['k'],
                                               'j': nemo['gridW']['j'],
                                               'i': nemo['gridW']['i']
                                               }
                                            )
    # Apply wmask to wo:
    nemo['gridW']['wo'] = nemo['gridW']['wo'].where(nemo['gridW']['wmask'])

    # Add name attribute to the NEMODataTree:
    nemo.name = "Example Global NEMO Model"

    return nemo


@pytest.fixture
def example_nested_nemodatatree(example_global_nemodatatree) -> NEMODataTree:
    """
    Fixture to create an example, idealised AGRIF nested NEMODataTree.

    The parent domain (dom='.') is `example_global_nemodatatree`. A single child
    domain (dom='1') is defined by (imin=4, imax=7, jmin=4, jmax=7) with refinement
    factors rx = ry = 2, giving a 6 x 6 child grid without ghost points. Since the
    zonally periodic parent domain includes one ghost cell along its southern
    boundary, the child domain covers parent T-cells i = 4-6, j = 5-7. The child
    domain is not zonally periodic (iperio=False).

    Returns
    -------
    NEMODataTree
        Example nested NEMODataTree with idealised parent and child domains.
    """
    nemo = example_global_nemodatatree.copy()

    # -- Define child nest properties (NEMO 1-based parent indices) -- #
    rx, ry = 2, 2
    imin, imax, jmin, jmax = 4, 7, 4, 7
    nest_attrs = {"nftype": None, "iperio": False, "rx": rx, "ry": ry,
                  "imin": imin, "imax": imax, "jmin": jmin, "jmax": jmax}

    # Parent ghost cells included in (i, j) labels along western & southern
    # boundaries (zonally periodic root domain, see processing._add_parent_indices):
    gi, gj = 0, 1

    # -- Define child grid dimensions -- #
    nt, nk = nemo["gridT"].sizes["time_counter"], nemo["gridT"].sizes["k"]
    ni1, nj1 = (imax - imin) * rx, (jmax - jmin) * ry
    time_data = nemo["gridT"]["time_counter"].values

    # Parent geographical coordinates are linear in parent (i, j) index with
    # spacing of half a grid cell given by (see example_global_nemodatatree):
    dlam = 360 / (2 * nemo["gridT"].sizes["i"] - 1)
    dphi = 180 / (2 * nemo["gridT"].sizes["j"] - 1)

    # -- Add child grids -- #
    # (i, j, k) offsets of NEMO grid points relative to T-points:
    offsets = {"T": (0, 0, 0), "U": (0.5, 0, 0), "V": (0, 0.5, 0),
               "W": (0, 0, -0.5), "F": (0.5, 0.5, 0)}
    for g, (di, dj, dk) in offsets.items():
        gl = g.lower()
        i1 = np.arange(1, ni1 + 1) + di
        j1 = np.arange(1, nj1 + 1) + dj
        k1 = np.arange(1, nk + 1) + dk

        # Fractional parent indices of child grid points
        # (child covers parent cells imin + gi, ..., imax - 1 + gi, etc.):
        xp = imin + gi - 0.5 + (i1 - 0.5) / rx
        yp = jmin + gj - 0.5 + (j1 - 0.5) / ry
        glam = np.tile(-180 + 2 * (xp - 1) * dlam, (nj1, 1))
        gphi = np.tile(-90 + 2 * (yp - 1) * dphi, (ni1, 1)).T

        # Parent indices of child grid points (see processing._add_parent_indices):
        i_i1 = np.repeat(np.arange(imin, imax) + gi + di, rx)
        j_j1 = np.repeat(np.arange(jmin, jmax) + gj + dj, ry)

        ds = xr.Dataset(
            data_vars={
                # Parent e1 = e2 = 1 m, refined by rx, ry:
                f"e1{gl}": (("j1", "i1"), np.full((nj1, ni1), 1 / rx)),
                f"e2{gl}": (("j1", "i1"), np.full((nj1, ni1), 1 / ry)),
                f"e3{gl}": (("time_counter", "k1", "j1", "i1"),
                            np.full((nt, nk, nj1, ni1), 50.0)),
                f"{gl}maskutil": (("j1", "i1"), np.ones((nj1, ni1), dtype=bool)),
                f"{gl}mask": (("k1", "j1", "i1"), np.ones((nk, nj1, ni1), dtype=bool)),
            },
            coords={
                "time_counter": time_data,
                "k1": k1,
                "j1": j1,
                "i1": i1,
                f"1_glam{gl}": (("j1", "i1"), glam),
                f"1_gphi{gl}": (("j1", "i1"), gphi),
                f"1_depth{gl}": ("k1", nemo[f"grid{g}"][f"depth{gl}"].values),
                "i_i1": ("i1", i_i1),
                "j_j1": ("j1", j_j1),
            },
            attrs=nest_attrs,
        )
        nemo[f"grid{g}/1_grid{g}"] = ds

    # -- Add Example Variables -- #
    dims = ("time_counter", "k1", "j1", "i1")
    for g, var, value in [("T", "thetao_con", 10.0), ("U", "uo", 2.0),
                          ("V", "vo", 2.0), ("W", "wo", 1.0), ("F", "fo", 1.0)]:
        node = f"grid{g}/1_grid{g}"
        da = xr.DataArray(data=value * np.ones((nt, nk, nj1, ni1)), dims=dims)
        nemo[node][var] = da.where(nemo[node][f"{g.lower()}mask"])

    # Sea surface temperature: parent gradient (10 degC + 1 degC per parent
    # i-index) evaluated at child T-points:
    xp_t = imin + gi - 0.5 + (nemo["gridT/1_gridT"]["i1"].values - 0.5) / rx
    tos_con = xr.DataArray(data=np.ones((nt, nj1, 1)) * (10 + (xp_t - 1)),
                           dims=("time_counter", "j1", "i1"))
    nemo["gridT/1_gridT"]["tos_con"] = tos_con.where(nemo["gridT/1_gridT"]["tmaskutil"])

    # Add name attribute to the NEMODataTree:
    nemo.name = "Example AGRIF NEMO Model"

    return nemo

@pytest.fixture
def example_regional_nemodatatree() -> NEMODataTree:
    """
    Fixture to create an example, idealised regional NEMODataTree.
    The regional model domain is not zonally periodic (i.e., iperio=False).

    Returns
    -------
    NEMODataTree
        Example regional NEMODataTree with idealised grid and variable data.
    """
    # -- Define grid dimensions -- #
    nt, nk, nj, ni = 3, 5, 10, 10

    # -- Define geographical coordinates -- #
    glam = np.tile(np.linspace(25, 80, 2*ni), (nj, 1))
    gphi = np.tile(np.linspace(-60, 0, 2*nj), (ni, 1)).T

    # -- Define time coordinates -- #
    time_data = np.arange(np.datetime64('2000-01'), np.datetime64('2000-04'))

    # -- Vertical grid scale factors -- #
    # Time-dependent for QCO case:
    e3_data = 50 * np.ones((nt, nk, nj, ni))
    e3_dims = ("time_counter", "k", "j", "i")

    # -- Create Example NEMODataTree -- #
    nemo = NEMODataTree()

    # Add NEMODataTree Attributes:
    nftype = None
    iperio = False
    nemo.attrs = {"nftype": nftype, "iperio": iperio}

    # T-points:
    ds_gridT = xr.Dataset(data_vars={
        'e1t': (("j", "i"), np.ones((nj, ni))),
        'e2t': (("j", "i"), np.ones((nj, ni))),
        'e3t': (e3_dims, e3_data),
        'tmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'tmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridT"] = (ds_gridT
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphit=(("j", "i"), gphi[::2, :]),
                                    glamt=(("j", "i"), glam[:, ::2]),
                                    deptht=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as T-points:
    nemo["gridT"]["tmask"][:, [0, -1], :] = False
    nemo["gridT"]["tmask"][:, :, [0, -1]] = False
    nemo["gridT"]["tmask"][:, 1, 4:6] = False
    # Add tmaskutil:
    nemo["gridT"]["tmaskutil"] = nemo["gridT"]["tmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridT"].dataset = nemo["gridT"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # U-points:
    ds_gridU = xr.Dataset(data_vars={
        'e1u': (("j", "i"), np.ones((nj, ni))),
        'e2u': (("j", "i"), np.ones((nj, ni))),
        'e3u': (e3_dims, e3_data),
        'umaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'umask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridU"] = (ds_gridU
                     .assign_coords(i=np.arange(1, ni + 1) + 0.5,
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphiu=(("j", "i"), gphi[::2, :]),
                                    glamu=(("j", "i"), glam[:, 1::2]),
                                    depthu=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as U-points:
    # NOTE: U/F masks follow NEMO dom_msk: umask(i) = tmask(i) * tmask(i+1).
    nemo["gridU"]["umask"][:, [0, -1], :] = False
    nemo["gridU"]["umask"][:, :, [0, -2, -1]] = False
    nemo["gridU"]["umask"][:, 1, 3:6] = False
    # Add umaskutil:
    nemo["gridU"]["umaskutil"] = nemo["gridU"]["umask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridU"].dataset = nemo["gridU"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # V-points:
    ds_gridV = xr.Dataset(data_vars={
        'e1v': (("j", "i"), np.ones((nj, ni))),
        'e2v': (("j", "i"), np.ones((nj, ni))),
        'e3v': (e3_dims, e3_data),
        'vmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'vmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridV"] = (ds_gridV
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1) + 0.5,
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphiv=(("j", "i"), gphi[1::2, :]),
                                    glamv=(("j", "i"), glam[:, ::2]),
                                    depthv=(("k"), np.arange(25, 250, 50))
                                    )
                    )
    # Define land-sea mask as V-points:
    nemo["gridV"]["vmask"][:, 0, :] = False
    nemo["gridV"]["vmask"][:, -2:, :] = False
    nemo["gridV"]["vmask"][:, :, [0, -1]] = False
    nemo["gridV"]["vmask"][:, 1, 4:6] = False
    # Add vmaskutil:
    nemo["gridV"]["vmaskutil"] = nemo["gridV"]["vmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridV"].dataset = nemo["gridV"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # W-points:
    ds_gridW = xr.Dataset(data_vars={
        'e1w': (("j", "i"), np.ones((nj, ni))),
        'e2w': (("j", "i"), np.ones((nj, ni))),
        'e3w': (e3_dims, e3_data),
        'wmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'wmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridW"] = (ds_gridW
                     .assign_coords(i=np.arange(1, ni + 1),
                                    j=np.arange(1, nj + 1),
                                    k=np.arange(1, nk + 1) - 0.5,
                                    time_counter=time_data,
                                    gphiw=(("j", "i"), gphi[::2, :]),
                                    glamw=(("j", "i"), glam[:, ::2]),
                                    depthw=(("k"), np.arange(0, 250, 50))
                                    )
                    )
    # Define land-sea mask as W-points:
    nemo["gridW"]["wmask"][:, [0, -1], :] = False
    nemo["gridW"]["wmask"][:, :, [0, -1]] = False
    nemo["gridW"]["wmask"][:, 1, 4:6] = False
    # Add wmaskutil:
    nemo["gridW"]["wmaskutil"] = nemo["gridW"]["wmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridW"].dataset = nemo["gridW"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # F-points:
    ds_gridF = xr.Dataset(data_vars={
        'e1f': (("j", "i"), np.ones((nj, ni))),
        'e2f': (("j", "i"), np.ones((nj, ni))),
        'e3f': (e3_dims, e3_data),
        'depthf': (("k"), np.linspace(0, 500, nk)),
        'fmaskutil': (("j", "i"), np.ones((nj, ni)).astype(bool)),
        'fmask': (("k", "j", "i"), np.ones((nk, nj, ni)).astype(bool)),
    })
    nemo["gridF"] = (ds_gridF
                     .assign_coords(i=np.arange(1, ni + 1) + 0.5,
                                    j=np.arange(1, nj + 1) + 0.5,
                                    k=np.arange(1, nk + 1),
                                    time_counter=time_data,
                                    gphif=(("j", "i"), gphi[1::2, :]),
                                    glamf=(("j", "i"), glam[:, 1::2]),
                                    depthf=(("k"), np.arange(0, 250, 50))
                                    )
                    )
    # Define land-sea mask as F-points:
    nemo["gridF"]["fmask"][:, 0, :] = False
    nemo["gridF"]["fmask"][:, -2:, :] = False
    nemo["gridF"]["fmask"][:, :, [0, -2, -1]] = False
    nemo["gridF"]["fmask"][:, 1, 3:6] = False
    # Add fmaskutil:
    nemo["gridF"]["fmaskutil"] = nemo["gridF"]["fmask"].isel(k=0).copy()
    # Add NEMO grid attributes:
    nemo["gridF"].dataset = nemo["gridF"].dataset.assign_attrs(nftype=nftype, iperio=iperio)

    # -- Add Example Scalar Variable -- #
    # Add conservative temperature (10 degC) field to T-grid:
    nemo['gridT']['thetao_con'] = xr.DataArray(data=10 * np.ones((nt, nk, nj, ni)),
                                               dims=('time_counter', 'k', 'j', 'i'),
                                               coords={'time_counter': time_data,
                                                       'k': nemo['gridT']['k'],
                                                       'j': nemo['gridT']['j'],
                                                       'i': nemo['gridT']['i']
                                                       }
                                                    )
    # Apply tmask to thetao_con:
    nemo['gridT']['thetao_con'] = nemo['gridT']['thetao_con'].where(nemo['gridT']['tmask'])

    # Add sea surface temperature (10 degC + 1 degC gradient along i-dimension) field to T-grid:
    tos_con_arr = np.arange(10) + 10
    nemo['gridT']['tos_con'] = xr.DataArray(data=tos_con_arr[None, None, :] * np.ones((nt, nj, ni)),
                                               dims=('time_counter', 'j', 'i'),
                                               coords={'time_counter': time_data,
                                                       'j': nemo['gridT']['j'],
                                                       'i': nemo['gridT']['i']
                                                       }
                                                    )
    # Apply tmaskutil to tos_con:
    nemo['gridT']['tos_con'] = nemo['gridT']['tos_con'].where(nemo['gridT']['tmaskutil'])

    # -- Add Example Vector Variables -- #
    # Add zonal velocity (2 m/s) field to U-grid:
    nemo['gridU']['uo'] = xr.DataArray(data=2 * np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridU']['k'],
                                               'j': nemo['gridU']['j'],
                                               'i': nemo['gridU']['i']
                                               }
                                            )
    # Apply umask to vo:
    nemo['gridU']['uo'] = nemo['gridU']['uo'].where(nemo['gridU']['umask'])

    # Add meridional velocity (2 m/s) field to V-grid:
    nemo['gridV']['vo'] = xr.DataArray(data=2 * np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridV']['k'],
                                               'j': nemo['gridV']['j'],
                                               'i': nemo['gridV']['i']
                                               }
                                            )
    # Apply vmask to vo:
    nemo['gridV']['vo'] = nemo['gridV']['vo'].where(nemo['gridV']['vmask'])

    # Add scalar vorticity (1 s^-1) field to F-grid:
    nemo['gridF']['fo'] = xr.DataArray(data=np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridF']['k'],
                                               'j': nemo['gridF']['j'],
                                               'i': nemo['gridF']['i']
                                               }
                                            )
    # Apply fmask to fo:
    nemo['gridF']['fo'] = nemo['gridF']['fo'].where(nemo['gridF']['fmask'])

    # Add vertical velocity (1 m/s) field to W-grid:
    nemo['gridW']['wo'] = xr.DataArray(data=np.ones((nt, nk, nj, ni)),
                                       dims=('time_counter', 'k', 'j', 'i'),
                                       coords={'time_counter': time_data,
                                               'k': nemo['gridW']['k'],
                                               'j': nemo['gridW']['j'],
                                               'i': nemo['gridW']['i']
                                               }
                                            )
    # Apply wmask to wo:
    nemo['gridW']['wo'] = nemo['gridW']['wo'].where(nemo['gridW']['wmask'])

    # Add name attribute to the NEMODataTree:
    nemo.name = "Example Regional NEMO Model"

    return nemo

@pytest.fixture
def example_ORCA2_nemodatatree() -> NEMODataTree:
    """
    Fixture factory to create an example ORCA2 global NEMODataTree using AGRIF_DEMO configuration.
    The global model domain is zonally periodic (i.e., iperio = True).

    Returns
    -------
    NEMODataTree
        Example ORCA2 global NEMODataTree.
    """
    def _make_nemodatatree(
        linssh: bool = False,
        vco: str = "1d",
        vco_ref: bool = False,
        keep_dom_vars: list[str] | None = None,
        ) -> NEMODataTree:
        """
        Fixture to create an example ORCA2 global NEMODataTree using AGRIF_DEMO
        configuration. The global model domain is zonally periodic (i.e., iperio = True).

        Parameters
        ----------
        linssh: bool = False
            Linear free-surface approximation. If True, vertical coordinates are time-independent and given by (e3t_0, e3u_0, e3v_0, e3w_0) in domain_cfg.
            If False, vertical coordinates are time-dependent and must be specified in NEMO model grid datasets. Default is False.
        vco : str = "1d"
            Vertical reference variables. Options are '1d' to use 1-dimensional vertical reference coordinates or '3d' to use 3-dimensional
            vertical reference coordinates (deptht, depthu, depthv, depthw, depthf). Default is '1d'.        
        vco_ref: bool = False
            If True, add reference vertical scale factors and compute reference water column heights from domain files. Default is False.
        keep_dom_vars: list[str] | None = None
            List of domain_cfg variables defined on T-points to include in NEMODataTree. Default is None, meaning no additional domain_cfg variables are retained.

        Returns
        -------
        NEMODataTree
            Example ORCA2 global NEMODataTree.
        """
        # -- Create example NEMODataTree for AGRIF_DEMO configuration -- #
        # Get dict of example filepaths:
        filepaths = get_filepaths("AGRIF_DEMO")
        # Define paths dict for NEMODataTree:
        paths = {"parent": {
                    "domain": filepaths["domain_cfg.nc"],
                    "gridT": filepaths["ORCA2_5d_00010101_00010110_grid_T.nc"],
                    "gridU": filepaths["ORCA2_5d_00010101_00010110_grid_U.nc"],
                    "gridV": filepaths["ORCA2_5d_00010101_00010110_grid_V.nc"],
                    "gridW": filepaths["ORCA2_5d_00010101_00010110_grid_W.nc"],
                    "icemod": filepaths["ORCA2_5d_00010101_00010110_icemod.nc"]
                }}
        # Create NEMODataTree from paths dict:
        nemo = NEMODataTree.from_paths(paths, name="Example ORCA2",
                                       iperio=True,
                                       nftype="T",
                                       linssh=linssh,
                                       vco=vco,
                                       vco_ref=vco_ref,
                                       keep_dom_vars=keep_dom_vars
                                       )

        return nemo

    return _make_nemodatatree

@pytest.fixture
def example_ORCA2_AGRIF_nemodatatree() -> NEMODataTree:
    """
    Fixture factory to create an example nested ORCA2 global NEMODataTree.

    Returns
    -------
    NEMODataTree
        Example nested ORCA2 global NEMODataTree.
    """
    def _make_nemodatatree(nbghost_child: int | None = 4) -> NEMODataTree:
        """
        Fixture to create an example nested ORCA2 global NEMODataTree including vertical grid scale factor and water column
        references using AGRIF_DEMO configuration. The global model domain is zonally periodic (i.e., iperio = True).
        One child and one grandchild domain are included in the NEMODataTree.

        Returns
        -------
        NEMODataTree
            Example nested ORCA2 global NEMODataTree including vertical grid scale factor and water column references.
        """
        # -- Create example vco_ref NEMODataTree from AGRIF_DEMO configuration -- #
        # Get dict of example filepaths:
        filepaths = get_filepaths("AGRIF_DEMO")
        # Define paths dict for NEMODataTree:
        paths = {"parent": {
            "domain": filepaths["domain_cfg.nc"],
            "gridT": filepaths["ORCA2_5d_00010101_00010110_grid_T.nc"],
            "gridU": filepaths["ORCA2_5d_00010101_00010110_grid_U.nc"],
            "gridV": filepaths["ORCA2_5d_00010101_00010110_grid_V.nc"],
            "gridW": filepaths["ORCA2_5d_00010101_00010110_grid_W.nc"],
            "icemod": filepaths["ORCA2_5d_00010101_00010110_icemod.nc"]
            },
            "child": {
            "1":{
            "domain": filepaths["2_domain_cfg.nc"],
            "gridT": filepaths["2_Nordic_5d_00010101_00010110_grid_T.nc"],
            "gridU": filepaths["2_Nordic_5d_00010101_00010110_grid_U.nc"],
            "gridV": filepaths["2_Nordic_5d_00010101_00010110_grid_V.nc"],
            "gridW": filepaths["2_Nordic_5d_00010101_00010110_grid_W.nc"],
            "icemod": filepaths["2_Nordic_5d_00010101_00010110_icemod.nc"]
            }},
            "grandchild": {
            "2":{
            "domain": filepaths["3_domain_cfg.nc"],
            "gridT": filepaths["3_Nordic_5d_00010101_00010110_grid_T.nc"],
            "gridU": filepaths["3_Nordic_5d_00010101_00010110_grid_U.nc"],
            "gridV": filepaths["3_Nordic_5d_00010101_00010110_grid_V.nc"],
            "gridW": filepaths["3_Nordic_5d_00010101_00010110_grid_W.nc"],
            "icemod": filepaths["3_Nordic_5d_00010101_00010110_icemod.nc"]
            }},
            }

        # Define nests dict for NEMODataTree:
        nests = {
            "1": {
            "parent": "/",
            "rx": 4,
            "ry": 4,
            "imin": 121,
            "imax": 146,
            "jmin": 113,
            "jmax": 133,
            "iperio": False
            },
            "2": {
            "parent": "1",
            "rx": 3,
            "ry": 3,
            "imin": 20,
            "imax": 60,
            "jmin": 27,
            "jmax": 60,
            "iperio": False
            }
            }

        # Create NEMODataTree from paths dict:
        nemo = NEMODataTree.from_paths(paths=paths,
                                       nests=nests,
                                       iperio=True,
                                       nftype="T",
                                       nbghost_child=nbghost_child
                                       )

        return nemo

    return _make_nemodatatree

@pytest.fixture
def example_AMM12_nemodatatree() -> NEMODataTree:
    """
    Fixture to create an example AMM12 regional NEMODataTree using AMM12 configuration.
    The regional model domain is not zonally periodic (i.e., iperio = False).

    Returns
    -------
    NEMODataTree
        Example AMM12 regional NEMODataTree.
    """
    # -- Create example NEMODataTree for AMM12 configuration -- #
    # Get dict of example filepaths:
    filepaths = get_filepaths("AMM12")
    # Define paths dict for NEMODataTree:
    paths = {"parent": {
                "domain": filepaths["domain_cfg.nc"],
                "gridT": filepaths["AMM12_1d_20120102_20120110_grid_T.nc"],
                "gridU": filepaths["AMM12_1d_20120102_20120110_grid_U.nc"],
                "gridV": filepaths["AMM12_1d_20120102_20120110_grid_V.nc"],
            }}
    # Create NEMODataTree from paths dict:
    nemo = NEMODataTree.from_paths(paths, name="Example AMM12", iperio=False)

    return nemo
