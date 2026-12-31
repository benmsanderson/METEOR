"""
Load the AgMERRA 1980-2010 climatological baseline bundled with METEOR.

The two netCDF files bundled in meteor/impacts/ggcm/data/ are the
pre-processed AgMERRA averages required by the GGCMI Phase 2 emulator
(Franke et al., 2020) as the historical reference climate baseline.
They define the valid input ranges for temperature and precipitation and
set the reference point for the anomaly inputs to the polynomial.
"""

import importlib.resources

import numpy as np
import xarray as xr

from ...geo_data_utils import get_lat_name, get_lon_name

# Years averaged in the bundled AgMERRA climatology (inclusive)
BASELINE_YEARS = (1980, 2010)

# GGCMI 0.5-degree grid
GGCM_LAT = np.arange(89.75, -90.0, -0.5)  # 360 values
GGCM_LON = np.arange(-179.75, 180.0, 0.5)  # 720 values


def load_agmerra_baseline():
    """Load the bundled AgMERRA 1980-2010 climatological means.

    Returns
    -------
    temp_baseline : np.ndarray, shape (360, 720)
        Annual mean temperature in degrees Celsius.
        Row 0 = 89.75 N, row 359 = -89.75 S, step 0.5 deg.
        Column 0 = -179.75 W, column 719 = 179.75 E, step 0.5 deg.
    precip_baseline : np.ndarray, shape (360, 720)
        Annual mean precipitation in mm/yr, floor-clipped at 1 mm/yr
        to avoid division-by-zero in the precipitation ratio computation.
    """
    data_pkg = importlib.resources.files("meteor.impacts.ggcm.data")

    # decode_times=False: the bundled files have a malformed CF time unit
    # ("1980 01-01-01 12:00:00") that newer cftime/xarray refuse to parse.
    # We only use the data variables, not the time coordinate.
    with importlib.resources.as_file(
        data_pkg / "agmerra-tavg-avg-1980-2010-05deg-adjlon.nc4"
    ) as path:
        with xr.open_dataset(path, decode_times=False) as ds:
            # Ocean cells arrive as NaN once xarray applies the fill mask
            temp_baseline = np.nan_to_num(
                ds["tavg"].isel(time=0).values.astype(np.float64), nan=0.0
            )

    with importlib.resources.as_file(
        data_pkg / "agmerra-prate-avg-1980-2010-05deg-adjlon.nc4"
    ) as path:
        with xr.open_dataset(path, decode_times=False) as ds:
            precip_mmday = np.nan_to_num(
                ds["prate"].isel(time=0).values.astype(np.float64), nan=1.0 / 365.25
            )
    precip_baseline = precip_mmday * 365.25

    # Floor precipitation to avoid division by zero in the precip ratio
    precip_baseline[precip_baseline < 1] = 1.0

    return temp_baseline, precip_baseline


def load_crop_area(crop):
    """Load the bundled rainfed harvested area of a crop (MIRCA2000, around 2000).

    Rainfed, because the emulator's yields are. MIRCA2000 has one wheat class;
    the file splits it into winter and spring wheat with GGCMI's own rule (see
    the file's attributes).

    Parameters
    ----------
    crop : str
        Crop name as in the GGCMI catalog, e.g. ``'maize'``.

    Returns
    -------
    np.ndarray, shape (360, 720)
        Harvested area in hectares, on the same grid as the AgMERRA baseline.
    """
    path = importlib.resources.files("meteor.impacts.ggcm.data") / (
        "mirca2000-rainfed-harvested-area-05deg.nc4"
    )
    with importlib.resources.as_file(path) as file, xr.open_dataset(file) as ds:
        return ds[crop].values.astype(np.float64)


def annual_precip_mm(anomaly, control):
    """Annual precipitation in mm/yr from an anomaly and the control mean.

    Both are fluxes in kg m-2 s-1. Has the same 1 mm/yr floor as the AgMERRA
    baseline, so that ratios stay finite.
    """
    return np.maximum((anomaly + control) * 86400.0 * 365.25, 1.0)


def regrid_to_ggcm(field):
    """Interpolate a (lat, lon) field bilinearly to the GGCMI 0.5-degree grid.

    Longitudes may run 0..360 or -180..180. Cells poleward of the source grid
    are NaN.

    Parameters
    ----------
    field : xr.DataArray
        Field with 1-D ``lat``/``lon`` (or ``latitude``/``longitude``) coordinates.

    Returns
    -------
    np.ndarray, shape (360, 720)
    """
    lat, lon = get_lat_name(field), get_lon_name(field)

    field = field.assign_coords({lon: (field[lon] + 180.0) % 360.0 - 180.0}).sortby(lon)
    # Repeat the end columns so that cells next to the date line have neighbours
    west = field.isel({lon: [-1]})
    east = field.isel({lon: [0]})
    field = xr.concat(
        [
            west.assign_coords({lon: west[lon] - 360.0}),
            field,
            east.assign_coords({lon: east[lon] + 360.0}),
        ],
        dim=lon,
    )
    return (
        field.interp({lat: GGCM_LAT, lon: GGCM_LON}, method="linear")
        .transpose(lat, lon)
        .values
    )
