"""
Unit tests for the AgMERRA baseline loader.
============================================

The AgMERRA 1980-2010 climatological means are bundled with METEOR and
loaded by ``meteor.impacts.ggcm.baseline.load_agmerra_baseline``.

These tests verify:
- Arrays have the expected 0.5-degree global grid shape (360 × 720).
- Temperature values are physically plausible (global land range ≈ −60 … 45 °C).
- Precipitation values are all ≥ 1.0 mm/yr (floor applied to avoid division
  by zero in the precip-ratio calculation of the GGCMI polynomial).
- Both arrays are of dtype float64.
"""

import numpy as np
import pytest
import xarray as xr

from meteor.impacts.ggcm.baseline import (
    GGCM_LAT,
    GGCM_LON,
    load_agmerra_baseline,
    load_crop_area,
    regrid_to_ggcm,
)
from meteor.impacts.ggcm.data_catalog import CROPS


@pytest.fixture(scope="module")
def agmerra():
    """Load baseline once per test module."""
    return load_agmerra_baseline()


#  Testing agmerra array shapes are correct


def test_temperature_shape(agmerra):
    temp_baseline, _ = agmerra
    assert temp_baseline.shape == (
        360,
        720,
    ), "Expected global 0.5-degree grid (360 lat × 720 lon)"


def test_precipitation_shape(agmerra):
    _, precip_baseline = agmerra
    assert precip_baseline.shape == (360, 720)


#  Testing agmerra data types are correct
def test_temperature_dtype(agmerra):
    temp_baseline, _ = agmerra
    assert temp_baseline.dtype == np.float64


def test_precipitation_dtype(agmerra):
    _, precip_baseline = agmerra
    assert precip_baseline.dtype == np.float64


def test_temperature_is_ndarray(agmerra):
    temp_baseline, _ = agmerra
    assert isinstance(temp_baseline, np.ndarray)
    # Must NOT be a masked array – ocean cells were already filled
    assert not isinstance(temp_baseline, np.ma.MaskedArray)


def test_precipitation_is_ndarray(agmerra):
    _, precip_baseline = agmerra
    assert isinstance(precip_baseline, np.ndarray)
    assert not isinstance(precip_baseline, np.ma.MaskedArray)


#  Testing agmerra physical plausibility and spatial variation
def test_temperature_range(agmerra):
    """Global mean temperatures should lie in a plausible range."""
    temp_baseline, _ = agmerra
    assert temp_baseline.min() >= -80.0, "Some cells below −80 °C is implausible"
    assert temp_baseline.max() <= 60.0, "Some cells above 60 °C is implausible"


def test_precipitation_floor(agmerra):
    """All precip_baseline values must be >= 1.0 mm/yr (floor applied in loader)."""
    _, precip_baseline = agmerra
    assert np.all(precip_baseline >= 1.0), (
        "Precipitation floor of 1 mm/yr not applied; "
        "division-by-zero risk in precip-ratio computation"
    )


def test_precipitation_no_negative(agmerra):
    _, precip_baseline = agmerra
    assert np.all(precip_baseline >= 0.0)


def test_temperature_has_spatial_variation(agmerra):
    """Non-constant: pole-to-equator temperature gradient should exist."""
    temp_baseline, _ = agmerra
    assert temp_baseline.std() > 1.0, "Suspiciously uniform temperature grid"


def test_precipitation_has_spatial_variation(agmerra):
    _, precip_baseline = agmerra
    assert precip_baseline.std() > 1.0


#  Testing the regridding to the crop grid
@pytest.mark.parametrize("first_lon", [0.0, -180.0])
@pytest.mark.parametrize("names", [("lat", "lon"), ("latitude", "longitude")])
def test_regrid_covers_every_longitude(first_lon, names):
    lat = np.arange(-88.0, 89.0, 4.0)
    lon = first_lon + np.arange(0.0, 360.0, 5.0)
    field = xr.DataArray(
        lat[:, None] + 10 * np.cos(np.deg2rad(lon)),
        dims=names,
        coords=dict(zip(names, (lat, lon))),
    )

    result = regrid_to_ggcm(field)

    inside = np.abs(GGCM_LAT) <= 88.0
    expected = GGCM_LAT[:, None] + 10 * np.cos(np.deg2rad(GGCM_LON))
    np.testing.assert_allclose(result[inside], expected[inside], atol=0.02)
    assert np.isnan(result[~inside]).all()


def test_regrid_needs_coordinates():
    with pytest.raises(RuntimeError, match="latitude"):
        regrid_to_ggcm(xr.DataArray(np.zeros((2, 2)), dims=["row", "column"]))


#  Testing the harvested area
@pytest.mark.parametrize("crop", CROPS)
def test_crop_area_is_on_the_crop_grid(crop):
    area = load_crop_area(crop)
    assert area.shape == (360, 720)
    assert np.isfinite(area).all() and (area >= 0).all()
    # Tens of millions of hectares worldwide
    assert 5e7 < area.sum() < 2e8


def test_crop_area_is_where_the_crop_is_grown():
    def share(crop, lat, lon):
        area = load_crop_area(crop)
        rows = (GGCM_LAT >= lat[0]) & (GGCM_LAT <= lat[1])
        columns = (GGCM_LON >= lon[0]) & (GGCM_LON <= lon[1])
        return area[np.ix_(rows, columns)].sum() / area.sum()

    assert share("maize", (37, 48), (-105, -80)) > 0.15  # US corn belt
    assert share("rice", (5, 35), (65, 125)) > 0.7  # Monsoon Asia
    assert share("maize", (18, 28), (0, 30)) < 0.001  # Sahara
