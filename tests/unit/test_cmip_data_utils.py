"""Tests for backend-independent CMIP data preparation helpers."""

import numpy as np
import pandas as pd
import xarray as xr

from meteor.cmip_data_utils import (
    initialise_dataframe_and_models,
    monthly_dataarray_from_dataset,
    stitch_experiment_dataarrays,
)


def _undecoded_time(start_year, months):
    return xr.DataArray(
        np.arange(months, dtype=float) * 30 + 15,
        dims=["time"],
        attrs={
            "units": f"days since {start_year}-01-01",
            "calendar": "360_day",
        },
    )


def test_monthly_dataarray_normalises_spatial_dims_and_time():
    dataset = xr.Dataset(
        {"tas": (("time", "latitude", "longitude"), np.ones((24, 2, 3)))},
        coords={
            "time": _undecoded_time(1850, 24),
            "latitude": [-45.0, 45.0],
            "longitude": [0.0, 120.0, 240.0],
        },
    )

    result = monthly_dataarray_from_dataset(dataset, "tas")

    assert result.dims == ("ens", "month", "lat", "lon")
    assert result.sizes["month"] == 24
    assert result.attrs["start_year"] == 1850
    assert np.array_equal(result["month"], np.arange(24))


def test_monthly_dataarray_reports_missing_field():
    dataset = xr.Dataset(
        {"pr": ("time", np.ones(12))},
        coords={"time": _undecoded_time(1850, 12)},
    )

    try:
        monthly_dataarray_from_dataset(dataset, "tas")
    except KeyError as exc:
        assert "requested field 'tas'" in str(exc)
    else:
        raise AssertionError("missing field should raise KeyError")


def test_stitch_experiment_dataarrays_applies_monthly_overlap():
    first = xr.DataArray(
        np.arange(36),
        dims=["month"],
        coords={"month": np.arange(36)},
        attrs={"start_year": 1850},
    )
    second = xr.DataArray(
        np.arange(24) + 100,
        dims=["month"],
        coords={"month": np.arange(24)},
    )

    result = stitch_experiment_dataarrays(
        ["historical", "scen7-h"],
        [first, second],
        overlap={"scen7-h": 1},
        monthly=True,
    )

    assert result.sizes["month"] == 48
    assert np.array_equal(result["month"], np.arange(48))
    assert result.attrs["start_year"] == 1850
    np.testing.assert_array_equal(result.values[:24], np.arange(24))
    np.testing.assert_array_equal(result.values[24:], np.arange(24) + 100)


def test_stitch_experiment_dataarrays_preserves_full_back_behavior():
    first = xr.DataArray(
        np.ones(10),
        dims=["year"],
        coords={"year": np.arange(10)},
    )
    second = xr.DataArray(
        np.full(3, 2.0),
        dims=["year"],
        coords={"year": np.arange(3)},
    )

    result = stitch_experiment_dataarrays(
        ["historical", "scen7-h"],
        [first, second],
        overlap={"scen7-h": "Full-back"},
    )

    assert result.sizes["year"] == 10
    np.testing.assert_array_equal(result.values[:7], np.ones(7))
    np.testing.assert_array_equal(result.values[7:], np.full(3, 2.0))


def test_complete_member_selection_supports_an_esm_historical_preference():
    rows = []
    for experiment in ("esm-piControl", "esm-hist", "esm-scen7-h"):
        for member in ("r2i1p1f1", "r1i1p1f1"):
            rows.append(
                {
                    "source_id": "ESM",
                    "experiment_id": experiment,
                    "member_id": member,
                }
            )
    catalog = pd.DataFrame(rows)
    dataframes = [
        [catalog.loc[catalog.experiment_id == experiment].copy()]
        for experiment in ("esm-piControl", "esm-hist", "esm-scen7-h")
    ]

    selected, models = initialise_dataframe_and_models(
        dataframes,
        fields=["tas"],
        experiments=["esm-piControl", "esm-hist", "esm-scen7-h"],
        historical_experiment="esm-hist",
    )

    assert models == ["ESM"]
    assert {
        selected[experiment_index][0].iloc[0].member_id
        for experiment_index in range(3)
    } == {"r1i1p1f1"}
