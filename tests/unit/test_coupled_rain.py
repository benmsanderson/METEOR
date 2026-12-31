"""Tests for the pr transform on noise that is coupled, scaled and matched."""

import numpy as np
import pytest
import xarray as xr

from meteor.meteor_interface import (
    GenerationInputs,
    MeteorInterface,
    PatternScalingResult,
)
from meteor.noise_generator import MeteorNoiseGenerator
from meteor.variable_transforms import get_variable_transform_config

YEARS = 30
N_TIME = 12 * YEARS
LATS, LONS = np.linspace(-50, 50, 4), np.linspace(0, 280, 5)
PLACES = ["global", "regional:SAH", "point:50.0,0.0"]
MONTHS = np.arange(N_TIME) % 12


def _field(values):
    return xr.DataArray(
        values.reshape(-1, len(LATS), len(LONS), 1),
        coords={"month": np.arange(len(values)), "lat": LATS, "lon": LONS, "ens": [0]},
        dims=["month", "lat", "lon", "ens"],
    )


@pytest.fixture(name="rain", scope="module")
def fixture_rain():
    """An interface with tas and pr models; pr falls when tas rises, in January only."""
    rng = np.random.default_rng(0)
    shape = (N_TIME, len(LATS) * len(LONS))
    tas = rng.standard_normal((N_TIME, 1)) + 0.5 * rng.standard_normal(shape)
    slope = -0.5 - 0.5 * np.cos(2 * np.pi * MONTHS / 12)
    pr = 10 + slope[:, None] * tas + 0.4 * rng.standard_normal(shape)
    data = xr.Dataset({"tas": _field(tas), "pr": _field(pr)})

    warming = np.linspace(0, 1, N_TIME)
    options = {"seasonal_scaling": True, "location_matching": True}
    models = {}
    for name in ("tas", "pr"):
        model = MeteorNoiseGenerator(n_modes=4, lag_order=1, **options)
        model.fit(
            data, name, custom_global_temp=warming, coupling_parent=models.get("tas")
        )
        models[name] = model

    interface = MeteorInterface.__new__(MeteorInterface)
    interface.noise_models = models
    interface.transforms = {"pr": get_variable_transform_config("pr")}
    reference = data["pr"].isel(ens=0, drop=True)
    interface._load_transform_reference = lambda *args, **kwargs: (reference, None)
    pattern = PatternScalingResult(
        monthly_prediction=reference * 0 + xr.DataArray(warming, dims="month"),
        monthly_warming=warming,
        em_data=None,
        conc_data=None,
        full_monthly_warming=warming,
        base_year=2000,
        start_month_idx=0,
        end_month_idx=N_TIME,
    )

    def inputs(n_realizations):
        rng = np.random.default_rng(1)
        pcs = {}
        for name, model in models.items():
            parent = {"parent_pcs": pcs["tas"]} if name == "pr" else {}
            pcs[name] = model.generate_stochastic_pcs(
                warming, n_realizations, rng=rng, **parent
            )
        return GenerationInputs(pattern, pcs["pr"], pattern, residual_seed=3), pcs

    return interface, inputs


def _series(rain, include_noise, n_realizations=40):
    interface, inputs = rain
    return interface._generate_timeseries(
        "pr",
        "ssp245",
        2000,
        2000 + YEARS - 1,
        n_realizations,
        PLACES,
        gen_inputs=inputs(n_realizations)[0],
        include_noise=include_noise,
        verbose=False,
    )


def test_forced_series_has_no_random_part(rain):
    first, second = (_series(rain, include_noise=False) for _ in range(2))
    noisy = _series(rain, include_noise=True)
    for place in PLACES:
        np.testing.assert_array_equal(first[place], second[place])
        # Smooth apart from the seasonal cycle, and what the ensemble averages to
        by_year = first[place].reshape(YEARS, 12)
        np.testing.assert_allclose(np.diff(by_year, 2, axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(
            noisy[place].reshape(-1, 12).mean(0), by_year.mean(0), rtol=0.01
        )


def test_gridded_rain_keeps_the_coupling(rain):
    interface, inputs = rain
    gen_inputs, pcs = inputs(20)
    out = interface._generate_gridded(
        "pr",
        "ssp245",
        2000,
        2000 + YEARS - 1,
        20,
        {"monthly": list(range(2000, 2000 + YEARS))},
        gen_inputs=gen_inputs,
        verbose=False,
    )["monthly"]
    pr = np.concatenate(
        [out[y].transpose("realization", "month", ...).values for y in sorted(out)], 1
    ).reshape(20, N_TIME, -1)
    tas = interface.noise_models["tas"].reconstruct_anomalies(pcs["tas"])

    def correlation(month):
        x, y = (f[:, MONTHS == month, 0].ravel() for f in (tas, pr))
        return np.corrcoef(x, y)[0, 1]

    assert correlation(0) < -0.8
    # Not zero: gridded output lacks the variance that the modes miss
    assert abs(correlation(6)) < 0.5
