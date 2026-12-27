"""Tests for matching the noise of regions and points to their training data."""

import numpy as np
import pytest
import xarray as xr

from meteor.noise_generator import MeteorNoiseGenerator
from meteor.portable_artifact import export_noise_model, load_noise_model

N_LAT, N_LON, N_TIME = 12, 18, 1200
PLACES = [{"region": "global"}, {"region": "SAH"}, {"lat": 52.0, "lon": 20.0}]


def _dataset():
    """Mostly small-scale anomalies, so a few modes miss much of each region."""
    rng = np.random.default_rng(0)
    shape = (N_TIME, N_LAT * N_LON)
    season = 1 + 0.6 * np.cos(2 * np.pi * np.arange(N_TIME) / 12)[:, None]
    shared = rng.standard_normal((N_TIME, 3)) @ rng.standard_normal((3, shape[1]))
    tas = season * (shared + 1.5 * rng.standard_normal(shape))
    pr = -0.7 * tas + (2 - season) * rng.standard_normal(shape)
    coords = {
        "month": np.arange(N_TIME),
        "lat": np.linspace(-82.5, 82.5, N_LAT),
        "lon": np.arange(0, 360, 20.0),
        "ens": [0],
    }
    return xr.Dataset(
        {
            name: (tuple(coords), x.reshape(N_TIME, N_LAT, N_LON, 1))
            for name, x in (("tas", tas), ("pr", pr))
        },
        coords=coords,
    )


def _fit(ds, variable, parent=None, **options):
    options = {"seasonal_scaling": True, "location_matching": True, **options}
    model = MeteorNoiseGenerator(n_modes=4, lag_order=1, **options)
    model.fit(ds, variable, custom_global_temp=np.zeros(N_TIME), coupling_parent=parent)
    return model


@pytest.fixture(scope="module", name="fitted", params=[True, False])
def fixture_fitted(request):
    ds = _dataset()
    tas = _fit(ds, "tas", seasonal_scaling=request.param)
    pr = _fit(ds, "pr", parent=tas, seasonal_scaling=request.param)
    rng, traj = np.random.default_rng(1), np.zeros(600)
    pcs = tas.generate_stochastic_pcs(traj, 60, rng=rng)
    return ds, (tas, pr), (pcs, pr.generate_stochastic_pcs(traj, 60, None, rng, pcs))


def _series(model, pcs, seed=3, **place):
    return model.generate_regional_mean_realizations(
        np.zeros(pcs.shape[-2]),
        noise_only=True,
        stochastic_pcs=pcs,
        return_numpy=True,
        residual_seed=seed,
        **place,
    )


@pytest.mark.parametrize("place", PLACES)
def test_locations_get_their_training_covariance(fitted, place):
    ds, models, pcs = fitted
    w = models[0].region_weight_vector(**place)
    truth = [ds[v].values.reshape(N_TIME, -1) @ w for v in ("tas", "pr")]
    series = [_series(m, p, **place) for m, p in zip(models, pcs)]
    for m in range(12):
        expected = np.cov([x[m::12] for x in truth])
        got = np.cov([x[:, m::12].ravel() for x in series])
        size = np.sqrt(np.outer(*[np.diag(expected)] * 2))
        np.testing.assert_allclose(got / size, expected / size, atol=0.15)


def test_custom_masks_are_not_matched(fitted):
    _, (_, pr), (_, pcs) = fitted
    mask = np.zeros((N_LAT, N_LON), dtype=bool)
    mask[5:8, 2:6] = True
    cycle = _series(pr, 0 * pcs[:1], region_mask=mask)
    np.testing.assert_allclose(
        _series(pr, pcs, region_mask=mask) - cycle,
        pr.reconstruct_anomalies(pcs) @ pr.region_weight_vector(region_mask=mask),
        atol=1e-10,
    )


def test_what_a_coupled_model_needs(fitted):
    ds, (_, pr), (_, pcs) = fitted
    with pytest.raises(ValueError, match="residual_seed used for tas"):
        _series(pr, pcs, seed=None)
    with pytest.raises(ValueError, match="must be on for the coupling_parent"):
        _fit(ds, "pr", parent=_fit(ds, "tas", location_matching=False))


def test_round_trips(fitted, tmp_path):
    _, (_, pr), (_, pcs) = fitted
    pr.save_model(str(tmp_path / "pr.pkl"))
    export_noise_model(pr, str(tmp_path / "pr.nc"), dtype=np.float64)
    pickled = MeteorNoiseGenerator()
    pickled.load_model(str(tmp_path / "pr.pkl"))
    for model in (pickled, load_noise_model(str(tmp_path / "pr.nc"))):
        for place in PLACES:
            np.testing.assert_allclose(
                _series(model, pcs, **place), _series(pr, pcs, **place), atol=1e-10
            )
