"""
High-quality tests for MeteorInterface functionality.

Focus: Test critical new logic with clear behavior expectations.
Strategy: Use mocks for expensive operations, verify transformations.
"""

import os
import re
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from meteor.ensemble_output import EnsembleOutput, VariableOutput
from meteor.meteor_interface import (
    GenerationInputs,
    MeteorInterface,
    PatternScalingResult,
    _get_default_config,
    _months_since,
    _resolve_gridded_chunk_size,
    _resolve_scm_options,
    _stack_realizations,
    _validate_prediction_years,
)
from meteor.precipitation_transform import (
    apply_distribution_transform,
    fit_distribution_parameters_3d,
)
from meteor.variable_transforms import VariableTransformConfig


def _set_trained(interface, variables):
    for var in variables:
        interface._is_trained[var] = True
        interface.pattern_models[var] = MagicMock()
        interface.noise_models[var] = MagicMock()


def _mock_pattern_result(monthly_prediction):
    n_months = monthly_prediction.sizes["month"]
    return PatternScalingResult(
        monthly_prediction=monthly_prediction,
        monthly_warming=np.zeros(n_months),
        em_data=None,
        conc_data=None,
        full_monthly_warming=np.zeros(n_months),
        base_year=2000,
        start_month_idx=0,
        end_month_idx=n_months,
    )


@pytest.fixture
def interface_factory():
    """Factory for MeteorInterface instances with mocked data getter."""
    with patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as mock_getter_class:
        mock_getter = MagicMock()
        mock_getter_class.return_value = mock_getter

        def _make_interface(
            model="TestModel", variables=("tas",), cache_dir="/tmp/test"
        ):
            interface = MeteorInterface(
                model=model, variables=list(variables), cache_dir=cache_dir
            )
            return interface, mock_getter

        yield _make_interface


@pytest.fixture
def mock_interface(interface_factory):
    """Create MeteorInterface with mocked data getter."""
    interface, _ = interface_factory(
        model="TestModel", variables=("tas", "pr"), cache_dir="/tmp/test_cache"
    )
    _set_trained(interface, ["tas", "pr"])
    yield interface


def test_resolve_gridded_chunk_size_env_var(monkeypatch):
    """METEOR_GRIDDED_CHUNK_SIZE overrides the default; invalid values fall back
    to the auto-sized target of ~5 GB per chunk.

    Auto-size formula: chunk = 5 GB / (n_time * n_lat * n_lon * 8 bytes),
    capped at n_realizations.
    """
    # No env var -> auto-size based on per-realization memory footprint.
    monkeypatch.delenv("METEOR_GRIDDED_CHUNK_SIZE", raising=False)
    # Small grid: per-real footprint tiny, so chunk should max out at N.
    assert _resolve_gridded_chunk_size(10, 24, 8, 8) == 10
    # Large grid where a single realization is ~1.3 GB -> chunk ≈ 5/1.3 ≈ 3.
    chunk = _resolve_gridded_chunk_size(100, 3012, 192, 288)
    assert 1 <= chunk <= 100
    assert chunk == 4  # deterministic given the 5-GB target

    # Env-var override honored and capped by n_realizations.
    monkeypatch.setenv("METEOR_GRIDDED_CHUNK_SIZE", "2")
    assert _resolve_gridded_chunk_size(10, 3012, 192, 288) == 2
    monkeypatch.setenv("METEOR_GRIDDED_CHUNK_SIZE", "20")
    assert _resolve_gridded_chunk_size(10, 3012, 192, 288) == 10  # capped

    # Malformed values silently fall back to auto-size (so a typo in a batch
    # script can't crash METEOR at import time).
    monkeypatch.setenv("METEOR_GRIDDED_CHUNK_SIZE", "not-an-int")
    fallback = _resolve_gridded_chunk_size(100, 3012, 192, 288)
    assert fallback == 4
    monkeypatch.setenv("METEOR_GRIDDED_CHUNK_SIZE", "0")
    assert _resolve_gridded_chunk_size(100, 3012, 192, 288) == 4


def test_get_default_config():
    """Test that _get_default_config returns expected defaults."""
    tas_config = _get_default_config("tas")
    assert tas_config["n_modes_pattern"] == 3
    assert tas_config["n_modes_noise"] == 40
    assert tas_config["lag_order"] == 2
    assert tas_config["training_scenario"] == "ssp245"
    # 'none': t_glob as a VAR-X exog regressor whitens the noise and collapses
    # low-frequency global variability (see MeteorNoiseGenerator.use_exog)
    assert tas_config["use_exog"] == "none"
    assert not tas_config["transform"]

    pr_config = _get_default_config("pr")
    assert pr_config["n_modes_pattern"] == 3
    assert pr_config["n_modes_noise"] == 40
    assert pr_config["training_scenario"] == "ssp245"
    assert pr_config["use_exog"] == "none"
    assert pr_config["transform"]
    assert pr_config["transform_type"] == "gamma"

    generic_config = _get_default_config("other_variable")
    assert generic_config["n_modes_pattern"] == 3
    assert generic_config["n_modes_noise"] == 40
    assert generic_config["training_scenario"] == "ssp245"
    assert generic_config["use_exog"] == "none"
    assert not generic_config["transform"]


def test_tas_skips_reference_data_loading(mock_interface):
    """tas has no distribution transform, so no CMIP6/piControl reference data
    should be loaded during time series generation (the former anomaly-conversion
    path only fed transform fitting, which tas does not perform)."""
    # Create mock piControl data with known mean
    picontrol_mean = 288.0  # K
    picontrol_data = xr.Dataset(
        {
            "tas": xr.DataArray(
                np.full((100, 5, 5), picontrol_mean) + np.random.randn(100, 5, 5) * 0.1,
                dims=["month", "lat", "lon"],
                coords={
                    "month": range(100),
                    "lat": np.linspace(-90, 90, 5),
                    "lon": np.linspace(-180, 180, 5),
                },
            )
        }
    )

    # Create mock scenario data with known temperature
    scenario_temp = 290.0  # K (2K warmer than piControl)
    scenario_data = xr.Dataset(
        {
            "tas": xr.DataArray(
                np.full((100, 5, 5), scenario_temp) + np.random.randn(100, 5, 5) * 0.1,
                dims=["month", "lat", "lon"],
                coords={
                    "month": range(100),
                    "lat": np.linspace(-90, 90, 5),
                    "lon": np.linspace(-180, 180, 5),
                },
            )
        }
    )

    # Mock data getter to return our test data
    mock_composite = MagicMock(
        side_effect=lambda exps, model, monthly=True: (
            picontrol_data if "piControl" in exps else scenario_data
        )
    )
    mock_interface.data_getter.make_meteor_training_data_composite = mock_composite

    # Mock pattern scaling components to avoid full computation
    mock_pattern = xr.DataArray(
        np.zeros((100, 5, 5)),
        dims=["month", "lat", "lon"],
        coords={
            "month": range(100),
            "lat": np.linspace(-90, 90, 5),
            "lon": np.linspace(-180, 180, 5),
        },
    )
    mock_interface.pattern_models["tas"].to_monthly.return_value = mock_pattern
    mock_interface._get_or_compute_pattern_scaling = MagicMock(
        return_value=_mock_pattern_result(mock_pattern)
    )
    mock_interface.pattern_models[
        "tas"
    ].predict_from_combined_experiment.return_value = {
        "tas": xr.DataArray(np.zeros(10), dims=["year"])
    }

    # Mock noise model
    mock_interface.noise_models["tas"].generate_stochastic_pcs.return_value = (
        np.random.randn(3, 10)
    )
    mock_interface.noise_models[
        "tas"
    ].generate_regional_mean_realizations.return_value = np.random.randn(3, 100)

    # Call _generate_timeseries which contains the anomaly conversion logic
    with patch("meteor.global_mean") as mock_global_mean:
        # Mock global mean to return simple arrays
        mock_global_mean.return_value = xr.DataArray(
            np.zeros(100), dims=["month"], coords={"month": range(100)}
        )

        # This should NOT trigger any reference-data loading for tas
        _ = mock_interface._generate_timeseries(
            variable="tas",
            scenario="ssp245",
            start_year=2000,
            end_year=2010,
            n_realizations=3,
            aggregations=["global"],
            include_noise=True,
            verbose=False,
        )

    # tas has no transform, so no CMIP6/piControl reference data is loaded.
    mock_interface.data_getter.make_meteor_training_data_composite.assert_not_called()


def test_pr_not_converted_to_anomalies(mock_interface):
    """Test that pr data is NOT converted to anomalies (uses first-year baseline instead of piControl)."""
    # Create mock scenario data for pr with enough months for 1850-2010
    # Need ~160 years * 12 months = 1920 months
    n_months = 2000
    scenario_data = xr.Dataset(
        {
            "pr": xr.DataArray(
                np.random.rand(n_months, 5, 5) * 1e-5,  # Typical precip values
                dims=["month", "lat", "lon"],
                coords={
                    "month": range(n_months),
                    "lat": np.linspace(-90, 90, 5),
                    "lon": np.linspace(-180, 180, 5),
                },
            )
        }
    )

    picontrol_data = xr.Dataset(
        {
            "pr": xr.DataArray(
                np.random.rand(500, 5, 5) * 1e-5,  # piControl data
                dims=["month", "lat", "lon"],
                coords={
                    "month": range(500),
                    "lat": np.linspace(-90, 90, 5),
                    "lon": np.linspace(-180, 180, 5),
                },
            )
        }
    )

    call_log = []

    def mock_composite(exps, model, monthly=True):
        call_log.append(exps)
        # Return appropriate data based on what's requested
        if "piControl" in exps:
            return picontrol_data
        return scenario_data

    mock_interface.data_getter.make_meteor_training_data_composite = mock_composite

    # Mock pattern scaling components
    mock_pattern = xr.DataArray(
        np.zeros((132, 5, 5)),
        dims=["month", "lat", "lon"],
        coords={
            "month": range(132),
            "lat": np.linspace(-90, 90, 5),
            "lon": np.linspace(-180, 180, 5),
        },
    )
    mock_interface.pattern_models["pr"].to_monthly.return_value = mock_pattern
    mock_interface._get_or_compute_pattern_scaling = MagicMock(
        return_value=_mock_pattern_result(mock_pattern)
    )
    mock_interface.pattern_models[
        "pr"
    ].predict_from_combined_experiment.return_value = {
        "pr": xr.DataArray(np.zeros(10), dims=["year"])
    }

    # Mock noise model
    mock_interface.noise_models["pr"].generate_stochastic_pcs.return_value = (
        np.random.randn(3, 132, 4)
    )
    mock_interface.noise_models["pr"].n_modes = 4
    mock_interface.noise_models[
        "pr"
    ].generate_regional_mean_realizations.side_effect = lambda *args, **kwargs: (
        np.random.rand(kwargs["n_realizations"], 132) * 1e-5
    )

    # Call _generate_timeseries for pr
    with patch("meteor.global_mean") as mock_global_mean:
        mock_global_mean.return_value = xr.DataArray(
            np.zeros(132), dims=["month"], coords={"month": range(132)}
        )

        _ = mock_interface._generate_timeseries(
            variable="pr",
            scenario="ssp245",
            start_year=2000,
            end_year=2010,
            n_realizations=3,
            aggregations=["global"],
            include_noise=True,
            verbose=False,
        )

    # Verify both piControl and scenario data were loaded
    # (piControl is loaded for reference but first-year baseline is used for pr)
    assert len(call_log) == 2, "Should load both scenario data and piControl"
    assert any("piControl" in exps for exps in call_log), "piControl should be loaded"
    assert any(
        "historical" in exps or "ssp245" in exps for exps in call_log
    ), "Scenario data should be loaded"


def test_train_initializes_state_tracking(interface_factory):
    """Test that MeteorInterface initializes training state tracking."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    # Check that training state is initialized
    assert hasattr(interface, "_is_trained")
    assert "tas" in interface._is_trained
    assert not interface._is_trained["tas"]

    # Check that model storage is initialized
    assert hasattr(interface, "pattern_models")
    assert hasattr(interface, "noise_models")
    assert isinstance(interface.pattern_models, dict)
    assert isinstance(interface.noise_models, dict)


def test_train_tracks_multiple_variables(interface_factory):
    """Test that training state is tracked per-variable."""
    interface, _ = interface_factory(model="TestModel", variables=("tas", "pr"))

    # Initially, no variables are trained
    assert not interface._is_trained["tas"]
    assert not interface._is_trained["pr"]

    # Simulate training tas only (actual training is integration test)
    interface._is_trained["tas"] = True
    interface.pattern_models["tas"] = MagicMock()
    interface.noise_models["tas"] = MagicMock()

    # Check that tas is trained but pr is not
    assert interface._is_trained["tas"]
    assert not interface._is_trained["pr"]
    assert "tas" in interface.pattern_models
    assert "pr" not in interface.pattern_models


def test_training_config_storage(interface_factory):
    """Test that training configuration is stored."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    # Check that training config dictionary exists
    assert hasattr(interface, "_training_config")
    assert isinstance(interface._training_config, dict)

    # Simulate setting a config (actual training is integration test)
    interface._training_config["tas"] = {
        "n_modes_pattern": 10,
        "n_modes_noise": 40,
        "training_scenario": "ssp245",
    }

    # Verify it's stored
    assert "tas" in interface._training_config
    assert interface._training_config["tas"]["n_modes_pattern"] == 10
    assert interface._training_config["tas"]["n_modes_noise"] == 40


def test_train_multiple_variables(interface_factory):
    """Test training multiple variables."""
    interface, mock_getter = interface_factory(
        model="TestModel", variables=("tas", "pr")
    )
    mock_getter.validate_pattern_scaling_cache.return_value = (False, None, {})
    mock_getter.validate_noise_model_cache.return_value = (False, None, {})
    assert interface is not None


def test_model_dictionaries_are_mutable(interface_factory):
    """Test that model storage dictionaries can be populated."""
    interface, _ = interface_factory(model="TestModel", variables=("tas", "pr"))

    # Initially empty
    assert len(interface.pattern_models) == 0
    assert len(interface.noise_models) == 0

    # Simulate populating after training (actual training is integration test)
    interface.pattern_models["tas"] = MagicMock()
    interface.pattern_models["pr"] = MagicMock()
    interface.noise_models["tas"] = MagicMock()
    interface.noise_models["pr"] = MagicMock()

    # Verify they're populated
    assert len(interface.pattern_models) == 2
    assert len(interface.noise_models) == 2
    assert "tas" in interface.pattern_models
    assert "pr" in interface.pattern_models


def test_cache():
    """Test pattern scaling cache hit and noise training cache miss."""
    with (
        patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as mock_getter_class,
        patch("meteor.meteor_interface.MeteorPatternScaling") as mock_pattern_class,
        patch(
            "meteor.meteor_interface.validate_noise_model_cache"
        ) as mock_validate_noise,
        patch(
            "meteor.meteor_interface.load_emissions_concentrations_from_name"
        ) as mock_load_emissions,
        patch(
            "meteor.meteor_interface.train_noise_model_from_cmip6"
        ) as mock_train_noise,
        patch("meteor.meteor_interface.global_mean") as mock_global_mean,
    ):
        mock_getter = MagicMock()
        mock_getter_class.return_value = mock_getter
        mock_getter.validate_pattern_scaling_cache.return_value = (
            True,
            MagicMock(),
            {},
        )
        mock_validate_noise.return_value = (False, None, {})
        mock_load_emissions.return_value = ("em", "conc")

        interface = MeteorInterface(
            model="TestModel", variables=["tas"], cache_dir="/tmp/test"
        )

        interface._train_pattern_scaling("tas", {"n_modes_pattern": 3}, verbose=False)

        pattern_args, pattern_kwargs = mock_pattern_class.call_args
        assert pattern_args[2] is None
        assert pattern_kwargs["ssp_input"] is None
        assert pattern_kwargs["exp_list"] is None

        monthly_prediction = xr.DataArray(
            np.zeros((2400, 2, 2)),
            dims=["month", "lat", "lon"],
            coords={"month": np.arange(2400), "lat": [0, 1], "lon": [0, 1]},
        )
        interface.pattern_models["tas"] = MagicMock()
        interface.pattern_models[
            "tas"
        ].predict_from_combined_experiment.return_value = {
            "tas": xr.DataArray(np.zeros(200), dims=["year"])
        }
        interface.pattern_models["tas"].to_monthly.return_value = monthly_prediction
        mock_global_mean.return_value = xr.DataArray(
            np.zeros(2400), dims=["month"], coords={"month": np.arange(2400)}
        )

        config = {
            "n_modes_noise": 5,
            "lag_order": 2,
            "use_exog": "all",
            "training_scenario": "ssp370",
        }
        interface._train_noise_model("tas", config, verbose=False)

        mock_train_noise.assert_called_once()
        _, noise_kwargs = mock_train_noise.call_args
        assert noise_kwargs["experiments"] == ["historical", "ssp370"]
        assert len(noise_kwargs["custom_global_temp"]) == 1200


def test_generate_requires_training(interface_factory):
    """Test that generate_ensemble_outputs() raises error if not trained."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    # Try to generate without training
    with pytest.raises(RuntimeError, match="not trained"):
        interface.generate_ensemble_outputs(
            scenario="ssp245",
            start_year=2020,
            end_year=2050,
            n_realizations=10,
            timeseries=["global"],
        )
    empty_impacts = interface._apply_impacts(
        np.array([290.0]), "tas", {"unknown_impact": 5}
    )
    assert isinstance(empty_impacts, dict)
    assert len(empty_impacts) == 0


def test_generate_with_noise_false_forces_single_realization(interface_factory):
    """Test that include_noise=False forces n_realizations=1."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    # Mark as trained
    _set_trained(interface, ["tas"])

    # Mock the internal generation method to capture arguments
    call_args = {}

    def capture_args(*args, **kwargs):
        call_args["args"] = args
        call_args["kwargs"] = kwargs
        # Return minimal valid structure
        return {"global": xr.DataArray([290.0])}

    interface._generate_timeseries = capture_args

    # Call generate with include_noise=False but n_realizations=100
    interface.generate_ensemble_outputs(
        scenario="ssp245",
        start_year=2020,
        end_year=2020,
        n_realizations=100,
        timeseries=["global"],
        include_noise=False,
        verbose=False,
    )

    # Should have forced n_realizations to 1
    # _generate_timeseries(variable, scenario, start_year, end_year, n_realizations, aggregations, ...)
    assert call_args["args"][4] == 1


def test_generate_returns_ensemble_output(interface_factory):
    """Test that generate_ensemble_outputs() returns EnsembleOutput container."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    _set_trained(interface, ["tas"])

    # Mock generation to return minimal data
    interface._generate_timeseries = MagicMock(
        return_value={"global": xr.DataArray([290.0], dims=["time"])}
    )

    result = interface.generate_ensemble_outputs(
        scenario="ssp245",
        start_year=2020,
        end_year=2020,
        n_realizations=1,
        timeseries=["global"],
        verbose=False,
    )

    # Should return EnsembleOutput
    assert isinstance(result, EnsembleOutput)
    assert "tas" in result


def test_generate_populates_timeseries(interface_factory):
    """Test that generate_ensemble_outputs() populates timeseries outputs."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    _set_trained(interface, ["tas"])

    # Mock generation to return test data
    mock_timeseries = {
        "global": xr.DataArray([290.0, 290.5, 291.0], dims=["time"]),
        "regional:EAS": xr.DataArray([289.0, 289.5, 290.0], dims=["time"]),
    }
    interface._generate_timeseries = MagicMock(return_value=mock_timeseries)

    result = interface.generate_ensemble_outputs(
        scenario="ssp245",
        start_year=2020,
        end_year=2022,
        n_realizations=5,
        timeseries=["global", "regional:EAS"],
        verbose=False,
    )

    # Check timeseries were populated
    assert "global" in result["tas"].timeseries
    assert "regional:EAS" in result["tas"].timeseries
    assert len(result["tas"].timeseries["global"]) == 3


def test_generate_includes_metadata(interface_factory):
    """Test that generate_ensemble_outputs() includes metadata in output."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    _set_trained(interface, ["tas"])

    interface._generate_timeseries = MagicMock(
        return_value={"global": xr.DataArray([290.0])}
    )

    result = interface.generate_ensemble_outputs(
        scenario="ssp370",
        start_year=2030,
        end_year=2080,
        n_realizations=25,
        timeseries=["global"],
        verbose=False,
    )

    # Check metadata
    assert result.metadata["scenario"] == "ssp370"
    assert result.metadata["year_range"] == "2030-2080"
    assert result.metadata["n_realizations"] == 25
    assert result.metadata["model"] == "TestModel"


def test_generate_gridded_climatology_no_noise_single_realization(interface_factory):
    """Test gridded outputs force single realization without noise."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    interface.noise_models["tas"] = MagicMock()

    monthly_prediction = xr.DataArray(
        np.zeros((24, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(24), "lat": [0, 1], "lon": [0, 1]},
    )
    monthly_warming = xr.DataArray(
        np.zeros((24, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(24), "lat": [0, 1], "lon": [0, 1]},
    )
    interface._get_or_compute_pattern_scaling = MagicMock(
        return_value=PatternScalingResult(
            monthly_prediction=monthly_prediction,
            monthly_warming=monthly_warming,
            em_data=None,
            conc_data=None,
            full_monthly_warming=monthly_warming,
            base_year=2000,
            start_month_idx=0,
            end_month_idx=24,
        )
    )

    gridded = interface._generate_gridded(
        variable="tas",
        scenario="ssp245",
        start_year=2000,
        end_year=2001,
        n_realizations=5,
        gridded_spec={
            "annual": [2000],
            "monthly": [2000],
            "climatology": [(2000, 2001)],
        },
        include_noise=False,
        verbose=False,
    )

    interface.noise_models["tas"].generate_realization.assert_not_called()

    annual = gridded["annual"][2000]
    monthly = gridded["monthly"][2000]
    climatology = gridded["climatology"]["2000-2001"]

    assert annual.sizes["realization"] == 1
    assert monthly.sizes["realization"] == 1
    assert climatology.sizes["realization"] == 1


def test_generate_before_training_clear_error(interface_factory):
    """Test that generating before training gives clear error message."""
    interface, _ = interface_factory(model="TestModel", variables=("tas", "pr"))

    # Try to generate without training
    with pytest.raises(RuntimeError) as exc_info:
        interface.generate_ensemble_outputs(
            scenario="ssp245",
            start_year=2020,
            end_year=2050,
            n_realizations=10,
            timeseries=["global"],
        )

    # Error message should mention which variable
    assert "not trained" in str(exc_info.value).lower()
    assert "train()" in str(exc_info.value).lower()


def test_compute_timeseries_scaling():
    """Test that _compute_timeseries_scaling_factor() computes expected scaling."""
    with patch("meteor.meteor_interface.Cmip6MeteorDataGetter"):
        interface = MeteorInterface(
            model="TestModel", variables=["tas"], cache_dir="/tmp/test"
        )

        # Mock the data and pattern scaling components
        em_data = xr.DataArray(np.array([290.0]), dims=["time"])
        conc_data = xr.DataArray(np.array([400.0]), dims=["time"])
        temp_scaling_ts = xr.DataArray(np.array([2.0]), dims=["time"])
        annual_prediction = xr.DataArray(
            np.array([[[1.0]]]),
            dims=["year", "lat", "lon"],
            coords={"year": [0], "lat": [0], "lon": [0]},
        )

        # Call the method
        with pytest.raises(
            ValueError, match="temp_scaling_ts must be an xarray DataArray"
        ):
            interface._compute_timeseries_scaling(
                "tas", annual_prediction, 0, em_data, conc_data, 2.0
            )
        with pytest.raises(
            ValueError, match="temp_scaling_ts must have a 'year' coordinate"
        ):
            interface._compute_timeseries_scaling(
                "tas", annual_prediction, 0, em_data, conc_data, temp_scaling_ts
            )
        temp_scaling_ts = xr.DataArray(np.array([2.0, 2.0]), dims=["year"])
        with pytest.raises(
            ValueError,
            match=re.escape("temp_scaling_ts must have a 'year' coordinate"),
        ):
            interface._compute_timeseries_scaling(
                "tas", annual_prediction, 0, em_data, conc_data, temp_scaling_ts
            )
        temp_scaling_ts = xr.DataArray(
            np.array([2.0]), dims=["year"], coords={"year": [2000]}
        )
        scaled = interface._compute_timeseries_scaling(
            "tas", annual_prediction, 0, em_data, conc_data, temp_scaling_ts
        )
        assert scaled.shape == (1, 1, 1)
        assert np.isclose(scaled.values[0, 0, 0], 1.0)
        temp_scaling_ts = xr.DataArray(
            np.array([2.0]), dims=["year"], coords={"year": [0]}
        )
        scaling_factor = interface._compute_timeseries_scaling(
            "tas", annual_prediction, 0, em_data, conc_data, temp_scaling_ts
        )
        assert scaling_factor.shape == (1, 1, 1)
        assert np.isclose(scaling_factor.values[0, 0, 0], 1.0)


def test_interface_with_tabids_in_data_getter_kwargs():
    """MeteorInterface passes tabids from data_getter_kwargs to Cmip6MeteorDataGetter."""
    with patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as mock_getter_class:
        mock_getter_class.return_value = MagicMock()

        MeteorInterface(
            model="TestModel",
            variables=["tas"],
            cache_dir="/tmp",
            data_getter_kwargs={"tabids": "Amon"},
        )

    _, call_kwargs = mock_getter_class.call_args
    assert call_kwargs["tabids"] is not None


def test_interface_defaults_to_cmip6_getter():
    with (
        patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as cmip6_getter,
        patch("meteor.meteor_interface.Cmip7MeteorDataGetter") as cmip7_getter,
    ):
        interface = MeteorInterface(
            model="TestModel",
            variables=["tas"],
            cache_dir="/tmp",
        )

    assert interface.project == "CMIP6"
    cmip6_getter.assert_called_once()
    cmip7_getter.assert_not_called()


def test_interface_dispatches_cmip7_options_to_cmip7_getter():
    with (
        patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as cmip6_getter,
        patch("meteor.meteor_interface.Cmip7MeteorDataGetter") as cmip7_getter,
    ):
        interface = MeteorInterface(
            model="UKESM1-3-LL",
            variables=["pr"],
            cache_dir="/tmp",
            data_getter_kwargs={
                "project": "CMIP7",
                "scenario_mode": "emissions",
                "search_options": {"grid_label": "g110"},
                "dataset_open_options": {"chunks": {"time": 12}},
                "prefer_streaming": True,
            },
        )

    assert interface.project == "CMIP7"
    cmip6_getter.assert_not_called()
    kwargs = cmip7_getter.call_args.kwargs
    assert kwargs["models"] == ["UKESM1-3-LL"]
    assert kwargs["flds"] == ["pr", "tas"]
    assert kwargs["scenario_mode"] == "emissions"
    assert kwargs["search_options"] == {"grid_label": "g110"}
    assert kwargs["dataset_open_options"] == {"chunks": {"time": 12}}
    assert kwargs["prefer_streaming"] is True
    assert kwargs["enable_cache"] is True
    assert interface._control_experiment == "esm-piControl"
    assert interface._historical_experiment == "esm-hist"
    assert interface._future_experiment == "esm-scen7-h"


def test_interface_rejects_unknown_project_before_getter_creation():
    with (
        patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as cmip6_getter,
        patch("meteor.meteor_interface.Cmip7MeteorDataGetter") as cmip7_getter,
        pytest.raises(ValueError, match="Unsupported CMIP project"),
    ):
        MeteorInterface(
            model="TestModel",
            variables=["tas"],
            data_getter_kwargs={"project": "CMIP8"},
        )

    cmip6_getter.assert_not_called()
    cmip7_getter.assert_not_called()


def test_interface_rejects_cmip6_only_getter_options_for_cmip7():
    with (
        patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as cmip6_getter,
        patch("meteor.meteor_interface.Cmip7MeteorDataGetter") as cmip7_getter,
        pytest.raises(ValueError, match="unsupported options: tabids"),
    ):
        MeteorInterface(
            model="TestModel",
            variables=["tas"],
            data_getter_kwargs={"project": "CMIP7", "tabids": "Amon"},
        )

    cmip6_getter.assert_not_called()
    cmip7_getter.assert_not_called()


def test_interface_uses_project_specific_training_experiments():
    with patch("meteor.meteor_interface.Cmip7MeteorDataGetter"):
        interface = MeteorInterface(
            model="UKESM1-3-LL",
            variables=["tas"],
            cache_dir="/tmp",
            data_getter_kwargs={
                "project": "CMIP7",
                "scenario_mode": "emissions",
            },
        )

    interface._training_config["tas"] = {"training_scenario": "ssp585"}

    assert interface._training_data_experiments("tas") == [
        "esm-hist",
        "esm-scen7-h",
    ]
    assert interface._control_experiment == "esm-piControl"


def test_interface_pattern_scaling_uses_cmip7_cache_namespace():
    with patch("meteor.meteor_interface.Cmip7MeteorDataGetter") as getter_class:
        getter = MagicMock()
        getter.validate_pattern_scaling_cache.return_value = (
            False,
            None,
            {"message": "cache miss"},
        )
        getter.prepare_pattern_scaling_training_data.return_value = {
            "base": xr.Dataset(),
            "co2x4": xr.Dataset(),
            "scen7-h": xr.Dataset(),
            "sulxanom": xr.Dataset(),
        }
        getter_class.return_value = getter
        interface = MeteorInterface(
            model="UKESM1-3-LL",
            variables=["tas"],
            cache_dir="/tmp",
            data_getter_kwargs={"project": "CMIP7"},
        )

    with (
        patch("meteor.meteor_interface.MeteorPatternScaling") as pattern_scaling,
        patch(
            "meteor.meteor_interface.load_ssp_config", return_value={}
        ) as load_ssp_config,
    ):
        interface._train_pattern_scaling(
            "tas", {"n_modes_pattern": 3, "training_scenario": "ssp245"}, verbose=False
        )

    cache_path = getter.validate_pattern_scaling_cache.call_args.args[0]
    assert "cmip7-concentration-UKESM1-3-LL" in cache_path
    assert (
        pattern_scaling.call_args.args[0] == "cmip7-concentration-UKESM1-3-LL-aer-tas"
    )
    # The SCM forcing must be the CMIP7 scenario the data comes from, not the
    # configured SSP, or the residual (aerosol) pattern absorbs the mismatch.
    assert load_ssp_config.call_args.args[0] == "scen7-h"
    assert load_ssp_config.call_args.kwargs["cache_dir"] == os.path.join(
        "/tmp", "scm_inputs", "cmip7"
    )


def test_interface_noise_training_uses_cmip7_experiments_and_control():
    with patch("meteor.meteor_interface.Cmip7MeteorDataGetter"):
        interface = MeteorInterface(
            model="UKESM1-3-LL",
            variables=["tas"],
            cache_dir="/tmp",
            data_getter_kwargs={
                "project": "CMIP7",
                "scenario_mode": "emissions",
            },
        )

    pattern_model = MagicMock()
    pattern_model.predict_from_combined_experiment.return_value = {
        "tas": xr.DataArray([1.0], dims=["year"])
    }
    pattern_model.to_monthly.return_value = xr.DataArray(np.ones(1201), dims=["month"])
    interface.pattern_models["tas"] = pattern_model

    with (
        patch(
            "meteor.meteor_interface.load_emissions_concentrations_from_name",
            return_value=({}, {}),
        ) as load_forcing,
        patch(
            "meteor.meteor_interface.global_mean",
            return_value=xr.DataArray(np.ones(1201), dims=["month"]),
        ),
        patch("meteor.meteor_interface.train_noise_model_from_cmip6") as train_noise,
    ):
        interface._train_noise_model(
            "tas",
            {
                "n_modes_noise": 2,
                "lag_order": 1,
                "use_exog": "none",
                "weight_eofs": True,
                "training_scenario": "ssp245",
            },
            verbose=False,
        )

    assert train_noise.call_args.kwargs["experiments"] == [
        "esm-hist",
        "esm-scen7-h",
    ]
    assert train_noise.call_args.kwargs["baseline_experiment"] == "esm-piControl"
    assert train_noise.call_args.kwargs["cache_filename_prefix"] == "cmip7-emissions-"
    assert load_forcing.call_args.args[0] == "esm-scen7-h"


def test_train_with_custom_training_scenario(interface_factory):
    """train() with a non-default training_scenario stores it in _training_config."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    with (
        patch.object(interface, "_train_pattern_scaling"),
        patch.object(interface, "_train_noise_model"),
    ):
        interface.train(training_scenario="ssp370", verbose=False)

    assert interface._training_config["tas"]["training_scenario"] == "ssp370"


def test_train_with_variable_configs(interface_factory):
    """train() with variable_configs applies per-variable overrides."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))

    with (
        patch.object(interface, "_train_pattern_scaling"),
        patch.object(interface, "_train_noise_model"),
    ):
        interface.train(variable_configs={"tas": {"n_modes_noise": 20}}, verbose=False)

    assert interface._training_config["tas"]["n_modes_noise"] == 20


def test_generate_saves_to_file(interface_factory):
    """generate_ensemble_outputs() calls ensemble.to_netcdf when save_to is given."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    interface._generate_timeseries = MagicMock(
        return_value={"global": xr.DataArray([290.0], dims=["time"])}
    )

    with patch.object(EnsembleOutput, "to_netcdf") as mock_save:
        interface.generate_ensemble_outputs(
            scenario="ssp245",
            start_year=2020,
            end_year=2020,
            n_realizations=1,
            timeseries=["global"],
            save_to="/tmp/test_output.nc",
            verbose=False,
        )

    mock_save.assert_called_once_with("/tmp/test_output.nc")


# =============================================================================
# Shared generation helpers (introduced by the unified-generation refactor)
# =============================================================================


def test_stack_realizations_single_adds_realization_dim():
    """A single realization is promoted to a length-1 ``realization`` dimension."""
    field = xr.DataArray(
        np.ones((3, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": range(3), "lat": [0, 1], "lon": [0, 1]},
    )

    stacked = _stack_realizations([field])

    assert "realization" in stacked.dims
    assert stacked.sizes["realization"] == 1
    # The underlying field is unchanged aside from the new leading axis.
    assert np.array_equal(stacked.isel(realization=0).values, field.values)


def test_stack_realizations_multiple_concatenates():
    """Multiple realizations are concatenated along the ``realization`` dim."""
    fields = [
        xr.DataArray(
            np.full((3, 2, 2), float(i)),
            dims=["month", "lat", "lon"],
            coords={"month": range(3), "lat": [0, 1], "lon": [0, 1]},
        )
        for i in range(4)
    ]

    stacked = _stack_realizations(fields)

    assert stacked.sizes["realization"] == 4
    # Each member retains its distinct values.
    for i in range(4):
        assert np.all(stacked.isel(realization=i).values == float(i))


def test_get_transform_config_handles_dict_and_direct(interface_factory):
    """_get_transform_config resolves both fitted (dict) and unfitted configs."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    config = VariableTransformConfig("pr", "gamma", "positivity")

    # Fitted case: stored as a dict with a 'config' entry.
    interface.transforms["pr"] = {"config": config, "target_params": {}}
    assert interface._get_transform_config("pr") is config

    # Unfitted case: stored as the config object directly.
    interface.transforms["pr"] = config
    assert interface._get_transform_config("pr") is config

    # Missing case: variable with no transform registered.
    assert interface._get_transform_config("tas") is None


def test_prepare_generation_slices_full_trajectory_pcs(interface_factory):
    """PCs are generated once over the full trajectory then sliced to the window.

    The autoregressive spin-up transient must be parked at the trajectory start,
    so PCs are generated over ``full_monthly_warming`` and only afterwards sliced
    to ``[start_month_idx:end_month_idx]``.
    """
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    _set_trained(interface, ["pr"])

    n_months_full = 36  # 3 years from base_year
    start_idx, end_idx = 12, 24  # output window = second year
    full_warming = np.linspace(0.0, 3.0, n_months_full)

    pattern = PatternScalingResult(
        monthly_prediction=xr.DataArray(np.zeros(12), dims=["month"]),
        monthly_warming=full_warming[start_idx:end_idx],
        em_data=None,
        conc_data=None,
        full_monthly_warming=full_warming,
        base_year=2000,
        start_month_idx=start_idx,
        end_month_idx=end_idx,
    )
    interface._get_or_compute_pattern_scaling = MagicMock(return_value=pattern)

    full_pcs = np.arange(3 * n_months_full * 4).reshape(3, n_months_full, 4)
    interface.noise_models["pr"].generate_stochastic_pcs.return_value = full_pcs

    gen_inputs = interface._prepare_generation(
        "pr", "ssp245", 2001, 2001, n_realizations=3, verbose=False
    )

    assert isinstance(gen_inputs, GenerationInputs)
    # PCs generated over the FULL trajectory (length 36), not the window.
    call_args, _ = interface.noise_models["pr"].generate_stochastic_pcs.call_args
    assert len(call_args[0]) == n_months_full
    # Returned PCs are sliced to the output window.
    assert gen_inputs.stochastic_pcs.shape == (3, end_idx - start_idx, 4)
    assert np.array_equal(gen_inputs.stochastic_pcs, full_pcs[:, start_idx:end_idx, :])


def test_prepare_generation_normalizes_2d_pcs(interface_factory):
    """A 2D (single-realization) PC array is promoted to a leading realization axis."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    _set_trained(interface, ["pr"])

    pattern = PatternScalingResult(
        monthly_prediction=xr.DataArray(np.zeros(12), dims=["month"]),
        monthly_warming=np.zeros(12),
        em_data=None,
        conc_data=None,
        full_monthly_warming=np.zeros(24),
        base_year=2000,
        start_month_idx=0,
        end_month_idx=12,
    )
    interface._get_or_compute_pattern_scaling = MagicMock(return_value=pattern)
    interface.noise_models["pr"].generate_stochastic_pcs.return_value = np.zeros(
        (24, 4)
    )

    gen_inputs = interface._prepare_generation(
        "pr", "ssp245", 2000, 2000, n_realizations=1, verbose=False
    )

    assert gen_inputs.stochastic_pcs.shape == (1, 12, 4)


def test_prepare_generation_no_noise_skips_pcs(interface_factory):
    """With include_noise=False no PCs are generated and the field is None."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    _set_trained(interface, ["pr"])

    pattern = PatternScalingResult(
        monthly_prediction=xr.DataArray(np.zeros(12), dims=["month"]),
        monthly_warming=np.zeros(12),
        em_data=None,
        conc_data=None,
        full_monthly_warming=np.zeros(24),
        base_year=2000,
        start_month_idx=0,
        end_month_idx=12,
    )
    interface._get_or_compute_pattern_scaling = MagicMock(return_value=pattern)

    gen_inputs = interface._prepare_generation(
        "pr", "ssp245", 2000, 2000, n_realizations=5, include_noise=False, verbose=False
    )

    assert gen_inputs.stochastic_pcs is None
    interface.noise_models["pr"].generate_stochastic_pcs.assert_not_called()


def test_generate_gridded_slice_no_noise_reduces_time(interface_factory):
    """Without noise the slice is the time-mean of the base pattern, no noise calls."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    noise_model = MagicMock()

    monthly_prediction = xr.DataArray(
        np.arange(24 * 2 * 2, dtype=float).reshape(24, 2, 2),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(24), "lat": [0, 1], "lon": [0, 1]},
    )

    result = interface._generate_gridded_slice(
        monthly_prediction,
        np.zeros(24),
        noise_model,
        stochastic_pcs=None,
        start_idx=0,
        end_idx=12,
        include_noise=False,
        reduce_time=True,
    )

    noise_model.generate_realization.assert_not_called()
    assert result.dims == ("realization", "lat", "lon")
    assert result.sizes["realization"] == 1
    expected = monthly_prediction.isel(month=slice(0, 12)).mean(dim="month")
    assert np.allclose(result.isel(realization=0).values, expected.values)


def test_generate_gridded_slice_passes_sliced_pcs(interface_factory):
    """With noise the window-sliced PCs and base climatology are forwarded."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    noise_model = MagicMock()

    monthly_prediction = xr.DataArray(
        np.zeros((24, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(24), "lat": [0, 1], "lon": [0, 1]},
    )
    noise_model.generate_realization.return_value = [
        xr.DataArray(
            np.zeros((12, 2, 2)),
            dims=["month", "lat", "lon"],
            coords={"month": np.arange(12), "lat": [0, 1], "lon": [0, 1]},
        )
        for _ in range(2)
    ]

    stochastic_pcs = np.arange(2 * 24 * 4).reshape(2, 24, 4)

    result = interface._generate_gridded_slice(
        monthly_prediction,
        np.zeros(24),
        noise_model,
        stochastic_pcs=stochastic_pcs,
        start_idx=12,
        end_idx=24,
        include_noise=True,
        reduce_time=False,
    )

    _, call_kwargs = noise_model.generate_realization.call_args
    # PCs are sliced to the requested window before being passed on.
    assert np.array_equal(call_kwargs["stochastic_pcs"], stochastic_pcs[:, 12:24, :])
    assert call_kwargs["noise_only"] is True
    # Monthly output retains the month axis and both realizations.
    assert result.sizes["realization"] == 2
    assert "month" in result.dims


def test_apply_gridded_transform_drops_singleton_ens_dim(interface_factory):
    """The (lat, lon) baseline must not append a spurious axis to the ensemble.

    The CMIP6 data getter adds a singleton ``ens`` dimension to its fields. When
    that baseline is added to the generated ensemble it must be reduced to its
    spatial grid first, otherwise xarray broadcasting produces a 5D array that the
    per-gridpoint transform rejects. This is a regression test for that bug.
    """
    interface, _ = interface_factory(model="TestModel", variables=("pr",))

    rng = np.random.default_rng(0)
    ensemble = xr.DataArray(
        rng.normal(0.0, 1e-6, size=(2, 12, 2, 2)),
        dims=["realization", "month", "lat", "lon"],
        coords={
            "realization": [0, 1],
            "month": np.arange(12),
            "lat": [0, 1],
            "lon": [0, 1],
        },
    )
    # Baseline carries a singleton ``ens`` dim as produced by the data getter.
    pr_baseline_field = xr.DataArray(
        rng.uniform(1e-5, 2e-5, size=(1, 2, 2)),
        dims=["ens", "lat", "lon"],
        coords={"ens": [1], "lat": [0, 1], "lon": [0, 1]},
    )

    target_ref = rng.uniform(1e-5, 3e-5, size=(24, 2, 2))
    target_params = fit_distribution_parameters_3d(target_ref, "gamma")

    config = VariableTransformConfig(
        "pr",
        "gamma",
        "positivity",
        fit_3d_func=fit_distribution_parameters_3d,
        apply_func=apply_distribution_transform,
    )

    result = interface._apply_gridded_transform(
        ensemble, config, target_params, pr_baseline_field
    )

    # Dimensions are preserved (no spurious ``ens`` axis) ...
    assert result.dims == ("realization", "month", "lat", "lon")
    assert result.shape == (2, 12, 2, 2)
    # ... and the gamma transform guarantees non-negative precipitation.
    assert np.all(result.values >= 0)


def test_tabids_are_extended_when_tas_is_not_requested():
    """A user-supplied tabid list must stay aligned with the implicit 'tas' field."""
    with patch("meteor.meteor_interface.Cmip6MeteorDataGetter") as mock_getter_class:
        MeteorInterface(
            model="TestModel",
            variables=["pr"],
            cache_dir="/tmp/test",
            data_getter_kwargs={"tabids": "Amon"},
        )

    _, call_kwargs = mock_getter_class.call_args
    assert call_kwargs["flds"] == ["pr", "tas"]
    # One tabid per field, so the extra 'tas' request gets its own entry.
    assert call_kwargs["tabids"] == ["Amon", "Amon"]


def test_generate_ensemble_outputs_attaches_crop_impacts(interface_factory):
    """Crop yields depend on several variables, so they live on the EnsembleOutput."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    interface._generate_timeseries = MagicMock(
        return_value={"global": np.zeros((1, 12))}
    )
    crop_impacts = {"maize": {"global": np.ones(3)}}
    interface._apply_crop_yields = MagicMock(return_value=crop_impacts)

    ensemble = interface.generate_ensemble_outputs(
        scenario="ssp245",
        start_year=2020,
        end_year=2022,
        n_realizations=1,
        timeseries=["global"],
        impacts={"crop_yield": {"crops": ["maize"]}},
        verbose=False,
        nystart=1750,
        emstart=2200,
        nyend=2120,
        conc_run=True,
    )

    assert ensemble.crop_impacts == crop_impacts
    # The requested time series aggregations are forwarded to the crop emulator.
    _, call_kwargs = interface._apply_crop_yields.call_args
    assert call_kwargs["timeseries_keys"] == ["global"]
    expected_options = {
        "nystart": 1750,
        "emstart": 2200,
        "nyend": 2120,
        "conc_run": True,
    }
    assert call_kwargs["scm_options"] == expected_options
    assert (
        interface._generate_timeseries.call_args.kwargs["scm_options"]
        == expected_options
    )


def test_generate_ensemble_outputs_shares_scm_settings(interface_factory):
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])
    interface._prepare_generation = MagicMock(return_value=MagicMock())
    interface._generate_timeseries = MagicMock(return_value={})
    interface._generate_gridded = MagicMock(return_value={})
    options = {"nystart": 1750, "emstart": 2200, "nyend": 2120, "conc_run": True}

    ensemble = interface.generate_ensemble_outputs(
        "ssp245",
        2100,
        2110,
        timeseries=["global"],
        gridded={"annual": [2100]},
        include_noise=False,
        verbose=False,
        **options,
    )

    for method in (
        interface._prepare_generation,
        interface._generate_timeseries,
        interface._generate_gridded,
    ):
        assert method.call_args.kwargs["scm_options"] == options
    assert ensemble.metadata["year_range"] == "2100-2110"


def test_crop_predictions_use_resolved_scm_settings(interface_factory):
    interface, getter = interface_factory(model="TestModel", variables=("tas", "pr"))
    _set_trained(interface, ["tas", "pr"])
    data = pd.DataFrame({"CO2": 1.0}, index=np.arange(1950, 2121))
    times = pd.date_range("1950-01-01", periods=161, freq="YS")
    annual = xr.DataArray(
        np.zeros((161, 1, 1)),
        dims=["time", "lat", "lon"],
        coords={"time": times, "lat": [0.0], "lon": [0.0]},
    )
    for variable in ("tas", "pr"):
        interface.pattern_models[
            variable
        ].predict_from_combined_experiment.return_value = {variable: annual}
    getter.make_meteor_training_data.side_effect = RuntimeError(
        "stop after predictions"
    )
    options = {"nystart": 1950, "emstart": 2200, "nyend": None, "conc_run": True}

    with (
        patch("meteor.impacts.ggcm.downloader.GgcmDownloader"),
        patch(
            "meteor.impacts.ggcm.baseline.load_agmerra_baseline",
            return_value=(None, None),
        ),
        pytest.raises(RuntimeError, match="stop after predictions"),
    ):
        interface._apply_crop_yields(
            {"emissions": data, "concentrations": data},
            2105,
            2110,
            {},
            verbose=False,
            scm_options=options,
        )

    options["nyend"] = 2110
    for variable in ("tas", "pr"):
        interface.pattern_models[
            variable
        ].predict_from_combined_experiment.assert_called_once_with(
            data, data, [variable], **options
        )


def _yearly_field(values):
    """Uniform yearly fields from 1950 on a global 10-degree grid."""
    values = np.asarray(values, dtype=float).reshape(-1, 1, 1)
    return xr.DataArray(
        np.broadcast_to(values, (len(values), 19, 36)),
        dims=["time", "lat", "lon"],
        coords={
            "time": pd.date_range("1950-01-01", periods=len(values), freq="YS"),
            "lat": np.linspace(-90, 90, 19),
            "lon": np.arange(0.0, 360.0, 10.0),
        },
    )


def _run_crops(
    interface_factory,
    bias,
    start_year,
    end_year,
    yields=None,
    coefficients=None,
    area=None,
    keys=None,
    custom_regions=None,
    **options,
):
    """Crop yields for an ESM with a given bias, and the calls to the emulator."""
    interface, getter = interface_factory(model="TestModel", variables=("tas", "pr"))
    _set_trained(interface, ["tas", "pr"])
    data = pd.DataFrame({"CO2": 400.0}, index=np.arange(1950, 2121))
    nyend = max(end_year, 2010)
    years = np.arange(1950, nyend + 1)

    # tas warms by 0.02 K a year; pr grows by 0.1% of its control value a year
    control_pr = 3e-5 * (1 + bias / 10)
    changes = {"tas": 0.02 * (years - 1950), "pr": 1e-3 * control_pr * (years - 1950)}
    for variable, change in changes.items():
        interface.pattern_models[
            variable
        ].predict_from_combined_experiment.return_value = {
            variable: _yearly_field(change)
        }
    getter.make_meteor_training_data.return_value = xr.Dataset(
        {"tas": _yearly_field([288.0 + bias]), "pr": _yearly_field([control_pr])}
    )
    ones = np.ones((360, 720))
    observed = 15.0 * ones, 800.0 * ones

    with (
        patch("meteor.impacts.ggcm.downloader.GgcmDownloader"),
        patch(
            "meteor.impacts.ggcm.coefficients.load_coefficients",
            return_value=ones[None] if coefficients is None else coefficients,
        ),
        patch(
            "meteor.impacts.ggcm.baseline.load_agmerra_baseline", return_value=observed
        ),
        patch(
            "meteor.impacts.ggcm.baseline.load_crop_area",
            return_value=ones if area is None else area,
        ),
        patch(
            "meteor.impacts.ggcm.coefficients.get_yields",
            return_value=(ones if yields is None else yields, None, None),
        ) as get_yields,
    ):
        result = interface._apply_crop_yields(
            {"emissions": data, "concentrations": data},
            start_year,
            end_year,
            {},
            timeseries_keys=keys,
            custom_regions=custom_regions,
            verbose=False,
            scm_options={
                "nystart": 1950,
                "nyend": end_year,
                "conc_run": True,
                **options,
            },
        )
    return result, get_yields.call_args_list


def _crop_inputs(*args, **kwargs):
    """Climate that reaches the crop emulator."""
    _, calls = _run_crops(*args, **kwargs)
    return [np.stack([call.args[i] for call in calls]) for i in (2, 3)]


def test_crop_inputs_start_from_the_observed_climate(interface_factory):
    tas, pr = _crop_inputs(interface_factory, 0.0, 1980, 2020)

    # Observed climate on average over 1980-2010, in every cell
    np.testing.assert_allclose(tas[:31].mean(0), 15.0, atol=1e-6)
    np.testing.assert_allclose(pr[:31].mean(0), 800.0, rtol=1e-6)
    # Then METEOR's change: 25 years past the middle of the baseline
    np.testing.assert_allclose(tas[-1], 15.0 + 0.02 * 25, atol=1e-6)
    np.testing.assert_allclose(pr[-1], 800.0 * 1.070 / 1.045, rtol=1e-6)


def test_crop_inputs_ignore_the_esm_bias(interface_factory):
    unbiased = _crop_inputs(interface_factory, 0.0, 2015, 2020)
    biased = _crop_inputs(interface_factory, 3.0, 2015, 2020)

    np.testing.assert_allclose(biased, unbiased, rtol=1e-6)


def test_crop_yields_run_through_the_baseline_years(interface_factory):
    # Ends before 2010, so the run is extended to cover the baseline
    tas, _ = _crop_inputs(interface_factory, 0.0, 1960, 1965)
    np.testing.assert_allclose(tas[0], 15.0 - 0.02 * 35, atol=1e-6)

    with pytest.raises(ValueError, match="1980 or earlier"):
        _crop_inputs(interface_factory, 0.0, 2015, 2020, nystart=2000)


def _crop_cell(lat, lon):
    """Index of the 0.5-degree crop grid cell centred on a point."""
    return int((89.75 - lat) * 2), int((lon + 179.75) * 2)


def test_crop_yields_are_averaged_over_cropland(interface_factory):
    # Two cropped cells in South Asia, one of them three times larger, and one
    # in West Africa that the crop model did not simulate
    south, north, africa = (
        _crop_cell(15.25, 77.25),
        _crop_cell(25.25, 77.25),
        _crop_cell(10.25, 0.25),
    )
    area, coefficients = np.zeros((360, 720)), np.ones((1, 360, 720))
    area[south], area[north], area[africa] = 3e4, 1e4, 5e4
    coefficients[0][africa] = 0.0
    yields = np.full((360, 720), 9.0)
    yields[south], yields[north], yields[africa] = 2.0, 6.0, np.nan

    result, _ = _run_crops(
        interface_factory,
        0.0,
        2015,
        2016,
        yields=yields,
        coefficients=coefficients,
        area=area,
        keys=[
            "global",
            "regional:SAS",
            "regional:WAF",
            "regional:custom:india",
            "point:15.25,77.25",
            "point:0.25,0.25",
        ],
        custom_regions={"india": {"lat": (5, 30), "lon": (70, 90)}},
    )

    result = {key: values[0] for key, values in result["maize"].items()}
    for key in ("global", "regional:SAS", "regional:custom:india"):
        assert result[key] == pytest.approx(3.0)
    assert np.isnan(result["regional:WAF"])
    # Points give the cell itself, cropped or not
    assert result["point:15.25,77.25"] == pytest.approx(2.0)
    assert result["point:0.25,0.25"] == pytest.approx(9.0)


def test_pattern_scaling_custom_scenario_uses_actual_years(interface_factory):
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    years = list(range(1950, 2121))
    em_data = pd.DataFrame({"CO2": np.zeros(len(years))}, index=years)
    conc_data = pd.DataFrame({"CO2": np.zeros(len(years))}, index=years)
    original_emissions = em_data.copy()
    original_concentrations = conc_data.copy()

    annual_prediction = xr.DataArray(
        np.zeros(161),
        dims=["time"],
        coords={"time": pd.date_range("1950-01-01", periods=161, freq="YS")},
    )
    interface.pattern_models["tas"].predict_from_combined_experiment.return_value = {
        "tas": annual_prediction
    }
    interface.pattern_models["tas"].to_monthly.return_value = xr.DataArray(
        np.zeros(161 * 12), dims=["month"], coords={"month": np.arange(161 * 12)}
    )

    with (
        patch(
            "meteor.meteor_interface.parse_scenario_input",
            return_value={
                "type": "custom",
                "name": "my_scenario",
                "emissions": "em.txt",
                "concentrations": "conc.txt",
            },
        ),
        patch(
            "meteor.meteor_interface.load_emissions_concentrations",
            return_value=(em_data, conc_data),
        ),
        patch(
            "meteor.meteor_interface.global_mean",
            return_value=xr.DataArray(np.zeros(161 * 12), dims=["month"]),
        ),
    ):
        pattern = interface._get_or_compute_pattern_scaling(
            "tas",
            {"emissions": "em.txt"},
            start_year=2105,
            end_year=2110,
            verbose=False,
            scm_options={"conc_run": True, "emstart": 2200},
        )

    assert pattern.base_year == 1950
    assert pattern.start_month_idx == (2105 - 1950) * 12
    assert pattern.end_month_idx == (2111 - 1950) * 12
    assert pattern.monthly_prediction.sizes["month"] == 6 * 12
    pd.testing.assert_frame_equal(em_data, original_emissions)
    pd.testing.assert_frame_equal(conc_data, original_concentrations)
    interface.pattern_models[
        "tas"
    ].predict_from_combined_experiment.assert_called_once_with(
        em_data,
        conc_data,
        ["tas"],
        nystart=1950,
        emstart=2200,
        nyend=2110,
        conc_run=True,
    )


@pytest.mark.parametrize(
    "start_year,end_year,options,match",
    [
        (1949, 2050, {}, "before nystart"),
        (2051, 2050, {}, "start_year must"),
        (2000, 2121, {}, "missing required years"),
        (2000, 2100, {"nyend": 2099}, "after nyend"),
    ],
)
def test_resolve_scm_options_rejects_missing_coverage(
    start_year, end_year, options, match
):
    data = pd.DataFrame({"CO2": 1.0}, index=np.arange(1950, 2121))
    with pytest.raises(ValueError, match=match):
        _resolve_scm_options(data, data, start_year, end_year, options)


def test_resolve_scm_options_uses_common_coverage():
    emissions = pd.DataFrame(index=np.arange(1950, 2081))
    concentrations = pd.DataFrame(index=np.arange(1950, 2061))
    options = _resolve_scm_options(emissions, concentrations, 2000, 2050)
    assert options == {
        "nystart": 1950,
        "emstart": 2050,
        "nyend": 2060,
        "conc_run": False,
    }


def test_prediction_rejects_incomplete_annual_years():
    prediction = xr.DataArray(np.zeros(2), dims=["year"], coords={"year": [2000, 2002]})
    with pytest.raises(ValueError, match="does not cover the resolved SCM years"):
        _validate_prediction_years(prediction, {"nystart": 2000, "nyend": 2002})


def _annual_field(values, years):
    """Single-gridpoint annual field so the real global_mean can be used."""
    return xr.DataArray(
        np.array(values, dtype=float).reshape(len(years), 1, 1),
        dims=["year", "lat", "lon"],
        coords={"year": years, "lat": [0.0], "lon": [0.0]},
    )


def test_timeseries_scaling_uses_tas_pattern_for_other_variables(interface_factory):
    """Non-temperature variables are scaled by the *temperature* response ratio."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    _set_trained(interface, ["pr"])
    interface.pattern_models["tas"] = MagicMock()
    interface.pattern_models["tas"].predict_from_combined_experiment.return_value = {
        "tas": _annual_field([1.0, 2.0], [0, 1])
    }

    annual_prediction = _annual_field([1.0, 3.0], [0, 1])
    temp_scaling_ts = xr.DataArray([0.0, 2.0], dims=["year"], coords={"year": [0, 1]})

    scm_options = {"nystart": 0, "emstart": 100, "nyend": 1, "conc_run": True}
    with np.errstate(divide="raise", invalid="raise"):
        scaled = interface._compute_timeseries_scaling(
            "pr",
            annual_prediction,
            0,
            "em",
            "conc",
            temp_scaling_ts,
            scm_options=scm_options,
        )

    interface.pattern_models[
        "tas"
    ].predict_from_combined_experiment.assert_called_once_with(
        "em", "conc", ["tas"], **scm_options
    )
    # Target warming is 2x the predicted tas anomaly, so the pr anomaly doubles.
    print(scaled.values.shape)
    assert np.isclose(scaled.values[0, 0, 0], 1.0)
    assert np.isclose(scaled.values[0, 0, 1], 5.0)


def test_timeseries_scaling_extends_shorter_scaling_input(interface_factory):
    """A scaling series shorter than the prediction is extended, not rejected."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    annual_prediction = _annual_field([1.0, 2.0, 3.0], [0, 1, 2])
    temp_scaling_ts = xr.DataArray([0.0, 2.0], dims=["year"], coords={"year": [0, 1]})

    scaled = interface._compute_timeseries_scaling(
        "tas", annual_prediction, 0, "em", "conc", temp_scaling_ts
    )

    assert scaled.sizes["year"] == 3
    assert np.isclose(scaled.values[0, 0, 1], 3.0)
    # Year 2 has no scaling input, so it falls back to the unscaled prediction.
    assert np.isclose(scaled.values[0, 0, 2], 3.0)


def test_timeseries_scaling_aligns_equal_length_series_by_year(interface_factory):
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])
    annual_prediction = _annual_field([1.0, 2.0], [1750, 1751])
    temp_scaling_ts = xr.DataArray(
        [10.0, 20.0], dims=["year"], coords={"year": [1751, 1752]}
    )

    scaled = interface._compute_timeseries_scaling(
        "tas", annual_prediction, 1750, "em", "conc", temp_scaling_ts
    )

    np.testing.assert_allclose(scaled.values.ravel(), [1.0, 10.0])


def _composite_dataset(variable, n_months, values=None, start_year_attr=None):
    """Minimal (month, lat, lon) composite as returned by the data getter."""
    if values is None:
        values = np.broadcast_to(
            np.arange(n_months, dtype=float)[:, None, None], (n_months, 2, 2)
        )
    data = xr.DataArray(
        np.array(values, dtype=float) * np.ones((n_months, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(n_months), "lat": [0.0, 45.0], "lon": [0.0, 180.0]},
    )
    if start_year_attr is not None:
        data.attrs["start_year"] = start_year_attr
    return xr.Dataset({variable: data})


def _composite_side_effect(variable, n_months, start_year_attr=None):
    def _side_effect(exps, _model, monthly=True):
        if "piControl" in exps:
            return _composite_dataset(variable, n_months, values=1.0)
        return _composite_dataset(variable, n_months, start_year_attr=start_year_attr)

    return _side_effect


def test_load_transform_reference_tas_converts_to_anomalies(interface_factory):
    """tas reference data is returned as anomalies and has no pr baseline field."""
    interface, mock_getter = interface_factory(model="TestModel", variables=("tas",))
    mock_getter.make_meteor_training_data_composite.side_effect = (
        _composite_side_effect("tas", 24)
    )

    ssp_data, pr_first_year_mean = interface._load_transform_reference(
        "tas", 2000, 2001, verbose=False
    )

    assert pr_first_year_mean is None
    # piControl is a flat 1.0 field, so the anomaly is the raw month index minus 1.
    assert np.allclose(ssp_data.values[:, 0, 0], np.arange(24) - 1.0)


def test_load_transform_reference_pr_uses_declared_start_year(interface_factory):
    """A composite that declares its start year is sliced directly from it."""
    interface, mock_getter = interface_factory(model="TestModel", variables=("pr",))
    mock_getter.make_meteor_training_data_composite.side_effect = (
        _composite_side_effect("pr", 240, start_year_attr=2000)
    )

    ssp_data, pr_first_year_mean = interface._load_transform_reference(
        "pr", 2005, 2010, verbose=False
    )
    print(ssp_data.start_year)
    # 2005-2010 inclusive, starting 60 months into the composite.
    print(ssp_data.sizes)
    assert ssp_data.sizes["month"] == 72
    print(pr_first_year_mean)
    assert np.isclose(float(pr_first_year_mean.values[0, 0]), np.arange(60, 72).mean())


def test_load_transform_reference_pr_assumes_1850_without_a_start_year(
    interface_factory,
):
    """Without a declared start year the composite starts in 1850, as CMIP6
    historical runs do, whatever its length."""
    interface, mock_getter = interface_factory(model="TestModel", variables=("pr",))
    mock_getter.make_meteor_training_data_composite.side_effect = (
        _composite_side_effect("pr", (2100 - 1850 + 1) * 12)
    )

    ssp_data, pr_first_year_mean = interface._load_transform_reference(
        "pr", 2000, 2010, verbose=False
    )

    assert ssp_data.sizes["month"] == 132
    first = (2000 - 1850) * 12
    assert np.isclose(
        float(pr_first_year_mean.values[0, 0]), np.arange(first, first + 12).mean()
    )


def test_load_transform_reference_pr_rejects_a_composite_ending_early(
    interface_factory,
):
    """A scenario run ending in 2099 is an error for a window to 2100, rather
    than read as 1851-2100 and shifted a year."""
    interface, mock_getter = interface_factory(model="TestModel", variables=("pr",))
    mock_getter.make_meteor_training_data_composite.side_effect = (
        _composite_side_effect("pr", (2099 - 1850 + 1) * 12)
    )

    with pytest.raises(ValueError, match="beyond the composite data end year"):
        interface._load_transform_reference("pr", 2015, 2100, verbose=False)


def test_load_transform_reference_pr_rejects_out_of_range_window(interface_factory):
    """Requesting years outside the composite is an error, not a silent clip."""
    interface, mock_getter = interface_factory(model="TestModel", variables=("pr",))
    mock_getter.make_meteor_training_data_composite.side_effect = (
        _composite_side_effect("pr", 240, start_year_attr=2000)
    )

    with pytest.raises(ValueError, match="before the composite data start year"):
        interface._load_transform_reference("pr", 1990, 2010, verbose=False)

    with pytest.raises(ValueError, match="beyond the composite data end year"):
        interface._load_transform_reference("pr", 2005, 2025, verbose=False)


def _timeseries_gen_inputs(n_months=24, n_realizations=2):
    monthly_prediction = xr.DataArray(
        np.arange(n_months * 3 * 4, dtype=float).reshape(n_months, 3, 4),
        dims=["month", "lat", "lon"],
        coords={
            "month": np.arange(n_months),
            "lat": [-45.0, 0.0, 45.0],
            "lon": [0.0, 90.0, 180.0, 270.0],
        },
    )
    return GenerationInputs(
        pattern=PatternScalingResult(
            monthly_prediction=monthly_prediction,
            monthly_warming=np.zeros(n_months),
            em_data=None,
            conc_data=None,
            full_monthly_warming=np.zeros(n_months),
            base_year=2000,
            start_month_idx=0,
            end_month_idx=n_months,
        ),
        stochastic_pcs=np.zeros((n_realizations, n_months, 3)),
    )


def test_generate_timeseries_custom_region_and_point_with_noise(interface_factory):
    """Custom-region and point aggregations produce (n_realizations, n_months)."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])
    interface.noise_models["tas"].generate_regional_mean_realizations.return_value = (
        xr.DataArray(np.zeros((2, 24)), dims=["realization", "month"])
    )

    results = interface._generate_timeseries(
        "tas",
        "ssp245",
        2000,
        2001,
        2,
        ["regional:custom:nordic", "point:0.0,90.0"],
        gen_inputs=_timeseries_gen_inputs(),
        custom_regions={"nordic": {"lat": (0.0, 90.0), "lon": (0.0, 180.0)}},
        include_noise=True,
        verbose=False,
    )

    assert results["regional:custom:nordic"].shape == (2, 24)
    assert results["point:0.0,90.0"].shape == (2, 24)

    calls = interface.noise_models[
        "tas"
    ].generate_regional_mean_realizations.call_args_list
    # There are no EOFs for custom regions, so global noise is used as a proxy.
    assert calls[0].kwargs["region"] == "global"
    # Point aggregations request noise at the requested coordinates instead.
    assert (calls[1].kwargs["lat"], calls[1].kwargs["lon"]) == (0.0, 90.0)


def test_generate_timeseries_climatology_only_skips_noise_model(interface_factory):
    """Without noise every aggregation returns the forced response with shape (1, t)."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    with patch(
        "meteor.meteor_interface.regional_mean",
        return_value=xr.DataArray(np.zeros(24), dims=["month"]),
    ):
        results = interface._generate_timeseries(
            "tas",
            "ssp245",
            2000,
            2001,
            5,
            ["global", "regional:NEU", "regional:custom:nordic", "point:0.0,90.0"],
            gen_inputs=_timeseries_gen_inputs(),
            custom_regions={"nordic": {"lat": (0.0, 90.0), "lon": (0.0, 180.0)}},
            include_noise=False,
            verbose=False,
        )

    interface.noise_models[
        "tas"
    ].generate_regional_mean_realizations.assert_not_called()
    assert all(array.shape == (1, 24) for array in results.values())


def test_generate_timeseries_unknown_custom_region_raises(interface_factory):
    """A custom region name must be resolvable against custom_regions."""
    interface, _ = interface_factory(model="TestModel", variables=("tas",))
    _set_trained(interface, ["tas"])

    with pytest.raises(ValueError, match="not found in custom_regions"):
        interface._generate_timeseries(
            "tas",
            "ssp245",
            2000,
            2001,
            1,
            ["regional:custom:nordic"],
            gen_inputs=_timeseries_gen_inputs(),
            custom_regions=None,
            include_noise=False,
            verbose=False,
        )


def test_generate_gridded_slice_wraps_single_realization(interface_factory):
    """Noise models returning a bare DataArray are normalised to a one-member list."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))
    noise_model = MagicMock()

    monthly_prediction = xr.DataArray(
        np.zeros((24, 2, 2)),
        dims=["month", "lat", "lon"],
        coords={"month": np.arange(24), "lat": [0, 1], "lon": [0, 1]},
    )
    single_realization = monthly_prediction.isel(month=slice(0, 12))
    noise_model.generate_realization.return_value = single_realization

    transformed = xr.DataArray(
        np.ones((1, 12, 2, 2)),
        dims=["realization", "month", "lat", "lon"],
        coords={
            "realization": [0],
            "month": np.arange(12),
            "lat": [0, 1],
            "lon": [0, 1],
        },
    )
    interface._apply_gridded_transform = MagicMock(return_value=transformed)

    result = interface._generate_gridded_slice(
        monthly_prediction,
        np.zeros(24),
        noise_model,
        stochastic_pcs=np.zeros((1, 24, 3)),
        start_idx=0,
        end_idx=12,
        include_noise=True,
        reduce_time=True,
        transform_config=VariableTransformConfig("pr", "gamma", "positivity"),
    )

    interface._apply_gridded_transform.assert_called_once()
    assert result.dims == ("realization", "lat", "lon")
    assert result.sizes["realization"] == 1


def test_apply_gridded_transform_baseline_variants(interface_factory):
    """The baseline is optional, and a plain (lat, lon) baseline needs no reduction."""
    interface, _ = interface_factory(model="TestModel", variables=("pr",))

    ensemble = xr.DataArray(
        np.random.default_rng(0).normal(0.0, 1e-6, size=(2, 12, 2, 2)),
        dims=["realization", "month", "lat", "lon"],
        coords={
            "realization": [0, 1],
            "month": np.arange(12),
            "lat": [0, 1],
            "lon": [0, 1],
        },
    )
    target_params = fit_distribution_parameters_3d(
        np.random.default_rng(1).uniform(1e-5, 3e-5, size=(24, 2, 2)), "gamma"
    )
    config = VariableTransformConfig(
        "pr",
        "gamma",
        "positivity",
        fit_3d_func=fit_distribution_parameters_3d,
        apply_func=apply_distribution_transform,
    )

    without_baseline = interface._apply_gridded_transform(
        ensemble, config, target_params, None
    )
    plain_baseline = xr.DataArray(
        np.full((2, 2), 1e-5),
        dims=["lat", "lon"],
        coords={"lat": [0, 1], "lon": [0, 1]},
    )
    with_baseline = interface._apply_gridded_transform(
        ensemble, config, target_params, plain_baseline
    )

    assert without_baseline.dims == ("realization", "month", "lat", "lon")
    assert with_baseline.dims == ("realization", "month", "lat", "lon")
    assert np.all(without_baseline.values >= 0)
    assert np.all(with_baseline.values >= 0)


def _picontrol_getter(mock_interface, value=288.0):
    picontrol = xr.DataArray(
        np.full((24, 3, 4), value),
        dims=["month", "lat", "lon"],
        coords={
            "month": np.arange(24),
            "lat": [-45.0, 0.0, 45.0],
            "lon": [0.0, 90.0, 180.0, 270.0],
        },
    )
    mock_interface.data_getter.make_meteor_training_data = MagicMock(
        return_value={"tas": picontrol}
    )


def test_apply_impacts_requires_a_base_temperature(mock_interface):
    """Degree days are undefined without an hdd_base or cdd_base."""
    var_output = VariableOutput("tas")
    var_output.timeseries = {"global": np.zeros((1, 24))}

    with pytest.raises(ValueError, match="hdd_base"):
        mock_interface._apply_impacts(
            var_output, "tas", {"degree_days": {}}, verbose=False
        )


def test_apply_impacts_custom_region_and_point_baselines(mock_interface):
    """Each aggregation type gets its own piControl baseline before degree days."""
    _picontrol_getter(mock_interface)

    var_output = VariableOutput("tas")
    var_output.timeseries = {
        "regional:custom:nordic": np.zeros((2, 24)),
        "point:0.0,90.0": np.zeros((2, 24)),
    }

    impacts = mock_interface._apply_impacts(
        var_output,
        "tas",
        {"degree_days": {"hdd_base": 18.0}},
        custom_regions={"nordic": {"lat": (0.0, 90.0), "lon": (0.0, 180.0)}},
        verbose=False,
    )

    assert set(impacts["hdd"]) == {"regional:custom:nordic", "point:0.0,90.0"}
    assert impacts["hdd"]["point:0.0,90.0"].shape[0] == 2
    assert impacts["cdd"]["regional:custom:nordic"].shape[0] == 2
    # Labelled, so a file written from them says which axis is which.
    assert impacts["hdd"]["point:0.0,90.0"].dims == ("realization", "year")


def test_apply_impacts_rejects_unusable_aggregation_keys(mock_interface):
    """Unknown keys, and custom regions without a definition, are errors."""
    _picontrol_getter(mock_interface)

    var_output = VariableOutput("tas")
    var_output.timeseries = {"regional:custom:nordic": np.zeros((1, 24))}
    with pytest.raises(ValueError, match="not found in custom_regions"):
        mock_interface._apply_impacts(
            var_output,
            "tas",
            {"degree_days": {"cdd_base": 18.0}},
            custom_regions=None,
            verbose=False,
        )

    var_output.timeseries = {"nonsense": np.zeros((1, 24))}
    with pytest.raises(ValueError, match="Unknown aggregation type"):
        mock_interface._apply_impacts(
            var_output, "tas", {"degree_days": {"cdd_base": 18.0}}, verbose=False
        )


def test_months_since():
    """Month-index conversion, including the exclusive-end-bound idiom."""
    assert _months_since(1850, 1850) == 0
    assert _months_since(1851, 1850) == 12
    assert _months_since(2015, 1850) == (2015 - 1850) * 12

    # Years before the origin index negatively rather than clamping; callers
    # bounds-check the result (`if 0 <= s_idx and e_idx <= n_months`).
    assert _months_since(1849, 1850) == -12

    # Passing year + 1 gives the exclusive end bound covering all of `year`,
    # which is how the "+1 to include end year" call sites are written.
    for year, origin in ((2015, 1850), (1850, 1850), (2100, 2015)):
        assert _months_since(year + 1, origin) - _months_since(year, origin) == 12

    # Origin is a real parameter, not incidental: same year, different origins.
    assert _months_since(2015, 1850) != _months_since(2015, 1900)


def test_default_config_pins_weight_eofs():
    """weight_eofs is explicit in the config so train and validate agree.

    It previously rode on train_noise_model_from_cmip6's default and was
    invisible to cache validation, so a cache fitted with the other setting
    was reused silently.
    """
    for variable in ("tas", "pr", "huss"):
        config = _get_default_config(variable)
        assert config["weight_eofs"] is True
        assert config["use_exog"] == "none"


def test_prepare_generation_adds_the_training_scenario_for_a_transform(
    interface_factory,
):
    """pr also needs the forced response its reference data goes with."""
    interface, _ = interface_factory(model="TestModel", variables=("tas", "pr"))
    _set_trained(interface, ["tas", "pr"])
    field = xr.DataArray(np.zeros(12), dims=["month"])
    interface._get_or_compute_pattern_scaling = MagicMock(
        side_effect=lambda *args, **kwargs: _mock_pattern_result(field)
    )

    def prepare(variable, scenario, **kwargs):
        interface._get_or_compute_pattern_scaling.reset_mock()
        out = interface._prepare_generation(
            variable, scenario, 2000, 2000, 1, include_noise=False, **kwargs
        )
        calls = interface._get_or_compute_pattern_scaling.call_args_list
        return out, [call.args[1] for call in calls]

    assert prepare("tas", "ssp585")[0].training_pattern is None

    same, scenarios = prepare("pr", "ssp245")
    assert same.training_pattern is same.pattern
    assert scenarios == ["ssp245"]

    # The public call always passes the options, unset or not.
    unset = {"nystart": None, "emstart": None, "nyend": None, "conc_run": False}
    same = prepare("pr", "ssp245", scm_options=unset)[0]
    assert same.training_pattern is same.pattern

    other, scenarios = prepare("pr", "ssp585")
    assert other.training_pattern is not other.pattern
    assert scenarios == ["ssp585", "ssp245"]

    # A prescribed warming path is not what the reference data followed.
    scaled, scenarios = prepare("pr", "ssp245", temp_scaling_ts=MagicMock())
    assert scaled.training_pattern is not scaled.pattern
    assert scenarios == ["ssp245", "ssp245"]
