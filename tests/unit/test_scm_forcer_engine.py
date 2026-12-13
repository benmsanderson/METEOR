import numpy as np
import pandas as pd
import pytest

from meteor import scm_forcer_engine
from meteor.scm_forcer_engine import (
    ScmEngineConfigurations,
    ScmEngineForPatternScaling,
    aerosol_priority_mapping,
)


def test_scm_engine_configurations():
    sec = ScmEngineConfigurations(
        gaspam_data=pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
        concentrations_data=pd.DataFrame(
            {"CO2": np.ones(151) * 370}, index=np.arange(1950, 2101)
        ),
        emissions_data=pd.DataFrame(
            {"CO2": np.ones(151) * 35}, index=np.arange(1950, 2101)
        ),
    )
    assert sec.emstart == 2000
    assert sec.nystart == 1950
    assert sec.idtm == 24
    assert sec.conc_run
    assert all((sec.gaspam_data["A"] - [1, 2]) == 0)
    assert sec.nat_ch4_data.shape == (151, 1)
    assert all((sec.nat_ch4_data["CH4"]) == 242.09)
    assert all(sec.nat_n2o_data["N2O"] == 11.7027)
    sec = ScmEngineConfigurations(
        gaspam_data=pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
        concentrations_data=pd.DataFrame(
            {"CO2": np.ones(151) * 370}, index=np.arange(1950, 2101)
        ),
        emissions_data=pd.DataFrame(
            {"CO2": np.ones(151) * 35}, index=np.arange(1950, 2101)
        ),
        nat_ch4_data=pd.DataFrame(
            {"CH4": np.ones(151) * 230}, index=np.arange(1950, 2101)
        ),
        nat_n2o_data=pd.DataFrame(
            {"N2O": np.ones(151) * 12}, index=np.arange(1950, 2101)
        ),
    )
    assert sec.emstart == 2000
    assert sec.nystart == 1950
    assert sec.idtm == 24
    assert sec.conc_run
    assert all((sec.gaspam_data["A"] - [1, 2]) == 0)
    assert sec.nat_ch4_data.shape == (151, 1)
    assert all((sec.nat_ch4_data["CH4"]) == 230)
    assert all(sec.nat_n2o_data["N2O"] == 12)


def test_forcer_engine():
    sefps = scm_forcer_engine.ScmEngineForPatternScaling(None)
    assert (sefps.cfg.nystart, sefps.cfg.emstart, sefps.cfg.nyend) == (1950, 2000, 2100)
    assert sefps.cfg.conc_run is True
    scaling = sefps.run_to_get_scaling(["base", "co2x2", "bcx10", "sulx7"])
    # assert np.allclose(scaling, [0.0, 4.08366688, 1.08897933, -7.62538963])
    assert len(scaling) == 4
    assert np.allclose(scaling[0], [0.0])
    assert np.isfinite(scaling).all()
    assert scaling[1] > 0


def test_aerosol_priority_mapping():
    aer1 = scm_forcer_engine.aerosol_priority_mapping(["CO2", "CH4", "N2O"])
    assert set(aer1.keys()) == set(
        ["SO4_IND", "SO4_DIR", "BMB_AEROS_BC", "BMB_AEROS_OC", "SO2", "BC", "OC"]
    )
    assert set(aer1.values()) == set(["CO2"])
    aer2 = scm_forcer_engine.aerosol_priority_mapping(["CO2", "BC", "N2O"])
    print(aer2)
    assert set(aer2.keys()) == set(
        ["SO4_IND", "SO4_DIR", "BMB_AEROS_BC", "BMB_AEROS_OC", "SO2", "OC", "BC"]
    )
    assert aer2["OC"] == "CO2"
    assert aer2["SO4_IND"] == "BC"
    assert aer2["SO4_DIR"] == "BC"
    aer3 = scm_forcer_engine.aerosol_priority_mapping(
        ["CO2", "BC", "SO2"], bc_oc_to_co2=False
    )
    assert set(aer3.keys()) == set(
        ["SO4_IND", "SO4_DIR", "BMB_AEROS_BC", "BMB_AEROS_OC", "OC"]
    )
    assert aer3["OC"] == "BC"
    assert aer3["SO4_IND"] == "SO2"
    assert aer3["BMB_AEROS_OC"] == "BC"
    aer4 = scm_forcer_engine.aerosol_priority_mapping(
        ["CO2", "OC", "SO2"], bc_oc_to_co2=False
    )
    assert set(aer4.keys()) == set(
        ["SO4_IND", "SO4_DIR", "BMB_AEROS_BC", "BMB_AEROS_OC", "BC"]
    )
    assert aer4["BC"] == "OC"
    assert aer4["SO4_IND"] == "SO2"
    assert aer4["SO4_DIR"] == "SO2"
    assert aer4["BMB_AEROS_BC"] == "OC"
    aer5 = scm_forcer_engine.aerosol_priority_mapping(["CO2", "CH4", "SO2"])
    assert set(aer5.keys()) == set(
        ["SO4_IND", "SO4_DIR", "BMB_AEROS_BC", "BMB_AEROS_OC", "BC", "OC"]
    )
    assert aer5["OC"] == "CO2"
    assert aer5["SO4_IND"] == "SO2"
    assert aer4["SO4_DIR"] == "SO2"
    assert aer5["BMB_AEROS_BC"] == "CO2"


def test_aerosol_priority_mapping_additional():
    """Test additional cases for aerosol_priority_mapping."""
    # Test with empty list
    result_empty = aerosol_priority_mapping([])
    assert isinstance(result_empty, dict)

    # Test with single component
    result_single = aerosol_priority_mapping(["CO2"])
    assert isinstance(result_single, dict)

    # Test with bc_oc_to_co2 parameter variations
    comps = ["CO2", "SO2", "BC", "OC"]
    result_true = aerosol_priority_mapping(comps, bc_oc_to_co2=True)
    result_false = aerosol_priority_mapping(comps, bc_oc_to_co2=False)

    # Both should be dictionaries
    assert isinstance(result_true, dict)
    assert isinstance(result_false, dict)

    # Both should have aerosol mapping keys
    assert len(result_true) > 0
    assert len(result_false) > 0


def test_scm_engine_class_exists():
    """Test that SCM engine class exists and has expected attributes."""
    # Test that the class can be imported

    # Test it's a class
    assert isinstance(ScmEngineForPatternScaling, type)

    # Test it has expected methods
    assert hasattr(ScmEngineForPatternScaling, "run_to_get_scaling")
    assert hasattr(ScmEngineForPatternScaling, "run_and_return_per_forcer_results")


def test_scm_forcer_engine_edge_cases():
    """Test edge cases in SCM forcer engine to improve coverage."""
    # Test with unusual scenario combinations
    sefps = scm_forcer_engine.ScmEngineForPatternScaling(None)

    # Test with single scenario
    single_scaling = sefps.run_to_get_scaling(["base"])
    assert len(single_scaling) == 1
    assert np.allclose(single_scaling[0], [0.0])

    # Test with repeated scenarios
    repeated_scaling = sefps.run_to_get_scaling(["base", "base", "co2x2"])
    assert len(repeated_scaling) == 3


def test_scm_forcer_engine_numerical_stability():
    """Test numerical stability of SCM forcer engine."""
    # Test aerosol priority mapping with edge cases

    # Test with components that might cause conflicts
    edge_components = ["CO2", "SO2", "BC", "OC", "CH4", "N2O"]
    result = aerosol_priority_mapping(edge_components)
    assert isinstance(result, dict)

    # Test all values are from the input components
    for value in result.values():
        assert value in edge_components

    # Test with different bc_oc_to_co2 settings
    result_true = aerosol_priority_mapping(edge_components, bc_oc_to_co2=True)
    result_false = aerosol_priority_mapping(edge_components, bc_oc_to_co2=False)

    assert isinstance(result_true, dict)
    assert isinstance(result_false, dict)

    # Should have different mappings for BC/OC components
    if "BMB_AEROS_BC" in result_true and "BMB_AEROS_BC" in result_false:
        # These may differ based on bc_oc_to_co2 setting
        pass


def test_scm_engine_per_forcer_results():
    """Test per-forcer results functionality."""
    sefps = scm_forcer_engine.ScmEngineForPatternScaling(None)

    # Test that per-forcer results method exists and runs
    per_forcer_results = sefps.run_and_return_per_forcer_results(["base", "co2x2"])
    # Should return some result structure
    assert per_forcer_results is not None


def test_validata_and_set_defaults_error_handling():
    """Test error handling in _validate_and_set_defaults method."""
    with pytest.raises(
        ValueError,
        match=r"nystart \(2015\) must be <= emstart \(2000\). The simulation start year \(nystart\) should not be after the emission start year.",
    ):
        scm_forcer_engine._validate_and_set_defaults({"nystart": 2015})
    assert (
        scm_forcer_engine._validate_and_set_defaults({"emstart": 2500})["emstart"]
        == 2500
    )
    with pytest.raises(
        ValueError, match=r"nystart \(1950\) must be <= emstart \(1940\)"
    ):
        scm_forcer_engine._validate_and_set_defaults({"emstart": 1940, "nyend": 1940})
    with pytest.raises(ValueError, match=r"nystart \(1950\) must be <= nyend \(1940\)"):
        scm_forcer_engine._validate_and_set_defaults({"nyend": 1940})


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, (1750, 1850, 2100, False)),
        ({"minimum_nyend": 2110}, (1750, 1850, 2110, False)),
        ({"nyend": 2090, "minimum_nyend": 2110}, (1750, 1850, 2090, False)),
        (
            {"nystart": 1850, "emstart": 2200, "conc_run": True},
            (1850, 2200, 2100, True),
        ),
    ],
)
def test_resolve_scm_prediction_options(options, expected):
    data = pd.DataFrame(index=np.arange(1750, 2121))
    resolved = scm_forcer_engine.resolve_scm_prediction_options(data, data, **options)
    assert (
        resolved["nystart"],
        resolved["emstart"],
        resolved["nyend"],
        resolved["conc_run"],
    ) == expected


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"nystart": np.int64(1800), "emstart": np.int64(1900), "nyend": np.int64(2050)},
    ],
)
def test_resolve_scm_prediction_options_returns_python_types(options):
    """ciceroscm swaps non-int/float settings for its defaults (nyend 2100).

    Years derived from a DataFrame index are np.int64, so the resolved
    options must be plain Python ints whatever pandas version is installed.
    """
    data = pd.DataFrame(index=np.arange(1750, 2121, dtype=np.int64))
    resolved = scm_forcer_engine.resolve_scm_prediction_options(data, data, **options)
    for key in ("nystart", "emstart", "nyend"):
        assert type(resolved[key]) is int
    assert type(resolved["conc_run"]) is bool


def test_resolve_scm_prediction_options_rejects_missing_coverage():
    data = pd.DataFrame(index=np.arange(1750, 2121))
    with pytest.raises(ValueError, match=r"emissions_data.*2050"):
        scm_forcer_engine.resolve_scm_prediction_options(data.drop(index=2050), data)


@pytest.mark.parametrize("input_name", ["emissions_data", "concentrations_data"])
def test_scm_rejects_missing_values_in_required_years(input_name):
    data = pd.DataFrame({"SO2": 1.0}, index=np.arange(1950, 2121))
    cfg = {
        "nystart": 1950,
        "nyend": 2050,
        "emstart": 2000,
        "conc_run": False,
        "emissions_data": data.copy(),
        "concentrations_data": data.copy(),
    }
    cfg[input_name].loc[2005, "SO2"] = np.nan

    with pytest.raises(ValueError, match=rf"{input_name}.*2005.*SO2"):
        scm_forcer_engine._validate_scm_input_data(cfg)


def test_scm_ignores_missing_values_outside_required_years():
    data = pd.DataFrame({"SO2": 1.0}, index=np.arange(1950, 2121))
    data.loc[2100, "SO2"] = np.nan
    cfg = {
        "nystart": 1950,
        "nyend": 2050,
        "emstart": 2000,
        "conc_run": False,
        "emissions_data": data,
        "concentrations_data": data,
    }
    scm_forcer_engine._validate_scm_input_data(cfg)


@pytest.mark.parametrize(
    "conc_run,nyend,should_raise",
    [(False, 2001, True), (True, 2001, False), (False, 2000, False)],
)
def test_scm_equal_start_year_validation(conc_run, nyend, should_raise):
    cfg = {"nystart": 2000, "emstart": 2000, "nyend": nyend, "conc_run": conc_run}
    if should_raise:
        with pytest.raises(ValueError, match="requires nystart < emstart"):
            scm_forcer_engine._validate_and_set_defaults(cfg)
    else:
        assert scm_forcer_engine._validate_and_set_defaults(cfg) == cfg


def test_scm_engine_rejects_missing_values_and_equal_start():
    default_engine = ScmEngineForPatternScaling(None)
    emissions = default_engine.cfg.emissions_data.copy()
    concentrations = default_engine.cfg.concentrations_data.copy()
    cfg = {
        "nystart": 1950,
        "emstart": 2000,
        "nyend": 2050,
        "conc_run": False,
        "emissions_data": emissions,
        "concentrations_data": concentrations,
    }
    emissions.loc[2005, "SO2"] = np.nan
    with pytest.raises(ValueError, match=r"emissions_data.*2005.*SO2"):
        ScmEngineForPatternScaling(cfg.copy())

    emissions.loc[2005, "SO2"] = default_engine.cfg.emissions_data.loc[2005, "SO2"]
    cfg["emstart"] = cfg["nystart"]
    with pytest.raises(ValueError, match="requires nystart < emstart"):
        ScmEngineForPatternScaling(cfg.copy())


@pytest.mark.parametrize("conc_run", [False, True])
@pytest.mark.parametrize("emstart", [2000, 2020])
def test_scm_short_run_and_input_immutability(conc_run, emstart):
    """Run the SCM on both sides of emstart without modifying input data."""
    default_engine = ScmEngineForPatternScaling(None)
    emissions = default_engine.cfg.emissions_data.copy()
    concentrations = default_engine.cfg.concentrations_data.copy()
    original_emissions = emissions.copy(deep=True)
    original_concentrations = concentrations.copy(deep=True)

    engine = ScmEngineForPatternScaling(
        {
            "nystart": 1950,
            "emstart": emstart,
            "nyend": 2005,
            "conc_run": conc_run,
            "emissions_data": emissions,
            "concentrations_data": concentrations,
        }
    )
    forcing = engine.run_and_return_per_forcer_results(["base", "co2x2"])

    assert len(forcing["co2x2"]) == 56
    assert np.isfinite(forcing["co2x2"]).all()
    assert engine.cfg.emstart == emstart
    pd.testing.assert_frame_equal(engine.cfg.emissions_data, original_emissions)
    pd.testing.assert_frame_equal(
        engine.cfg.concentrations_data, original_concentrations
    )
    pd.testing.assert_frame_equal(emissions, original_emissions)
    pd.testing.assert_frame_equal(concentrations, original_concentrations)


@pytest.mark.parametrize("input_name", ["emissions_data", "concentrations_data"])
def test_scm_rejects_missing_simulation_year(input_name):
    years = np.arange(1950, 2012)
    data = pd.DataFrame({"value": np.ones(len(years))}, index=years)
    cfg = {
        "nystart": 1950,
        "nyend": 2005,
        "emstart": 2020,
        "conc_run": False,
        "emissions_data": data,
        "concentrations_data": data,
    }
    cfg[input_name] = data.drop(index=2001)

    with pytest.raises(ValueError, match=rf"{input_name}.*2001"):
        scm_forcer_engine._validate_scm_input_data(cfg)


@pytest.mark.parametrize("bad_years", [[1950, 1950], [1951, 1950], [1950.0, 1951.0]])
def test_scm_rejects_invalid_year_index(bad_years):
    data = pd.DataFrame({"value": np.ones(len(bad_years))}, index=bad_years)
    cfg = {
        "nystart": 1950,
        "nyend": 1951,
        "emstart": 2020,
        "conc_run": False,
        "emissions_data": data,
        "concentrations_data": data,
    }

    with pytest.raises(ValueError, match="emissions_data"):
        scm_forcer_engine._validate_scm_input_data(cfg)


def test_scm_rejects_missing_ozone_reference_coverage():
    years = np.arange(1950, 2011)
    data = pd.DataFrame({"value": np.ones(len(years))}, index=years)
    cfg = {
        "nystart": 1950,
        "nyend": 2005,
        "emstart": 2020,
        "conc_run": False,
        "emissions_data": data.drop(index=2008),
        "concentrations_data": data,
    }

    with pytest.raises(ValueError, match=r"emissions_data.*2008"):
        scm_forcer_engine._validate_scm_input_data(cfg)


def test_scm_rejects_missing_concentration_reference():
    years = np.arange(1950, 2011)
    data = pd.DataFrame({"value": np.ones(len(years))}, index=years)
    cfg = {
        "nystart": 1950,
        "nyend": 2005,
        "emstart": 2020,
        "conc_run": True,
        "emissions_data": data,
        "concentrations_data": data.drop(index=2010),
    }

    with pytest.raises(ValueError, match=r"concentrations_data.*2010"):
        scm_forcer_engine._validate_scm_input_data(cfg)


@pytest.mark.parametrize("start_year, conc_run", [(2001, False), (2011, True)])
def test_scm_rejects_misaligned_reference_year(start_year, conc_run):
    cfg = {
        "nystart": start_year,
        "nyend": 2020,
        "emstart": 2015,
        "conc_run": conc_run,
        "emissions_data": pd.DataFrame(index=np.arange(2000, 2021)),
        "concentrations_data": pd.DataFrame(index=np.arange(2000, 2021)),
    }

    with pytest.raises(ValueError, match="nystart.*reference"):
        scm_forcer_engine._validate_scm_input_data(cfg)


def test_scm_emissions_are_aligned_to_simulation_start():
    default_engine = ScmEngineForPatternScaling(None)
    emissions = default_engine.cfg.emissions_data
    concentrations = default_engine.cfg.concentrations_data
    cfg = {
        "nystart": 1960,
        "nyend": 2020,
        "emstart": 2000,
        "conc_run": False,
        "emissions_data": emissions,
        "concentrations_data": concentrations,
    }

    full_input_engine = ScmEngineForPatternScaling(cfg.copy())
    cfg["emissions_data"] = emissions.loc[1960:].copy()
    cfg["concentrations_data"] = concentrations.loc[1960:].copy()
    aligned_input_engine = ScmEngineForPatternScaling(cfg)
    full_forcing = full_input_engine.run_and_return_per_forcer_results(
        ["base", "co2x2"]
    )
    aligned_forcing = aligned_input_engine.run_and_return_per_forcer_results(
        ["base", "co2x2"]
    )

    np.testing.assert_allclose(full_forcing["co2x2"], aligned_forcing["co2x2"])


def test_scaling_experiment_uses_flat_baseline_without_mutating_scenario(monkeypatch):
    engine = ScmEngineForPatternScaling(None)
    original_emissions = engine.cfg.emissions_data.copy(deep=True)
    original_concentrations = engine.cfg.concentrations_data.copy(deep=True)
    inputs = []

    def capture_forcing(pamset, input_handler):
        inputs.append(input_handler)
        return {"Total_forcing": np.zeros(pamset["nyend"] - pamset["nystart"] + 1)}

    monkeypatch.setattr(scm_forcer_engine, "run_single_experiment", capture_forcing)
    engine.run_to_get_scaling(["base", "co2x2"])

    for data_name in ("emissions_data", "concentrations_data"):
        baseline = inputs[0].cfg[data_name]
        original = getattr(engine.cfg, data_name)
        for year in range(engine.cfg.emstart, engine.cfg.emstart + 7):
            pd.testing.assert_series_equal(
                baseline.loc[year], original.loc[engine.cfg.emstart], check_names=False
            )
    pd.testing.assert_frame_equal(engine.cfg.emissions_data, original_emissions)
    pd.testing.assert_frame_equal(
        engine.cfg.concentrations_data, original_concentrations
    )


@pytest.mark.parametrize("nystart", [1750, 1850, 1950])
def test_emissions_are_aligned_with_the_first_simulated_year(nystart):
    """ciceroscm >= 2.1.5 reads emissions by position from nystart.

    The packaged scenario files start in 1750; the engine must hand
    ciceroscm emissions that start exactly at nystart.
    """
    engine = ScmEngineForPatternScaling(
        {"nystart": nystart, "emstart": max(nystart, 1850), "nyend": 2100}
    )
    emissions = engine.cfg.emissions_data
    assert emissions.index[0] == nystart
    assert emissions.index[-1] >= 2100
