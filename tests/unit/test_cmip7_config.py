"""Tests for the Phase 1 CMIP7 configuration contract."""

import pytest

from meteor.cmip7_config import (
    CMIP7_CO2_EXPERIMENT,
    DEFAULT_CMIP7_SCENARIO_MODE,
    get_cmip7_scenario_mode,
    get_cmip7_training_experiments,
    get_cmip7_variable,
)


def test_concentration_mode_uses_concentration_driven_experiments():
    mode = get_cmip7_scenario_mode("concentration")

    assert mode.control == "piControl"
    assert mode.historical == "historical"
    assert mode.future == "scen7-h"
    assert mode.experiments == ("piControl", "historical", "scen7-h")


def test_emissions_mode_uses_esm_control_for_baseline_subtraction():
    mode = get_cmip7_scenario_mode("emissions")

    assert mode.control == "esm-piControl"
    assert mode.historical == "esm-hist"
    assert mode.future == "esm-scen7-h"
    assert mode.experiments == ("esm-piControl", "esm-hist", "esm-scen7-h")


@pytest.mark.parametrize("scenario_mode", ["concentration", "emissions"])
def test_training_experiments_keep_the_co2_and_mode_segments(scenario_mode):
    expected_control = get_cmip7_scenario_mode(scenario_mode).control

    assert get_cmip7_training_experiments(scenario_mode) == (
        expected_control,
        CMIP7_CO2_EXPERIMENT,
        get_cmip7_scenario_mode(scenario_mode).historical,
        get_cmip7_scenario_mode(scenario_mode).future,
    )


def test_unknown_scenario_mode_is_rejected():
    with pytest.raises(ValueError, match="Unsupported CMIP7 scenario mode"):
        get_cmip7_scenario_mode("mixed")


def test_default_scenario_mode_is_verified_and_complete():
    assert DEFAULT_CMIP7_SCENARIO_MODE == "concentration"
    assert get_cmip7_scenario_mode(DEFAULT_CMIP7_SCENARIO_MODE)


@pytest.mark.parametrize(
    ("meteor_name", "variable_id", "branding_suffix"),
    [
        ("tas", "tas", "tavg-h2m-hxy-u"),
        ("pr", "pr", "tavg-u-hxy-u"),
    ],
)
def test_cmip7_variable_search_facets(meteor_name, variable_id, branding_suffix):
    variable = get_cmip7_variable(meteor_name)

    assert variable.search_facets == {
        "variable_id": variable_id,
        "variable_branding_suffix": branding_suffix,
        "frequency": "mon",
    }
    assert variable.output_name == meteor_name


def test_unknown_variable_mapping_is_rejected():
    with pytest.raises(ValueError, match="No CMIP7 variable mapping"):
        get_cmip7_variable("banana")
