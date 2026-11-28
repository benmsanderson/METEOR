"""Tests for the Phase 1 CMIP7 configuration contract."""

import pytest

from meteor.cmip7_config import (
    CMIP7_CO2_EXPERIMENT,
    DEFAULT_CMIP7_SCENARIO_FAMILY,
    get_cmip7_scenario_family,
    get_cmip7_training_experiments,
    get_cmip7_variable,
)


def test_concentration_family_uses_concentration_driven_experiments():
    family = get_cmip7_scenario_family("concentration")

    assert family.control == "piControl"
    assert family.historical == "historical"
    assert family.future == "scen7-h"
    assert family.experiments == ("piControl", "historical", "scen7-h")


def test_emissions_family_uses_esm_control_for_baseline_subtraction():
    family = get_cmip7_scenario_family("emissions")

    assert family.control == "esm-piControl"
    assert family.historical == "esm-hist"
    assert family.future == "esm-scen7-h"
    assert family.experiments == ("esm-piControl", "esm-hist", "esm-scen7-h")


@pytest.mark.parametrize("family", ["concentration", "emissions"])
def test_training_experiments_keep_the_co2_and_family_segments(family):
    expected_control = get_cmip7_scenario_family(family).control

    assert get_cmip7_training_experiments(family) == (
        expected_control,
        CMIP7_CO2_EXPERIMENT,
        get_cmip7_scenario_family(family).historical,
        get_cmip7_scenario_family(family).future,
    )


def test_unknown_scenario_family_is_rejected():
    with pytest.raises(ValueError, match="Unsupported CMIP7 scenario family"):
        get_cmip7_scenario_family("mixed")


def test_default_scenario_family_is_verified_and_complete():
    assert DEFAULT_CMIP7_SCENARIO_FAMILY == "concentration"
    assert get_cmip7_scenario_family(DEFAULT_CMIP7_SCENARIO_FAMILY)


@pytest.mark.parametrize(
    ("meteor_name", "variable_id", "branding_suffix"),
    [
        ("tas", "tas", "tavg-h2m-hxy-u"),
        ("pr", "pr", "tavg-u-hxy-u"),
    ],
)
def test_cmip7_variable_search_facets(
    meteor_name, variable_id, branding_suffix
):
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
