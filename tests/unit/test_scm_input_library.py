import os

import numpy as np
import pandas as pd
import pytest

from meteor.meteor_interface import _resolve_scm_options
from meteor.scm_input_lib import (
    load_emissions_concentrations,
    load_emissions_concentrations_from_name,
    parse_scenario_input,
)


def test_parse_scenario_input():
    """Test the _parse_scenario_input function."""

    # Test with string input
    scenario_str = "ssp245"
    result = parse_scenario_input(scenario_str)
    assert result["name"] == "ssp245"
    assert result["emissions"] is None
    assert result["concentrations"] is None

    # Test with dict input
    scenario_dict = {
        "name": "custom_scenario",
        "emissions": "/path/to/emissions.csv",
        "concentrations": "/path/to/concentrations.csv",
    }
    result = parse_scenario_input(scenario_dict)
    assert result["name"] == "custom_scenario"
    assert result["emissions"] == "/path/to/emissions.csv"
    assert result["concentrations"] == "/path/to/concentrations.csv"
    assert result["type"] == "custom"

    scenario_dict_no_conc = {
        "emissions": "/path/to/emissions.csv",
    }
    result = parse_scenario_input(scenario_dict_no_conc)
    assert result["name"] == "custom"
    assert result["emissions"] == "/path/to/emissions.csv"
    assert result["concentrations"].endswith("default_scm_data/ssp245_conc_RCMIP.txt")

    # Test with dictionary missing emissions key
    with pytest.raises(
        ValueError, match="Custom scenario dict must include 'emissions' key"
    ):
        parse_scenario_input({"Hello": "invalid"})  # Invalid type

    with pytest.raises(TypeError, match="scenario must be str or dict"):
        parse_scenario_input(12345)  # Invalid type


def test_load_emissions_concentrations(test_data_dir):
    """Test the _load_emissions_concentrations function."""
    # Create temporary emissions and concentrations files
    df_min = pd.DataFrame({"year": [2000, 2001], "CO2": [10, 11], "CH4": [1, 1.1]})

    with pytest.raises(TypeError, match="emissions must be str path or DataFrame"):
        load_emissions_concentrations(123, 123)
    with pytest.raises(TypeError, match="concentrations must be str path or DataFrame"):
        load_emissions_concentrations(df_min, 123)
    em_data, conc_data = load_emissions_concentrations(df_min, df_min, verbose=True)
    pd.testing.assert_frame_equal(em_data, df_min)
    pd.testing.assert_frame_equal(conc_data, df_min)
    em_data, conc_data = load_emissions_concentrations(df_min, df_min)
    pd.testing.assert_frame_equal(em_data, df_min)
    pd.testing.assert_frame_equal(conc_data, df_min)

    em_data, conc_data = load_emissions_concentrations(
        os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"),
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt"),
    )
    assert "CO2_FF" in em_data.columns
    assert "CH4" in em_data.columns
    assert "CO2" in conc_data.columns
    assert "CH4" in conc_data.columns
    print(em_data)
    print(conc_data)
    assert em_data.shape == (751, 40)
    assert (em_data.index[0], em_data.index[-1]) == (1750, 2500)
    assert conc_data.shape == (801, 30)

    em_data2, conc_data2 = load_emissions_concentrations(
        os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"),
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt"),
        verbose=True,
    )
    pd.testing.assert_frame_equal(em_data, em_data2)
    pd.testing.assert_frame_equal(conc_data, conc_data2)


def test_load_emissions_concentrations_from_name(test_data_dir):
    """Test the load_emissions_concentrations_from_name function."""
    with pytest.raises(FileNotFoundError, match="Concentration file not found"):
        load_emissions_concentrations_from_name("nonexistent_scenario")


@pytest.mark.parametrize("scenario", ["ssp126", "ssp245", "ssp370", "ssp585"])
def test_bundled_scenarios_preserve_full_coverage(scenario):
    emissions, concentrations = load_emissions_concentrations_from_name(scenario)
    assert (emissions.index[0], emissions.index[-1]) == (1750, 2500)
    assert (concentrations.index[0], concentrations.index[-1]) == (1700, 2500)


def _write_scm_input(path, data):
    header, rows = data.to_csv(sep="\t", index_label="year").split("\n", 1)
    path.write_text(f"{header}\nunit\ndescription\nreference\n{rows}", encoding="utf8")


def test_file_loading_preserves_short_and_mismatched_year_ranges(tmp_path):
    emissions_file = tmp_path / "emissions.txt"
    concentrations_file = tmp_path / "concentrations.txt"
    emissions = pd.DataFrame({"CO2": 1.0, "CO2.1": 2.0}, index=range(1950, 2051))
    concentrations = pd.DataFrame({"CO2": 3.0}, index=range(1950, 2041))
    _write_scm_input(emissions_file, emissions)
    _write_scm_input(concentrations_file, concentrations)

    loaded_emissions, loaded_concentrations = load_emissions_concentrations(
        str(emissions_file), str(concentrations_file)
    )
    pd.testing.assert_frame_equal(
        loaded_emissions,
        emissions.rename(columns={"CO2": "CO2_FF", "CO2.1": "CO2_AFOLU"}).rename_axis(
            "year"
        ),
    )
    pd.testing.assert_frame_equal(
        loaded_concentrations, concentrations.rename_axis("year")
    )
    options = _resolve_scm_options(loaded_emissions, loaded_concentrations, 2000, 2040)
    assert options["nyend"] == 2040
    with pytest.raises(ValueError, match=r"concentrations_data.*2041"):
        _resolve_scm_options(loaded_emissions, loaded_concentrations, 2000, 2041)


def test_file_loading_preserves_missing_years_for_validation(tmp_path):
    emissions_file = tmp_path / "emissions.txt"
    concentrations_file = tmp_path / "concentrations.txt"
    emissions = pd.DataFrame({"CO2": 1.0}, index=range(1950, 2051)).drop(index=2005)
    concentrations = pd.DataFrame({"CO2": 3.0}, index=range(1950, 2051))
    _write_scm_input(emissions_file, emissions)
    _write_scm_input(concentrations_file, concentrations)

    loaded_emissions, loaded_concentrations = load_emissions_concentrations(
        str(emissions_file), str(concentrations_file)
    )
    with pytest.raises(ValueError, match=r"emissions_data.*2005"):
        _resolve_scm_options(loaded_emissions, loaded_concentrations, 2000, 2040)


def test_default_concentrations_reject_missing_future_coverage():
    emissions = pd.DataFrame({"CO2_FF": 1.0}, index=np.arange(1750, 2502))
    scenario = parse_scenario_input({"emissions": emissions})
    loaded_emissions, concentrations = load_emissions_concentrations(
        scenario["emissions"], scenario["concentrations"]
    )
    with pytest.raises(ValueError, match=r"concentrations_data.*2501"):
        _resolve_scm_options(loaded_emissions, concentrations, 2100, 2501)
