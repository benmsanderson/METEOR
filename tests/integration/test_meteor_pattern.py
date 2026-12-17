import os
import tempfile
from functools import partial

import numpy as np
import pytest
import xarray as xr
from ciceroscm import input_handler

from meteor import Cmip6MeteorDataGetter, MeteorPatternScaling


def test_meteor_scaling(test_data_dir):
    canesm_basic_pattern = MeteorPatternScaling(
        "pdrmip-CanESM2-basic",
        {"tas": 2, "pr": 10},
        lambda exp: os.path.join(test_data_dir, f"small/pdrmip-{exp}_small.nc"),
        exp_list=["base", "co2x2"],
    )
    assert canesm_basic_pattern.name == "pdrmip-CanESM2-basic"
    assert "base" in canesm_basic_pattern.pattern_dict
    assert "tas" in canesm_basic_pattern.pattern_dict["co2x2"]
    assert "outp" in canesm_basic_pattern.pattern_dict["co2x2"]["pr"]

    f = 5 * np.exp(-np.square(np.arange(0, 300) - 150) / 5000)
    Xsim = canesm_basic_pattern.predict_from_forcing_profile(f, "tas")
    assert Xsim.shape[0] == len(f)


def test_meteor_scaling_scm_timeseries(test_data_dir):
    canesm_basic_pattern = MeteorPatternScaling(
        "pdrmip-CanESM2-basic",
        {"tas": 2, "pr": 10},
        lambda exp: os.path.join(test_data_dir, f"small/pdrmip-{exp}_small.nc"),
        exp_list=["base", "co2x2"],
    )
    assert canesm_basic_pattern.name == "pdrmip-CanESM2-basic"
    assert "base" in canesm_basic_pattern.pattern_dict
    assert "tas" in canesm_basic_pattern.pattern_dict["co2x2"]
    assert "outp" in canesm_basic_pattern.pattern_dict["co2x2"]["pr"]
    conc_data = input_handler.read_inputfile(
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
    )
    ih = input_handler.InputHandler({})
    em_data = ih.read_emissions(os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"))

    patterns = canesm_basic_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"]
    )
    assert set(patterns.keys()) == set(["pr", "tas"])


@pytest.fixture(scope="module")
def pattern_for_horizon_tests(test_data_dir):
    return MeteorPatternScaling(
        "pdrmip-CanESM2-horizon",
        {"tas": 2},
        lambda exp: os.path.join(test_data_dir, f"small/pdrmip-{exp}_small.nc"),
        exp_list=["base", "co2x2"],
    )


@pytest.fixture(scope="module")
def forcing_for_horizon_tests(test_data_dir):
    emissions = input_handler.read_inputfile(
        os.path.join(test_data_dir, "rcp85_em_RCMIP.txt")
    ).rename(columns={"CO2": "CO2_FF", "CO2.1": "CO2_AFOLU"})
    concentrations = input_handler.read_inputfile(
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
    )
    return emissions, concentrations


@pytest.mark.parametrize(
    "emissions_end,concentrations_end,settings,expected_start,expected_end",
    [
        (2050, 2070, {}, 1750, 2050),
        (2070, 2050, {}, 1750, 2050),
        (2120, 2120, {}, 1750, 2100),
        (2120, 2120, {"nyend": 2120}, 1750, 2120),
        (2120, 2120, {"nyend": 2120, "conc_run": True}, 1750, 2120),
        (2120, 2120, {"nystart": 1950, "emstart": 2150, "nyend": 2050}, 1950, 2050),
    ],
)
def test_combined_prediction_horizons(
    pattern_for_horizon_tests,
    forcing_for_horizon_tests,
    emissions_end,
    concentrations_end,
    settings,
    expected_start,
    expected_end,
):
    emissions, concentrations = forcing_for_horizon_tests
    result = pattern_for_horizon_tests.predict_from_combined_experiment(
        emissions.loc[:emissions_end],
        concentrations.loc[:concentrations_end],
        ["tas"],
        **settings,
    )["tas"]

    np.testing.assert_array_equal(
        result.time.dt.year.values, np.arange(expected_start, expected_end + 1)
    )
    assert np.isfinite(result.values).all()


def test_combined_prediction_horizon_per_mode(
    pattern_for_horizon_tests, forcing_for_horizon_tests
):
    emissions, concentrations = forcing_for_horizon_tests
    result = pattern_for_horizon_tests.predict_from_combined_experiment(
        emissions, concentrations, ["tas"], nyend=2120
    )["tas"]
    per_mode = pattern_for_horizon_tests.predict_from_combined_experiment(
        emissions, concentrations, ["tas"], return_patterns_per_mode=True, nyend=2120
    )["tas"]

    np.testing.assert_array_equal(per_mode.time.dt.year, np.arange(1750, 2121))
    np.testing.assert_allclose(per_mode.sum(dim="mode").values, result.values)


def test_combined_prediction_default_matches_explicit_2100(
    pattern_for_horizon_tests, forcing_for_horizon_tests
):
    emissions, concentrations = forcing_for_horizon_tests
    default_result = pattern_for_horizon_tests.predict_from_combined_experiment(
        emissions, concentrations, ["tas"]
    )["tas"]
    explicit_result = pattern_for_horizon_tests.predict_from_combined_experiment(
        emissions, concentrations, ["tas"], nyend=2100
    )["tas"]

    xr.testing.assert_allclose(default_result, explicit_result)


@pytest.mark.parametrize("input_name", ["emissions", "concentrations"])
def test_combined_prediction_rejects_missing_coverage(
    pattern_for_horizon_tests, forcing_for_horizon_tests, input_name
):
    emissions, concentrations = forcing_for_horizon_tests
    if input_name == "emissions":
        emissions = emissions.drop(index=2040)
    else:
        concentrations = concentrations.loc[:2100]

    with pytest.raises(ValueError, match=rf"{input_name}_data.*(2040|2101)"):
        pattern_for_horizon_tests.predict_from_combined_experiment(
            emissions, concentrations, ["tas"], nyend=2120
        )


def test_pattern_from_cmip6(test_data_dir):

    datagetter = Cmip6MeteorDataGetter(
        enable_cache=True,
        cache_dir=os.path.join(test_data_dir, "light_mock_cache"),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_pattern_cache = os.path.join(temp_dir, "pattern_cache")
        canesm_basic_pattern = MeteorPatternScaling(
            "cmip6-CanESM5-basic",
            {"tas": 2, "pr": 2},
            partial(datagetter.make_meteor_training_data, model="CanESM5"),
            from_file=False,
            exp_list=["base", "co2x4"],
            cache_dir=temp_pattern_cache,
        )
        assert canesm_basic_pattern.name == "cmip6-CanESM5-basic"
        assert "base" in canesm_basic_pattern.pattern_dict
        assert "tas" in canesm_basic_pattern.pattern_dict["co2x4"]
        assert "outp" in canesm_basic_pattern.pattern_dict["co2x4"]["pr"]
        conc_data = input_handler.read_inputfile(
            os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
        )
        ih = input_handler.InputHandler({})
        em_data = ih.read_emissions(os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"))

        patterns = canesm_basic_pattern.predict_from_combined_experiment(
            em_data, conc_data, ["pr", "tas"]
        )
        assert set(patterns.keys()) == set(["pr", "tas"])

        canesm_basic_pattern_loaded = MeteorPatternScaling(
            "cmip6-CanESM5-basic",
            {"tas": 2, "pr": 2},
            partial(datagetter.make_meteor_training_data, model="CanESM5"),
            from_file=True,
            exp_list=["base", "co2x4"],
            cache_dir=temp_pattern_cache,
        )
        assert canesm_basic_pattern_loaded.name == "cmip6-CanESM5-basic"
        assert "base" in canesm_basic_pattern_loaded.pattern_dict
        assert "tas" in canesm_basic_pattern_loaded.pattern_dict["co2x4"]
        assert "outp" in canesm_basic_pattern_loaded.pattern_dict["co2x4"]["pr"]

        np.testing.assert_equal(
            canesm_basic_pattern.pattern_dict["co2x4"]["tas"]["outp"],
            canesm_basic_pattern_loaded.pattern_dict["co2x4"]["tas"]["outp"],
        )


def test_sulfate_from_residual_functionality(test_data_dir):
    datagetter = Cmip6MeteorDataGetter(
        exps=["piControl", "abrupt-4xCO2", "historical", "ssp245"],
        dbe=["CMIP", "CMIP", "CMIP", "ScenarioMIP"],
        enable_cache=True,
        cache_dir=os.path.join(test_data_dir, "light_mock_cache"),
    )
    training_data = {
        "base": datagetter.make_meteor_training_data("base", "CanESM5"),
        "co2x4": datagetter.make_meteor_training_data("co2x4", "CanESM5"),
        "sulxanom": datagetter.make_meteor_training_data_composite(
            ["historical", "ssp245"], "CanESM5"
        ),
        "bcxanom": datagetter.make_meteor_training_data_composite(
            ["historical", "ssp245"], "CanESM5"
        ),
    }

    with pytest.raises(RuntimeError):
        canesm_anomsulf_pattern = MeteorPatternScaling(
            "cmip6-CanESM5-anomsulf",
            {"tas": 2, "pr": 2},
            lambda key: training_data[key],
            from_file=False,
            exp_list=["base", "co2x4", "sulxanom", "bcxanom"],
        )
    canesm_anomsulf_pattern = MeteorPatternScaling(
        "cmip6-CanESM5-anomsulf",
        {"tas": 2, "pr": 2},
        lambda key: training_data[key],
        from_file=False,
        exp_list=["base", "co2x4", "sulxanom"],
    )
    canesm_ghg_pattern = MeteorPatternScaling(
        "cmip6-CanESM5-anomsulf",
        {"tas": 2, "pr": 2},
        lambda key: training_data[key],
        from_file=False,
        exp_list=["base", "co2x4"],
    )
    assert canesm_anomsulf_pattern.name == "cmip6-CanESM5-anomsulf"
    assert canesm_anomsulf_pattern.exp_forc_dict["sulxanom"] == 1
    assert "sulxanom" in canesm_anomsulf_pattern.pattern_dict
    assert "tas" in canesm_anomsulf_pattern.pattern_dict["co2x4"]
    assert "outp" in canesm_anomsulf_pattern.pattern_dict["sulxanom"]["pr"]

    conc_data = input_handler.read_inputfile(
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
    )
    ih = input_handler.InputHandler({})
    em_data = ih.read_emissions(os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"))

    patterns = canesm_anomsulf_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"]
    )
    patterns_ghg = canesm_ghg_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"]
    )
    assert set(patterns.keys()) == set(["pr", "tas"])
    assert patterns["tas"].shape == patterns_ghg["tas"].shape
    assert patterns["pr"].shape == patterns_ghg["pr"].shape
    # assert np.mean(geo_data_utils.global_mean(patterns_ghg["tas"])) > np.mean(
    #     geo_data_utils.global_mean(patterns["tas"])
    # )
    # assert np.mean(geo_data_utils.global_mean(patterns_ghg["pr"])) < np.mean(
    #     geo_data_utils.global_mean(patterns["pr"])
    # )

    patterns_separate = canesm_anomsulf_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"], return_patterns_per_mode=True
    )
    print(patterns_separate["tas"])
    assert np.all(patterns_separate["tas"].shape == (3, 351, 3, 3))
    assert np.all(patterns_separate["pr"].shape == (3, 351, 3, 3))

    assert np.allclose(
        np.sum(patterns_separate["tas"].values, axis=0), patterns["tas"].values
    )
    assert np.allclose(
        np.sum(patterns_separate["pr"].values, axis=0), patterns["pr"].values
    )

    canesm_combined_pattern = MeteorPatternScaling(
        "cmip6-CanESM5-anomsulf",
        {"tas": 2, "pr": 2},
        lambda key: training_data[key],
        from_file=False,
        exp_list=["base", "co2x4", "sulxanom"],
        anom_timescales={"tas": 2, "pr": 1},
    )
    patterns = canesm_combined_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"], return_patterns_per_mode=True
    )
    assert np.all(patterns["tas"].shape == (4, 351, 3, 3))
    assert np.all(patterns["pr"].shape == (3, 351, 3, 3))

    anomsulf_pattern_different_run = MeteorPatternScaling(
        "cmip6-CanESM5-anomsulf",
        {"tas": 1, "pr": 1},
        lambda key: training_data[key],
        from_file=False,
        exp_list=["base", "co2x4", "sulxanom"],
        anom_timescales={"tas": 0},
    )
    patterns = anomsulf_pattern_different_run.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"], return_patterns_per_mode=True
    )
    assert np.all(patterns["tas"].shape == (1, 351, 3, 3))
    assert np.all(patterns["pr"].shape == (2, 351, 3, 3))

    anomsulf_pattern_different_run = MeteorPatternScaling(
        "cmip6-CanESM5-anomsulf",
        {"tas": 1},
        lambda key: training_data[key],
        from_file=False,
        exp_list=["base", "co2x4", "sulxanom"],
        anom_timescales={"tas": 0},
    )
    patterns = anomsulf_pattern_different_run.predict_from_combined_experiment(
        em_data, conc_data, ["tas"], return_patterns_per_mode=True
    )
    assert np.all(patterns["tas"].shape == (1, 351, 3, 3))

    with pytest.raises(
        ValueError, match="annual_prediction must be an xarray DataArray"
    ):
        canesm_anomsulf_pattern.to_monthly("Hello")
    with pytest.raises(
        ValueError, match="annual_prediction must have a 'time' dimension"
    ):
        canesm_anomsulf_pattern.to_monthly(
            xr.DataArray(data=np.ones((2, 2)), dims=("lat", "lon"))
        )

    monthly_pred = canesm_anomsulf_pattern.to_monthly(
        xr.DataArray(
            data=np.ones((10, 3, 3)),
            dims=("time", "lat", "lon"),
            attrs={"description": "Test data"},
        )
    )
    assert monthly_pred.shape == (120, 3, 3)
    print(monthly_pred.attrs["description"])
    assert (
        monthly_pred.attrs["description"]
        == "Test data (converted from annual to monthly by repeating values)"
    )
    assert monthly_pred.attrs["converted_to_monthly"]


def test_return_separate_per_mode_patterns(test_data_dir):
    canesm_basic_pattern = MeteorPatternScaling(
        "pdrmip-CanESM2-basic",
        {"tas": 2, "pr": 3},
        lambda exp: os.path.join(test_data_dir, f"small/pdrmip-{exp}_small.nc"),
        exp_list=["base", "co2x2"],
    )
    assert canesm_basic_pattern.name == "pdrmip-CanESM2-basic"
    assert "base" in canesm_basic_pattern.pattern_dict
    assert "tas" in canesm_basic_pattern.pattern_dict["co2x2"]
    assert "outp" in canesm_basic_pattern.pattern_dict["co2x2"]["pr"]
    conc_data = input_handler.read_inputfile(
        os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
    )
    ih = input_handler.InputHandler({})
    em_data = ih.read_emissions(os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"))

    patterns = canesm_basic_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"], return_patterns_per_mode=True
    )
    # Updated dimensions for coarsened data: 8x11 instead of 64x128
    assert np.all(patterns["tas"].shape == (2, 351, 8, 11))
    assert np.all(patterns["pr"].shape == (3, 351, 8, 11))

    patterns_full = canesm_basic_pattern.predict_from_combined_experiment(
        em_data, conc_data, ["pr", "tas"], return_patterns_per_mode=False
    )
    assert np.all(patterns_full["tas"].shape == (351, 8, 11))
    assert np.all(patterns_full["pr"].shape == (351, 8, 11))

    assert np.allclose(
        np.sum(patterns["tas"].values, axis=0), patterns_full["tas"].values
    )
    assert np.allclose(
        np.sum(patterns["pr"].values, axis=0), patterns_full["pr"].values
    )
    # assert np.allclose(patterns["tas"])
    # assert False
    # TODO: Test this with anomaly pattern


# def test_models_no_aer_fit(test_data_dir):
#     datagetter = Cmip6MeteorDataGetter(
#         exps=["piControl", "abrupt-4xCO2", "historical", "ssp245"],
#         dbe=["CMIP", "CMIP", "CMIP", "ScenarioMIP"],
#     )
#     print(datagetter.get_models_avail())
#     assert False
#     model = "CanESM5"#"AWI-CM-1-1-MR"  # "CanESM5",
#     models_weird = ["CanESM5"]
#     model = "MPI-ESM1-2-LR"

#     conc_data = input_handler.read_inputfile(
#         os.path.join(test_data_dir, "rcp85_conc_RCMIP.txt")
#     )
#     ih = input_handler.InputHandler({})
#     em_data = ih.read_emissions(os.path.join(test_data_dir, "rcp85_em_RCMIP.txt"))
#     training_data = {
#         "base": datagetter.make_meteor_training_data("base", model),
#         "co2x4": datagetter.make_meteor_training_data("co2x4", model),
#         "sulxanom": datagetter.make_meteor_training_data_composite(
#             ["historical", "ssp245"], model
#         ),
#     }

#     anomsulf_pattern = MeteorPatternScaling(
#         "cmip6-CanESM5-anomsulf",
#         {"tas": 3},
#         lambda key: training_data[key],
#         from_file=False,
#         exp_list=["base", "co2x4", "sulxanom"],
#         anom_timescales={"tas": 3},
#     )
#     patterns = anomsulf_pattern.predict_from_combined_experiment(
#         em_data, conc_data, ["tas"], return_patterns_per_mode=True
#     )
#     ghg_sum_prediction = geo_data_utils.global_mean(
#         patterns["tas"][:3, :, :, :].sum(dim="mode")
#     )
#     total_prediction = geo_data_utils.global_mean(patterns["tas"].sum(dim="mode"))
#     assert not np.allclose(ghg_sum_prediction, total_prediction)
