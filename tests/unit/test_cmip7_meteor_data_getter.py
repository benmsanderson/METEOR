from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from meteor import cmip7_meteor_data_getter as cmip7_getter_module
from meteor.cmip7_config import (
    CMIP7_VARIABLES,
    Cmip7Variable,
    get_cmip7_training_experiments,
)
from meteor.cmip7_meteor_data_getter import Cmip7MeteorDataGetter


class FakeCatalog:
    def __init__(self, records, queries, open_calls, dataset_factory=None):
        self.records = records
        self.queries = queries
        self.open_calls = open_calls
        self.dataset_factory = dataset_factory
        self.df = pd.DataFrame()
        self.local_cache = []

    def search(self, **facets):
        facets.pop("quiet", None)
        self.queries.append(facets)
        selected = self.records
        for facet, value in facets.items():
            if facet not in selected.columns:
                continue
            if isinstance(value, list):
                selected = selected.loc[selected[facet].isin(value)]
            else:
                selected = selected.loc[selected[facet] == value]
        self.df = selected.copy()
        return self

    def clone(self):
        cloned = FakeCatalog(
            self.records,
            self.queries,
            self.open_calls,
            dataset_factory=self.dataset_factory,
        )
        cloned.df = self.df.copy()
        cloned.local_cache = self.local_cache.copy()
        return cloned

    def to_dataset_dict(self, **options):
        self.open_calls.append((self.df.copy(), options))
        if self.df.empty:
            return {}
        record = self.df.iloc[0]
        if self.dataset_factory is not None:
            dataset = self.dataset_factory(record)
        else:
            dataset = _fake_dataset(record["variable_id"])
        if dataset is None:
            return {}
        return {"selected-dataset": dataset}


def _catalog_records(scenario_mode, inconsistent_f=False):
    experiments = get_cmip7_training_experiments(scenario_mode)
    mode_forcing = 2 if scenario_mode == "concentration" else 1
    records = []
    for variable_id, branding_suffix in [
        ("tas", "tavg-h2m-hxy-u"),
        ("pr", "tavg-u-hxy-u"),
    ]:
        for experiment in experiments:
            forcing = mode_forcing
            if inconsistent_f and experiment == experiments[-1]:
                forcing = 3 if mode_forcing == 1 else 1
            for realization in (1, 10):
                records.append(
                    {
                        "project": "CMIP7",
                        "activity_id": (
                            "ScenarioMIP"
                            if experiment in {"scen7-h", "esm-scen7-h"}
                            else "CMIP"
                        ),
                        "source_id": "UKESM1-3-LL",
                        "experiment_id": experiment,
                        "variable_id": variable_id,
                        "variable_branding_suffix": branding_suffix,
                        "frequency": "mon",
                        "variant_label": f"r{realization}i1p1f{forcing}",
                        "grid_label": "g110",
                    }
                )
    return pd.DataFrame(records)


def _fake_dataset(variable_name, n_months=24):
    time = xr.DataArray(
        np.arange(n_months, dtype=float) * 30 + 15,
        dims=["time"],
        attrs={"units": "days since 1850-01-01", "calendar": "360_day"},
    )
    return xr.Dataset(
        {
            variable_name: (
                ("time", "latitude", "longitude"),
                np.ones((n_months, 2, 3)),
            )
        },
        coords={
            "time": time,
            "latitude": [-45.0, 45.0],
            "longitude": [0.0, 120.0, 240.0],
        },
    )


def _make_getter(
    scenario_mode,
    records,
    queries=None,
    open_calls=None,
    dataset_factory=None,
    **kwargs,
):
    if queries is None:
        queries = []
    if open_calls is None:
        open_calls = []
    return Cmip7MeteorDataGetter(
        scenario_mode=scenario_mode,
        catalog_factory=lambda: FakeCatalog(
            records, queries, open_calls, dataset_factory=dataset_factory
        ),
        **kwargs,
    )


def test_search_uses_project_scenario_experiments_and_variable_facets():
    queries = []
    getter = _make_getter(
        "concentration",
        _catalog_records("concentration"),
        queries=queries,
    )

    assert len(queries) == 2
    assert {query["variable_id"] for query in queries} == {"tas", "pr"}
    for query in queries:
        assert query["project"] == "CMIP7"
        assert query["experiment_id"] == list(getter.exps)
        assert query["frequency"] == "mon"
        assert "source_id" not in query
    assert getter.search_queries["tas"]["variable_branding_suffix"] == (
        "tavg-h2m-hxy-u"
    )
    assert getter.search_queries["pr"]["variable_branding_suffix"] == "tavg-u-hxy-u"


def test_model_filter_and_multiple_model_discovery():
    records = _catalog_records("emissions")
    second_model = records.copy()
    second_model["source_id"] = "CanESM2"
    records = pd.concat([records, second_model], ignore_index=True)
    queries = []

    getter = _make_getter(
        "emissions",
        records,
        queries=queries,
        models=["UKESM1-3-LL", "CanESM2"],
    )

    assert getter.get_models_avail() == ["CanESM2", "UKESM1-3-LL"]
    assert all(query["source_id"] == ["CanESM2", "UKESM1-3-LL"] for query in queries)


def test_selected_catalog_rows_use_the_selected_grid():
    records = _catalog_records("concentration")
    alternate_grid = records.copy()
    alternate_grid["grid_label"] = "g115"
    records = pd.concat([records, alternate_grid], ignore_index=True)

    getter = _make_getter("concentration", records)

    assert getter.selected_grids["UKESM1-3-LL"] == "g110"
    for experiment_rows in getter.df_all:
        for field_rows in experiment_rows:
            assert field_rows.iloc[0]["grid_label"] == "g110"


@pytest.mark.parametrize(
    ("scenario_mode", "expected_member"),
    [("concentration", "r1i1p1f2"), ("emissions", "r1i1p1f1")],
)
def test_selects_complete_member_with_mode_consistent_forcing_index(
    scenario_mode, expected_member
):
    getter = _make_getter(scenario_mode, _catalog_records(scenario_mode))

    assert getter.get_models_avail() == ["UKESM1-3-LL"]
    assert getter.check_if_model_has_data("UKESM1-3-LL")
    assert getter.get_member("UKESM1-3-LL") == expected_member
    assert getter.selected_grids["UKESM1-3-LL"] == "g110"
    assert len(getter.df_all) == len(getter.exps)
    for experiment_rows in getter.df_all:
        for field_rows in experiment_rows:
            assert field_rows.iloc[0]["member_id"] == expected_member
            assert field_rows.iloc[0]["variant_label"] == expected_member


def test_rejects_member_when_forcing_index_changes_within_mode():
    records = _catalog_records("concentration", inconsistent_f=True)

    with pytest.raises(
        ValueError,
        match="forcing index f is inconsistent.*r1i1p1",
    ):
        _make_getter("concentration", records)


def test_rejects_member_when_grid_differs_between_variables():
    records = _catalog_records("concentration")
    mismatched_grid = (records["experiment_id"] == "scen7-h") & (
        records["variable_id"] == "tas"
    )
    records.loc[mismatched_grid, "grid_label"] = "g115"

    with pytest.raises(ValueError, match="no shared grid_label"):
        _make_getter("concentration", records)


def test_reports_malformed_member_labels_instead_of_accepting_them():
    records = _catalog_records("emissions")
    records.loc[records["experiment_id"] == "esm-hist", "variant_label"] = "r1i1p1"

    with pytest.raises(ValueError, match="No complete CMIP7 emissions member"):
        _make_getter("emissions", records)


def test_empty_search_results_raise_a_clear_error():
    with pytest.raises(ValueError, match="No complete CMIP7 emissions member"):
        _make_getter("emissions", pd.DataFrame())


def test_accepts_legacy_member_id_column():
    records = _catalog_records("emissions").rename(
        columns={"variant_label": "member_id"}
    )

    getter = _make_getter("emissions", records)

    assert getter.get_member("UKESM1-3-LL") == "r1i1p1f1"


def test_monthly_retrieval_selects_one_record_and_normalizes_data():
    open_calls = []
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        open_calls=open_calls,
        dataset_open_options={"chunks": {"time": 12}},
        prefer_streaming=True,
    )

    monthly = getter.get_single_var_mod_data_monthly("esm-hist", "tas", "UKESM1-3-LL")

    assert monthly.dims == ("ens", "month", "lat", "lon")
    assert monthly.sizes["month"] == 24
    assert monthly.attrs["start_year"] == 1850
    selected, options = open_calls[0]
    assert len(selected) == 1
    assert selected.iloc[0]["experiment_id"] == "esm-hist"
    assert selected.iloc[0]["member_id"] == "r1i1p1f1"
    assert options["add_measures"] is False
    assert options["prefer_streaming"] is True
    assert options["open_kwargs"] == {"chunks": {"time": 12}, "decode_times": False}


def test_yearmean_retrieval_returns_complete_years():
    getter = _make_getter("concentration", _catalog_records("concentration"))

    yearly = getter.get_single_var_mod_data_yearmean("historical", "pr", "UKESM1-3-LL")

    assert yearly.dims == ("ens", "year", "lat", "lon")
    assert yearly.sizes["year"] == 2
    assert yearly.attrs["start_year"] == 1850


def test_retrieval_uses_configured_result_variable_name(monkeypatch):
    monkeypatch.setitem(
        CMIP7_VARIABLES,
        "tas",
        Cmip7Variable(
            variable_id="tas",
            variable_branding_suffix="tavg-h2m-hxy-u",
            result_name="tas_surface",
        ),
    )
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        dataset_factory=lambda _record: _fake_dataset("tas_surface"),
    )

    monthly = getter.get_single_var_mod_data_monthly("esm-hist", "tas", "UKESM1-3-LL")

    assert monthly.name == "tas"


def test_control_retrieval_is_limited_to_150_years():
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        dataset_factory=lambda _record: _fake_dataset("tas", n_months=1812),
        flds=["tas"],
    )

    dataset = getter.get_single_var_mod_data("esm-piControl", "tas", "UKESM1-3-LL")

    assert dataset.sizes["time"] == 1800


def test_processed_cache_hit_skips_dataset_open_and_esgf_cache_isolated(tmp_path):
    cache_dir = tmp_path / "meteor-cache"
    open_calls = []
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        open_calls=open_calls,
        flds=["tas"],
        enable_cache=True,
        cache_dir=str(cache_dir),
    )

    first = getter.get_single_var_mod_data_monthly("esm-hist", "tas", "UKESM1-3-LL")
    second = getter.get_single_var_mod_data_monthly("esm-hist", "tas", "UKESM1-3-LL")

    assert len(open_calls) == 1
    xr.testing.assert_equal(first, second)
    expected_esgf_cache = cache_dir / "cmip7" / "esgf"
    assert Path(getter.esgf_cache_dir) == expected_esgf_cache
    assert expected_esgf_cache.is_dir()
    assert getter.esgf_catalogs["tas"].local_cache == [expected_esgf_cache]


def test_missing_expected_result_variable_raises_contextual_error():
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        dataset_factory=lambda _record: _fake_dataset("not_tas"),
        flds=["tas"],
    )

    with pytest.raises(KeyError, match="expected output variable 'tas'"):
        getter.get_single_var_mod_data("esm-hist", "tas", "UKESM1-3-LL")


def test_empty_dataset_dictionary_raises_contextual_error():
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        dataset_factory=lambda _record: None,
        flds=["tas"],
    )

    with pytest.raises(ValueError, match="returned no dataset"):
        getter.get_single_var_mod_data("esm-hist", "tas", "UKESM1-3-LL")


def test_dataset_without_time_coordinate_raises_contextual_error():
    getter = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        dataset_factory=lambda _record: xr.Dataset({"tas": ("x", [1.0])}),
        flds=["tas"],
    )

    with pytest.raises(ValueError, match="has no time coordinate"):
        getter.get_single_var_mod_data("esm-hist", "tas", "UKESM1-3-LL")


@pytest.mark.parametrize(
    ("scenario_mode", "base_experiment"),
    [("concentration", "piControl"), ("emissions", "esm-piControl")],
)
def test_logical_base_and_co2x4_use_mode_control_and_abrupt_experiments(
    scenario_mode, base_experiment
):
    open_calls = []
    getter = _make_getter(
        scenario_mode,
        _catalog_records(scenario_mode),
        open_calls=open_calls,
        flds=["tas"],
    )

    getter.make_meteor_training_data("base", "UKESM1-3-LL")
    getter.make_meteor_training_data("co2x4", "UKESM1-3-LL")

    assert [call[0].iloc[0]["experiment_id"] for call in open_calls] == [
        base_experiment,
        "abrupt-4xCO2",
    ]


@pytest.mark.parametrize("monthly", [False, True])
def test_mode_composite_stitches_contiguous_time(monthly):
    getter = _make_getter("emissions", _catalog_records("emissions"), flds=["tas"])

    composite = getter.make_meteor_training_data_composite(
        ["esm-hist", "esm-scen7-h"],
        "UKESM1-3-LL",
        monthly=monthly,
    )

    time_dimension = "month" if monthly else "year"
    assert composite["tas"].dims == ("ens", time_dimension, "lat", "lon")
    assert composite["tas"].sizes[time_dimension] == (48 if monthly else 4)
    assert composite["tas"][time_dimension].values.tolist() == list(
        range(48 if monthly else 4)
    )
    assert composite["tas"].attrs["start_year"] == 1850


def test_composite_rejects_experiments_from_other_scenario_mode():
    getter = _make_getter("concentration", _catalog_records("concentration"))

    with pytest.raises(ValueError, match="Cannot mix experiments outside"):
        getter.make_meteor_training_data_composite(
            ["esm-hist", "scen7-h"], "UKESM1-3-LL"
        )


@pytest.mark.parametrize(
    ("scenario_mode", "scenario_key", "scenario_experiments", "base_experiment"),
    [
        (
            "concentration",
            "scen7-h",
            ["historical", "scen7-h"],
            "piControl",
        ),
        (
            "emissions",
            "esm-scen7-h",
            ["esm-hist", "esm-scen7-h"],
            "esm-piControl",
        ),
    ],
)
def test_pattern_scaling_training_data_uses_selected_mode(
    scenario_mode, scenario_key, scenario_experiments, base_experiment
):
    open_calls = []
    getter = _make_getter(
        scenario_mode,
        _catalog_records(scenario_mode),
        open_calls=open_calls,
        flds=["tas"],
    )

    training_data = getter.prepare_pattern_scaling_training_data("UKESM1-3-LL")

    assert set(training_data) == {"base", "co2x4", scenario_key, "sulxanom"}
    assert training_data["sulxanom"] is training_data[scenario_key]
    experiments_opened = [call[0].iloc[0]["experiment_id"] for call in open_calls]
    assert experiments_opened == [
        *scenario_experiments,
        base_experiment,
        "abrupt-4xCO2",
    ]


def test_missing_intake_esgf_has_optional_extra_install_hint(monkeypatch):
    def missing_dependency():
        raise ImportError(
            "CMIP7 discovery requires intake-esgf; install METEOR with the 'cmip7' extra."
        )

    monkeypatch.setattr(
        cmip7_getter_module, "_load_esgf_catalog_factory", missing_dependency
    )

    with pytest.raises(ImportError, match="install METEOR with the 'cmip7' extra"):
        Cmip7MeteorDataGetter(scenario_mode="emissions")


def test_pattern_cache_from_other_scenario_mode_is_rejected(tmp_path):
    import pickle  # pylint: disable=import-outside-toplevel

    cache_file = tmp_path / "model.pkl"
    with open(cache_file, "wb") as handle:
        pickle.dump(
            {
                "name": "cmip7-concentration-UKESM1-3-LL-aer-tas",
                "patternflds": ["tas"],
            },
            handle,
        )

    concentration = _make_getter(
        "concentration",
        _catalog_records("concentration"),
        esgf_cache_dir=str(tmp_path / "esgf"),
    )
    emissions = _make_getter(
        "emissions",
        _catalog_records("emissions"),
        esgf_cache_dir=str(tmp_path / "esgf"),
    )

    valid, _, _ = concentration.validate_pattern_scaling_cache(
        str(cache_file), "UKESM1-3-LL", variable="tas"
    )
    assert valid
    valid, _, info = emissions.validate_pattern_scaling_cache(
        str(cache_file), "UKESM1-3-LL", variable="tas"
    )
    assert not valid
    assert "cmip7-emissions-UKESM1-3-LL-aer-tas" in info["message"]
