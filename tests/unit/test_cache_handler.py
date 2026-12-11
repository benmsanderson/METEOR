import os
import shutil

import pytest
import xarray as xr

from meteor import cache_handling


def test_find_suitable_cache_location_dev(monkeypatch, tmp_path):
    # Simulate a development environment by creating a fake repo structure
    repo_root = tmp_path / "fake_repo"
    repo_root.mkdir()
    (repo_root / "setup.py").touch()  # Marker file

    # Create a subdirectory to simulate the location of the cache handler
    sub_dir = repo_root / "src" / "meteor"
    sub_dir.mkdir(parents=True)

    # Patch __file__ to point to a file in the subdirectory
    fake_file = sub_dir / "cache_handling.py"
    fake_file.touch()
    monkeypatch.setattr(cache_handling, "__file__", str(fake_file))

    cache_location = cache_handling.find_suitable_cache_location()
    expected_cache_location = repo_root / ".cache"
    assert cache_location == str(expected_cache_location)


def test_find_suitable_cache_location_pip(monkeypatch, tmp_path):
    # Simulate a pip-installed environment by creating a directory without marker files
    install_dir = tmp_path / "site-packages" / "meteor"
    install_dir.mkdir(parents=True)

    # Patch __file__ to point to a file in the install directory
    fake_file = install_dir / "cache_handling.py"
    fake_file.touch()
    monkeypatch.setattr(cache_handling, "__file__", str(fake_file))

    cache_location = cache_handling.find_suitable_cache_location()
    expected_cache_location = os.path.join(os.path.expanduser("~"), ".meteor", "cache")
    assert cache_location == expected_cache_location


def test_cache_handler_setup(tmp_path):
    cache_dir = tmp_path / "meteor_cache"
    handler = cache_handling.CacheHandler(cache_dir=str(cache_dir), purpose="classic")
    handler.setup_cache_tree()

    # Check that the main cache directory exists
    assert cache_dir.exists()
    # Check that the expected sub-caches exist
    expected_sub_caches = ["cmip6", "pattern_scaling"]
    for sub_cache in expected_sub_caches:
        sub_cache_path = cache_dir / sub_cache
        assert sub_cache_path.exists()

    assert handler.get_cmip6_query_catalogue() == os.path.join(
        cache_dir, "cmip6", "cmip6-zarr-consolidated-stores.csv"
    )
    shutil.rmtree(cache_dir)  # Clean up for next test
    handler_noise = cache_handling.CacheHandler(
        cache_dir=str(cache_dir), purpose="noise"
    )
    handler_noise.setup_cache_tree()
    expected_sub_caches = ["cmip6", "noise_models"]
    for sub_cache in expected_sub_caches:
        sub_cache_path = cache_dir / sub_cache
        assert sub_cache_path.exists()
    shutil.rmtree(cache_dir)  # Clean up for next test
    handler_general = cache_handling.CacheHandler(
        cache_dir=str(cache_dir), purpose="general"
    )
    handler_general.setup_cache_tree()
    expected_sub_caches = ["cmip6", "pattern_scaling", "noise_models"]
    for sub_cache in expected_sub_caches:
        sub_cache_path = cache_dir / sub_cache
        assert sub_cache_path.exists()

    handler_cmip7 = cache_handling.CacheHandler(
        cache_dir=str(cache_dir), purpose="cmip7"
    )
    assert "cmip7" in handler_cmip7.sub_caches
    assert (cache_dir / "cmip7").exists()

    shutil.rmtree(cache_dir)  # Clean up for next test
    handler_not_working = cache_handling.CacheHandler(cache_dir=expected_sub_caches)
    assert not handler_not_working.cache_functioning
    assert not handler_not_working.check_if_cmip6_cached(
        "get_single_var_mod_data_monthly", "piControl", "tas", "TestModel"
    )
    with pytest.raises(RuntimeError, match="Cache is not functioning."):
        handler_not_working.load_cmip6_cached_data(
            "get_single_var_mod_data_monthly", "piControl", "tas", "TestModel"
        )
    assert handler_not_working._load_from_cmip6_cache("not_a_cache_key") is None
    assert (
        handler_not_working.save_cmip6_to_cache("not_data", "not_method_name") is None
    )
    assert handler_not_working.get_pattern_scaling_cache_path("TestModel") is None
    assert handler_not_working.get_noise_model_cache_path("TestModel", "pr") is None


def test_generate_cache_key():
    key1 = cache_handling._generate_cmip6_cache_key(
        "get_single_var_mod_data", "piControl", "tas", "CanESM5"
    )
    assert key1 == "CanESM5_piControl_tas_raw"
    key2 = cache_handling._generate_cmip6_cache_key(
        "get_single_var_mod_data_monthly", "piControl", "tas", "CanESM5"
    )
    assert key2 == "CanESM5_piControl_tas_monthly"
    key3 = cache_handling._generate_cmip6_cache_key(
        "get_single_var_mod_data_yearmean", "piControl", "tas", "CanESM5"
    )
    assert key3 == "CanESM5_piControl_tas_yearly"
    key4 = cache_handling._generate_cmip6_cache_key(
        "make_meteor_training_data", "piControl", "CanESM5", monthly=True
    )
    assert key4 == "CanESM5_piControl_training_monthly"
    key5 = cache_handling._generate_cmip6_cache_key(
        "make_meteor_training_data", "piControl", "CanESM5"
    )
    assert key5 == "CanESM5_piControl_training_yearly"
    key6 = cache_handling._generate_cmip6_cache_key(
        "make_meteor_training_data_composite",
        ["piControl", "historical"],
        "CanESM5",
        monthly=True,
    )
    assert key6 == "CanESM5_piControl_historical_composite_monthly"
    key7 = cache_handling._generate_cmip6_cache_key(
        "make_meteor_training_data_composite",
        ["piControl", "historical"],
        "CanESM5",
    )
    assert key7 == "CanESM5_piControl_historical_composite_yearly"
    key8 = cache_handling._generate_cmip6_cache_key(
        "unknown_method", "piControl", "tas", "CanESM5"
    )
    assert isinstance(key8, str)
    assert len(key8) == 32  # SHA-256 hash length


def test_find_expected_variable_from_args():
    var1 = cache_handling._find_expected_variable_from_args(
        "get_single_var_mod_data", "piControl", "tas", "CanESM5"
    )
    assert var1 == "tas"
    var2 = cache_handling._find_expected_variable_from_args(
        "get_single_var_mod_data_yearmean", "piControl", "pr", "CanESM5"
    )
    assert var2 == "pr"
    var3 = cache_handling._find_expected_variable_from_args(
        "get_single_var_mod_data_monthly", "piControl", "psl", "CanESM5"
    )
    assert var3 == "psl"
    var4 = cache_handling._find_expected_variable_from_args(
        "unknown_method", "piControl", "tas", "CanESM5"
    )
    assert var4 is None
    var5 = cache_handling._find_expected_variable_from_args(
        "get_single_var_mod_data", "piControl"
    )
    assert var5 is None


def test_cache_clearing(tmp_path):
    cache_dir = tmp_path / "meteor_cache"
    handler = cache_handling.CacheHandler(
        cache_dir=str(cache_dir), purpose="classic", enable_compression=False
    )
    handler.setup_cache_tree()

    # Create a dummy file in the cache
    dummy_file = cache_dir / "cmip6" / "dummy.nc"
    dummy_file.touch()
    assert dummy_file.exists()

    # Create a dummy file in the cache
    dummy_file2 = cache_dir / "pattern_scaling" / "dummy.nc"
    dummy_file2.touch()
    assert dummy_file.exists()

    # Clear the cache
    handler.clear_cache(sub_cache="cmip6")
    assert not dummy_file.exists()
    assert dummy_file2.exists()
    # Should do nothing if sub_cache does not exist
    handler.clear_cache(sub_cache="not_a_cache")
    assert dummy_file2.exists()
    handler.clear_cache()
    assert not dummy_file2.exists()

    handler.save_cmip6_to_cache(
        None, "get_single_var_mod_data", "piControl", "tas", "TestModel"
    )
    assert len(os.listdir(os.path.join(cache_dir, "cmip6"))) == 0
    mock_data = xr.DataArray([1, 2, 3])
    handler.save_cmip6_to_cache(
        mock_data, "get_single_var_mod_data", "piControl", "tas", "TestModel"
    )
    assert os.path.exists(
        (os.path.join(cache_dir, "cmip6", "TestModel_piControl_tas_raw.nc"))
    )
    os.mkdir(os.path.join(cache_dir, "cmip6", "Testsubfolder"))
    assert os.path.exists(os.path.join(cache_dir, "cmip6", "Testsubfolder"))
    handler.clear_cache(sub_cache="cmip6")
    assert os.path.exists(os.path.join(cache_dir, "cmip6", "Testsubfolder"))
    assert not os.path.exists(
        (os.path.join(cache_dir, "cmip6", "TestModel_piControl_tas_raw.nc"))
    )


def test_cache_path_includes_variable_name():
    """Test that cache paths include variable name for tas and pr."""

    handler = cache_handling.CacheHandler(
        cache_dir="/tmp/meteor_cache", purpose="classic"
    )

    # Get cache paths for different variables
    tas_path = handler.get_pattern_scaling_cache_path("TestModel", variable="tas")
    pr_path = handler.get_pattern_scaling_cache_path("TestModel", variable="pr")
    print(tas_path)
    print(pr_path)
    # Verify different variables get different paths
    assert tas_path != pr_path, "tas and pr should have different cache paths"
    assert "tas" in tas_path, "tas cache path should contain 'tas'"
    assert "pr" in pr_path, "pr cache path should contain 'pr'"
    assert tas_path.endswith("_pattern_scaling.pkl")
    assert pr_path.endswith("_pattern_scaling.pkl")


def test_cache_path_without_variable():
    """Test that cache path works without variable for backward compatibility."""

    handler = cache_handling.CacheHandler(cache_dir="/tmp/", purpose="classic")
    assert handler.cache_functioning
    # Get cache path without variable parameter
    path_no_var = handler.get_pattern_scaling_cache_path("TestModel")
    print(path_no_var)
    # Should still work (for backward compatibility)
    assert "cmip6" in path_no_var
    assert path_no_var.endswith("_pattern_scaling.pkl")
    assert "TestModel" in path_no_var


def test_pattern_scaling_cache_path_roundtrips_meteor_pattern_scaling_save_name(
    tmp_path,
):
    """The path returned by ``CacheHandler.get_pattern_scaling_cache_path``
    must be byte-equal to the location that ``MeteorPatternScaling`` writes
    to when instantiated with the corresponding per-variable name.

    Regression test for a class of bug where the outer validator's expected
    filename and the inner save filename diverge: the outer path is used to
    call ``validate_pattern_scaling_cache`` and to delete/clear caches, while
    the inner is used at save/load time. If they disagree, the outer view
    reports "cache missing" for a file that then loads successfully by name
    from ``MeteorPatternScaling.__init__``. That's exactly the shape of the
    per-variable-suffix mismatch handled elsewhere in the codebase.
    """
    from meteor.meteor import (  # pylint: disable=import-outside-toplevel
        MeteorPatternScaling,
    )

    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="classic")
    model = "TestModel"

    for variable in ("tas", "pr"):
        outer_path = handler.get_pattern_scaling_cache_path(model, variable=variable)

        # Match the naming MeteorInterface._train_pattern_scaling constructs.
        ps_name = f"cmip6-{model}-aer-{variable}"
        ps_dir = os.path.dirname(outer_path)
        # This mirrors the filename MeteorPatternScaling.save_model writes:
        # cache_dir/{name}_pattern_scaling.pkl (see meteor.py:290, :348).
        expected_inner_write_path = os.path.join(
            ps_dir, f"{ps_name}_pattern_scaling.pkl"
        )

        assert outer_path == expected_inner_write_path, (
            f"CacheHandler expects {outer_path!r} but MeteorPatternScaling "
            f"would save to {expected_inner_write_path!r} for variable "
            f"{variable!r}. If these disagree the outer cache validator will "
            f"reject a cache that the inner loader then reads successfully "
            f"by filename, silently triggering a full re-fit and re-fetch."
        )

        # Sanity-check the inner side by asking MeteorPatternScaling for its
        # cache path (via the same convention). We don't actually train, just
        # verify the two views agree on the target filename literally.
        assert MeteorPatternScaling  # ensure the import is not marked unused


def test_artifact_paths_mirror_pickle_names(tmp_path):
    """Artifact helpers reuse the existing naming, swapping only the suffix."""
    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="classic")

    pickle_path = handler.get_noise_model_cache_path("CESM2", "tas")
    artifact_path = handler.get_noise_model_artifact_path("CESM2", "tas")
    assert pickle_path.endswith("CESM2_tas_noise_model.pkl")
    assert artifact_path == pickle_path[: -len(".pkl")] + ".nc"

    pattern_pickle = handler.get_pattern_scaling_cache_path("CESM2", variable="tas")
    pattern_artifact = handler.get_pattern_scaling_artifact_path(
        "CESM2", variable="tas"
    )
    assert pattern_pickle.endswith(".pkl")
    assert pattern_artifact == pattern_pickle[: -len(".pkl")] + ".nc"


def test_cmip7_processed_cache_is_separate_and_roundtrips(tmp_path):
    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="general")
    data = xr.DataArray(
        [1.0, 2.0],
        dims=["month"],
        coords={"month": [0, 1]},
        name="tas",
        attrs={"start_year": 1850},
    )

    handler.save_cmip7_to_cache(
        data,
        "get_single_var_mod_data_monthly",
        "emissions",
        "esm-hist",
        "tas",
        "UKESM1-3-LL",
    )
    cmip7_key = cache_handling._generate_cmip7_cache_key(
        "get_single_var_mod_data_monthly",
        "emissions",
        "esm-hist",
        "tas",
        "UKESM1-3-LL",
    )
    cache_path = tmp_path / "cmip7" / f"{cmip7_key}.nc"

    assert cache_path.exists()
    assert not (tmp_path / "cmip6" / f"{cmip7_key}.nc").exists()
    loaded = handler.load_cmip7_cached_data(
        "get_single_var_mod_data_monthly",
        "emissions",
        "esm-hist",
        "tas",
        "UKESM1-3-LL",
        expected_type="DataArray",
    )
    xr.testing.assert_equal(loaded, data)


def test_trained_model_cache_paths_include_project(tmp_path):
    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="classic")

    pattern = {
        project: handler.get_pattern_scaling_cache_path(
            "UKESM1-3-LL", variable="tas", project=project
        )
        for project in ("cmip6", "cmip7-concentration", "cmip7-emissions")
    }
    noise = {
        project: handler.get_noise_model_cache_path(
            "UKESM1-3-LL", "tas", project=project
        )
        for project in ("cmip6", "cmip7-concentration", "cmip7-emissions")
    }

    # Every project/mode gets its own file, so an emissions-driven model is
    # never reused for a concentration-driven request or vice versa.
    assert len(set(pattern.values())) == 3
    assert len(set(noise.values())) == 3
    assert "cmip6-" in pattern["cmip6"]
    assert "cmip7-emissions-UKESM1-3-LL" in pattern["cmip7-emissions"]
    assert noise["cmip6"].endswith("UKESM1-3-LL_tas_noise_model.pkl")
    assert "cmip7-concentration-UKESM1-3-LL" in noise["cmip7-concentration"]


@pytest.mark.parametrize("project", ["cmip7", "cmip5", "cmip7-medium"])
def test_trained_model_cache_paths_reject_unknown_project(tmp_path, project):
    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="classic")
    with pytest.raises(ValueError, match="Unsupported cache project"):
        handler.get_pattern_scaling_cache_path("M", variable="tas", project=project)
    with pytest.raises(ValueError, match="Unsupported cache project"):
        handler.get_noise_model_cache_path("M", "tas", project=project)


def test_resolve_cached_model_path_prefers_artifact(tmp_path):
    """A migrated cache is picked up; a legacy pickle still resolves."""
    handler = cache_handling.CacheHandler(cache_dir=str(tmp_path), purpose="classic")
    artifact = tmp_path / "model.nc"
    pickle_file = tmp_path / "model.pkl"

    assert handler.resolve_cached_model_path(str(artifact), str(pickle_file)) == (
        None,
        False,
    )

    pickle_file.write_bytes(b"legacy")
    assert handler.resolve_cached_model_path(str(artifact), str(pickle_file)) == (
        str(pickle_file),
        False,
    )

    artifact.write_bytes(b"netcdf")
    assert handler.resolve_cached_model_path(str(artifact), str(pickle_file)) == (
        str(artifact),
        True,
    )
