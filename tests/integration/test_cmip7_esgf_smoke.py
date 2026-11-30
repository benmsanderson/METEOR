import os

import pytest

from meteor.cmip7_meteor_data_getter import Cmip7MeteorDataGetter

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("METEOR_RUN_ESGF_SMOKE") != "1",
        reason="Set METEOR_RUN_ESGF_SMOKE=1 to enable the live ESGF smoke test.",
    ),
]


def test_cmip7_esgf_opens_bounded_monthly_tas(tmp_path):
    getter = Cmip7MeteorDataGetter(
        models="UKESM1-3-LL",
        flds="tas",
        scenario_family="emissions",
        search_options={
            "file_start": "1850-01-01",
            "file_end": "1851-01-01",
        },
        prefer_streaming=True,
        enable_cache=True,
        cache_dir=str(tmp_path / "cache"),
    )

    monthly = getter.get_single_var_mod_data_monthly("esm-hist", "tas", "UKESM1-3-LL")

    assert monthly.name == "tas"
    assert monthly.dims == ("ens", "month", "lat", "lon")
    assert monthly.sizes["month"] > 0
    assert monthly.attrs["start_year"] == 1850
