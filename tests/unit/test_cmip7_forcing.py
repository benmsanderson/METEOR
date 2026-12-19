"""Tests for on-demand CMIP7 ScenarioMIP forcing (no network access)."""

import hashlib
import io
import os
import tarfile

import numpy as np
import pandas as pd
import pytest
from ciceroscm import input_handler

from meteor import cmip7_forcing, scm_input_lib

YEARS = list(range(1750, 1755))
MARKER = cmip7_forcing.CMIP7_SCENARIO_MARKERS["h"]

# variable -> (unit, value in every year)
COMPLETE = {
    "Emissions|CO2|Fossil": ("Mt CO2/yr", 44000.0),
    "Emissions|CO2|Biosphere": ("Mt CO2/yr", 4400.0),
    "Emissions|CH4": ("Mt CH4/yr", 300.0),
    "Emissions|N2O": ("kt N2O/yr", 11000.0),
    "Emissions|SOx": ("Mt SO2/yr", 100.0),
    "Emissions|NOx": ("Mt NO2/yr", 46.0),
    "Emissions|CO": ("Mt CO/yr", 800.0),
    "Emissions|NMVOC": ("Mt VOC/yr", 200.0),
    "Emissions|NH3": ("Mt NH3/yr", 60.0),
    "Emissions|BC": ("Mt BC/yr", 8.0),
    "Emissions|OC": ("Mt OC/yr", 30.0),
}
for _gas in (
    "CFC11 CFC12 CFC113 CFC114 CFC115 CH3Br CCl4 CH3CCl3 HCFC22 HCFC141b "
    "HCFC142b Halon1211 Halon1301 Halon2402 HFC125 HFC134a HFC143a HFC227ea "
    "HFC23 HFC245fa HFC32 HFC4310mee C2F6 C6F14 CF4 SF6"
).split():
    COMPLETE[f"Emissions|{_gas}"] = (f"kt {_gas}/yr", 1.5)

SPLIT = {
    "Emissions|CO2|Fossil": ("Mt CO2/yr", 44000.0),
    "Emissions|CO2|Biosphere": ("Mt CO2/yr", 4400.0),
    "Emissions|BC|Fossil": ("Mt BC/yr", 6.0),
    "Emissions|BC|Biosphere": ("Mt BC/yr", 2.0),
    "Emissions|OC|Fossil": ("Mt OC/yr", 12.0),
    "Emissions|OC|Biosphere": ("Mt OC/yr", 18.0),
}


def _frame(rows, extra_levels):
    index = pd.MultiIndex.from_tuples(
        [(*extra_levels, var, unit) for var, (unit, _) in rows.items()],
        names=["model", "scenario", "variable", "unit"],
    )
    data = np.array([[value] * len(YEARS) for _, value in rows.values()])
    return pd.DataFrame(data, index=index, columns=YEARS)


def _complete():
    return _frame(COMPLETE, (MARKER.model, MARKER.scenario))


def _split():
    return _frame(SPLIT, (MARKER.model, MARKER.scenario))


@pytest.mark.parametrize(
    "name, code",
    [
        ("scen7-h", "h"),
        ("esm-scen7-h", "h"),
        ("esm-scen7-H", "h"),
        ("scen7-vl", "vl"),
        ("ssp245", None),
        ("historical", None),
        (None, None),
    ],
)
def test_scenario_codes(name, code):
    assert cmip7_forcing.cmip7_scenario_code(name) == code


def test_unknown_scen7_code_is_rejected():
    with pytest.raises(ValueError, match="Unknown CMIP7 scenario"):
        cmip7_forcing.cmip7_scenario_code("scen7-xx")


def test_marker_archive_members_match_the_record_layout():
    members = {
        code: marker.complete_emissions_member.rsplit("/", 1)[1]
        for code, marker in cmip7_forcing.CMIP7_SCENARIO_MARKERS.items()
    }
    assert members["h"] == "SSP3_-_High_Emissions_GCAM_8s.feather"
    assert members["vl"] == "SSP1_-_Very_Low_Emissions_REMIND-MAgPIE_3-5-4-11.feather"
    assert members["hl"] == "SSP5_-_Medium-Low_Emissions_a_WITCH_6-0.feather"


def test_conversion_units_and_sector_mapping():
    em = cmip7_forcing.build_cicero_emissions(_complete(), _split())

    assert list(em.index) == YEARS
    assert em.shape[1] == 40
    row = em.loc[1750]
    assert row["CO2"] == pytest.approx(12.0)  # 44000 Mt CO2 -> 12 Pg C
    assert row["CO2.1"] == pytest.approx(1.2)
    assert row["N2O"] == pytest.approx(7.0)  # 11000 kt N2O -> 7 Tg N
    assert row["SO2"] == pytest.approx(50.0)  # Mt SO2 -> Tg S
    assert row["NOx"] == pytest.approx(14.0)  # Mt NO2 -> Mt N
    assert row["HCFC-123"] == 0.0
    # Biosphere aerosol is CICERO-SCM's biomass burning; fossil is BC/OC.
    assert row["BMB_AEROS_BC"] == 2.0 and row["BC"] == 6.0
    assert row["BMB_AEROS_OC"] == 18.0 and row["OC"] == 12.0


def test_unexpected_unit_is_refused():
    complete = _complete().rename(index={"Mt SO2/yr": "Tg S/yr"}, level="unit")
    with pytest.raises(ValueError, match="Unexpected unit"):
        cmip7_forcing.build_cicero_emissions(complete, _split())


def test_written_file_reads_back_through_ciceroscm(tmp_path):
    em = cmip7_forcing.build_cicero_emissions(_complete(), _split())
    path = tmp_path / "scen7-h_em_RCMIP.txt"
    cmip7_forcing.write_cicero_emissions(em, path, reference="doi:x")

    read = input_handler.InputHandler({"nystart": 1750, "nyend": 1754})
    loaded = read.read_emissions(str(path))

    assert loaded.loc[1750, "CO2_FF"] == pytest.approx(12.0)
    assert loaded.loc[1750, "CO2_AFOLU"] == pytest.approx(1.2)
    assert loaded.loc[1754, "BMB_AEROS_OC"] == pytest.approx(18.0)


def test_written_columns_match_packaged_ssp_file(tmp_path):
    em = cmip7_forcing.build_cicero_emissions(_complete(), _split())
    path = tmp_path / "scen7-h_em_RCMIP.txt"
    cmip7_forcing.write_cicero_emissions(em, path, reference="doi:x")

    packaged = scm_input_lib.load_emissions_concentrations_from_name("ssp245")[0]
    ours = input_handler.InputHandler({"nyend": 1754}).read_emissions(str(path))
    assert list(ours.columns) == list(packaged.columns)


def _archive(path, members, writer):
    with tarfile.open(path, "w:gz") as tar:
        for name, frame in members.items():
            buffer = io.BytesIO()
            writer(frame, buffer)
            info = tarfile.TarInfo(name)
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)


def _record_archives(directory, writer):
    """Write stand-ins for the two record archives."""
    _archive(
        directory / "data--interim--complete-emissions.tar.gz",
        {MARKER.complete_emissions_member: _complete().reset_index()},
        writer,
    )
    # The published split holds every marker; add another to check selection.
    other = _frame(SPLIT, ("Other model", "Other scenario")) * 100
    _archive(
        directory / "data--interim--fossil-biosphere-split.tar.gz",
        {cmip7_forcing._SPLIT_MEMBER: pd.concat([other, _split()]).reset_index()},
        writer,
    )


@pytest.fixture
def pickle_archives(tmp_path, monkeypatch):
    """Archives of pickled frames, read via a patched read_feather.

    Exercises the archive handling without needing pyarrow.
    """
    _record_archives(tmp_path, lambda frame, buffer: frame.to_pickle(buffer))
    monkeypatch.setattr(cmip7_forcing.pd, "read_feather", pd.read_pickle)
    calls = []
    monkeypatch.setattr(
        cmip7_forcing,
        "_ensure_archive",
        lambda name, directory: calls.append(name) or tmp_path / name,
    )
    return calls


def test_emissions_file_is_built_once_from_cached_archives(tmp_path, pickle_archives):
    path = cmip7_forcing.cmip7_emissions_file("esm-scen7-h", cache_dir=tmp_path)
    again = cmip7_forcing.cmip7_emissions_file("scen7-h", cache_dir=tmp_path)

    assert path == again == str(tmp_path / "scen7-h_em_RCMIP.txt")
    assert len(pickle_archives) == 2  # archives read once, then the file is reused
    loaded = input_handler.InputHandler({"nyend": 1754}).read_emissions(path)
    assert loaded.loc[1750, "BC"] == pytest.approx(6.0)
    with open(path, encoding="utf-8") as handle:
        assert "doi:10.5281/zenodo.19243739" in handle.read().splitlines()[3]


def test_missing_marker_in_archives_is_reported(tmp_path, pickle_archives):
    with pytest.raises(KeyError, match="not found"):
        cmip7_forcing.cmip7_emissions_file("scen7-vl", cache_dir=tmp_path)


def test_feather_archives_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    _record_archives(tmp_path, lambda frame, buffer: frame.to_feather(buffer))
    monkeypatch.setattr(
        cmip7_forcing, "_ensure_archive", lambda name, directory: tmp_path / name
    )
    path = cmip7_forcing.cmip7_emissions_file("scen7-h", cache_dir=tmp_path)
    loaded = input_handler.InputHandler({"nyend": 1754}).read_emissions(path)
    assert loaded.loc[1754, "OC"] == pytest.approx(12.0)


def test_missing_pyarrow_points_at_the_extra(tmp_path, pickle_archives, monkeypatch):
    def no_pyarrow(_handle):
        raise ImportError("pyarrow")

    monkeypatch.setattr(cmip7_forcing.pd, "read_feather", no_pyarrow)
    with pytest.raises(ImportError, match="'cmip7' extra"):
        cmip7_forcing.cmip7_emissions_file("scen7-h", cache_dir=tmp_path)


def test_non_cmip7_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not a CMIP7"):
        cmip7_forcing.cmip7_emissions_file("ssp245", cache_dir=tmp_path)


def test_default_directory_is_under_the_meteor_cache():
    path = cmip7_forcing.default_cmip7_forcing_dir()
    assert path.endswith(f"scm_inputs{os.sep}cmip7")


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, _size):
        yield self.payload


def test_download_is_verified_and_then_reused(tmp_path, monkeypatch):
    import requests

    payload = b"archive bytes"
    name = "data--interim--complete-emissions.tar.gz"
    monkeypatch.setitem(cmip7_forcing._ARCHIVES, name, hashlib.md5(payload).hexdigest())
    gets = []
    monkeypatch.setattr(
        requests, "get", lambda url, **kwargs: gets.append(url) or _Response(payload)
    )

    first = cmip7_forcing._ensure_archive(name, tmp_path)
    second = cmip7_forcing._ensure_archive(name, tmp_path)

    assert first == second == tmp_path / name
    assert first.read_bytes() == payload
    assert len(gets) == 1
    assert "records/19243739/files/" in gets[0]


def test_checksum_mismatch_is_refused(tmp_path, monkeypatch):
    import requests

    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: _Response(b"not the archive")
    )
    with pytest.raises(OSError, match="Checksum mismatch"):
        cmip7_forcing._ensure_archive(
            "data--interim--complete-emissions.tar.gz", tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_scenario_loader_routes_cmip7_names(tmp_path, monkeypatch):
    em = cmip7_forcing.build_cicero_emissions(_complete(), _split())
    path = tmp_path / "scen7-h_em_RCMIP.txt"
    cmip7_forcing.write_cicero_emissions(em, path, reference="doi:x")
    seen = {}

    def fake_file(name, cache_dir=None):
        seen.update(name=name, cache_dir=cache_dir)
        return str(path)

    monkeypatch.setattr(scm_input_lib, "cmip7_emissions_file", fake_file)
    emissions, concentrations = scm_input_lib.load_emissions_concentrations_from_name(
        "scen7-h", cache_dir="somewhere"
    )

    assert seen == {"name": "scen7-h", "cache_dir": "somewhere"}
    assert emissions.loc[1750, "CO2_FF"] == pytest.approx(12.0)
    assert concentrations.index[0] <= 1750
