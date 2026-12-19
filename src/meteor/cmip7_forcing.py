"""
CMIP7 ScenarioMIP emissions as CICERO-SCM input, fetched on demand.

METEOR does not ship CMIP7 scenario data. The first time a ``scen7-*`` (or
``esm-scen7-*``) forcing is requested, the harmonised emissions are
downloaded from the CMIP7 ScenarioMIP GHG forcing record on Zenodo
(Nicholls et al., version 1.1.0, CC-BY-4.0), checked against the record's
published checksums, converted to CICERO-SCM's ``*_em_RCMIP.txt`` layout and
stored under ``<cache_dir>/scm_inputs/cmip7/``.

CICERO-SCM is run emission-driven (``conc_run=False``), so after the
emissions start year (1850) every concentration is computed from these
emissions. Concentrations are read only for the years before 1850, which
are the same for every scenario; the packaged SSP2-4.5 concentration file
supplies them.

Source
------
Nicholls, Z., Bockting, F., Meinshausen, M., Pflüger, M. and Lewis, J.:
CMIP7 ScenarioMIP GHG Forcing (1.1.0), Zenodo,
https://doi.org/10.5281/zenodo.19243739, 2026.
"""

import hashlib
import logging
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

ZENODO_RECORD_ID = "19243739"
ZENODO_DOI = "10.5281/zenodo.19243739"
CITATION = (
    "Nicholls, Z., Bockting, F., Meinshausen, M., Pflüger, M. and Lewis, J.: "
    "CMIP7 ScenarioMIP GHG Forcing (1.1.0), Zenodo, "
    f"https://doi.org/{ZENODO_DOI} (CC-BY-4.0)"
)

# Archive name -> published md5 checksum (Zenodo record 19243739).
_ARCHIVES = {
    "data--interim--complete-emissions.tar.gz": "37195a11f58b43064fc44f16b9b64783",
    "data--interim--fossil-biosphere-split.tar.gz": (
        "6a500f499d67615593b498ab34db05ef"
    ),
}
_SPLIT_MEMBER = "data/interim/fossil-biosphere-split/fossil-bio-split-markers.feather"
_COMPLETE_DIR = "data/interim/complete-emissions"


@dataclass(frozen=True)
class Cmip7Marker:
    """The integrated-assessment run behind one CMIP7 scenario code."""

    model: str
    scenario: str

    @property
    def complete_emissions_member(self) -> str:
        """Return the archive member holding this marker's emissions."""
        stem = f"{self.scenario}_{self.model}".replace(" ", "_").replace(".", "-")
        return f"{_COMPLETE_DIR}/{stem}.feather"


# Scenario code -> marker, as assigned in the record's
# src/cmip7_scenariomip_ghg_generation/references.py.
CMIP7_SCENARIO_MARKERS = {
    "vl": Cmip7Marker("REMIND-MAgPIE 3.5-4.11", "SSP1 - Very Low Emissions"),
    "ln": Cmip7Marker("AIM 3.0", "SSP2 - Low Overshoot_a"),
    "l": Cmip7Marker("MESSAGEix-GLOBIOM-GAINS 2.1-M-R12", "SSP2 - Low Emissions"),
    "ml": Cmip7Marker("COFFEE 1.6", "SSP2 - Medium-Low Emissions"),
    "m": Cmip7Marker("IMAGE 3.4", "SSP2 - Medium Emissions"),
    "hl": Cmip7Marker("WITCH 6.0", "SSP5 - Medium-Low Emissions_a"),
    "h": Cmip7Marker("GCAM 8s", "SSP3 - High Emissions"),
}

_SCENARIO_PATTERN = re.compile(r"^(?:esm-)?scen7-([a-z]+)$", re.IGNORECASE)

_MT_CO2_TO_PG_C = 12.0 / 44.0 / 1000.0
_KT_N2O_TO_TG_N = 28.0 / 44.0 / 1000.0
_MT_SO2_TO_TG_S = 32.0 / 64.0
_MT_NO2_TO_MT_N = 14.0 / 46.0

# CICERO-SCM emissions columns, in file order:
# (Component, Unit, source variable, conversion factor).
# ``source`` names a CMIP7 variable; "Fossil"/"Biosphere" suffixes come
# from the fossil/biosphere split, everything else from the complete set.
# Biosphere BC/OC (AFOLU, dominated by open burning) is CICERO-SCM's
# biomass-burning aerosol (BMB_AEROS_*); the fossil part is BC/OC.
# CICERO-SCM's SO2, NOx, CO, NMVOC and NH3 are totals.
_COLUMNS = [
    ("CO2", "Pg_C", "fossil_fuel", "Emissions|CO2|Fossil", _MT_CO2_TO_PG_C),
    ("CO2", "Pg_C", "landuse", "Emissions|CO2|Biosphere", _MT_CO2_TO_PG_C),
    ("CH4", "Tg", "total", "Emissions|CH4", 1.0),
    ("N2O", "Tg_N", "total", "Emissions|N2O", _KT_N2O_TO_TG_N),
    ("SO2", "Tg_S", "total", "Emissions|SOx", _MT_SO2_TO_TG_S),
    ("CFC-11", "Gg", "total", "Emissions|CFC11", 1.0),
    ("CFC-12", "Gg", "total", "Emissions|CFC12", 1.0),
    ("CFC-113", "Gg", "total", "Emissions|CFC113", 1.0),
    ("CFC-114", "Gg", "total", "Emissions|CFC114", 1.0),
    ("CFC-115", "Gg", "total", "Emissions|CFC115", 1.0),
    ("CH3Br", "Gg", "total", "Emissions|CH3Br", 1.0),
    ("CCl4", "Gg", "total", "Emissions|CCl4", 1.0),
    ("CH3CCl3", "Gg", "total", "Emissions|CH3CCl3", 1.0),
    ("HCFC-22", "Gg", "total", "Emissions|HCFC22", 1.0),
    ("HCFC-141b", "Gg", "total", "Emissions|HCFC141b", 1.0),
    ("HCFC-123", "Gg", "total", None, 0.0),  # not in CMIP7; zero as in RCMIP
    ("HCFC-142b", "Gg", "total", "Emissions|HCFC142b", 1.0),
    ("H-1211", "Gg", "total", "Emissions|Halon1211", 1.0),
    ("H-1301", "Gg", "total", "Emissions|Halon1301", 1.0),
    ("H-2402", "Gg", "total", "Emissions|Halon2402", 1.0),
    ("HFC125", "Gg", "total", "Emissions|HFC125", 1.0),
    ("HFC134a", "Gg", "total", "Emissions|HFC134a", 1.0),
    ("HFC143a", "Gg", "total", "Emissions|HFC143a", 1.0),
    ("HFC227ea", "Gg", "total", "Emissions|HFC227ea", 1.0),
    ("HFC23", "Gg", "total", "Emissions|HFC23", 1.0),
    ("HFC245fa", "Gg", "total", "Emissions|HFC245fa", 1.0),
    ("HFC32", "Gg", "total", "Emissions|HFC32", 1.0),
    ("HFC4310mee", "Gg", "total", "Emissions|HFC4310mee", 1.0),
    ("C2F6", "Gg", "total", "Emissions|C2F6", 1.0),
    ("C6F14", "Gg", "total", "Emissions|C6F14", 1.0),
    ("CF4", "Gg", "total", "Emissions|CF4", 1.0),
    ("SF6", "Gg", "total", "Emissions|SF6", 1.0),
    ("NOx", "Mt_N", "total", "Emissions|NOx", _MT_NO2_TO_MT_N),
    ("CO", "Mt", "total", "Emissions|CO", 1.0),
    ("NMVOC", "Mt", "total", "Emissions|NMVOC", 1.0),
    ("NH3", "Mt", "total", "Emissions|NH3", 1.0),
    ("BMB_AEROS_BC", "Tg", "total", "Emissions|BC|Biosphere", 1.0),
    ("BMB_AEROS_OC", "Tg", "total", "Emissions|OC|Biosphere", 1.0),
    ("BC", "Tg", "total", "Emissions|BC|Fossil", 1.0),
    ("OC", "Tg", "total", "Emissions|OC|Fossil", 1.0),
]

# Expected CMIP7 units, checked so a changed source cannot be mis-scaled.
_EXPECTED_UNITS = {
    "Emissions|CO2|Fossil": "Mt CO2/yr",
    "Emissions|CO2|Biosphere": "Mt CO2/yr",
    "Emissions|CH4": "Mt CH4/yr",
    "Emissions|N2O": "kt N2O/yr",
    "Emissions|SOx": "Mt SO2/yr",
    "Emissions|NOx": "Mt NO2/yr",
    "Emissions|CO": "Mt CO/yr",
    "Emissions|NMVOC": "Mt VOC/yr",
    "Emissions|NH3": "Mt NH3/yr",
    "Emissions|BC|Fossil": "Mt BC/yr",
    "Emissions|BC|Biosphere": "Mt BC/yr",
    "Emissions|OC|Fossil": "Mt OC/yr",
    "Emissions|OC|Biosphere": "Mt OC/yr",
}


def cmip7_scenario_code(name):
    """Return the CMIP7 scenario code for a forcing name, or None.

    Parameters
    ----------
    name : str
        Scenario or experiment name, such as ``"scen7-h"`` or
        ``"esm-scen7-H"``. Matching ignores case.

    Returns
    -------
    str or None
        The code (``"h"``, ``"vl"``, ...), or None when ``name`` is not a
        CMIP7 ScenarioMIP scenario.

    Raises
    ------
    ValueError
        If ``name`` looks like a CMIP7 scenario but the code is unknown.
    """
    if not isinstance(name, str):
        return None
    match = _SCENARIO_PATTERN.fullmatch(name)
    if match is None:
        return None
    code = match.group(1).lower()
    if code not in CMIP7_SCENARIO_MARKERS:
        raise ValueError(
            f"Unknown CMIP7 scenario {name!r}; known codes: "
            f"{', '.join(sorted(CMIP7_SCENARIO_MARKERS))}"
        )
    return code


def is_cmip7_scenario(name):
    """Return whether ``name`` is a CMIP7 ScenarioMIP scenario."""
    return cmip7_scenario_code(name) is not None


def _year_columns(frame):
    return [col for col in frame.columns if isinstance(col, (int, np.integer))]


def _rows_by_variable(frame):
    """Index a CMIP7 emissions frame by variable, keeping year columns.

    Year columns are normalised to ``int`` (feather round-trips can return
    them as strings).
    """
    flat = frame.reset_index(drop=isinstance(frame.index, pd.RangeIndex))
    flat = flat.rename(
        columns=lambda col: int(col) if isinstance(col, str) and col.isdigit() else col
    )
    duplicated = flat["variable"].duplicated()
    if duplicated.any():
        raise ValueError(
            "CMIP7 emissions have duplicate variables: "
            f"{sorted(flat.loc[duplicated, 'variable'])}"
        )
    return flat.set_index("variable")


def build_cicero_emissions(complete, split):
    """Convert one marker's CMIP7 emissions to CICERO-SCM columns.

    Parameters
    ----------
    complete : pd.DataFrame
        The marker's complete emissions (index levels include ``variable``
        and ``unit``; one integer column per year).
    split : pd.DataFrame
        The marker's fossil/biosphere split, same layout.

    Returns
    -------
    pd.DataFrame
        Years as index, one column per entry of the CICERO-SCM emissions
        file, in file order (the two CO2 columns are ``CO2`` and
        ``CO2.1``, as ``ciceroscm`` names them on reading).
    """
    complete_rows = _rows_by_variable(complete)
    split_rows = _rows_by_variable(split)
    years = _year_columns(complete_rows)
    if _year_columns(split_rows) != years:
        raise ValueError("Complete emissions and fossil/biosphere split years differ")

    def source_row(variable):
        rows = split_rows if variable.endswith(("|Fossil", "|Biosphere")) else None
        if rows is None or variable not in rows.index:
            rows = complete_rows
        if variable not in rows.index:
            raise KeyError(f"CMIP7 emissions are missing {variable!r}")
        expected = _EXPECTED_UNITS.get(variable)
        unit = rows.loc[variable, "unit"]
        if expected is not None and unit != expected:
            raise ValueError(
                f"Unexpected unit for {variable!r}: {unit!r} (expected {expected!r})"
            )
        values = rows.loc[variable, years].astype(float).to_numpy()
        if not np.all(np.isfinite(values)):
            raise ValueError(f"CMIP7 emissions for {variable!r} contain gaps")
        return values

    columns = {}
    for index, (component, _, _, variable, factor) in enumerate(_COLUMNS):
        name = "CO2.1" if index == 1 else component
        if variable is None:
            columns[name] = np.zeros(len(years))
        else:
            columns[name] = source_row(variable) * factor
    return pd.DataFrame(columns, index=pd.Index(years, name="year"))


def write_cicero_emissions(emissions, path, reference):
    """Write emissions in CICERO-SCM's ``*_em_RCMIP.txt`` layout.

    Parameters
    ----------
    emissions : pd.DataFrame
        Output of :func:`build_cicero_emissions`.
    path : str or Path
        Destination file.
    reference : str
        Text for the ``Reference`` header row (no whitespace).
    """
    header = [
        "Component\t" + "\t".join(col[0] for col in _COLUMNS),
        "Unit\t" + "\t".join(col[1] for col in _COLUMNS),
        "Description\t" + "\t".join(col[2] for col in _COLUMNS),
        "Reference\t" + "\t".join(reference for _ in _COLUMNS),
    ]
    body = [
        f"{year}\t" + "\t".join(f"{value:.8f}" for value in row)
        for year, row in zip(emissions.index, emissions.to_numpy())
    ]
    tmp_path = Path(f"{path}.tmp")
    tmp_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_archive(name, download_dir):
    """Download one record archive unless a verified copy is cached."""
    path = Path(download_dir) / name
    expected = _ARCHIVES[name]
    if path.exists() and _md5(path) == expected:
        return path

    import requests  # pylint: disable=import-outside-toplevel

    url = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{name}?download=1"
    LOGGER.info("Downloading %s", url)
    tmp_path = Path(f"{path}.part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(tmp_path, "wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
    actual = _md5(tmp_path)
    if actual != expected:
        tmp_path.unlink(missing_ok=True)
        raise OSError(
            f"Checksum mismatch for {name} from Zenodo record {ZENODO_RECORD_ID}: "
            f"got {actual}, expected {expected}"
        )
    os.replace(tmp_path, path)
    return path


def _read_feather_member(archive, member):
    with tarfile.open(archive, "r:gz") as tar:
        try:
            handle = tar.extractfile(member)
        except KeyError as exc:
            raise KeyError(f"{member!r} not found in {archive.name}") from exc
        if handle is None:  # pragma: no cover - a directory, not a file
            raise KeyError(f"{member!r} in {archive.name} is not a file")
        try:
            return pd.read_feather(handle)
        except ImportError as exc:
            raise ImportError(
                "Reading CMIP7 forcing requires pyarrow; install METEOR with "
                "the 'cmip7' extra."
            ) from exc


_METADATA_COLUMNS = ("model", "scenario", "region", "variable", "unit")


def _marker_split(split, marker):
    flat = split.reset_index(drop=isinstance(split.index, pd.RangeIndex))
    selected = flat.loc[
        (flat["model"] == marker.model) & (flat["scenario"] == marker.scenario)
    ]
    if selected.empty:
        raise KeyError(
            f"No fossil/biosphere split for {marker.model} / {marker.scenario}"
        )
    return selected.set_index([c for c in _METADATA_COLUMNS if c in flat.columns])


def default_cmip7_forcing_dir():
    """Return the default cache directory for converted CMIP7 forcing."""
    from .cache_handling import (  # pylint: disable=import-outside-toplevel
        find_suitable_cache_location,
    )

    return os.path.join(find_suitable_cache_location(), "scm_inputs", "cmip7")


def cmip7_emissions_file(name, cache_dir=None):
    """Return a CICERO-SCM emissions file for a CMIP7 scenario.

    The file is built on first use from the Zenodo record and reused
    afterwards. Concentration- and emissions-driven experiments of one
    scenario (``scen7-h``, ``esm-scen7-h``) share a file, because
    CICERO-SCM always runs emission-driven here.

    Parameters
    ----------
    name : str
        CMIP7 scenario or experiment name, such as ``"scen7-h"``.
    cache_dir : str, optional
        Directory for the downloaded archives and converted files.
        Defaults to ``<METEOR cache>/scm_inputs/cmip7``.

    Returns
    -------
    str
        Path to the ``scen7-<code>_em_RCMIP.txt`` file.
    """
    code = cmip7_scenario_code(name)
    if code is None:
        raise ValueError(f"{name!r} is not a CMIP7 ScenarioMIP scenario")
    target_dir = Path(cache_dir or default_cmip7_forcing_dir())
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"scen7-{code}_em_RCMIP.txt"
    if path.exists():
        return str(path)

    print(
        f"📥 Building CICERO-SCM emissions for scen7-{code} from Zenodo record "
        f"{ZENODO_RECORD_ID} (~2 MB, once).\n   Please cite: {CITATION}"
    )
    marker = CMIP7_SCENARIO_MARKERS[code]
    complete_archive = _ensure_archive(
        "data--interim--complete-emissions.tar.gz", target_dir
    )
    split_archive = _ensure_archive(
        "data--interim--fossil-biosphere-split.tar.gz", target_dir
    )
    complete = _read_feather_member(complete_archive, marker.complete_emissions_member)
    split = _marker_split(_read_feather_member(split_archive, _SPLIT_MEMBER), marker)
    emissions = build_cicero_emissions(complete, split)
    write_cicero_emissions(emissions, path, reference=f"doi:{ZENODO_DOI}")
    return str(path)
