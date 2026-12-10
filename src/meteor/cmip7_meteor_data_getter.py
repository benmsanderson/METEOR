"""Discover complete CMIP7 training datasets through ESGF."""

import os
import pickle  # nosec B403
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd

from .cache_handling import CacheHandler, find_suitable_cache_location
from .cmip7_config import (
    CMIP7_CO2_EXPERIMENT,
    DEFAULT_CMIP7_SCENARIO_MODE,
    get_cmip7_scenario_mode,
    get_cmip7_training_experiments,
    get_cmip7_variable,
)
from .cmip_data_utils import (
    make_xarray_with_correct_dims,
    monthly_dataarray_from_dataset,
    stitch_experiment_dataarrays,
    yearly_dataarray_from_monthly,
)

_VARIANT_LABEL_PATTERN = re.compile(r"^r(\d+)i(\d+)p(\d+)f(\d+)$")
_RESERVED_SEARCH_FACETS = {
    "activity_id",
    "experiment_id",
    "frequency",
    "project",
    "source_id",
    "variable_branding_suffix",
    "variable_id",
}


def _load_esgf_catalog_factory() -> Callable[[], Any]:
    try:
        from intake_esgf import ESGFCatalog  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError(
            "CMIP7 discovery requires intake-esgf; install METEOR with the "
            "'cmip7' extra."
        ) from exc
    return ESGFCatalog


def _parse_variant_label(label: object) -> tuple[int, int, int, int] | None:
    if not isinstance(label, str):
        return None
    match = _VARIANT_LABEL_PATTERN.fullmatch(label)
    if match is None:
        return None
    return tuple(int(component) for component in match.groups())


def _normalise_member_labels(
    frame: pd.DataFrame, variable: str
) -> tuple[pd.DataFrame, int]:
    """Standardize CMIP7 variant labels and legacy member IDs."""
    normalized = frame.copy()
    if normalized.empty:
        normalized["member_id"] = pd.Series(dtype=object)
        return normalized, 0

    variant_labels = normalized.get(
        "variant_label", pd.Series(index=normalized.index, dtype=object)
    )
    legacy_members = normalized.get(
        "member_id", pd.Series(index=normalized.index, dtype=object)
    )
    both_present = variant_labels.notna() & legacy_members.notna()
    mismatched = both_present & (variant_labels != legacy_members)
    if mismatched.any():
        values = normalized.loc[mismatched, ["variant_label", "member_id"]]
        raise ValueError(
            f"Conflicting variant_label and member_id values for {variable}: "
            f"{values.head(3).to_dict(orient='records')}"
        )

    normalized["member_id"] = variant_labels.combine_first(legacy_members)
    parsed = normalized["member_id"].map(_parse_variant_label)
    invalid_count = int(parsed.isna().sum())
    normalized = normalized.loc[parsed.notna()].copy()
    return normalized, invalid_count


class Cmip7MeteorDataGetter:
    """Search CMIP7 ESGF metadata and select complete training members.

    The returned ``df_all`` has the same experiment-by-field nesting as the
    CMIP6 getter. Each DataFrame contains one selected ESGF record per model,
    with the original ``variant_label`` retained and a normalized
    ``member_id`` column available for downstream code.
    """

    def __init__(
        self,
        models: str | Sequence[str] | None = None,
        flds: str | Sequence[str] | None = None,
        scenario_mode: str = DEFAULT_CMIP7_SCENARIO_MODE,
        search_options: Mapping[str, Any] | None = None,
        dataset_open_options: Mapping[str, Any] | None = None,
        prefer_streaming: bool | None = None,
        enable_cache: bool = False,
        cache_dir: str | None = None,
        esgf_cache_dir: str | None = None,
        cache_handler: CacheHandler | None = None,
        catalog_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.filter_models = self._normalise_models(models)
        self.flds = self._normalise_fields(flds)
        self.scenario_mode = scenario_mode
        self.mode_experiments = get_cmip7_scenario_mode(scenario_mode)
        # Trained-model caches are keyed per mode so that concentration- and
        # emissions-driven models for the same source_id never collide.
        self.cache_project = f"cmip7-{scenario_mode}"
        self.exps = list(get_cmip7_training_experiments(scenario_mode))
        self.search_options = dict(search_options or {})
        self.dataset_open_options = dict(dataset_open_options or {})
        self.prefer_streaming = prefer_streaming
        self.enable_cache = enable_cache
        if self.enable_cache:
            if cache_handler is None:
                cache_handler = CacheHandler(cache_dir=cache_dir, purpose="cmip7")
            self.cache_handler = cache_handler
            self.enable_cache = cache_handler.cache_functioning
        else:
            self.cache_handler = cache_handler
        cache_root = (
            cache_dir
            or (cache_handler.cache_dir if cache_handler is not None else None)
            or find_suitable_cache_location()
        )
        self.esgf_cache_dir = str(
            Path(esgf_cache_dir or Path(cache_root) / "cmip7" / "esgf").expanduser()
        )
        Path(self.esgf_cache_dir).mkdir(parents=True, exist_ok=True)
        reserved_options = _RESERVED_SEARCH_FACETS.intersection(self.search_options)
        if reserved_options:
            raise ValueError(
                "search_options cannot override required CMIP7 facets: "
                f"{', '.join(sorted(reserved_options))}"
            )

        make_catalog = catalog_factory or _load_esgf_catalog_factory()
        self.search_queries: dict[str, dict[str, Any]] = {}
        self.catalogs: dict[str, pd.DataFrame] = {}
        self.esgf_catalogs: dict[str, Any] = {}
        self.invalid_member_rows: dict[str, int] = {}

        for field in self.flds:
            variable = get_cmip7_variable(field)
            facets: dict[str, Any] = {
                "project": "CMIP7",
                "experiment_id": self.exps,
                **variable.search_facets,
                **self.search_options,
            }
            if self.filter_models is not None:
                facets["source_id"] = self.filter_models
            self.search_queries[field] = facets.copy()

            try:
                catalog = make_catalog()
                catalog.local_cache = [Path(self.esgf_cache_dir)]
                result = catalog.search(quiet=True, **facets)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"CMIP7 ESGF search failed for {field!r} in the "
                    f"{scenario_mode!r} scenario mode."
                ) from exc

            raw_frame = getattr(result, "df", None)
            if not isinstance(raw_frame, pd.DataFrame):
                raise TypeError(
                    f"CMIP7 ESGF search for {field!r} did not return a DataFrame."
                )
            frame = cast(pd.DataFrame, raw_frame)
            if not frame.empty:
                required_columns = {"source_id", "experiment_id"}
                missing_columns = required_columns.difference(frame.columns)
                if missing_columns:
                    raise ValueError(
                        f"CMIP7 search results for {field!r} are missing columns: "
                        f"{', '.join(sorted(missing_columns))}"
                    )
                if not {"variant_label", "member_id"}.intersection(frame.columns):
                    raise ValueError(
                        f"CMIP7 search results for {field!r} have no "
                        "variant_label or member_id column."
                    )
            else:
                required_columns = {"source_id", "experiment_id"}
                missing_columns = required_columns.difference(frame.columns)
                if missing_columns:
                    frame = frame.reindex(
                        columns=[*frame.columns, *sorted(missing_columns)]
                    )

            normalized, invalid_count = _normalise_member_labels(frame, field)
            self.catalogs[field] = normalized
            self.esgf_catalogs[field] = result
            self.invalid_member_rows[field] = invalid_count

        self.df_all: list[list[pd.DataFrame]] = [[] for _ in self.exps]
        self.selected_members: dict[str, str] = {}
        self.selected_grids: dict[str, str | None] = {}
        self.incomplete_models: dict[str, str] = {}
        self.models = self._select_complete_models()

        if not self.models:
            requested = self.filter_models or sorted(
                {
                    str(model)
                    for frame in self.catalogs.values()
                    for model in frame.get(
                        "source_id", pd.Series(dtype=object)
                    ).dropna()
                }
            )
            details = "; ".join(
                f"{model}: {reason}" for model, reason in self.incomplete_models.items()
            )
            if not details:
                details = "the ESGF searches returned no usable records"
            raise ValueError(
                f"No complete CMIP7 {scenario_mode} member found for fields "
                f"{self.flds} and experiments {self.exps}. Requested models: "
                f"{requested}. {details}"
            )

    @staticmethod
    def _normalise_models(
        models: str | Sequence[str] | None,
    ) -> list[str] | None:
        if models is None:
            return None
        values = [models] if isinstance(models, str) else list(models)
        normalized = sorted({str(model) for model in values if str(model)})
        return normalized or None

    @staticmethod
    def _normalise_fields(flds: str | Sequence[str] | None) -> list[str]:
        if flds is None:
            fields = ["tas", "pr"]
        else:
            fields = [flds] if isinstance(flds, str) else list(flds)
        if not fields:
            raise ValueError("At least one CMIP7 field must be requested.")
        for field in fields:
            get_cmip7_variable(field)
        if len(set(fields)) != len(fields):
            raise ValueError("CMIP7 fields must not contain duplicates.")
        return fields

    def _select_complete_models(self) -> list[str]:
        available_models = {
            str(model)
            for frame in self.catalogs.values()
            for model in frame.get("source_id", pd.Series(dtype=object)).dropna()
        }
        candidates = self.filter_models or sorted(available_models)
        selected_rows: dict[tuple[str, str], list[dict[str, Any]]] = {
            (experiment, field): [] for experiment in self.exps for field in self.flds
        }
        complete_models = []

        for model in candidates:
            member_rows: dict[
                tuple[str, str],
                dict[tuple[tuple[int, int, int, int], str | None], str],
            ] = {}
            for experiment in self.exps:
                for field in self.flds:
                    frame = self.catalogs[field]
                    records = frame.loc[
                        (frame["source_id"].astype(str) == model)
                        & (frame["experiment_id"] == experiment)
                    ]
                    cell_members = {}
                    for _, record in records.iterrows():
                        member_id = record["member_id"]
                        parsed = _parse_variant_label(member_id)
                        if parsed is not None:
                            grid_label = record.get("grid_label")
                            if pd.isna(grid_label):
                                grid_label = None
                            else:
                                grid_label = str(grid_label)
                            cell_members[(parsed, grid_label)] = member_id
                    member_rows[(experiment, field)] = cell_members

            available_sets = [set(values) for values in member_rows.values()]
            common_members = (
                set.intersection(*available_sets) if available_sets else set()
            )
            if not common_members:
                missing_cells = [
                    f"{field}@{experiment}"
                    for (experiment, field), members in member_rows.items()
                    if not members
                ]
                if missing_cells:
                    reason = f"missing records for {', '.join(missing_cells)}"
                else:
                    common_identities = set.intersection(
                        *[
                            {member[0][:3] for member in members}
                            for members in member_rows.values()
                        ]
                    )
                    if common_identities:
                        identity = min(common_identities)
                        labels = []
                        for (experiment, field), members in member_rows.items():
                            matching_labels = sorted(
                                label
                                for member, label in members.items()
                                if member[0][:3] == identity
                            )
                            labels.append(
                                f"{field}@{experiment}={','.join(matching_labels)}"
                            )
                        shared_f = set.intersection(
                            *[
                                {
                                    member[0][3]
                                    for member in members
                                    if member[0][:3] == identity
                                }
                                for members in member_rows.values()
                            ]
                        )
                        reason = (
                            "no shared grid_label for common member "
                            f"r{identity[0]}i{identity[1]}p{identity[2]}"
                            if shared_f
                            else "forcing index f is inconsistent for shared "
                            f"r{identity[0]}i{identity[1]}p{identity[2]}: "
                            + "; ".join(labels)
                        )
                    else:
                        reason = (
                            "no shared r/i/p identity across all requested "
                            "variables and experiments"
                        )
                invalid_counts = [
                    f"{field}: {count} malformed member label(s)"
                    for field, count in self.invalid_member_rows.items()
                    if count
                ]
                if invalid_counts:
                    reason += "; " + "; ".join(invalid_counts)
                self.incomplete_models[model] = reason
                continue

            selected_member, selected_grid = min(
                common_members,
                key=lambda item: (item[0], item[1] or ""),
            )
            complete_models.append(model)
            self.selected_members[model] = self._format_member(selected_member)
            self.selected_grids[model] = selected_grid

            for experiment in self.exps:
                for field in self.flds:
                    frame = self.catalogs[field]
                    member_id = member_rows[(experiment, field)][
                        (selected_member, selected_grid)
                    ]
                    records = frame.loc[
                        (frame["source_id"].astype(str) == model)
                        & (frame["experiment_id"] == experiment)
                        & (frame["member_id"] == member_id)
                    ]
                    if "grid_label" in records:
                        if selected_grid is None:
                            records = records.loc[records["grid_label"].isna()]
                        else:
                            records = records.loc[
                                records["grid_label"].astype(str) == selected_grid
                            ]
                    if not records.empty:
                        selected_rows[(experiment, field)].append(
                            records.iloc[0].to_dict()
                        )

        self.df_all = [
            [
                (
                    pd.DataFrame(selected_rows[(experiment, field)])
                    if selected_rows[(experiment, field)]
                    else self.catalogs[field].iloc[0:0].copy()
                )
                for field in self.flds
            ]
            for experiment in self.exps
        ]
        return complete_models

    @staticmethod
    def _format_member(member: tuple[int, int, int, int]) -> str:
        realization, initialization, physics, forcing = member
        return f"r{realization}i{initialization}p{physics}f{forcing}"

    def get_models_avail(self) -> list[str]:
        """Return models with a complete member for this request."""
        return list(self.models)

    def check_if_model_has_data(self, model: str) -> bool:
        """Return whether a model has a complete member for this request."""
        return model in self.selected_members

    def get_member(self, model: str) -> str:
        """Return the selected full variant label for a model."""
        try:
            return self.selected_members[model]
        except KeyError as exc:
            reason = self.incomplete_models.get(
                model, "model was not requested or found"
            )
            raise KeyError(f"No complete CMIP7 member for {model}: {reason}") from exc

    def _selected_record(self, exp: str, fld: str, model: str) -> pd.DataFrame:
        if exp not in self.exps:
            raise KeyError(
                f"CMIP7 getter does not handle experiment {exp!r}; available: "
                f"{self.exps}"
            )
        if fld not in self.flds:
            raise KeyError(
                f"CMIP7 getter does not handle field {fld!r}; available: {self.flds}"
            )
        member = self.get_member(model)
        selected = self.df_all[self.exps.index(exp)][self.flds.index(fld)]
        selected = selected.loc[
            (selected["source_id"].astype(str) == model)
            & (selected["member_id"] == member)
        ]
        if selected.empty:
            raise KeyError(f"No CMIP7 catalog record for {model}/{exp}/{fld}/{member}.")
        return selected.iloc[[0]].copy()

    def get_single_var_mod_data(self, exp: str, fld: str, model: str):
        """Open the selected raw CMIP7 dataset for one experiment and field."""
        if self.enable_cache:
            cached = self.cache_handler.load_cmip7_cached_data(
                "get_single_var_mod_data",
                self.scenario_mode,
                exp,
                fld,
                model,
                expected_type="Dataset",
            )
            if cached is not None:
                return cached

        selected = self._selected_record(exp, fld, model)
        catalog = self.esgf_catalogs[fld].clone()
        catalog.df = selected
        for bound in ("file_start", "file_end"):
            if hasattr(self.esgf_catalogs[fld], bound):
                setattr(catalog, bound, getattr(self.esgf_catalogs[fld], bound))
        open_options = {**self.dataset_open_options, "decode_times": False}

        try:
            datasets = catalog.to_dataset_dict(
                add_measures=False,
                quiet=True,
                prefer_streaming=self.prefer_streaming,
                open_kwargs=open_options,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to open CMIP7 dataset for model={model!r}, "
                f"experiment={exp!r}, variable={fld!r}, project='CMIP7'."
            ) from exc

        if not datasets:
            raise ValueError(
                f"CMIP7 returned no dataset for model={model!r}, "
                f"experiment={exp!r}, variable={fld!r}, project='CMIP7'."
            )
        if len(datasets) != 1:
            raise ValueError(
                f"Expected one CMIP7 dataset for model={model!r}, "
                f"experiment={exp!r}, variable={fld!r}; got {len(datasets)}."
            )

        dataset = next(iter(datasets.values()))
        if "time" not in dataset.coords:
            raise ValueError(
                f"CMIP7 dataset for model={model!r}, experiment={exp!r}, "
                f"variable={fld!r} has no time coordinate."
            )
        dataset = dataset.sortby("time")
        variable = get_cmip7_variable(fld)
        if variable.output_name not in dataset.data_vars:
            raise KeyError(
                f"CMIP7 dataset for model={model!r}, experiment={exp!r}, "
                f"variable={fld!r} does not contain expected output variable "
                f"{variable.output_name!r}; found {list(dataset.data_vars)}."
            )
        if variable.output_name != fld:
            dataset = dataset.rename({variable.output_name: fld})

        control_experiment = get_cmip7_training_experiments(self.scenario_mode)[0]
        if exp == control_experiment and dataset.sizes.get("time", 0) > 1800:
            dataset = dataset.isel(time=slice(0, 1800))
        if self.enable_cache:
            self.cache_handler.save_cmip7_to_cache(
                dataset,
                "get_single_var_mod_data",
                self.scenario_mode,
                exp,
                fld,
                model,
            )
        return dataset

    def get_single_var_mod_data_monthly(self, exp: str, fld: str, model: str):
        """Return one selected dataset in METEOR's monthly DataArray layout."""
        if self.enable_cache:
            cached = self.cache_handler.load_cmip7_cached_data(
                "get_single_var_mod_data_monthly",
                self.scenario_mode,
                exp,
                fld,
                model,
                expected_type="DataArray",
            )
            if cached is not None:
                return cached
        dataset = self.get_single_var_mod_data(exp, fld, model)
        monthly = monthly_dataarray_from_dataset(dataset, fld)
        if self.enable_cache:
            self.cache_handler.save_cmip7_to_cache(
                monthly,
                "get_single_var_mod_data_monthly",
                self.scenario_mode,
                exp,
                fld,
                model,
            )
        return monthly

    def get_single_var_mod_data_yearmean(self, exp: str, fld: str, model: str):
        """Return one selected dataset in METEOR's yearly DataArray layout."""
        if self.enable_cache:
            cached = self.cache_handler.load_cmip7_cached_data(
                "get_single_var_mod_data_yearmean",
                self.scenario_mode,
                exp,
                fld,
                model,
                expected_type="DataArray",
            )
            if cached is not None:
                return cached
        monthly = self.get_single_var_mod_data_monthly(exp, fld, model)
        yearly = yearly_dataarray_from_monthly(monthly)
        if self.enable_cache:
            self.cache_handler.save_cmip7_to_cache(
                yearly,
                "get_single_var_mod_data_yearmean",
                self.scenario_mode,
                exp,
                fld,
                model,
            )
        return yearly

    def make_meteor_training_data(
        self, exp: str, model: str, monthly: bool = False
    ) -> Any:
        """Build a METEOR Dataset for a logical or physical CMIP7 experiment."""
        experiment_mapping = {
            "base": self.mode_experiments.control,
            "co2x4": CMIP7_CO2_EXPERIMENT,
        }
        physical_experiment = experiment_mapping.get(exp, exp)
        if physical_experiment not in self.exps:
            raise KeyError(
                f"CMIP7 {self.scenario_mode!r} getter does not support "
                f"experiment {exp!r}; available: {self.exps}"
            )

        loader = (
            self.get_single_var_mod_data_monthly
            if monthly
            else self.get_single_var_mod_data_yearmean
        )
        field_values = [
            loader(physical_experiment, field, model) for field in self.flds
        ]
        return make_xarray_with_correct_dims(self.flds, field_values)

    def make_meteor_training_data_composite(
        self,
        exps: Sequence[str],
        model: str,
        overlap: Mapping[str, int | str] | None = None,
        monthly: bool = False,
    ) -> Any:
        """Build a contiguous METEOR Dataset from scenario-mode experiments."""
        if not exps:
            raise ValueError("At least one CMIP7 experiment is required.")
        invalid_experiments = sorted(set(exps).difference(self.exps))
        if invalid_experiments:
            raise ValueError(
                f"Cannot mix experiments outside the selected "
                f"{self.scenario_mode!r} scenario mode: {invalid_experiments}"
            )

        loader = (
            self.get_single_var_mod_data_monthly
            if monthly
            else self.get_single_var_mod_data_yearmean
        )
        field_values = [
            stitch_experiment_dataarrays(
                exps,
                [loader(experiment, field, model) for experiment in exps],
                overlap=overlap,
                monthly=monthly,
            )
            for field in self.flds
        ]
        return make_xarray_with_correct_dims(self.flds, field_values)

    def prepare_pattern_scaling_training_data(
        self, model_name: str, monthly: bool = False
    ) -> dict[str, Any]:
        """Prepare the CMIP7 training datasets for pattern scaling."""
        mode = self.mode_experiments
        scenario_name = mode.future
        scenario_data = self.make_meteor_training_data_composite(
            [mode.historical, mode.future],
            model_name,
            monthly=monthly,
        )
        training_data = {
            "base": self.make_meteor_training_data("base", model_name, monthly),
            "co2x4": self.make_meteor_training_data("co2x4", model_name, monthly),
            scenario_name: scenario_data,
            "sulxanom": scenario_data,
        }
        return training_data

    def validate_pattern_scaling_cache(
        self, cache_file: str, model_name: str, scenario: str = "aer", variable=None
    ):
        """Validate the project-specific pattern-scaling cache contents."""
        expected_name = f"{self.cache_project}-{model_name}-{scenario}"
        expected_fields = {variable} if variable is not None else set(self.flds)
        if variable is not None:
            expected_name = f"{expected_name}-{variable}"

        info = {
            "expected_name": expected_name,
            "expected_fields": expected_fields,
            "found_name": None,
            "found_fields": set(),
            "message": "",
        }
        if not os.path.exists(cache_file):
            info["message"] = f"Cache file not found: {cache_file}"
            return False, None, info

        try:
            with open(cache_file, "rb") as cache_file_handle:
                cached_data = pickle.load(cache_file_handle)  # nosec B301
            if isinstance(cached_data, dict):
                info["found_name"] = cached_data.get("name", "unknown")
                if "patternflds" in cached_data:
                    info["found_fields"] = set(cached_data["patternflds"])
            else:
                info["found_name"] = getattr(cached_data, "name", "unknown")
                if hasattr(cached_data, "flds"):
                    info["found_fields"] = set(cached_data.flds)
                elif hasattr(cached_data, "patternflds"):
                    info["found_fields"] = set(cached_data.patternflds)

            if info["found_name"] != expected_name:
                info["message"] = (
                    f"Model name mismatch: expected '{expected_name}', "
                    f"found '{info['found_name']}'"
                )
                return False, None, info
            if not info["found_fields"]:
                info["message"] = "Cached model missing field information"
                return False, None, info
            if not expected_fields.issubset(info["found_fields"]):
                missing = expected_fields - info["found_fields"]
                info["message"] = f"Missing required fields: {missing}"
                return False, None, info
            info["message"] = (
                f"Cache valid: model={info['found_name']}, "
                f"fields={list(info['found_fields'])}"
            )
            return True, cached_data, info
        except (
            AttributeError,
            EOFError,
            ImportError,
            IndexError,
            KeyError,
            OSError,
            pickle.UnpicklingError,
            TypeError,
            ValueError,
        ) as exc:
            info["message"] = f"Error reading cached file {cache_file}: {exc}"
            return False, None, info
