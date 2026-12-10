"""Backend-independent helpers for CMIP training-data preparation."""

import logging
import re
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import xarray as xr


def sort_member_ids_numerically(member_ids: Iterable[str]) -> list[str]:
    """Sort CMIP variant labels by their realization index."""

    def realization_number(member_id: str) -> int | float:
        match = re.match(r"r(\d+)i", member_id)
        return int(match.group(1)) if match else float("inf")

    return sorted(member_ids, key=realization_number)


def multiply_along_axis(array_a, array_b, axis):
    """Multiply along an arbitrary NumPy axis without broadcasting errors."""
    return np.swapaxes(np.swapaxes(array_a, axis, -1) * array_b, -1, axis)


def year_mean_monthly(monthly_data: np.ndarray) -> np.ndarray:
    """Calculate month-weighted yearly means from complete-year data."""
    month_weights = np.tile(
        np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 365.0 * 12.0,
        monthly_data.shape[0] // 12,
    )
    weighted = multiply_along_axis(monthly_data, month_weights, 0)
    return np.mean(
        weighted.reshape(-1, 12, monthly_data.shape[1], monthly_data.shape[2]),
        axis=1,
    )


def year_mean_monthly_xarray(monthly_xarray: xr.DataArray) -> xr.DataArray:
    """Apply :func:`year_mean_monthly` to an xarray DataArray."""
    return xr.apply_ufunc(
        year_mean_monthly,
        monthly_xarray,
        input_core_dims=[["time", "lat", "lon"]],
        output_core_dims=[["time", "lat", "lon"]],
        exclude_dims={"time"},
        dask="allowed",
    )


def first_year(time: xr.DataArray) -> int | None:
    """Return the calendar year of an undecoded CF time coordinate."""
    try:
        decoded = xr.decode_cf(xr.Dataset(coords={"time": time.isel(time=slice(0, 1))}))
        return int(decoded["time"].dt.year.values[0])
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def make_xarray_with_correct_dims(
    field_names: Sequence[str], field_values: Sequence[xr.DataArray]
) -> xr.Dataset:
    """Build a dataset from equally dimensioned DataArrays."""
    return xr.Dataset(
        data_vars=dict(zip(field_names, field_values)),
    )


def normalise_spatial_dimensions(data: xr.DataArray) -> xr.DataArray:
    """Rename common latitude/longitude dimension spellings."""
    dim_mapping = {}
    if "latitude" in data.dims:
        dim_mapping["latitude"] = "lat"
    if "longitude" in data.dims:
        dim_mapping["longitude"] = "lon"
    return data.rename(dim_mapping) if dim_mapping else data


def monthly_dataarray_from_dataset(dataset: xr.Dataset, field: str) -> xr.DataArray:
    """Convert a raw CMIP dataset to METEOR's monthly DataArray layout."""
    if field not in dataset:
        raise KeyError(f"Dataset does not contain requested field {field!r}")

    monthly = normalise_spatial_dimensions(dataset[field])
    start_year_value = first_year(dataset["time"])
    monthly = monthly.assign_coords({"time": np.arange(dataset.sizes["time"])})
    monthly = monthly.rename({"time": "month"}).expand_dims(dim={"ens": np.array([1])})
    if start_year_value is not None:
        monthly.attrs["start_year"] = start_year_value
    return monthly


def yearly_dataarray_from_monthly(monthly: xr.DataArray) -> xr.DataArray:
    """Convert METEOR monthly data to yearly means, trimming partial years."""
    n_years = monthly.sizes["month"] // 12
    monthly_attrs = monthly.attrs.copy()
    complete_months = monthly.isel(month=slice(0, n_years * 12))
    yearly = complete_months.coarsen(month=12, boundary="trim").mean()
    yearly = yearly.assign_coords({"month": np.arange(n_years)}).rename(
        {"month": "year"}
    )
    yearly.attrs.update(monthly_attrs)
    return yearly


def stitch_experiment_dataarrays(
    experiment_names: Sequence[str],
    dataarrays: Sequence[xr.DataArray],
    overlap: dict | None = None,
    monthly: bool = False,
    long_future_prefix: str | None = None,
) -> xr.DataArray:
    """Stitch one variable's experiment arrays onto a contiguous time axis."""
    if len(experiment_names) != len(dataarrays):
        raise ValueError("experiment_names and dataarrays must have the same length")
    if not dataarrays:
        raise ValueError("At least one experiment DataArray is required")

    time_dim = "month" if monthly else "year"
    value = dataarrays[0]
    for experiment, next_data in zip(experiment_names[1:], dataarrays[1:]):
        if overlap is not None and experiment in overlap:
            overlap_value = overlap[experiment]
            if overlap_value == "Full-back":
                cut = next_data.sizes[time_dim]
                if (
                    long_future_prefix is not None
                    and experiment.startswith(long_future_prefix)
                    and cut > (2400 if monthly else 200)
                    and value.sizes[time_dim] <= (4224 if monthly else 352)
                ):
                    cut -= 2400 if monthly else 200
            else:
                cut = overlap_value * (12 if monthly else 1)
            value = value.isel(**{time_dim: slice(0, value.sizes[time_dim] - cut)})

        start_time = value[time_dim].values[-1] + 1
        next_data = next_data.assign_coords(
            {
                time_dim: np.arange(
                    start_time,
                    start_time + next_data.sizes[time_dim],
                )
            }
        )
        value = xr.concat([value, next_data], dim=time_dim)
    return value


def initialise_dataframe_and_models(
    df_all1, fields, experiments, mdl_skipmbrs=None, historical_experiment="historical"
):  # pylint: disable=too-many-locals,too-many-branches
    """Select the first complete member for each model and field combination."""
    models = sorted(df_all1[0][0].source_id.unique())
    if mdl_skipmbrs is None:
        mdl_skipmbrs = {"NorESM2-LM": ["r1i1p1f1"]}
    selected_rows = [[[] for _ in fields] for _ in experiments]
    complete_models = []
    missing_data_info = []

    for model in models:
        sufficient_data = True
        missing = []
        model_rows = [[None] * len(fields) for _ in experiments]
        for experiment_index, experiment in enumerate(experiments):
            for field_index, field in enumerate(fields):
                historical_members = []
                if historical_experiment in experiments:
                    historical_index = experiments.index(historical_experiment)
                    historical = df_all1[historical_index][field_index].query(
                        f"source_id=={model!r} & "
                        f"experiment_id=={historical_experiment!r}"
                    )
                    historical_members = sort_member_ids_numerically(
                        historical.member_id.unique()
                    )

                matches = df_all1[experiment_index][field_index].query(
                    f"source_id=={model!r}"
                )
                members = sort_member_ids_numerically(matches.member_id.unique())
                if members:
                    member = members[0]
                    if historical_members and historical_members[0] in members:
                        member = historical_members[0]
                    selected = matches.loc[matches.member_id == member]
                    if selected.empty:
                        missing.append(f"{field}@{experiment}")
                        sufficient_data = False
                    else:
                        model_rows[experiment_index][field_index] = selected.iloc[
                            0
                        ].to_dict()
                else:
                    missing.append(f"{field}@{experiment}")
                    sufficient_data = False

        if sufficient_data:
            complete_models.append(model)
            for experiment_index in range(len(experiments)):
                for field_index in range(len(fields)):
                    selected_rows[experiment_index][field_index].append(
                        model_rows[experiment_index][field_index]
                    )
        else:
            missing_data_info.append(f"{model}: missing {', '.join(missing)}")

    if missing_data_info:
        logging.info(
            "Excluded %d models due to incomplete data:\n%s",
            len(missing_data_info),
            "\n".join(f"  - {info}" for info in missing_data_info),
        )

    result = []
    empty_columns = df_all1[0][0].columns
    for experiment_index in range(len(experiments)):
        experiment_rows = []
        for field_index in range(len(fields)):
            rows = selected_rows[experiment_index][field_index]
            experiment_rows.append(
                pd.DataFrame(rows) if rows else pd.DataFrame(columns=empty_columns)
            )
        result.append(experiment_rows)
    return result, complete_models
