# METEOR portable emulator artifacts — schema v3

Three related on-disk formats, all netCDF, all self-describing, none requiring
code execution to read. Each carries a `format` attribute identifying it and a
`schema_version` attribute; a reader must refuse a `schema_version` higher than
it understands.

Version 2 adds only seasonal scaling of the noise (`seasonal_sd`), and version
3 only a local coupling to another variable's noise (`coupling_parent`) and
location matching (`location_match`, `residual_loading`); files without them are still written as version 1.

| Format string | Written by | Purpose |
|---|---|---|
| `meteor-noise-emulator` | [`portable_artifact.export_noise_model`](../src/meteor/portable_artifact.py) | Full noise generator, gridded-capable |
| `meteor-pattern-scaling` | [`portable_artifact.export_pattern_scaling`](../src/meteor/portable_artifact.py) | Full pattern-scaling model, gridded-capable |
| `meteor-timeseries-bundle` | [`timeseries_bundle.export_timeseries_bundle`](../src/meteor/timeseries_bundle.py) | Compact per-location bundle, timeseries only |
| `meteor-golden-fixture` | [`timeseries_bundle.export_golden_fixture`](../src/meteor/timeseries_bundle.py) | Fixed-seed reference output for validating a port |

## Why these exist

The historical `save_model` paths pickle live `statsmodels`, `sklearn` and
`lmfit` objects. Those files reload only inside a byte-compatible Python
environment, and unpickling an untrusted file executes arbitrary code. The
artifacts below store the same trained state as plain arrays.

They are also much smaller, because a pickled pattern-scaling model carries
`dacanom` — the gridded CMIP6 training field — which no prediction path reads:

| Artifact | Pickle | netCDF (float64) | netCDF (float32) |
|---|---:|---:|---:|
| NorESM2-MM `tas` noise model | 25.7 MB | 21.6 MB | 10.8 MB |
| NorESM2-MM `tas` pattern scaling | 321.5 MB | 3.8 MB | 1.9 MB |
| 61-location `tas` bundle | — | — | 61.3 KB |

Measured on models trained with the shipped defaults (`n_modes=40`,
`lag_order=2`, `use_exog='none'`, `weight_eofs=True`). The `pr` artifacts are
the same size to within 0.01 MB.

## Distribution

Artifacts are **not committed to this repository**. They are data products, not
source: a `tas` bundle is ~110 KB but a `pr` bundle is ~900 KB, full artifacts
run to tens of megabytes, and every retraining produces a new one. Git is the
wrong place for all of that, and the repository is already large.

The intended route is a versioned deposit with a DOI (Zenodo or equivalent).
This repository holds the *exporter* and this schema; the deposit holds the
artifacts. Accordingly every artifact carries two provenance fields so a
downloaded copy stays traceable to its source:

| Attribute | Meaning |
|---|---|
| `doi` | DOI of the deposit the artifact belongs to (empty if unpublished) |
| `source_url` | Where it is published, or the code that produced it |

Pass them at export time:

```python
export_timeseries_bundle(
    noise, pattern, "bundle.nc", locations,
    scenarios=["ssp126", "ssp245", "ssp585"],
    doi="10.5281/zenodo.XXXXXXX",
    source_url="https://doi.org/10.5281/zenodo.XXXXXXX",
)
```

Supplying either one while `meteor_version` carries a `.dirty` suffix raises a
warning: the artifact was built from an uncommitted working tree and cannot be
reproduced from any commit, which is tolerable for a scratch export and not for
something citable. Commit before depositing.

`training_config`, `cmip6_model`, `training_scenario`, `meteor_version` and
`created` are recorded regardless, so an artifact describes how it was made
even before it has a DOI.

## Precision

Full artifacts default to **float64**, which makes a reload generate
bit-for-bit identically to the in-memory model. float32 halves the file but the
VARX recursion amplifies its ~1e-7 relative rounding over long trajectories, so
exact reproduction is lost.

Bundles default to **float32**. They are a wire format for clients that will
not reproduce float64 arithmetic bit for bit anyway; measured error against
METEOR's own output is ~1e-7 relative, i.e. single-precision storage noise.

## On-disk netCDF flavour

Bundles and golden fixtures are written as **classic netCDF-3**
(`NETCDF3_64BIT`, magic `CDF\x02`). Full artifacts remain **NETCDF4** (HDF5,
magic `\x89HDF`).

The split is about who reads them. A browser can parse classic netCDF with a
few-kilobyte JavaScript library; NETCDF4 is HDF5 underneath and needs a one-to-
two megabyte WebAssembly build of libhdf5 before a single byte can be read.
Wire formats therefore default to classic; archival artifacts, which are read
by Python, keep NETCDF4.

Nothing is lost in the conversion: every numeric array is bit-identical between
the two, and classic files are slightly *smaller* (a 67-location `tas` bundle
is 81 KB classic against 108 KB NETCDF4). The one representational difference
is that fixed-width string variables come back with `object` dtype rather than
`<U*`, carrying the same values.

Both exporters accept `netcdf_format=` if you want the other flavour.

### Two traps when reading classic netCDF by hand

**Variables are padded to a four-byte boundary.** A 67-location `location`
variable of width 17 holds 1139 bytes of data in a 1140-byte record, so
chunking the flat run by the string width alone yields a spurious 68th entry.
Take the element count from the dimensions, not from the data length. Any
netCDF library handles this; a hand-rolled reader, which is the likely case in
a browser, does not.

**Location specifiers are opaque keys.** The `location` coordinate holds
`point:40.7,-74.0` and `point:30.0,31.2` — with the trailing zeros. A client
that rebuilds a specifier by formatting numbers produces `point:40.7,-74` and
fails to match. Compare the strings as given rather than reconstructing them.

## Array layout is part of the contract

All arrays are stored **C-contiguous** (row-major). This is load-bearing:
matrix-multiply summation order depends on memory layout, so a model whose
arrays were non-contiguous in memory would otherwise produce last-bit
differences after a round trip. METEOR normalises to C order when it derives
its array state, so a freshly fitted model, a reloaded pickle and a reloaded
artifact all agree exactly.

Spatial fields are flattened as `space_index = lat_index * n_lon + lon_index`.

---

## `meteor-noise-emulator`

### Dimensions
`mode`, `mode_in` (both `n_modes`), `lag` (`lag_order`), `feature` (9),
`space` (`n_lat * n_lon`), `lat`, `lon`, `exog` (only when present).

### Variables

| Name | Dims | Notes |
|---|---|---|
| `varx_intercept` | `(mode,)` | VAR constant term |
| `varx_A` | `(lag, mode, mode_in)` | Lag matrices; `A[i] @ y_{t-i-1}` |
| `varx_B` | `(mode, exog)` | Present only when `use_exog != 'none'` |
| `varx_residual_cov` | `(mode, mode_in)` | Innovation covariance (Σ) |
| `seasonal_coef` | `(space, feature)` | Per-gridpoint harmonic regression |
| `seasonal_intercept` | `(space,)` | |
| `eof_components` | `(mode, space)` | As fitted; in weighted space when `eof_weights` present |
| `eof_weights` | `(space,)` | Optional sqrt(cos-lat) weights |
| `seasonal_sd` | `(month_of_year, space)` | Optional (schema v2); per-gridcell anomaly spread for each calendar month, physical units |
| `coupling_components` | `(parent_mode, space)` | Optional (schema v3); the parent model's physical EOFs |
| `coupling_scale` | `(month_of_year, space)` | Optional (schema v3); per-gridcell coupling slope times the parent's `seasonal_sd` |
| `location_match` | `(month_of_year, place, match)` | Optional (schema v3), for time series only. Places are all gridcells, then `matched_regions`. Values: factor on the projection of the model's own modes, factor on the parent's, loading on the parent's residual draw, loading on its own |

**EOF convention:** `eof_components` is stored *raw* — in the weighted space the
PCA was fitted in. Physical-units components are `eof_components / eof_weights`
when `eof_weights` is present, and `eof_components` itself otherwise. This is
the `weights-and-raw` option; the alternative (storing pre-divided physical
components) was not taken, so that the stored basis matches what the fit
produced.

### VARX parameter ordering

`varx_A` and `varx_B` are stored already decomposed, because the stacked
`statsmodels` parameter matrix orders its rows
`[const, exog_1..exog_k, L1.y_1..L1.y_m, L2.y_1..L2.y_m, ...]` — exogenous rows
sit **immediately after the intercept, not at the end**. Reading them as
trailing rows silently interleaves exogenous coefficients into the first lag
matrix. Consumers of this schema get the decomposed arrays and need not know
the stacking convention.

### Attributes
`format`, `schema_version`, `meteor_version`, `variable_name`, `n_modes`,
`lag_order`, `use_exog`, `weight_eofs`, `seasonal_scaling`, `coupling_parent`, `matched_regions`, `n_lat`, `n_lon`, `space_ordering`,
`cmip6_model`, `training_scenario`, `training_config` (JSON), `created`.

### Reconstruction

```
X       = harmonic design matrix (see feature coordinate for column order)
pcs_t   = varx_intercept + Σ_i varx_A[i] @ pcs_{t-i-1} [+ varx_B @ x_t] + ε_t,
          ε_t ~ N(0, varx_residual_cov),  pcs_t = 0 for t < lag_order
field   = X @ seasonal_coef.T + seasonal_intercept + pcs @ physical_eofs
          [ * seasonal_sd[t % 12]   when present; t = 0 is a January ]
        [ + (parent_pcs @ coupling_components) * coupling_scale[t % 12] ]
```

The `feature` coordinate names the nine design-matrix columns in order:
`t_glob`, `annual_cos`, `annual_sin`, `semiannual_cos`, `semiannual_sin`, and
`t_glob` times each of the four harmonics. With `t` a month index,
`annual_* = cos|sin(2πt/12)` and `semiannual_* = cos|sin(4πt/12)`.

---

## `meteor-pattern-scaling`

### Dimensions
`exp`, `fld`, `mode` (`n_pattern_modes`), `lat`, `lon`.

### Variables

| Name | Dims | Notes |
|---|---|---|
| `pattern_v` | `(exp, fld, mode, lat, lon)` | Spatial patterns; NaN where absent |
| `step_coeffs` | `(exp, fld, mode)` | `s_i` |
| `step_timescales` | `(exp, fld, mode)` | `τ_i`, in years |
| `has_pattern` | `(exp, fld)` | 1 where a fit exists |
| `exp_forc` | `(exp,)` | Step-experiment forcing magnitude |

`dacanom` is **not** included (`dacanom_included = 0`). A reloaded model
supports prediction but not the training-data plotting helpers in
`meteor_plot_utils`.

The `u` array from the pickled `pattern_full` is also omitted: both `rmodel`
and `recon_separately` overwrite it with the caller's PC matrix before use.

### Forced response

```
u_i(t)  = s_i * (1 - exp(-t / τ_i))          # t in years from year_0
dF(t)   = diff(forcing) appended with 0, divided by exp_forc
pcs     = convolve(u, dF)[:n_times]          # per mode
field   = pcs @ pattern_v                    # summed over modes
```

Contributions from multiple experiments are summed; the `base` experiment
contributes nothing.

---

## `meteor-timeseries-bundle`

This is what a browser client downloads. It never carries the EOF maps.

### Dimensions
`location`, `mode`, `mode_in`, `lag`, `feature` (9), `exp`, `pattern_mode`,
`exog` (optional), `reference_month` (optional).

### Variables

| Name | Dims | Notes |
|---|---|---|
| `varx_intercept`, `varx_A`, `varx_residual_cov`, `varx_B` | as above | Shared across locations |
| `varx_residual_chol` | `(mode, mode_in)` | Lower-triangular Cholesky factor of `varx_residual_cov` |
| `scenario_forcing` | `(scenario, exp, year)` | Per-scenario forcing; NaN for absent experiments |
| `eof_projection` | `(location, mode)` | EOF basis projected onto the location; `(location, month_of_year, mode)` with seasonal scaling (v2) |
| `parent_projection` | `(location, month_of_year, parent_mode)` | Schema v3, when `coupling_parent` is set: the parent's EOFs times the coupling, projected onto the location |
| `residual_loading` | `(location, month_of_year, residual_source)` | Schema v3, with location matching (already applied to the projections): loadings on the parent's draw and the variable's own |
| `seasonal_coef` | `(location, feature)` | Nine coefficients per location |
| `seasonal_intercept` | `(location,)` | |
| `pattern_projection` | `(location, exp, pattern_mode)` | Spatial pattern projected onto the location |
| `step_coeffs`, `step_timescales` | `(exp, pattern_mode)` | Shared kernel |
| `exp_forc` | `(exp,)` | |
| `location_kind` | `(location,)` | `global` / `region` / `point` |
| `location_lat`, `location_lon` | `(location,)` | NaN for non-point locations |
| `transform_shape`, `transform_scale` | `(location, month_of_year)` | Fitted gamma parameters; optional, see below |
| `transform_baseline` | `(location,)` | First-year mean added before transforming |
| `gamma_quantile_norm` | `(gamma_shape, gamma_probability)` | Shared quantile table; optional, see below |

`scenario_forcing` and `varx_residual_chol` are present only when the export
requested them. `forcing_year_start` gives the first calendar year of the
forcing axis (`-1` when absent).

The `location` coordinate holds specifiers in the same grammar the generation
API uses: `global`, `regional:<AR6 code>`, `point:<lat>,<lon>`.

### Why this is small

A region mean is a fixed, data-independent weighted sum over gridpoints, so it
commutes with the linear model:

```
mean_region(X @ coef.T + intercept) = X @ (coef.T @ w) + intercept @ w
mean_region(pcs @ eofs)             = pcs @ (eofs @ w)
mean_region(pcs @ pattern_v)        = pcs @ (pattern_v @ w)
```

Nine seasonal coefficients, `n_modes` EOF projections and `n_pattern_modes`
pattern projections per location — about 200 bytes each at float32 — instead of
per-gridpoint fields. Point extraction is the same identity with `w` a one-hot
vector at the nearest gridpoint.

Both reductions are verified numerically against METEOR's own output; the
residual is float32 storage noise.

### Reconstruction

```
series = X @ seasonal_coef[loc] + seasonal_intercept[loc]
       + pcs @ eof_projection[loc]            (pcs_t @ eof_projection[loc, t % 12] in v2)
       [ + parent_pcs_t @ parent_projection[loc, t % 12] ]   (v3; parent_pcs from the parent's bundle, same realization)
       [ + residual_loading[loc, t % 12] @ [z_parent, z_own] ]   (v3; z ~ N(0, 1), new per location, month and realization;
                                                                 z_parent is the z_own used for the parent)
       + Σ_exp convolve(step_response[exp], dF_exp / exp_forc[exp]) @ pattern_projection[loc, exp]
```

### Two forms of the seasonal cycle

The line above is the **absolute** form: every one of the nine features, plus
the intercept. It is what the golden fixtures contain.

It is **not** what `MeteorInterface.generate_ensemble_outputs` returns. That
path asks the noise generator for noise only
(`generate_regional_mean_realizations(..., noise_only=True)`), which subtracts
two terms:

```python
temp_effect = self.seasonal_coef[:, 0] * global_temp_trajectory[:, np.newaxis]
seasonal_cycle_full = seasonal_cycle - intercept_effect - temp_effect
```

so the **intercept and the `t_glob` term are both removed**, leaving the eight
pure harmonics. The absolute level and the warming trend come from the forced
response instead, and keeping them in the seasonal term double-counts both:

```
anomaly form = X[:, 1:] @ seasonal_coef[loc][1:] + pcs @ eof_projection[loc] + forced
```

**A client reproducing METEOR's timeseries output wants the anomaly form.** For
NorESM2-MM `tas` the intercept is ~287 K, so the absolute form looks like a
temperature rather than an anomaly — noticeable. The `t_glob` coefficient is
~0.99, which roughly *doubles* the warming trend, and that is not noticeable: a
global mean rising 3.0 K over the century instead of 1.5 K is a plausible
number. The first independent client got this wrong and every golden fixture
still passed.

### What drives `t_glob`

`t_glob` — the first column of the design matrix, and the trajectory passed to
`generate_stochastic_pcs` — is the global mean of **that variable's own** forced
response. A noise model is trained against its own variable's global
trajectory, so generation has to match it: for a `pr` bundle, `t_glob` is global
mean precipitation, in kg m-2 s-1.

This is the opposite of the warming-pathway denominator below, which is always
the *temperature* response whatever the variable. Two adjacent quantities, both
"a global mean trajectory", with opposite rules — do not carry the reasoning
from one to the other.

`timeseries_bundle.forced_response_from_bundle` is the reference implementation
of the last term; `forcing_from_bundle` reads a bundled scenario's forcing out
of the artifact, so the two together need nothing external.

Experiments whose `exp_forc` is zero carry no forced response — this is the
`base` experiment — and must be skipped. Dividing the forcing increments by a
zero step magnitude otherwise yields NaN and poisons the sum.

**Annual to monthly.** The forced response is annual. METEOR expands it by
repeating each annual value for all twelve months of that year; the
`annual_to_monthly` attribute records this. The seasonal and stochastic terms
are monthly throughout.

**Spin-up.** `pcs_t = 0 for t < lag_order` describes the start of the
recursion, not the start of the output window. METEOR runs the VAR from the
pattern model's base year over the *whole* trajectory and only then slices to
the requested years (`meteor_interface.py`, "generate over the FULL trajectory
so spin-up is resolved before the output window"). A client that instead starts
the recursion at the first year it wants to show opens with PCs pinned at zero
and ramping out of nothing, so its first decades are too quiet. Nothing errors.

The slice is taken on a January boundary, and that matters: the harmonic design
matrix is indexed from the start of whatever array it is given, so a slice of a
whole number of years leaves the seasonal phase unchanged, while one that is
not would silently rotate the seasonal cycle.

**Drawing the innovations.** `ε_t ~ N(0, varx_residual_cov)` is generated as
`varx_residual_chol @ z` with `z` a vector of `n_modes` independent standard
normals. The factor is shipped (lower triangular, `L @ L.T == cov`) so clients
need not factor the matrix themselves. A port will not reproduce NumPy's PCG64
stream, so its ensemble will differ realisation by realisation while matching
in distribution — see the golden fixture format for how to validate the
deterministic parts.

### Generating a series, end to end

The order matters, and `pr` has two steps `tas` does not.

```
1. forced response      forced_response_from_bundle(bundle, loc, forcing, year_0)
                        -> annual, starting at forcing_year_start
2. warming pathway      (optional) scale_to_warming_pathway(forced, global_tas, pathway)
3. annual -> monthly    repeat each annual value 12 times
4. stochastic part      X @ seasonal_coef[loc] + seasonal_intercept[loc]
                        + pcs @ eof_projection[loc]
5. baseline             pr only: add transform_baseline[loc]
6. transform            pr only: apply_transform_from_bundle(bundle, loc, values)
```

Steps 5 and 6 are not optional for `pr` and not applicable to `tas`. Skipping
them does not give a slightly different answer, it gives one in the wrong units:
precipitation is generated as an anomaly of order 1e-6 kg m-2 s-1 against
absolute values of order 1e-5.

### Prescribed warming pathways

A client can drive the emulator with a global warming trajectory instead of a
named scenario — "draw a pathway" rather than "pick a scenario". METEOR
implements this by scaling the forced anomaly about its first year:

```
scaling(t) = (desired(t) - desired(t0)) / (predicted_global_warming(t) - predicted_global_warming(t0))
out(t)     = forced(t0) + (forced(t) - forced(t0)) * scaling(t)
```

with `scaling = 1` wherever the denominator is zero.

**The denominator is always the temperature response, whatever variable you are
generating.** METEOR takes it from the `tas` pattern model regardless, so a
precipitation client must load the `tas` bundle as well and use its `global`
forced response. Using the precipitation response instead produces numbers that
look plausible and are wrong. `scale_to_warming_pathway` makes this a required
argument for exactly that reason.

Verified against `generate_ensemble_outputs(temp_scaling_ts=...)` for `global`,
an AR6 region and a point: `tas` agrees to 1e-7, `pr` to 7.5e-4, the latter
being the quantile-table interpolation error.

### What is deliberately absent

* **Gridded output** (`gridded_output = 0`). Reconstructing fields needs the EOF
  maps and per-gridpoint seasonal coefficients — use the full artifacts.
* **Custom emissions scenarios** (`custom_emissions = 0`). Turning raw
  *emissions* into forcing requires CICERO-SCM, which is not in the bundle. A
  bundle instead ships pre-computed forcing for the scenarios it was exported
  with (~4 KB each), and the step-response kernel, so a client can drive any
  bundled scenario and can rescale or combine those forcers freely. What it
  cannot do is start from an emissions trajectory it invented.
* **Arbitrary locations.** A bundle covers the locations it was built for.

### Precipitation transform

`pr` generation normally re-fetches gridded CMIP6 data at generation time to fit
a gamma distribution, then quantile-maps the generated Gaussian onto it. A
browser cannot do either: the fetch is hundreds of megabytes, and the gamma
quantile function has no equivalent outside SciPy.

A bundle removes both. What it stores instead:

| stored | size | why |
|---|---|---|
| `transform_shape`, `transform_scale` | 2 floats per location per month | the fitted target distribution |
| `transform_baseline` | 1 float per location | `pr` is generated as an anomaly and needs its baseline back before transforming |
| `gamma_quantile_norm` | ~124 KB, **identical in every bundle** | removes the need for a gamma quantile function |

The shared table exists because, with `loc = 0`, the gamma factorises exactly:

```
ppf(p; a, scale) = scale * ppf(p; a, 1)
```

so a table need only be indexed by shape, never by scale. Storing
`ppf(p; a, 1) / a` — normalised to unit mean — keeps the surface smooth in
`log(a)` and therefore kind to linear interpolation. The table depends on
nothing but mathematics; one serves every model, variable, location and window.

Its probability axis is **refined in the tails**. This is load-bearing: the
gamma quantile function is steep as `p` approaches 0 or 1, and on a uniform
grid linear interpolation there is wrong by tens of percent.

To apply it, a client needs the normal CDF and linear interpolation, nothing
more:

```
mu, sigma  = mean and sd of the generated values for this month-of-year
p          = Phi((x - mu) / sigma)
value      = shape * scale * interp2d(gamma_quantile_norm, log(shape), p)
```

`timeseries_bundle.apply_transform_from_bundle` is the reference
implementation. Measured against METEOR's exact gamma path on NorESM2-MM, the
mean relative error is 0.0005% to 0.017% depending on location.

The Gaussian parameters are fitted by the client rather than shipped, because
they describe *the ensemble it just generated* and cannot be precomputed. They
are a mean and a standard deviation.

**The fit depends on the output window.** METEOR slices the reference to
`start_year..end_year` and takes the baseline from the first twelve months of
that window, so the stored parameters are valid for the window recorded in
`transform_window_start` / `transform_window_end` and not for others.

---

## `meteor-golden-fixture`

Fixed-seed reference output for validating a reimplementation offline.

| Name | Dims |
|---|---|
| `t_glob` | `(month,)` |
| `stochastic_pcs` | `(realization, month, mode)` |
| `series` | `(location, realization, month)` |
| `forced_response` | `(location, year)` (optional) |
| `series_transformed` | `(location, realization, month)` (optional) |

A port will not reproduce NumPy's PCG64 stream, so the PC sequence is stored
**as data**. Feed `stochastic_pcs` and `t_glob` into the port; it must
reproduce `series`. The deterministic parts — seasonal cycle, EOF projection,
forced response — are what is being validated, not the random number generator.

**What each array is, precisely.** `series` is the **absolute** seasonal form
plus the EOF projection, and contains *no* forced response — the
`seasonal_form` attribute records this. `forced_response` is annual and starts
at the fixture's `year_0` attribute, which must be the first calendar year of
the forcing the fixture was built from (for bundle-sourced forcing, the
bundle's `forcing_year_start`).

`series_transformed` is present only for a variable with a distribution
transform, and only when the fixture was given forcing and a window. It is the
**complete** recipe — anomaly seasonal form, forced response, baseline and
quantile mapping — and it exists because everything else in the file stops
short of the two steps unique to precipitation. Without it a port passes every
array here with its `pr` path entirely unimplemented.

Fixtures cover the locations they were exported with (`locations=`), which need
not be all of the bundle's.

Fixtures are written with an explicit `numpy.random.Generator`, so they are
reproducible across processes. Note that METEOR's single- and
multi-realization PC paths draw from the generator in different shapes, so
`n_realizations=1` and `n_realizations=n` do not share a common prefix.
