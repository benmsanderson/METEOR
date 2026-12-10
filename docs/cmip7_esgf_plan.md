# Plan: CMIP7 training data via `intake-esgf`

## Goal

Add CMIP7 ESGF retrieval without changing the existing CMIP6/GCS path or the
shape of the training data consumed by METEOR.

The implementation will live in a separate
`src/meteor/cmip7_meteor_data_getter.py` module. It will use
[`intake-esgf`](https://intake-esgf.readthedocs.io/) to search for, download,
and open CMIP7 datasets.

## Future consideration: CMIP6 retrieval

The CMIP7 implementation will not change the existing CMIP6/GCS path. As a
separate follow-up, evaluate whether `intake-esgf` could also retrieve CMIP6
data, either as an alternative backend or as a replacement for the current
Google Cloud Zarr catalog. Compare dataset and member availability, variable
and experiment coverage, time/calendar handling, authentication, performance,
and cache behavior before deciding whether to implement or migrate anything.

## Terminology and API choices

### What "mandatory" means for `intake-esgf`

A dependency is **mandatory** if `intake-esgf` is listed in the package's main
dependencies in `pyproject.toml`. It would then be installed whenever a user
installs METEOR, even if that user only uses CMIP6.

An **optional** dependency would be installed only by request, for example:

```bash
pip install 'meteor[cmip7]'
```

The CMIP7 implementation could then import `intake_esgf` lazily and raise a
clear installation error only when CMIP7 retrieval is requested.

`intake-esgf` will be an optional dependency. This avoids adding its dependency
and configuration overhead to existing CMIP6 installations.

### What "project selection" means

Project selection means choosing which CMIP data-era backend METEOR should use:

- `CMIP6`: retain the existing `Cmip6MeteorDataGetter`, its GCS catalog, and
  CMIP6 defaults.
- `CMIP7`: use the new `Cmip7MeteorDataGetter` and an `intake-esgf` catalog.

The high-level selection is proposed as:

```python
MeteorInterface(
    model="...",
    variables=["tas", "pr"],
    data_getter_kwargs={
        "project": "CMIP7",
    },
)
```

Here, `project` does not select a training experiment. It selects the
implementation and ESGF project facet. The experiment/scenario mapping is a
separate setting described below.

Low-level users will also be able to instantiate `Cmip7MeteorDataGetter`
directly.

## CMIP7 training scenarios

CMIP7 training retains `abrupt-4xCO2`. The control experiment depends on the
scenario mode and must remain paired with it for baseline subtraction.

The training path must support either of two complete scenario modes:

| Scenario mode | Control experiment | Historical segment | Future segment |
| --- | --- | --- | --- |
| Emissions driven | `esm-piControl` | `esm-hist` | `esm-scen7-h` |
| Concentration driven | `piControl` | `historical` | `scen7-h` |

METEOR must not mix the segments of the two modes by default. The public
configuration can expose a logical setting such as:

```python
data_getter_kwargs={
    "project": "CMIP7",
    "scenario_mode": "concentration",  # or "emissions"
}
```

The default mode is concentration driven because it is the closest analogue
to the existing CMIP6 historical/SSP training path. Users can explicitly
select the emissions-driven mode.

The four logical training experiments used internally remain, with `base`
resolved from the selected mode:

- `base` -> `esm-piControl` for the emissions-driven mode, or `piControl`
  for the concentration-driven mode
- `co2x4` -> `abrupt-4xCO2`
- scenario -> `historical` + `scen7-h`, or `esm-hist` + `esm-scen7-h`
- `sulxanom` -> the selected transient composite, matching current behavior

## CMIP7 variable mapping

CMIP7 variable identifiers and, where relevant, branding metadata differ from
CMIP6. METEOR's internal/public variable names should remain stable so that
patterns, transforms, generated ensembles, and saved artifacts do not need to
change.

Introduce an explicit mapping layer between:

- METEOR variable names, for example `tas` and `pr`;
- CMIP7 ESGF search facets, including `variable_id` and any required
  `variable_branding_suffix`;
- the corresponding variable found in the opened xarray dataset.

The mapping will be data-driven and configurable rather than inferred from the
CMIP6 table names.

The initial verified mappings are:

```python
CMIP7_TO_METEOR_VARIABLES = {
    "tas": ("tas", "tavg-h2m-hxy-u", "mon"),
    "pr": ("pr", "tavg-u-hxy-u", "mon"),
}
```

The CMIP7 root `variable_id` remains `tas` or `pr`, but CMIP7 additionally
requires the branding suffix to distinguish the intended temporal/spatial
sampling. The opened netCDF `out_name` remains `tas` or `pr` for these branded
variables, while the output name is separately configurable for later
mappings. For `tas`, use `tavg-h2m-hxy-u`; do not substitute
`tmaxavg-h2m-hxy-u`, which identifies the maximum-temperature product (`tasmax`)
rather than mean near-surface air temperature (`tas`).

The initial implementation will support the variables already handled by
METEOR, first `tas` and `pr`. Supporting additional variables belongs in
follow-up work after each variable's units, transforms, and metadata
requirements are reviewed.

### Initial live catalog spot-check (2026-11-30)

Metadata-only searches through `ESGFCatalog.search()` confirmed that the
planned `tas` and `pr` facets return CMIP7 monthly historical records. The
results used `activity_id=CMIP`, `grid_label=g110`, and `variant_label` for
member identity; no `member_id` column was present. A historical search
returned 84 catalog records for each variable.

The live query also confirmed that scenario experiments `scen7-h` and
`esm-scen7-h` are indexed under `activity_id=ScenarioMIP`, while the control,
historical, and `abrupt-4xCO2` experiments are under `CMIP`. Discovery must not
force a single `activity_id` across the full training experiment list.

For representative `source_id=UKESM1-3-LL` results, both variables were
available for the experiments in both scenario modes. The emissions-driven
mode had a common member, `r1i1p1f1`, across `esm-piControl`,
`abrupt-4xCO2`, `esm-hist`, and `esm-scen7-h`. The concentration-driven mode
had no exact full `variant_label` in common across `piControl`,
`abrupt-4xCO2`, `historical`, and `scen7-h`. It did have a shared `r1i1p1`
realization/initialization/physics identity, with `f2` for `historical` and
`f1` for the other required experiments. Under the matching rule below, this
model is complete for the emissions-driven mode but not the
concentration-driven mode.

These checks inspect catalog metadata only; opening a dataset to confirm the
result variable name and time/calendar details remains part of retrieval
validation.

Member matching uses `r/i/p` as the ensemble identity while preserving the
forcing index. Require one consistent `f` across every required experiment in
the selected scenario mode; concentration and emissions modes may use
different `f` values. Do not drop `f` during matching, because that could
mix distinct forcing realizations. Keep the original full `variant_label` in
diagnostics and errors.

## Proposed module responsibilities

### `src/meteor/cmip7_meteor_data_getter.py`

- Normalize CMIP7 constructor parameters.
- Build an ESGF search for the requested model, variables, experiments, and
  member.
- Select one consistent member with complete data across all required
  experiments and variables.
- Prefer the numerically first realization in the same way as the CMIP6
  getter.
- Configure the intake-esgf local cache.
- Load a selected dataset with `to_dataset_dict(add_measures=False)`.
- Rename CMIP7 variables and spatial dimensions into METEOR's existing
  conventions.
- Return monthly and yearly xarray objects matching the CMIP6 getter:
  - monthly dimension named `month`;
  - yearly dimension named `year`;
  - leading singleton `ens` dimension;
  - `start_year` retained for time-window handling.
- Build historical/scenario composites for either CMIP7 scenario mode.
- Do not duplicate unrelated CMIP6/GCS code.

### Existing common/shared behavior

Before implementation, review which of the existing helpers can be safely
shared without creating an unnecessary base-class refactor:

- member sorting;
- monthly-to-yearly conversion;
- dataset assembly;
- overlap/composite stitching;
- time-coordinate normalization;
- spatial dimension normalization.

The preferred first step is small, explicit shared helpers rather than moving
the full CMIP6 class.

## `intake-esgf` interaction

Each data request will:

1. Search with explicit CMIP7 facets.
2. Select the preferred complete member from the returned DataFrame.
3. Clone/subset the populated catalog to one dataset.
4. Call `to_dataset_dict()` with automatic cell-measure searches disabled
   unless a variable requires one.
5. Open times with `decode_times=False`, then record `start_year` before
   replacing time with METEOR's month index.
6. Process and cache the resulting METEOR-compatible DataArray.

ESGF search and download errors should retain the requested model,
experiment, variable, and CMIP project in the exception message. They must
not be converted to silent empty results.

## Cache isolation

CMIP6 and CMIP7 processed data and trained artifacts must not share filenames.

Proposed separation:

```text
<cache_dir>/
  cmip6/
  cmip7/
    esgf/
    processed/
  pattern_scaling/
    cmip6-...
    cmip7-...
  noise_models/
    ...
```

At minimum, trained pattern-scaling and noise-model names/paths must contain
the project. Existing CMIP6 cache paths and behavior remain backward
compatible.

## `MeteorInterface` integration

- Keep CMIP6 as the default, so existing callers do not change.
- Dispatch to `Cmip6MeteorDataGetter` or `Cmip7MeteorDataGetter` from the
  `project` setting.
- Forward CMIP7-specific settings, including scenario mode, ESGF facets,
  dataset-opening options, and optional ESGF cache location.
- Preserve the same downstream training dictionary and return types.
- Include the project in trained-model names to validate the correct cache.

## Tests

Use mocked `ESGFCatalog` objects for unit tests. No unit test should require
network access.

Focused tests should cover:

- CMIP7 search facets and scenario-mode selection.
- Rejection of mixed or incomplete scenario modes.
- Verification that emissions-driven training uses `esm-piControl` for
  baseline subtraction while concentration-driven training uses `piControl`.
- Consistent member selection across `piControl`, `abrupt-4xCO2`, and both
  transient segments, with the control member selected from `esm-piControl`
  where applicable.
- `variant_label`/member normalization.
- CMIP7-to-METEOR variable mapping in both directions.
- Monthly dimensions, `ens`, and `start_year`.
- Transient composite continuity and expected length.
- Distinct CMIP6 and CMIP7 processed/trained-model caches.
- `MeteorInterface` dispatch while retaining CMIP6 as its default.
- Clear errors for missing `intake-esgf`, empty searches, and missing files.

An optional network-marked smoke test may search a small CMIP7 dataset, but it
will not be part of the regular unit suite.

## Implementation roadmap

The roadmap is ordered by dependency. Each phase should end with passing
focused tests before work on the next phase begins.

### Phase 1: Confirm CMIP7 conventions and the public contract

**Implementation**

- Query representative CMIP7 records through `intake-esgf`.
- Record the exact `variable_id`, `variable_branding_suffix`, frequency, grid,
  activity, and member facets used for `tas` and `pr`.
- Decide whether the default scenario mode is concentration driven or
  emissions driven.
- Finalize the `project`, `scenario_mode`, variable-mapping, and optional
  dependency APIs.
- Add small typed configuration objects or mappings for:
  - control/historical/future experiments by scenario mode;
  - METEOR-to-CMIP7 variables;
  - CMIP7-to-METEOR result variables.

**Tests**

- Unit-test both scenario-mode mappings, including `esm-piControl`.
- Test invalid or mixed scenario-mode configuration.
- Test variable mapping lookup, including missing and ambiguous mappings.
- Assert configuration maps are complete for the initially supported variables.

**Acceptance criteria**

- No experimental CMIP7 identifier remains a placeholder.
- Both supported modes resolve to one control, one historical, and one
  future experiment.
- Mapping behavior is documented and independently testable.

### Phase 2: Extract only the reusable CMIP formatting logic

**Implementation**

- Identify shared behavior that is backend-independent.
- Extract narrowly scoped helpers for member sorting, dimension normalization,
  `start_year`, monthly/yearly conversion, dataset assembly, and composite
  stitching.
- Preserve the CMIP6 module's public API and current cache filenames.

**Tests**

- Run the existing CMIP6 unit suite unchanged.
- Move or duplicate focused helper tests where needed, covering:
  - numeric realization sorting;
  - `latitude`/`longitude` normalization;
  - undecoded CF-time conversion;
  - complete-year trimming;
  - contiguous composite stitching;
  - monthly overlap conversion.

**Acceptance criteria**

- Existing CMIP6 tests pass without fixture or behavior changes.
- Shared helpers depend on xarray/data contracts, not on GCS or ESGF.
- No broad redesign of the CMIP6 class is required.

### Phase 3: Implement ESGF discovery in a separate module

**Implementation**

- Add `src/meteor/cmip7_meteor_data_getter.py`.
- Lazily import `intake-esgf` so CMIP6 remains usable without it.
- Build an `ESGFCatalog` search for the selected CMIP7 project, scenario mode,
  variable mappings, models, and required experiments.
- Normalize `variant_label` to a consistent member field.
- Select members with complete data across the mode-specific control,
  `abrupt-4xCO2`, historical, and future experiments.
- Keep the ESGF catalog DataFrame available for model/member diagnostics.

**Tests**

- Fake `ESGFCatalog.search()` and inspect the exact search facets.
- Cover one and multiple models.
- Cover `variant_label`, legacy `member_id`, and malformed/missing member
  metadata.
- Test matching by `r/i/p`, consistent `f` within each scenario mode, and
  different `f` values across the two modes.
- Test that selected records share a `grid_label` across requested variables
  and experiments when that facet is present.
- Ensure an unavailable experiment, variable, or complete member raises an
  informative error.
- Test deterministic selection of `r1` rather than lexicographic `r10`.
- Verify emissions mode requires `esm-piControl`, not `piControl`.

**Acceptance criteria**

- Discovery uses no network in unit tests.
- A model is available only when all required datasets exist.
- The emitted error identifies the project, model, variable, and experiment
  combination that could not be satisfied.

**Implementation checkpoint (2026-11-30)**

- Added `Cmip7MeteorDataGetter` with lazy `intake-esgf` loading, configurable
  search facets, model filtering, normalized member labels, and complete-member
  selection using the mode-specific forcing-index rule and a shared grid.
- Added mocked unit coverage for search facets, both scenario modes,
  incomplete `f` combinations, numeric member ordering, legacy `member_id`,
  multiple models, malformed labels, and the missing-extra error.
- Dataset opening and METEOR data normalization remain Phase 4; interface
  dispatch remains Phase 7.
- The regular test suite and formatting/lint checks pass.

### Phase 4: Implement ESGF retrieval and METEOR normalization

**Implementation**

- Subset/clone the selected catalog to one model, member, variable, and
  experiment.
- Load data with `to_dataset_dict(add_measures=False)`.
- Handle one or multiple ESGF file records as a single xarray dataset.
- Map the CMIP7 result variable to the corresponding METEOR name.
- Normalize coordinate names and preserve `start_year`.
- Apply the same `piControl`/`esm-piControl` length limit used for CMIP6.
- Return the established monthly and yearly layouts.

**Tests**

- Fake `to_dataset_dict()` with realistic in-memory xarray datasets.
- Verify the requested dataset is the only selected catalog row.
- Cover xarray datasets whose variable name differs from the requested ESGF
  identifier.
- Test `lat`/`lon` and `latitude`/`longitude` forms.
- Test noleap, Gregorian-compatible, and model-year control time axes.
- Test `add_measures=False`, `decode_times=False`, and download/open option
  forwarding.
- Verify missing variables and empty dataset dictionaries raise rather than
  silently returning.

**Acceptance criteria**

- CMIP7 monthly and yearly outputs are consumable by the same METEOR training
  functions as CMIP6 outputs.
- Variable and coordinate normalization is deterministic and tested.
- Retrieval errors do not appear as empty or partial training data.

**Implementation checkpoint (2026-11-30)**

- Added `get_single_var_mod_data()`, `get_single_var_mod_data_monthly()`, and
  `get_single_var_mod_data_yearmean()` using a cloned, one-row ESGF catalog.
- Dataset opening disables cell-measure searches, forces undecoded time, and
  forwards streaming and xarray open options. Variables, spatial dimensions,
  `start_year`, and the 150-year mode-specific control limit are normalized.
- Added mocked tests for selected-row opening, option forwarding, output
  variable renaming, monthly/yearly shapes, control truncation, and missing
  variables. The regular test suite and formatting/lint checks pass.

### Phase 5: Build CMIP7 training datasets

**Implementation**

- Implement logical `base` and `co2x4` resolution.
- Build the selected historical/future composite:
  - concentration: `historical` + `scen7-h`;
  - emissions: `esm-hist` + `esm-scen7-h`.
- Reuse the transient composite for `sulxanom`.
- Ensure baseline subtraction elsewhere in the workflow receives
  `esm-piControl` for emissions-driven training.
- Provide `prepare_pattern_scaling_training_data()` with the same dictionary
  keys expected by METEOR.

**Tests**

- Assert logical-to-physical experiment mappings for both modes.
- Test historical/future joins for monthly and yearly data.
- Cover overlap behavior and incomplete-month boundaries.
- Test that fields align on the same member and spatial grid.
- Verify `base`, `co2x4`, scenario, and `sulxanom` are present exactly once.
- Add a regression assertion that emissions-driven subtraction cannot use
  concentration-driven `piControl`.

**Acceptance criteria**

- Both scenario modes produce contiguous, complete training data.
- No code path combines `esm-hist` with `scen7-h` or `historical` with
  `esm-scen7-h`.
- The control experiment is correctly paired in all downstream uses.

**Implementation checkpoint (2026-11-30)**

- Added logical `base` and `co2x4` mapping, mode-restricted composite
  assembly, and `prepare_pattern_scaling_training_data()`.
- The scenario composite is returned under the selected future experiment
  key; `sulxanom` references that same transient composite.
- Added mocked tests for both control mappings, monthly/yearly continuity,
  expected training keys, and mixed-mode rejection. The regular test suite
  and formatting/lint checks pass.

### Phase 6: Add isolated processed and trained-model caches

**Implementation**

- Add a `cmip7` processed-cache subtree.
- Put intake-esgf downloads beneath a documented CMIP7 ESGF cache.
- Namespace pattern-scaling and noise-model artifacts by project.
- Keep existing CMIP6 cache paths valid.
- Migrate no existing CMIP6 data automatically.

**Tests**

- Test identical model/experiment/variable keys in CMIP6 and CMIP7 resolve to
  different paths.
- Test cache miss, save, hit, and invalid-cache replacement for CMIP7.
- Verify CMIP7 never reads an existing CMIP6 processed cache entry.
- Verify pattern/noise artifact validation rejects a different project.
- Retain the existing CMIP6 cache round-trip tests.

**Acceptance criteria**

- A user can retain CMIP6 and CMIP7 caches for the same model/variable.
- A cache hit does not trigger another intake-esgf dataset load.
- Corrupt or wrong-project cache entries are removed or reported explicitly.

**Implementation checkpoint (2026-11-30)**

- Added `cmip7` processed-data cache keys and load/save methods, including the
  scenario mode in each key. The getter caches raw, monthly, and yearly data.
- ESGF local downloads use `<cache-root>/cmip7/esgf` by default, with an
  explicit `esgf_cache_dir` override.
- Pattern-scaling and noise-model path helpers accept a project namespace;
  their default CMIP6 filenames remain unchanged.
- Added mocked cache round-trip, hit, subtree isolation, and project-path tests.
  The regular test suite and formatting/lint checks pass. Passing the project
  through `MeteorInterface` was completed in Phase 7.

### Phase 7: Integrate project selection with `MeteorInterface`

**Implementation**

- Add `project` selection while defaulting to `CMIP6`.
- Add `scenario_mode` for CMIP7.
- Forward additional ESGF search, dataset-open, and cache options.
- Instantiate `Cmip7MeteorDataGetter` only for CMIP7.
- Include the project in trained-model provenance and cache validation.

**Tests**

- Existing interface fixtures continue to exercise CMIP6 by default.
- Mock both getter classes and assert only the selected backend is created.
- Assert CMIP7 kwargs are forwarded unchanged.
- Assert invalid projects fail before an ESGF search.
- Test pattern/noise cache naming for each project.
- Test one small mocked end-to-end training-data path from interface
  construction through data preparation.

**Acceptance criteria**

- Existing CMIP6 interface calls require no changes.
- Selecting CMIP7 is explicit and does not change CMIP6 behavior.
- Training and generation consume the same internal structures for both
  projects.

**Implementation checkpoint (2026-11-30)**

- `MeteorInterface` accepts `project="CMIP7"` and `scenario_mode`, defaults
  to CMIP6, rejects unknown projects, and forwards CMIP7 search/open options.
- Pattern/noise training and absolute-reference lookups use the selected
  project's historical, future, and control experiments. The SCM forcing used
  in training is the mode's own CMIP7 scenario (`scen7-h` / `esm-scen7-h`),
  built on demand from the CMIP7 ScenarioMIP emissions on Zenodo
  (`meteor.cmip7_forcing`); fitting against SSP2-4.5 forcing would leave the
  scenario mismatch in the residual (aerosol) pattern and the noise.
- Pattern/noise model cache names include the project. CMIP6 getter options
  that conflict with CMIP7 mode/configuration are rejected explicitly.
- Added mocked interface tests for default/selected getter dispatch, mode
  experiment routing, cache naming, and invalid configuration. Run these
  before treating Phase 7 as complete.

### Phase 8: Dependency, documentation, and release validation

**Implementation**

- Add the agreed `intake-esgf` dependency form, initially recommended as an
  optional `cmip7` extra.
- Add a clear missing-dependency error for direct CMIP7 use.
- Add one CMIP7 example for each supported scenario mode.
- Update the main README feature/module table only once the API is finalized.

**Tests**

- Validate installation metadata exposes the CMIP7 extra.
- Test the missing-dependency message with the import seam mocked.
- Run formatting, lint, type diagnostics, and the focused CMIP6/CMIP7 suites.
- Run a manually enabled, network-marked CMIP7 smoke test.

**Acceptance criteria**

- A CMIP6-only installation still imports and runs without `intake-esgf`.
- A CMIP7 installation includes all required runtime packages.
- The documented example matches the implemented API.

**Implementation checkpoint (2026-11-30)**

- The optional `cmip7` extra, missing-dependency message, and README install/
  usage examples for both scenario modes are in place.
- Registered a `network` pytest marker and added a one-year-window ESGF smoke
  test gated by `METEOR_RUN_ESGF_SMOKE=1`; normal test runs skip it.
- The regular test suite and formatting/lint checks pass.
- The explicitly enabled one-year ESGF smoke test passed, including live
  discovery and xarray opening of the selected monthly `tas` data.

## Test layers and coverage

### Unit tests

Fast, deterministic, and network-free. These should cover:

- configuration and mapping branches;
- scenario-mode selection;
- complete-member discovery;
- dataset selection and normalization;
- errors and empty-result behavior;
- monthly/yearly output;
- training-dataset composites;
- cache path/key isolation;
- interface backend dispatch.

Use fake `ESGFCatalog` and xarray fixtures instead of mocking the entire
getter, because the catalog-to-xarray boundary is the main behavior introduced
by this work.

### Contract/regression tests

These should protect interfaces shared with CMIP6:

- CMIP6 getter output dimensions and attributes;
- CMIP6 cache paths and cache validation;
- training dictionary keys;
- interface defaults;
- trained-model naming and portable-artifact loading.

### Optional integration/smoke tests

Mark network tests separately, for example with a `network` or `esgf`
pytest marker. They may:

- search one known CMIP7 model and variable;
- download or stream one bounded monthly file;
- verify xarray opens with the expected variable;
- exercise one CMIP7 cache miss followed by a cache hit.

These tests must not be required for ordinary unit test runs.

### Coverage priorities

The target is decision-complete coverage rather than a percentage-only goal.
Coverage should explicitly include:

- both scenario modes;
- both CMIP control experiments;
- complete and incomplete member sets;
- every initially supported variable mapping;
- catalog search, clone/subset, and dataset opening failures;
- cache miss, hit, corruption, and project mismatch;
- CMIP6 and CMIP7 interface dispatch.

Use existing coverage tooling on the CMIP7 module and related integration
points. The first implementation should aim to cover all non-network branches;
the only excluded lines should be dependency/network adapters with dedicated
mocked contract tests or manually run smoke tests.

## Suggested delivery order

1. Phases 1-2 in one reviewable change: decisions, mappings, and shared helpers.
2. Phases 3-4: CMIP7 discovery and retrieval.
3. Phase 5: training composites and baseline selection.
4. Phase 6: cache isolation.
5. Phases 7-8: high-level integration, packaging, docs, and validation.

This keeps ESGF retrieval testable before it is exposed through the complete
interface and avoids making cache or training behavior depend on an unfinished
API.

## Documentation

- Add a CMIP7 example showing `project` and `scenario_mode`.
- Document installation of the optional CMIP7 dependency.
- Document variable mappings and how advanced users override ESGF facets.
- Keep CMIP6 examples unchanged.

## Decisions to make before implementation

1. Which variables beyond `tas` and `pr`, if any, belong in the first version?
2. Should users be allowed to provide a fixed member ID, or should the first
  complete member always be selected automatically initially?

Resolved decisions:

- Default scenario mode: `concentration`.
- `intake-esgf` dependency: optional `cmip7` extra.
- Project selection: `project="CMIP7"` in `data_getter_kwargs`.
- Initial variable/branding mappings:
  `tas` -> `tavg-h2m-hxy-u`;
  `pr` -> `tavg-u-hxy-u`, both at monthly frequency.
- Member pairing uses `r/i/p` identity and requires a consistent `f` within
  each scenario mode, while allowing different `f` values between modes.
- Initial member selection is automatic: choose the first numerically ordered
  complete member. A fixed-member override is deferred.
- Initial supported variables are limited to `tas` and `pr`; additional
  variables are deferred pending mapping, unit, transform, and metadata review.
