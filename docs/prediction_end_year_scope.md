# Prediction end-year scope

## Purpose

Scope a change that allows `MeteorPatternScaling.predict_from_combined_experiment` and `MeteorInterface.generate_ensemble_outputs` to handle scenarios ending before or after 2100. This document describes the current code and possible approaches; it does not implement a fix. The behavior below is based on source inspection, not a new runtime reproduction.

## Current behavior

### Direct pattern-scaling predictions

- [`predict_from_combined_experiment`](../src/meteor/meteor.py#L488) derives `nystart` from the first emissions index, sets `emstart` to that year plus 100, and unconditionally sets `nyend` to 2100. There is no end-year argument. This applies to both emissions and concentration runs.
- [`ScmEngineForPatternScaling`](../src/meteor/scm_forcer_engine.py#L155) validates `nystart <= emstart <= nyend`; its SCM loop runs through `nyend` inclusive. Input coverage shorter than the configured run can cause the SCM to fail; longer inputs do not extend the run. The exact failures and required input coverage depend on CICERO-SCM and should be reproduced in tests.
- [`imodel_filter`](../src/meteor/pattern_logic_lib.py#L97) sizes the convolution and annual `time` coordinate from the forcing-series length, starting at `nystart`. The combined predictor converts those year coordinates to pandas datetimes. Thus, extending the SCM horizon is necessary for longer predictions, but datetime conversion and downstream consumers also need checking for the intended year range.

### Interface generation

- [`generate_ensemble_outputs`](../src/meteor/meteor_interface.py#L624) accepts an inclusive `start_year` and `end_year`, but these select an output window; they are not passed as an SCM horizon to the pattern model. For a standard scenario, a request beyond 2100 can be truncated by slicing the shorter prediction without an explicit coverage error. Other downstream operations may instead fail on length or coordinate mismatches.
- [`_get_or_compute_pattern_scaling`](../src/meteor/meteor_interface.py#L860) clips custom requests to emissions availability, then pads both emissions and concentrations through 2100 by repeating their values at the earlier of their last index values. It clips the resulting output to that earlier original end year. This can hide missing future input by running an artificial extension; it also assumes both tables contain that earlier year. The loader passes DataFrames through without copying, so padding can modify caller-owned inputs.
- The annual prediction normally has a datetime `time` coordinate, while the interface checks for a `year` attribute and otherwise assumes a 1750 base year. Month offsets can therefore be wrong for scenarios starting in another year. Slicing also does not by itself prove the full requested interval exists. The output metadata records the requested year range, even when custom input clipping or short predictions change the actual range.
- Noise generation uses the full predicted monthly warming trajectory before slicing to the requested window. Changing the horizon must preserve the early trajectory and spin-up alignment. Temperature scaling for non-`tas` variables makes a separate `tas` prediction and must use the same horizon.
- Crop yield impacts make separate direct `tas` and `pr` predictions, without the custom-input padding in the main interface path, then filter their annual results to the requested years. They need the same horizon and input-coverage policy as the main output path.

### Input loading and related paths

- [`load_emissions_concentrations`](../src/meteor/scm_input_lib.py#L102) uses `InputHandler({})` for emissions files; a source comment says its defaults truncate emissions to 1750-2100. The standard-scenario loader also constructs `InputHandler({})`. Verify actual CICERO-SCM behavior and packaged input ranges before relying on file-based scenarios beyond 2100. Concentration files are read separately; custom scenarios without explicit concentrations use a bundled base scenario.
- [`build` of forcing bundles](../src/meteor/timeseries_bundle.py#L225) independently configures `nyend=2100`. It is not a call to the combined predictor, but should be considered if bundle-based predictions are expected to support the same horizons.
- Training paths also use the combined predictor, and residual-pattern training has a separate SCM configuration. These may intentionally retain their existing training horizons; they should not be changed inadvertently.

## Candidate approaches

1. **Derive the horizon from input coverage.** Infer an inclusive end year from the common valid emissions and concentrations range. This makes direct predictions follow the supplied scenario, but needs an explicit rule for gaps, mismatched ends and which inputs CICERO-SCM actually requires in each mode.
2. **Add an explicit end year.** Add an optional keyword to the combined predictor and pass the interface's effective horizon through all prediction calls. Validate coverage and fail clearly when insufficient. A default of 2100 preserves existing direct-call behavior, but leaves short inputs failing unless callers opt in; deriving the default from input coverage changes existing results for longer inputs.
3. **Hybrid.** Allow an explicit inclusive end year, infer it from common input coverage when omitted, and validate both paths. At the interface, either run only through the requested end or retain a full-scenario horizon for reuse and spin-up. The choice affects performance and reproducibility and should be explicit.

Recommended direction: use the hybrid approach, with an explicit compatibility decision for the direct API's omitted argument. Treat the interface's requested window and the SCM horizon as distinct: preserve all required history from the scenario start, and ensure the SCM horizon covers the requested end. Do not silently extrapolate unless a documented, opt-in policy is agreed.

## Decisions and implementation scope

- Define annual integer index requirements: ordering, uniqueness, continuity, inclusive bounds, and validation of emissions and concentrations for `conc_run=False` and `True`. Decide whether missing coverage raises or whether existing custom-scenario clipping remains supported; never report requested years as generated when they are not present.
- Resolve the interaction with `emstart = nystart + 100`: horizons before `emstart` are rejected by the SCM configuration. Decide whether this spin-up assumption is an API requirement or needs a separate design change; do not simply lower `emstart` without checking the scientific implications.
- Make file loading preserve the required range, including standard and custom inputs, and check bundled scenario coverage. Avoid mutating DataFrames supplied by callers. For any chosen extension policy, handle mismatched input ends and missing years explicitly.
- Propagate one resolved horizon through main predictions, separate temperature-scaling predictions and crop impacts. Derive month origins from actual prediction coordinates and validate the resulting window. Keep output coordinates, noise slices, transforms, impacts and metadata consistent with the effective range.
- Decide whether forcing bundles share this contract, and whether training remains on its current horizon. Check date representation limits, noise-model and transform-reference coverage, compute/memory costs, and scientific validity of extrapolating fitted patterns far beyond training data.
- Document any change to the default direct-call behavior and the migration path for existing callers.

## Proposed verification

- Direct predictor: annual coordinates and inclusive lengths for a scenario ending before 2100, at 2100, and after 2100; both forcing modes; explicit and omitted horizon; insufficient or non-contiguous inputs; the `emstart` boundary; and unchanged 2100 results under the chosen compatibility policy.
- Interface: standard and custom scenarios, DataFrame and file inputs, mismatched coverage, a non-1750 start, requested windows before and after 2100, and windows outside available data. Check actual years, monthly lengths, metadata, and that inputs are not mutated.
- Exercise noise on/off, temperature scaling for a non-`tas` variable, time-series and gridded outputs, and crop impacts; verify that all share the same effective years. Check transform-reference coverage separately.
- Update the existing custom-padding unit test in [`test_meteor_interface.py`](../tests/unit/test_meteor_interface.py#L1111) to reflect the agreed policy, and add an integration-level check using real SCM inputs so mocked predictions cannot conceal truncation or input-loader behavior. Cover forcing bundles if included in the change.