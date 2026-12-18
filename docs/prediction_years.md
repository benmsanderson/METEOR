# Prediction years and forcing inputs

METEOR separates the SCM simulation interval from the output window. All year bounds are inclusive. The simulation includes the history needed for pattern convolution and, in the interface, stochastic spin-up; `start_year` selects the first year returned, not the first year simulated.

## Interface example

After training an interface, request output beyond 2100 by setting `end_year`:

```python
from meteor import MeteorInterface

emulator = MeteorInterface(model="NorESM2-MM", variables=["tas"])
emulator.train(verbose=False)

ensemble = emulator.generate_ensemble_outputs(
    scenario="ssp245",
    start_year=2090,
    end_year=2150,
    timeseries=["global"],
    include_noise=False,
    verbose=False,
)
```

This example needs a trained model and scenario inputs covering the full simulation interval. The bundled SSP emissions cover 1750-2500 and concentrations cover 1700-2500. Available model reference data and software date limits may be narrower; see [Limitations](#limitations).

Optional keyword-only arguments `nystart`, `emstart`, `nyend`, and `conc_run` control the SCM. By default, `nystart` is the first emissions year and `emstart` is `nystart + 100`. When `nyend` is omitted, the interface runs through the common input coverage up to 2100, or through `end_year` if that is later. An explicit `nyend` must be at least `end_year` and must be covered by both inputs.

The requested output must lie inside the simulation interval. The returned metadata records the requested output years; METEOR does not silently clip the window or extend inputs.

## Direct pattern-scaling example

Using the trained pattern model from the interface above:

```python
from meteor.scm_input_lib import load_emissions_concentrations_from_name

emissions, concentrations = load_emissions_concentrations_from_name("ssp245")
annual = emulator.pattern_models["tas"].predict_from_combined_experiment(
    emissions,
    concentrations,
    ["tas"],
    nyend=2150,
)["tas"]
```

The result includes annual predictions from `nystart` through `nyend`. Direct prediction uses the same optional year settings and `conc_run` flag. If `nyend` is omitted, it uses the earlier of 2100 and the common input end; set `nyend` explicitly to predict past 2100. `return_patterns_per_mode=True` returns modes separately.

## Inputs and forcing modes

Both APIs require emissions and concentration DataFrames with unique, increasing integer year indices and complete required coverage. Interface custom scenarios accept DataFrames or CICERO-SCM formatted file paths, for example `{"emissions": emissions, "concentrations": concentrations}`. If custom concentrations are omitted, the interface uses the chosen `base_scenario` concentrations, defaulting to `ssp245`. File loading preserves all available years. Missing years or missing values in supplied columns for required years raise an error; no values are extrapolated.

`conc_run=False` is the default. CO2 is emissions-driven; other gases generally use supplied concentrations before `emstart` and emissions thereafter. Setting `emstart` after `nyend` keeps those other gases concentration-driven for the whole run. At the `emstart == nyend` boundary, some precalculated gases still use supplied concentrations for the final year. With `conc_run=True`, the SCM uses supplied concentrations for the concentration-driven gases; emissions are still needed for emissions-based forcing components.

The SCM also uses fixed reference years. Both inputs must contain 2010, and emissions must have continuous coverage through 2010 even if the run ends earlier. `nystart` must not be later than 2010. For the default TAR methane lifetime in an emissions run with `emstart <= nyend`, `nystart` must not be later than 2000. Other required years in the simulation must also be present.

For an emissions-driven run extending beyond `emstart`, `nystart` must be earlier than `emstart` so the SCM can initialize concentrations. The equality is allowed in concentration-driven runs and when the simulation ends at `emstart`.

## Compatibility and limitations

- Direct predictions with input ending before 2100 now default to the common input end instead of always attempting 2100. Interface requests beyond input coverage now fail instead of padding or clipping custom scenarios. File loaders now retain years beyond 2100.
- Annual prediction times are converted to pandas datetime values. Supported date ranges and resolutions depend on the installed pandas and xarray versions. Nanosecond timestamps cannot represent years after 2262; coarser-resolution environments can represent later years, but they are not portable across all supported environments.
- Distribution transforms, particularly the default precipitation transform, are fitted on the CMIP6 reference data that overlaps the output window. The reference need not cover the whole window: for output beyond the end of the reference (typically 2100) it is clipped to the available years, so the transform is fitted on that period only. A window starting before the reference begins, or without 12 months of reference data, is still an error. This is separate from SCM input coverage.
- Longer full trajectories increase computation and memory use, especially for monthly fields, ensembles, and convolution. Predictions far beyond training data are extrapolations and require scientific assessment; input availability does not establish their validity.
- Forcing-bundle export has a separate fixed 2100 horizon and is not changed by these prediction settings.