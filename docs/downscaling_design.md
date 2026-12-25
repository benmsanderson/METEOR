# On-demand downscaling: a separate tool — design

*Design document, 2026-12-25. Only test prototypes exist. It takes over the
downscaling material from [METEOR v2's scoping
document](multivariate_noise_scoping.md), and lives here only until the tool has
a repository of its own. All method choices are provisional.*

## Summary

A small, independent tool that takes **monthly climate-model fields** and adds
**spatial and daily detail, only where and when a user asks for it**. METEOR is
its first and best-supported input, but any model's monthly output should work.
Coarse models have the most to gain, so NorESM2-LM (about 2°) is the first test
model, with NorESM2-MM (about 1°) as a finer version to check against.

**Where it stands.** Starting from NorESM2-LM's own monthly output, a prototype
recovers most of NorESM2-MM's fine detail for today's climate. It mostly misses
how that detail shifts with warming (see [Donor days on
NorESM2](#donor-days-on-noresm2)).

## Principles

**The coarse climate is computed once, and refined only where, when and as far as
someone asks**, as a web map loads detail when you zoom in.

1. **Refinement is local.** It needs only the nearby coarse state, a data tile
   and a seed.
2. **The coarse state is the truth.** Every refinement averages back to it.
3. **The view does not change the answer.** The same place, date, realization
   and seed give the same result, whatever window was opened and in whatever
   order.
4. **Heavy work happens offline.** Machine learning may help build better tiles.
   Using a tile never needs it.

Every method below is judged against these first, and on skill second.

## Three ways it is used

It is **designed for the first**; the other two follow from it.

| Use | What runs | Cost |
| --- | --- | --- |
| **Explore** a few realizations in one region | Fine monthly maps, or daily weather for a chosen period | Interactive |
| **Summarize** across many realizations | A short list of metrics (hottest day, wettest day, dry days, longest dry spell), predicted directly from the monthly state | Nearly free |
| **Assess risk** in detail | The same daily refinement as *Explore*, run for many realizations | Batch computing |

A risk assessment uses the same tiles and rules as exploring, so the two agree.
It also checks the metrics, which are a shortcut to the same numbers.

## Why a separate tool

- The principles imply it: refinement reads the coarse state and never changes
  it, which is an interface.
- It can be tested without an emulator: give it a climate model's own monthly
  output, and compare with that model's own daily output.
- METEOR stays monthly. If it later models extremes directly, that would be as
  metrics, which this tool can accept as an input.

| What a separate tool could lose | How to limit it |
| --- | --- |
| Context that a plain monthly file lacks | Optional inputs in the contract, which METEOR fills in |
| METEOR's compact form (a few series and patterns, not gridded files) | Accept in-memory arrays for a small window, not only NetCDF |
| One implementation: it needs Python and browser versions | The tile format is the contract, with shared reference cases, as for METEOR's bundles |

## Input contract

One strict format, with a small adapter per source. Xarray in memory, or NetCDF.

| Input | Needed? | Notes |
| --- | --- | --- |
| Monthly `tas` and `pr` on a latitude–longitude grid | Yes | CF names and units |
| The same model's reference period | Yes | Bias is removed by working with changes from it, added to an observed climatology |
| Model, scenario, realization, seed | Yes | Fixes the random choices; an adapter can derive a seed |
| Global temperature | Optional | For warming adjustments; computed if the fields are global |
| Forced change, separately | Optional | METEOR knows it; for a single climate-model run it can only be estimated |
| Per-model daily adjustment | Optional | A generic one is used for unknown models |

*The trap is "any model".* Models differ in grid, bias and how they distribute
rain over days. So only two sources are supported at first (see *First phase*),
and generality is claimed only when a second model works without changing this
table.

**The coarse grid is not settled.** The tests so far used a common 1° grid. That
is too fine for NorESM2-LM (1.9° × 2.5°): regridding it to 1° adds no detail, but
makes the tool treat interpolation as information. Tiles probably have to be
built for about 2° as well, and the tests below repeated from there.

## What a tile holds

Much of the fine detail in space is fixed, because mountains and coasts stay put,
so **weights** can describe it. Daily weather has no fixed pattern, so a tile has
to hold **examples** of it.

| Content | Used for |
| --- | --- |
| Observed fine climatology | Every refinement |
| Weights from coarse to fine | Best-estimate monthly maps |
| A library of observed fine-scale days, all variables together | Daily weather, and realistic single monthly maps |
| Metric coefficients | The *Summarize* use |

**Donor days: the candidate for refining time and space together.**

1. *Choose, coarsely.* Each region and month of a realization is given a donor
   month from the library, with a similar coarse state. This is a few numbers
   per region and month, set by the seed.
2. *Fetch and scale.* Only the chosen days, for the user's region, are fetched and
   scaled so that they average to the coarse monthly value. One year of one
   variable at 0.05° is roughly 150 kB per 1° cell at one byte per value, before
   compression.

Because each donor supplies all variables, their link at fine scale is kept.
The fine monthly map of a single realization would be the average of its chosen
days, which would make a separate random field unnecessary. That is untested.

## Hard problems

1. **Seams.** Storms are larger than any tile. If neighbouring regions choose
   different donors, their weather does not join up; but one donor for the whole
   globe cannot match every region's month. *This is the main design problem.*
2. **Month boundaries.** Dry spells and heatwaves cross them, so consecutive
   donors must join sensibly.
3. **Warming.** The same monthly rain may arrive in fewer, heavier events in a
   warmer climate. The library holds only past weather, so each model needs an
   adjustment to its daily distribution.
4. **Unprecedented events** can only be rescaled versions of past ones.
5. **Combining sources.** Observations give the local detail, and each climate
   model gives the change. How to join them, above all for metrics, is not
   designed.

## First phase

*Step 2 is done, and steps 3 and 4 in part: see [Donor days on
NorESM2](#donor-days-on-noresm2).*

**1. Interface.** Two inputs: NorESM2-LM's own monthly output, and METEOR trained
on NorESM2-LM. Differences between the results then come from the emulator.

**2. Can MM's detail be recovered from LM's resolution?** LM and MM are separate
runs with different weather, so LM cannot be compared with MM month by month.
That takes two tests:

| Test | Input | Compared with | Tells us |
| --- | --- | --- | --- |
| **A. Same run** | MM averaged to LM's grid | The same MM run, month by month and day by day | Whether the method recovers the lost detail |
| **B. Real LM** | LM's own output | MM's statistics: climatology, variability, extremes, change with warming | Whether that still holds when the input is a different, coarser model |

- Tiles are built from MM's historical runs, with one member held out, and also
  tested on MM's ssp585 run. Unlike observations, this gives a fine-scale truth
  under **strong warming**.
- Baselines: interpolation for temperature, change factors for precipitation.
- Differences between MM's own members set the noise level for B.
- *Limit:* MM is only about twice as fine as LM in each direction. Passing is
  necessary, but does not show that 2° to 0.1° works. That relies on
  observations, or on a finer NorESM run.

**3. Seams and month boundaries**, with donor days: measure spatial correlation
across region edges, and spell lengths across months, against MM's own.

**4. Warming.** Fit metrics and donor days on historical (and ssp245) daily output;
test on ssp585, 2071–2100. Compare each with and without a warming adjustment. If
donor days need more than a simple adjustment, the library itself must span the
warming, for example with model days added.

**5. Generality.** Repeat with MPI-ESM1-2-LR, **without changing the interface**.
It has ten ssp585 members, against NorESM's one, so it also gives firmer results
for extremes.

**6. New NorESM runs**, specified from what is then missing. Likely candidates:
more members at high warming, a fuller set of daily variables, and a
higher-resolution run.

### Data

Members with complete daily `pr` and `tasmax` in the Pangeo CMIP6 archive, checked
2026-12-24 by the dates and length of each store (a dash means not checked):

| Model | historical | ssp126 | ssp245 | ssp370 | ssp585 |
| --- | --- | --- | --- | --- | --- |
| NorESM2-LM | 3 | 0 | 3 | 1 | 1 |
| NorESM2-MM | 3 | 1 | 2 | 1 | 1 |
| MPI-ESM1-2-LR | 10 | – | – | – | 10 |
| CanESM5 | 50 | – | – | – | 50 |
| MIROC6 | 50 | – | – | – | 50 |
| ACCESS-ESM1-5 | 29 | 0 | 0 | 0 | 4 |

- All have daily piControl.
- With one ssp585 member each, late-century extremes in NorESM rest on 30 years.
- NorESM2-LM has no *monthly* ssp585 `pr` in this archive, and member r1's
  historical monthly `pr` starts in 1950. Both can be computed from daily `pr`.

**Wider survey**, for later models. From catalog listings on 2026-11-18, for
historical and ssp245 (Pangeo, and ESGF through the DKRZ and CEDA index nodes).
It did not check that variables share a member, or that their time coverage is
complete. The four variables are daily `tas`, `tasmax`, `pr` and `psl`.

- All four daily variables, complete in Pangeo (21): ACCESS-CM2,
  BCC-CSM2-MR, CMCC-ESM2, CNRM-CM6-1, CNRM-ESM2-1, CanESM5, EC-Earth3,
  EC-Earth3-Veg, GFDL-CM4, GFDL-ESM4, INM-CM4-8, INM-CM5-0,
  IPSL-CM6A-LR, KACE-1-0-G, MIROC6, MPI-ESM1-2-HR, MPI-ESM1-2-LR,
  MRI-ESM2-0, NorESM2-LM, NorESM2-MM, TaiESM1.
- Complete only with ESGF (8): ACCESS-ESM1-5, CMCC-CM2-SR5, FGOALS-g3,
  HadGEM3-GC31-LL, KIOST-ESM, MIROC-ES2L, NESM3, UKESM1-0-LL.
- Missing only daily `tasmax` (3): CESM2, CESM2-WACCM, IITM-ESM. They
  suffice if hottest day is not needed.
- Partial (4): AWI-CM-1-1-MR (no historical `pr` or `psl`),
  CAMS-CSM1-0 (no daily `psl`), CNRM-CM6-1-HR (no ssp245 `tasmax` or
  `pr`), FGOALS-f3-L (no ssp245 daily output).
- Little or no daily output (4): CAS-ESM2-0, GISS-E2-1-G, GISS-E2-1-H,
  MCM-UA-1-0.
- piControl: 26 models have all four daily variables.

## What has been tested so far

The first two tests used observations and a 1° coarse grid. The third used
NorESM2, from about 2° to about 1°.

### Daily detail

On GHCN-Daily rain gauges (4,555 stations in 452 1° cells with
at least six stations each, 2011–2023). Each method sees only the cell's monthly
totals for a year left out of the fit. *Resampled days* come from one of the
four other years with the closest total for that month, scaled to match it.

| | Longest dry spell (CDD) | Wet days | Wettest day (Rx1day) |
| --- | --- | --- | --- |
| **Mean, relative to stations** | | | |
| True cell-average days, then change factors | 0.94 | 1.30 | 0.76 |
| Resampled cell-average days, then change factors | 0.93 | 1.29 | 0.79 |
| Resampled whole days of station data | 1.01 | 0.97 | 1.06 |
| **Year-to-year correlation** | | | |
| Resampled cell-average days, then change factors | 0.54 | 0.69 | 0.41 |
| Resampled whole days of station data | 0.50 | 0.65 | 0.37 |
| Metric regressed directly on monthly totals | 0.54 | 0.78 | 0.51 |

- **Time and space cannot be downscaled one after the other.** Change factors
  scale the area average's drizzle but cannot remove it, so the bias is there
  even when the cell's daily weather is known exactly. The result is also too
  uniform: wet and dry days correlate at 0.94 between stations in a cell,
  against 0.57 observed and 0.56 for resampled whole days.
- **Regressing the metric directly does at least as well from year to year**, at
  almost no cost. It gives the expected value only, so it needs a residual.

*Limits:* the stations are mostly in North America and Australia. Gauges are read
at different times of day, which probably exaggerates the area average's
drizzle. The resampling is basic, so its correlations could improve, and it
makes the wettest day too variable (1.22 times the observed SD). The regression's
inputs were standardized over all years, a small advantage. Nothing here
tests warming.

*Reading it:* refining time first and space second fails, so the two are refined
together; and metrics can be predicted directly from the monthly state.

### Monthly detail in space

Fitted on observations coarsened to a common 1° land grid, scored on years
held out of the fit: ERA5-Land temperature (0.1°, trained 2000–2015, tested
2016–2023) and CHIRPS precipitation (0.05°, 50°S–50°N, trained 1981–2010, tested
2011–2023). Every variant is corrected so its fine values average to the 1°
cell.

*Changed from the plan:* only the common 1° grid was tested; the seasonal and
5×5 variants were not taken global. A **continuous-input** operator was added,
which takes its inputs from the interpolated coarse field, so its inputs do not
jump at cell edges.

Total explained variance turned out to be a poor score. Interpolation already
passes the 90% threshold set in advance (median R² 0.99 for temperature),
because most of the variance is coarse and is given to every method. The scores
below use only the **detail below 1°**: the anomaly minus its 1° cell mean.
*Variance kept* is the method's fine variance divided by the observed; 1 is
right. *Seams* compares jumps across 1° cell edges with jumps elsewhere; the
observations give 1.00 for temperature and 1.35 for precipitation.

| | R² | Variance kept | Seams | R² for the observed trend |
| --- | --- | --- | --- | --- |
| Temperature: interpolation | 0.47 | 0.44 | 1.24 | 0.29 |
| Temperature: 3×3 operator | 0.64 | 0.67 | 1.51 | 0.43 |
| Temperature: continuous-input operator | 0.61 | 0.61 | 1.06 | 0.40 |
| — with random field | 0.39 | 0.83 | 1.04 | |
| Precipitation: change factor | 0.52 | 0.51 | 1.11 | 0.40 |
| Precipitation: 3×3 operator | 0.48 | 0.55 | 1.60 | 0.48 |
| Precipitation: continuous-input operator | 0.49 | 0.52 | 1.11 | 0.47 |
| — with random field | 0.16 | 0.85 | 1.08 | |

- **Temperature: the continuous-input operator does best overall.** It beats interpolation in
  every terrain class and avoids the 3×3 operator's visible seams.
- **Precipitation: change factors are enough.** The operators are slightly worse
  against CHIRPS, and better at stations by too little to matter (below). They
  follow the observed trend somewhat better, which is the one argument for
  revisiting this.
- **Any deterministic map is too smooth**, keeping about half to two-thirds of
  the fine variance. A random field with the residual's size and spatial scales
  brings this to 0.83–0.85 without adding seams. It lowers R² by design, so it
  is for realistic single realizations, not for best estimates. Its size must
  be learned from cross-validated residuals, which are 7–16% larger than
  in-sample ones. It is still too weak, by 11–12% overall and 32% for
  temperature in high mountains.
- **At stations the gain in anomalies is small.** Median R², test years:

  | | 1° cell | Change factor or interpolation | Continuous-input operator | Gridded dataset itself |
  | --- | --- | --- | --- | --- |
  | Temperature (6,360 stations) | 0.886 | 0.889 | 0.891 | 0.888 |
  | Precipitation (10,789 stations) | 0.691 | 0.727 | 0.730 | 0.761 |

  Fitting the temperature operator to each station instead raises mountain R²
  from 0.80 to 0.85, so the gridded training data are a limit too. The
  precipitation scores are not independent, since CHIRPS blends in gauges, and
  92% of those stations are in North America and Australia.
- **Trends carry over in part.** Weights fitted on detrended anomalies beat the
  baseline for the observed trend, but understate its fine detail by about
  half. Detail below 1° is 4% of the temperature trend's spatial variance over
  all land, and 45% in high mountains. These trends are short and partly natural
  variability, so this is weak evidence about strong warming; that needs
  high-resolution model runs.

*Reading it, provisionally:* weights for temperature and change factors for
precipitation give best estimates. For realistic single realizations, the random
field and donor days are both candidates. Random fields drawn separately for
each variable would weaken the hot-dry link; donor days would keep it. Fine-scale
change is understated, above all in mountains, and output should say so.

*Not tested:* ESM grids, a second precipitation dataset, a precipitation
operator that cannot go negative (0.5% of cell-months do now, 1% with the
random field), and 8-bit weights.

### Donor days on NorESM2

The library is daily output from NorESM2-MM r1 and r2, 1950–2014. Pass marks were
written before each set of results. The method, in its second version:

- One donor month per land mass (16 regions), picked at random from the five best
  matches among 130 library years.
- Around each month's end, every cell switches donor on the day, within five
  either side, when the two donors agree best.
- The monthly fine map is a best estimate (interpolated anomaly on the fine
  climatology), times or plus the donor's own departure from its best estimate.
- Coarse daily rain is reshaped by a power, so that its concentration into few
  days follows monthly rain and global temperature. This *warming term* is fitted
  on historical and ssp245 runs.

**Test A, same run.** Input: MM r3 averaged to 2×2 blocks. Truth: the same run,
1985–2014.

| Check | Result | Numbers |
| --- | --- | --- |
| Wet days, typical bias | Pass | 1.1 days; change factors 4.0–4.6 |
| Longest dry spell, typical bias | Miss | 1.5 days; change factors 1.8 (mark: half). Two MM runs differ by 2.1 |
| Skill of monthly detail, mean of 10 realizations (R²) | Miss | Rain 0.46, best estimate alone 0.56; temperature 0.40 and 0.45 |
| Fine variance kept | Pass | Rain 0.96, temperature 0.87 |
| Seams, neighbour correlation in daily rain | Pass, except at 6 of about 12,000 pairs | 94% of MM's across coarse-cell edges; 89% at 8 cells, just under the 90% mark |
| Month ends | Pass | Mean dry spell −2% |

The first version chose donors for square regions and failed on seams (0.1 against
MM's 0.92 across region edges). One donor for the whole globe scored about the
same as one per land mass.

*Share of MM's own change by 2071–2100 under ssp585 (mark: 80–120%):*

| | Without warming term | With it |
| --- | --- | --- |
| Wet days | −57% (wrong sign) | 71% |
| Wettest day | 27% | 62% |
| Longest dry spell | 114% | 104% |
| Hottest day | 93% | 93% |

The term was fitted up to about 1.6 °C of further warming and tested at 3.1 °C.
Why it falls short is not known.

**Test B, real LM.** Input: LM's own monthly output, as it is or with its mean
climate corrected to MM's. LM and MM differ at large scales, so only **detail
inside a coarse cell** is scored. R² of the 30-year-mean pattern:

| | LM interpolated | Change factors | LM as it is | LM corrected | Another MM run |
| --- | --- | --- | --- | --- | --- |
| Wet days | 0.31 | 0.71 | 0.93 | 0.98 | 0.98 |
| Longest dry spell | 0.39 | 0.74 | 0.72 | 0.84 | 0.81 |
| Wettest day | 0.23 | 0.16 | 0.58 | 0.71 | 0.62 |
| Hottest day | 0.38 | 0.85 | 0.95 | 0.99 | 0.98 |

- Corrected LM passes every mark. LM as it is misses the pattern mark for wet
  days (just) and dry spells, and passes the rest.
- Point against area-average weather is right for both: a point has 6.4–6.6
  fewer wet days than its coarse cell, against 6.3 in MM.
- Neighbour correlation is 94–99% of MM's, and month-to-month variance of the
  detail 0.82–0.92.
- **The fine pattern's change with warming is mostly missed.** Correlation with
  MM's change, corrected LM, against a rough upper limit estimated from MM's two
  ssp245 runs: wet days 0.52 of 0.90, hottest day 0.23 of 0.96, dry spell 0.29 of
  0.59, wettest day 0.06 of 0.39. The likely cause, untested, is that the mean
  fine map keeps its historical shape.

*Limits:* the mean fine pattern comes from MM's library, so matching it is partly
built in. The scores average 12 realizations, and the other MM run is a single,
noisier one; in a one-realization trial, corrected LM would have missed on dry
spells (0.74) and wettest day (0.52). There is one ssp585 run of each model, and
it has now been seen, so changes to the warming treatment need another model.
A step from 2° to 1° says little about 2° to 0.1°.

*Reading it:* donor days, with one donor per land mass, are the method to build.
Correcting the source's mean climate should be a standard, optional first step.

## Open questions

- [x] How should donors be chosen so that weather joins up across regions? *One
      per land mass, with a flexible switch at month ends.*
- [ ] Does letting the mean fine pattern shift with warming recover MM's change,
      and does that hold in another model?
- [ ] Is the average of donor days a better fine monthly map than weights plus a
      random field? *On NorESM2 it keeps the right variance; not yet compared
      directly.*
- [ ] One set of tiles per coarse resolution (about 1° and 2°), or one that
      adapts?
- [ ] Do the links from monthly state to metrics hold under strong warming?
- [ ] How can separately fitted metrics be kept consistent with each other, and
      with generated weather?
- [ ] Which observations supply the day library? It needs several variables,
      fine resolution, a long record, and terms that allow redistribution.
- [ ] Does any use need sea-level pressure to choose better donors?
- [ ] Is daily output from other NorESM runs already archived?
- [ ] Licence.

## Appendix: alternatives considered

*Moved from METEOR v2's scoping document, where "the core" means METEOR and "the
mapper" any method that turns months into days.*

**Daily weather.** Candidate methods:

| Method | Strength | Weakness |
| --- | --- | --- |
| Statistical weather generator (e.g. GWGEN; Sommer & Kaplan 2017) | Cheap, open source, global | Mostly one site and one variable at a time: weak spatial and cross-variable coherence |
| Analog resampling ("method of fragments") from ERA5 or W5E5 | Resamples whole observed days, so keeps spatial, temporal and cross-variable consistency; indices come straight from the daily fields | Cannot go beyond the observed record; changes in the shape of the daily distribution must be added separately |
| Conditional diffusion, monthly to daily (e.g. DiffESM; Bassetti et al. 2024) | Learns daily variability, including its change with warming | Needs a GPU, and daily training data |

Training data is the larger choice:

| Training data | Strength | Weakness |
| --- | --- | --- |
| Reanalysis only (ERA5, W5E5) | Real weather | About 85 years and little warming, so changes in daily extremes are extrapolated |
| CMIP6 daily output, pooled across models | Spans the warming range; learns how the daily distribution shifts | Inherits ESM biases at the daily scale |
| Pretrain on pooled CMIP6, anchor to reanalysis | Both | More work; must check that the anchoring keeps the learned response to warming |

AI weather and climate models (ACE2, Watt-Meyer et al. 2025; NeuralGCM;
GenCast) are another route: METEOR would supply boundary conditions, such as
sea-surface temperature patterns, and the model the weather. That gives
dynamically consistent daily weather, but loses the link to each ESM's own
behaviour, which is much of METEOR's identity. They are more useful as a
reference for checking a mapper's daily statistics.

**Spatial downscaling.** Options, cheapest first:

- **Change factors** onto an observed climatology (W5E5 at 0.5°, CHELSA at
  1 km, ERA5-Land at 9 km). The baseline every other option has to beat.
- **Quantile (delta) mapping** (Cannon et al. 2015; ISIMIP3BASD, Lange 2019;
  open-source implementations in xclim and ibicus). Applied one variable at a
  time it weakens dependence between variables, which undoes METEOR v2's coupling;
  multivariate methods such as MBCn (Cannon 2018) avoid that.
- **A linear map from the core's EOFs to fine-scale fields**, regressed on
  coarsened observations, plus a stochastic fine-scale residual. It ships as a
  matrix and runs in the browser. It is linear and assumes the coarse-to-fine
  relationship does not change with warming.
- **Generative downscaling** (diffusion, e.g. CorrDiff; Mardani et al. 2025).
  Super-resolution has many valid answers, so calibrated fine-scale
  variability needs a generative model. Trained on observations, it assumes
  the coarse-to-fine relationship holds as climate changes, which is doubtful
  for snowlines, orographic rain and convection. Trained on coarse/fine model
  pairs, as regional-climate-model emulators are (Doury et al. 2023; CORDEX,
  convection-permitting and km-scale global runs), it learns how that
  relationship changes, but inherits the fine model's biases and coverage.
  Analog methods such as LOCA2 (Pierce et al. 2023) are a non-ML reference.

### The coarse-to-fine operator, as planned

*Scoped 2026-12-20; tested 2026-12-23, with the results
[above](#monthly-detail-in-space). Kept as the record of the plan.*

A refined EOF basis is the native way to give the core finer output: a realization is its PCs, so any
resolution is the same PCs times a finer spatial basis, and the browser
fetches only the tiles in view, at the zoom level in view, as a web map
does. Storing refined EOFs directly is costly, though: about 200 bytes per
fine cell, variable and ESM (about 30 GB per variable and ESM for global land
at 1 km), and every change to the core's basis (mode count, seasonal scaling,
low-frequency treatment) would invalidate every tile.

The proposed alternative stores, for each fine cell, a few weights on the
3×3 or 5×5 coarse cells around it, fitted by regressing fine observations on
the same observations coarsened. The browser forms the coarse field from the
PCs and the core's EOFs and applies the operator. Applied to the EOFs, the
operator *is* a refined basis, but it is smaller, does not depend on the
noise basis, and if fitted on a common coarse grid can be shared across
ESMs. Each operator is corrected so its fine values average exactly to their
coarse cell, so the core stays the truth at its own scale. Single-file tile
archives (e.g. PMTiles) can be served from static hosting.

**Experiment, as planned.** The findings list what was changed.

- *Questions:* how much of the fine-scale monthly anomaly is a linear
  function of nearby coarse anomalies; how large a neighbourhood is needed,
  and whether it must vary with season; the size and correlation length of
  the leftover; whether a common 1° grid works as well as each ESM's grid.
- *Data:* temperature from ERA5-Land (0.1°, monthly, 2000–2023, on disk),
  trained on 2000–2015 and tested on 2016–2023. Not ERA5-Land precipitation,
  which is ERA5's interpolated; CHIRPS (0.05°, gauge-blended) or CHELSA
  instead. ERA5-Land's fine temperature detail is partly a static elevation
  correction, so it overstates what the operator explains; stations (e.g.
  ECA&D) check the leftover where they are dense.
- *Coarse grids:* MPI-ESM1-2-LR's (about 1.9°) and a common 1°, as land-only
  means. Anomalies remove each month's climatology and a linear trend at both
  scales; precipitation as a fraction of climatology.
- *Variants:* A, bilinear interpolation (the change-factor baseline); B, the
  parent cell scaled; C, a 3×3 neighbourhood fixed through the year; D, 3×3
  with two seasonal harmonics; E, 5×5. Ridge regression per fine cell, with
  weights smooth across the year.
- *Measures on test years:* explained variance by region, season, terrain
  roughness and distance from the coast; the gain over A (the decision
  number); lost spread; the leftover's SD and variogram; the operator applied
  to the coarse 2000–2023 trend against the fine trend (does a map fitted on
  anomalies hold under warming?); bytes per cell, and the loss with 8-bit
  weights.
- *Thresholds, set before looking:* for temperature, C or D explains at least
  90% in most land cells and clearly beats A in mountains and along coasts.
  For precipitation, none yet.
- *Out of scope:* daily data, the baseline and bias choice, fine forced
  patterns beyond the trend check, the tile format and the browser.

*Decision rule, set in advance:* if the operator clearly beats interpolation, it
replaces change factors as the light tier; if not, change factors stay.

## References

- Bassetti, S., Hutchinson, B., Tebaldi, C. & Kravitz, B. (2024). DiffESM:
  Conditional emulation of temperature and precipitation in Earth system
  models with 3D diffusion models. *Journal of Advances in Modeling Earth
  Systems*, 16, e2023MS004194. <https://doi.org/10.1029/2023MS004194>
- Cannon, A. J. (2018). Multivariate quantile mapping bias correction: an
  N-dimensional probability density function transform for climate model
  simulations of multiple variables. *Climate Dynamics*, 50, 31–49.
  <https://doi.org/10.1007/s00382-017-3580-6>
- Cannon, A. J., Sobie, S. R. & Murdock, T. Q. (2015). Bias correction of GCM
  precipitation by quantile mapping: how well do methods preserve changes in
  quantiles and extremes? *Journal of Climate*, 28, 6938–6959.
  <https://doi.org/10.1175/JCLI-D-14-00754.1>
- Doury, A., Somot, S., Gadat, S., Ribes, A. & Corre, L. (2023). Regional
  climate model emulator based on deep learning: concept and first evaluation
  of a novel hybrid downscaling approach. *Climate Dynamics*, 60, 1751–1779.
  <https://doi.org/10.1007/s00382-022-06343-9>
- Lange, S. (2019). Trend-preserving bias adjustment and statistical
  downscaling with ISIMIP3BASD (v1.0). *Geoscientific Model Development*, 12,
  3055–3070. <https://doi.org/10.5194/gmd-12-3055-2019>
- Mardani, M. et al. (2025). Residual corrective diffusion modeling for
  km-scale atmospheric downscaling. *Communications Earth & Environment*, 6,
  124. <https://doi.org/10.1038/s43247-025-02042-5>
- Pierce, D. W., Cayan, D. R., Feldman, D. R. & Risser, M. D. (2023). Future
  increases in North American extreme precipitation in CMIP6 downscaled with
  LOCA. *Journal of Hydrometeorology*, 24, 951–975.
  <https://doi.org/10.1175/JHM-D-22-0194.1>
- Sommer, P. S. & Kaplan, J. O. (2017). A globally calibrated scheme for
  generating daily meteorology from monthly statistics: Global-WGEN (GWGEN)
  v1.0. *Geoscientific Model Development*, 10, 3771–3791.
  <https://doi.org/10.5194/gmd-10-3771-2017>
- Watt-Meyer, O. et al. (2025). ACE2: accurately learning subseasonal to
  decadal atmospheric variability and forced responses. *npj Climate and
  Atmospheric Science*, 8, 205. <https://doi.org/10.1038/s41612-025-01090-0>
