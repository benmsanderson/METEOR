"""
SCM_FORCER_ENGINE

Module to facility ciceroscm to create forcing time series
for pattern scaling
"""

import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from ciceroscm import concentrations_emissions_handler, input_handler


def aerosol_priority_mapping(
    comps, bc_oc_to_co2=True
):  # pylint: disable=too-many-branches
    """
    Produce aerosol mapping

    Parameters
    ----------
    comps : list
            List of the components that have forcing experiments
    bc_oc_to_co2 : bool
        Whether to model bc and oc as CO2 if experiments for them
        specifically are not available. Default for this is true
        assuming that CO2 timescales are more appropriate than
        SO2 in modelling them, but can easily be set to False to
        invoce the opposite behaviour

    Returns
    -------
    dict
        Where aerosol components that don't have direct mappings
        from the forcing experiments are mapped to what component
        their forcings should be taken from
    """
    aerosols = {
        "SO4_IND": "SO2",
        "SO4_DIR": "SO2",
        "BMB_AEROS_BC": "BC",
        "BMB_AEROS_OC": "OC",
    }
    missing_keys = list(set(aerosols.values()) - set(comps))
    if len(missing_keys) == 3:
        return {
            "SO4_IND": "CO2",
            "SO4_DIR": "CO2",
            "BMB_AEROS_BC": "CO2",
            "BMB_AEROS_OC": "CO2",
            "SO2": "CO2",
            "BC": "CO2",
            "OC": "CO2",
        }
    for miss in missing_keys:
        if "BC" not in missing_keys:
            aerosols[miss] = "BC"
            for aermiss, value in aerosols.items():
                if value == miss:
                    aerosols[aermiss] = "BC"
        elif "OC" not in missing_keys:
            aerosols[miss] = "OC"
            for aermiss, value in aerosols.items():
                if value == miss:
                    aerosols[aermiss] = "OC"
        else:
            aerosols[miss] = "SO2"
            for aermiss, value in aerosols.items():
                if value == miss:
                    aerosols[aermiss] = "SO2"
    if bc_oc_to_co2:
        carbon_aerosols = ["BC", "OC", "BMB_AEROS_BC", "BMB_AEROS_OC"]
        for carbon_aerosol in carbon_aerosols:
            aerosols[carbon_aerosol] = "CO2"
    return aerosols


@dataclass
class ScmEngineConfigurations:
    """
    Dataclass for scm engine configurations
    """

    # pylint: disable=too-many-instance-attributes
    gaspam_data: pd.DataFrame
    concentrations_data: pd.DataFrame
    emissions_data: pd.DataFrame
    emstart: int = 2000
    nystart: int = 1950
    nyend: int = 2100
    idtm: int = 24
    nat_ch4_data: pd.DataFrame = None
    nat_n2o_data: pd.DataFrame = None
    conc_run: bool = True

    def __post_init__(self):
        """
        Set sensible defaults for natural emissions if they are missing.
        """
        if self.nat_ch4_data is None:
            self.nat_ch4_data = pd.DataFrame(
                data={"CH4": np.ones(self.nyend - self.nystart + 1) * 242.09},
                index=np.arange(self.nystart, self.nyend + 1),
            )
        if self.nat_n2o_data is None:
            self.nat_n2o_data = pd.DataFrame(
                data={"N2O": np.ones(self.nyend - self.nystart + 1) * 11.7027},
                index=np.arange(self.nystart, self.nyend + 1),
            )

        # ciceroscm (>= 2.1.5) reads emissions by position from the first
        # simulated year and rejects data that starts earlier; older versions
        # looked them up by year. Scenario files start in 1750, so trim to
        # nystart for runs that start later.
        if len(self.emissions_data) and self.emissions_data.index[0] < self.nystart:
            self.emissions_data = self.emissions_data.loc[self.nystart :]

        # TODO : Possibly take this out or make more flexible
        if self.conc_run:
            self.concentrations_data.loc[self.emstart : self.emstart + 6].iloc[:] = (
                self.concentrations_data.loc[self.emstart, :]
            )
            self.emissions_data.loc[self.emstart : self.emstart + 6].iloc[:] = (
                self.emissions_data.loc[self.emstart, :]
            )


def run_single_experiment(pamset, input_h):
    """
    Run the concentrations_emissions part of the SCM

    Parameters
    ----------
    pamset : dict
             Pamset to the concentrations handler, can be empty
    input_h : input_handler.InputHandler
         Defining the Concetrations Emissions handler that this object will
         run

    Returns
    -------
    dict
        Forcing dictionary from concentrations_emissions_handler calculations
    """
    ce_handler = concentrations_emissions_handler.ConcentrationsEmissionsHandler(
        input_h, pamset
    )
    ce_handler.reset_with_new_pams(pamset)
    # print(pamset)
    for year in range(pamset["nystart"], pamset["nyend"] + 1):
        ce_handler.emi2conc(year)
        ce_handler.conc2forc(year, 0, 0)
    return ce_handler.forc


class ScmEngineForPatternScaling:
    """
    Class to support handling scm-scaling and forcing
    timeseries creation for a pattern scaling object

    Attributes
    ----------
    cfg : ScmEngineConfigurations
          Dataclass to hold the configurations that define the input handler
          and options in a convenient way.
    input_h : input_handler.InputHandler
         Defining the Concetrations Emissions handler that this object can
         run to either do scaling experiments, or to run and
         split into forcerrs
    """

    def __init__(self, cfg=None):
        """
        Parameters
        ----------
        cfg : dict
              Optional dictionary with values for the ScmEngineConfiguration
              contents
        """
        if cfg is None:
            cfg = {}

        # Validate and set defaults for all config parameters
        cfg = _validate_and_set_defaults(cfg)

        # Load default data files if not provided
        if "concentrations_data" not in cfg:
            cfg["concentrations_data"] = input_handler.read_inputfile(
                os.path.join(
                    os.path.dirname(__file__),
                    "default_scm_data",
                    "ssp245_conc_RCMIP.txt",
                )
            )
        if "emissions_data" not in cfg:
            ih_temp = input_handler.InputHandler({})
            cfg["emissions_data"] = ih_temp.read_emissions(
                os.path.join(
                    os.path.dirname(__file__),
                    "default_scm_data",
                    "ssp245_em_RCMIP.txt",
                )
            )

        _validate_scm_input_data(cfg)
        cfg["emissions_data"] = cfg["emissions_data"].loc[cfg["nystart"] :].copy()
        cfg["concentrations_data"] = (
            cfg["concentrations_data"].loc[cfg["nystart"] :].copy()
        )

        # Create the configuration object
        self.cfg = ScmEngineConfigurations(
            gaspam_data=input_handler.read_components(
                os.path.join(
                    os.path.dirname(__file__),
                    "default_scm_data",
                    "gases_vupdate_2022_AR6.txt",
                )
            ),
            **cfg,
        )

        self.input_h = input_handler.InputHandler(asdict(self.cfg))

    def run_to_get_scaling(self, exps):
        """
        Get per experiment scaling for a list of experiments

        Parameters
        ----------
        exps : list
               list of experiment names to be included
               the experiment names should be either base
               or on the format forcerxperturbationscaling
               so2 can be called sul

        Returns
        -------
        np.ndarray
               Mapped along the experiments with the scaling per
               each experiment at the same index
        """
        scaling = np.zeros(len(exps))
        run_dict = {k: v for k, v in asdict(self.cfg).items() if not k.endswith("data")}
        run_dict["emstart"] = 2101
        run_dict["nyend"] = self.cfg.emstart + 5
        baseline_emissions = self.cfg.emissions_data.copy()
        baseline_concentrations = self.cfg.concentrations_data.copy()
        base_input = self.input_h
        if self.cfg.conc_run:
            for data in (baseline_emissions, baseline_concentrations):
                data.loc[self.cfg.emstart : self.cfg.emstart + 6, :] = data.loc[
                    self.cfg.emstart, :
                ].to_numpy()
            baseline_cfg = asdict(self.cfg)
            baseline_cfg["emissions_data"] = baseline_emissions
            baseline_cfg["concentrations_data"] = baseline_concentrations
            base_input = input_handler.InputHandler(baseline_cfg)
        base_forcing = run_single_experiment(run_dict, base_input)
        for i, exp in enumerate(exps):
            run_dict_exp = run_dict.copy()
            if exp == "base":
                continue
            species = exp.split("x")[0].upper()
            if species == "SUL":
                species = "SO2"
            multiplicator = exp.split("x")[1]
            if multiplicator == "anom":
                scaling[i] = 1
                continue
            multiplicator = int(multiplicator)
            em_here = baseline_emissions.copy()
            conc_here = baseline_concentrations.copy()

            if species in conc_here.columns:
                conc_here.loc[self.cfg.emstart : self.cfg.emstart + 6, species] = (
                    conc_here[species][self.cfg.emstart] * multiplicator * np.ones(7)
                )
            if species in em_here.columns:
                em_here.loc[self.cfg.emstart : self.cfg.emstart + 6, species] = (
                    em_here[species][self.cfg.emstart] * multiplicator * np.ones(7)
                )
            run_dict_exp["gaspam_data"] = self.cfg.gaspam_data
            run_dict_exp["nat_ch4_data"] = self.cfg.nat_ch4_data
            run_dict_exp["nat_n2o_data"] = self.cfg.nat_n2o_data
            run_dict_exp["emissions_data"] = em_here
            run_dict_exp["concentrations_data"] = conc_here
            ih_here = input_handler.InputHandler(run_dict_exp)
            exp_forcing = run_single_experiment(run_dict, ih_here)
            scaling[i] = (
                exp_forcing["Total_forcing"][-1] - base_forcing["Total_forcing"][-1]
            )
        return scaling

    def run_and_return_per_forcer_results(self, exps):
        """
        Run scm and separate forcing timeseries per
        forcer in the experiment list

        Parameters
        ----------
        exps : list
               list of experiment names to be included
               the experiment names should be either base
               or on the format forcerxperturbationscaling
               so2 can be called sul

        Returns
        -------
        dict
             Dictionary including the forcing time series
             per forcer experiment. Forcers are matched to the
             compound that has been perturbed by name. Aerosols
             are mapped to other aerosols if they are included
             otherwise all forcers for which no particular
             experiment is included is mapped to CO2
        """
        # TODO : Deal with if co2 experiment is not included
        # TODO : Deal with several experiments for the same component
        forcing_total = run_single_experiment(asdict(self.cfg), self.input_h)
        forcing = {}
        comps = [exp.split("x")[0].upper() for exp in exps]
        for i, exp in enumerate(exps):
            forcing[exp] = np.zeros(len(forcing_total["Total_forcing"]))
            if exp.split("x")[0].upper() == "CO2":
                co2_name = exp
                forcing[exp] = forcing_total["Total_forcing"]
            if exp.split("x")[0].upper() == "SUL":
                comps[i] = "SO2"
        aerosol_mapping = aerosol_priority_mapping(comps)
        for comp, forc_series in forcing_total.items():
            if comp in comps:
                forcing[exps[comps.index(comp)]] = (
                    forcing[exps[comps.index(comp)]] + forc_series
                )
                forcing[co2_name] = (  # pylint: disable=possibly-used-before-assignment
                    forcing[co2_name] - forc_series
                )
            elif comp in aerosol_mapping:
                forcing[exps[comps.index(aerosol_mapping[comp])]] = (
                    forcing[exps[comps.index(aerosol_mapping[comp])]] + forc_series
                )
                forcing[co2_name] = forcing[co2_name] - forc_series

        return forcing


def _validate_and_set_defaults(cfg):
    """
    Validate config and set sensible defaults for temporal parameters.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary

    Returns
    -------
    dict
        Validated configuration with defaults set

    Raises
    ------
    ValueError
        If temporal parameters are inconsistent
    """
    # Set defaults for temporal parameters
    defaults = {
        "emstart": 2000,
        "nystart": 1950,
        "nyend": 2100,
        "conc_run": True,
    }

    for key, default in defaults.items():
        if key not in cfg:
            cfg[key] = default

    # Sanity checks for temporal consistency
    if cfg["nystart"] > cfg["emstart"]:
        raise ValueError(
            f"nystart ({cfg['nystart']}) must be <= emstart ({cfg['emstart']}). "
            "The simulation start year (nystart) should not be after the emission start year."
        )

    if cfg["nystart"] > cfg["nyend"]:
        raise ValueError(
            f"nystart ({cfg['nystart']}) must be <= nyend ({cfg['nyend']}). "
            "The simulation start year should not be after the simulation end year."
        )
    if (
        not cfg["conc_run"]
        and cfg["nystart"] == cfg["emstart"]
        and cfg["emstart"] < cfg["nyend"]
    ):
        raise ValueError(
            "An emissions-driven run extending beyond emstart requires "
            "nystart < emstart for SCM concentration initialization."
        )
    return cfg


def _validate_scm_input_year_index(name, data):
    """Validate the year index before resolving or checking the SCM horizon."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if data.index.empty:
        raise ValueError(f"{name} must have at least one year")
    if not pd.api.types.is_integer_dtype(data.index.dtype):
        raise ValueError(f"{name} must have an integer year index")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError(f"{name} years must be unique and increasing")


def resolve_scm_prediction_options(
    emissions_data,
    concentrations_data,
    *,
    nystart=None,
    emstart=None,
    nyend=None,
    conc_run=False,
    minimum_nyend=None,
):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """
    Resolve and validate SCM settings for a pattern-scaling prediction.

    Parameters
    ----------
    emissions_data, concentrations_data : pd.DataFrame
        Annual input data indexed by year.
    nystart, emstart, nyend : int, optional
        Simulation start, emissions start, and inclusive simulation end.
        Defaults are the first emissions year, 100 years later, and common
        input coverage capped at 2100, respectively.
    conc_run : bool, optional
        Use concentration-driven SCM mode; defaults to False.
    minimum_nyend : int, optional
        Minimum inferred end year. An explicit ``nyend`` is not changed.

    Returns
    -------
    dict
        Resolved SCM settings without the input DataFrames.

    Raises
    ------
    ValueError
        If the years or required input coverage are invalid.
    """
    _validate_scm_input_year_index("emissions_data", emissions_data)
    _validate_scm_input_year_index("concentrations_data", concentrations_data)
    if nystart is None:
        nystart = emissions_data.index[0]
    if emstart is None:
        emstart = nystart + 100
    if nyend is None:
        nyend = min(2100, emissions_data.index[-1], concentrations_data.index[-1])
        if minimum_nyend is not None:
            nyend = max(nyend, minimum_nyend)
    # ciceroscm silently replaces values that are not Python int/float (such
    # as np.int64 from a DataFrame index) with its own defaults, e.g. nyend
    # 2100, so pass plain Python types.
    options = {
        "nystart": int(nystart),
        "emstart": int(emstart),
        "nyend": int(nyend),
        "conc_run": bool(conc_run),
    }
    _validate_and_set_defaults(options.copy())
    _validate_scm_input_data(
        {
            **options,
            "emissions_data": emissions_data,
            "concentrations_data": concentrations_data,
        }
    )
    return options


def _validate_scm_input_data(cfg):
    """Validate annual coverage required by the SCM and its reference years."""
    start_year = cfg["nystart"]
    end_year = cfg["nyend"]
    scm_defaults = concentrations_emissions_handler.check_pamset({})
    reference_year = scm_defaults["ref_yr"]
    if start_year > reference_year:
        raise ValueError(
            f"nystart ({start_year}) must be <= the SCM reference year "
            f"({reference_year}) for correctly aligned emissions."
        )

    required_years = pd.Index(range(start_year, end_year + 1))
    for name in ("emissions_data", "concentrations_data"):
        data = cfg[name]
        _validate_scm_input_year_index(name, data)

        if name == "emissions_data":
            years = pd.Index(range(start_year, max(end_year, reference_year) + 1))
        else:
            years = required_years.union(pd.Index([reference_year]))
        if (
            name == "emissions_data"
            and not cfg["conc_run"]
            and cfg["emstart"] <= end_year
            and scm_defaults["lifetime_mode"] == "TAR"
        ):
            if start_year > 2000:
                raise ValueError(
                    f"nystart ({start_year}) must be <= 2000 for the SCM's "
                    "TAR methane lifetime reference."
                )
            years = years.union(pd.Index([2000]))
        missing = years.difference(data.index)
        if not missing.empty:
            raise ValueError(f"{name} is missing required years: {missing.tolist()}")
        missing_values = data.loc[years].isna()
        if missing_values.any(axis=None):
            missing_years = missing_values.index[missing_values.any(axis=1)].tolist()
            missing_columns = missing_values.columns[missing_values.any()].tolist()
            raise ValueError(
                f"{name} has missing values in required years {missing_years} "
                f"for columns {missing_columns}"
            )
