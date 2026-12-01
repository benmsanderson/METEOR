"""Configuration for CMIP7 ESGF training data."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Cmip7ScenarioFamily:
    """Physical experiments belonging to one CMIP7 training family."""

    control: str
    historical: str
    future: str

    @property
    def experiments(self) -> tuple[str, ...]:
        """Return the complete set of family-specific experiments."""
        return (self.control, self.historical, self.future)


@dataclass(frozen=True)
class Cmip7Variable:
    """ESGF facets and output identity for a METEOR variable."""

    variable_id: str
    variable_branding_suffix: str
    frequency: str = "mon"
    result_name: str | None = None

    @property
    def output_name(self) -> str:
        """Return the variable name expected in opened xarray data."""
        return self.result_name or self.variable_id

    @property
    def search_facets(self) -> dict[str, str]:
        """Return the facets needed to select one branded CMIP7 variable."""
        return {
            "variable_id": self.variable_id,
            "variable_branding_suffix": self.variable_branding_suffix,
            "frequency": self.frequency,
        }


# Match ensemble identity by r/i/p, but retain f and require it to stay
# consistent within a scenario family. Different families may use different f
# indices; dropping f entirely could mix distinct forcing realizations.
CMIP7_SCENARIO_FAMILIES = {
    "concentration": Cmip7ScenarioFamily(
        control="piControl",
        historical="historical",
        future="scen7-h",
    ),
    "emissions": Cmip7ScenarioFamily(
        control="esm-piControl",
        historical="esm-hist",
        future="esm-scen7-h",
    ),
}

DEFAULT_CMIP7_SCENARIO_FAMILY = "concentration"
CMIP7_CO2_EXPERIMENT = "abrupt-4xCO2"

CMIP7_VARIABLES = {
    "tas": Cmip7Variable(
        variable_id="tas",
        variable_branding_suffix="tavg-h2m-hxy-u",
    ),
    "pr": Cmip7Variable(
        variable_id="pr",
        variable_branding_suffix="tavg-u-hxy-u",
    ),
}


def get_cmip7_scenario_family(name: str) -> Cmip7ScenarioFamily:
    """Return a validated CMIP7 scenario-family configuration.

    Parameters
    ----------
    name : str
        ``"concentration"`` or ``"emissions"``.

    Raises
    ------
    ValueError
        If the family is not supported.
    """
    try:
        return CMIP7_SCENARIO_FAMILIES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(CMIP7_SCENARIO_FAMILIES))
        raise ValueError(
            f"Unsupported CMIP7 scenario family {name!r}; expected one of: {choices}"
        ) from exc


def get_cmip7_variable(meteor_name: str) -> Cmip7Variable:
    """Return the ESGF identity of a METEOR variable.

    Parameters
    ----------
    meteor_name : str
        Variable name used by METEOR, such as ``"tas"`` or ``"pr"``.

    Raises
    ------
    ValueError
        If no verified CMIP7 mapping exists for the variable.
    """
    try:
        return CMIP7_VARIABLES[meteor_name]
    except KeyError as exc:
        choices = ", ".join(sorted(CMIP7_VARIABLES))
        raise ValueError(
            f"No CMIP7 variable mapping for {meteor_name!r}; mapped variables: "
            f"{choices}"
        ) from exc


def get_cmip7_training_experiments(scenario_family: str) -> tuple[str, ...]:
    """Return every experiment required to train one CMIP7 scenario family."""
    family = get_cmip7_scenario_family(scenario_family)
    return (family.control, CMIP7_CO2_EXPERIMENT, family.historical, family.future)
