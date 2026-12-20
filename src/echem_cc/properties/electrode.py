r"""Electrode couples of the aqueous quinone electrolyte and their formal potentials.

Each couple transfers one electron (verdox_stack ``physics/potential.py``; verdox_cv model
reference Sec. 5; verdox_pilot model reference Sec. 10):

======  ===============  ================
Couple  Oxidized         Reduced
======  ===============  ================
1       ``Q``            ``Q_-``
2       ``Q_-``          ``Q_2-``
16      ``Q(CO2)_-``     ``Q(CO2)_2-``
17      ``Q(CO2)2_-``    ``Q(CO2)2_2-``
19      ``QH``           ``QH_-``
======  ===============  ================

Couple 24 (QH2.+/QH2) is left out: QH2.+ is not a species of the liquid package. The
electrode kinetics, a single heterogeneous rate constant k_e and transfer coefficient α for
every couple, are read from a CSV (``data/electrode_parameters.csv`` by default) by
:func:`electrode_parameters`.

The formal potentials of couples 16, 17 and 19 follow from E_2 and the equilibrium constants
of the liquid property and reaction packages (:func:`formal_potentials`), so the couples are
consistent with the homogeneous equilibria.
"""

from numbers import Number
from os import PathLike
from pathlib import Path
from typing import Any

from idaes.core.util.constants import Constants
from pyomo.environ import units as pyunits

from echem_cc.properties.liquid import ln_k_vant_hoff, pk_vant_hoff
from echem_cc.properties.parameters import read_parameters
from echem_cc.properties.sit import LN10

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "electrode_parameters.csv"
"""Path: default electrode kinetics parameter CSV."""

COUPLES: dict[int, tuple[str, str]] = {
    1: ("Q", "Q_-"),
    2: ("Q_-", "Q_2-"),
    16: ("Q(CO2)_-", "Q(CO2)_2-"),
    17: ("Q(CO2)2_-", "Q(CO2)2_2-"),
    19: ("QH", "QH_-"),
}
"""dict: couple number to (oxidized, reduced) component names of the liquid package."""


def electrode_parameters(path: str | PathLike | None = None) -> dict[str, Any]:
    """Read the electrode kinetics parameters as Pyomo quantities.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to pyomo expression
        ``k_e`` (m s^-1) and ``alpha`` (dimensionless), each as ``value * units``.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    return {k: v * u for k, (v, u) in par.items()}


def _reaction_block(liquid: Any, reactions: Any, name: str) -> Any:
    """Return the parameter block of reaction name: rate reaction if there, else inherent."""
    if name in reactions.rate_reaction_idx:
        return getattr(reactions, "reaction_" + name)
    return getattr(liquid, "reaction_" + name)


def formal_potentials(liquid: Any, reactions: Any, T: Any) -> dict[int, Any]:
    r"""Formal potentials of the couples at zero ionic strength (verdox_pilot reference Sec. 10).

    As verdox_stack ``formal_potentials``, with K_11--K_14 and pKa4, pKa6 at T:

    .. math::

       E^\circ_1 = E_1, \qquad E^\circ_2 = E_2, \qquad
       E^\circ_{16} = E_2 + \frac{RT}{F}\ln\frac{K_{11}}{K_{13}}, \qquad
       E^\circ_{17} = E_2 + \frac{RT}{F}\ln\frac{K_{11}K_{12}}{K_{13}K_{14}}, \qquad
       E^\circ_{19} = E_2 + \frac{RT}{F}\ln\frac{K_{a,4}}{K_{a,6}}

    E_1 and E_2 are those of R1 and K_j(T) is van 't Hoff from K_j,ref and Δ_r H_j. R1, R13
    and R14 are read from the reaction package, or from the liquid package where they are
    inherent; pKa4 and pKa6 (van 't Hoff) from the inherent reactions R4 and R6.

    Parameters
    ----------
    liquid : GenericParameterBlock
        Liquid property package of :func:`~echem_cc.properties.liquid.liquid_config`.
    reactions : GenericReactionParameterBlock
        Liquid reaction package of
        :func:`~echem_cc.properties.liquid_reactions.liquid_reaction_config`.
    T : pyomo expression or float
        Temperature, K (a float is taken in K).

    Returns
    -------
    dict of int to pyomo expression
        Couple number, in the order of :data:`COUPLES`, to formal potential, V (vs the
        reference electrode of E_1 and E_2, Ag/AgCl).
    """
    if isinstance(T, Number):
        T = T * pyunits.K
    T_ref = liquid.temperature_ref
    RT_F = Constants.gas_constant * T / Constants.faraday_constant
    r1 = _reaction_block(liquid, reactions, "R1")
    E1, E2 = r1.k_eq_E1, r1.k_eq_E2
    u = pyunits.m**3 / pyunits.mol
    ln_k = {
        n: ln_k_vant_hoff(_reaction_block(liquid, reactions, f"R{n}"), T, T_ref, u)
        for n in (11, 12, 13, 14)
    }
    pKa4 = pk_vant_hoff(liquid.reaction_R4, T, T_ref)
    pKa6 = pk_vant_hoff(liquid.reaction_R6, T, T_ref)
    return {
        1: E1,
        2: E2,
        16: E2 + RT_F * (ln_k[11] - ln_k[13]),
        17: E2 + RT_F * (ln_k[11] + ln_k[12] - ln_k[13] - ln_k[14]),
        19: E2 + RT_F * (pKa6 - pKa4) * LN10,
    }
