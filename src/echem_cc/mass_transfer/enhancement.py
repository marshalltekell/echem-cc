r"""CO2 enhancement factor from the film reaction depth (verdox_pilot reference §5.1).

Closed-form replacement of the liquid-film BVP (§5): the enhancement factor is the inverse
of the dimensionless reaction depth λ of the cold-start film guess (§5.1), with the film
thickness x_L = D_CO2 / k_L of the Song (2018) k_L (§4):

.. math::

   \lambda = \frac{1}{x_L}\sqrt{\frac{D_{CO_2}}{k_\text{eff}}}, \qquad
   10^{-4} \le \lambda \le 1, \qquad
   E = \frac{1}{\lambda}

.. math::

   k_\text{eff} = k'_{11,f}[\text{Q}^{2-}] + k'_{8,f}[\text{OH}^-] + k'_{7,f}[\text{H}_2\text{O}]

With x_L = D_CO2 / k_L, 1/λ is the Hatta number, Ha = sqrt(D_CO2 k_eff) / k_L. k'_j,f is the
effective forward rate constant of the reaction package
(:func:`~echem_cc.properties.liquid_reactions.effective_rate_constant`), equal to k_j,f with
SIT = 0.
"""

from typing import Any

from idaes.core.util.math import smooth_max, smooth_min
from idaes.models.properties.modular_properties.base.utility import (
    get_concentration_term,
)
from pyomo.environ import exp, log

from echem_cc.properties.liquid_reactions import effective_rate_constant

K_EFF_TERMS = {"R11": "Q_2-", "R8": "OH_-", "R7": "H2O"}
"""dict: rate reaction to the reactant, other than CO2, of its pseudo-first-order term in
k_eff (§5.1)."""

LAMBDA_MIN = 1e-4
"""float: lower limit of λ (§5.1); the upper limit is 1."""

CLIP_EPS = 1e-4
"""float: smoothing width of the λ limits in ln λ (dimensionless); E is within a relative
CLIP_EPS / 2 of the sharp limits."""


def pseudo_first_order_constant(rb: Any) -> Any:
    r"""Return k_eff, the pseudo-first-order rate constant of CO2 consumption (§5.1).

    .. math::

       k_\text{eff} = k'_{11,f}[\text{Q}^{2-}] + k'_{8,f}[\text{OH}^-]
       + k'_{7,f}[\text{H}_2\text{O}]

    Concentrations are the true molar concentrations of the reaction block's state, as in the
    rate expressions.

    Parameters
    ----------
    rb : ReactionBlockData
        Reaction block of :mod:`echem_cc.properties.liquid_reactions`.

    Returns
    -------
    pyomo expression
        k_eff, s^-1.
    """
    total = 0
    for r, j in K_EFF_TERMS.items():
        c = get_concentration_term(rb, r)
        total = total + effective_rate_constant(rb, r) * c["Liq", j]
    return total


def enhancement_factor(
    D_CO2: Any, k_eff: Any, k_L: Any, lambda_min: float = LAMBDA_MIN, eps: float = CLIP_EPS
) -> Any:
    r"""Return the enhancement factor E = 1/λ with λ limited to [λ_min, 1] (§5.1).

    .. math::

       x_L = \frac{D_{CO_2}}{k_L}, \qquad
       \lambda = \frac{1}{x_L}\sqrt{\frac{D_{CO_2}}{k_\text{eff}}}, \qquad
       E = \frac{1}{\lambda_c}

    The limits are applied smoothly in ln λ with the IDAES smooth_min and smooth_max of width
    eps:

    .. math::

       \ln\lambda_c = \mathrm{smooth\_max}\big(\mathrm{smooth\_min}(\ln\lambda,\ 0),\
       \ln\lambda_\mathrm{min}\big)

    Parameters
    ----------
    D_CO2 : pyomo expression
        CO2 diffusivity in the liquid, m^2 s^-1.
    k_eff : pyomo expression
        Pseudo-first-order rate constant, s^-1 (:func:`pseudo_first_order_constant`).
    k_L : pyomo expression
        Liquid-film coefficient, m s^-1
        (:func:`~echem_cc.mass_transfer.packing.liquid_film_coefficient`).
    lambda_min : float, optional
        Lower limit of λ, dimensionless; default :data:`LAMBDA_MIN`.
    eps : float, optional
        Smoothing width in ln λ, dimensionless; default :data:`CLIP_EPS`.

    Returns
    -------
    pyomo expression
        Enhancement factor E, dimensionless, between 1 and 1/λ_min.
    """
    x_L = D_CO2 / k_L
    ln_lam = 0.5 * log(D_CO2 / (k_eff * x_L**2))
    ln_lam_c = smooth_max(smooth_min(ln_lam, 0, eps), log(lambda_min), eps)
    return exp(-ln_lam_c)
