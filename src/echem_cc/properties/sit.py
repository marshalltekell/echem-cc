r"""Specific ion interaction theory (SIT) formulas (verdox_pilot reference §3.1, §12.1).

Expressions in the state-block temperature T, molar concentrations c (mol m^-3) and ionic
strength I (mol m^-3), used by the SIT equation of state of :mod:`echem_cc.properties.liquid`
and by the rate forms of :mod:`echem_cc.properties.liquid_reactions`.

Activity coefficients (§3.1.1), with ρ_sol the water density:

.. math::

   \log_{10}\gamma_i = -\frac{z_i^2 A\sqrt{I}}{1 + B\rho_{sol}^{-1/2}\sqrt{I}}
   + \sum_j c_j\varepsilon_{ij}, \qquad
   I = \frac{1}{2}\sum_i z_i^2 c_i

Debye--Hückel slope from the relative permittivity of water (§12.1):

.. math::

   \epsilon_r = a + bT + cT^2, \qquad A = C_{DH}(\epsilon_r T)^{-3/2}

with C_DH = 1.8248e6 L^1/2 mol^-1/2 K^3/2 and B = 1.5 kg^1/2 mol^-1/2.
"""

from typing import Any

from pyomo.environ import log, sqrt
from pyomo.environ import units as pyunits

LN10 = 2.302585092994046
"""float: ln 10."""

RHO_REF = 1000.0 * pyunits.kg / pyunits.m**3
"""pyomo expression: 1 kg L^-1, the density that converts A and ε to the molal basis of the
osmotic coefficient (§3.1.5: A_γ = A ln 10, ε_γ = ε ln 10 with A in L^1/2 mol^-1/2 and ε
in L mol^-1)."""


def permittivity_water(a: Any, b: Any, c: Any, T: Any) -> Any:
    r"""Return the static relative permittivity of water (CRC 6-220; §12.1).

    .. math::

       \epsilon_r = a + bT + cT^2

    Parameters
    ----------
    a : pyomo Var
        Constant term, dimensionless.
    b : pyomo Var
        Linear coefficient, K^-1.
    c : pyomo Var
        Quadratic coefficient, K^-2.
    T : pyomo Var or expression
        Temperature, K.

    Returns
    -------
    pyomo expression
        ε_r, dimensionless.
    """
    return a + b * T + c * T**2


def debye_huckel_slope(C: Any, eps_r: Any, T: Any) -> Any:
    r"""Return the Debye--Hückel slope A (m^3/2 mol^-1/2) (§3.1.1, §12.1).

    .. math::

       A = C_{DH}(\epsilon_r T)^{-3/2}

    Parameters
    ----------
    C : pyomo Var
        C_DH, m^3/2 mol^-1/2 K^3/2.
    eps_r : pyomo expression
        Relative permittivity of water, dimensionless.
    T : pyomo Var or expression
        Temperature, K.

    Returns
    -------
    pyomo expression
        A, m^3/2 mol^-1/2.
    """
    return C * (eps_r * T) ** -1.5


def debye_huckel_term(A: Any, B: Any, rho: Any, I: Any) -> Any:
    r"""Return the Debye--Hückel term D of log10 γ_i = -z_i^2 D + ... (§3.1.1).

    .. math::

       D = \frac{A\sqrt{I}}{1 + B\rho_{sol}^{-1/2}\sqrt{I}}

    Parameters
    ----------
    A : pyomo expression
        Debye--Hückel slope, m^3/2 mol^-1/2.
    B : pyomo Var
        Denominator constant, kg^1/2 mol^-1/2.
    rho : pyomo expression
        Water density ρ_sol, kg m^-3.
    I : pyomo expression
        Ionic strength, mol m^-3.

    Returns
    -------
    pyomo expression
        D, dimensionless.
    """
    s = sqrt(I)
    return A * s / (1 + B * rho**-0.5 * s)


def osmotic_excess(A: Any, B: Any, rho: Any, I: Any, m_eps: Any) -> Any:
    r"""Return (Φ - 1) Σ_k m_k (mol kg^-1), the SIT osmotic term (§3.1.5).

    .. math::

       (\Phi - 1)\sum_k m_k = -\frac{2A_\gamma}{B^3}\Big(t - 2\ln t - \frac{1}{t}\Big)
       + \sum_c\sum_a\varepsilon_\gamma(c, a)\,m_c m_a

    .. math::

       t = 1 + B\sqrt{I_m}, \qquad I_m = \frac{I}{\rho_{sol}}, \qquad
       A_\gamma = A\rho_\mathrm{ref}^{1/2}\ln 10, \qquad
       \varepsilon_\gamma = \varepsilon\rho_\mathrm{ref}\ln 10

    with ρ_ref = 1 kg L^-1 (:data:`RHO_REF`).

    Parameters
    ----------
    A : pyomo expression
        Debye--Hückel slope, m^3/2 mol^-1/2.
    B : pyomo Var
        Denominator constant, kg^1/2 mol^-1/2.
    rho : pyomo expression
        Water density ρ_sol, kg m^-3.
    I : pyomo expression
        Ionic strength, mol m^-3.
    m_eps : pyomo expression
        Σ_c Σ_a ε(c, a) m_c m_a with ε in m^3 mol^-1 and m in mol kg^-1, m^3 mol kg^-2.

    Returns
    -------
    pyomo expression
        (Φ - 1) Σ_k m_k, mol kg^-1.
    """
    t = 1 + B * sqrt(I / rho)
    A_g = A * RHO_REF**0.5 * LN10
    return -2 * A_g / B**3 * (t - 2 * log(t) - 1 / t) + LN10 * RHO_REF * m_eps
