r"""Structured-packing mass-transfer correlations (verdox_pilot reference §4, §4.2).

Effective area, liquid- and gas-film coefficients of Song, Seibert and Rochelle (2018) for
structured stainless-steel packing below the loading point, the liquid holdup of Billet and
Schultes (1999), and the overall two-film coefficient on a gas mole-fraction basis. Packing
parameters are read from a CSV (``data/packing_parameters.csv`` by default) by
:func:`packing_parameters`.

The correlations are dimensional: each argument is a Pyomo quantity with units (a Var,
Param, expression or ``value * units``), converted to SI before it enters the correlation,
and each result carries its SI units. The O2 coefficients (§4.2) are the same functions
evaluated with the O2 diffusivities; both correlations scale with D^0.5, so

.. math::

   k_La_{e,O_2} = k_La_e\left(\frac{D_{O_2,l}}{D_{CO_2}}\right)^{1/2}, \qquad
   k_ya_{e,O_2} = k_ya_e\left(\frac{D_{O_2,g}}{D_{CO_2,g}}\right)^{1/2}
"""

from os import PathLike
from pathlib import Path
from typing import Any

from pyomo.environ import sin, value
from pyomo.environ import units as pyunits

from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "packing_parameters.csv"
"""Path: default packing parameter CSV (Montz B1-200)."""

G_ACC = 9.8
"""float: gravitational acceleration in the correlations, m s^-2 (§4)."""

M_AIR = 28.97e-3
"""float: molar mass of air in the gas kinematic viscosity, kg mol^-1 (§4)."""

H_REF = 1.8
"""float: reference packed height of the Song (2018) correlations, m (§4)."""

_U = pyunits
_M = _U.m
_S = _U.s
_KG = _U.kg
_MOL = _U.mol


def _si(x: Any, u: Any) -> Any:
    """Return the dimensionless SI value of quantity x, with x converted to units u."""
    return _U.convert(x, to_units=u) / u


def packing_parameters(path: str | PathLike | None = None) -> dict[str, Any]:
    """Read the packing parameters as Pyomo quantities.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to pyomo expression
        ``a`` (m^2 m^-3), ``alpha_pack`` (rad), ``eps_pack``, ``C_h`` and ``f_L_MIN``
        (dimensionless), each as ``value * units``.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    return {k: v * u for k, (v, u) in par.items()}


def effective_area(a: Any, u_L: Any, rho_L: Any, sigma: Any) -> Any:
    r"""Effective mass-transfer area of the packing (§4; Song 2018).

    .. math::

       a_e = 1.16\,a\left(\frac{\rho_{sol}\sqrt{g}\,u_L}{\sigma\,a^{3/2}}\right)^{0.138}

    Parameters
    ----------
    a : pyomo expression
        Packing specific area, m^2 m^-3.
    u_L : pyomo expression
        Liquid superficial velocity, m s^-1.
    rho_L : pyomo expression
        Liquid mass density, kg m^-3.
    sigma : pyomo expression
        Liquid surface tension, N m^-1.

    Returns
    -------
    pyomo expression
        Effective area a_e, m^2 m^-3.
    """
    a_ = _si(a, _M**-1)
    group = _si(rho_L, _KG / _M**3) * G_ACC**0.5 * _si(u_L, _M / _S)
    group = group / (_si(sigma, _U.N / _M) * a_**1.5)
    return 1.16 * a_ * group**0.138 * _M**-1


def liquid_film_coefficient(u_L: Any, D_L: Any, mu_L: Any, rho_L: Any, a: Any, H: Any) -> Any:
    r"""Liquid-film mass-transfer coefficient (§4; Song 2018).

    .. math::

       k_L = 0.12\,u_L^{0.565}D_{CO_2}^{0.5}g^{1/6}\Big(\tfrac{\mu_{sol}}{\rho_{sol}}\Big)^{-0.4}
       a^{-0.065}\Big(\tfrac{H_{COL}}{1.8}\Big)^{-0.54}

    Parameters
    ----------
    u_L : pyomo expression
        Liquid superficial velocity, m s^-1.
    D_L : pyomo expression
        Liquid diffusivity of the transferred species, m^2 s^-1.
    mu_L : pyomo expression
        Liquid dynamic viscosity, Pa s.
    rho_L : pyomo expression
        Liquid mass density, kg m^-3.
    a : pyomo expression
        Packing specific area, m^2 m^-3.
    H : pyomo expression
        Packed height, m.

    Returns
    -------
    pyomo expression
        Liquid-film coefficient k_L, m s^-1.
    """
    nu = _si(mu_L, _U.Pa * _S) / _si(rho_L, _KG / _M**3)
    return (
        0.12
        * _si(u_L, _M / _S) ** 0.565
        * _si(D_L, _M**2 / _S) ** 0.5
        * G_ACC ** (1 / 6)
        * nu**-0.4
        * _si(a, _M**-1) ** -0.065
        * (_si(H, _M) / H_REF) ** -0.54
        * _M
        / _S
    )


def liquid_film_coefficient_area(
    u_L: Any, D_L: Any, mu_L: Any, rho_L: Any, sigma: Any, a: Any, H: Any
) -> Any:
    r"""Volumetric liquid-film coefficient, k_L times a_e (§4; Song 2018).

    .. math::

       k_La_e = 0.14\,a^{0.73}u_L^{0.7}g^{0.24}\mu_{sol}^{-0.4}D_{CO_2}^{0.5}
       \rho_{sol}^{0.54}\sigma^{-0.14}\Big(\tfrac{H_{COL}}{1.8}\Big)^{-0.54}

    Parameters
    ----------
    u_L : pyomo expression
        Liquid superficial velocity, m s^-1.
    D_L : pyomo expression
        Liquid diffusivity of the transferred species, m^2 s^-1.
    mu_L : pyomo expression
        Liquid dynamic viscosity, Pa s.
    rho_L : pyomo expression
        Liquid mass density, kg m^-3.
    sigma : pyomo expression
        Liquid surface tension, N m^-1.
    a : pyomo expression
        Packing specific area, m^2 m^-3.
    H : pyomo expression
        Packed height, m.

    Returns
    -------
    pyomo expression
        k_L a_e, s^-1.
    """
    return (
        0.14
        * _si(a, _M**-1) ** 0.73
        * _si(u_L, _M / _S) ** 0.7
        * G_ACC**0.24
        * _si(mu_L, _U.Pa * _S) ** -0.4
        * _si(D_L, _M**2 / _S) ** 0.5
        * _si(rho_L, _KG / _M**3) ** 0.54
        * _si(sigma, _U.N / _M) ** -0.14
        * (_si(H, _M) / H_REF) ** -0.54
        / _S
    )


def gas_film_coefficient_area(
    u_L: Any,
    u_G: Any,
    a: Any,
    alpha: Any,
    rho_L: Any,
    sigma: Any,
    D_G: Any,
    mu_G: Any,
    dens_mol_G: Any,
) -> Any:
    r"""Volumetric gas-film coefficient, k_y times a_e (§4; Song 2018).

    .. math::

       k_ya_e = 0.325\,u_L^{0.14}u_G^{0.62}a^{1.17}\sin(2\alpha)^{0.65}
       D_{CO_2,g}^{0.5}\Big(\tfrac{\rho_{sol}\sqrt{g}}{\sigma}\Big)^{0.14}
       \Big(\tfrac{\mu_g}{\rho_GM_\text{air}}\Big)^{-0.12}\rho_G

    Parameters
    ----------
    u_L : pyomo expression
        Liquid superficial velocity, m s^-1.
    u_G : pyomo expression
        Gas superficial velocity, m s^-1.
    a : pyomo expression
        Packing specific area, m^2 m^-3.
    alpha : pyomo expression
        Packing corrugation angle, rad.
    rho_L : pyomo expression
        Liquid mass density, kg m^-3.
    sigma : pyomo expression
        Liquid surface tension, N m^-1.
    D_G : pyomo expression
        Gas diffusivity of the transferred species at the column pressure, m^2 s^-1.
    mu_G : pyomo expression
        Gas dynamic viscosity, Pa s.
    dens_mol_G : pyomo expression
        Gas molar density at the column T and P, ρ_G, mol m^-3.

    Returns
    -------
    pyomo expression
        k_y a_e, mol m^-3 s^-1.
    """
    rho_G = _si(dens_mol_G, _MOL / _M**3)
    return (
        0.325
        * _si(u_L, _M / _S) ** 0.14
        * _si(u_G, _M / _S) ** 0.62
        * _si(a, _M**-1) ** 1.17
        * sin(2 * _si(alpha, _U.rad)) ** 0.65
        * _si(D_G, _M**2 / _S) ** 0.5
        * (_si(rho_L, _KG / _M**3) * G_ACC**0.5 / _si(sigma, _U.N / _M)) ** 0.14
        * (_si(mu_G, _U.Pa * _S) / (rho_G * M_AIR)) ** -0.12
        * rho_G
        * _MOL
        / _M**3
        / _S
    )


def overall_coefficient_area(k_ya_e: Any, k_La_e: Any, k_pc: Any, P: Any, E: Any = 1) -> Any:
    r"""Overall volumetric coefficient on a gas mole-fraction basis, two films in series (§4).

    .. math::

       K_ya_e = \left(\frac{1}{k_ya_e} + \frac{H\,MW_{sol}}{1000\,\rho_{sol}P\,k_La_e E}\right)^{-1}
       = \left(\frac{1}{k_ya_e} + \frac{K_{pc}}{P\,k_La_e E}\right)^{-1}

    with K_pc = H MW_sol / (1000 ρ_sol), the Henry's constant of the liquid package
    (``henry`` of :mod:`echem_cc.properties.liquid`, p = K_pc c). E = 1 for physical
    transfer (O2, §4.2).

    Parameters
    ----------
    k_ya_e : pyomo expression
        Gas-film volumetric coefficient, mol m^-3 s^-1.
    k_La_e : pyomo expression
        Liquid-film volumetric coefficient, s^-1.
    k_pc : pyomo expression
        Henry's constant, Pa m^3 mol^-1.
    P : pyomo expression
        Column pressure, Pa.
    E : pyomo expression or float, optional
        Enhancement factor, dimensionless; default 1.

    Returns
    -------
    pyomo expression
        K_y a_e, mol m^-3 s^-1.
    """
    return 1 / (1 / k_ya_e + k_pc / (P * k_La_e * E))


def holdup(u_L: Any, mu_L: Any, rho_L: Any, a: Any, C_h: Any, f_L_min: Any) -> Any:
    r"""Liquid holdup fraction below the loading point (§4; Billet and Schultes 1999).

    .. math::

       f_L = \left(12\,\frac{\mu_{sol}}{g\,\rho_{sol}}\,u_La^2\right)^{1/3}
       \left(\frac{a_h}{a}\right)^{2/3}, \qquad
       Re_L = \frac{u_L\rho_{sol}}{a\,\mu_{sol}}, \qquad Fr_L = \frac{u_L^2a}{g}

    .. math::

       \frac{a_h}{a} = C_h\,Re_L^{0.15}Fr_L^{0.1} \quad (Re_L < 5), \qquad
       \frac{a_h}{a} = 0.85\,C_h\,Re_L^{0.25}Fr_L^{0.1} \quad (Re_L \ge 5)

    limited to f_L >= f_L,min. The Re_L branch and the limit are chosen from the current
    values of the arguments, as when the holdup is computed once from the liquid feed; the
    returned expression does not switch branch if they change.

    Parameters
    ----------
    u_L : pyomo expression
        Liquid superficial velocity, m s^-1.
    mu_L : pyomo expression
        Liquid dynamic viscosity, Pa s.
    rho_L : pyomo expression
        Liquid mass density, kg m^-3.
    a : pyomo expression
        Packing specific area, m^2 m^-3.
    C_h : pyomo expression
        Packing hydraulic area constant, dimensionless.
    f_L_min : pyomo expression
        Lower limit of the holdup fraction, dimensionless.

    Returns
    -------
    pyomo expression
        Holdup fraction f_L, dimensionless.
    """
    u = _si(u_L, _M / _S)
    mu = _si(mu_L, _U.Pa * _S)
    rho = _si(rho_L, _KG / _M**3)
    a_ = _si(a, _M**-1)
    re = u * rho / (a_ * mu)
    fr = u**2 * a_ / G_ACC
    if value(re) < 5:
        ah_a = C_h * re**0.15 * fr**0.1
    else:
        ah_a = C_h * 0.85 * re**0.25 * fr**0.1
    f_L = (12 / G_ACC * mu / rho * u * a_**2) ** (1 / 3) * ah_a ** (2 / 3)
    if value(f_L) < value(f_L_min):
        return f_L_min
    return f_L
