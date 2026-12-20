r"""Geometry and fiber-film mass transfer of a compressed carbon felt electrode.

Thickness, internal area, flow cross-section and superficial velocity of the compressed
felt, and the thickness of the diffusion film on its fibers from a Sherwood correlation
(ELMO Model Dashboard 3.02, which gives no source; as in verdox_stack
``physics/felt.py`` and ``physics/mass_transfer.py``). Felt parameters are read from a CSV
(``data/felt_parameters.csv`` by default) by :func:`felt_parameters`.

With ε the compression (elec_comp), z the uncompressed thickness and w the electrode width:

.. math::

   b = z(1 - \epsilon), \qquad a_v = \frac{a_\mathrm{elec}}{1 - \epsilon}, \qquad
   A_\mathrm{CS} = b\,w, \qquad v = \frac{\dot V_\mathrm{cell}}{A_\mathrm{CS}}

.. math::

   Re = \frac{\rho\,v\,d_\mathrm{fiber}}{\mu}, \qquad Sc = \frac{\mu}{\rho\,D_\mathrm{Q}},
   \qquad Sh = 1.17\,Re^{0.585}Sc^{1/3}, \qquad \delta = \frac{d_\mathrm{fiber}}{Sh}

The film thickness is the same for every species. The electrolyte conductivity in the felt
is κ = 1/ρ_lyte, with ρ_lyte an effective resistivity that includes the porosity.

Every function accepts Pyomo quantities with units (a Var, Param, expression or
``value * units``), converted to SI, or plain floats, taken as SI values. With any Pyomo
argument the result is a Pyomo expression with its SI units; with floats only it is a
float in SI units.
"""

from numbers import Number
from os import PathLike
from pathlib import Path
from typing import Any

from pyomo.environ import units as pyunits
from pyomo.environ import value

from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "felt_parameters.csv"
"""Path: default felt parameter CSV."""

SH_COEFF = 1.17
"""float: coefficient of the Sherwood correlation (ELMO 3.02)."""

SH_RE_EXP = 0.585
"""float: Reynolds exponent of the Sherwood correlation (ELMO 3.02)."""

_U = pyunits
_M = _U.m
_S = _U.s
_KG = _U.kg


def _is_float(x: Any) -> bool:
    """Return True if x is a plain number, taken as an SI value."""
    return isinstance(x, Number)


def _si(x: Any, u: Any) -> Any:
    """Return the dimensionless SI value of x: x itself if a number, else x converted to u."""
    if _is_float(x):
        return x
    return _U.convert(x, to_units=u) / u


def _units(result: Any, u: Any, *args: Any) -> Any:
    """Attach units u to result unless every argument is a plain number."""
    if all(_is_float(a) for a in args):
        return result
    return result * u


def _check_compression(elec_comp: Any) -> None:
    """Raise ValueError if the current value of the compression is outside [0, 1)."""
    eps = value(elec_comp, exception=False)
    if eps is not None and not 0 <= eps < 1:
        raise ValueError(f"elec_comp = {eps:g}: must be in [0, 1)")


def felt_parameters(path: str | PathLike | None = None) -> dict[str, Any]:
    """Read the felt parameters as Pyomo quantities.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to pyomo expression
        ``z`` (m), ``a_elec`` (m^2 m^-3), ``D_fiber`` (m) and ``rho_lyte`` (ohm m), each as
        ``value * units``.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    return {k: v * u for k, (v, u) in par.items()}


def felt_thickness(z: Any, elec_comp: Any) -> Any:
    r"""Thickness of the compressed felt (verdox_stack ``felt_thickness``).

    .. math:: b = z(1 - \epsilon)

    Parameters
    ----------
    z : pyomo expression or float
        Uncompressed felt thickness, m.
    elec_comp : pyomo expression or float
        Compression ε, dimensionless, in [0, 1).

    Returns
    -------
    pyomo expression or float
        Thickness b, m.

    Raises
    ------
    ValueError
        If the value of elec_comp is outside [0, 1).
    """
    _check_compression(elec_comp)
    b = _si(z, _M) * (1 - _si(elec_comp, _U.dimensionless))
    return _units(b, _M, z, elec_comp)


def area_per_volume(a_elec: Any, elec_comp: Any) -> Any:
    r"""Internal area per volume of compressed felt (verdox_stack ``area_per_volume``).

    .. math:: a_v = \frac{a_\mathrm{elec}}{1 - \epsilon}

    Parameters
    ----------
    a_elec : pyomo expression or float
        Active area per uncompressed felt volume, m^2 m^-3.
    elec_comp : pyomo expression or float
        Compression ε, dimensionless, in [0, 1).

    Returns
    -------
    pyomo expression or float
        Area per volume a_v, m^-1.

    Raises
    ------
    ValueError
        If the value of elec_comp is outside [0, 1).
    """
    _check_compression(elec_comp)
    a_v = _si(a_elec, _M**-1) / (1 - _si(elec_comp, _U.dimensionless))
    return _units(a_v, _M**-1, a_elec, elec_comp)


def cross_section(z: Any, elec_comp: Any, elec_w: Any) -> Any:
    r"""Flow cross-section of one compressed felt (verdox_stack ``superficial_velocity``).

    .. math:: A_\mathrm{CS} = b\,w = z(1 - \epsilon)\,w

    Parameters
    ----------
    z : pyomo expression or float
        Uncompressed felt thickness, m.
    elec_comp : pyomo expression or float
        Compression ε, dimensionless, in [0, 1).
    elec_w : pyomo expression or float
        Electrode width perpendicular to the flow, m.

    Returns
    -------
    pyomo expression or float
        Cross-section A_CS, m^2.

    Raises
    ------
    ValueError
        If the value of elec_comp is outside [0, 1).
    """
    b = felt_thickness(z, elec_comp)
    return _units(_si(b, _M) * _si(elec_w, _M), _M**2, z, elec_comp, elec_w)


def superficial_velocity(flow_vol: Any, A_CS: Any) -> Any:
    r"""Superficial velocity through one felt (verdox_stack ``superficial_velocity``).

    .. math:: v = \frac{\dot V_\mathrm{cell}}{A_\mathrm{CS}}

    verdox_stack writes the per-cell flow as V_DOT (1 + RR)/N_ST; here it is an argument.

    Parameters
    ----------
    flow_vol : pyomo expression or float
        Volumetric flow through one cell, m^3 s^-1.
    A_CS : pyomo expression or float
        Flow cross-section of the felt, m^2.

    Returns
    -------
    pyomo expression or float
        Velocity v, m s^-1.
    """
    v = _si(flow_vol, _M**3 / _S) / _si(A_CS, _M**2)
    return _units(v, _M / _S, flow_vol, A_CS)


def reynolds(v: Any, D_fiber: Any, rho: Any, mu: Any) -> Any:
    r"""Reynolds number of the flow around a fiber (verdox_stack ``reynolds``; ELMO 3.02).

    .. math:: Re = \frac{\rho\,v\,d_\mathrm{fiber}}{\mu}

    Parameters
    ----------
    v : pyomo expression or float
        Superficial velocity, m s^-1.
    D_fiber : pyomo expression or float
        Fiber diameter, m.
    rho : pyomo expression or float
        Liquid mass density, kg m^-3.
    mu : pyomo expression or float
        Liquid dynamic viscosity, Pa s.

    Returns
    -------
    pyomo expression or float
        Re, dimensionless.
    """
    return _si(D_fiber, _M) * _si(v, _M / _S) * _si(rho, _KG / _M**3) / _si(mu, _U.Pa * _S)


def schmidt(mu: Any, rho: Any, D: Any) -> Any:
    r"""Schmidt number (verdox_stack ``schmidt``; ELMO 3.02), with D that of Q.

    .. math:: Sc = \frac{\mu}{\rho\,D_\mathrm{Q}}

    Parameters
    ----------
    mu : pyomo expression or float
        Liquid dynamic viscosity, Pa s.
    rho : pyomo expression or float
        Liquid mass density, kg m^-3.
    D : pyomo expression or float
        Diffusivity of Q, m^2 s^-1.

    Returns
    -------
    pyomo expression or float
        Sc, dimensionless.
    """
    return _si(mu, _U.Pa * _S) / _si(rho, _KG / _M**3) / _si(D, _M**2 / _S)


def sherwood(Re: Any, Sc: Any) -> Any:
    r"""Sherwood number of a fiber (verdox_stack ``sherwood``; ELMO 3.02).

    .. math:: Sh = 1.17\,Re^{0.585}Sc^{1/3}

    Parameters
    ----------
    Re : pyomo expression or float
        Reynolds number, dimensionless.
    Sc : pyomo expression or float
        Schmidt number, dimensionless.

    Returns
    -------
    pyomo expression or float
        Sh, dimensionless.
    """
    return SH_COEFF * Re**SH_RE_EXP * Sc ** (1 / 3)


def film_thickness(D_fiber: Any, Sh: Any) -> Any:
    r"""Thickness of the diffusion film on the fibers (verdox_stack ``film_thickness``).

    .. math:: \delta = \frac{d_\mathrm{fiber}}{Sh}

    Parameters
    ----------
    D_fiber : pyomo expression or float
        Fiber diameter, m.
    Sh : pyomo expression or float
        Sherwood number, dimensionless.

    Returns
    -------
    pyomo expression or float
        Film thickness δ, m.
    """
    return _units(_si(D_fiber, _M) / Sh, _M, D_fiber, Sh)


def conductivity(rho_lyte: Any) -> Any:
    r"""Effective electrolyte conductivity in the felt (verdox_stack ``kappa = 1/rho_lyte``).

    .. math:: \kappa = \frac{1}{\rho_\mathrm{lyte}}

    Parameters
    ----------
    rho_lyte : pyomo expression or float
        Effective electrolyte resistivity in the felt, porosity included, ohm m.

    Returns
    -------
    pyomo expression or float
        Conductivity κ, S m^-1.
    """
    return _units(1 / _si(rho_lyte, _U.ohm * _M), _U.S / _M, rho_lyte)
