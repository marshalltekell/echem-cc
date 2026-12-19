r"""Gas-liquid interphase heat transfer in packed columns.

Volumetric gas-film heat-transfer coefficient from the gas-film mass-transfer coefficient by
the Chilton-Colburn analogy, j_H = j_D (Bird, Stewart and Lightfoot 2002, Eqs. 22.3-23 to
22.3-25; Saimpert et al. 2013, Eq. 38), on a molar basis:

.. math::

   h\,a_e = k_ya_e\,c_{p,G}\left(\frac{\lambda_G}{c_G\,c_{p,G}\,D_G}\right)^{2/3}

Saimpert Eq. 38 as printed mixes a mass-basis k_G with a molar heat capacity divided by the
liquid molar mass; the form above uses k_y a_e of Song (2018)
(:func:`echem_cc.mass_transfer.packing.gas_film_coefficient_area`) with D_G = D_CO2,g.
"""

from typing import Any

from pyomo.environ import units as pyunits


def heat_transfer_coefficient_area(
    k_ya_e: Any, cp_mol_G: Any, dens_mol_G: Any, therm_cond_G: Any, D_G: Any
) -> Any:
    r"""Volumetric gas-film heat-transfer coefficient, h times a_e (Chilton-Colburn).

    Bird et al. (2002), Eqs. 22.3-23 to 22.3-25, with ρ Ĉ_p = c_G c_p,G and k_x = k_y;
    Saimpert et al. (2013), Eq. 38:

    .. math::

       h\,a_e = k_ya_e\,c_{p,G}\left(\frac{\lambda_G}{c_G\,c_{p,G}\,D_G}\right)^{2/3}

    Parameters
    ----------
    k_ya_e : pyomo expression
        Gas-film volumetric mass-transfer coefficient, mole-fraction basis, mol m^-3 s^-1.
    cp_mol_G : pyomo expression
        Gas molar heat capacity, c_p,G, J mol^-1 K^-1.
    dens_mol_G : pyomo expression
        Gas molar density, c_G, mol m^-3.
    therm_cond_G : pyomo expression
        Gas thermal conductivity, λ_G, W m^-1 K^-1.
    D_G : pyomo expression
        Gas diffusivity, D_G (D_CO2,g), m^2 s^-1.

    Returns
    -------
    pyomo expression
        h a_e, W m^-3 K^-1.
    """
    lewis = pyunits.convert(
        therm_cond_G / (dens_mol_G * cp_mol_G * D_G), to_units=pyunits.dimensionless
    )
    k_cp = pyunits.convert(k_ya_e * cp_mol_G, to_units=pyunits.W / pyunits.m**3 / pyunits.K)
    return k_cp * lewis ** (2 / 3)
