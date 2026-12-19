"""Tests for the interphase heat-transfer coefficient (Bird et al. 2002, Eqs. 22.3-23 to
22.3-25; Saimpert et al. 2013, Eq. 38)."""

import pytest
from pyomo.environ import units as pyunits
from pyomo.environ import value
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from echem_cc.mass_transfer.heat_transfer import heat_transfer_coefficient_area

U = pyunits

# Absorber conditions: air at 298.15 K and 101325 Pa
K_YA = 93.5  # mol m-3 s-1, k_ya_e at u_G = 0.3 m s-1 (test_mass_transfer REF)
CP = 29.1  # J mol-1 K-1
C_G = 101325 / (8.314462618 * 298.15)  # mol m-3
LAM = 0.0262  # W m-1 K-1
D_G = 1.652e-5  # m2 s-1, D_CO2_g
# Hand calculation: lambda / (c cp D) = 1.33337; h a_e = 93.5 * 29.1 * 1.33337^(2/3)
HA = 3296.135  # W m-3 K-1


def _ha(lam=LAM * U.W / U.m / U.K, D=D_G * U.m**2 / U.s):
    return heat_transfer_coefficient_area(
        K_YA * U.mol / U.m**3 / U.s, CP * U.J / U.mol / U.K, C_G * U.mol / U.m**3, lam, D
    )


def test_hand_calculation():
    assert value(_ha()) == pytest.approx(HA, rel=1e-5)


def test_units():
    ha = _ha(lam=LAM * 1e3 * U.mW / U.m / U.K, D=D_G * 1e4 * U.cm**2 / U.s)
    assert_units_equivalent(ha, U.W / U.m**3 / U.K)
    assert_units_consistent(ha)
    assert value(ha) == pytest.approx(HA, rel=1e-5)
