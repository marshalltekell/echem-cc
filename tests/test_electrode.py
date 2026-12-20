"""Tests for the electrode couples and formal potentials (echem_cc.properties.electrode)."""

import math

import pytest
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, Var, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_equivalent

from echem_cc.properties import electrode
from echem_cc.properties.electrode import COUPLES, formal_potentials
from echem_cc.properties.liquid import SPECIES, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config

U = pyunits
R = 8.314462618  # J mol-1 K-1 (CODATA 2018)
F = 96485.33212  # C mol-1 (CODATA 2018)

# Default liquid and reaction CSVs
E1, E2 = -0.510, -0.560  # V
K11, K12, K13, K14 = 1e1, 1e-2, 1e-5, 1e-8  # m3 mol-1
PKA4, PKA6 = 5.0, 10.54


def _packages(equilibrium: tuple[str, ...] = ()) -> ConcreteModel:
    """Build the liquid property and reaction packages."""
    m = ConcreteModel()
    m.liq = GenericParameterBlock(**liquid_config(equilibrium=equilibrium))
    m.rxn = GenericReactionParameterBlock(
        property_package=m.liq, **liquid_reaction_config(equilibrium=equilibrium)
    )
    return m


def test_parameters_csv():
    """The default CSV gives k_e (m s^-1) and alpha (dimensionless)."""
    p = electrode.electrode_parameters()
    assert set(p) == {"k_e", "alpha"}
    assert_units_equivalent(p["k_e"], U.m / U.s)
    assert_units_equivalent(p["alpha"], U.dimensionless)
    assert value(p["k_e"]) == pytest.approx(1e-3, rel=1e-15)
    assert value(p["alpha"]) == pytest.approx(0.5, rel=1e-15)


def test_couples_are_one_electron_steps():
    """Each couple names liquid components whose charges differ by one (z_Q = 0)."""
    assert list(COUPLES) == [1, 2, 16, 17, 19]
    for ox, red in COUPLES.values():
        assert SPECIES[ox][1] - SPECIES[red][1] == 1


@pytest.mark.parametrize("equilibrium", [(), ("R1", "R13", "R14")])
@pytest.mark.parametrize("T", [298.15, 313.15])
def test_formal_potentials(equilibrium, T):
    """E° are in V and satisfy the cycles with K11--K14 and Ka4/Ka6 (inputs above)."""
    m = _packages(equilibrium)
    E = formal_potentials(m.liq, m.rxn, T)
    assert list(E) == list(COUPLES)
    for e in E.values():
        assert_units_equivalent(e, U.V)
    rt_f = R * T / F
    assert value(E[1]) == pytest.approx(E1, abs=1e-15)
    assert value(E[2]) == pytest.approx(E2, abs=1e-15)
    assert value(E[16] - E[2]) == pytest.approx(rt_f * math.log(K11 / K13), rel=1e-12)
    assert value(E[17] - E[2]) == pytest.approx(rt_f * math.log(K11 * K12 / (K13 * K14)), rel=1e-12)
    assert value(E[19] - E[2]) == pytest.approx(rt_f * math.log(10 ** (PKA6 - PKA4)), rel=1e-12)


def test_formal_potentials_pyomo_temperature():
    """A Pyomo temperature Var gives the same E° as the float in K."""
    m = _packages()
    m.T = Var(initialize=298.15, units=U.K)
    E_var = formal_potentials(m.liq, m.rxn, m.T)
    E_float = formal_potentials(m.liq, m.rxn, 298.15)
    for i in COUPLES:
        assert value(E_var[i]) == pytest.approx(value(E_float[i]), rel=1e-14)


def test_formal_potential_van_t_hoff():
    """With Δ_r H_13 set, E°_16 - E°_2 follows ln K_13(T) by van 't Hoff."""
    m = _packages()
    dH13 = -2e4  # J mol-1
    m.rxn.reaction_R13.k_eq_dH.fix(dH13)
    T, T_ref = 313.15, 298.15
    E = formal_potentials(m.liq, m.rxn, T)
    ln_k13 = math.log(K13) - dH13 / R * (1 / T - 1 / T_ref)
    assert value(E[16] - E[2]) == pytest.approx(R * T / F * (math.log(K11) - ln_k13), rel=1e-12)
