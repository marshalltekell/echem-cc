"""Tests for the vapor property package against verdox_pilot reference §12.1 values."""

import pytest
from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import GenericParameterBlock
from pyomo.environ import ConcreteModel, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from echem_cc.properties.parameters import parse_units
from echem_cc.properties.vapor import vapor_config


@pytest.fixture
def model():
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.vap = GenericParameterBlock(**vapor_config())
    m.fs.sb = m.fs.vap.build_state_block([0], defined_state=True)
    s = m.fs.sb[0]
    s.flow_mol.fix(0.03)
    s.temperature.fix(298.15)
    s.pressure.fix(101325)
    for j, y in {"N2": 0.75, "O2": 0.2, "CO2": 0.01, "H2O": 0.04}.items():
        s.mole_frac_comp[j].fix(y)
    return m


@pytest.fixture
def state(model):
    return model.fs.sb[0]


def test_parse_units():
    assert_units_equivalent(parse_units("J mol-1 K-1"), pyunits.J / pyunits.mol / pyunits.K)
    assert parse_units("-") is pyunits.dimensionless


def test_dof_and_units(state):
    assert degrees_of_freedom(state) == 0
    assert_units_consistent(state)


def test_viscosity(state):
    # Reference §12.1: mu_g = 1.847e-5 Pa s at 25 C
    assert value(state.visc_d_phase["Vap"]) == pytest.approx(1.847e-5, rel=1e-3)


def test_diffusivity(state):
    # Reference §12.1: D_CO2_g = 1.652e-5, D_O2_g = 2.080e-5 m2 s-1 at 25 C and 1 atm
    assert value(state.diffus_phase_comp["Vap", "CO2"]) == pytest.approx(1.652e-5, rel=1e-3)
    assert value(state.diffus_phase_comp["Vap", "O2"]) == pytest.approx(2.080e-5, rel=1e-3)
    state.pressure.fix(30000)
    assert value(state.diffus_phase_comp["Vap", "CO2"]) == pytest.approx(
        1.652e-5 * 101325 / 30000, rel=1e-3
    )


def test_density(state):
    assert value(state.dens_mol_phase["Vap"]) == pytest.approx(101325 / (8.314462618 * 298.15))


@pytest.mark.parametrize(
    "T, lam",
    [(200.0, 18.5e-3), (300.0, 26.4e-3), (400.0, 33.5e-3), (500.0, 39.9e-3)],
)
def test_thermal_conductivity(state, T, lam):
    # CRC 97th ed. p. 6-252: air at 100 kPa, W m-1 K-1
    state.temperature.value = T
    assert value(state.therm_cond_phase["Vap"]) == pytest.approx(lam, rel=1e-2)


def test_thermal_conductivity_units(state):
    assert_units_equivalent(state.therm_cond_phase["Vap"], pyunits.W / pyunits.m / pyunits.K)
    assert_units_consistent(state)
