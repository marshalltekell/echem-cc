"""Tests for the liquid property package against verdox_pilot reference §4 and §12.1 values."""

import math

import pytest
from idaes.core import ControlVolume0DBlock, FlowsheetBlock, MaterialBalanceType
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import GenericParameterBlock
from pyomo.environ import ConcreteModel, TerminationCondition, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_consistent

from echem_cc.properties.liquid import (
    DEFAULT_PARAMETERS,
    DensMolWater,
    charges,
    conc_supporting_electrolyte,
    cp_mass_water,
    liquid_config,
    scale_log_concentrations,
)
from echem_cc.properties.parameters import read_parameters

MW_W = 0.018015268
PROPS = (
    "dens_mol_phase",
    "visc_d_phase",
    "surf_tens_phase",
    "diffus_phase_comp",
    "cp_mol_phase",
    "enth_mol_phase",
)


def _state(T: float = 298.15) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config())
    m.fs.sb = m.fs.liq.build_state_block([0], defined_state=True)
    s = m.fs.sb[0]
    s.temperature.fix(T)
    s.pressure.fix(101325)
    for j in s.flow_mol_comp:
        s.flow_mol_comp[j].fix(1e-8)
    s.flow_mol_comp["H2O"].fix(55.0)
    return m


@pytest.fixture
def model():
    return _state()


@pytest.fixture
def state(model):
    return model.fs.sb[0]


def test_dof_and_units(state):
    for p in (*PROPS, "pressure_sat_comp", "henry", "act_phase_comp_true", "log_k_eq"):
        getattr(state, p)
    assert degrees_of_freedom(state) == 0
    assert_units_consistent(state)


def test_charges():
    par = read_parameters(DEFAULT_PARAMETERS)
    z = charges(par)
    assert z["Q"] == 0 and z["Q_2-"] == -2 and z["X"] == -2 and z["Na_+"] == 1
    par["z_Q"] = (-2, pyunits.dimensionless)
    z = charges(par)
    assert z["Q"] == -2 and z["Q(CO2)_-"] == -3 and z["HCO3_-"] == -1


def test_supporting_electrolyte():
    assert value(conc_supporting_electrolyte()) == 0


def test_water_concentration(state):
    # Reference §12.1: C_H2O = 55,345 mol m-3 at 25 C (rho_sol = 997.05 kg m-3)
    c = value(DensMolWater.return_expression(state, state.params.H2O, state.temperature))
    assert c == pytest.approx(997.047 / MW_W, rel=1e-5)
    assert c == pytest.approx(55345, rel=1e-4)


def test_transport_25C(state):
    # Reference §12: mu_sol = 8.90e-4 Pa s, sigma = 0.07206 N m-1, D_i = D_i,25 at 25 C
    assert value(state.visc_d_phase["Liq"]) == pytest.approx(8.90e-4, rel=1e-3)
    assert value(state.surf_tens_phase["Liq"]) == pytest.approx(0.07206, rel=1e-3)
    assert value(state.diffus_phase_comp["Liq", "CO2"]) == pytest.approx(1.91e-9, rel=1e-6)


def test_transport_30C():
    # Reference §12.1: 25 -> 30 C, mu_sol 7.97e-4 Pa s, sigma 0.0713 N m-1, D_i +13.5 %
    m = _state(303.15)
    s = m.fs.sb[0]
    assert value(s.visc_d_phase["Liq"]) == pytest.approx(7.97e-4, rel=2e-3)
    assert value(s.surf_tens_phase["Liq"]) == pytest.approx(0.0713, rel=2e-3)
    assert value(s.diffus_phase_comp["Liq", "CO2"]) == pytest.approx(2.17e-9, rel=3e-3)


def test_vapor_pressure(state):
    # Reference §4.1: p_sat = 0.0318 bar at 25 C
    assert value(state.pressure_sat_comp["H2O"]) == pytest.approx(3180, rel=2e-3)
    assert value(state.pressure_sat_comp["Q"]) == 0


def test_henry(state):
    # Reference §12: H_CO2 = 1629 bar, H_O2 = 44,200 bar (mole fraction) at 25 C; Kpc = H M_w / rho
    to_kpc = 1e5 * MW_W / 997.047
    assert value(state.henry["Liq", "CO2"]) == pytest.approx(1629 * to_kpc, rel=1e-5)
    assert value(state.henry["Liq", "O2"]) == pytest.approx(44200 * to_kpc, rel=1e-3)


def test_water_activity(state):
    # Reference §3.1.5, SIT = 0: ln a_w = -sum(m_k) / 55.5084
    state.flow_mol_comp["Na_+"].fix(0.5)
    state.flow_mol_comp["Q_2-"].fix(0.25)
    get_solver().solve(state)
    conc = state.conc_mol_phase_comp_true
    m_sum = sum(value(conc["Liq", k]) for k in state.params.component_list if k != "H2O")
    expected = math.exp(-m_sum / 997.047 / 55.5084)
    assert value(state.act_phase_comp_true["Liq", "H2O"]) == pytest.approx(expected, rel=1e-5)


# CRC Table 6-1 (IAPWS-95), liquid at 1 bar: t (C), cp (kJ kg-1 K-1), H (kJ kg-1)
CRC_6_1 = (
    (0.01, 4.2194, 0.10186),
    (10, 4.1952, 42.118),
    (20, 4.1841, 84.006),
    (25, 4.1813, 104.92),
    (30, 4.1798, 125.82),
    (40, 4.1794, 167.62),
    (50, 4.1813, 209.42),
    (60, 4.1850, 251.25),
    (70, 4.1901, 293.12),
    (80, 4.1968, 335.05),
    (90, 4.2052, 377.06),
    (99.606, 4.2152, 417.50),
)


def _solution_state(T: float) -> ConcreteModel:
    m = _state(T)
    s = m.fs.sb[0]
    for j, f in {"Na_+": 1.0, "HCO3_-": 0.5, "CO3_2-": 0.25, "Q_2-": 0.25, "QH2": 0.1}.items():
        s.flow_mol_comp[j].fix(f)
    return m


def test_cp_water_crc():
    # CRC Table 6-1: cp of water within 0.03 %; h(T) - h(25 C) within 20 J kg-1
    m = _state()
    s = m.fs.sb[0]
    for t, cp, H in CRC_6_1:
        s.temperature.fix(t + 273.15)
        cp_w = value(cp_mass_water(s.params.H2O, s.temperature))
        assert cp_w == pytest.approx(cp * 1e3, rel=3e-4)
        h = value(s.enth_mol_phase_comp["Liq", "H2O"]) / MW_W
        assert h == pytest.approx((H - 104.92) * 1e3, abs=20)


@pytest.mark.parametrize("T", [278.15, 298.15, 323.15, 353.15])
def test_cp_water_like(T):
    # Water-like solution: cp_mass of the solution equals cp_w at any composition
    m = _solution_state(T)
    s = m.fs.sb[0]
    cp_w = value(cp_mass_water(s.params.H2O, s.temperature))
    assert value(s.cp_mass_phase["Liq"]) == pytest.approx(cp_w, rel=1e-12)
    for j in ("H2O", "Q_2-", "Na_+"):
        mw = value(s.params.get_component(j).mw)
        assert value(s.cp_mol_phase_comp["Liq", j]) == pytest.approx(mw * cp_w, rel=1e-12)


def test_enthalpy_reference():
    # h_j = 0 at T_ref for every component
    s = _solution_state(298.15).fs.sb[0]
    assert value(s.enth_mol_phase["Liq"]) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("T", [278.15, 298.15, 323.15, 353.15])
def test_cp_is_d_enth_dT(T):
    # cp_mol = d(enth_mol)/dT at fixed composition and P = P_ref (central difference)
    m = _solution_state(T)
    s = m.fs.sb[0]
    cp = value(s.cp_mol_phase["Liq"])
    dT = 1e-3
    h = []
    for Ti in (T + dT, T - dT):
        s.temperature.fix(Ti)
        h.append(value(s.enth_mol_phase["Liq"]))
    assert (h[0] - h[1]) / (2 * dT) == pytest.approx(cp, rel=1e-7)
    assert_units_consistent(s)


def _equilibrium(T: float) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config())
    m.fs.cv = ControlVolume0DBlock(property_package=m.fs.liq, dynamic=False)
    m.fs.cv.add_state_blocks(has_phase_equilibrium=False)
    m.fs.cv.add_material_balances(balance_type=MaterialBalanceType.componentTotal)
    sin, sout = m.fs.cv.properties_in[0], m.fs.cv.properties_out[0]
    feed = {"H2O": 55345.0, "Na_+": 1000.0, "Q_2-": 250, "QH_-": 100, "HCO3_-": 300, "Q": 100}
    for j in m.fs.liq.component_list:
        sin.flow_mol_comp[j].fix(feed.get(j, 1e-3) * 1e-3)
    for s in (sin, sout):
        s.temperature.fix(T)
    sin.pressure.fix(101325)
    assert degrees_of_freedom(m) == 0
    m.fs.cv.initialize()
    scale_log_concentrations(sout)
    res = get_solver().solve(m)
    assert res.solver.termination_condition == TerminationCondition.optimal
    return m


@pytest.mark.parametrize("T, pKa9, pKw", [(298.15, 10.329, 13.995), (303.15, 10.288, 13.833)])
def test_inherent_equilibria(T, pKa9, pKw):
    # Reference §11, §12.1: Ka in mol m-3; R10 quotient = K10 / C_H2O, K10 = Kw rho^2
    m = _equilibrium(T)
    s = m.fs.cv.properties_out[0]
    c = {j: value(s.conc_mol_phase_comp_true["Liq", j]) for j in s.params.component_list}
    rho = c["H2O"] * MW_W
    assert -math.log10(c["CO3_2-"] * c["H_+"] / c["HCO3_-"] / 1e3) == pytest.approx(pKa9, abs=1e-3)
    assert -math.log10(c["QH_-"] * c["H_+"] / c["QH2"] / 1e3) == pytest.approx(7.24, abs=1e-6)
    assert -math.log10(c["Q_2-"] * c["H_+"] / c["QH_-"] / 1e3) == pytest.approx(10.54, abs=1e-6)
    assert -math.log10(c["Q_-"] * c["H_+"] / c["QH"] / 1e3) == pytest.approx(5.0, abs=1e-6)
    kw = c["H_+"] * c["OH_-"] / rho**2
    assert -math.log10(kw) == pytest.approx(pKw, abs=1e-3)
