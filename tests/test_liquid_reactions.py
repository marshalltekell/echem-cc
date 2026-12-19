"""Tests for the liquid reaction package against verdox_pilot reference §3, §11 and §12.1."""

import math

import pytest
from idaes.core import FlowsheetBlock
from idaes.core.solvers import get_solver
from idaes.core.util.constants import Constants
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, TerminationCondition, value
from pyomo.util.check_units import assert_units_consistent

from echem_cc.properties.liquid import DensMolWater, liquid_config
from echem_cc.properties.liquid_reactions import RATE_REACTIONS, liquid_reaction_config

MW_W = 0.018015268
R = value(Constants.gas_constant)
F = value(Constants.faraday_constant)
TEMPS = (298.15, 303.15)
TRACE = ("R13", "R14")
TRACE_ABS = 1e-12
"""Absolute rate tolerance (mol m^-3 s^-1) for the radical adducts, which exist only as a redox
couple for oxidation; their concentrations (to about 1e-13 mol m^-3) are below the solver
tolerance in relative terms."""


def _model(T: float = 298.15, equilibrium: tuple[str, ...] = ()) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(equilibrium=equilibrium))
    m.fs.rxn = GenericReactionParameterBlock(
        property_package=m.fs.liq, **liquid_reaction_config(equilibrium=equilibrium)
    )
    m.fs.sb = m.fs.liq.build_state_block([0], defined_state=True)
    m.fs.rb = m.fs.rxn.build_reaction_block([0], state_block=m.fs.sb, has_equilibrium=False)
    s = m.fs.sb[0]
    s.temperature.fix(T)
    s.pressure.fix(101325)
    for j in s.flow_mol_comp:
        s.flow_mol_comp[j].fix(1e-3)
    s.flow_mol_comp["H2O"].fix(55.0)
    s.log_k_eq  # noqa: B018
    m.fs.rb[0].reaction_rate  # noqa: B018
    return m


def _solve(m: ConcreteModel) -> None:
    m.fs.sb.initialize()
    res = get_solver().solve(m)
    assert res.solver.termination_condition == TerminationCondition.optimal


def _k_eq(m: ConcreteModel, r: str) -> float:
    rb = m.fs.rb[0]
    form = m.fs.rxn.config.rate_reactions[r].rate_form
    return value(form.k_eq(rb, getattr(m.fs.rxn, "reaction_" + r), r, rb.state_ref.temperature))


def _c_h2o(m: ConcreteModel) -> float:
    s = m.fs.sb[0]
    return value(DensMolWater.return_expression(s, s.params.H2O, s.temperature))


@pytest.fixture
def model():
    return _model()


def test_dof_and_units(model):
    assert degrees_of_freedom(model) == 0
    assert_units_consistent(model)
    assert set(model.fs.rb[0].reaction_rate) == set(RATE_REACTIONS)


@pytest.mark.parametrize("T", TEMPS)
def test_r1_equilibrium_option(T):
    # Reference §11.2: with R1 inherent, ln K1 = F(E1 - E2)/RT is the liquid log_k_eq["R1"],
    # and R2, R3 take it from there: K2 = K1 Ka6, K3 = K1 Ka5 Ka6
    m = _model(T, equilibrium=("R1",))
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)
    assert "R1" in m.fs.liq.inherent_reaction_idx
    assert "R1" not in m.fs.rxn.rate_reaction_idx
    assert set(m.fs.rb[0].reaction_rate) == set(RATE_REACTIONS) - {"R1"}
    _solve(m)
    s = m.fs.sb[0]
    ln_k = {r: value(s.log_k_eq[r]) for r in ("R1", "R5", "R6")}
    assert ln_k["R1"] == pytest.approx(F * 0.05 / (R * T), rel=1e-10)
    assert math.log(_k_eq(m, "R2")) == pytest.approx(ln_k["R1"] + ln_k["R6"], rel=1e-10)
    assert math.log(_k_eq(m, "R3")) == pytest.approx(
        ln_k["R1"] + ln_k["R5"] + ln_k["R6"], rel=1e-10
    )


@pytest.mark.parametrize("T", TEMPS)
def test_rate_constants(T):
    # Reference §11.1, §12.1: Arrhenius about 25 C; k7f = k7f_app / C_H2O; R1-R3, R11-R14 constant
    m = _model(T)
    k = {r: value(m.fs.rb[0].k_rxn[r]) for r in RATE_REACTIONS}
    arr = {Ea: math.exp(-Ea / R * (1 / T - 1 / 298.15)) for Ea in (80900, 64100)}
    c_w = {298.15: 55345, 303.15: 55267}[T]
    assert k["R7"] == pytest.approx(0.0394 * arr[80900] / c_w, rel=1e-4)
    assert k["R8"] == pytest.approx(11.4 * arr[64100], rel=1e-12)
    expected = {"R1": 1e2, "R2": 1e-1, "R3": 2e-2, "R11": 10, "R12": 1e-2, "R13": 1, "R14": 1e-5}
    for r, kf in expected.items():
        assert k[r] == pytest.approx(kf, rel=1e-12)


@pytest.mark.parametrize("T, pKa7, pKw", [(298.15, 6.351, 13.995), (303.15, 6.327, 13.833)])
def test_equilibrium_constants(T, pKa7, pKw):
    # Reference §11.1, §11.2, §12.1: K1 = exp[F(E1 - E2)/RT], K2 = K1 Ka6, K3 = K1 Ka5 Ka6,
    # K7 = Ka7 / C_H2O, K8 = Ka7 / K10 with K10 = Kw rho^2
    m = _model(T)
    _solve(m)
    K = {r: _k_eq(m, r) for r in RATE_REACTIONS}
    c_w = _c_h2o(m)
    assert K["R1"] == pytest.approx(math.exp(F * 0.05 / (R * T)), rel=1e-10)
    assert K["R2"] / K["R1"] == pytest.approx(10**-10.54 * 1e3, rel=1e-8)
    assert K["R3"] / K["R1"] == pytest.approx(10**-7.24 * 10**-10.54 * 1e6, rel=1e-8)
    ka7 = K["R7"] * c_w
    assert -math.log10(ka7 / 1e3) == pytest.approx(pKa7, abs=1e-3)
    kw = ka7 / K["R8"] / (c_w * MW_W) ** 2
    assert -math.log10(kw) == pytest.approx(pKw, abs=1e-3)
    for r, Kr in {"R11": 10, "R12": 1e-2, "R13": 1e-5, "R14": 1e-8}.items():
        assert K[r] == pytest.approx(Kr, rel=1e-12)


def _set_equilibrium(m: ConcreteModel, co2_factor: float = 1.0) -> None:
    """Fix flows to a composition at equilibrium in every inherent and rate reaction."""
    _solve(m)
    s = m.fs.sb[0]
    K = {r: _k_eq(m, r) for r in RATE_REACTIONS}
    ka = {r: math.exp(value(s.log_k_eq[r])) for r in ("R4", "R5", "R6", "R9", "R10")}
    c_w = _c_h2o(m)
    c = {"H2O": c_w, "H_+": 1e-6, "Q": 100.0, "Q_2-": 200.0, "CO2": 0.1}
    c["Q_-"] = math.sqrt(K["R1"] * c["Q"] * c["Q_2-"])
    c["QH_-"] = c["Q_2-"] * c["H_+"] / ka["R6"]
    c["QH2"] = c["QH_-"] * c["H_+"] / ka["R5"]
    c["QH"] = c["Q_-"] * c["H_+"] / ka["R4"]
    c["OH_-"] = ka["R10"] * c_w / c["H_+"]
    c["HCO3_-"] = K["R7"] * c["CO2"] * c_w / c["H_+"]
    c["CO3_2-"] = ka["R9"] * c["HCO3_-"] / c["H_+"]
    c["Q(CO2)_2-"] = K["R11"] * c["Q_2-"] * c["CO2"]
    c["Q(CO2)2_2-"] = K["R12"] * c["Q(CO2)_2-"] * c["CO2"]
    c["Q(CO2)_-"] = K["R13"] * c["Q_-"] * c["CO2"]
    c["Q(CO2)2_-"] = K["R14"] * c["Q(CO2)_-"] * c["CO2"]
    c.update({"O2": 0.2, "Na_+": 500.0, "X": 1e-3})
    c["CO2"] *= co2_factor
    for j, cj in c.items():
        s.flow_mol_comp[j].fix(cj / c_w)
    _solve(m)


def _terms(m: ConcreteModel, r: str) -> tuple[float, float]:
    """Return (r_j, k_f times the forward concentration product)."""
    s = m.fs.sb[0]
    rb = m.fs.rb[0]
    fwd = 1.0
    for j, nu in RATE_REACTIONS[r].items():
        if nu < 0:
            fwd *= value(s.conc_mol_phase_comp_true["Liq", j]) ** -nu
    return value(rb.reaction_rate[r]), value(rb.k_rxn[r]) * fwd


@pytest.mark.parametrize("T", TEMPS)
def test_zero_rate_at_equilibrium(T):
    # Reference §3: each rate is zero at equilibrium
    m = _model(T)
    _set_equilibrium(m)
    for r in RATE_REACTIONS:
        rate, fwd = _terms(m, r)
        assert abs(rate) <= (TRACE_ABS if r in TRACE else 1e-6 * fwd), r


def test_rate_sign():
    # Excess CO2 drives hydration and capture forward; comproportionation is unaffected
    m = _model()
    _set_equilibrium(m, co2_factor=1.1)
    for r in ("R7", "R8", "R11", "R12", "R13", "R14"):
        rate, fwd = _terms(m, r)
        tol = TRACE_ABS if r in TRACE else 0
        assert rate > 0 and rate == pytest.approx(fwd * (1 - 1 / 1.1), rel=1e-4, abs=tol), r
    for r in ("R1", "R2", "R3"):
        rate, fwd = _terms(m, r)
        assert abs(rate) <= 1e-6 * fwd, r
