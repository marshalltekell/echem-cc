"""Heats of reaction of the liquid property and reaction packages: consistency with K(T).

Each dh_rxn must equal -R d ln K°/d(1/T) = R T^2 d ln K°/dT, with K° the molality-basis
constant: the model's K without the concentration-scale factors of ρ_sol (C_H2O = ρ_sol / M_w,
K_10 = K_w ρ_sol^2). The derivative is a central finite difference in T.
"""

import math

import pytest
from idaes.core import FlowsheetBlock
from idaes.core.util.constants import Constants
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, value
from pyomo.util.check_units import assert_units_consistent

from echem_cc.properties.liquid import dens_mass_water, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config

R = value(Constants.gas_constant)
F = value(Constants.faraday_constant)
TEMPS = (278.15, 298.15, 323.15, 353.15)
DT = 1e-3
INHERENT = ("R4", "R5", "R6", "R9", "R10")
RATE = ("R1", "R2", "R3", "R7", "R8", "R11", "R12", "R13", "R14")
FAST = ("R1", "R13", "R14")

RHO_POWER = {"R10": 1, "R7": -1, "R8": -2}
"""Power of ρ_sol in the model's K relative to K° (K = K° ρ^p × constant): K_10 / C_H2O =
K_w ρ M_w, K_7 = K_a7 / C_H2O and K_8 = K_a7 / (K_w ρ^2)."""

DUMMY_DH = {
    "R4": 25e3,
    "R5": 30e3,
    "R6": 35e3,
    "R11": -60e3,
    "R12": -40e3,
    "R13": -50e3,
    "R14": -30e3,
}
"""Test values of the van 't Hoff Δ_r H (J mol^-1) whose CSV default is 0."""


def _model(T: float, equilibrium: tuple[str, ...] = ()) -> ConcreteModel:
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
    return m


def _set_dummy(m: ConcreteModel, equilibrium: tuple[str, ...]) -> None:
    for r, dh in DUMMY_DH.items():
        pkg = m.fs.liq if r in INHERENT or r in equilibrium else m.fs.rxn
        getattr(pkg, "reaction_" + r).k_eq_dH.fix(dh)


def _ln_k_inherent(m: ConcreteModel, r: str) -> float:
    s = m.fs.sb[0]
    carg = m.fs.liq.config.inherent_reactions[r]
    rblock = getattr(m.fs.liq, "reaction_" + r)
    con = carg.equilibrium_constant.return_log_expression(s, rblock, r, s.temperature)
    return value(con.args[1])


def _ln_k_rate(m: ConcreteModel, r: str) -> float:
    rb = m.fs.rb[0]
    form = m.fs.rxn.config.rate_reactions[r].rate_form
    rblock = getattr(m.fs.rxn, "reaction_" + r)
    return value(form.log_k_eq(rb, rblock, r, rb.state_ref.temperature))


def _ln_k_standard(m: ConcreteModel, r: str, inherent: bool) -> float:
    s = m.fs.sb[0]
    # R1--R3 and R8 read the inherent log_k_eq Vars; set them at the current T
    for ri in m.fs.liq.inherent_reaction_idx:
        s.log_k_eq[ri].set_value(_ln_k_inherent(m, ri))
    ln_k = _ln_k_inherent(m, r) if inherent else _ln_k_rate(m, r)
    ln_rho = math.log(value(dens_mass_water(s.params.H2O, s.temperature)))
    return ln_k - RHO_POWER.get(r, 0) * ln_rho


def _fd_dh(m: ConcreteModel, r: str, inherent: bool) -> float:
    s = m.fs.sb[0]
    T = value(s.temperature)
    ln_k = []
    for Ti in (T + DT, T - DT):
        s.temperature.fix(Ti)
        ln_k.append(_ln_k_standard(m, r, inherent))
    s.temperature.fix(T)
    return R * T**2 * (ln_k[0] - ln_k[1]) / (2 * DT)


def _dh(m: ConcreteModel, r: str, inherent: bool) -> float:
    return value(m.fs.sb[0].dh_rxn[r] if inherent else m.fs.rb[0].dh_rxn[r])


@pytest.mark.parametrize("equilibrium", [(), FAST])
@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("T", TEMPS)
def test_dh_rxn_van_t_hoff(T, dummy, equilibrium):
    # dh_rxn = R T^2 d ln K°/dT for every inherent and rate reaction
    m = _model(T, equilibrium)
    if dummy:
        _set_dummy(m, equilibrium)
    inherent = (*INHERENT, *equilibrium)
    rate = tuple(r for r in RATE if r not in equilibrium)
    for r in (*inherent, *rate):
        is_inh = r in inherent
        assert _dh(m, r, is_inh) == pytest.approx(_fd_dh(m, r, is_inh), rel=1e-6, abs=1e-2), r
    assert_units_consistent(m.fs.sb[0].dh_rxn)
    assert_units_consistent(m.fs.rb[0].dh_rxn)


@pytest.mark.parametrize("T", TEMPS)
def test_dh_rxn_values(T):
    m = _model(T)
    s, rb = m.fs.sb[0], m.fs.rb[0]
    dT = T - 298.15
    assert value(s.dh_rxn["R9"]) == pytest.approx(14700 - 249 * dT, rel=1e-12)
    assert value(rb.dh_rxn["R7"]) == pytest.approx(9150 - 371 * dT, rel=1e-12)
    assert value(rb.dh_rxn["R8"]) == pytest.approx(
        value(rb.dh_rxn["R7"]) - value(s.dh_rxn["R10"]), rel=1e-12
    )
    dh1 = -F * (-0.510 + 0.560)
    for r in ("R1", "R2", "R3"):
        assert value(rb.dh_rxn[r]) == pytest.approx(dh1, rel=1e-12)
    for r in ("R4", "R5", "R6"):
        assert value(s.dh_rxn[r]) == 0
    for r in ("R11", "R12", "R13", "R14"):
        assert value(rb.dh_rxn[r]) == 0


def test_dh_r10_25C():
    # Bandura and Lvov Eq. 39: Δ_r H_10 = 56.38 kJ mol^-1 at 25 C
    s = _model(298.15).fs.sb[0]
    assert value(s.dh_rxn["R10"]) == pytest.approx(56380, rel=1e-3)


def test_dh_inherent_r1():
    # R1 inherent: the rate reactions R2, R3 take Δ_r H_1 from the state block
    m = _model(298.15, FAST)
    _set_dummy(m, FAST)
    s, rb = m.fs.sb[0], m.fs.rb[0]
    dh1 = value(s.dh_rxn["R1"])
    assert dh1 == pytest.approx(-F * 0.05, rel=1e-12)
    assert value(rb.dh_rxn["R2"]) == pytest.approx(dh1 + DUMMY_DH["R6"], rel=1e-12)
    assert value(rb.dh_rxn["R3"]) == pytest.approx(dh1 + DUMMY_DH["R5"] + DUMMY_DH["R6"], rel=1e-12)
