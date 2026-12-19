"""Tests for the steady-state packed absorber (verdox_pilot reference §4--§6, Saimpert 2013)."""

import math
from itertools import pairwise

import pytest
from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, value
from pyomo.util.check_units import assert_units_consistent

from echem_cc.mass_transfer.enhancement import enhancement_factor, pseudo_first_order_constant
from echem_cc.mass_transfer.packing import G_ACC, H_REF, M_AIR
from echem_cc.properties.liquid import SOLVENT, DensMolWater, dens_mass_water, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config
from echem_cc.properties.vapor import EnthMolIG, vapor_config
from echem_cc.unit_models.packed_absorber import PackedAbsorber

NFE = 3
NFE_KINETIC = 4
"""int: elements of the R1 comparison; cold initialization with kinetic R1 fails at 3 and 5."""
T = 298.15
P = 1.05e5
L_DOT = 5e-6
"""float: liquid volumetric feed, m^3 s^-1."""
GAS_IN = 0.027
"""float: gas molar feed, mol s^-1."""
Y_IN = {"CO2": 0.01, "O2": 0.21, "H2O": 1e-12}
C_IN = {"Q": 108.0, "Q_-": 283.0, "Q_2-": 106.0, "QH_-": 2.85, "OH_-": 12.9}
"""dict: reduced-solvent feed, mol m^-3; other species at C_FLOOR, Na+ from electroneutrality."""
C_FLOOR = 1e-9

CARBON = {"CO2": 1, "HCO3_-": 1, "CO3_2-": 1, "Q(CO2)_2-": 1, "Q(CO2)2_2-": 2}
CARBON.update({"Q(CO2)_-": 1, "Q(CO2)2_-": 2})
QUINONE = ("Q", "Q_-", "Q_2-", "QH", "QH_-", "QH2", "Q(CO2)_2-", "Q(CO2)2_2-")
QUINONE += ("Q(CO2)_-", "Q(CO2)2_-")
BAL_REL = 1e-6
"""float: relative tolerance of the element balances."""
T_GAS = 313.15
"""float: gas feed temperature of the adiabatic tests, K."""
H_LARGE = 1e4
"""float: factor on h a_e of the large-h limit."""


def _build(
    enhancement: str = "model",
    equilibrium: tuple[str, ...] = ("R1",),
    nfe: int = NFE,
    energy_balance: str = "isothermal",
) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(equilibrium=equilibrium))
    m.fs.vap = GenericParameterBlock(**vapor_config())
    m.fs.rxn = GenericReactionParameterBlock(
        property_package=m.fs.liq, **liquid_reaction_config(equilibrium=equilibrium)
    )
    m.fs.abs = PackedAbsorber(
        finite_elements=nfe,
        enhancement=enhancement,
        energy_balance=energy_balance,
        vapor_phase={"property_package": m.fs.vap},
        liquid_phase={"property_package": m.fs.liq, "reaction_package": m.fs.rxn},
    )
    u = m.fs.abs
    u.temperature.fix(T)
    u.pressure.fix(P)
    vin = u.vapor_inlet
    vin.flow_mol[0].fix(GAS_IN)
    vin.temperature[0].fix(T)
    vin.pressure[0].fix(P)
    for j, y in Y_IN.items():
        vin.mole_frac_comp[0, j].fix(y)
    vin.mole_frac_comp[0, "N2"].fix(1 - sum(Y_IN.values()))

    sb = u.liquid_phase.properties[0, u.liquid_phase.length_domain.last()]
    c = {j: C_FLOOR for j in m.fs.liq.component_list}
    c.update(C_IN)
    c[SOLVENT] = value(DensMolWater.return_expression(sb, sb.params.H2O, T))
    z = {j: getattr(m.fs.liq.get_component(j).config, "charge", None) or 0 for j in c}
    c["Na_+"] = -sum(z[j] * cj for j, cj in c.items() if j != "Na_+")
    lin = u.liquid_inlet
    for j, cj in c.items():
        lin.flow_mol_comp[0, j].fix(cj * L_DOT)
    lin.temperature[0].fix(T)
    lin.pressure[0].fix(P)
    return m


def _solved(**kw: object) -> ConcreteModel:
    m = _build(**kw)
    m.fs.abs.initialize()
    return m


@pytest.fixture(scope="module")
def e_one():
    return _solved(enhancement="fixed")


@pytest.fixture(scope="module")
def e_model():
    return _solved(enhancement="model")


@pytest.mark.parametrize("enhancement", ["model", "fixed"])
def test_dof_and_units(enhancement):
    m = _build(enhancement=enhancement)
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)


def _liq(u, x, j):
    return value(u.liquid_phase.properties[0, x].flow_mol_comp[j])


def _vap(u, x, j):
    s = u.vapor_phase.properties[0, x]
    return value(s.flow_mol * s.mole_frac_comp[j])


@pytest.mark.parametrize("fixture", ["e_one", "e_model"])
def test_mass_balance_closure(fixture, request):
    # Per element between x_i-1 and x_i: liquid enters at x_i, vapor at x_i-1
    u = request.getfixturevalue(fixture).fs.abs
    xs = list(u.vapor_phase.length_domain)
    assert xs == list(u.liquid_phase.length_domain)
    q_in = sum(_liq(u, xs[-1], j) for j in QUINONE)
    na_in = _liq(u, xs[-1], "Na_+")
    c_tr = _vap(u, xs[0], "CO2") - _vap(u, xs[-1], "CO2")
    o_tr = _vap(u, xs[0], "O2") - _vap(u, xs[-1], "O2")
    assert c_tr > 0 and o_tr > 0
    pairs = [*pairwise(xs), (xs[0], xs[-1])]
    for a, b in pairs:
        dc_l = sum(n * (_liq(u, a, j) - _liq(u, b, j)) for j, n in CARBON.items())
        dc_v = _vap(u, a, "CO2") - _vap(u, b, "CO2")
        assert dc_l == pytest.approx(dc_v, abs=BAL_REL * c_tr), (a, b)
        do_l = _liq(u, a, "O2") - _liq(u, b, "O2")
        do_v = _vap(u, a, "O2") - _vap(u, b, "O2")
        assert do_l == pytest.approx(do_v, abs=BAL_REL * o_tr), (a, b)
        dq = sum(_liq(u, a, j) - _liq(u, b, j) for j in QUINONE)
        assert dq == pytest.approx(0, abs=BAL_REL * q_in), (a, b)
        assert _liq(u, a, "Na_+") == pytest.approx(_liq(u, b, "Na_+"), rel=BAL_REL)
        assert _liq(u, a, "Na_+") == pytest.approx(na_in, rel=BAL_REL)


def test_physical_absorption(e_one):
    # §4 with E = 1: N_CO2 = K_ya_e A_CS (y - K_pc [CO2] / P), coefficients recomputed here
    u = e_one.fs.abs
    a = value(u.packing_area)
    alpha = value(u.packing_angle)
    H = value(u.length_column)
    A = math.pi / 4 * value(u.diameter_column) ** 2
    assert value(u.area_column) == pytest.approx(A, rel=1e-12)
    for t, x in u._transfer_nodes():
        ls, _ = u._liquid_at(t, x)
        vs = u.vapor_phase.properties[t, x]
        u_L = value(ls.flow_vol) / A
        u_G = value(vs.flow_vol) / A
        rho = value(dens_mass_water(ls.params.get_component(SOLVENT), T))
        mu = value(ls.visc_d_phase["Liq"])
        sigma = value(ls.surf_tens_phase["Liq"])
        D = value(ls.diffus_phase_comp["Liq", "CO2"])
        D_G = value(vs.diffus_phase_comp["Vap", "CO2"])
        mu_G = value(vs.visc_d_phase["Vap"])
        rho_G = value(vs.dens_mol_phase["Vap"])
        k_La = (
            0.14 * a**0.73 * u_L**0.7 * G_ACC**0.24 * mu**-0.4 * D**0.5
            * rho**0.54 * sigma**-0.14 * (H / H_REF) ** -0.54
        )  # fmt: skip
        k_ya = (
            0.325 * u_L**0.14 * u_G**0.62 * a**1.17 * math.sin(2 * alpha) ** 0.65
            * D_G**0.5 * (rho * G_ACC**0.5 / sigma) ** 0.14
            * (mu_G / (rho_G * M_AIR)) ** -0.12 * rho_G
        )  # fmt: skip
        k_pc = value(ls.henry["Liq", "CO2"])
        K_ya = 1 / (1 / k_ya + k_pc / (P * k_La))
        y = value(vs.mole_frac_comp["CO2"])
        y_eq = k_pc * value(ls.conc_mol_phase_comp_true["Liq", "CO2"]) / P
        N = value(u.interphase_mass_transfer[t, x, "CO2"])
        assert N == pytest.approx(K_ya * A * (y - y_eq), rel=1e-6), x


def test_enhancement_at_nodes(e_model):
    # §5.1: E at each node equals enhancement_factor on the node state
    u = e_model.fs.abs
    for t, x in u._transfer_nodes():
        ls, rb = u._liquid_at(t, x)
        E = enhancement_factor(
            ls.diffus_phase_comp["Liq", "CO2"], pseudo_first_order_constant(rb), u.k_L[t, x]
        )
        assert value(u.enhancement_factor[t, x]) == pytest.approx(value(E), rel=1e-8)
        assert value(u.enhancement_factor[t, x]) > 1


def test_r1_equilibrium_capture():
    # R1 inherent (FAST_REACTIONS) versus kinetic R1: same capture
    eq = _solved(enhancement="model", nfe=NFE_KINETIC)
    assert "R1" not in eq.fs.rxn.rate_reaction_idx
    assert "R1" in eq.fs.liq.inherent_reaction_idx
    kin = _solved(enhancement="model", equilibrium=(), nfe=NFE_KINETIC)
    assert "R1" in kin.fs.rxn.rate_reaction_idx
    assert "R1" not in kin.fs.liq.inherent_reaction_idx
    assert value(eq.fs.abs.co2_capture[0]) == pytest.approx(
        value(kin.fs.abs.co2_capture[0]), rel=1e-6
    )


def test_solve_warm(tmp_path):
    # Feed change from a saved solved state: L x 1.1, one warm solve in a few iterations
    m = _solved(enhancement="model")
    u = m.fs.abs
    path = tmp_path / "state.json.gz"
    u.save_state(path)
    capture0 = value(u.co2_capture[0])
    f_L0 = value(u.holdup_liq)

    m2 = _build(enhancement="model")
    u2 = m2.fs.abs
    for v in u2.liquid_inlet.flow_mol_comp.values():
        v.fix(1.1 * value(v))
    u2.solve_warm(state=path, optarg={"max_iter": 10})
    assert value(u2.liquid_inlet.flow_mol_comp[0, "Na_+"]) == pytest.approx(
        1.1 * value(u.liquid_inlet.flow_mol_comp[0, "Na_+"]), rel=1e-12
    )
    assert value(u2.holdup_liq) == pytest.approx(u2.holdup_from_inlet(), rel=1e-12)
    assert value(u2.holdup_liq) > f_L0
    assert value(u2.co2_capture[0]) > capture0

    # Same unit, no state: perturb back and solve from the current values
    for v in u2.liquid_inlet.flow_mol_comp.values():
        v.fix(value(v) / 1.1)
    u2.solve_warm(optarg={"max_iter": 10})
    assert value(u2.co2_capture[0]) == pytest.approx(capture0, rel=1e-6)
    assert value(u2.holdup_liq) == pytest.approx(u2.holdup_from_inlet(), rel=1e-12)
    assert value(u2.holdup_liq) == pytest.approx(f_L0, rel=1e-6)


# --- Adiabatic --------------------------------------------------------------------------------


def _adiabatic() -> ConcreteModel:
    m = _build(enhancement="model", energy_balance="adiabatic")
    m.fs.abs.vapor_inlet.temperature[0].fix(T_GAS)
    return m


@pytest.fixture(scope="module")
def adiabatic():
    m = _adiabatic()
    m.fs.abs.initialize()
    return m


def test_isothermal_has_no_energy_balances():
    u = _build().fs.abs
    assert not hasattr(u.vapor_phase, "enthalpy_balances")
    assert not hasattr(u.liquid_phase, "enthalpy_balances")
    assert not hasattr(u, "h_a_e")


def test_adiabatic_dof_and_units():
    m = _adiabatic()
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)


def _enthalpy_flow(u, x):
    """H_G at vapor node x plus H_L at liquid node x, W."""
    vs = u.vapor_phase.properties[0, x]
    ls = u.liquid_phase.properties[0, x]
    h_g = value(vs.flow_mol * vs.enth_mol_phase["Vap"])
    h_l = sum(value(f * ls.enth_mol_phase_comp["Liq", j]) for j, f in ls.flow_mol_comp.items())
    return h_g, h_l


def test_overall_enthalpy_balance(adiabatic):
    # Sum of the gas and liquid balances: Q and N_j h_G,j(T_G) cancel at each node pair; the
    # outlet-minus-inlet enthalpy equals the heats of transfer and reaction at T_L
    u = adiabatic.fs.abs
    vx = u.vapor_phase.length_domain
    x0, x1 = vx.first(), vx.last()
    h_g_in, _ = _enthalpy_flow(u, x0)
    h_g_out, h_l_in = _enthalpy_flow(u, x1)
    _, h_l_out = _enthalpy_flow(u, x0)
    delta = h_g_out + h_l_out - h_g_in - h_l_in

    rate_idx = list(adiabatic.fs.rxn.rate_reaction_idx)
    inh_idx = list(adiabatic.fs.liq.inherent_reaction_idx)
    source, magnitude = 0.0, 0.0
    for t, x in u._transfer_nodes():
        xl = vx.prev(x)
        dz = (x - xl) * value(u.length_column)
        ls, rb = u._liquid_at(t, x)
        vs = u.vapor_phase.properties[t, x]
        T_L = value(ls.temperature)
        terms = []
        for j in ("CO2", "O2", "H2O"):
            n = value(u.interphase_mass_transfer[t, x, j])
            h_g = value(EnthMolIG.return_expression(vs, vs.params.get_component(j), T_L))
            dh = -value(ls.dh_vap_H2O) if j == SOLVENT else value(ls.dh_sol_comp[j])
            terms.append(n * (value(ls.enth_mol_phase_comp["Liq", j]) - h_g - dh))
        for r in rate_idx:
            terms.append(-value(u.liquid_phase.rate_reaction_extent[t, xl, r] * rb.dh_rxn[r]))
        for r in inh_idx:
            terms.append(-value(u.liquid_phase.inherent_reaction_extent[t, xl, r] * ls.dh_rxn[r]))
        source += dz * sum(terms)
        magnitude += dz * sum(abs(v) for v in terms)
    assert magnitude > 0
    assert delta == pytest.approx(source, abs=BAL_REL * magnitude)


def _temperature_gaps(u):
    """|T_G(x) - T_L(prev x)| at the transfer nodes, K."""
    return [
        abs(value(u.vapor_phase.properties[t, x].temperature - u._liquid_at(t, x)[0].temperature))
        for t, x in u._transfer_nodes()
    ]


def test_large_h_limit():
    # h a_e x H_LARGE: T_G -> T_L at every node pair, the gap falls about as 1/h
    m = _adiabatic()
    u = m.fs.abs
    u.initialize()
    gap0 = max(_temperature_gaps(u))
    assert gap0 > 0.1
    u.h_a_e_eqn.deactivate()
    for k in u.h_a_e_eqn:
        u.h_a_e[k].fix(H_LARGE * value(u.h_a_e[k]))
    u.solve_warm()
    assert max(_temperature_gaps(u)) < 10 / H_LARGE * gap0
