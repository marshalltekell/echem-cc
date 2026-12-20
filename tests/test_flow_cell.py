"""Tests for the flow-cell unit scaffold (echem_cc.unit_models.flow_cell)."""

import numpy as np
import pytest
from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from echem_cc.properties import feed
from echem_cc.properties.liquid import SOLVENT, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config
from echem_cc.unit_models.flow_cell import SIDES, FlowCell, flow_cell_parameters

U = pyunits
T = 298.15
P = 3e4
"""float: cell and feed pressure, Pa (P_OX_US = P_RED_US of the feed CSV)."""
FLOW = 1e-4
"""float: volumetric flow of each feed, m^3 s^-1."""
NFE = 4
ABSENT = 1e-6
"""float: concentration fed for a species absent from the feed (O2, X), mol m^-3. Far above
the round-off of the linear solve on the concentrations, about eps [H2O] = 1e-11 mol m^-3;
at 1e-12 that round-off moves their ln c by e-folds."""
EQUILIBRIUM = ("R1",)
"""tuple of str: fast reactions inherent in the liquid package (R2 and R3 inactive by default)."""
CO2_FACTOR = 2.0
"""float: inlet CO2 of the perturbed feed relative to the feed equilibrium. CO2 is in no
inherent reaction (R1, R4, R5, R6, R9, R10), so the perturbed feed keeps its inherent
equilibria and only the rate reactions (R7, R8, R11-R14) move it."""
REL = 1e-8
"""float: relative tolerance of the comparisons."""
C_RES = 1e-10
"""float: absolute tolerance of the comparisons, mol m^-3: the concentration resolution of the
scaling floor C_SCALE (species below it, e.g. Q(CO2)2_- and the absent O2 and X, are not
resolved relatively)."""


def _fed(c: float) -> float:
    """Concentration fed for c, mol m^-3: c, or ABSENT for an absent species (c = 0)."""
    return c if c > 0 else ABSENT


def _build(c_in: dict[str, dict[str, float]] | None = None, **kw: object) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(equilibrium=EQUILIBRIUM))
    m.fs.rxn = GenericReactionParameterBlock(
        property_package=m.fs.liq, **liquid_reaction_config(equilibrium=EQUILIBRIUM)
    )
    kw.setdefault("finite_elements", NFE)
    kw.setdefault("electrode", False)
    m.fs.cell = FlowCell(property_package=m.fs.liq, reaction_package=m.fs.rxn, **kw)
    u = m.fs.cell
    u.temperature.fix(T)
    u.pressure.fix(P)
    u.cell_voltage.fix(0)
    for side in SIDES:
        port = getattr(u, f"{side}_inlet")
        for j in m.fs.liq.component_list:
            c = 1.0 if c_in is None else _fed(c_in[side][j])
            port.flow_mol_comp[0, j].fix(c * FLOW)
        port.temperature[0].fix(T)
        port.pressure[0].fix(P)
    return m


def _implicit_euler(m: ConcreteModel, side: str) -> np.ndarray:
    """Concentrations at the nodes of one side of a solved cell, recomputed without the unit.

    Plug flow with zero transfer (module docstring of ``flow_cell``) by implicit Euler, the
    BACKWARD difference of the unit, on its grid: h = L/nfe, A the stack area, and at node i

        F_i - F_(i-1) = h A Σ_k ν_k r_k(c_i) + Σ_r ν_r ξ_r,i,  Σ_j ν_jr ln c_j,i = ln K_r,
        c_j = C_H2O F_j / F_H2O,  r_k = k_f,k (Π_reac c^|ν| - Π_prod c^ν / K_k),

    r over the inherent reactions and k over the active rate reactions. Newton in ln F and ξ
    at each node. k_f, K_k and ln K_r at T are read from the unit's blocks.

    Returns
    -------
    numpy.ndarray
        Concentrations, mol m^-3, by node and component (``component_list`` order).
    """
    u, liq, rxn = m.fs.cell, m.fs.liq, m.fs.rxn
    cv = getattr(u, side)
    nodes = list(cv.length_domain)
    sb, rb = cv.properties[0, nodes[-1]], cv.reactions[0, nodes[-1]]
    sp = list(liq.component_list)
    inh = list(liq.inherent_reaction_idx)
    act = [k for k in rxn.rate_reaction_idx if k not in u.config.inactive_reactions]
    st_i, st_r = dict(liq.inherent_reaction_stoichiometry), dict(rxn.rate_reaction_stoichiometry)
    n_inh = np.array([[st_i.get((r, "Liq", j), 0) for r in inh] for j in sp], float)
    nu = np.array([[st_r.get((k, "Liq", j), 0) for k in act] for j in sp], float)
    reac, prod = np.where(nu < 0, -nu, 0.0), np.where(nu > 0, nu, 0.0)
    ln_k_inh = np.array([value(sb.log_k_eq[r]) for r in inh])
    k_f = np.array([value(rb.k_rxn[k]) for k in act])
    k_eq = np.exp(
        [
            value(
                rxn.config.rate_reactions[k].rate_form.log_k_eq(
                    rb, getattr(rxn, "reaction_" + k), k, sb.temperature
                )
            )
            for k in act
        ]
    )
    c_w = value(sb.conc_mol_phase_comp_true["Liq", SOLVENT])
    iw = sp.index(SOLVENT)
    ha = value(u.length_electrode) / (len(nodes) - 1) * value(cv.area)
    n, ni = len(sp), len(inh)
    dlnc = np.eye(n)
    dlnc[:, iw] -= 1  # d ln c / d ln F

    flows = [np.array([value(cv.properties[0, nodes[0]].flow_mol_comp[j]) for j in sp])]
    for _ in nodes[1:]:
        f0 = flows[-1]
        y, xi = np.log(f0), np.zeros(ni)
        for _it in range(100):
            f = np.exp(y)
            lnc = np.log(c_w) + y - y[iw]
            fwd = k_f * np.exp(reac.T @ lnc)
            bwd = k_f * np.exp(prod.T @ lnc) / k_eq
            drdlnc = fwd[:, None] * reac.T - bwd[:, None] * prod.T
            res = np.concatenate(
                [(f - f0 - ha * nu @ (fwd - bwd) - n_inh @ xi) / f0, n_inh.T @ lnc - ln_k_inh]
            )
            jac = np.block(
                [
                    [(np.diag(f) - ha * nu @ drdlnc @ dlnc) / f0[:, None], -n_inh / f0[:, None]],
                    [n_inh.T @ dlnc, np.zeros((ni, ni))],
                ]
            )
            step = np.linalg.solve(jac, -res)
            dy = np.max(np.abs(step[:n]))
            a = min(1.0, 2.0 / dy) if dy > 0 else 1.0
            y, xi = y + a * step[:n], xi + a * step[n:]
            if dy < 1e-12:
                break
        else:
            raise RuntimeError(f"implicit Euler: no convergence, step {dy:.1e}")
        flows.append(np.exp(y))
    flows = np.array(flows)
    return c_w * flows / flows[:, iw : iw + 1]


@pytest.fixture(scope="module")
def feeds() -> dict[str, dict[str, float]]:
    """Feed equilibrium of each side (equilibrate_feed), mol m^-3 by component."""
    pk = _build()
    specs = feed.feed_parameters()
    return {
        side: feed.equilibrate_feed(pk.fs.liq, pk.fs.rxn, specs[f], T)
        for side, f in zip(SIDES, feed.FEEDS, strict=True)
    }


@pytest.fixture(scope="module")
def equilibrated(feeds) -> tuple[ConcreteModel, dict[str, dict[str, float]]]:
    """Cell solved with zero transfer, each side fed at its feed equilibrium."""
    m = _build(feeds)
    m.fs.cell.initialize()
    return m, feeds


@pytest.fixture(scope="module")
def perturbed(feeds) -> tuple[ConcreteModel, dict[str, dict[str, float]]]:
    """Cell solved with zero transfer, each side fed at its feed equilibrium with CO2 x CO2_FACTOR."""
    c_in = {side: {**c, "CO2": CO2_FACTOR * c["CO2"]} for side, c in feeds.items()}
    m = _build(c_in)
    m.fs.cell.initialize()
    return m, c_in


def test_parameters_csv():
    par = flow_cell_parameters()
    assert value(par["N_ST"]) == 5
    assert value(par["N_ELEM"]) == 20
    assert value(U.convert(par["elec_l"], U.m)) == pytest.approx(0.27386, rel=1e-12)
    assert value(U.convert(par["R_SEP"], U.ohm * U.m**2)) == pytest.approx(1e-4, rel=1e-12)


def test_dof_and_units():
    m = _build()
    u = m.fs.cell
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)
    for side in SIDES:
        cv = getattr(u, side)
        t, x = 0, cv.length_domain.last()
        rate = cv.reactions[t, x].reaction_rate["R7"]
        assert_units_equivalent(cv.rate_reaction_extent[t, x, "R7"], U.mol / U.m / U.s)
        assert_units_equivalent(cv.area * rate, U.mol / U.m / U.s)
        assert_units_equivalent(cv.area, u.number_of_cells * u.area_cell, U.m**2)
        assert_units_equivalent(getattr(u, f"{side}_velocity")[t, x], U.m / U.s)


@pytest.mark.parametrize("side", SIDES)
def test_stack_area(equilibrated, side):
    """Solved control-volume area N_ST z (1 - elec_comp) elec_w, from the CSV values."""
    m, _ = equilibrated
    cv = getattr(m.fs.cell, side)
    area = 5 * 0.00475 * (1 - 0.3) * 0.27386
    assert value(cv.area) == pytest.approx(area, rel=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_equilibrium_feed_is_fixed_point(equilibrated, side):
    """With zero transfer, a feed at the equilibrium of equilibrate_feed leaves unchanged."""
    m, c_in = equilibrated
    cv = getattr(m.fs.cell, side)
    out = cv.properties[0, cv.length_domain.last()]
    for j, c in c_in[side].items():
        c_out = value(out.conc_mol_phase_comp_true["Liq", j])
        assert c_out == pytest.approx(_fed(c), rel=REL, abs=C_RES), j


@pytest.mark.parametrize("side", SIDES)
def test_perturbed_feed_matches_implicit_euler(perturbed, side):
    """With zero transfer, a feed off its rate equilibria evolves as the implicit-Euler march."""
    m, c_in = perturbed
    cv = getattr(m.fs.cell, side)
    c_ref = _implicit_euler(m, side)
    for i, x in enumerate(cv.length_domain):
        sb = cv.properties[0, x]
        for k, j in enumerate(m.fs.liq.component_list):
            c = value(sb.conc_mol_phase_comp_true["Liq", j])
            assert c == pytest.approx(c_ref[i, k], rel=REL, abs=C_RES), (x, j)
    out = cv.properties[0, cv.length_domain.last()]
    assert value(out.conc_mol_phase_comp_true["Liq", "CO2"]) < 0.9 * c_in[side]["CO2"]


def test_counter_current_raises():
    with pytest.raises(NotImplementedError):
        _build(flow_arrangement="counter-current")


def test_unknown_flow_arrangement_raises():
    with pytest.raises(ValueError):
        _build(flow_arrangement="cross")
