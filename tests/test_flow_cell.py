"""Tests for the flow-cell unit (echem_cc.unit_models.flow_cell)."""

import itertools
import math

import numpy as np
import pytest
from idaes.core import FlowsheetBlock
from idaes.core.util.constants import Constants
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from echem_cc.properties import electrode, feed
from echem_cc.properties.electrode import COUPLES
from echem_cc.properties.liquid import SOLVENT, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config
from echem_cc.unit_models.flow_cell import (
    COUPLE_SPECIES,
    NU,
    SIDES,
    FlowCell,
    film_numpy,
    flow_cell_parameters,
    interval_rule,
    quadrature_nodes,
    zero_current_numpy,
)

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


def _build(
    c_in: dict[str, dict[str, float]] | None = None, flow: float = FLOW, **kw: object
) -> ConcreteModel:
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
            port.flow_mol_comp[0, j].fix(c * flow)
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


# =================================================================================================
# Electrode (option A)
# =================================================================================================

CELL_FLOW = 3e-5
"""float: port flow of each side in the electrode tests, m^3 s^-1: V_DOT (1 + RR) of the
verdox_stack defaults (5e-6 (1 + 5)), the Stage 5 operating point."""
DV = 0.1
"""float: cell voltage of the electrode tests, V."""
I_NFE4 = 51.497766
"""float: current of one cell at DV, nfe 4 and CELL_FLOW, A (Stage 5,
``.implementation/flow_cell/stage5/nfe4.json``); regression value."""
ELECTRONS = {
    "Q": 0, "Q_-": 1, "Q_2-": 2, "QH": 1, "QH_-": 2, "QH2": 2,
    "Q(CO2)_-": 1, "Q(CO2)_2-": 2, "Q(CO2)2_-": 1, "Q(CO2)2_2-": 2,
}  # fmt: skip
"""dict: electrons stored per quinone species, relative to Q."""
K_D = 2e-4
"""float: film mass-transfer coefficient D/δ of the film tests, m s^-1 (about the cell's)."""


def _inverse_thermal_voltage() -> float:
    """F/(R T) at T, V^-1."""
    return value(Constants.faraday_constant / (Constants.gas_constant * T * U.K))


def _kinetics() -> tuple[float, float]:
    """k_e (m s^-1) and alpha of the electrode CSV."""
    par = electrode.electrode_parameters()
    return value(U.convert(par["k_e"], U.m / U.s)), value(par["alpha"])


def _nernst(c: dict[str, float], e0_1: float) -> float:
    """Nernst potential of couple 1, E°_1 + ln(c_Q/c_Q-)/f, V."""
    return e0_1 + math.log(c["Q"] / c["Q_-"]) / _inverse_thermal_voltage()


@pytest.fixture(scope="module")
def formal(feeds) -> dict[int, float]:
    """Formal potentials of the couples at T, V."""
    pk = _build()
    e0 = electrode.formal_potentials(pk.fs.liq, pk.fs.rxn, T)
    return {i: value(e) for i, e in e0.items()}


@pytest.fixture(scope="module")
def electrode_cell(feeds, formal):
    """Cell with the electrode, nfe 4, fed at the feed equilibria at CELL_FLOW.

    Initialized at the zero-current cell voltage DV_oc (difference of the couple-1 Nernst
    potentials of the feeds), where the results are recorded, then moved to DV.

    Returns
    -------
    tuple
        Model at DV, the zero-current record (dict) and DV_oc (V).
    """
    m = _build(feeds, flow=CELL_FLOW, electrode=True)
    u = m.fs.cell
    dv_oc = _nernst(feeds["oxidation"], formal[1]) - _nernst(feeds["reduction"], formal[1])
    u.cell_voltage.fix(dv_oc)
    u.initialize()
    zero = {"i": {}, "E_z": {}, "c_out": {}}
    for side in SIDES:
        cv = getattr(u, side)
        for (t, x), b in getattr(u, f"{side}_electrode").items():
            zero["i"][side, x] = value(b.i)
            zero["E_z"][side, x] = value(b.E_z)
        out = cv.properties[0, cv.length_domain.last()]
        zero["c_out"][side] = {
            j: value(out.conc_mol_phase_comp_true["Liq", j]) for j in m.fs.liq.component_list
        }
    u.voltage_continuation(DV)
    return m, zero, dv_oc


def test_quadrature_nodes():
    """Ends, monotone, uniform in ζ, spacing at the separator about 1/(1 + β) of the deep."""
    n, tau_max, beta = 100, 8.0, 10.0
    tau = quadrature_nodes(n, tau_max, beta)
    assert len(tau) == n and tau[0] == 0.0 and tau[-1] == tau_max
    assert all(b > a for a, b in itertools.pairwise(tau))
    zeta = [x + beta * (1 - math.exp(-x)) for x in tau]
    assert np.allclose(np.diff(zeta), zeta[-1] / (n - 1), rtol=1e-12, atol=0)
    # dζ/dτ = 1 + β e^-τ; the ratio is that of the end slopes up to O(h)
    ratio = (tau[1] - tau[0]) / (tau[-1] - tau[-2])
    assert ratio == pytest.approx((1 + beta * math.exp(-tau_max)) / (1 + beta), rel=2e-2)
    assert np.allclose(quadrature_nodes(9, 2.0, 0.0), np.linspace(0, 2, 9), rtol=0, atol=1e-15)


def test_interval_rule_exact_for_cubics():
    """Each interval and the composite rule integrate 1, τ, τ^2, τ^3 exactly on a non-uniform grid."""
    tau = np.array(quadrature_nodes(12, 8.0, 10.0))
    q = interval_rule(list(tau))
    assert len(q) == len(tau) - 1
    for p in range(4):
        g = tau**p
        for k, qk in enumerate(q):
            exact = (tau[k + 1] ** (p + 1) - tau[k] ** (p + 1)) / (p + 1)
            assert sum(c * g[m] for m, c in qk.items()) == pytest.approx(exact, rel=1e-11), (p, k)
        total = sum(c * g[m] for qk in q for m, c in qk.items())
        assert total == pytest.approx(tau[-1] ** (p + 1) / (p + 1), rel=1e-12), p


def test_interval_rule_uniform_coefficients():
    """On a uniform grid: (h/24)(-1, 13, 13, -1) inside, (h/24)(9, 19, -5, 1) at the first interval."""
    h = 0.3
    q = interval_rule([h * k for k in range(8)])
    assert [q[0][m] for m in range(4)] == pytest.approx(
        [h / 24 * c for c in (9, 19, -5, 1)], rel=1e-12
    )
    assert [q[3][m] for m in range(2, 6)] == pytest.approx(
        [h / 24 * c for c in (-1, 13, 13, -1)], rel=1e-12
    )
    assert [q[6][m] for m in range(4, 8)] == pytest.approx(
        [h / 24 * c for c in (1, -5, 19, 9)], rel=1e-12
    )


def _bulk(feeds: dict, side: str) -> np.ndarray:
    return np.array([_fed(feeds[side][s]) for s in COUPLE_SPECIES])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("dE", [-0.2, 0.2])
def test_film_numpy(feeds, formal, side, dE):
    """Surface balances (B), their E-derivative (S) by central differences, and c^0 > 0."""
    k_e, alpha = _kinetics()
    f = _inverse_thermal_voltage()
    c_b = _bulk(feeds, side)
    k_d = K_D * np.linspace(0.8, 1.2, len(COUPLE_SPECIES))
    E = zero_current_numpy(c_b, k_d, formal, k_e, alpha, f) + dE
    c0, sig, v, vp = film_numpy(E, c_b, k_d, formal, k_e, alpha, f)
    N = np.array([[NU[s, i] for i in COUPLES] for s in COUPLE_SPECIES], float)
    assert np.all(c0 > 0)
    scale = np.maximum(k_d * c_b, np.abs(N) @ np.abs(v))
    assert np.all(np.abs(k_d * (c_b - c0) + N @ v) <= 1e-12 * scale)
    h = 1e-6
    cp, _, v_p, _ = film_numpy(E + h, c_b, k_d, formal, k_e, alpha, f)
    cm, _, v_m, _ = film_numpy(E - h, c_b, k_d, formal, k_e, alpha, f)
    assert np.allclose(sig, (cp - cm) / (2 * h), rtol=1e-6, atol=1e-9 * np.abs(sig).max())
    assert np.allclose(vp, (v_p - v_m) / (2 * h), rtol=1e-6, atol=1e-9 * np.abs(vp).max())


@pytest.mark.parametrize("side", SIDES)
def test_zero_current_at_equilibrium(feeds, formal, side):
    """At an equilibrated bulk, Σ v_i(E_z) = 0, E_z is the couple-1 Nernst potential and c^z = c^b."""
    k_e, alpha = _kinetics()
    f = _inverse_thermal_voltage()
    c_b = _bulk(feeds, side)
    k_d = K_D * np.linspace(0.8, 1.2, len(COUPLE_SPECIES))
    E_z = zero_current_numpy(c_b, k_d, formal, k_e, alpha, f)
    c0, _, v, _ = film_numpy(E_z, c_b, k_d, formal, k_e, alpha, f)
    assert abs(v.sum()) <= 1e-12 * k_e * c_b.max()
    assert E_z == pytest.approx(_nernst(feeds[side], formal[1]), abs=1e-9)
    assert np.allclose(c0, c_b, rtol=1e-7, atol=C_RES)


def test_electrode_dof_and_units():
    m = _build(finite_elements=1, electrode=True)
    u = m.fs.cell
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)
    assert_units_equivalent(u.stack_current[0], U.A)


@pytest.mark.parametrize("side", SIDES)
def test_zero_current_limit(electrode_cell, feeds, formal, side):
    """At DV_oc: i = 0 and E_z the Nernst potential at every node; outlets equal the inlets."""
    _, zero, _ = electrode_cell
    e_n = _nernst(feeds[side], formal[1])
    for (sd, x), i in zero["i"].items():
        if sd == side:
            assert abs(i) <= 1e-8, x  # A m^-2; about 700 A m^-2 at DV
            assert zero["E_z"][sd, x] == pytest.approx(e_n, abs=1e-12), x
    for j, c in feeds[side].items():
        assert zero["c_out"][side][j] == pytest.approx(_fed(c), rel=REL, abs=C_RES), j


def test_current_regression(electrode_cell):
    m, _, _ = electrode_cell
    assert value(m.fs.cell.current[0]) == pytest.approx(I_NFE4, rel=1e-6)


def test_current_and_stack_current(electrode_cell):
    """I = w (L/nfe) Σ_n i_ox(x_n) on the uniform grid; stack current N_ST I."""
    m, _, _ = electrode_cell
    u = m.fs.cell
    ox = u.oxidation_electrode
    h = value(u.length_electrode) / NFE
    i_sum = sum(value(b.i) for b in ox.values())
    I = value(u.current[0])
    assert I == pytest.approx(value(u.width_electrode) * h * i_sum, rel=1e-12)
    assert value(u.stack_current[0]) == pytest.approx(5 * I, rel=1e-14)


@pytest.mark.parametrize("side, sign", [("oxidation", -1), ("reduction", 1)])
def test_electron_and_quinone_balance(electrode_cell, side, sign):
    """F Σ_s n_s (F_out - F_in) = -N_ST I (oxidation), +N_ST I (reduction); quinone conserved."""
    m, _, _ = electrode_cell
    u = m.fs.cell
    cv = getattr(u, side)
    p_in = cv.properties[0, cv.length_domain.first()]
    p_out = cv.properties[0, cv.length_domain.last()]
    dF = {s: value(p_out.flow_mol_comp[s]) - value(p_in.flow_mol_comp[s]) for s in ELECTRONS}
    F = value(Constants.faraday_constant)
    nst_I = value(u.number_of_cells * u.current[0])
    assert F * sum(n * dF[s] for s, n in ELECTRONS.items()) == pytest.approx(
        sign * nst_I, rel=1e-12
    )
    total = sum(value(p_in.flow_mol_comp[s]) for s in ELECTRONS)
    assert abs(sum(dF.values())) <= 1e-12 * total


def test_slice_closure(electrode_cell):
    """At every node: i_ox + i_red = 0 and DV = E_sep,ox - E_sep,red + i_ox R_SEP."""
    m, _, _ = electrode_cell
    u = m.fs.cell
    R = value(u.resistance_separator)
    for (t, x), ox in u.oxidation_electrode.items():
        red = u.reduction_electrode[t, x]
        assert value(ox.i) > 0
        assert abs(value(ox.i + red.i)) <= 1e-12 * value(ox.i), x
        dv = value(ox.E_sep - red.E_sep) + value(ox.i) * R
        assert dv == pytest.approx(DV, abs=1e-12), x


@pytest.mark.parametrize("side", SIDES)
def test_slices(electrode_cell, side):
    """At every node: λ > 0, x_K <= b, c^0 > 0, κ d/λ_0 = i to the quadrature error, and the
    film at every E_k equal to film_numpy at that potential."""
    m, _, _ = electrode_cell
    u = m.fs.cell
    cv = getattr(u, side)
    k_e, alpha = value(u.k_e), value(u.alpha)
    f = value(u.inverse_thermal_voltage)
    E0 = {i: value(u.formal_potential[i]) for i in COUPLES}
    b_ = value(u.felt_thickness)
    for (t, x), b in getattr(u, f"{side}_electrode").items():
        lam = np.array([value(b.lam[k]) for k in u.quadrature_index])
        assert np.all(lam > 0), x
        assert sum(w * lk for w, lk in zip(u._weights, lam, strict=True)) <= b_, x
        assert value(b.current_felt) == pytest.approx(value(b.i), rel=1e-5), x
        sb = cv.properties[t, x]
        c_b = np.array([value(sb.conc_mol_phase_comp_true["Liq", s]) for s in COUPLE_SPECIES])
        k_d = np.array([value(b.mass_transfer_coefficient[s]) for s in COUPLE_SPECIES])
        for k in u.quadrature_index:
            c0 = np.array([value(b.c0[k, s]) for s in COUPLE_SPECIES])
            sig = np.array([value(b.sig[k, s]) for s in COUPLE_SPECIES])
            c_ref, sig_ref, _, _ = film_numpy(value(b.E[k]), c_b, k_d, E0, k_e, alpha, f)
            assert np.all(c0 > 0), (x, k)
            assert np.allclose(c0, c_ref, rtol=1e-12, atol=0), (x, k)
            assert np.allclose(sig, sig_ref, rtol=1e-8, atol=0), (x, k)
