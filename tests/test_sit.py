"""Tests for the SIT activity model against verdox_pilot reference §3.1 and §12.1."""

import math
from pathlib import Path

import pytest
from idaes.core import ControlVolume0DBlock, FlowsheetBlock, MaterialBalanceType
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from idaes.models.properties.modular_properties.reactions.equilibrium_forms import (
    log_power_law_equil,
)
from pyomo.environ import ConcreteModel, TerminationCondition, value
from pyomo.util.check_units import assert_units_consistent

from echem_cc.properties import liquid_reactions
from echem_cc.properties.liquid import (
    DEFAULT_PARAMETERS,
    DEFAULT_SIT_PARAMETERS,
    DensMolWater,
    DiluteAqueous,
    DiluteAqueousSIT,
    LogPowerLawActivityEquil,
    ionic_strength_in_range,
    liquid_config,
    scale_log_concentrations,
)
from echem_cc.properties.liquid_reactions import RATE_REACTIONS, liquid_reaction_config

MW_W = 0.018015268
LN10 = math.log(10)
INHERENT = {
    "R4": {"QH": -1, "Q_-": 1, "H_+": 1},
    "R5": {"QH2": -1, "QH_-": 1, "H_+": 1},
    "R6": {"QH_-": -1, "Q_2-": 1, "H_+": 1},
    "R9": {"HCO3_-": -1, "CO3_2-": 1, "H_+": 1},
    "R10": {"H2O": -1, "H_+": 1, "OH_-": 1},
}
TABLE = [
    # Reference §3.1.2, Tables 1 and 2 (25 C, eps_ij = 0):
    # I (mol L-1), gamma(z = 1), gamma(z = 2), pKa7, pKa9, pKa5, pKa6
    (0.01, 0.903, 0.664, 6.262, 10.151, 7.151, 10.362),
    (0.1, 0.777, 0.365, 6.132, 9.891, 7.021, 10.102),
    (0.3, 0.702, 0.243, 6.044, 9.715, 6.933, 9.926),
    (0.5, 0.668, 0.199, 6.001, 9.628, 6.890, 9.839),
    (1, 0.625, 0.152, 5.943, 9.512, 6.832, 9.723),
    (2, 0.587, 0.119, 5.888, 9.404, 6.777, 9.615),
    (3, 0.568, 0.104, 5.860, 9.346, 6.749, 9.557),
]


def _csv(src: Path, dst: Path, **values: float) -> Path:
    """Copy a parameter CSV with some values replaced."""
    rows = []
    for line in src.read_text().splitlines():
        name = line.split(",", 1)[0]
        if name in values:
            parts = line.split(",")
            parts[1] = str(values[name])
            line = ",".join(parts)
        rows.append(line)
    dst.write_text("\n".join(rows) + "\n")
    return dst


@pytest.fixture
def sit_csv(tmp_path):
    return _csv(DEFAULT_SIT_PARAMETERS, tmp_path / "sit.csv", SIT=1)


def _c_w(s) -> float:
    return value(DensMolWater.return_expression(s, s.params.H2O, s.temperature))


def _model(sit_path: Path, T: float = 298.15, liq_path: Path | None = None, rxn_path=None):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(liq_path, sit_path))
    m.fs.rxn = GenericReactionParameterBlock(
        property_package=m.fs.liq, **liquid_reaction_config(rxn_path)
    )
    m.fs.sb = m.fs.liq.build_state_block([0], defined_state=True)
    m.fs.rb = m.fs.rxn.build_reaction_block([0], state_block=m.fs.sb, has_equilibrium=False)
    s = m.fs.sb[0]
    s.temperature.fix(T)
    s.pressure.fix(101325)
    for j in s.flow_mol_comp:
        s.flow_mol_comp[j].fix(1e-12)
    s.flow_mol_comp["H2O"].fix(_c_w(s) * 1e-3)
    s.log_k_eq  # noqa: B018
    s.act_phase_comp_true  # noqa: B018
    s.act_coeff_phase_comp_true  # noqa: B018
    m.fs.rb[0].reaction_rate  # noqa: B018
    return m


def _set(m: ConcreteModel, c: dict[str, float]) -> None:
    """Fix the flows to concentrations c (mol m^-3) at Q = 1e-3 m^3 s^-1 and solve.

    Solutes take no volume, so [H2O] = C_H2O and c_j = F_j / Q.
    """
    s = m.fs.sb[0]
    for j, cj in c.items():
        if j != "H2O":
            s.flow_mol_comp[j].fix(cj * 1e-3)
    s.flow_mol_comp["H2O"].fix(_c_w(s) * 1e-3)
    m.fs.sb.initialize()
    res = get_solver().solve(m)
    assert res.solver.termination_condition == TerminationCondition.optimal


def _lg(s, j: str) -> float:
    """log10 gamma_j."""
    return value(s.log_gamma_sit["Liq", j]) / LN10


def test_config(sit_csv):
    # Reference §3.1: SIT = 0 is the ideal package; SIT = 1 switches the EoS and the equilibria
    for path, eos, form in (
        (None, DiluteAqueous, log_power_law_equil),
        (sit_csv, DiluteAqueousSIT, LogPowerLawActivityEquil),
    ):
        cfg = liquid_config(sit_path=path)
        assert cfg["phases"]["Liq"]["equation_of_state"] is eos
        assert all(r["equilibrium_form"] is form for r in cfg["inherent_reactions"].values())


def test_dof_and_units(sit_csv):
    m = _model(sit_csv)
    assert degrees_of_freedom(m) == 0
    assert_units_consistent(m)


@pytest.mark.parametrize("T, eps_r, A", [(298.15, 78.36, 0.5110), (303.15, 76.60, 0.5157)])
def test_debye_huckel_slope(sit_csv, T, eps_r, A):
    # Reference §12.1: eps_r 78.36 -> 76.60 and A 0.5110 -> 0.5157 L1/2 mol-1/2 (25 -> 30 C)
    s = _model(sit_csv, T).fs.sb[0]
    C = 1.8248e6
    assert (C / value(s.sit_A * 1e3**0.5)) ** (2 / 3) / T == pytest.approx(eps_r, abs=0.01)
    assert value(s.sit_A) * 1e3**0.5 == pytest.approx(A, abs=1e-4)


@pytest.mark.parametrize("I, g1, g2, pKa7, pKa9, pKa5, pKa6", TABLE)
def test_tables_1_2(sit_csv, I, g1, g2, pKa7, pKa9, pKa5, pKa6):
    # Reference §3.1.2, Tables 1 and 2: Na2X (z_X = -2), I = 3 [X]
    m = _model(sit_csv)
    s = m.fs.sb[0]
    _set(m, {"Na_+": 2 * I * 1e3 / 3, "X": I * 1e3 / 3})
    assert value(s.sit_ionic_strength) == pytest.approx(I * 1e3, rel=1e-6)
    for j in ("H_+", "HCO3_-", "QH_-", "Na_+", "X"):
        z2 = 4 if j == "X" else 1
        assert 10 ** _lg(s, j) == pytest.approx(g1 if z2 == 1 else g2, abs=6e-4), j
    assert _lg(s, "CO2") == 0 and _lg(s, "H2O") == 0

    def pk0(r):
        return -(value(s.log_k_eq[r]) - math.log(1e3)) / LN10

    def shift(stoich):
        return sum(nu * _lg(s, j) for j, nu in stoich.items())

    rb = m.fs.rb[0]
    r7 = m.fs.rxn.reaction_R7
    ln_k7 = value(liquid_reactions.KHydration.log_k_eq(rb, r7, "R7", s.temperature))
    pk7_0 = -(ln_k7 + math.log(_c_w(s)) - math.log(1e3)) / LN10
    assert pk7_0 + shift({"H_+": 1, "HCO3_-": 1}) == pytest.approx(pKa7, abs=1.5e-3)
    for r, pk in (("R9", pKa9), ("R5", pKa5), ("R6", pKa6)):
        assert pk0(r) + shift(INHERENT[r]) == pytest.approx(pk, abs=1.5e-3), r


def test_water_activity(sit_csv):
    # Reference §3.1.5: ln a_w = -Phi sum(m_k) / 55.5084; (Phi - 1) sum(m_k) from Grenthe
    m = _model(sit_csv)
    s = m.fs.sb[0]
    _set(m, {"Na_+": 1000.0, "Q_2-": 500.0})
    rho = _c_w(s) * MW_W
    conc = {j: value(s.conc_mol_phase_comp_true["Liq", j]) for j in s.params.component_list}
    m_sum = sum(c for j, c in conc.items() if j != "H2O") / rho
    I_m = 0.5 * (conc["Na_+"] + 4 * conc["Q_2-"]) / rho
    A = value(s.sit_A) * 1e3**0.5
    t = 1 + 1.5 * math.sqrt(I_m)
    phi_m = -2 * A * LN10 / 1.5**3 * (t - 2 * math.log(t) - 1 / t)
    a_w = math.exp(-(m_sum + phi_m) / 55.5084)
    assert value(s.act_phase_comp_true["Liq", "H2O"]) == pytest.approx(a_w, rel=1e-5)
    assert value(s.sit_osmotic_coeff) == pytest.approx(1 + phi_m / m_sum, rel=1e-10)
    assert value(s.act_coeff_phase_comp_true["Liq", "H2O"]) == pytest.approx(
        math.exp(-phi_m / 55.5084), rel=1e-5
    )
    # Ideal limit: Phi -> 1 as I -> 0
    _set(m, {"Na_+": 1e-3, "Q_2-": 5e-4})
    assert value(s.sit_osmotic_coeff) == pytest.approx(1, abs=1e-3)
    ln_ideal = -value(s.sit_molality_sum) * MW_W
    ln_a_w = math.log(value(s.act_phase_comp_true["Liq", "H2O"]))
    assert ln_a_w / ln_ideal == pytest.approx(1, abs=1e-3)


def test_ionic_strength_range(sit_csv):
    m = _model(sit_csv)
    _set(m, {"Na_+": 1000.0, "Q_2-": 500.0})
    assert ionic_strength_in_range(m.fs.sb[0])
    _set(m, {"Na_+": 4000.0, "Q_2-": 2000.0})
    assert not ionic_strength_in_range(m.fs.sb[0])


@pytest.mark.parametrize("T", (298.15, 303.15))
def test_inherent_equilibria(sit_csv, T):
    # Reference §3.1.1: K_j = K_j,0 prod(gamma_R) / prod(gamma_P) at the solved state
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(sit_path=sit_csv))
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
    c = {j: value(sout.conc_mol_phase_comp_true["Liq", j]) for j in m.fs.liq.component_list}
    assert value(sout.sit_ionic_strength) > 1e3
    for r, stoich in INHERENT.items():
        ln_q = sum(nu * math.log(c[j]) for j, nu in stoich.items())
        shift = sum(nu * value(sout.log_gamma_sit["Liq", j]) for j, nu in stoich.items())
        assert ln_q == pytest.approx(value(sout.log_k_eq[r]) - shift, abs=1e-6), r
        assert abs(shift) > 0.1, r


def _k_eff(m: ConcreteModel, r: str, stoich: dict[str, int], ln_k0: float) -> float:
    """Effective equilibrium constant K_j = K_j,0 prod(gamma_R) / prod(gamma_P)."""
    s = m.fs.sb[0]
    lg = sum(-nu * value(s.log_gamma_sit["Liq", j]) for j, nu in stoich.items())
    return math.exp(ln_k0 + lg)


def _set_equilibrium(m: ConcreteModel) -> None:
    """Fix flows to a composition at equilibrium on activities, iterating on gamma."""
    s = m.fs.sb[0]
    rb = m.fs.rb[0]
    _set(m, {"Na_+": 500.0, "Q_2-": 200.0, "Q": 100.0})
    for _ in range(30):
        K = {}
        for r, st in RATE_REACTIONS.items():
            form = m.fs.rxn.config.rate_reactions[r].rate_form
            ln_k0 = value(form.log_k_eq(rb, getattr(m.fs.rxn, "reaction_" + r), r, s.temperature))
            K[r] = _k_eff(m, r, st, ln_k0)
        ka = {r: _k_eff(m, r, st, value(s.log_k_eq[r])) for r, st in INHERENT.items()}
        c_w = _c_w(s)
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
        c.update({"O2": 0.2, "Na_+": 500.0, "X": 100.0})
        I_old = value(s.sit_ionic_strength)
        _set(m, c)
        if abs(value(s.sit_ionic_strength) / I_old - 1) < 1e-14:
            break


def _terms(m: ConcreteModel, r: str) -> tuple[float, float]:
    """Return (r_j, k_f times the forward concentration product)."""
    s = m.fs.sb[0]
    rb = m.fs.rb[0]
    fwd = 1.0
    for j, nu in RATE_REACTIONS[r].items():
        if nu < 0:
            fwd *= value(s.conc_mol_phase_comp_true["Liq", j]) ** -nu
    return value(rb.reaction_rate[r]), value(rb.k_rxn[r]) * fwd


@pytest.mark.parametrize("T", (298.15, 303.15))
def test_zero_rate_at_equilibrium(sit_csv, T):
    # Reference §3.1.1: r_j = 0 at k'_f / k'_b = K_j
    m = _model(sit_csv, T)
    _set_equilibrium(m)
    assert value(m.fs.sb[0].sit_ionic_strength) > 1e3
    for r in RATE_REACTIONS:
        rate, fwd = _terms(m, r)
        assert abs(rate) <= (1e-12 if r in ("R13", "R14") else 1e-6 * fwd), r


def _rate_sit(m: ConcreteModel, r: str, k_cap: float | None = None) -> float:
    """r_j = (k_f / gamma_TS)(prod a_R - prod a_P / K_j,0) (§3.1.1), optionally with
    k'_f capped at k_cap."""
    s = m.fs.sb[0]
    rb = m.fs.rb[0]
    form = m.fs.rxn.config.rate_reactions[r].rate_form
    K0 = value(form.k_eq(rb, getattr(m.fs.rxn, "reaction_" + r), r, s.temperature))
    a = {
        j: value(s.conc_mol_phase_comp_true["Liq", j] * 10 ** (s.log_gamma_sit["Liq", j] / LN10))
        for j in RATE_REACTIONS[r]
    }
    z = {j: getattr(s.params.get_component(j).config, "charge", None) or 0 for j in a}
    z_ts = sum(-nu * z[j] for j, nu in RATE_REACTIONS[r].items() if nu < 0)
    g_ts = 10 ** (-(z_ts**2) * value(s.sit_dh))
    fwd = math.prod(a[j] ** -nu for j, nu in RATE_REACTIONS[r].items() if nu < 0)
    bwd = math.prod(a[j] ** nu for j, nu in RATE_REACTIONS[r].items() if nu > 0)
    k_f = value(rb.k_rxn[r])
    g_r = math.prod(10 ** (-nu * _lg(s, j)) for j, nu in RATE_REACTIONS[r].items() if nu < 0)
    k_eff = k_f / g_ts * g_r
    scale = 1.0 if k_cap is None else min(k_eff, max(k_f, k_cap)) / k_eff
    return scale * k_f / g_ts * (fwd - bwd / K0)


def test_rate_on_activities(sit_csv):
    # Reference §3.1.1, at a composition away from equilibrium
    m = _model(sit_csv)
    c = {j: 10.0 * (n + 1) for n, j in enumerate(m.fs.liq.component_list) if j != "H2O"}
    c["Na_+"] = 1000.0
    _set(m, c)
    for r in RATE_REACTIONS:
        rate = value(m.fs.rb[0].reaction_rate[r])
        assert abs(rate) > 1e-6, r
        assert rate == pytest.approx(_rate_sit(m, r), rel=1e-6), r


@pytest.mark.parametrize("k_D", (1e3, 1e9))
def test_diffusion_cap(tmp_path, sit_csv, k_D):
    # Reference §3.1.1 (verdox k_D): k'_f <= max(k_f, k_D). With z_Q = -2, R1 (Q2- + Q4-,
    # z_TS = -6) has k'_1f / k_1f = 10^(16 D)
    liq = _csv(DEFAULT_PARAMETERS, tmp_path / "liq.csv", z_Q=-2)
    rxn = _csv(liquid_reactions.DEFAULT_PARAMETERS, tmp_path / "rxn.csv", k_D=k_D)
    m = _model(sit_csv, liq_path=liq, rxn_path=rxn)
    _set(m, {"Na_+": 3000.0, "Q": 100.0, "Q_2-": 200.0, "Q_-": 1.0})
    s = m.fs.sb[0]
    k_eff = 1e2 * 10 ** (16 * value(s.sit_dh))
    assert k_eff > 1e4
    assert value(m.fs.rb[0].reaction_rate["R1"]) == pytest.approx(
        _rate_sit(m, "R1", k_cap=k_D), rel=1e-4
    )
