"""Tests for the packing correlations and the enhancement factor (verdox_pilot reference §4,
§4.2, §5.1)."""

import math
from pathlib import Path

import pytest
from idaes.core import FlowsheetBlock
from idaes.core.solvers import get_solver
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, TerminationCondition, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_equivalent

from echem_cc.mass_transfer import enhancement, packing
from echem_cc.mass_transfer.enhancement import (
    CLIP_EPS,
    enhancement_factor,
    pseudo_first_order_constant,
)
from echem_cc.properties.liquid import DEFAULT_SIT_PARAMETERS, DensMolWater, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config

U = pyunits
LN10 = math.log(10)

# verdox_pilot default absorber (reference §8.3, §12): column_par(p, "ABS", L_DOT) inputs
L_DOT = 5e-06  # m3 s-1
D_COL = 0.0508  # m
H_COL = 1.0  # m
P_BAR = 1.05
T = 298.15
R_VERDOX = 8.314
RHO = 997.047  # kg m-3
SIGMA = 0.07205996875  # N m-1
MU = 0.0008900166976443294  # Pa s
D8 = 1.91e-09  # m2 s-1
D16 = 2.42e-09
D_CO2_G = 1.651773361613813e-05  # m2 s-1 at 1 atm
D_O2_G = 2.0801506902170493e-05
MU_G = 1.8470116119506976e-05  # Pa s
U_G = 0.3  # m s-1

# verdox_pilot packing.mass_transfer() and holdup() outputs at these inputs
REF = {
    "u_L": 0.0024669065517374817,
    "f_L": 0.024297874255851844,
    "a_e": 147.62075524472883,
    "k_La": 0.010378030081354205,
    "k_L": 6.598963768388422e-05,
    "k_La_O2": 0.011681696656834112,
    "k_ya": 93.49664998684615,  # k_ya_coef u_G^0.62 at u_G = 0.3 m s-1
    "f_ya_O2": 1.1222049232471836,
}
HOLDUP_LOW = 0.009130824216884765  # holdup() at L_DOT = 1e-6 m3 s-1 (Re_L < 5), f_L_MIN = 0


@pytest.fixture
def par():
    return packing.packing_parameters()


@pytest.fixture
def liq():
    """Liquid properties as Pyomo quantities."""
    u_L = L_DOT / (math.pi * D_COL**2 / 4) * U.m / U.s
    return {
        "u_L": u_L,
        "rho_L": RHO * U.kg / U.m**3,
        "sigma": SIGMA * U.N / U.m,
        "mu_L": MU * U.Pa * U.s,
        "H": H_COL * U.m,
    }


def _gas(D_1atm: float) -> dict:
    """Gas properties at the column P (reference §4: D ~ 1/P; ρ_G = 1e5 P / (R T))."""
    return {
        "u_G": U_G * U.m / U.s,
        "D_G": D_1atm * 1.01325 / P_BAR * U.m**2 / U.s,
        "mu_G": MU_G * U.Pa * U.s,
        "dens_mol_G": 1e5 * P_BAR / (R_VERDOX * T) * U.mol / U.m**3,
    }


def test_parameters(par):
    assert value(par["a"]) == 200
    assert value(par["alpha_pack"]) == 0.79
    assert_units_equivalent(par["a"], U.m**-1)
    assert_units_equivalent(par["alpha_pack"], U.rad)


def test_liquid_side(par, liq):
    # Reference §4 (Song 2018 eqs 9, 12b) against verdox mass_transfer()
    assert value(liq["u_L"]) == pytest.approx(REF["u_L"], rel=1e-12)
    a_e = packing.effective_area(par["a"], liq["u_L"], liq["rho_L"], liq["sigma"])
    k_L = packing.liquid_film_coefficient(
        liq["u_L"], D8 * U.m**2 / U.s, liq["mu_L"], liq["rho_L"], par["a"], liq["H"]
    )
    args = (liq["u_L"], D8 * U.m**2 / U.s, liq["mu_L"], liq["rho_L"], liq["sigma"])
    k_La = packing.liquid_film_coefficient_area(*args, par["a"], liq["H"])
    assert value(a_e) == pytest.approx(REF["a_e"], rel=1e-12)
    assert value(k_L) == pytest.approx(REF["k_L"], rel=1e-12)
    assert value(k_La) == pytest.approx(REF["k_La"], rel=1e-12)
    assert_units_equivalent(a_e, U.m**-1)
    assert_units_equivalent(k_L, U.m / U.s)
    assert_units_equivalent(k_La, U.s**-1)


def test_gas_side(par, liq):
    # Reference §4 (Song 2018 eqs 9, 13b) against verdox mass_transfer()
    args = (liq["u_L"], _gas(D_CO2_G)["u_G"], par["a"], par["alpha_pack"])
    args += (liq["rho_L"], liq["sigma"])
    g = _gas(D_CO2_G)
    k_ya = packing.gas_film_coefficient_area(*args, g["D_G"], g["mu_G"], g["dens_mol_G"])
    assert value(k_ya) == pytest.approx(REF["k_ya"], rel=1e-12)
    assert_units_equivalent(k_ya, U.mol / U.m**3 / U.s)


def test_oxygen(par, liq):
    # Reference §4.2: the O2 coefficients scale with D^0.5
    D_O2 = D16 * U.m**2 / U.s
    k_La = packing.liquid_film_coefficient_area(
        liq["u_L"], D_O2, liq["mu_L"], liq["rho_L"], liq["sigma"], par["a"], liq["H"]
    )
    assert value(k_La) == pytest.approx(REF["k_La_O2"], rel=1e-12)
    args = (liq["u_L"], U_G * U.m / U.s, par["a"], par["alpha_pack"], liq["rho_L"], liq["sigma"])
    k_ya = {
        D: packing.gas_film_coefficient_area(
            *args, _gas(D)["D_G"], _gas(D)["mu_G"], _gas(D)["dens_mol_G"]
        )
        for D in (D_CO2_G, D_O2_G)
    }
    assert value(k_ya[D_O2_G] / k_ya[D_CO2_G]) == pytest.approx(REF["f_ya_O2"], rel=1e-12)


def test_overall_coefficient():
    # Reference §4: resistances in series; H MW / (1000 ρ P) = K_pc / P
    k_ya = 50.0 * U.mol / U.m**3 / U.s
    k_La = 0.01 / U.s
    H_bar, MW_g = 1629.0, 18.02
    k_pc = H_bar * 1e5 * MW_g * 1e-3 / RHO * U.Pa * U.m**3 / U.mol
    P = P_BAR * 1e5 * U.Pa
    for E in (1.0, 20.0):
        K = packing.overall_coefficient_area(k_ya, k_La, k_pc, P, E)
        ref = 1 / (1 / 50.0 + H_bar * MW_g / (1000 * RHO * P_BAR * 0.01 * E))
        assert value(K) == pytest.approx(ref, rel=1e-12)
        assert_units_equivalent(K, U.mol / U.m**3 / U.s)


def test_holdup(par, liq):
    # Reference §4 (Billet and Schultes 1999 eqs 41-43) against verdox holdup()
    args = (liq["mu_L"], liq["rho_L"], par["a"], par["C_h"])
    f_L = packing.holdup(liq["u_L"], *args, par["f_L_MIN"])
    assert value(f_L) == pytest.approx(REF["f_L"], rel=1e-12)
    u_low = 1e-6 / (math.pi * D_COL**2 / 4) * U.m / U.s
    assert value(packing.holdup(u_low, *args, 0.0)) == pytest.approx(HOLDUP_LOW, rel=1e-12)
    assert value(packing.holdup(u_low, *args, par["f_L_MIN"])) == 0.02


@pytest.mark.parametrize("Ha", (2.0, 23.0, 500.0))
def test_enhancement_is_hatta(Ha):
    # Reference §5.1: E = 1/λ = sqrt(D k_eff) / k_L inside the limits
    D, k_L = D8 * U.m**2 / U.s, REF["k_L"] * U.m / U.s
    k_eff = (Ha * REF["k_L"]) ** 2 / D8 / U.s
    E = enhancement_factor(D, k_eff, k_L)
    assert value(E) == pytest.approx(Ha, rel=CLIP_EPS / 2)
    assert_units_equivalent(E, U.dimensionless)


@pytest.mark.parametrize("Ha, E_lim", ((1e-3, 1.0), (0.5, 1.0), (1e5, 1e4)))
def test_enhancement_limits(Ha, E_lim):
    # Reference §5.1: 1e-4 <= λ <= 1, so 1 <= E <= 1e4; E -> 1 for slow reactions
    D, k_L = D8 * U.m**2 / U.s, REF["k_L"] * U.m / U.s
    k_eff = (Ha * REF["k_L"]) ** 2 / D8 / U.s
    E = enhancement_factor(D, k_eff, k_L)
    assert value(E) == pytest.approx(E_lim, rel=CLIP_EPS / 2)


def _model(sit_path: Path | None) -> ConcreteModel:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(sit_path=sit_path))
    m.fs.rxn = GenericReactionParameterBlock(property_package=m.fs.liq, **liquid_reaction_config())
    m.fs.sb = m.fs.liq.build_state_block([0], defined_state=True)
    m.fs.rb = m.fs.rxn.build_reaction_block([0], state_block=m.fs.sb, has_equilibrium=False)
    s = m.fs.sb[0]
    s.temperature.fix(T)
    s.pressure.fix(101325)
    for n, j in enumerate(s.flow_mol_comp):
        s.flow_mol_comp[j].fix(1e-3 * 10.0 * (n + 1))
    s.flow_mol_comp["Na_+"].fix(1.0)
    c_w = value(DensMolWater.return_expression(s, s.params.H2O, s.temperature))
    s.flow_mol_comp["H2O"].fix(c_w * 1e-3)
    s.log_k_eq  # noqa: B018
    m.fs.rb[0].reaction_rate  # noqa: B018
    m.fs.sb.initialize()
    res = get_solver().solve(m)
    assert res.solver.termination_condition == TerminationCondition.optimal
    return m


@pytest.fixture
def sit_csv(tmp_path):
    rows = []
    for line in DEFAULT_SIT_PARAMETERS.read_text().splitlines():
        if line.split(",", 1)[0] == "SIT":
            parts = line.split(",")
            parts[1] = "1"
            line = ",".join(parts)
        rows.append(line)
    path = tmp_path / "sit.csv"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_k_eff_ideal():
    # Reference §5.1: k_eff = k11f [Q2-] + k8f [OH-] + k7f [H2O] with SIT = 0
    m = _model(None)
    s, rb = m.fs.sb[0], m.fs.rb[0]
    c = s.conc_mol_phase_comp_true
    ref = sum(value(rb.k_rxn[r] * c["Liq", j]) for r, j in enhancement.K_EFF_TERMS.items())
    k_eff = pseudo_first_order_constant(rb)
    assert value(k_eff) == pytest.approx(ref, rel=1e-12)
    assert_units_equivalent(k_eff, U.s**-1)


def test_k_eff_sit(sit_csv):
    # Reference §3.1.1, §5.1: k'_f = (k_f / γ_TS) Π_R γ_i, log10 γ_TS = -z_TS^2 D
    m = _model(sit_csv)
    s, rb = m.fs.sb[0], m.fs.rb[0]
    c = s.conc_mol_phase_comp_true
    g_ts = {"R11": 10 ** (-4 * value(s.sit_dh)), "R8": 10 ** (-value(s.sit_dh)), "R7": 1.0}
    ref = 0.0
    for r, j in enhancement.K_EFF_TERMS.items():
        g_r = math.exp(value(s.log_gamma_sit["Liq", j] + s.log_gamma_sit["Liq", "CO2"]))
        ref += value(rb.k_rxn[r]) / g_ts[r] * g_r * value(c["Liq", j])
    assert value(s.sit_dh) > 0.1
    # rel 1e-8: the smooth k_D cap (CAP_EPS) shifts k'_f far below k_D by ~1e-10
    assert value(pseudo_first_order_constant(rb)) == pytest.approx(ref, rel=1e-8)
