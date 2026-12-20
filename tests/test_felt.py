"""Tests for the felt geometry and fiber-film mass transfer (echem_cc.mass_transfer.felt)."""

import pytest
from pyomo.environ import ConcreteModel, Param, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_equivalent

from echem_cc.mass_transfer import felt

U = pyunits

# Inputs (SI): verdox_stack default felt and cell; per-cell flow 5e-6 m3 s-1 (1 + 5) / 5
Z = 0.00475  # m
EPS = 0.3
A_ELEC = 3.29e4  # m2 m-3
W = 0.27386  # m
FLOW = 6e-6  # m3 s-1
D_FIBER = 5e-6  # m
RHO = 997.0  # kg m-3
MU = 8.9e-4  # Pa s
D_Q = 7.5e-10  # m2 s-1
RHO_LYTE = 1.15  # ohm m

# Hand calculations from the formulas with the inputs above
B = 3.325e-3  # m, 0.00475 * 0.7
A_V = 4.7e4  # m-1, 32900 / 0.7
A_CS = 9.105845e-4  # m2, 3.325e-3 * 0.27386
V = 6.589174316e-3  # m s-1, 6e-6 / 9.105845e-4
RE = 3.690677974e-2  # 997 * V * 5e-6 / 8.9e-4
SC = 1190.237379  # 8.9e-4 / (997 * 7.5e-10)
SH = 1.799509552  # 1.17 * RE^0.585 * SC^(1/3)
DELTA = 2.778534849e-6  # m, 5e-6 / SH
KAPPA = 0.8695652174  # S m-1, 1 / 1.15

REL = 1e-9


@pytest.fixture
def q() -> dict:
    """Return the inputs as Pyomo quantities, in non-SI units where it tests conversion."""
    return {
        "z": Z * 1e3 * U.mm,
        "eps": EPS * U.dimensionless,
        "a_elec": A_ELEC * U.m**2 / U.m**3,
        "w": W * 100 * U.cm,
        "flow": FLOW * 1e3 * U.L / U.s,
        "d": D_FIBER * 1e6 * U.um,
        "rho": RHO * U.kg / U.m**3,
        "mu": MU * U.Pa * U.s,
        "D": D_Q * U.m**2 / U.s,
        "rho_lyte": RHO_LYTE * U.ohm * U.m,
    }


def test_parameters_csv():
    """The default CSV gives the four felt parameters in SI units."""
    p = felt.felt_parameters()
    assert set(p) == {"z", "a_elec", "D_fiber", "rho_lyte"}
    assert_units_equivalent(p["z"], U.m)
    assert_units_equivalent(p["a_elec"], U.m**-1)
    assert_units_equivalent(p["D_fiber"], U.m)
    assert_units_equivalent(p["rho_lyte"], U.ohm * U.m)
    assert value(p["z"]) == pytest.approx(Z, rel=1e-15)


def test_geometry_values_and_units(q):
    """b, a_v, A_CS and v match the hand values, with SI units, from non-SI inputs."""
    b = felt.felt_thickness(q["z"], q["eps"])
    a_v = felt.area_per_volume(q["a_elec"], q["eps"])
    a_cs = felt.cross_section(q["z"], q["eps"], q["w"])
    v = felt.superficial_velocity(q["flow"], a_cs)
    for x, ref, u in ((b, B, U.m), (a_v, A_V, U.m**-1), (a_cs, A_CS, U.m**2), (v, V, U.m / U.s)):
        assert_units_equivalent(x, u)
        assert value(x) == pytest.approx(ref, rel=REL)


def test_film_values_and_units(q):
    """Re, Sc, Sh are dimensionless; δ and κ match the hand values with SI units."""
    re = felt.reynolds(V * U.m / U.s, q["d"], q["rho"], q["mu"])
    sc = felt.schmidt(q["mu"], q["rho"], q["D"])
    sh = felt.sherwood(re, sc)
    delta = felt.film_thickness(q["d"], sh)
    kappa = felt.conductivity(q["rho_lyte"])
    for x, ref in ((re, RE), (sc, SC), (sh, SH)):
        assert_units_equivalent(x, U.dimensionless)
        assert value(x) == pytest.approx(ref, rel=REL)
    assert_units_equivalent(delta, U.m)
    assert value(delta) == pytest.approx(DELTA, rel=REL)
    assert_units_equivalent(kappa, U.S / U.m)
    assert value(kappa) == pytest.approx(KAPPA, rel=REL)


def test_float_inputs_give_floats():
    """Float inputs, taken as SI, give floats equal to the hand values."""
    a_cs = felt.cross_section(Z, EPS, W)
    out = {
        "b": (felt.felt_thickness(Z, EPS), B),
        "a_v": (felt.area_per_volume(A_ELEC, EPS), A_V),
        "A_CS": (a_cs, A_CS),
        "v": (felt.superficial_velocity(FLOW, a_cs), V),
        "Re": (felt.reynolds(V, D_FIBER, RHO, MU), RE),
        "Sc": (felt.schmidt(MU, RHO, D_Q), SC),
        "Sh": (felt.sherwood(RE, SC), SH),
        "delta": (felt.film_thickness(D_FIBER, SH), DELTA),
        "kappa": (felt.conductivity(RHO_LYTE), KAPPA),
    }
    for name, (x, ref) in out.items():
        assert isinstance(x, float), name
        assert x == pytest.approx(ref, rel=REL), name


def test_float_and_pyomo_agree(q):
    """The same quantities as floats (SI) and as Pyomo Params give the same value."""
    m = ConcreteModel()
    m.z = Param(initialize=Z, units=U.m)
    m.eps = Param(initialize=EPS, units=U.dimensionless)
    m.w = Param(initialize=W, units=U.m)
    m.flow = Param(initialize=FLOW, units=U.m**3 / U.s, mutable=True)
    a_cs_p = felt.cross_section(m.z, m.eps, m.w)
    a_cs_f = felt.cross_section(Z, EPS, W)
    v_p = felt.superficial_velocity(m.flow, a_cs_p)
    v_f = felt.superficial_velocity(FLOW, a_cs_f)
    assert value(a_cs_p) == pytest.approx(a_cs_f, rel=1e-14)
    assert value(v_p) == pytest.approx(v_f, rel=1e-14)
    sh_p = felt.sherwood(felt.reynolds(v_p, q["d"], q["rho"], q["mu"]), SC)
    sh_f = felt.sherwood(felt.reynolds(v_f, D_FIBER, RHO, MU), SC)
    assert value(sh_p) == pytest.approx(sh_f, rel=1e-14)


@pytest.mark.parametrize("eps", [-0.1, 1.0, 1.5])
def test_compression_out_of_range(eps):
    """elec_comp outside [0, 1) raises ValueError, as a float or a Pyomo quantity."""
    with pytest.raises(ValueError, match="elec_comp"):
        felt.felt_thickness(Z, eps)
    with pytest.raises(ValueError, match="elec_comp"):
        felt.area_per_volume(A_ELEC * U.m**-1, eps * U.dimensionless)
