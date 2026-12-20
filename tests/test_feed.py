"""Tests for the feed equilibration (echem_cc.properties.feed)."""

import math

import pytest
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, value
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_equivalent

from echem_cc.properties import feed
from echem_cc.properties.liquid import (
    DEFAULT_SIT_PARAMETERS,
    FAST_REACTIONS,
    INHERENT,
    charges,
    liquid_config,
)
from echem_cc.properties.liquid_reactions import RATE_REACTIONS, liquid_reaction_config
from echem_cc.properties.parameters import read_parameters

U = pyunits
T = 298.15

# Independent values at 25 C
RHO_W = 997.047  # kg m-3, CRC 6-7
MW_W = 0.018015268  # kg mol-1
H_CO2 = 1629e5  # Pa, mole-fraction basis, liquid CSV at T_ref
PKW = 13.995  # CRC 5-77
P_SAT = 3169.9  # Pa, CRC 6-5

QUINONES = ["Q", "Q_-", "Q_2-", "QH", "QH_-", "QH2"]
QUINONES += ["Q(CO2)_2-", "Q(CO2)2_2-", "Q(CO2)_-", "Q(CO2)2_-"]
ELECTRONS = {"Q_-": 1, "Q_2-": 2, "QH": 1, "QH_-": 2, "QH2": 2}
ELECTRONS.update({"Q(CO2)_2-": 2, "Q(CO2)2_2-": 2, "Q(CO2)_-": 1, "Q(CO2)2_-": 1})
ALL_REACTIONS = {
    **{r: v[0] for r, v in INHERENT.items()},
    **{r: v[0] for r, v in FAST_REACTIONS.items()},
    **RATE_REACTIONS,
}


def _spec(**kw: float) -> dict:
    """Feed specification in SI floats; OX_US defaults."""
    spec = {"C_Q": 500.0, "pH_IN": 12.0, "SOC": 0.875, "P": 3e4}
    spec.update({"y_CO2": 1.0, "y_O2": 0.0, "RH": 0.0})
    spec.update(kw)
    return spec


@pytest.fixture(scope="module")
def pk() -> ConcreteModel:
    """Liquid property and reaction packages with the default CSVs."""
    m = ConcreteModel()
    m.liq = GenericParameterBlock(**liquid_config())
    m.rxn = GenericReactionParameterBlock(property_package=m.liq, **liquid_reaction_config())
    return m


@pytest.fixture(scope="module")
def feeds(pk) -> dict:
    """Initial and equilibrated compositions of both default feeds."""
    out = {}
    for name, spec in feed.feed_parameters().items():
        c0 = feed.initial_composition(pk.liq, spec, T)
        out[name] = (c0, feed.equilibrate_feed(pk.liq, pk.rxn, spec, T))
    return out


def _log_k(pk: ConcreteModel) -> dict[str, float]:
    """ln K of every reaction R1--R14 at T from the packages."""
    sm = feed._state_model(pk.liq, pk.rxn, T, 101325)
    s, rb = sm.sb[0], sm.rb[0]
    out = {r: value(s.log_k_eq[r]) for r in INHERENT}
    for r in RATE_REACTIONS:
        form = pk.rxn.config.rate_reactions[r].rate_form
        out[r] = value(form.log_k_eq(rb, getattr(pk.rxn, "reaction_" + r), r, s.temperature))
    return out


def test_feed_parameters():
    """The CSV gives both feeds with every key, in SI units."""
    p = feed.feed_parameters()
    assert set(p) == set(feed.FEEDS)
    for spec in p.values():
        assert set(spec) == set(feed.SPEC)
        assert_units_equivalent(spec["C_Q"], U.mol / U.m**3)
        assert_units_equivalent(spec["P"], U.Pa)
    assert value(p["OX_US"]["SOC"]) == 0.875
    assert value(p["RED_US"]["SOC"]) == 0.125


def test_invariants_of_every_reaction():
    """Each conserved amount is unchanged by every reaction R1--R14 (CO2 excluded)."""
    for q, coef in feed.INVARIANTS.items():
        for r, st in ALL_REACTIONS.items():
            assert sum(coef.get(j, 0) * nu for j, nu in st.items() if j != "CO2") == 0, (q, r)


def test_initial_composition(pk):
    """Initial composition from the formulas with independent 25 C values."""
    c = feed.initial_composition(pk.liq, _spec(), T)
    assert c["Q"] == pytest.approx(62.5, rel=1e-14)
    assert c["Q_2-"] == pytest.approx(437.5, rel=1e-14)
    assert c["H_+"] == pytest.approx(1e-9, rel=1e-14)
    assert c["OH_-"] == pytest.approx(10 ** (3 - PKW + 12), rel=1e-2)
    assert c["CO2"] == pytest.approx(3e4 * RHO_W / (H_CO2 * MW_W), rel=1e-5)
    assert c["H2O"] == pytest.approx(RHO_W / MW_W, rel=1e-5)
    assert c["O2"] == 0
    assert c["Na_+"] == pytest.approx(875 + c["OH_-"] - 1e-9, rel=1e-14)
    for j in ("QH", "HCO3_-", "Q(CO2)_2-"):
        assert c[j] == 0


def test_initial_composition_humidity(pk):
    """RH dilutes the gas: c = y_dry (1 - RH p_sat/P) P / K_pc."""
    dry = feed.initial_composition(pk.liq, _spec(P=1e4), T)
    wet = feed.initial_composition(pk.liq, _spec(P=1e4, RH=1.0), T)
    assert wet["CO2"] / dry["CO2"] == pytest.approx(1 - P_SAT / 1e4, rel=2e-3)


def test_initial_composition_supporting_electrolyte(pk):
    """C_SE adds X and -z_X C_SE of Na+ (z_X = -2)."""
    c0 = feed.initial_composition(pk.liq, _spec(), T, C_SE=0.0)
    c = feed.initial_composition(pk.liq, _spec(), T, C_SE=100 * U.mol / U.m**3)
    assert c["X"] == pytest.approx(100, rel=1e-14)
    assert c["Na_+"] - c0["Na_+"] == pytest.approx(200, rel=1e-12)


@pytest.mark.parametrize(
    ("kw", "err", "match"),
    [
        ({"SOC": 1.2}, ValueError, "SOC"),
        ({"P": 3000.0, "RH": 1.0}, ValueError, "water vapor"),
        ({"pH_IN": 0.0, "SOC": 0.0}, ValueError, "Na\\+"),
    ],
)
def test_initial_composition_errors(pk, kw, err, match):
    """Out-of-range specifications raise."""
    with pytest.raises(err, match=match):
        feed.initial_composition(pk.liq, _spec(**kw), T)


def test_missing_key(pk):
    """A specification without a key of SPEC raises KeyError."""
    spec = _spec()
    del spec["RH"]
    with pytest.raises(KeyError, match="RH"):
        feed.initial_composition(pk.liq, spec, T)


def test_sit_not_implemented(tmp_path):
    """SIT = 1 raises NotImplementedError."""
    text = DEFAULT_SIT_PARAMETERS.read_text().replace("\nSIT,0,", "\nSIT,1,")
    path = tmp_path / "sit.csv"
    path.write_text(text)
    m = ConcreteModel()
    m.liq = GenericParameterBlock(**liquid_config(sit_path=path))
    with pytest.raises(NotImplementedError):
        feed.initial_composition(m.liq, _spec(), T)


@pytest.mark.parametrize("name", feed.FEEDS)
def test_equilibrium_quotients(pk, feeds, name):
    """Every reaction R1--R14, the dependent ones included, is at its K."""
    _, c = feeds[name]
    log_k = _log_k(pk)
    for r, st in ALL_REACTIONS.items():
        if r not in log_k:
            continue
        q = sum(nu * math.log(c[j]) for j, nu in st.items())
        assert q == pytest.approx(log_k[r], abs=1e-8), r


@pytest.mark.parametrize("name", feed.FEEDS)
def test_conserved(pk, feeds, name):
    """Quinone, electrons (so SOC), Na+ and electroneutrality keep their initial values.

    Amounts per initial volume are c V/V_0, with V/V_0 = [Na+]_0/[Na+] (Na+ is inert).
    """
    c0, c = feeds[name]
    ratio = c0["Na_+"] / c["Na_+"]
    assert ratio < 1  # water is consumed
    n_q = sum(c[j] for j in QUINONES) * ratio
    n_e = sum(w * c[j] for j, w in ELECTRONS.items()) * ratio
    assert n_q == pytest.approx(500, rel=1e-10)
    assert n_e / (2 * n_q) == pytest.approx(c0["Q_2-"] / 500, rel=1e-10)
    for q, coef in feed.INVARIANTS.items():
        n0 = sum(w * c0[j] for j, w in coef.items())
        n = sum(w * c[j] for j, w in coef.items()) * ratio
        assert n == pytest.approx(n0, abs=1e-9 * max(abs(n0), 500)), q
    z = charges(read_parameters(feed.DEFAULT_PARAMETERS.parent / "liquid_parameters.csv"))
    assert sum(z[j] * c[j] for j in c) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("name", feed.FEEDS)
def test_gas_held(feeds, name):
    """CO2 and O2 keep their values in equilibrium with the gas; H2O is C_H2O."""
    c0, c = feeds[name]
    assert c["CO2"] == pytest.approx(c0["CO2"], rel=1e-10)
    assert c["O2"] == 0
    assert c["X"] == 0
    assert c["H2O"] == pytest.approx(c0["H2O"], rel=1e-12)


def test_oxygen_and_electrolyte(pk):
    """With O2 in the gas and C_SE > 0, O2 stays at Henry and X keeps its amount."""
    spec = _spec(y_CO2=0.5, y_O2=0.2)
    c0 = feed.initial_composition(pk.liq, spec, T, C_SE=50.0)
    c = feed.equilibrate_feed(pk.liq, pk.rxn, spec, T, C_SE=50.0)
    assert c0["O2"] > 0
    assert c["O2"] == pytest.approx(c0["O2"], rel=1e-12)
    assert c["X"] * c0["Na_+"] / c["Na_+"] == pytest.approx(50, rel=1e-10)


def test_fixed_volume_mapping(pk, feeds):
    """At fixed volume (verdox_stack), every species but H+ and CO2 is lower by [H2O]/C_H2O.

    Scaling all species but H+ and CO2 by one factor leaves every quotient and conserved
    amount unchanged (up to H+ in n_P), so the two conventions differ only by it.
    """
    c0, c = feeds["OX_US"]
    stoich = feed._stoichiometry(pk.liq, pk.rxn)
    log_k = {r: v for r, v in _log_k(pk).items() if r in stoich}
    cv, ratio = feed.solve_equilibrium(c0, log_k, stoich, c0["H2O"], fixed_volume=True)
    assert ratio == 1
    f = cv["H2O"] / c0["H2O"]
    assert f < 1
    for j in cv:
        expected = cv[j] if j in ("H_+", "CO2") else cv[j] / f
        assert c[j] == pytest.approx(expected, rel=1e-8), j
