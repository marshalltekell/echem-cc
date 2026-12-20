r"""Liquid feeds equilibrated with a gas, before electrochemistry (verdox_pilot reference Sec. 9.1).

Reproduces verdox_stack ``feed.initial_composition`` and ``equilibration.equilibrate`` for the
oxidation and reduction feeds upstream of the cell, OX_US and RED_US, in the volume convention
of the liquid package (:mod:`echem_cc.properties.liquid`): solutes take no volume, so
[H2O] = C_H2O(T) and the volume of a batch follows its water. verdox_stack keeps the volume
fixed and lets [H2O] fall as water reacts.

Initial composition (:func:`initial_composition`; verdox_stack ``initial_composition``):

.. math::

   [\mathrm{Q^{2-}}] = \mathrm{SOC}\,C_Q, \qquad [\mathrm{Q}] = (1 - \mathrm{SOC})\,C_Q,
   \qquad [\mathrm{H_2O}] = C_\mathrm{H_2O}

.. math::

   [\mathrm{H^+}] = 10^{3 - \mathrm{pH_{IN}}}\ \mathrm{mol\,m^{-3}}, \qquad
   [\mathrm{OH^-}] = \frac{K_{10}}{C_\mathrm{H_2O}}\frac{C_\mathrm{H_2O}}{[\mathrm{H^+}]}

.. math::

   c_g = \frac{y_g P}{K_{pc,g}}, \qquad y_g = y_{g,\mathrm{dry}}(1 - y_W), \qquad
   y_W = \frac{\mathrm{RH}\,p_\mathrm{sat}(T)}{P} \qquad (g = \mathrm{CO_2, O_2})

.. math::

   [\mathrm{Na^+}] = -\sum_{i \ne \mathrm{Na^+}, X} z_i c_i - z_X C_\mathrm{SE}, \qquad
   [X] = C_\mathrm{SE}

with K_pc the Henry's constant of the liquid package (p = K_pc c) and p_sat its water vapor
pressure. All other species are absent.

Equilibrium (:func:`equilibrate_feed`): the batch reacts with dissolved CO2 and O2 held at
the gas values, no electron transfer and no water exchange with the gas. With CO2 held and
O2, Na+ and X inert, the 15 reacting species have 11 independent reactions,
:data:`EQUILIBRIA` (R1, R4--R7, R9--R14; the others are combinations of these), and four
conserved amounts, :data:`INVARIANTS`:

.. math::

   n_Q = \sum_{\text{quinones}} n_i, \qquad n_e = \sum_i n_{e,i}\,n_i, \qquad
   n_P = n_\mathrm{H^+} - n_\mathrm{OH^-} - n_\mathrm{HCO_3^-} - 2n_\mathrm{CO_3^{2-}}
   + n_\mathrm{QH} + n_\mathrm{QH^-} + 2n_\mathrm{QH_2}

.. math::

   n_W = n_\mathrm{H_2O} + n_\mathrm{OH^-} + n_\mathrm{HCO_3^-} + n_\mathrm{CO_3^{2-}}

n_P and n_W are the hydrogen and the oxygen not in CO2, recombined so that each holds no
water or no protons. Charge is n_P - n_e + z_Q n_Q, so electroneutrality and the state of
charge n_e/(2 n_Q) are kept. Na+ and X keep their amounts. Each reaction of
:data:`EQUILIBRIA` holds at its equilibrium constant from the liquid property and reaction
packages, on molar concentrations:

.. math:: \sum_i \nu_{ij}\ln c_i = \ln K_j

Only SIT = 0 (ideal activity) is implemented.
"""

import math
from numbers import Number
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
from pyomo.environ import ConcreteModel, Constraint, check_optimal_termination, value
from pyomo.environ import units as pyunits
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from scipy.optimize import root

from echem_cc.properties.liquid import (
    SOLVENT,
    DensMolWater,
    conc_supporting_electrolyte,
    scale_log_concentrations,
    sit_enabled,
)
from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "feed_parameters.csv"
"""Path: default feed parameter CSV."""

FEEDS = ("OX_US", "RED_US")
"""tuple of str: feed names, oxidation and reduction side upstream of the cell."""

SPEC = ("C_Q", "pH_IN", "SOC", "P", "y_CO2", "y_O2", "RH")
"""tuple of str: keys of a feed specification; see :func:`feed_parameters`."""

EQUILIBRIA = ("R1", "R4", "R5", "R6", "R7", "R9", "R10", "R11", "R12", "R13", "R14")
"""tuple of str: independent reactions held at equilibrium, inherent or rate."""

HELD = ("CO2", "O2")
"""tuple of str: dissolved gases held in equilibrium with the gas."""

INVARIANTS: dict[str, dict[str, int]] = {
    "quinone": {
        j: 1
        for j in (
            "Q",
            "Q_-",
            "Q_2-",
            "QH",
            "QH_-",
            "QH2",
            "Q(CO2)_2-",
            "Q(CO2)2_2-",
            "Q(CO2)_-",
            "Q(CO2)2_-",
        )
    },
    "electrons": {
        "Q_-": 1,
        "Q_2-": 2,
        "QH": 1,
        "QH_-": 2,
        "QH2": 2,
        "Q(CO2)_2-": 2,
        "Q(CO2)2_2-": 2,
        "Q(CO2)_-": 1,
        "Q(CO2)2_-": 1,
    },
    "protons": {"H_+": 1, "OH_-": -1, "HCO3_-": -1, "CO3_2-": -2, "QH": 1, "QH_-": 1, "QH2": 2},
    "water": {"H2O": 1, "OH_-": 1, "HCO3_-": 1, "CO3_2-": 1},
}
"""dict: conserved amount (n_Q, n_e, n_P, n_W) to the coefficient of each component."""

TRACE = 1e-12
"""float: concentration in the solve of a species absent from the feed (O2 with y_O2 = 0, X
with C_SE = 0), mol m^-3, above the mole-fraction floor of the state block; such species take
part in no reaction and are returned as 0."""

FLOW_BASIS = 1e-3
"""float: initial volumetric flow of the batch in the IPOPT solve, m^3 s^-1; amounts are flows
on this basis, within the flow bounds of the liquid package."""

_MASTERS = ("Q", "Q_-", "H_+", SOLVENT)
_PH_GUESSES = (None, 7.0, 10.0, 4.0, 13.0, 2.0)
_ROOT_TOL = 1e-12
_IPOPT_OPTIONS = {"bound_push": 1e-12, "mu_init": 1e-9, "tol": 1e-12}


def _si(x: Any, u: Any) -> float:
    """Return the SI value of x: x itself if a number, else x converted to units u."""
    if isinstance(x, Number):
        return float(x)
    return value(pyunits.convert(x, to_units=u))


def feed_parameters(path: str | PathLike | None = None) -> dict[str, dict[str, Any]]:
    """Read the feed specifications as Pyomo quantities.

    The CSV holds C_Q and pH_IN, common to the feeds, and SOC, P, y_CO2, y_O2 and RH of each
    feed with the feed name appended (``SOC_OX_US``).

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to dict of str to pyomo expression
        Feed name of :data:`FEEDS` to its specification, keyed by :data:`SPEC`: C_Q
        (mol m^-3), pH_IN, SOC (dimensionless), P (Pa), y_CO2, y_O2 (dry basis) and RH
        (dimensionless), each as ``value * units``.

    Raises
    ------
    KeyError
        If a parameter is missing from the CSV.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    out = {}
    for feed in FEEDS:
        spec = {}
        for k in SPEC:
            v, u = par[k] if k in ("C_Q", "pH_IN") else par[f"{k}_{feed}"]
            spec[k] = v * u
        out[feed] = spec
    return out


def _state_model(liquid: Any, reactions: Any | None, T: float, P: float) -> ConcreteModel:
    """Build a model with one liquid state block (inherent equilibria) and reaction block."""
    m = ConcreteModel()
    m.sb = liquid.build_state_block([0], defined_state=False)
    s = m.sb[0]
    s.temperature.fix(T)
    s.pressure.fix(P)
    for r in liquid.inherent_reaction_idx:
        calculate_variable_from_constraint(s.log_k_eq[r], s.log_k_eq_constraint[r])
    if reactions is not None:
        m.rb = reactions.build_reaction_block([0], state_block=m.sb, has_equilibrium=False)
    return m


def _initial(liquid: Any, m: ConcreteModel, spec: dict[str, Any], C_SE: float) -> dict[str, float]:
    """Initial composition (mol m^-3) from the properties of state block m.sb[0]."""
    s = m.sb[0]
    C_Q = _si(spec["C_Q"], pyunits.mol / pyunits.m**3)
    soc = _si(spec["SOC"], pyunits.dimensionless)
    P = _si(spec["P"], pyunits.Pa)
    p_w = _si(spec["RH"], pyunits.dimensionless) * value(s.pressure_sat_comp[SOLVENT])
    if P <= p_w:
        raise ValueError(f"P = {P:g} Pa: must be above that of the water vapor, {p_w:g} Pa")
    c_w = value(DensMolWater.return_expression(s, liquid.get_component(SOLVENT), s.temperature))
    c_h = 10 ** (3 - _si(spec["pH_IN"], pyunits.dimensionless))
    c = dict.fromkeys(liquid.component_list, 0.0)
    c["Q"] = (1 - soc) * C_Q
    c["Q_2-"] = soc * C_Q
    c[SOLVENT] = c_w
    c["H_+"] = c_h
    c["OH_-"] = math.exp(value(s.log_k_eq["R10"])) * c_w / c_h
    for g in HELD:
        y = _si(spec[f"y_{g}"], pyunits.dimensionless) * (1 - p_w / P)
        c[g] = y * P / value(s.henry["Liq", g])
    c["X"] = C_SE
    z = {j: getattr(liquid.get_component(j).config, "charge", None) or 0 for j in c}
    na = -sum(z[j] * c[j] for j in c if j != "Na_+")
    if na < 0:
        raise ValueError(f"the feed needs {na:g} mol m^-3 of Na+: check pH_IN, z_Q and C_SE")
    c["Na_+"] = na
    return c


def _check(liquid: Any, spec: dict[str, Any]) -> None:
    """Raise if SIT is on or the specification is incomplete or out of range."""
    if sit_enabled(liquid):
        raise NotImplementedError("feed equilibration is implemented for SIT = 0 only")
    missing = set(SPEC) - set(spec)
    if missing:
        raise KeyError(f"feed specification lacks {sorted(missing)}")
    soc = _si(spec["SOC"], pyunits.dimensionless)
    if not 0 <= soc <= 1:
        raise ValueError(f"SOC = {soc:g}: must be in [0, 1]")


def initial_composition(
    liquid: Any, spec: dict[str, Any], T: Any, C_SE: Any = None
) -> dict[str, float]:
    """Composition of a feed before its reactions (verdox_stack ``initial_composition``).

    See the module docstring for the equations.

    Parameters
    ----------
    liquid : GenericParameterBlock
        Liquid property package of :func:`~echem_cc.properties.liquid.liquid_config`.
    spec : dict of str to pyomo expression or float
        Feed specification, keyed by :data:`SPEC` as from :func:`feed_parameters`; floats are
        taken in SI units.
    T : pyomo expression or float
        Temperature, K.
    C_SE : pyomo expression or float, optional
        Supporting electrolyte anion concentration, mol m^-3; defaults to the liquid CSV value
        (:func:`~echem_cc.properties.liquid.conc_supporting_electrolyte`).

    Returns
    -------
    dict of str to float
        Concentration of every component of the liquid package, mol m^-3.

    Raises
    ------
    NotImplementedError
        If the liquid package uses SIT activity coefficients.
    KeyError
        If a key of :data:`SPEC` is missing.
    ValueError
        If SOC is outside [0, 1], P is not above the water vapor pressure, or Na+ would be
        negative.
    """
    _check(liquid, spec)
    C_SE = _si(conc_supporting_electrolyte() if C_SE is None else C_SE, pyunits.mol / pyunits.m**3)
    m = _state_model(liquid, None, _si(T, pyunits.K), _si(spec["P"], pyunits.Pa))
    return _initial(liquid, m, spec, C_SE)


def _stoichiometry(liquid: Any, reactions: Any) -> dict[str, dict[str, float]]:
    """Nonzero stoichiometry of each reaction of :data:`EQUILIBRIA`, inherent or rate."""
    out = {}
    for r in EQUILIBRIA:
        if r in liquid.inherent_reaction_idx:
            items = liquid.inherent_reaction_stoichiometry.items()
        else:
            items = reactions.rate_reaction_stoichiometry.items()
        out[r] = {j: nu for (rr, _, j), nu in items if rr == r and nu != 0}
    return out


def _log_k(m: ConcreteModel, liquid: Any, reactions: Any) -> dict[str, Any]:
    """ln K_j of each reaction of :data:`EQUILIBRIA` as a Pyomo expression of m."""
    s, rb = m.sb[0], m.rb[0]
    out = {}
    for r in EQUILIBRIA:
        if r in liquid.inherent_reaction_idx:
            out[r] = s.log_k_eq[r]
        else:
            form = reactions.config.rate_reactions[r].rate_form
            out[r] = form.log_k_eq(rb, getattr(reactions, "reaction_" + r), r, s.temperature)
    return out


def solve_equilibrium(
    c0: dict[str, float],
    log_k: dict[str, float],
    stoich: dict[str, dict[str, float]],
    C_H2O: float,
    fixed_volume: bool = False,
) -> tuple[dict[str, float], float]:
    r"""Solve the equilibria of :data:`EQUILIBRIA` with the conserved amounts of c0.

    The reacting species are written in terms of ``Q``, ``Q_-``, ``H_+`` and ``H2O`` through the 11
    equilibria, and the four :data:`INVARIANTS` are solved for these by Newton's method
    (``scipy.optimize.root``). CO2 keeps its value of c0. With ``fixed_volume`` False (the
    liquid package), [H2O] = C_H2O and the volume ratio V/V_0 is the fourth unknown; with
    True (verdox_stack), V = V_0 and [H2O] is.

    Parameters
    ----------
    c0 : dict of str to float
        Initial concentrations, mol m^-3, of at least the reacting species and CO2.
    log_k : dict of str to float
        ln K_j of each reaction, K_j in (mol m^-3)^Δν_j.
    stoich : dict of str to dict of str to float
        Nonzero stoichiometric coefficients of each reaction.
    C_H2O : float
        Neat-water concentration, mol m^-3.
    fixed_volume : bool, optional
        Keep the volume instead of [H2O]; default False.

    Returns
    -------
    c : dict of str to float
        Concentrations of the reacting species and CO2, mol m^-3.
    ratio : float
        Volume ratio V/V_0, dimensionless (1 with ``fixed_volume``).

    Raises
    ------
    RuntimeError
        If Newton's method does not converge from any starting point.
    """
    reacting = sorted({j for st in stoich.values() for j in st} - {"CO2"})
    others = [j for j in reacting if j not in _MASTERS]
    rx = list(stoich)
    nu = np.array([[stoich[r].get(j, 0) for j in reacting] for r in rx], dtype=float)
    i_m = [reacting.index(j) for j in _MASTERS]
    i_n = [reacting.index(j) for j in others]
    k = np.array([log_k[r] - stoich[r].get("CO2", 0) * np.log(c0["CO2"]) for r in rx])
    inv_n = np.linalg.inv(nu[:, i_n])
    a = np.array([[INVARIANTS[q].get(j, 0) for j in reacting] for q in INVARIANTS], dtype=float)
    a0 = a @ np.array([c0.get(j, 0.0) for j in reacting])
    scale = np.array([c0["Q"] + c0["Q_2-"]] * 3 + [C_H2O])

    def log_c(u: np.ndarray) -> tuple[np.ndarray, float]:
        x_m = np.array([u[0], u[1], u[2], u[3] if fixed_volume else np.log(C_H2O)])
        x = np.empty(len(reacting))
        x[i_m] = x_m
        x[i_n] = inv_n @ (k - nu[:, i_m] @ x_m)
        return x, 1.0 if fixed_volume else float(np.exp(u[3]))

    def residual(u: np.ndarray) -> np.ndarray:
        x, ratio = log_c(u)
        with np.errstate(over="ignore"):
            return (a @ np.exp(x) * ratio - a0) / scale

    c_q = c0["Q"] + c0["Q_2-"]
    x_q = np.log(max(c0["Q"], 1e-6 * c_q))
    x_qr = 0.5 * (log_k["R1"] + x_q + np.log(max(c0["Q_2-"], 1e-6 * c_q)))
    u3 = np.log(C_H2O) if fixed_volume else 0.0
    for ph in _PH_GUESSES:
        x_h = np.log(c0["H_+"]) if ph is None else (3 - ph) * np.log(10)
        sol = root(residual, np.array([x_q, x_qr, x_h, u3]), method="hybr", tol=_ROOT_TOL)
        if sol.success and np.max(np.abs(residual(sol.x))) < 1e-10:
            x, ratio = log_c(sol.x)
            c = dict(zip(reacting, np.exp(x), strict=True))
            c["CO2"] = c0["CO2"]
            return {j: float(v) for j, v in c.items()}, ratio
    raise RuntimeError("feed equilibrium did not converge")


def equilibrate_feed(
    liquid: Any,
    reactions: Any,
    spec: dict[str, Any],
    T: Any,
    C_SE: Any = None,
    solver: Any = None,
) -> dict[str, float]:
    """Composition of a feed at equilibrium with its gas (verdox_stack ``equilibrate``).

    The initial composition of :func:`initial_composition` is brought to the equilibrium of
    :data:`EQUILIBRIA` with the :data:`INVARIANTS` conserved and CO2 and O2 held at the gas
    values (module docstring). :func:`solve_equilibrium` gives the starting point; the final
    solve is IPOPT on a liquid state block and reaction block of the packages, with the
    inherent equilibria of the state block and ln K_j of the rate reactions as built by the
    reaction package.

    Parameters
    ----------
    liquid : GenericParameterBlock
        Liquid property package of :func:`~echem_cc.properties.liquid.liquid_config`.
    reactions : GenericReactionParameterBlock
        Liquid reaction package of
        :func:`~echem_cc.properties.liquid_reactions.liquid_reaction_config`.
    spec : dict of str to pyomo expression or float
        Feed specification, keyed by :data:`SPEC` as from :func:`feed_parameters`; floats are
        taken in SI units.
    T : pyomo expression or float
        Temperature, K.
    C_SE : pyomo expression or float, optional
        Supporting electrolyte anion concentration before the reactions, mol m^-3; defaults
        to the liquid CSV value.
    solver : optional
        Pyomo solver; defaults to IPOPT from ``idaes.core.solvers.get_solver``.

    Returns
    -------
    dict of str to float
        Concentration of every component of the liquid package, mol m^-3.

    Raises
    ------
    NotImplementedError
        If the liquid package uses SIT activity coefficients.
    KeyError
        If a key of :data:`SPEC` is missing.
    ValueError
        As :func:`initial_composition`.
    RuntimeError
        If the starting point or the IPOPT solve fails.
    """
    _check(liquid, spec)
    C_SE = _si(conc_supporting_electrolyte() if C_SE is None else C_SE, pyunits.mol / pyunits.m**3)
    m = _state_model(liquid, reactions, _si(T, pyunits.K), _si(spec["P"], pyunits.Pa))
    s = m.sb[0]
    c0 = _initial(liquid, m, spec, C_SE)
    c_w = c0[SOLVENT]
    stoich = _stoichiometry(liquid, reactions)
    log_k = _log_k(m, liquid, reactions)
    c, ratio = solve_equilibrium(c0, {r: value(e) for r, e in log_k.items()}, stoich, c_w)

    # Amounts as flows on FLOW_BASIS of initial feed
    u_flow = pyunits.mol / pyunits.s
    trace = {j for j in ("O2", "X") if c0[j] == 0}
    n = {j: c[j] * ratio * FLOW_BASIS for j in c}
    n["O2"] = (TRACE if "O2" in trace else c0["O2"]) * ratio * FLOW_BASIS
    n["Na_+"] = c0["Na_+"] * FLOW_BASIS
    n["X"] = (TRACE if "X" in trace else c0["X"]) * FLOW_BASIS
    total = sum(n.values())
    for j, v in n.items():
        s.flow_mol_comp[j].value = v
        s.mole_frac_comp[j].value = v / total
        s.mole_frac_phase_comp["Liq", j].value = v / total
        s.mole_frac_phase_comp_true["Liq", j].value = v / total
        s.log_conc_mol_phase_comp_true["Liq", j].value = float(np.log(v / (ratio * FLOW_BASIS)))
    s.flow_mol_phase["Liq"].value = total
    s.flow_mol_phase_true["Liq"].value = total
    s.phase_frac["Liq"].value = 1
    for idx in s.true_to_appr_species:
        calculate_variable_from_constraint(
            s.flow_mol_phase_comp_apparent[idx], s.true_to_appr_species[idx]
        )
    for idx in s.appr_mole_frac_constraint:
        calculate_variable_from_constraint(
            s.mole_frac_phase_comp_apparent[idx], s.appr_mole_frac_constraint[idx]
        )
    for j in ("O2", "Na_+", "X"):
        s.flow_mol_comp[j].fix()

    rate = [r for r in EQUILIBRIA if r not in liquid.inherent_reaction_idx]
    lc = s.log_conc_mol_phase_comp_true
    m.equilibrium = Constraint(
        rate,
        rule=lambda b, r: sum(nu * lc["Liq", j] for j, nu in stoich[r].items()) == log_k[r],
    )
    a0 = {q: sum(w * c0[j] for j, w in coef.items()) for q, coef in INVARIANTS.items()}
    m.conserved = Constraint(
        list(INVARIANTS),
        rule=lambda b, q: (
            sum(w * s.flow_mol_comp[j] for j, w in INVARIANTS[q].items())
            == a0[q] * FLOW_BASIS * u_flow
        ),
    )
    m.co2_held = Constraint(expr=lc["Liq", "CO2"] == float(np.log(c0["CO2"])))
    if degrees_of_freedom(m) != 0:
        raise RuntimeError(f"feed model has {degrees_of_freedom(m)} degrees of freedom")
    scale_log_concentrations(s)
    res = (solver or get_solver(options=_IPOPT_OPTIONS)).solve(m)
    if not check_optimal_termination(res):
        raise RuntimeError(f"feed equilibrium solve failed: {res.solver.termination_condition}")

    out = {j: value(s.conc_mol_phase_comp_true["Liq", j]) for j in liquid.component_list}
    out["O2"] = c0["O2"]
    for j in trace:
        out[j] = 0.0
    return out
