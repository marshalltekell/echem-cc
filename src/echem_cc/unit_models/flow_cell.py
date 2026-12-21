r"""Steady-state electrochemical flow cell (verdox_stack ``physics/cell.py``).

Port of the verdox_stack cell. Two liquid ``ControlVolume1DBlock`` s, ``oxidation`` and
``reduction``, run along the electrode length elec_l; in co-current flow both flow forward
from x = 0, on a finite-difference grid with the upwind (BACKWARD) scheme. Each side is a
compressed carbon felt (:mod:`echem_cc.mass_transfer.felt`) filled with the liquid of the
liquid property package (:mod:`echem_cc.properties.liquid`, inherent equilibria in the state
blocks) and reacting by the rate reactions of :mod:`echem_cc.properties.liquid_reactions`.
No energy or momentum balance: T and P are the unit's ``temperature`` and ``pressure`` at
every node but the inlets.

Stack. The ports carry the flow of the whole stack of N_ST cells in parallel; every cell is
the same, at the same cell voltage DV. Each control volume has the area of the stack,
N_ST A_CS, so the balances are on the stack flow and every term per unit length is N_ST
times that of one cell. Quantities of one cell divide by N_ST where they are used, e.g. the
superficial velocity (verdox_stack ``mass_transfer.superficial_velocity``):

.. math::

   A_\mathrm{CS} = b\,w = z(1 - \epsilon)\,w, \qquad
   v = \frac{\dot V}{N_\mathrm{ST}\,A_\mathrm{CS}}

with V_dot the volumetric flow of the side at the node. Material balance of component j on each
side (componentTotal, per unit length), with r_k the rate of rate reaction k per liquid volume,
ξ_r the inherent extents and N_j the transfer from the electrode:

.. math::

   \frac{dF_j}{dx} = N_\mathrm{ST}A_\mathrm{CS}\sum_k \nu_{jk}r_k
   + \sum_r \nu_{jr}\,\xi_r + N_j

The liquid fills the felt: the volume per unit length of one cell is A_CS, with no porosity
factor, as verdox_stack ``integrate_bulk``, whose residence time per slice is
(elec_l/N)/v (``_solve_co_current``). This is the steady-state plug-flow form of its bulk
equation dc/dt = a_v <N> + R(c), with the volume of the liquid package (solutes take no
volume, [H2O] = C_H2O) in place of a fixed volume.

Electrode transfer N_j (option A, ``electrode=True``, the default). At every node x_n but
the inlet (the BACKWARD balance at x_n takes its source there), each side has one electrode
slice, an element of the indexed Block ``<side>_electrode[t, x]``
(:meth:`FlowCellData._build_slice`): the potential of zero current E_z at the node's bulk,
the film on the fibers without film reactions at N_QUAD potentials through the felt, the
felt by the semi-infinite first integral (Milshtein 2017 Eq. 19) as a quadrature over
potential, and the mean rate r_i = a_v <v_i> of each couple i of
:data:`~echem_cc.properties.electrode.COUPLES` (verdox_stack ``mean_flux``). The transfer
per unit length is

.. math::

   N_j = N_\mathrm{ST} A_\mathrm{CS} \sum_i \nu_{ji} r_i

for the species of the couples and 0 for the others; ν_ji = +1 for the oxidized and -1 for
the reduced species of couple i. The current density of a slice is the charge its species
sources carry, i = F b Σ_i r_i, so that charge is conserved exactly by the discrete unit. At
every node the two slices close as in verdox_stack ``solve_slice``,

.. math::

   i_\mathrm{ox} + i_\mathrm{red} = 0, \qquad
   \Delta V = E_\mathrm{sep,ox} - E_\mathrm{sep,red} + i_\mathrm{ox} R_\mathrm{SEP}

and the current of one cell is (verdox_stack ``_solve_co_current``, on the length grid)

.. math::

   I = w \sum_{n=1}^{N} i_\mathrm{ox}(x_n)\,(x_n - x_{n-1})

With ``electrode=False`` the ``mass_transfer_term`` is fixed at 0 (zero transfer).

Parameters are read from three CSVs: the cell (``data/flow_cell_parameters.csv``,
:func:`flow_cell_parameters`), the felt (:data:`echem_cc.mass_transfer.felt.DEFAULT_PARAMETERS`)
and the electrode kinetics (:data:`echem_cc.properties.electrode.DEFAULT_PARAMETERS`).
"""

import math
from os import PathLike
from pathlib import Path
from typing import Any

import idaes.logger as idaeslog
import numpy as np
from idaes.core import (
    ControlVolume1DBlock,
    DistributedVars,
    FlowDirection,
    MaterialBalanceType,
    UnitModelBlockData,
    declare_process_block_class,
)
from idaes.core.solvers import get_solver
from idaes.core.util.config import is_physical_parameter_block, is_reaction_parameter_block
from idaes.core.util.constants import Constants
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.scaling import constraint_scaling_transform, set_scaling_factor
from pyomo.common.collections import ComponentMap
from pyomo.common.config import Bool, ConfigValue, In
from pyomo.environ import (
    Block,
    Constraint,
    Expression,
    Param,
    Set,
    Var,
    check_optimal_termination,
    exp,
    value,
)
from pyomo.environ import units as pyunits
from pyomo.opt import SolverResults
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from echem_cc.mass_transfer import felt
from echem_cc.properties import electrode
from echem_cc.properties.electrode import COUPLES
from echem_cc.properties.liquid import SOLVENT, dens_mass_water, scale_log_concentrations
from echem_cc.properties.parameters import read_parameters
from echem_cc.unit_models.packed_absorber import IPOPT_OPTIONS, _copy_values

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "flow_cell_parameters.csv"
"""Path: default cell parameter CSV."""

SIDES = ("oxidation", "reduction")
"""tuple of str: the two sides of the cell, the names of their control volumes."""

FLOW_ARRANGEMENTS = ("co-current", "counter-current")
"""tuple of str: values of the ``flow_arrangement`` option; only co-current is implemented."""

LENGTH_CONTINUATION = tuple(10.0**k for k in range(-8, 1))
"""tuple of float: factors s of the electrode-length continuation of the initialization
(1e-8 to 1, decades). The electrode length is fixed at s elec_l, so the residence time grows
from nearly zero; a feed far from its equilibria does not converge in one step."""

C_SCALE = 1e-4
"""float: concentration floor of the scaling, mol m^-3, absolute. C_SCALE = C_RES/tol with
C_RES = 1e-10 mol m^-3 the concentration resolution and tol = 1e-6 the IPOPT tolerance; a
species below C_SCALE is resolved to C_RES, not relative to its own value
(``.implementation/numerics``)."""

INACTIVE_REACTIONS = ("R2", "R3")
"""tuple of str: default rate reactions without extent in the cell. R2 and R3 are
combinations of R1, R5 and R6 (K_2 = K_1 K_a,6, K_3 = K_1 K_a,5 K_a,6); with R1 an inherent
reaction of the liquid package (``liquid_config(equilibrium=("R1",))``) they are at
equilibrium. Names that are not rate reactions of the reaction package are ignored."""

COUPLE_SPECIES = tuple(dict.fromkeys(s for pair in COUPLES.values() for s in pair))
"""tuple of str: the species of the electrode couples (9), in the order of
:data:`~echem_cc.properties.electrode.COUPLES`."""

NU = {
    (s, i): (1 if s == ox else -1 if s == red else 0)
    for s in COUPLE_SPECIES
    for i, (ox, red) in COUPLES.items()
}
"""dict: (species, couple) to ν_si, +1 for the oxidized and -1 for the reduced species of
couple i (oxidation positive), else 0."""

ELECTRODE_IPOPT_OPTIONS = {**IPOPT_OPTIONS, "nlp_scaling_method": "user-scaling"}
"""dict: IPOPT options of the solves with the electrode equations. The film and rate
equations are scaled by their largest term (:meth:`FlowCellData.scale`) and their Vars by
their values; gradient-based scaling would scale the rows of the trace species (Q(CO2)2_-
about 1e-10 mol m^-3) down again by their gradient in the unscaled surface concentrations."""

DV_STEP = 0.05
"""float: largest step of the cell-voltage continuation, V. Steps of 0.1 V above about 0.4 V
failed at every grid (nfe 4, 20, 40; stage5 logs); 0.05 V steps converged in 2-15 iterations."""

MAX_HALVINGS = 6
"""int: halvings of a failed continuation step before the continuation fails."""

CONTINUATION_MAX_ITER = 100
"""int: IPOPT iteration limit of a continuation step; a converging step takes about 20."""

CONTINUATION_MAX_CPU_TIME = 300.0
"""float: IPOPT CPU-time limit of a continuation step, s. A failing step can sit in the
restoration phase at 10-30 s per iteration (nfe 40: over 50 min); a converging step takes
under 60 s at nfe 40."""

CURRENT_REF_POTENTIAL = 0.01
"""float: potential step d of the reference current density of the scaling, V: the felt
current at d = 10 mV, kappa (0.01 V)/lam at zero current."""


def quadrature_nodes(n: int, tau_max: float, beta: float) -> list[float]:
    r"""Nodes of the felt quadrature on [0, TAU_MAX], clustered at the separator.

    Uniform in ζ (Stage 4 agreed grid, ``.implementation/flow_cell/stage4/model.py``
    ``nodes``):

    .. math:: \zeta(\tau) = \tau + \beta\,(1 - e^{-\tau}), \qquad
       \zeta(\tau_k) = \frac{k}{n - 1}\,\zeta(\tau_\mathrm{max}), \quad k = 0 \ldots n - 1

    so the spacing at the separator is about 1/(1 + β) of the deep spacing.

    Parameters
    ----------
    n : int
        Number of nodes N_QUAD, at least 4.
    tau_max : float
        Deepest node TAU_MAX, dimensionless.
    beta : float
        Clustering β >= 0, dimensionless; 0 gives the uniform grid.

    Returns
    -------
    list of float
        τ_0 = 0 < ... < τ_(n-1) = tau_max, dimensionless.
    """

    def zeta(x: float) -> float:
        return x + beta * (1 - math.exp(-x))

    out = []
    for k in range(n):
        z = zeta(tau_max) * k / (n - 1)
        x = z / (1 + beta)
        for _ in range(100):  # Newton on zeta(x) = z; zeta is increasing and concave
            dx = (zeta(x) - z) / (1 + beta * math.exp(-x))
            x -= dx
            if abs(dx) < 1e-15:
                break
        out.append(x)
    out[0], out[-1] = 0.0, tau_max
    return out


def interval_rule(tau: list[float]) -> list[dict[int, float]]:
    r"""Coefficients of the 4th-order interval rule on the nodes tau.

    Q_k[g] = Σ_m q_km g_m approximates the integral of g over [τ_k, τ_(k+1)] by the cubic
    through τ_(k-1) ... τ_(k+2) (one-sided at the ends), integrated exactly (Stage 4
    ``equations.md`` Sec. 3). On a uniform grid of step h:

    .. math::

       Q_k = \frac{h}{24}\left(-g_{k-1} + 13 g_k + 13 g_{k+1} - g_{k+2}\right), \qquad
       Q_0 = \frac{h}{24}\left(9 g_0 + 19 g_1 - 5 g_2 + g_3\right)

    Parameters
    ----------
    tau : list of float
        Nodes, increasing, at least 4.

    Returns
    -------
    list of dict of int to float
        q[k] maps node m to q_km, for the K = len(tau) - 1 intervals.
    """
    K = len(tau) - 1
    q = []
    for k in range(K):
        a, b = tau[k], tau[k + 1]
        if k == 0:
            st = [0, 1, 2, 3]
        elif k == K - 1:
            st = [K - 3, K - 2, K - 1, K]
        else:
            st = [k - 1, k, k + 1, k + 2]
        x = np.array([tau[m] - a for m in st])
        mom = np.array([(b - a) ** (p + 1) / (p + 1) for p in range(4)])
        w = np.linalg.solve(np.vander(x, 4, increasing=True).T, mom)
        q.append(dict(zip(st, w.tolist(), strict=True)))
    return q


def film_numpy(
    E: float,
    c_b: np.ndarray,
    k_d: np.ndarray,
    E0: dict[int, float],
    k_e: float,
    alpha: float,
    f: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Film without film reactions at one potential, as linear systems (start values).

    The surface balances (B) and their E-derivative (S) of Stage 4 ``equations.md`` Sec. 1:

    .. math::

       (\mathrm{diag}(k_d) - N V)\,c^0 = \mathrm{diag}(k_d)\,c^b, \qquad
       (\mathrm{diag}(k_d) - N V)\,\sigma = N V' c^0

    with k_d = D/δ, N the ν_si, V the Butler-Volmer rows (k_a at the reduced, -k_c at the
    oxidized species) and V' = dV/dE.

    Parameters
    ----------
    E : float
        Potential, V.
    c_b : numpy.ndarray
        Bulk concentrations of :data:`COUPLE_SPECIES`, mol m^-3.
    k_d : numpy.ndarray
        Film mass-transfer coefficients D_s/δ of :data:`COUPLE_SPECIES`, m s^-1.
    E0 : dict of int to float
        Formal potential of each couple, V.
    k_e : float
        Heterogeneous rate constant, m s^-1.
    alpha : float
        Transfer coefficient, dimensionless.
    f : float
        F/(R T), V^-1.

    Returns
    -------
    c0, sigma : numpy.ndarray
        Surface concentrations (mol m^-3) and their E-derivative (mol m^-3 V^-1).
    v, v_prime : numpy.ndarray
        Rate of each couple (mol m^-2 s^-1) and its E-derivative (mol m^-2 s^-1 V^-1).
    """
    sp = list(COUPLE_SPECIES)
    N = np.array([[NU[s, i] for i in COUPLES] for s in sp], dtype=float)
    V = np.zeros((len(COUPLES), len(sp)))
    Vp = np.zeros_like(V)
    for n, (i, (ox, red)) in enumerate(COUPLES.items()):
        x = f * (E - E0[i])
        ka, kc = k_e * math.exp(alpha * x), k_e * math.exp(-(1 - alpha) * x)
        V[n, sp.index(red)], V[n, sp.index(ox)] = ka, -kc
        Vp[n, sp.index(red)], Vp[n, sp.index(ox)] = alpha * f * ka, (1 - alpha) * f * kc
    M = np.diag(k_d) - N @ V
    c0 = np.linalg.solve(M, k_d * c_b)
    sig = np.linalg.solve(M, N @ (Vp @ c0))
    return c0, sig, V @ c0, Vp @ c0 + V @ sig


def zero_current_numpy(
    c_b: np.ndarray, k_d: np.ndarray, E0: dict[int, float], k_e: float, alpha: float, f: float
) -> float:
    """Potential of zero current of the film at the bulk c_b, by Newton (start values).

    Σ_i v_i(E) = 0 (verdox_stack ``film.zero_current_potential``), from the Nernst potential
    of couple 1.

    Parameters
    ----------
    c_b : numpy.ndarray
        Bulk concentrations of :data:`COUPLE_SPECIES`, mol m^-3.
    k_d : numpy.ndarray
        Film mass-transfer coefficients D_s/δ of :data:`COUPLE_SPECIES`, m s^-1.
    E0 : dict of int to float
        Formal potential of each couple, V.
    k_e : float
        Heterogeneous rate constant, m s^-1.
    alpha : float
        Transfer coefficient, dimensionless.
    f : float
        F/(R T), V^-1.

    Returns
    -------
    float
        E_z, V.

    Raises
    ------
    RuntimeError
        If Newton does not converge in 50 steps.
    """
    sp = list(COUPLE_SPECIES)
    E = E0[1] + math.log(c_b[sp.index("Q")] / c_b[sp.index("Q_-")]) / f
    for _ in range(50):
        _, _, v, vp = film_numpy(E, c_b, k_d, E0, k_e, alpha, f)
        dE = -v.sum() / vp.sum()
        E += dE
        if abs(dE) < 1e-14:
            return E
    raise RuntimeError("zero-current potential: no convergence")


def flow_cell_parameters(path: str | PathLike | None = None) -> dict[str, Any]:
    """Read the cell parameters as Pyomo quantities.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to pyomo expression
        ``N_ST`` (cells in parallel), ``elec_w`` and ``elec_l`` (m), ``elec_comp``
        (dimensionless), ``R_SEP`` (ohm m^2), ``N_ELEM`` (finite elements), ``N_QUAD``
        (quadrature nodes in the felt), ``TAU_MAX`` (deepest node) and ``BETA`` (clustering
        at the separator, :func:`quadrature_nodes`), each as ``value * units``.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    return {k: v * u for k, (v, u) in par.items()}


@declare_process_block_class("FlowCell")
class FlowCellData(UnitModelBlockData):
    r"""Steady-state electrochemical flow cell, two felt electrodes (verdox_stack cell).

    Attributes
    ----------
    oxidation, reduction : ControlVolume1DBlock
        Liquid control volumes; componentTotal balances with rate reactions and mass transfer.
    length_electrode : pyomo Var
        Electrode length along the flow elec_l, m; fixed at build from the CSV.
    width_electrode : pyomo Var
        Electrode width elec_w, m; fixed at build from the CSV.
    number_of_cells : pyomo Param
        Cells in parallel in the stack N_ST, dimensionless.
    compression : pyomo Param
        Felt compression ε (elec_comp), dimensionless.
    resistance_separator : pyomo Param
        Separator area-specific resistance R_SEP, ohm m^2.
    felt_z, felt_a_elec, felt_D_fiber, felt_rho_lyte : pyomo Param
        Uncompressed felt thickness z (m), area per uncompressed volume a_elec (m^-1), fiber
        diameter (m) and effective electrolyte resistivity (ohm m).
    k_e, alpha : pyomo Param
        Heterogeneous rate constant (m s^-1) and transfer coefficient (dimensionless) of
        every couple.
    felt_thickness : pyomo Expression
        Compressed felt thickness b = z(1 - ε), m.
    area_per_volume : pyomo Expression
        Internal area per volume a_v = a_elec/(1 - ε), m^-1.
    area_cell : pyomo Expression
        Flow cross-section of one felt A_CS = b w, m^2.
    oxidation_velocity, reduction_velocity : pyomo Expression
        Superficial velocity in one cell v = V_dot/(N_ST A_CS), m s^-1, per node.
    temperature : pyomo Var
        Cell temperature, K; to be fixed by the user.
    pressure : pyomo Var
        Cell pressure, Pa; to be fixed by the user.
    cell_voltage : pyomo Var
        Cell voltage DV, V; to be fixed by the user.

    With ``electrode=True`` also:

    oxidation_electrode, reduction_electrode : pyomo Block
        Electrode slice of each side, indexed by (t, x) at every node but the inlet; see
        :meth:`_build_slice`.
    oxidation_mass_transfer_eqn, reduction_mass_transfer_eqn : pyomo Constraint
        Transfer per unit length N_j = N_ST A_CS Σ_i ν_ji r_i of the couple species,
        indexed by (t, x, j).
    current_balance, voltage_balance : pyomo Constraint
        Slice closure at each node (t, x): i_ox + i_red = 0 and
        DV = E_sep,ox - E_sep,red + i_ox R_SEP.
    current : pyomo Var
        Current of one cell I, A, indexed by t.
    current_eqn : pyomo Constraint
        I = w Σ_n i_ox(x_n) Δz_n, indexed by t.
    stack_current : pyomo Expression
        Current of the stack N_ST I, A, indexed by t.
    formal_potential : pyomo Expression
        E°_i of each couple at the cell temperature, V
        (:func:`~echem_cc.properties.electrode.formal_potentials`).
    conductivity : pyomo Expression
        Effective electrolyte conductivity in the felt κ = 1/rho_lyte, S m^-1.
    inverse_thermal_voltage : pyomo Expression
        f = F/(R T), V^-1.
    quadrature_index, couple_index, couple_species : pyomo Set
        Felt quadrature nodes k = 0 ... N_QUAD - 1, couples, and their species.
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.dynamic = False
    CONFIG.get("dynamic")._domain = In([False])
    CONFIG.has_holdup = False
    CONFIG.get("has_holdup")._domain = In([False])
    CONFIG.declare(
        "property_package",
        ConfigValue(
            default=None,
            domain=is_physical_parameter_block,
            description="Liquid property package of both sides",
        ),
    )
    CONFIG.declare(
        "property_package_args",
        ConfigValue(default={}, description="Arguments for the liquid state blocks"),
    )
    CONFIG.declare(
        "reaction_package",
        ConfigValue(
            default=None,
            domain=is_reaction_parameter_block,
            description="Liquid reaction package of both sides",
        ),
    )
    CONFIG.declare(
        "reaction_package_args",
        ConfigValue(default={}, description="Arguments for the reaction blocks"),
    )
    CONFIG.declare(
        "flow_arrangement",
        ConfigValue(
            default="co-current",
            domain=In(FLOW_ARRANGEMENTS),
            description="Flow of the two sides: 'co-current' (implemented) or 'counter-current'",
        ),
    )
    CONFIG.declare(
        "finite_elements",
        ConfigValue(
            default=None,
            domain=int,
            description="Finite elements in the length domain (default N_ELEM of the CSV)",
        ),
    )
    CONFIG.declare(
        "inactive_reactions",
        ConfigValue(
            default=INACTIVE_REACTIONS,
            domain=tuple,
            description="Rate reactions with zero extent in the cell",
        ),
    )
    CONFIG.declare(
        "electrode",
        ConfigValue(
            default=True,
            domain=Bool,
            description="Electrode transfer (option A); False: mass transfer fixed at 0",
        ),
    )
    CONFIG.declare("parameter_path", ConfigValue(default=None, description="Cell parameter CSV"))
    CONFIG.declare("felt_path", ConfigValue(default=None, description="Felt parameter CSV"))
    CONFIG.declare(
        "electrode_path", ConfigValue(default=None, description="Electrode parameter CSV")
    )

    # =============================================================================================
    # Build
    # =============================================================================================

    def build(self) -> None:
        """Build the cell.

        Raises
        ------
        ConfigurationError
            If the property or reaction package is missing.
        NotImplementedError
            If ``flow_arrangement`` is ``"counter-current"``.
        """
        super().build()
        cfg = self.config
        if cfg.flow_arrangement != "co-current":
            raise NotImplementedError(f"{self.name}: only co-current flow is implemented")
        if cfg.property_package is None or cfg.reaction_package is None:
            raise ConfigurationError(f"{self.name}: property and reaction packages are required")
        par = read_parameters(cfg.parameter_path or DEFAULT_PARAMETERS)
        nfe = int(par["N_ELEM"][0]) if cfg.finite_elements is None else cfg.finite_elements

        self._build_parameters(par)
        for side in SIDES:
            self._build_side(side, nfe)
        self._build_ports()
        if cfg.electrode:
            self._build_electrode_parameters(par)
            for side in SIDES:
                self._build_electrode(side)
            self._build_closure()

    def _build_parameters(self, par: dict) -> None:
        """Create the cell, felt and electrode parameters, geometry and operating Vars."""
        u = pyunits
        fp = read_parameters(self.config.felt_path or felt.DEFAULT_PARAMETERS)
        ep = read_parameters(self.config.electrode_path or electrode.DEFAULT_PARAMETERS)

        self.length_electrode = Var(units=u.m, doc="Electrode length along the flow")
        self.width_electrode = Var(units=u.m, doc="Electrode width")
        for v, key in ((self.length_electrode, "elec_l"), (self.width_electrode, "elec_w")):
            v.fix(u.convert_value(par[key][0], par[key][1], u.get_units(v)))

        def _param(p: dict, key: str, doc: str) -> Param:
            return Param(initialize=p[key][0], units=p[key][1], mutable=True, doc=doc)

        self.number_of_cells = _param(par, "N_ST", "Cells in parallel in the stack")
        self.compression = _param(par, "elec_comp", "Felt compression")
        self.resistance_separator = _param(par, "R_SEP", "Separator area-specific resistance")
        self.felt_z = _param(fp, "z", "Uncompressed felt thickness")
        self.felt_a_elec = _param(fp, "a_elec", "Felt area per uncompressed volume")
        self.felt_D_fiber = _param(fp, "D_fiber", "Fiber diameter")
        self.felt_rho_lyte = _param(fp, "rho_lyte", "Effective electrolyte resistivity")
        self.k_e = _param(ep, "k_e", "Heterogeneous rate constant")
        self.alpha = _param(ep, "alpha", "Transfer coefficient")

        self.felt_thickness = Expression(
            expr=felt.felt_thickness(self.felt_z, self.compression), doc="Felt thickness b"
        )
        self.area_per_volume = Expression(
            expr=felt.area_per_volume(self.felt_a_elec, self.compression), doc="Area per volume"
        )
        self.area_cell = Expression(
            expr=felt.cross_section(self.felt_z, self.compression, self.width_electrode),
            doc="Flow cross-section of one felt",
        )

        self.temperature = Var(initialize=298.15, units=u.K, doc="Cell temperature")
        self.pressure = Var(initialize=101325, units=u.Pa, doc="Cell pressure")
        self.cell_voltage = Var(initialize=0, units=u.V, doc="Cell voltage DV")

    def _build_side(self, side: str, nfe: int) -> None:
        """Create the control volume of one side and its unit-level constraints.

        Adds ``<side>`` (control volume), ``<side>_area_eqn``, ``<side>_temperature_eqn``,
        ``<side>_pressure_eqn``, ``<side>_rate_reaction_extent_eqn`` and
        ``<side>_velocity``; fixes the control volume's ``mass_transfer_term`` at 0.
        """
        cfg = self.config
        cv = ControlVolume1DBlock(
            transformation_method="dae.finite_difference",
            transformation_scheme="BACKWARD",
            finite_elements=nfe,
            dynamic=False,
            has_holdup=False,
            area_definition=DistributedVars.uniform,
            property_package=cfg.property_package,
            property_package_args=cfg.property_package_args,
            reaction_package=cfg.reaction_package,
            reaction_package_args=cfg.reaction_package_args,
        )
        self.add_component(side, cv)
        cv.add_geometry(flow_direction=FlowDirection.forward, length_var=self.length_electrode)
        cv.add_state_blocks(information_flow=FlowDirection.forward, has_phase_equilibrium=False)
        cv.add_reaction_blocks(has_equilibrium=False)
        cv.add_material_balances(
            balance_type=MaterialBalanceType.componentTotal,
            has_rate_reactions=True,
            has_phase_equilibrium=False,
            has_mass_transfer=True,
        )
        cv.apply_transformation()

        time, lx = self.flowsheet().time, cv.length_domain
        x_in = lx.first()

        # Stack area: not in the steady-state balances (no holdup); it fixes the CV area Var
        self.add_component(
            f"{side}_area_eqn",
            Constraint(expr=cv.area == self.number_of_cells * self.area_cell, doc="Stack area"),
        )

        for prop, target in (("temperature", self.temperature), ("pressure", self.pressure)):

            def uniform(b: Any, t: Any, x: Any, prop=prop, target=target) -> Any:
                if x == x_in:
                    return Constraint.Skip
                return getattr(cv.properties[t, x], prop) == target

            self.add_component(
                f"{side}_{prop}_eqn", Constraint(time, lx, rule=uniform, doc=f"Uniform {prop}")
            )

        # Extent per unit length: liquid volume per length N_ST A_CS (verdox_stack integrate_bulk)
        inactive = set(cfg.inactive_reactions)
        active = [r for r in cfg.reaction_package.rate_reaction_idx if r not in inactive]

        def extent(b: Any, t: Any, x: Any, r: str) -> Any:
            if x == x_in:
                return Constraint.Skip
            rate = cv.reactions[t, x].reaction_rate[r]
            return cv.rate_reaction_extent[t, x, r] == cv.area * rate

        self.add_component(
            f"{side}_rate_reaction_extent_eqn",
            Constraint(time, lx, active, rule=extent, doc="Rate extent per unit length"),
        )
        for (_, _, r), v in cv.rate_reaction_extent.items():
            if r in inactive:
                v.fix(0)

        # Electrode transfer: zero in the scaffold
        cv.mass_transfer_term.fix(0)

        self.add_component(
            f"{side}_velocity",
            Expression(
                time,
                lx,
                rule=lambda b, t, x: felt.superficial_velocity(
                    cv.properties[t, x].flow_vol / b.number_of_cells, b.area_cell
                ),
                doc="Superficial velocity in one cell",
            ),
        )

    def _build_ports(self) -> None:
        """Create the inlet and outlet ports of both sides."""
        for side in SIDES:
            cv = getattr(self, side)
            self.add_inlet_port(name=f"{side}_inlet", block=cv)
            self.add_outlet_port(name=f"{side}_outlet", block=cv)

    # =============================================================================================
    # Electrode (option A)
    # =============================================================================================

    def _build_electrode_parameters(self, par: dict) -> None:
        """Create the felt quadrature, the formal potentials, κ and F/(R T)."""
        n_quad = int(par["N_QUAD"][0])
        self._tau = quadrature_nodes(n_quad, float(par["TAU_MAX"][0]), float(par["BETA"][0]))
        self._interval = interval_rule(self._tau)
        # Composite weights W_k on [0, TAU_MAX] (Stage 4 equations.md Sec. 3)
        self._weights = [sum(qk.get(k, 0.0) for qk in self._interval) for k in range(n_quad)]
        self.quadrature_index = Set(initialize=range(n_quad), ordered=True, doc="Felt nodes")
        self.couple_index = Set(initialize=list(COUPLES), ordered=True, doc="Couples")
        self.couple_species = Set(initialize=COUPLE_SPECIES, ordered=True, doc="Couple species")
        e0 = electrode.formal_potentials(
            self.config.property_package, self.config.reaction_package, self.temperature
        )
        self.formal_potential = Expression(
            self.couple_index, rule=lambda b, i: e0[i], doc="Formal potential"
        )
        self.conductivity = Expression(
            expr=felt.conductivity(self.felt_rho_lyte), doc="Effective conductivity kappa"
        )
        self.inverse_thermal_voltage = Expression(
            expr=Constants.faraday_constant / (Constants.gas_constant * self.temperature),
            doc="F/(R T)",
        )

    def _electrode_nodes(self) -> list:
        """Length nodes with an electrode slice: all but the inlet (normalized x)."""
        lx = self.oxidation.length_domain
        return [x for x in lx if x != lx.first()]

    def _build_electrode(self, side: str) -> None:
        """Create the electrode slices of one side and its transfer per unit length.

        Adds ``<side>_electrode`` (Block indexed by (t, x), :meth:`_build_slice`) and
        ``<side>_mass_transfer_eqn``, and frees ``mass_transfer_term`` of the couple species
        at those nodes; the others stay fixed at 0.
        """
        cv = getattr(self, side)
        time, xs = self.flowsheet().time, self._electrode_nodes()

        def rule(b: Any, t: Any, x: Any) -> None:
            self._build_slice(b, side, t, x)

        self.add_component(
            f"{side}_electrode", Block(time, xs, rule=rule, doc="Electrode slice at a node")
        )
        blk = getattr(self, f"{side}_electrode")

        # N_j = N_ST A_CS sum_i nu_ji r_i (verdox_stack integrate_bulk: dc/dt = a_v <N>)
        def transfer(b: Any, t: Any, x: Any, s: str) -> Any:
            src = sum(NU[s, i] * blk[t, x].r[i] for i in COUPLES if NU[s, i])
            return cv.mass_transfer_term[t, x, "Liq", s] == (
                self.number_of_cells * self.area_cell * src
            )

        self.add_component(
            f"{side}_mass_transfer_eqn",
            Constraint(time, xs, self.couple_species, rule=transfer, doc="Electrode transfer"),
        )
        for t in time:
            for x in xs:
                for s in COUPLE_SPECIES:
                    cv.mass_transfer_term[t, x, "Liq", s].unfix()

    def _build_slice(self, b: Any, side: str, t: Any, x: Any) -> None:
        r"""Build the option-A electrode slice of one side at node (t, x) on block b.

        Stage 4 ``equations.md`` (approved), with the bulk c^b_s the true-species
        concentrations of the node's state block. f = F/(R T), η_k = d e^(-τ_k).

        Butler-Volmer with the formal potential (Sun 2014 Eq. 5; verdox_stack
        ``couple_current``, ``kinetics.jl`` ``rate_coefficients``):

        .. math::

           v_i = k_e e^{\alpha f (E - E^\circ_i)} c^0_{\mathrm{red}(i)}
               - k_e e^{-(1 - \alpha) f (E - E^\circ_i)} c^0_{\mathrm{ox}(i)}, \qquad
           j' = F \sum_i \frac{dv_i}{dE}

        Film without film reactions (verdox_stack ``reacting_film.jl`` with R_s = 0), at E_z
        and at each node E_k = E_z + η_k, and its E-derivative σ_s = dc^0_s/dE:

        .. math::

           \frac{D_s}{\delta}(c^b_s - c^0_s) + \sum_i \nu_{si} v_i = 0, \qquad
           -\frac{D_s}{\delta}\sigma_s + \sum_i \nu_{si} v'_i = 0, \qquad
           \sum_i v_i(E_z) = 0

        Felt by the semi-infinite first integral of Milshtein 2017 Eq. 19 (verdox_stack
        ``solve_felt``), G = η^2 (A_hat - B_hat), λ = dx/dτ, with the interval rule Q_k:

        .. math::

           \hat A_k = e^{-(\tau_{k+1}-\tau_k)}\hat A_{k+1} + Q_k[e^{-(\tau-\tau_k)} j'],
           \quad
           \hat B_k = e^{-2(\tau_{k+1}-\tau_k)}\hat B_{k+1} + Q_k[e^{-2(\tau-\tau_k)} j'],
           \quad \hat A_K = j'_K, \ \hat B_K = j'_K/2,
           \quad 2 a_v (\hat A_k - \hat B_k)\lambda_k^2 = \kappa

        Mean rate of each couple (verdox_stack ``mean_flux``) with the tail beyond TAU_MAX,
        and the current density carried by the species sources:

        .. math::

           r_i = a_v v_i^z + \frac{a_v}{b}\Big[\sum_k W_k (v_{i,k} - v_i^z)\lambda_k
               + (v_{i,K} - v_i^z)\lambda_K\Big], \qquad
           i = F b \sum_i r_i

        δ is :func:`~echem_cc.mass_transfer.felt.film_thickness` at the node's velocity in
        one cell, with the water density, the viscosity and D of Q of the node.

        Parameters
        ----------
        b : BlockData
            Block to build on.
        side : str
            ``"oxidation"`` or ``"reduction"``.
        t, x : float
            Time and normalized length of the node.
        """
        u = pyunits
        c_u = u.mol / u.m**3
        sb = getattr(self, side).properties[t, x]
        tau, q, W = self._tau, self._interval, self._weights
        K = len(tau) - 1
        Kset, S, I = self.quadrature_index, self.couple_species, self.couple_index
        f, a_v, kappa = self.inverse_thermal_voltage, self.area_per_volume, self.conductivity
        alpha, k_e, F = self.alpha, self.k_e, Constants.faraday_constant
        decay = [math.exp(-tk) for tk in tau]

        b.E_z = Var(initialize=0, units=u.V, doc="Potential of zero current E_z")
        b.c_z = Var(S, initialize=1, units=c_u, doc="Surface concentrations at E_z")
        b.d = Var(initialize=0, units=u.V, doc="d = E_sep - E_z")
        b.c0 = Var(Kset, S, initialize=1, units=c_u, doc="Surface concentrations at E_k")
        b.sig = Var(Kset, S, initialize=0, units=c_u / u.V, doc="sigma = dc0/dE at E_k")
        b.A_hat = Var(Kset, initialize=1, units=u.A / u.m**2 / u.V, doc="A_hat")
        b.B_hat = Var(Kset, initialize=1, units=u.A / u.m**2 / u.V, doc="B_hat")
        # lam > 0 is the root of (L) taken; no bound (a barrier stalls the square solve)
        b.lam = Var(Kset, initialize=1e-4, units=u.m, doc="lam = dx/dtau")
        b.r = Var(I, initialize=0, units=u.mol / u.m**3 / u.s, doc="Mean rate a_v <v_i>")
        b.i = Var(initialize=0, units=u.A / u.m**2, doc="Current density, oxidation +")

        # delta at the node (felt.film_thickness; verdox_stack film_thickness)
        rho = dens_mass_water(sb.params.get_component(SOLVENT), sb.temperature)
        mu = sb.visc_d_phase["Liq"]
        D_fiber = self.felt_D_fiber
        v = getattr(self, f"{side}_velocity")[t, x]
        Sh = felt.sherwood(
            felt.reynolds(v, D_fiber, rho, mu),
            felt.schmidt(mu, rho, sb.diffus_phase_comp["Liq", "Q"]),
        )
        b.film_thickness = Expression(expr=felt.film_thickness(D_fiber, Sh), doc="delta")
        b.mass_transfer_coefficient = Expression(
            S, rule=lambda b, s: sb.diffus_phase_comp["Liq", s] / b.film_thickness, doc="D/delta"
        )
        c_b = {s: sb.conc_mol_phase_comp_true["Liq", s] for s in S}

        def rate_coefficients(E: Any, i: int) -> tuple[Any, Any]:
            # k_a = k_e exp(alpha f (E - E0)), k_c = k_e exp(-(1 - alpha) f (E - E0))
            xi = f * (E - self.formal_potential[i])
            return k_e * exp(alpha * xi), k_e * exp(-(1 - alpha) * xi)

        def bv(E: Any, c: Any, i: int) -> Any:
            # v_i = k_a c_red^0 - k_c c_ox^0  (reacting_film.jl surface_production!)
            ka, kc = rate_coefficients(E, i)
            ox, red = COUPLES[i]
            return ka * c[red] - kc * c[ox]

        def bv_prime(E: Any, c: Any, sg: Any, i: int) -> Any:
            # dv_i/dE = f (alpha k_a c_red + (1 - alpha) k_c c_ox) + k_a sigma_red - k_c sigma_ox
            ka, kc = rate_coefficients(E, i)
            ox, red = COUPLES[i]
            return f * (alpha * ka * c[red] + (1 - alpha) * kc * c[ox]) + ka * sg[red] - kc * sg[ox]

        b.E = Expression(Kset, rule=lambda b, k: b.E_z + b.d * decay[k], doc="E_k")
        b.E_sep = Expression(expr=b.E_z + b.d, doc="Potential at the separator")
        b.v_z = Expression(I, rule=lambda b, i: bv(b.E_z, b.c_z, i), doc="v_i at E_z")
        b.v = Expression(
            Kset, I, rule=lambda b, k, i: bv(b.E[k], {s: b.c0[k, s] for s in S}, i), doc="v_i"
        )
        b.v_prime = Expression(
            Kset,
            I,
            rule=lambda b, k, i: bv_prime(
                b.E[k], {s: b.c0[k, s] for s in S}, {s: b.sig[k, s] for s in S}, i
            ),
            doc="dv_i/dE",
        )
        b.j_prime = Expression(
            Kset, rule=lambda b, k: F * sum(b.v_prime[k, i] for i in I), doc="dj/dE"
        )

        def source(vals: Any, s: str) -> Any:
            return sum(NU[s, i] * vals[i] for i in COUPLES if NU[s, i])

        k_d = b.mass_transfer_coefficient
        # (B) at E_z and (Z)
        b.balance_z = Constraint(
            S,
            rule=lambda b, s: k_d[s] * (c_b[s] - b.c_z[s]) + source(b.v_z, s) == 0,
            doc="(B) at E_z",
        )
        b.zero_current = Constraint(expr=sum(b.v_z[i] for i in I) == 0, doc="(Z)")
        # (B), (S) at the nodes
        b.balance = Constraint(
            Kset,
            S,
            rule=lambda b, k, s: (
                k_d[s] * (c_b[s] - b.c0[k, s]) + source({i: b.v[k, i] for i in I}, s) == 0
            ),
            doc="(B)",
        )
        b.sensitivity = Constraint(
            Kset,
            S,
            rule=lambda b, k, s: (
                -k_d[s] * b.sig[k, s] + source({i: b.v_prime[k, i] for i in I}, s) == 0
            ),
            doc="(S)",
        )

        # (A), (Bh) from the deep end; tail A_hat_K = j'_K, B_hat_K = j'_K/2
        def recurrence(p: int, var: Any) -> Any:
            def rule(b: Any, k: int) -> Any:
                if k == K:
                    return var[K] == b.j_prime[K] / p
                quad = sum(
                    c * math.exp(-p * (tau[n] - tau[k])) * b.j_prime[n] for n, c in q[k].items()
                )
                return var[k] == math.exp(-p * (tau[k + 1] - tau[k])) * var[k + 1] + quad

            return rule

        b.recurrence_A = Constraint(Kset, rule=recurrence(1, b.A_hat), doc="(A)")
        b.recurrence_B = Constraint(Kset, rule=recurrence(2, b.B_hat), doc="(Bh)")
        b.felt_scale = Constraint(
            Kset,
            rule=lambda b, k: 2 * a_v * (b.A_hat[k] - b.B_hat[k]) * b.lam[k] ** 2 == kappa,
            doc="(L)",
        )

        # (R) mean rates
        def mean_rate(b: Any, i: int) -> Any:
            dv = {k: b.v[k, i] - b.v_z[i] for k in Kset}
            integral = sum(W[k] * dv[k] * b.lam[k] for k in Kset) + dv[K] * b.lam[K]
            return b.r[i] == a_v * b.v_z[i] + a_v / self.felt_thickness * integral

        b.mean_rate = Constraint(I, rule=mean_rate, doc="(R)")
        # (I') i = F b sum_i r_i: the charge of the species sources
        b.current_eqn = Constraint(
            expr=b.i == F * self.felt_thickness * sum(b.r[i] for i in I), doc="(I')"
        )
        # (I) felt current kappa d/lam_0, for reporting (differs by the quadrature error)
        b.current_felt = Expression(expr=kappa * b.d / b.lam[0], doc="Felt current (I)")

    def _build_closure(self) -> None:
        """Create the slice closure at each node and the cell current."""
        time, xs = self.flowsheet().time, self._electrode_nodes()
        ox, red = self.oxidation_electrode, self.reduction_electrode

        # verdox_stack solve_slice
        self.current_balance = Constraint(
            time, xs, rule=lambda b, t, x: ox[t, x].i + red[t, x].i == 0, doc="(C1)"
        )
        self.voltage_balance = Constraint(
            time,
            xs,
            rule=lambda b, t, x: (
                b.cell_voltage
                == ox[t, x].E_sep - red[t, x].E_sep + ox[t, x].i * b.resistance_separator
            ),
            doc="(C2)",
        )

        # I = w sum_n i_ox(x_n) (z_n - z_(n-1)), z = L x (verdox_stack _solve_co_current)
        lx = self.oxidation.length_domain
        self.current = Var(time, initialize=0, units=pyunits.A, doc="Current of one cell")
        self.current_eqn = Constraint(
            time,
            rule=lambda b, t: (
                b.current[t]
                == b.width_electrode
                * b.length_electrode
                * sum(ox[t, x].i * (x - lx.prev(x)) for x in xs)
            ),
            doc="Cell current",
        )
        self.stack_current = Expression(
            time, rule=lambda b, t: b.number_of_cells * b.current[t], doc="Stack current"
        )

    # =============================================================================================
    # Scaling
    # =============================================================================================

    def scale(self, floor: float = C_SCALE) -> None:
        """Scale the unit's constraints at the current values; call before each solve.

        As :meth:`~echem_cc.unit_models.packed_absorber.PackedAbsorberData.scale`: log
        concentrations by the concentration (floored at floor times the total inlet
        concentration), material balances by the component flow, and rate extents by the
        gross forward rate. Every floor follows from one absolute concentration floor c_s
        (:data:`C_SCALE`), with V_in the inlet volumetric flow of the side and L the
        electrode length: log concentrations by 1/max(c, c_s), material balances by
        1/max(F_j, c_s V_in), rate extents by 1/max(r_f, c_s V_in/L).

        Parameters
        ----------
        floor : float, optional
            Concentration floor c_s, mol m^-3.
        """
        t0 = self.flowsheet().time.first()
        stoich = self.config.reaction_package.rate_reaction_stoichiometry
        for side in SIDES:
            cv = getattr(self, side)
            sin = cv.properties[t0, cv.length_domain.first()]
            f_flow = floor * value(sin.flow_vol)  # mol s^-1
            f_n = f_flow / value(self.length_electrode)  # mol m^-1 s^-1

            def _sc(con: Any, magnitude: float, lo: float) -> None:
                constraint_scaling_transform(con, 1 / max(abs(magnitude), lo), overwrite=True)

            for sb in cv.properties.values():
                if sb.is_property_constructed("log_conc_mol_phase_comp_true"):
                    scale_log_concentrations(sb, floor=floor)
            for (t, x, j), con in cv.material_balances.items():
                _sc(con, value(cv.properties[t, x].flow_mol_comp[j]), f_flow)
            for (t, x, r), con in getattr(self, f"{side}_rate_reaction_extent_eqn").items():
                c = cv.properties[t, x].conc_mol_phase_comp_true
                fwd = value(cv.area * cv.reactions[t, x].k_rxn[r])
                for (rr, p, j), nu in stoich.items():
                    if rr == r and nu < 0:
                        fwd *= value(c[p, j]) ** -nu
                _sc(con, max(fwd, abs(value(cv.rate_reaction_extent[t, x, r]))), f_n)
        if self.config.electrode:
            self._scale_electrode()

    def _scale_electrode(self) -> None:
        """Scale the electrode Vars and constraints at the current values.

        As the Stage 4 scratch model (``.implementation/flow_cell/stage4/model.py`` ``scale``).
        Every film and rate equation is scaled by the magnitude of its largest term, not its
        net value: the Butler-Volmer terms k_a c_red and k_c c_ox of couple 17 are up to 1e8
        times its film term (D/δ) c^b of Q(CO2)2_- (about 1e-10 mol m^-3) and cancel. Vars
        are scaled by their values (σ by f c^0), with :data:`ELECTRODE_IPOPT_OPTIONS`
        user-scaling. The reference current density i_ref is the felt current at
        d = :data:`CURRENT_REF_POTENTIAL` and zero current, κ d/λ.
        """
        f, a_v, b_ = (
            value(e)
            for e in (self.inverse_thermal_voltage, self.area_per_volume, self.felt_thickness)
        )
        kappa, F = value(self.conductivity), value(Constants.faraday_constant)
        alpha, k_e = value(self.alpha), value(self.k_e)
        n_a = value(self.number_of_cells * self.area_cell)
        E0 = {i: value(self.formal_potential[i]) for i in COUPLES}
        W, K = self._weights, len(self._tau) - 1
        own = {s: [i for i in COUPLES if NU[s, i]] for s in COUPLE_SPECIES}

        def terms(E: float, c: dict, sg: dict | None = None) -> dict:
            # magnitudes k_a c_red, k_c c_ox (and of the terms of dv/dE) of each couple at E
            out = {}
            for i, (ox, red) in COUPLES.items():
                xi = f * (E - E0[i])
                ka, kc = k_e * math.exp(alpha * xi), k_e * math.exp(-(1 - alpha) * xi)
                tm = {"bv": max(ka * abs(c[red]), kc * abs(c[ox]))}
                if sg is not None:
                    tm["s"] = max(
                        f * alpha * ka * abs(c[red]),
                        f * (1 - alpha) * kc * abs(c[ox]),
                        ka * abs(sg[red]),
                        kc * abs(sg[ox]),
                    )
                out[i] = tm
            return out

        def sv(var: Any, magnitude: float) -> None:
            set_scaling_factor(var, 1 / max(abs(magnitude), 1e-300), overwrite=True)

        i_ref = {}
        for side in SIDES:
            cv = getattr(self, side)
            mt = getattr(self, f"{side}_mass_transfer_eqn")
            for (t, x), b in getattr(self, f"{side}_electrode").items():
                sb = cv.properties[t, x]
                jp_K = abs(value(b.j_prime[K]))
                lam_z = math.sqrt(kappa / (a_v * jp_K))
                i_ref[side, t, x] = ir = kappa * CURRENT_REF_POTENTIAL / lam_z
                sv(b.E_z, 1.0)
                sv(b.d, 1.0)
                cz = {s: value(b.c_z[s]) for s in COUPLE_SPECIES}
                tz = terms(value(b.E_z), cz)
                _scale_by(b.zero_current, max(max(tm["bv"] for tm in tz.values()), jp_K * 0.01 / F))
                node = []
                for k in self.quadrature_index:
                    c = {s: value(b.c0[k, s]) for s in COUPLE_SPECIES}
                    sg = {s: value(b.sig[k, s]) for s in COUPLE_SPECIES}
                    node.append((c, sg, terms(value(b.E[k]), c, sg)))
                for s in COUPLE_SPECIES:
                    kd = value(b.mass_transfer_coefficient[s])
                    cb = value(sb.conc_mol_phase_comp_true["Liq", s])
                    sv(b.c_z[s], cz[s])
                    bv_z = max(tz[i]["bv"] for i in own[s])
                    _scale_by(b.balance_z[s], max(kd * cb, kd * abs(cz[s]), bv_z))
                    for k in self.quadrature_index:
                        c, sg, tk = node[k]
                        sv(b.c0[k, s], c[s])
                        sv(b.sig[k, s], f * c[s])
                        bv_k = max(tk[i]["bv"] for i in own[s])
                        _scale_by(b.balance[k, s], max(kd * cb, kd * abs(c[s]), bv_k))
                        s_k = max(tk[i]["s"] for i in own[s])
                        _scale_by(b.sensitivity[k, s], max(kd * f * cb, kd * abs(sg[s]), s_k))
                for k in self.quadrature_index:
                    for var, con in ((b.A_hat, b.recurrence_A), (b.B_hat, b.recurrence_B)):
                        sv(var[k], value(var[k]))
                        _scale_by(con[k], value(var[k]))
                    sv(b.lam[k], value(b.lam[k]))
                    _scale_by(b.felt_scale[k], kappa)
                r_mag = {}
                for i in COUPLES:
                    t_z = a_v * tz[i]["bv"]
                    t_int = (a_v / b_) * sum(
                        abs(W[k]) * abs(value(b.lam[k])) * node[k][2][i]["bv"]
                        for k in self.quadrature_index
                    )
                    r_mag[i] = max(abs(value(b.r[i])), t_z, t_int)
                    sv(b.r[i], r_mag[i])
                    _scale_by(b.mean_rate[i], r_mag[i])
                sv(b.i, max(abs(value(b.i)), ir))
                _scale_by(b.current_eqn, max(abs(value(b.i)), F * b_ * max(r_mag.values()), ir))
                for s in COUPLE_SPECIES:
                    mag = n_a * max(r_mag[i] for i in own[s])
                    sv(cv.mass_transfer_term[t, x, "Liq", s], mag)
                    _scale_by(mt[t, x, s], mag)

        ox = self.oxidation_electrode
        for (t, x), con in self.current_balance.items():
            ir = max(i_ref["oxidation", t, x], i_ref["reduction", t, x])
            _scale_by(con, max(abs(value(ox[t, x].i)), ir))
            _scale_by(self.voltage_balance[t, x], 0.1)
        area = value(self.width_electrode * self.length_electrode)
        for t, con in self.current_eqn.items():
            ir = max(v for (_, tt, _), v in i_ref.items() if tt == t)
            mag = max(abs(value(self.current[t])), area * ir)
            sv(self.current[t], mag)
            _scale_by(con, mag)

    # =============================================================================================
    # Initialization
    # =============================================================================================

    def _solve(self, opt: Any, solve_log: Any) -> SolverResults:
        """Rescale at the current values and solve the unit."""
        self.scale()
        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            return opt.solve(self, tee=slc.tee)

    def _solve_electrode(self, opt: Any, solve_log: Any) -> bool:
        """Solve with the electrode equations; True if optimal with every λ > 0.

        λ has no bound (a barrier term stalls the square solve); the positive root of
        2 a_v G_hat λ^2 = κ is checked after the solve. A solve that ends with an error status
        counts as failed.
        """
        try:
            res = self._solve(opt, solve_log)
        except ValueError:
            return False
        return check_optimal_termination(res) and self.smallest_lam() > 0

    def smallest_lam(self) -> float:
        """Return the smallest λ = dx/dτ of all electrode slices.

        Returns
        -------
        float
            Smallest λ, m; positive if every slice is valid.
        """
        return min(
            value(v)
            for side in SIDES
            for b in getattr(self, f"{side}_electrode").values()
            for v in b.lam.values()
        )

    def _set_electrode(self, active: bool) -> None:
        """Activate or deactivate the electrode equations and free or fix their Vars.

        Off: blocks, transfer, closure and current equations deactivated, the couple
        ``mass_transfer_term`` and ``current`` fixed at 0 (zero transfer).
        """
        for side in SIDES:
            cv = getattr(self, side)
            blk = getattr(self, f"{side}_electrode")
            mt = getattr(self, f"{side}_mass_transfer_eqn")
            for (t, x, s), con in mt.items():
                var = cv.mass_transfer_term[t, x, "Liq", s]
                if active:
                    con.activate()
                    var.unfix()
                else:
                    con.deactivate()
                    var.fix(0)
            (blk.activate if active else blk.deactivate)()
        for c in (self.current_balance, self.voltage_balance, self.current_eqn):
            (c.activate if active else c.deactivate)()
        for v in self.current.values():
            v.unfix() if active else v.fix(0)

    def _start_electrode(self) -> None:
        """Set the electrode Vars at d = 0 from the film at each node's bulk (numpy).

        E_z by :func:`zero_current_numpy`, surface concentrations and σ by
        :func:`film_numpy` at E_z, and at d = 0 (Stage 4 ``equations.md``, "d -> 0"):
        A_hat = j'_z, B_hat = j'_z/2, λ = (κ/(a_v j'_z))^(1/2), r_i = a_v v_i^z, i = F b Σ_i r_i.
        """
        f, a_v, b_ = (
            value(e)
            for e in (self.inverse_thermal_voltage, self.area_per_volume, self.felt_thickness)
        )
        kappa, F = value(self.conductivity), value(Constants.faraday_constant)
        alpha, k_e = value(self.alpha), value(self.k_e)
        E0 = {i: value(self.formal_potential[i]) for i in COUPLES}
        for side in SIDES:
            cv = getattr(self, side)
            for (t, x), b in getattr(self, f"{side}_electrode").items():
                sb = cv.properties[t, x]
                c_b = np.array(
                    [value(sb.conc_mol_phase_comp_true["Liq", s]) for s in COUPLE_SPECIES]
                )
                k_d = np.array([value(b.mass_transfer_coefficient[s]) for s in COUPLE_SPECIES])
                E_z = zero_current_numpy(c_b, k_d, E0, k_e, alpha, f)
                c0, sig, v, vp = film_numpy(E_z, c_b, k_d, E0, k_e, alpha, f)
                jp = F * vp.sum()
                b.E_z.set_value(E_z)
                b.d.set_value(0.0)
                for n, s in enumerate(COUPLE_SPECIES):
                    b.c_z[s].set_value(c0[n])
                    for k in self.quadrature_index:
                        b.c0[k, s].set_value(c0[n])
                        b.sig[k, s].set_value(sig[n])
                for k in self.quadrature_index:
                    b.A_hat[k].set_value(jp)
                    b.B_hat[k].set_value(jp / 2)
                    b.lam[k].set_value(math.sqrt(kappa / (a_v * jp)))
                for n, i in enumerate(COUPLES):
                    b.r[i].set_value(a_v * v[n])
                b.i.set_value(F * b_ * a_v * v.sum())

    def _save_values(self) -> ComponentMap:
        """Return the values of all Vars of the unit."""
        return ComponentMap(
            (v, v.value) for v in self.component_data_objects(Var, descend_into=True)
        )

    @staticmethod
    def _restore_values(saved: ComponentMap) -> None:
        """Set the Vars to the values of :meth:`_save_values`."""
        for v, val in saved.items():
            v.set_value(val, skip_validation=True)

    def voltage_continuation(
        self,
        target: float,
        outlvl: int = idaeslog.NOTSET,
        solver: str | None = None,
        optarg: dict | None = None,
    ) -> None:
        """Move a solved cell to the cell voltage target by continuation in DV.

        The first step is :data:`DV_STEP`/4; each successful step doubles the next, up to
        :data:`DV_STEP` and below any step that failed. From the second step on, the start
        point is the secant predictor through the last two solutions,
        y(DV) = y_1 + (y_1 - y_0) min((DV - DV_1)/(DV_1 - DV_0), 1). The step limit set by a
        failure holds for later calls on the same unit. A failed step (at most
        :data:`CONTINUATION_MAX_ITER` iterations and :data:`CONTINUATION_MAX_CPU_TIME`) is
        undone and halved, up to :data:`MAX_HALVINGS` times in all.

        Parameters
        ----------
        target : float
            Cell voltage DV, V.
        outlvl : int, optional
            IDAES output level.
        solver : str, optional
            Solver name; default IPOPT.
        optarg : dict, optional
            Solver options, added to :data:`ELECTRODE_IPOPT_OPTIONS` and the iteration limit.

        Raises
        ------
        InitializationError
            If a step fails after :data:`MAX_HALVINGS` halvings.
        """
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")
        options = {
            **ELECTRODE_IPOPT_OPTIONS,
            "max_iter": CONTINUATION_MAX_ITER,
            "max_cpu_time": CONTINUATION_MAX_CPU_TIME,
            **(optarg or {}),
        }
        opt = get_solver(solver, options)
        largest = getattr(self, "_largest_dv_step", DV_STEP)  # below any failed step
        dv, step, halvings = value(self.cell_voltage), min(DV_STEP / 4, largest), 0
        previous = None  # (DV_0, values at DV_0) for the secant predictor
        while abs(target - dv) > 1e-12:
            trial = dv + math.copysign(min(step, abs(target - dv)), target - dv)
            saved = self._save_values()
            if previous is not None:
                dv_0, y_0 = previous
                # at most one last step: extrapolating further through the exponential
                # Butler-Volmer terms gave start residuals of 4e6 (stage5 nfe20 solve 19)
                ratio = min((trial - dv) / (dv - dv_0), 1.0)
                for v, y_1 in saved.items():
                    if not v.fixed and y_1 is not None and y_0[v] is not None:
                        v.set_value(y_1 + (y_1 - y_0[v]) * ratio, skip_validation=True)
            self.cell_voltage.fix(trial)
            if self._solve_electrode(opt, solve_log):
                previous = (dv, saved)
                dv = trial
                step = min(2 * step, largest)
                init_log.info(f"DV = {trial:.6g} V: optimal")
                continue
            self._restore_values(saved)
            self.cell_voltage.fix(dv)
            halvings += 1
            if halvings > MAX_HALVINGS:
                raise InitializationError(
                    f"{self.name}: cell-voltage continuation failed at DV = {trial:.6g} V"
                )
            step /= 2
            largest = self._largest_dv_step = step
            init_log.info(f"DV = {trial:.6g} V failed; step halved to {step:.3g} V")

    def initialize_build(
        self,
        oxidation_state_args: dict | None = None,
        reduction_state_args: dict | None = None,
        outlvl: int = idaeslog.NOTSET,
        solver: str | None = None,
        optarg: dict | None = None,
    ) -> None:
        """Initialize the cell in stages from the fixed inlets.

        1. Feed state: each inlet state copied to every node of its side, ln K of the
           inherent reactions calculated from their constraints at every node, rate extents
           fixed at 0; zero transfer.
        2. Rate reactions: the active extents freed, with the electrode length ramped over
           :data:`LENGTH_CONTINUATION` up to its fixed value; zero transfer.

        With ``electrode=True``, then:

        3. Electrode slices at d = 0 (zero current) at the bulk of stage 2, from
           :meth:`_start_electrode`; transfer still 0.
        4. Transfer and closure on, at the zero-current cell voltage DV_oc =
           E_z,ox - E_z,red of the first electrode node.
        5. :meth:`voltage_continuation` to the cell voltage fixed before the call.

        Parameters
        ----------
        oxidation_state_args, reduction_state_args : dict, optional
            Initial state guesses for the inlet state blocks; default: the inlet state.
        outlvl : int, optional
            IDAES output level.
        solver : str, optional
            Solver name; default IPOPT.
        optarg : dict, optional
            Solver options, added to
            :data:`~echem_cc.unit_models.packed_absorber.IPOPT_OPTIONS` (stages 1-2) and
            :data:`ELECTRODE_IPOPT_OPTIONS` (stages 3-5).

        Raises
        ------
        InitializationError
            If a stage does not converge.
        """
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")
        opt = get_solver(solver, {**IPOPT_OPTIONS, **(optarg or {})})
        has_electrode = self.config.electrode
        target = value(self.cell_voltage)

        def solve(stage: str) -> None:
            if not check_optimal_termination(self._solve(opt, solve_log)):
                raise InitializationError(f"{self.name} failed to initialize at {stage}")
            init_log.info(f"{stage}: optimal")

        if has_electrode:
            self._set_electrode(False)
        state_args = {"oxidation": oxidation_state_args, "reduction": reduction_state_args}
        flags, freed = {}, []
        for side in SIDES:
            cv = getattr(self, side)
            eqn = getattr(self, f"{side}_rate_reaction_extent_eqn")
            eqn.deactivate()
            for t, x, r in eqn:
                cv.rate_reaction_extent[t, x, r].fix(0)
                freed.append(cv.rate_reaction_extent[t, x, r])
            flags[side] = cv.initialize(
                state_args=state_args[side], outlvl=outlvl, solver=solver, optarg=optarg
            )
            x_in = cv.length_domain.first()
            for (t, x), sb in cv.properties.items():
                if x != x_in:
                    _copy_values(cv.properties[t, x_in], sb)
                _calculate_log_k_eq(sb)
        solve("stage 1 (feed state)")

        for v in freed:
            v.unfix()
        for side in SIDES:
            getattr(self, f"{side}_rate_reaction_extent_eqn").activate()
        length = value(self.length_electrode)
        for s in LENGTH_CONTINUATION:
            self.length_electrode.fix(s * length)
            solve(f"stage 2 (rate reactions, length x {s:.0e})")

        if has_electrode:
            eopt = get_solver(solver, {**ELECTRODE_IPOPT_OPTIONS, **(optarg or {})})

            def solve_electrode(stage: str) -> None:
                if not self._solve_electrode(eopt, solve_log):
                    raise InitializationError(f"{self.name} failed to initialize at {stage}")
                init_log.info(f"{stage}: optimal")

            self._start_electrode()
            for side in SIDES:
                blk = getattr(self, f"{side}_electrode")
                blk.activate()
                for b in blk.values():
                    b.d.fix(0)
            solve_electrode("stage 3 (electrode at zero current)")

            self._set_electrode(True)
            for side in SIDES:
                cv = getattr(self, side)
                for (t, x, s), con in getattr(self, f"{side}_mass_transfer_eqn").items():
                    calculate_variable_from_constraint(cv.mass_transfer_term[t, x, "Liq", s], con)
                for b in getattr(self, f"{side}_electrode").values():
                    b.d.unfix()
            for t, con in self.current_eqn.items():
                calculate_variable_from_constraint(self.current[t], con)
            x1 = self._electrode_nodes()[0]
            t0 = self.flowsheet().time.first()
            dv_oc = value(
                self.oxidation_electrode[t0, x1].E_z - self.reduction_electrode[t0, x1].E_z
            )
            self.cell_voltage.fix(dv_oc)
            solve_electrode(f"stage 4 (transfer and closure at DV_oc = {dv_oc:.6g} V)")
            self.voltage_continuation(target, outlvl=outlvl, solver=solver, optarg=optarg)

        for side in SIDES:
            getattr(self, side).release_state(flags[side], outlvl)


def _scale_by(con: Any, magnitude: float) -> None:
    """Scale constraint con by 1/|magnitude| (constraint_scaling_transform, overwrite)."""
    constraint_scaling_transform(con, 1 / max(abs(magnitude), 1e-300), overwrite=True)


def _calculate_log_k_eq(sb: Any) -> None:
    """Set ``log_k_eq`` of each inherent reaction of state block sb from its constraint.

    The state-block initializer leaves ``log_k_eq`` at its default (1); ln K_10 is about -29,
    so the inherent equilibria would start far from their ln K. Each constraint gives ln K
    from the temperature and parameters only.

    Parameters
    ----------
    sb : StateBlockData
        Liquid state block; skipped if it has no inherent reactions.
    """
    if not sb.is_property_constructed("log_k_eq"):
        return
    for r, v in sb.log_k_eq.items():
        if not v.fixed:
            calculate_variable_from_constraint(v, sb.log_k_eq_constraint[r])
