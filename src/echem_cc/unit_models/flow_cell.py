r"""Steady-state electrochemical flow cell: unit scaffold (verdox_stack ``physics/cell.py``).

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

Electrode transfer N_j: the control volumes' ``mass_transfer_term`` is fixed at 0 in this
scaffold; the electrode equations (option A, felt by the semi-infinite first integral) will
set it to N_ST A_CS a_v Σ_i ν_ji <v_i>.

Parameters are read from three CSVs: the cell (``data/flow_cell_parameters.csv``,
:func:`flow_cell_parameters`), the felt (:data:`echem_cc.mass_transfer.felt.DEFAULT_PARAMETERS`)
and the electrode kinetics (:data:`echem_cc.properties.electrode.DEFAULT_PARAMETERS`).
"""

from os import PathLike
from pathlib import Path
from typing import Any

import idaes.logger as idaeslog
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
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.scaling import constraint_scaling_transform
from pyomo.common.config import ConfigValue, In
from pyomo.environ import Constraint, Expression, Param, Var, check_optimal_termination, value
from pyomo.environ import units as pyunits
from pyomo.opt import SolverResults
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from echem_cc.mass_transfer import felt
from echem_cc.properties import electrode
from echem_cc.properties.liquid import scale_log_concentrations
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
        (dimensionless), ``R_SEP`` (ohm m^2) and ``N_ELEM`` (finite elements), each as
        ``value * units``.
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
        Cell voltage DV, V; to be fixed by the user (not yet in any equation).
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

    # =============================================================================================
    # Initialization
    # =============================================================================================

    def _solve(self, opt: Any, solve_log: Any) -> SolverResults:
        """Rescale at the current values and solve the unit."""
        self.scale()
        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            return opt.solve(self, tee=slc.tee)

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
           fixed at 0.
        2. Rate reactions: the active extents freed, with the electrode length ramped over
           :data:`LENGTH_CONTINUATION` up to its fixed value.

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
            :data:`~echem_cc.unit_models.packed_absorber.IPOPT_OPTIONS`.

        Raises
        ------
        InitializationError
            If a stage does not converge.
        """
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")
        opt = get_solver(solver, {**IPOPT_OPTIONS, **(optarg or {})})

        def solve(stage: str) -> None:
            if not check_optimal_termination(self._solve(opt, solve_log)):
                raise InitializationError(f"{self.name} failed to initialize at {stage}")
            init_log.info(f"{stage}: optimal")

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

        for side in SIDES:
            getattr(self, side).release_state(flags[side], outlvl)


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
