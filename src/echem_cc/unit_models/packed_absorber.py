r"""Steady-state packed absorber, isothermal or adiabatic (verdox_pilot reference §4--§6).

Countercurrent gas-liquid column built from two ``ControlVolume1DBlock`` s on the staggered
finite-difference grid of the IDAES ``PackedColumn``: the vapor flows forward (x = 0 at the
bottom to x = 1 at the top) with a BACKWARD scheme, the liquid flows backward with a FORWARD
scheme, and liquid node x is paired with vapor node next(x). All interphase terms at vapor
node x (x > 0) use the vapor state at x and the liquid state at prev(x).

Liquid: the liquid property package (:mod:`echem_cc.properties.liquid`, SIT optional), with
the inherent equilibria from the state block, and the rate reactions of
:mod:`echem_cc.properties.liquid_reactions` per liquid volume A_CS f_L. Vapor: the vapor
property package (:mod:`echem_cc.properties.vapor`). No momentum balance: P is the unit's
``pressure`` at every node. With ``energy_balance`` = ``"isothermal"`` (default) T is the
unit's ``temperature`` at every node; with ``"adiabatic"`` each phase has an enthalpy balance
(below).

Gas-liquid transfer per unit length (mol m^-1 s^-1), the r_mt of §4 times the liquid volume
per length A_CS f_L:

.. math::

   N_j = K_ya_{e,j}A_{CS}\left(y_j - y_j^\ast\right), \qquad
   y_j^\ast = \frac{K_{pc,j}[j]}{P}, \qquad j \in \{\mathrm{CO_2}, \mathrm{O_2}\}

with K_ya_e,j from the film coefficients of Song (2018) evaluated at the node (§4),
E = 1 for O2 (§4.2) and, for CO2, E from :func:`~echem_cc.mass_transfer.enhancement.\
enhancement_factor` (§5.1) or a fixed value. The gas leaving each element is saturated with
water (§4.1), with a_w of the local liquid; the water flux follows from it:

.. math::

   y_{\mathrm{H_2O}} = \frac{a_w\,p_\mathrm{sat}(T_L)}{P}

Adiabatic energy balances per unit length (W m^-1), z in the vapor direction, after Saimpert
et al. (2013) Eqs. 18-19 with the sensible heat of the transferred species in the liquid only
(the printed equations put it in both phases), the interface at T_L, and the reaction heats of
the rate and inherent reactions:

.. math::

   \frac{dH_G}{dz} = -Q - \sum_j N_j h_{G,j}(T_G)

   -\frac{dH_L}{dz} = Q + \sum_j N_j\left[h_{G,j}(T_G) - h_{G,j}(T_L) + h_{L,j}(T_L)
   - \Delta_\mathrm{abs}H_j(T_L)\right] - \sum_r \xi_r\,\Delta_rH_r(T_L)

   Q = h a_e A_{CS}\left(T_G - T_L\right)

with H_G = Σ F_G,j h_G,j(T_G) and H_L = Σ F_L,j h_L,j(T_L) the enthalpy flows of the property
packages (h = 0 at T_ref in each phase), h a_e from
:func:`~echem_cc.mass_transfer.heat_transfer.heat_transfer_coefficient_area` (Saimpert Eq. 38,
D_G = D_CO2,g), Δ_abs H_j = Δ_sol H_j for CO2 and O2 and -Δ_vap H for H2O, and ξ_r the rate
and inherent extents per unit length. Equivalently G c_p,G dT_G/dz = -Q. The liquid sensible
enthalpy does not change with speciation (h_L,j = M_j h_w), so every reaction heat enters
explicitly; the ``heat_of_reaction`` of ``ControlVolume1DBlock`` covers the rate reactions
only, and the inherent reactions enter through its ``custom_term``. Q and N_j h_G,j(T_G)
appear with opposite signs at the same vapor-liquid node pair and cancel in the sum of the
two balances.
The initialization adds external heats per unit length to each phase, equal to the heat
that holds the isothermal solution, and ramps them to 0 (:data:`HEAT_CONTINUATION`).

Column parameters are read from a CSV (``data/packed_absorber_parameters.csv`` by default)
and the packing parameters from :data:`echem_cc.mass_transfer.packing.DEFAULT_PARAMETERS`.

Nothing in the equations is specific to absorption: N_j changes sign when y_j < y_j^*, so
the same unit describes desorbing columns with other feeds and parameter files.
"""

from collections.abc import Callable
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
from idaes.core.util.config import (
    is_physical_parameter_block,
    is_reaction_parameter_block,
)
from idaes.core.util.constants import Constants
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.model_serializer import StoreSpec, from_json, to_json
from idaes.core.util.scaling import constraint_scaling_transform
from idaes.models.properties.modular_properties.base.utility import get_method
from pyomo.common.config import ConfigBlock, ConfigValue, In
from pyomo.environ import (
    Constraint,
    Expression,
    Param,
    Var,
    check_optimal_termination,
    value,
)
from pyomo.environ import units as pyunits
from pyomo.opt import SolverResults
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from echem_cc.mass_transfer import packing
from echem_cc.mass_transfer.enhancement import enhancement_factor, pseudo_first_order_constant
from echem_cc.mass_transfer.heat_transfer import heat_transfer_coefficient_area
from echem_cc.properties.liquid import SOLVENT, dens_mass_water, scale_log_concentrations
from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "packed_absorber_parameters.csv"
"""Path: default column parameter CSV (pilot absorber, §8.3)."""

FILM_COMPONENTS = ("CO2", "O2")
"""tuple of str: components transferred through the two films (§4, §4.2)."""

TRANSFER_COMPONENTS = ("CO2", "O2", "H2O")
"""tuple of str: components transferred between the phases; H2O by saturation (§4.1)."""

INACTIVE_REACTIONS = ("R2", "R3", "R13", "R14")
"""tuple of str: default rate reactions without extent in the column; their extents are fixed
at 0. R2 and R3 follow from R1, R5 and R6 (K_2 = K_1 K_a,6, K_3 = K_1 K_a,5 K_a,6, §11.2); with
R1 an inherent reaction of the liquid package (``liquid_config(equilibrium=("R1",))``) they are
at equilibrium. The radical adducts of R13 and R14 are at concentrations (to about
1e-17 mol m^-3) far below the solver resolution and do not affect absorption. Names that are
not rate reactions of the reaction package are ignored."""

# --- Solver options ---------------------------------------------------------------------------

IPOPT_OPTIONS = {
    "linear_solver": "mumps",
    "bound_push": 1e-12,
    "mu_init": 1e-9,
    "max_iter": 1000,
}
"""dict: IPOPT options of every initialization solve.

- linear_solver: with MA27 most iterations of the transfer stages need Hessian perturbations
  up to 1e18 and many refactorizations; MUMPS does not. 20 elements initialize in about 6 s
  with MUMPS against about 105 s with MA27, to the same solution.
- bound_push, mu_init: the trace species sit at their zero bounds; the IPOPT defaults move
  them off their warm-start values by more than their own magnitude.
"""

WARM_IPOPT_OPTIONS = {**IPOPT_OPTIONS, "mu_init": 1e-3}
"""dict: IPOPT options of :meth:`PackedAbsorberData.solve_warm`. From a solved state, mu_init
1e-4 to 1e-2 converges feed changes of L x 0.5 to 2 and y_CO2 x 0.2 to 5 in 2-7 iterations;
mu_init 1e-9 takes 34-65."""

# --- Scaling ----------------------------------------------------------------------------------

FLOW_FLOOR = 1e-9
"""float: smallest flow resolved by the scaling, relative to the inlet flow of each phase.

Each balance is scaled by 1/max(|flow|, floor x inlet flow). Above the floor, a species is
resolved relative to its own flow; below it, relative to the phase flow, so a species at
1e-15 of the phase flow (the lean feed's trace carbon) does not make its balance stiff."""

DT_REF = 1.0
"""float: temperature resolution of the enthalpy-balance scaling, K. Each enthalpy balance is
divided by the inlet heat-capacity flow of its phase times DT_REF."""

COEFF_FLOOR = 1e-30
"""float: lower limit of a coefficient's magnitude in its scaling factor, in the coefficient's
units. The coefficients are positive at any physical state; the floor only guards against
division by zero at unset values."""

# --- Initialization continuation --------------------------------------------------------------

K_CONTINUATION = tuple(10 ** (k / 2) for k in range(-8, 1))
"""tuple of float: factors s of the K_ya_e continuation (1e-4 to 1, half decades). K_ya_e is
fixed at s times its value at the feed state, so the transfer grows from nearly zero; a full
step from no transfer to full transfer does not converge."""

E_CONTINUATION = (0.25, 0.5, 0.75, 1.0)
"""tuple of float: steps s of the continuation E = 1 + s (E_target - 1) from physical
absorption to the enhanced rate."""

HEAT_CONTINUATION = (0.25, 0.5, 0.75, 1.0)
"""tuple of float: steps s of the continuation from the isothermal to the adiabatic column.
The external heat of each phase is (1 - s) times the heat that holds the isothermal
solution."""


_PHASE_CONFIG = ConfigBlock()
_PHASE_CONFIG.declare(
    "property_package",
    ConfigValue(
        default=None,
        domain=is_physical_parameter_block,
        description="Property package of the phase",
    ),
)
_PHASE_CONFIG.declare(
    "property_package_args",
    ConfigValue(default={}, description="Arguments for the property package state blocks"),
)


@declare_process_block_class("PackedAbsorber")
class PackedAbsorberData(UnitModelBlockData):
    r"""Steady-state countercurrent packed absorber, isothermal or adiabatic (§4--§6).

    Attributes
    ----------
    vapor_phase : ControlVolume1DBlock
        Vapor control volume; componentTotal balances with mass transfer.
    liquid_phase : ControlVolume1DBlock
        Liquid control volume; componentTotal balances with rate reactions and mass transfer.
    diameter_column : pyomo Var
        Column diameter D_COL, m; fixed at build from the CSV.
    length_column : pyomo Var
        Packed height H_COL, m; fixed at build from the CSV.
    area_column : pyomo Expression
        Cross-sectional area A_CS = π D_COL^2 / 4, m^2 (§6).
    holdup_liq : pyomo Var
        Liquid holdup fraction f_L, dimensionless; fixed. With ``holdup`` = 1 it is set from
        the liquid inlet by :meth:`initialize` and :meth:`solve_warm`.
    temperature : pyomo Var
        Column temperature, K; to be fixed by the user. With ``energy_balance`` =
        ``"adiabatic"`` only the temperature of the isothermal initialization stages.
    pressure : pyomo Var
        Column pressure, Pa; to be fixed by the user.
    k_L : pyomo Var
        CO2 liquid-film coefficient (§4), m s^-1, per vapor node.
    k_La_e, k_ya_e, K_ya_e : pyomo Var
        Liquid-film (s^-1), gas-film and overall (mol m^-3 s^-1) volumetric coefficients of
        CO2 and O2 (§4, §4.2), per vapor node.
    enhancement_factor : pyomo Var
        CO2 enhancement factor E, dimensionless, per vapor node; fixed with
        ``enhancement`` = ``"fixed"``.
    interphase_mass_transfer : pyomo Var
        Gas-to-liquid transfer N_j of CO2, O2 and H2O per unit length, mol m^-1 s^-1, per vapor
        node.
    h_a_e : pyomo Var
        Volumetric gas-liquid heat-transfer coefficient h a_e, W m^-3 K^-1, per vapor node;
        adiabatic only.
    interphase_heat_transfer : pyomo Var
        Gas-to-liquid convective heat Q per unit length, W m^-1, per vapor node; adiabatic
        only.
    heat_external_vapor, heat_external_liquid : pyomo Param
        External heat per unit length of each phase, W m^-1, per node; 0 (adiabatic) except
        during the initialization; adiabatic only.
    co2_capture : pyomo Expression
        Fraction of the CO2 entering with the gas that is absorbed, dimensionless.
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.dynamic = False
    CONFIG.get("dynamic")._domain = In([False])
    CONFIG.has_holdup = False
    CONFIG.get("has_holdup")._domain = In([False])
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
            description="Rate reactions with zero extent in the column",
        ),
    )
    CONFIG.declare(
        "enhancement",
        ConfigValue(
            default="model",
            domain=In(["model", "fixed"]),
            description="CO2 enhancement factor: 'model' (§5.1) or 'fixed' (user value)",
        ),
    )
    CONFIG.declare(
        "holdup",
        ConfigValue(
            default=None,
            domain=In([None, 0, 1]),
            description="Holdup: 0 fixed f_L, 1 Billet-Schultes (default HOLDUP of the CSV)",
        ),
    )
    CONFIG.declare(
        "energy_balance",
        ConfigValue(
            default="isothermal",
            domain=In(["isothermal", "adiabatic"]),
            description="'isothermal' (T = temperature) or 'adiabatic' (enthalpy balances)",
        ),
    )
    CONFIG.declare(
        "parameter_path",
        ConfigValue(default=None, description="Column parameter CSV"),
    )
    CONFIG.declare(
        "packing_path",
        ConfigValue(default=None, description="Packing parameter CSV"),
    )
    CONFIG.declare("vapor_phase", _PHASE_CONFIG(description="Vapor phase arguments"))
    CONFIG.declare("liquid_phase", _PHASE_CONFIG(description="Liquid phase arguments"))
    CONFIG.liquid_phase.declare(
        "reaction_package",
        ConfigValue(
            default=None,
            domain=is_reaction_parameter_block,
            description="Liquid reaction package",
        ),
    )
    CONFIG.liquid_phase.declare(
        "reaction_package_args",
        ConfigValue(default={}, description="Arguments for the reaction blocks"),
    )

    # =============================================================================================
    # Build
    # =============================================================================================

    def build(self) -> None:
        """Build the column.

        Raises
        ------
        ConfigurationError
            If a property or reaction package is missing, a package lacks a transferred
            component, or HOLDUP is not 0 or 1.
        """
        super().build()
        cfg = self.config
        self._check_packages()
        par = read_parameters(cfg.parameter_path or DEFAULT_PARAMETERS)
        pk = read_parameters(cfg.packing_path or packing.DEFAULT_PARAMETERS)
        nfe = int(par["N_ELEM"][0]) if cfg.finite_elements is None else cfg.finite_elements
        self.holdup_mode = int(par["HOLDUP"][0]) if cfg.holdup is None else cfg.holdup
        self.adiabatic = cfg.energy_balance == "adiabatic"
        if self.holdup_mode not in (0, 1):
            raise ConfigurationError(f"{self.name}: HOLDUP must be 0 or 1")

        self._build_geometry(par, pk)
        self._build_control_volumes(nfe)
        self._build_isothermal_isobaric()
        self._build_rate_reactions()
        self._build_film_coefficients()
        self._build_transfer()
        if self.adiabatic:
            self._build_heat_transfer()
        self._build_ports_and_outputs()

    def _check_packages(self) -> None:
        """Raise ConfigurationError for missing packages or transferred components."""
        cfg = self.config
        vap, liq = cfg.vapor_phase.property_package, cfg.liquid_phase.property_package
        if vap is None or liq is None:
            raise ConfigurationError(f"{self.name}: both property packages are required")
        if cfg.liquid_phase.reaction_package is None:
            raise ConfigurationError(f"{self.name}: a liquid reaction package is required")
        for j in TRANSFER_COMPONENTS:
            for phase, pkg in (("vapor", vap), ("liquid", liq)):
                if j not in pkg.component_list:
                    raise ConfigurationError(f"{self.name}: {phase} package lacks {j}")

    def _build_geometry(self, par: dict, pk: dict) -> None:
        """Create the column dimensions, holdup, operating conditions and packing Params."""
        u = pyunits
        self.diameter_column = Var(units=u.m, doc="Column diameter")
        self.length_column = Var(units=u.m, doc="Packed height")
        self.holdup_liq = Var(bounds=(0, 1), units=u.dimensionless, doc="Liquid holdup fraction")
        for v, key in (
            (self.diameter_column, "D_COL"),
            (self.length_column, "H_COL"),
            (self.holdup_liq, "f_L"),
        ):
            v.fix(u.convert_value(par[key][0], par[key][1], u.get_units(v)))
        self.temperature = Var(initialize=298.15, units=u.K, doc="Column temperature")
        self.pressure = Var(initialize=101325, units=u.Pa, doc="Column pressure")

        # §6
        self.area_column = Expression(
            expr=Constants.pi / 4 * self.diameter_column**2, doc="Cross-sectional area"
        )

        def _param(key: str, doc: str) -> Param:
            return Param(initialize=pk[key][0], units=pk[key][1], mutable=True, doc=doc)

        self.packing_area = _param("a", "Packing specific area")
        self.packing_angle = _param("alpha_pack", "Packing corrugation angle")
        self.packing_void_fraction = _param("eps_pack", "Packing void fraction")
        self.packing_C_h = _param("C_h", "Packing hydraulic area constant")
        self.holdup_liq_min = _param("f_L_MIN", "Lower limit of the calculated holdup")

    def _build_control_volumes(self, nfe: int) -> None:
        """Create the staggered vapor (forward, BACKWARD) and liquid (backward, FORWARD) volumes."""
        self._add_control_volume("vapor_phase", nfe, FlowDirection.forward, "BACKWARD")
        self._add_control_volume("liquid_phase", nfe, FlowDirection.backward, "FORWARD")
        # Phase areas: not in the steady-state balances (no holdup); they fix the CV area Vars
        self.vapor_phase_area = Constraint(
            expr=self.vapor_phase.area
            == self.area_column * (self.packing_void_fraction - self.holdup_liq)
        )
        self.liquid_phase_area = Constraint(
            expr=self.liquid_phase.area == self.area_column * self.holdup_liq
        )

    def _add_control_volume(
        self, name: str, nfe: int, direction: FlowDirection, scheme: str
    ) -> None:
        """Add a steady-state 1D control volume with componentTotal balances and transfer.

        The phase with a reaction package in its config (the liquid) also gets reaction blocks
        and rate reactions. With ``energy_balance`` = ``"adiabatic"`` each volume gets a total
        enthalpy balance with heat and enthalpy transfer; the liquid also gets the heats of the
        rate reactions and, as custom term, of the inherent reactions.
        """
        phase_cfg = self.config[name]
        reactive = "reaction_package" in phase_cfg
        kw = {}
        if reactive:
            kw = {
                "reaction_package": phase_cfg.reaction_package,
                "reaction_package_args": phase_cfg.reaction_package_args,
            }
        cv = ControlVolume1DBlock(
            transformation_method="dae.finite_difference",
            transformation_scheme=scheme,
            finite_elements=nfe,
            dynamic=False,
            has_holdup=False,
            area_definition=DistributedVars.uniform,
            property_package=phase_cfg.property_package,
            property_package_args=phase_cfg.property_package_args,
            **kw,
        )
        self.add_component(name, cv)
        cv.add_geometry(flow_direction=direction, length_var=self.length_column)
        cv.add_state_blocks(information_flow=direction, has_phase_equilibrium=False)
        if reactive:
            cv.add_reaction_blocks(has_equilibrium=False)
        cv.add_material_balances(
            balance_type=MaterialBalanceType.componentTotal,
            has_rate_reactions=reactive,
            has_phase_equilibrium=False,
            has_mass_transfer=True,
        )
        if self.adiabatic:
            cv.add_total_enthalpy_balances(
                has_heat_of_reaction=reactive,
                has_heat_transfer=True,
                has_enthalpy_transfer=True,
                custom_term=_inherent_heat(cv) if reactive else None,
            )
        cv.apply_transformation()

    def _build_isothermal_isobaric(self) -> None:
        """Set T and P of every non-inlet state to the unit's temperature and pressure.

        Creates ``vapor_temperature_eqn``, ``vapor_pressure_eqn``, ``liquid_temperature_eqn``
        and ``liquid_pressure_eqn``; the inlet states take T and P from the ports. With
        ``energy_balance`` = ``"adiabatic"`` the temperature equations are deactivated; the
        initialization uses them.
        """
        time = self.flowsheet().time
        phases = (
            ("vapor", self.vapor_phase, self.vapor_phase.length_domain.first()),
            ("liquid", self.liquid_phase, self.liquid_phase.length_domain.last()),
        )
        for phase, cv, x_in in phases:
            for prop, target in (("temperature", self.temperature), ("pressure", self.pressure)):

                def rule(b: Any, t: Any, x: Any, cv=cv, x_in=x_in, prop=prop, target=target) -> Any:
                    if x == x_in:
                        return Constraint.Skip
                    return getattr(cv.properties[t, x], prop) == target

                self.add_component(
                    f"{phase}_{prop}_eqn",
                    Constraint(time, cv.length_domain, rule=rule, doc=f"Uniform {phase} {prop}"),
                )
        if self.adiabatic:
            for con in self._temperature_eqns():
                con.deactivate()

    def _temperature_eqns(self) -> list[Any]:
        """The uniform-temperature constraints of both phases."""
        return [self.vapor_temperature_eqn, self.liquid_temperature_eqn]

    def _build_rate_reactions(self) -> None:
        """Set the rate extents per unit length, A_CS f_L r_k (§6); inactive extents fixed at 0."""
        time = self.flowsheet().time
        lx = self.liquid_phase.length_domain
        extent = self.liquid_phase.rate_reaction_extent
        inactive = set(self.config.inactive_reactions)

        @self.Constraint(time, lx, self._active_reactions(), doc="Rate extent per unit length")
        def rate_reaction_extent_eqn(b: Any, t: Any, x: Any, r: str) -> Any:
            if x == lx.last():
                return Constraint.Skip
            rate = b.liquid_phase.reactions[t, x].reaction_rate[r]
            return extent[t, x, r] == b.area_column * b.holdup_liq * rate

        for (_, _, r), v in extent.items():
            if r in inactive:
                v.fix(0)

    def _active_reactions(self) -> list[str]:
        """Rate reactions of the package that are not in ``inactive_reactions``."""
        idx = self.config.liquid_phase.reaction_package.rate_reaction_idx
        return [r for r in idx if r not in self.config.inactive_reactions]

    # Interphase terms live on the vapor nodes x > 0; x = 0 is the vapor inlet

    def _transfer_nodes(self) -> list[tuple[Any, Any]]:
        """(t, x) of the vapor nodes with transfer (x > 0)."""
        vx = self.vapor_phase.length_domain
        return [(t, x) for t in self.flowsheet().time for x in vx if x != vx.first()]

    def _liquid_at(self, t: Any, x: Any) -> tuple[Any, Any]:
        """Return the liquid state and reaction blocks paired with vapor node x."""
        xl = self.vapor_phase.length_domain.prev(x)
        return self.liquid_phase.properties[t, xl], self.liquid_phase.reactions[t, xl]

    def _node_constraint(self, name: str, rule: Callable, *sets: Any, doc: str) -> None:
        """Add a Constraint over (t, x, *sets) that skips the vapor inlet node x = 0."""
        x0 = self.vapor_phase.length_domain.first()

        def _rule(b: Any, t: Any, x: Any, *idx: Any) -> Any:
            return Constraint.Skip if x == x0 else rule(b, t, x, *idx)

        time, vx = self.flowsheet().time, self.vapor_phase.length_domain
        self.add_component(name, Constraint(time, vx, *sets, rule=_rule, doc=doc))

    def _build_film_coefficients(self) -> None:
        """Create the superficial velocities, film and overall coefficients and E (§4, §5.1)."""
        time, vx = self.flowsheet().time, self.vapor_phase.length_domain
        x0 = vx.first()
        u = pyunits
        vol_coeff = u.mol / u.m**3 / u.s

        self.k_L = Var(time, vx, initialize=1e-4, units=u.m / u.s, doc="CO2 k_L")
        self.k_La_e = Var(time, vx, FILM_COMPONENTS, initialize=1e-2, units=u.s**-1, doc="k_La_e")
        self.k_ya_e = Var(time, vx, FILM_COMPONENTS, initialize=50, units=vol_coeff, doc="k_ya_e")
        self.K_ya_e = Var(time, vx, FILM_COMPONENTS, initialize=1, units=vol_coeff, doc="K_ya_e")
        self.enhancement_factor = Var(
            time, vx, initialize=1, units=u.dimensionless, doc="CO2 enhancement factor"
        )
        if self.config.enhancement == "fixed":
            self.enhancement_factor.fix(1)

        @self.Expression(time, vx, doc="Liquid superficial velocity u_L")
        def velocity_liq(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Expression.Skip
            return b._liquid_at(t, x)[0].flow_vol / b.area_column

        @self.Expression(time, vx, doc="Gas superficial velocity u_G")
        def velocity_vap(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Expression.Skip
            return b.vapor_phase.properties[t, x].flow_vol / b.area_column

        def _rho(ls: Any) -> Any:
            return dens_mass_water(ls.params.get_component(SOLVENT), ls.temperature)

        # §4: Song (2018) k_L of CO2, for the film thickness x_L = D_CO2 / k_L (§5.1)
        def k_L_rule(b: Any, t: Any, x: Any) -> Any:
            ls, _ = b._liquid_at(t, x)
            return b.k_L[t, x] == packing.liquid_film_coefficient(
                b.velocity_liq[t, x],
                ls.diffus_phase_comp["Liq", "CO2"],
                ls.visc_d_phase["Liq"],
                _rho(ls),
                b.packing_area,
                b.length_column,
            )

        # §4, §4.2: k_La_e with the diffusivity of each component
        def k_La_e_rule(b: Any, t: Any, x: Any, j: str) -> Any:
            ls, _ = b._liquid_at(t, x)
            return b.k_La_e[t, x, j] == packing.liquid_film_coefficient_area(
                b.velocity_liq[t, x],
                ls.diffus_phase_comp["Liq", j],
                ls.visc_d_phase["Liq"],
                _rho(ls),
                ls.surf_tens_phase["Liq"],
                b.packing_area,
                b.length_column,
            )

        # §4, §4.2: k_ya_e with the gas diffusivity of each component
        def k_ya_e_rule(b: Any, t: Any, x: Any, j: str) -> Any:
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            return b.k_ya_e[t, x, j] == packing.gas_film_coefficient_area(
                b.velocity_liq[t, x],
                b.velocity_vap[t, x],
                b.packing_area,
                b.packing_angle,
                _rho(ls),
                ls.surf_tens_phase["Liq"],
                vs.diffus_phase_comp["Vap", j],
                vs.visc_d_phase["Vap"],
                vs.dens_mol_phase["Vap"],
            )

        # §4 (CO2, with E) and §4.2 (O2, E = 1)
        def K_ya_e_rule(b: Any, t: Any, x: Any, j: str) -> Any:
            ls, _ = b._liquid_at(t, x)
            E = b.enhancement_factor[t, x] if j == "CO2" else 1
            return b.K_ya_e[t, x, j] == packing.overall_coefficient_area(
                b.k_ya_e[t, x, j],
                b.k_La_e[t, x, j],
                ls.henry["Liq", j],
                b.vapor_phase.properties[t, x].pressure,
                E,
            )

        self._node_constraint("k_L_eqn", k_L_rule, doc="CO2 liquid-film coefficient")
        self._node_constraint(
            "k_La_e_eqn", k_La_e_rule, FILM_COMPONENTS, doc="Liquid-film volumetric coefficient"
        )
        self._node_constraint(
            "k_ya_e_eqn", k_ya_e_rule, FILM_COMPONENTS, doc="Gas-film volumetric coefficient"
        )
        self._node_constraint(
            "K_ya_e_eqn", K_ya_e_rule, FILM_COMPONENTS, doc="Overall volumetric coefficient"
        )
        if self.config.enhancement == "model":
            self._node_constraint(
                "enhancement_factor_eqn",
                lambda b, t, x: b.enhancement_factor[t, x] == b._enhancement_model(t, x),
                doc="CO2 enhancement factor",
            )

    def _enhancement_model(self, t: Any, x: Any) -> Any:
        """E of §5.1 at vapor node x, from the paired liquid state and k_L."""
        ls, rb = self._liquid_at(t, x)
        return enhancement_factor(
            ls.diffus_phase_comp["Liq", "CO2"], pseudo_first_order_constant(rb), self.k_L[t, x]
        )

    def _build_transfer(self) -> None:
        """Create the transfer rates N_j and couple them to the control volumes (§4, §4.1)."""
        time, vx = self.flowsheet().time, self.vapor_phase.length_domain
        lx = self.liquid_phase.length_domain
        self.interphase_mass_transfer = Var(
            time,
            vx,
            TRANSFER_COMPONENTS,
            initialize=0,
            units=pyunits.mol / pyunits.m / pyunits.s,
            doc="Gas-to-liquid transfer per unit length",
        )

        # §4, §4.2: N = r_mt A_CS f_L = K_ya_e A_CS (y - y*)
        def two_film_rule(b: Any, t: Any, x: Any, j: str) -> Any:
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            y_eq = ls.henry["Liq", j] * ls.conc_mol_phase_comp_true["Liq", j] / vs.pressure
            return b.interphase_mass_transfer[t, x, j] == (
                b.K_ya_e[t, x, j] * b.area_column * (vs.mole_frac_comp[j] - y_eq)
            )

        # §4.1: gas leaving each element saturated, a_w of the local liquid
        def saturation_rule(b: Any, t: Any, x: Any) -> Any:
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            a_w = ls.act_phase_comp_true["Liq", SOLVENT]
            return vs.mole_frac_comp[SOLVENT] == a_w * ls.pressure_sat_comp[SOLVENT] / vs.pressure

        def vapor_rule(b: Any, t: Any, x: Any, j: str) -> Any:
            term = b.vapor_phase.mass_transfer_term[t, x, "Vap", j]
            n = b.interphase_mass_transfer[t, x, j] if j in TRANSFER_COMPONENTS else 0
            return term == -n

        self._node_constraint(
            "interphase_mass_transfer_eqn",
            two_film_rule,
            FILM_COMPONENTS,
            doc="Two-film transfer rate",
        )
        self._node_constraint("vapor_saturation_eqn", saturation_rule, doc="Water saturation")
        self._node_constraint(
            "vapor_mass_transfer_eqn",
            vapor_rule,
            self.vapor_phase.config.property_package.component_list,
            doc="Vapor transfer term",
        )

        # Liquid node x receives the transfer of vapor node next(x); x = 1 is the liquid inlet
        @self.Constraint(
            time,
            lx,
            self.liquid_phase.config.property_package.component_list,
            doc="Liquid transfer term",
        )
        def liquid_mass_transfer_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == lx.last():
                return Constraint.Skip
            term = b.liquid_phase.mass_transfer_term[t, x, "Liq", j]
            n = b.interphase_mass_transfer[t, vx.next(x), j] if j in TRANSFER_COMPONENTS else 0
            return term == n

    def _build_heat_transfer(self) -> None:
        r"""Create h a_e, Q and the heat and enthalpy transfer terms of both volumes.

        Saimpert et al. (2013) Eqs. 18, 19 and 38, with the sensible heat of the transferred
        species in the liquid only. At vapor node x, with T_L the liquid temperature at prev(x):

        .. math::

           Q = h a_e A_{CS}\left(T_G - T_L\right)

           E_G = -\sum_j N_j h_{G,j}(T_G), \qquad
           E_L = \sum_j N_j\left[h_{G,j}(T_G) - h_{G,j}(T_L) + h_{L,j}(T_L)
           - \Delta_\mathrm{abs}H_j(T_L)\right]

        The vapor volume gets heat -Q + q_G and enthalpy transfer E_G at x; the liquid volume
        gets heat Q + q_L and enthalpy transfer E_L at prev(x). q_G and q_L are the external
        heats per unit length ``heat_external_vapor`` and ``heat_external_liquid``, zero for
        the adiabatic column; the initialization ramps them from the isothermal values to 0.
        """
        time, vx = self.flowsheet().time, self.vapor_phase.length_domain
        lx = self.liquid_phase.length_domain
        u = pyunits
        self.h_a_e = Var(time, vx, initialize=1e3, units=u.W / u.m**3 / u.K, doc="Volumetric h a_e")
        self.interphase_heat_transfer = Var(
            time, vx, initialize=0, units=u.W / u.m, doc="Gas-to-liquid heat per unit length"
        )
        self.heat_external_vapor = Param(
            time, vx, initialize=0, mutable=True, units=u.W / u.m, doc="External heat, vapor"
        )
        self.heat_external_liquid = Param(
            time, lx, initialize=0, mutable=True, units=u.W / u.m, doc="External heat, liquid"
        )

        # Saimpert Eq. 38, k_y a_e form, D_G = D_CO2,g
        def h_a_e_rule(b: Any, t: Any, x: Any) -> Any:
            vs = b.vapor_phase.properties[t, x]
            return b.h_a_e[t, x] == heat_transfer_coefficient_area(
                b.k_ya_e[t, x, "CO2"],
                vs.cp_mol_phase["Vap"],
                vs.dens_mol_phase["Vap"],
                vs.therm_cond_phase["Vap"],
                vs.diffus_phase_comp["Vap", "CO2"],
            )

        def q_rule(b: Any, t: Any, x: Any) -> Any:
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            return b.interphase_heat_transfer[t, x] == (
                b.h_a_e[t, x] * b.area_column * (vs.temperature - ls.temperature)
            )

        self._node_constraint("h_a_e_eqn", h_a_e_rule, doc="Heat-transfer coefficient")
        self._node_constraint("interphase_heat_transfer_eqn", q_rule, doc="Convective heat")
        self._node_constraint(
            "vapor_heat_eqn",
            lambda b, t, x: (
                b.vapor_phase.heat[t, x]
                == -b.interphase_heat_transfer[t, x] + b.heat_external_vapor[t, x]
            ),
            doc="Vapor heat term",
        )
        self._node_constraint(
            "vapor_enthalpy_transfer_eqn",
            lambda b, t, x: b.vapor_phase.enthalpy_transfer[t, x] == b._enthalpy_transfer(t, x)[0],
            doc="Vapor enthalpy transfer term",
        )

        # Liquid node x receives the terms of vapor node next(x); x = 1 is the liquid inlet
        @self.Constraint(time, lx, doc="Liquid heat term")
        def liquid_heat_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == lx.last():
                return Constraint.Skip
            return (
                b.liquid_phase.heat[t, x]
                == b.interphase_heat_transfer[t, vx.next(x)] + b.heat_external_liquid[t, x]
            )

        @self.Constraint(time, lx, doc="Liquid enthalpy transfer term")
        def liquid_enthalpy_transfer_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == lx.last():
                return Constraint.Skip
            return b.liquid_phase.enthalpy_transfer[t, x] == b._enthalpy_transfer(t, vx.next(x))[1]

    def _enthalpy_transfer(self, t: Any, x: Any) -> tuple[Any, Any]:
        """Return the enthalpy transfer (E_G, E_L) of vapor node x, W m^-1.

        See :meth:`_build_heat_transfer`; E_L is applied at liquid node prev(x).
        """
        ls, _ = self._liquid_at(t, x)
        vs = self.vapor_phase.properties[t, x]
        e_g, e_l = 0, 0
        for j in TRANSFER_COMPONENTS:
            n = self.interphase_mass_transfer[t, x, j]
            h_g = vs.enth_mol_phase_comp["Vap", j]
            h_g_tl = get_method(vs, "enth_mol_ig_comp", j)(
                vs, vs.params.get_component(j), ls.temperature
            )
            dh_abs = -ls.dh_vap_H2O if j == SOLVENT else ls.dh_sol_comp[j]
            e_g -= n * h_g
            e_l += n * (h_g - h_g_tl + ls.enth_mol_phase_comp["Liq", j] - dh_abs)
        return e_g, e_l

    def _energy_eqns(self) -> list[Any]:
        """Enthalpy balances, Q and the heat and enthalpy transfer links (adiabatic)."""
        return [
            self.vapor_phase.enthalpy_balances,
            self.liquid_phase.enthalpy_balances,
            self.interphase_heat_transfer_eqn,
            self.vapor_heat_eqn,
            self.vapor_enthalpy_transfer_eqn,
            self.liquid_heat_eqn,
            self.liquid_enthalpy_transfer_eqn,
        ]

    def _build_ports_and_outputs(self) -> None:
        """Create the four ports and ``co2_capture``."""
        self.add_inlet_port(name="vapor_inlet", block=self.vapor_phase)
        self.add_outlet_port(name="vapor_outlet", block=self.vapor_phase)
        self.add_inlet_port(name="liquid_inlet", block=self.liquid_phase)
        self.add_outlet_port(name="liquid_outlet", block=self.liquid_phase)

        vx = self.vapor_phase.length_domain

        @self.Expression(self.flowsheet().time, doc="CO2 capture fraction")
        def co2_capture(b: Any, t: Any) -> Any:
            v_in = b.vapor_phase.properties[t, vx.first()]
            v_out = b.vapor_phase.properties[t, vx.last()]
            n_in = v_in.flow_mol * v_in.mole_frac_comp["CO2"]
            return 1 - v_out.flow_mol * v_out.mole_frac_comp["CO2"] / n_in

    # =============================================================================================
    # Holdup and scaling
    # =============================================================================================

    def holdup_from_inlet(self, t: Any = None) -> float:
        """Return the Billet-Schultes holdup f_L (§4) at the current liquid inlet state.

        Parameters
        ----------
        t : float, optional
            Time point; defaults to the first.

        Returns
        -------
        float
            Holdup fraction f_L, dimensionless, limited to f_L >= f_L,min.
        """
        t = self.flowsheet().time.first() if t is None else t
        ls = self.liquid_phase.properties[t, self.liquid_phase.length_domain.last()]
        return value(
            packing.holdup(
                ls.flow_vol / self.area_column,
                ls.visc_d_phase["Liq"],
                dens_mass_water(ls.params.get_component(SOLVENT), ls.temperature),
                self.packing_area,
                self.packing_C_h,
                self.holdup_liq_min,
            )
        )

    def _set_holdup(self) -> None:
        """With ``holdup`` = 1, fix f_L at the Billet-Schultes value of the liquid inlet."""
        if self.holdup_mode == 1:
            self.holdup_liq.fix(self.holdup_from_inlet())

    def scale(self, floor: float = FLOW_FLOOR) -> None:
        """Scale the unit's constraints at the current values; call before each solve.

        Each constraint is divided by the magnitude of its terms
        (``constraint_scaling_transform``), with flows limited below by floor times the inlet
        flow of the phase (:data:`FLOW_FLOOR`):

        - log concentrations: by the concentration, floored at floor times the total inlet
          concentration (the concentration equivalent of the flow floor);
        - material balances: by the component flow;
        - rate extents: by the gross forward rate (the net rate vanishes at equilibrium);
        - transfer rates and CV transfer terms: by the transfer driving force or the term;
        - film coefficients and E: by their value;
        - adiabatic: enthalpy balances and enthalpy flows by the inlet heat-capacity flow of
          the phase times :data:`DT_REF` (or the enthalpy flow if larger), Q by
          h a_e A_CS DT_REF or Q, and the heat and enthalpy transfer terms by their value,
          floored at floor times the smaller inlet heat-capacity flow times DT_REF per length.

        Parameters
        ----------
        floor : float, optional
            Smallest resolved flow relative to the inlet flow of each phase, dimensionless.
        """
        t0 = self.flowsheet().time.first()
        lin = self.liquid_phase.properties[t0, self.liquid_phase.length_domain.last()]
        vin = self.vapor_phase.properties[t0, self.vapor_phase.length_domain.first()]
        n_liq = sum(value(v) for v in lin.flow_mol_comp.values())
        f_l = floor * n_liq
        f_v = floor * value(vin.flow_mol)
        f_n = min(f_l, f_v) / value(self.length_column)  # per unit length

        def _sc(con: Any, magnitude: float, lo: float) -> None:
            constraint_scaling_transform(con, 1 / max(abs(magnitude), lo), overwrite=True)

        # Log concentrations
        c_floor = floor * n_liq / value(lin.flow_vol)
        for sb in self.liquid_phase.properties.values():
            if sb.is_property_constructed("log_conc_mol_phase_comp_true"):
                scale_log_concentrations(sb, floor=c_floor)

        # Material balances
        for (t, x, j), con in self.liquid_phase.material_balances.items():
            _sc(con, value(self.liquid_phase.properties[t, x].flow_mol_comp[j]), f_l)
        for (t, x, j), con in self.vapor_phase.material_balances.items():
            vs = self.vapor_phase.properties[t, x]
            _sc(con, value(vs.flow_mol * vs.mole_frac_comp[j]), f_v)

        # Rate extents: A_CS f_L k_f prod c_i^-nu_i over the reactants
        stoich = self.config.liquid_phase.reaction_package.rate_reaction_stoichiometry
        vol = value(self.area_column * self.holdup_liq)
        for (t, x, r), con in self.rate_reaction_extent_eqn.items():
            c = self.liquid_phase.properties[t, x].conc_mol_phase_comp_true
            fwd = vol * value(self.liquid_phase.reactions[t, x].k_rxn[r])
            for (rr, p, j), nu in stoich.items():
                if rr == r and nu < 0:
                    fwd *= value(c[p, j]) ** -nu
            net = value(self.liquid_phase.rate_reaction_extent[t, x, r])
            _sc(con, max(fwd, abs(net)), f_n)

        # Transfer: N at y* = 0 (K_ya_e A_CS y) or the current N if larger
        for (t, x, j), con in self.interphase_mass_transfer_eqn.items():
            vs = self.vapor_phase.properties[t, x]
            n_ref = value(self.K_ya_e[t, x, j] * self.area_column * vs.mole_frac_comp[j])
            _sc(con, max(n_ref, abs(value(self.interphase_mass_transfer[t, x, j]))), f_n)
        for (t, x, j), con in self.vapor_mass_transfer_eqn.items():
            _sc(con, value(self.vapor_phase.mass_transfer_term[t, x, "Vap", j]), f_n)
        for (t, x, j), con in self.liquid_mass_transfer_eqn.items():
            _sc(con, value(self.liquid_phase.mass_transfer_term[t, x, "Liq", j]), f_n)

        # Coefficients
        for eqn, var in self._coefficient_eqns():
            for k, con in eqn.items():
                _sc(con, value(var[k]), COEFF_FLOOR)

        if self.adiabatic:
            self._scale_energy(_sc, floor, vin, lin)

    def _scale_energy(self, _sc: Callable, floor: float, vin: Any, lin: Any) -> None:
        """Scale the enthalpy balances and heat-transfer constraints (see :meth:`scale`)."""
        dt = DT_REF * pyunits.K
        e_v = value(vin.flow_mol * vin.cp_mol_phase["Vap"] * dt)
        e_l = value(sum(lin.flow_mol_comp.values()) * lin.cp_mol_phase["Liq"] * dt)
        for cv, e in ((self.vapor_phase, e_v), (self.liquid_phase, e_l)):
            for con in cv.enthalpy_balances.values():
                _sc(con, e, e)
            for k, con in cv.enthalpy_flow_linking_constraint.items():
                _sc(con, value(cv._enthalpy_flow[k]), e)
        e_n = floor * min(e_v, e_l) / value(self.length_column)  # per unit length
        for k, con in self.interphase_heat_transfer_eqn.items():
            q_ref = value(self.h_a_e[k] * self.area_column * dt)
            _sc(con, max(q_ref, abs(value(self.interphase_heat_transfer[k]))), e_n)
        for eqn, var in (
            (self.vapor_heat_eqn, self.vapor_phase.heat),
            (self.vapor_enthalpy_transfer_eqn, self.vapor_phase.enthalpy_transfer),
            (self.liquid_heat_eqn, self.liquid_phase.heat),
            (self.liquid_enthalpy_transfer_eqn, self.liquid_phase.enthalpy_transfer),
        ):
            for k, con in eqn.items():
                _sc(con, value(var[k]), e_n)

    def _film_eqns(self) -> list[tuple[Any, Any]]:
        """(Constraint, Var) of the film and overall coefficients and, adiabatic, h a_e."""
        return [
            (self.k_L_eqn, self.k_L),
            (self.k_La_e_eqn, self.k_La_e),
            (self.k_ya_e_eqn, self.k_ya_e),
            (self.K_ya_e_eqn, self.K_ya_e),
        ] + ([(self.h_a_e_eqn, self.h_a_e)] if self.adiabatic else [])

    def _coefficient_eqns(self) -> list[tuple[Any, Any]]:
        """(Constraint, Var) of the film coefficients and, with the E model, E."""
        eqns = self._film_eqns()
        if self.config.enhancement == "model":
            eqns.append((self.enhancement_factor_eqn, self.enhancement_factor))
        return eqns

    # =============================================================================================
    # Solves
    # =============================================================================================

    def save_state(self, path: str | PathLike) -> None:
        """Save the values, fixed flags and active flags of the unit with ``to_json``.

        Parameters
        ----------
        path : str or os.PathLike
            Output file; gzipped if it ends in ``.gz``.
        """
        to_json(self, fname=str(path), gz=str(path).endswith(".gz"), human_read=False)

    def solve_warm(
        self,
        state: str | PathLike | dict | None = None,
        outlvl: int = idaeslog.NOTSET,
        solver: str | None = None,
        optarg: dict | None = None,
    ) -> SolverResults:
        """Solve the unit once from the current values or from a saved state.

        For a feed close to a solved state, e.g. after changing the fixed inlets of an
        initialized unit. The saved values are loaded into the unfixed Vars only, so the
        inlets and other values fixed on the unit are kept. With ``holdup`` = 1, f_L is
        re-fixed at the Billet-Schultes value of the current liquid inlet (§4). The unit is
        rescaled at the current values and IPOPT is run with :data:`WARM_IPOPT_OPTIONS`.

        Parameters
        ----------
        state : str, os.PathLike or dict, optional
            State saved by :meth:`save_state` (a file, gzipped if it ends in ``.gz``) or a
            dict from ``to_json(..., return_dict=True)`` of a unit with the same structure;
            default: start from the current values.
        outlvl : int, optional
            IDAES output level.
        solver : str, optional
            Solver name; default IPOPT.
        optarg : dict, optional
            Solver options, added to :data:`WARM_IPOPT_OPTIONS`.

        Returns
        -------
        pyomo.opt.SolverResults
            Results of the solve.

        Raises
        ------
        RuntimeError
            If the solve does not terminate optimally.
        """
        if state is not None:
            wts = StoreSpec.value(only_not_fixed=True)
            if isinstance(state, dict):
                from_json(self, sd=state, wts=wts)
            else:
                from_json(self, fname=str(state), gz=str(state).endswith(".gz"), wts=wts)
        self._set_holdup()
        opt = get_solver(solver, {**WARM_IPOPT_OPTIONS, **(optarg or {})})
        res = self._solve(opt, idaeslog.getSolveLogger(self.name, outlvl, tag="unit"))
        if not check_optimal_termination(res):
            raise RuntimeError(
                f"{self.name}: warm solve did not converge ({res.solver.termination_condition})"
            )
        return res

    def _solve(self, opt: Any, solve_log: Any) -> SolverResults:
        """Rescale at the current values and solve the unit."""
        self.scale()
        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            return opt.solve(self, tee=slc.tee)

    # =============================================================================================
    # Initialization
    # =============================================================================================

    def initialize_build(
        self,
        vapor_phase_state_args: dict | None = None,
        liquid_phase_state_args: dict | None = None,
        outlvl: int = idaeslog.NOTSET,
        solver: str | None = None,
        optarg: dict | None = None,
    ) -> None:
        """Initialize the column in stages from the fixed inlets.

        Each stage switches on one part of the model and solves from the previous solution:

        1. Feed state: inlet states copied to every node, transfer and rate extents at 0.
        2. Rate reactions.
        3. Water saturation of the gas (H2O transfer).
        4. CO2 and O2 transfer with E = 1, K_ya_e ramped over :data:`K_CONTINUATION`.
        5. Enhancement: E ramped from 1 over :data:`E_CONTINUATION` to the §5.1 value
           (``"model"``) or the user's fixed E.
        6. Adiabatic only: stages 1-5 run isothermal at ``temperature``. The temperature
           equations are then replaced by the enthalpy balances, with the external heat of
           each phase set to the heat that holds the isothermal solution, and that heat is
           ramped to 0 over :data:`HEAT_CONTINUATION`.

        Parameters
        ----------
        vapor_phase_state_args, liquid_phase_state_args : dict, optional
            Initial state guesses for the inlet state blocks; default: the inlet state.
        outlvl : int, optional
            IDAES output level.
        solver : str, optional
            Solver name; default IPOPT.
        optarg : dict, optional
            Solver options, added to :data:`IPOPT_OPTIONS`.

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

        e_user = {k: value(self.enhancement_factor[k]) for k in self._transfer_nodes()}
        if self.adiabatic:
            for con in self._energy_eqns():
                con.deactivate()
            for con in self._temperature_eqns():
                con.activate()
        flags = self._init_feed_state(
            vapor_phase_state_args, liquid_phase_state_args, outlvl, solver, optarg
        )
        solve("stage 1 (feed state)")
        self._init_rate_reactions()
        solve("stage 2 (rate reactions)")
        self._init_water_saturation()
        solve("stage 3 (water saturation)")
        k0 = self._init_film_transfer()
        for s in K_CONTINUATION:
            for k, v in k0.items():
                self.K_ya_e[k].fix(s * v)
            solve(f"stage 4 (K_ya_e x {s:.1e})")
        self.K_ya_e.unfix()
        self.K_ya_e_eqn.activate()
        solve("stage 4 (transfer, E = 1)")
        for s in E_CONTINUATION:
            target = self._e_model_values() if self.config.enhancement == "model" else e_user
            for k, v in target.items():
                self.enhancement_factor[k].fix(1 + s * (v - 1))
            solve(f"stage 5 (E x {s})")
        if self.config.enhancement == "model":
            self.enhancement_factor.unfix()
            self.enhancement_factor_eqn.activate()
            solve("stage 5 (E model)")
        if self.adiabatic:
            q_iso = self._init_energy_balances()
            for s in HEAT_CONTINUATION:
                for param, k, q in q_iso:
                    param[k] = (1 - s) * q
                solve(f"stage 6 (adiabatic x {s})")

        self.vapor_phase.release_state(flags[0], outlvl)
        self.liquid_phase.release_state(flags[1], outlvl)

    def _init_feed_state(
        self,
        vapor_state_args: dict | None,
        liquid_state_args: dict | None,
        outlvl: int,
        solver: str | None,
        optarg: dict | None,
    ) -> tuple[Any, Any]:
        """Stage 1: switch off transfer and reactions and set every node to its inlet state.

        With no transfer and no rate extents every node of a phase is at its inlet state, so
        the copy is the solution of stage 1. ``ControlVolume1DBlock.initialize`` converges the
        inlet state block only; the interior nodes would otherwise start far from their
        inherent equilibria.

        Returns
        -------
        tuple
            Flags of the vapor and liquid inlet states for ``release_state``.
        """
        for con in (
            self.rate_reaction_extent_eqn,
            self.interphase_mass_transfer_eqn,
            self.vapor_saturation_eqn,
            *(eqn for eqn, _ in self._coefficient_eqns()),
        ):
            con.deactivate()
        self.interphase_mass_transfer.fix(0)
        self.liquid_phase.rate_reaction_extent.fix(0)
        self.enhancement_factor.fix(1)

        flags = (
            self.vapor_phase.initialize(
                state_args=vapor_state_args, outlvl=outlvl, solver=solver, optarg=optarg
            ),
            self.liquid_phase.initialize(
                state_args=liquid_state_args, outlvl=outlvl, solver=solver, optarg=optarg
            ),
        )
        for cv, x_in in (
            (self.vapor_phase, self.vapor_phase.length_domain.first()),
            (self.liquid_phase, self.liquid_phase.length_domain.last()),
        ):
            for (t, x), sb in cv.properties.items():
                if x != x_in:
                    _copy_values(cv.properties[t, x_in], sb)
        self._set_holdup()
        return flags

    def _init_rate_reactions(self) -> None:
        """Stage 2: free the active rate extents."""
        lx = self.liquid_phase.length_domain
        for t in self.flowsheet().time:
            for x in lx:
                if x != lx.last():
                    for r in self._active_reactions():
                        self.liquid_phase.rate_reaction_extent[t, x, r].unfix()
        self.rate_reaction_extent_eqn.activate()

    def _init_water_saturation(self) -> None:
        """Stage 3: evaluate the film coefficients and free the H2O transfer.

        The coefficients are calculated from their equations at the feed state, which gives
        the reference K_ya_e of stage 4.
        """
        for eqn, var in self._film_eqns():
            eqn.activate()
            for k, con in eqn.items():
                calculate_variable_from_constraint(var[k], con)
        for t, x in self._transfer_nodes():
            self.interphase_mass_transfer[t, x, SOLVENT].unfix()
        self.vapor_saturation_eqn.activate()

    def _init_film_transfer(self) -> dict:
        """Stage 4: free the CO2 and O2 transfer; K_ya_e is fixed by the continuation.

        Returns
        -------
        dict
            Reference K_ya_e (at the feed state) by index, mol m^-3 s^-1.
        """
        nodes = set(self._transfer_nodes())
        k0 = {k: value(v) for k, v in self.K_ya_e.items() if k[:2] in nodes}
        self.K_ya_e_eqn.deactivate()
        for t, x in nodes:
            for j in FILM_COMPONENTS:
                self.interphase_mass_transfer[t, x, j].unfix()
        self.interphase_mass_transfer_eqn.activate()
        return k0

    def _init_energy_balances(self) -> list[tuple[Any, Any, float]]:
        """Stage 6: switch to the enthalpy balances at the isothermal solution.

        Q and the enthalpy transfer terms are evaluated from their equations, the CV heat
        terms from the enthalpy balances, and the external heats are set to the difference
        between the CV heat and ∓Q, so the isothermal solution satisfies the adiabatic
        equations.

        Returns
        -------
        list of tuple
            (external-heat Param, index, isothermal value in W m^-1) of every node.
        """
        for eqn, var in (
            (self.interphase_heat_transfer_eqn, self.interphase_heat_transfer),
            (self.vapor_enthalpy_transfer_eqn, self.vapor_phase.enthalpy_transfer),
            (self.liquid_enthalpy_transfer_eqn, self.liquid_phase.enthalpy_transfer),
        ):
            for k, con in eqn.items():
                calculate_variable_from_constraint(var[k], con)
        q_iso = []
        vx = self.vapor_phase.length_domain
        for cv, param, eqn in (
            (self.vapor_phase, self.heat_external_vapor, self.vapor_heat_eqn),
            (self.liquid_phase, self.heat_external_liquid, self.liquid_heat_eqn),
        ):
            for t, x in eqn:
                calculate_variable_from_constraint(cv.heat[t, x], cv.enthalpy_balances[t, x])
                if cv is self.vapor_phase:
                    q = value(cv.heat[t, x] + self.interphase_heat_transfer[t, x])
                else:
                    q = value(cv.heat[t, x] - self.interphase_heat_transfer[t, vx.next(x)])
                param[t, x] = q
                q_iso.append((param, (t, x), q))
        for con in self._temperature_eqns():
            con.deactivate()
        for con in self._energy_eqns():
            con.activate()
        return q_iso

    def _e_model_values(self) -> dict:
        """E of §5.1 evaluated at the current state of each transfer node."""
        return {(t, x): value(self._enhancement_model(t, x)) for t, x in self._transfer_nodes()}


def _inherent_heat(cv: Any) -> Callable[[Any, Any], Any]:
    r"""Return the custom enthalpy term of the inherent reactions of control volume cv.

    ``ControlVolume1DBlock`` heat_of_reaction covers rate and equilibrium reactions only:

    .. math::

       -\sum_{r\ \mathrm{inherent}} \xi_r\,\Delta_rH_r(T_L)

    Parameters
    ----------
    cv : ControlVolume1DBlock
        Liquid control volume, with ``inherent_reaction_extent`` (mol m^-1 s^-1) if the
        package has inherent reactions.

    Returns
    -------
    callable
        f(t, x) giving the heat per unit length, W m^-1 (0 without inherent reactions).
    """

    def term(t: Any, x: Any) -> Any:
        if not hasattr(cv, "inherent_reaction_extent"):
            return 0
        sb = cv.properties[t, x]
        return -sum(
            cv.inherent_reaction_extent[t, x, r] * sb.dh_rxn[r]
            for r in sb.params.inherent_reaction_idx
        )

    return term


def _copy_values(src: Any, dst: Any) -> None:
    """Copy the values of the Vars of state block src to the unfixed Vars of dst."""
    for v in src.component_data_objects(Var, descend_into=True):
        d = dst.find_component(v.getname(fully_qualified=True, relative_to=src))
        if d is not None and not d.fixed and v.value is not None:
            d.set_value(v.value, skip_validation=True)
