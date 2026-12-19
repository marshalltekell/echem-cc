r"""Steady-state, isothermal packed absorber (verdox_pilot reference §4, §4.1, §4.2, §5.1, §6).

Countercurrent gas-liquid column built from two ``ControlVolume1DBlock`` s on the staggered
finite-difference grid of the IDAES ``PackedColumn``: the vapor flows forward (x = 0 at the
bottom to x = 1 at the top) with a BACKWARD scheme, the liquid flows backward with a FORWARD
scheme, and liquid node x is paired with vapor node next(x). All interphase terms at vapor
node x (x > 0) use the vapor state at x and the liquid state at prev(x).

Liquid: the liquid property package (:mod:`echem_cc.properties.liquid`, SIT optional), with
the inherent equilibria from the state block, and the rate reactions of
:mod:`echem_cc.properties.liquid_reactions` per liquid volume A_CS f_L. Vapor: the vapor
property package (:mod:`echem_cc.properties.vapor`). No energy or momentum balances: T and P
are the unit's ``temperature`` and ``pressure`` at every node.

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

   y_{\mathrm{H_2O}} = \frac{a_w\,p_\mathrm{sat}(T)}{P}

Column parameters are read from a CSV (``data/packed_absorber_parameters.csv`` by default)
and the packing parameters from :data:`echem_cc.mass_transfer.packing.DEFAULT_PARAMETERS`.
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
from idaes.core.util.config import (
    is_physical_parameter_block,
    is_reaction_parameter_block,
)
from idaes.core.util.constants import Constants
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.model_serializer import StoreSpec, from_json, to_json
from idaes.core.util.scaling import constraint_scaling_transform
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
from echem_cc.properties.liquid import SOLVENT, dens_mass_water, scale_log_concentrations
from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "packed_absorber_parameters.csv"
"""Path: default column parameter CSV (pilot absorber, §8.3)."""

FILM_COMPONENTS = ("CO2", "O2")
"""tuple of str: components transferred through the two films (§4, §4.2)."""

TRANSFER_COMPONENTS = ("CO2", "O2", "H2O")
"""tuple of str: components transferred between the phases; H2O by saturation (§4.1)."""

IPOPT_OPTIONS = {"bound_push": 1e-12, "mu_init": 1e-9, "max_iter": 1000}
"""dict: IPOPT options used on every initialization solve; the trace species sit at their
zero bounds and the default bound_push moves them off their warm-start values."""

WARM_IPOPT_OPTIONS = {**IPOPT_OPTIONS, "mu_init": 1e-3}
"""dict: IPOPT options of :meth:`PackedAbsorberData.solve_warm`. From a solved state, mu_init
1e-4 to 1e-2 converges feed changes of L x 0.5 to 2 and y_CO2 x 0.2 to 5 in 2-7 iterations;
mu_init 1e-9 takes 34-65."""

INACTIVE_REACTIONS = ("R2", "R3", "R13", "R14")
"""tuple of str: default rate reactions without extent in the column. R2 and R3 follow from
R1, R5 and R6 (K_2 = K_1 K_a,6, K_3 = K_1 K_a,5 K_a,6, §11.2); with R1 an inherent reaction of
the liquid package (``liquid_config(equilibrium=("R1",))``) they are at equilibrium. The
radical adducts of R13 and R14 are at concentrations (to about 1e-17 mol m^-3) far below the
solver resolution and do not affect absorption. Names that are not rate reactions of the
reaction package are ignored."""

FLOW_FLOOR = 1e-9
"""float: lower limit of the flow magnitudes in constraint scaling, relative to the inlet
flow of each phase."""

K_CONTINUATION = tuple(10 ** (k / 2) for k in range(-8, 1))
"""tuple of float: factors s of the continuation in initialization step 3, with K_ya_e fixed
at s times its value at the inlet state (1e-4 to 1)."""

E_CONTINUATION = (0.25, 0.5, 0.75, 1.0)
"""tuple of float: steps s of the continuation E = 1 + s (E_target - 1) in initialization."""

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
    r"""Steady-state isothermal countercurrent packed absorber (§4, §4.1, §4.2, §5.1, §6).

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
    area_column : pyomo Var
        Cross-sectional area A_CS = π D_COL^2 / 4, m^2.
    holdup_liq : pyomo Var
        Liquid holdup fraction f_L, dimensionless; fixed. With ``holdup`` = 1 it is set from
        the liquid inlet by :meth:`initialize`.
    temperature : pyomo Var
        Column temperature, K; to be fixed by the user.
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

    def build(self) -> None:
        """Build the column.

        Raises
        ------
        ConfigurationError
            If a property or reaction package is missing, or the vapor or liquid package
            lacks a transferred component.
        """
        super().build()
        cfg = self.config
        if cfg.vapor_phase.property_package is None or cfg.liquid_phase.property_package is None:
            raise ConfigurationError(f"{self.name}: both property packages are required")
        if cfg.liquid_phase.reaction_package is None:
            raise ConfigurationError(f"{self.name}: a liquid reaction package is required")

        par = read_parameters(
            DEFAULT_PARAMETERS if cfg.parameter_path is None else cfg.parameter_path
        )
        pk = read_parameters(
            packing.DEFAULT_PARAMETERS if cfg.packing_path is None else cfg.packing_path
        )
        nfe = int(par["N_ELEM"][0]) if cfg.finite_elements is None else cfg.finite_elements
        self.holdup_mode = int(par["HOLDUP"][0]) if cfg.holdup is None else cfg.holdup
        if self.holdup_mode not in (0, 1):
            raise ConfigurationError(f"{self.name}: HOLDUP must be 0 or 1")

        self._build_geometry(par, pk)
        self._build_control_volumes(nfe)
        for j in TRANSFER_COMPONENTS:
            if j not in self.vapor_phase.config.property_package.component_list:
                raise ConfigurationError(f"{self.name}: vapor package lacks {j}")
            if j not in self.liquid_phase.config.property_package.component_list:
                raise ConfigurationError(f"{self.name}: liquid package lacks {j}")
        self._build_operating_constraints()
        self._build_transfer()

        self.add_inlet_port(name="vapor_inlet", block=self.vapor_phase)
        self.add_outlet_port(name="vapor_outlet", block=self.vapor_phase)
        self.add_inlet_port(name="liquid_inlet", block=self.liquid_phase)
        self.add_outlet_port(name="liquid_outlet", block=self.liquid_phase)

        x_in = self.vapor_phase.length_domain.first()
        x_out = self.vapor_phase.length_domain.last()

        @self.Expression(self.flowsheet().time, doc="CO2 capture fraction")
        def co2_capture(b: Any, t: Any) -> Any:
            v_in = b.vapor_phase.properties[t, x_in]
            v_out = b.vapor_phase.properties[t, x_out]
            return 1 - (v_out.flow_mol * v_out.mole_frac_comp["CO2"]) / (
                v_in.flow_mol * v_in.mole_frac_comp["CO2"]
            )

    # -------------------------------------------------------------------------
    def _build_geometry(self, par: dict, pk: dict) -> None:
        """Create the geometry, holdup, operating Vars and the packing Params."""
        m = pyunits.m
        self.diameter_column = Var(initialize=par["D_COL"][0], units=m, doc="Column diameter")
        self.length_column = Var(initialize=par["H_COL"][0], units=m, doc="Packed height")
        self.area_column = Var(initialize=1e-3, units=m**2, doc="Cross-sectional area")
        self.holdup_liq = Var(
            initialize=par["f_L"][0],
            bounds=(0, 1),
            units=pyunits.dimensionless,
            doc="Liquid holdup fraction",
        )
        for v, key in (
            (self.diameter_column, "D_COL"),
            (self.length_column, "H_COL"),
            (self.holdup_liq, "f_L"),
        ):
            v.fix(pyunits.convert_value(par[key][0], par[key][1], pyunits.get_units(v)))
        self.temperature = Var(initialize=298.15, units=pyunits.K, doc="Column temperature")
        self.pressure = Var(initialize=101325, units=pyunits.Pa, doc="Column pressure")

        def _param(key: str, doc: str) -> Param:
            return Param(initialize=pk[key][0], units=pk[key][1], mutable=True, doc=doc)

        self.packing_area = _param("a", "Packing specific area")
        self.packing_angle = _param("alpha_pack", "Packing corrugation angle")
        self.packing_void_fraction = _param("eps_pack", "Packing void fraction")
        self.packing_C_h = _param("C_h", "Packing hydraulic area constant")
        self.holdup_liq_min = _param("f_L_MIN", "Lower limit of the calculated holdup")

        # §6
        self.area_column_eqn = Constraint(
            expr=self.area_column == Constants.pi / 4 * self.diameter_column**2
        )

    def _build_control_volumes(self, nfe: int) -> None:
        """Create the staggered vapor (BACKWARD) and liquid (FORWARD) control volumes."""
        cfg = self.config
        self.vapor_phase = ControlVolume1DBlock(
            transformation_method="dae.finite_difference",
            transformation_scheme="BACKWARD",
            finite_elements=nfe,
            dynamic=False,
            has_holdup=False,
            area_definition=DistributedVars.uniform,
            property_package=cfg.vapor_phase.property_package,
            property_package_args=cfg.vapor_phase.property_package_args,
        )
        self.vapor_phase.add_geometry(
            flow_direction=FlowDirection.forward, length_var=self.length_column
        )
        self.vapor_phase.add_state_blocks(
            information_flow=FlowDirection.forward, has_phase_equilibrium=False
        )
        self.vapor_phase.add_material_balances(
            balance_type=MaterialBalanceType.componentTotal,
            has_phase_equilibrium=False,
            has_mass_transfer=True,
        )
        self.vapor_phase.apply_transformation()

        self.liquid_phase = ControlVolume1DBlock(
            transformation_method="dae.finite_difference",
            transformation_scheme="FORWARD",
            finite_elements=nfe,
            dynamic=False,
            has_holdup=False,
            area_definition=DistributedVars.uniform,
            property_package=cfg.liquid_phase.property_package,
            property_package_args=cfg.liquid_phase.property_package_args,
            reaction_package=cfg.liquid_phase.reaction_package,
            reaction_package_args=cfg.liquid_phase.reaction_package_args,
        )
        self.liquid_phase.add_geometry(
            flow_direction=FlowDirection.backward, length_var=self.length_column
        )
        self.liquid_phase.add_state_blocks(
            information_flow=FlowDirection.backward, has_phase_equilibrium=False
        )
        self.liquid_phase.add_reaction_blocks(has_equilibrium=False)
        self.liquid_phase.add_material_balances(
            balance_type=MaterialBalanceType.componentTotal,
            has_rate_reactions=True,
            has_phase_equilibrium=False,
            has_mass_transfer=True,
        )
        self.liquid_phase.apply_transformation()

    def _build_operating_constraints(self) -> None:
        """Create the area, isothermal, isobaric and rate-extent constraints."""
        time = self.flowsheet().time
        vx = self.vapor_phase.length_domain
        lx = self.liquid_phase.length_domain

        # Areas of the phases; informational at steady state without holdup
        self.liquid_phase_area = Constraint(
            expr=self.liquid_phase.area == self.area_column * self.holdup_liq
        )
        self.vapor_phase_area = Constraint(
            expr=self.vapor_phase.area
            == self.area_column * (self.packing_void_fraction - self.holdup_liq)
        )

        @self.Constraint(time, vx, doc="Isothermal vapor")
        def vapor_temperature_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == vx.first():
                return Constraint.Skip
            return b.vapor_phase.properties[t, x].temperature == b.temperature

        @self.Constraint(time, vx, doc="Isobaric vapor")
        def vapor_pressure_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == vx.first():
                return Constraint.Skip
            return b.vapor_phase.properties[t, x].pressure == b.pressure

        @self.Constraint(time, lx, doc="Isothermal liquid")
        def liquid_temperature_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == lx.last():
                return Constraint.Skip
            return b.liquid_phase.properties[t, x].temperature == b.temperature

        @self.Constraint(time, lx, doc="Isobaric liquid")
        def liquid_pressure_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == lx.last():
                return Constraint.Skip
            return b.liquid_phase.properties[t, x].pressure == b.pressure

        rxn_idx = self.config.liquid_phase.reaction_package.rate_reaction_idx

        # Liquid volume per unit length A_CS f_L (§6)
        @self.Constraint(time, lx, rxn_idx, doc="Rate reaction extent per unit length")
        def rate_reaction_extent_eqn(b: Any, t: Any, x: Any, r: str) -> Any:
            if x == lx.last():
                return Constraint.Skip
            if r in b.config.inactive_reactions:
                return b.liquid_phase.rate_reaction_extent[t, x, r] == 0
            return b.liquid_phase.rate_reaction_extent[t, x, r] == (
                b.area_column * b.holdup_liq * b.liquid_phase.reactions[t, x].reaction_rate[r]
            )

    def _liquid_at(self, t: Any, x: Any) -> tuple[Any, Any]:
        """Return the liquid state and reaction blocks paired with vapor node x."""
        xl = self.vapor_phase.length_domain.prev(x)
        return self.liquid_phase.properties[t, xl], self.liquid_phase.reactions[t, xl]

    def _build_transfer(self) -> None:
        """Create the film coefficients, the enhancement factor and the transfer terms."""
        time = self.flowsheet().time
        vx = self.vapor_phase.length_domain
        lx = self.liquid_phase.length_domain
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
        self.interphase_mass_transfer = Var(
            time,
            vx,
            TRANSFER_COMPONENTS,
            initialize=0,
            units=u.mol / u.m / u.s,
            doc="Gas-to-liquid transfer per unit length",
        )
        if self.config.enhancement == "fixed":
            self.enhancement_factor.fix(1)

        @self.Expression(time, vx, doc="Liquid superficial velocity u_L")
        def velocity_liq(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Expression.Skip
            ls, _ = b._liquid_at(t, x)
            return ls.flow_vol / b.area_column

        @self.Expression(time, vx, doc="Gas superficial velocity u_G")
        def velocity_vap(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Expression.Skip
            return b.vapor_phase.properties[t, x].flow_vol / b.area_column

        def _rho(ls: Any) -> Any:
            return dens_mass_water(ls.params.get_component(SOLVENT), ls.temperature)

        # §4: Song (2018) k_L of CO2, for the film thickness x_L = D_CO2 / k_L (§5.1)
        @self.Constraint(time, vx, doc="CO2 liquid-film coefficient")
        def k_L_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Constraint.Skip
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
        @self.Constraint(time, vx, FILM_COMPONENTS, doc="Liquid-film volumetric coefficient")
        def k_La_e_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == x0:
                return Constraint.Skip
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
        @self.Constraint(time, vx, FILM_COMPONENTS, doc="Gas-film volumetric coefficient")
        def k_ya_e_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == x0:
                return Constraint.Skip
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
        @self.Constraint(time, vx, FILM_COMPONENTS, doc="Overall volumetric coefficient")
        def K_ya_e_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == x0:
                return Constraint.Skip
            ls, _ = b._liquid_at(t, x)
            E = b.enhancement_factor[t, x] if j == "CO2" else 1
            return b.K_ya_e[t, x, j] == packing.overall_coefficient_area(
                b.k_ya_e[t, x, j],
                b.k_La_e[t, x, j],
                ls.henry["Liq", j],
                b.vapor_phase.properties[t, x].pressure,
                E,
            )

        if self.config.enhancement == "model":
            # §5.1
            @self.Constraint(time, vx, doc="CO2 enhancement factor")
            def enhancement_factor_eqn(b: Any, t: Any, x: Any) -> Any:
                if x == x0:
                    return Constraint.Skip
                ls, rb = b._liquid_at(t, x)
                return b.enhancement_factor[t, x] == enhancement_factor(
                    ls.diffus_phase_comp["Liq", "CO2"],
                    pseudo_first_order_constant(rb),
                    b.k_L[t, x],
                )

        # §4, §4.2: N = r_mt A_CS f_L = K_ya_e A_CS (y - y*)
        @self.Constraint(time, vx, FILM_COMPONENTS, doc="Two-film transfer rate")
        def interphase_mass_transfer_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == x0:
                return Constraint.Skip
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            y_eq = ls.henry["Liq", j] * ls.conc_mol_phase_comp_true["Liq", j] / vs.pressure
            return b.interphase_mass_transfer[t, x, j] == (
                b.K_ya_e[t, x, j] * b.area_column * (vs.mole_frac_comp[j] - y_eq)
            )

        # §4.1: gas leaving each element saturated, a_w of the local liquid
        @self.Constraint(time, vx, doc="Water saturation of the gas")
        def vapor_saturation_eqn(b: Any, t: Any, x: Any) -> Any:
            if x == x0:
                return Constraint.Skip
            ls, _ = b._liquid_at(t, x)
            vs = b.vapor_phase.properties[t, x]
            return vs.mole_frac_comp[SOLVENT] == (
                ls.act_phase_comp_true["Liq", SOLVENT] * ls.pressure_sat_comp[SOLVENT] / vs.pressure
            )

        @self.Constraint(
            time, vx, self.vapor_phase.config.property_package.component_list, doc="Vapor transfer"
        )
        def vapor_mass_transfer_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == x0:
                return Constraint.Skip
            term = b.vapor_phase.mass_transfer_term[t, x, "Vap", j]
            if j in TRANSFER_COMPONENTS:
                return term == -b.interphase_mass_transfer[t, x, j]
            return term == 0

        @self.Constraint(
            time,
            lx,
            self.liquid_phase.config.property_package.component_list,
            doc="Liquid transfer",
        )
        def liquid_mass_transfer_eqn(b: Any, t: Any, x: Any, j: str) -> Any:
            if x == lx.last():
                return Constraint.Skip
            term = b.liquid_phase.mass_transfer_term[t, x, "Liq", j]
            if j in TRANSFER_COMPONENTS:
                return term == b.interphase_mass_transfer[t, vx.next(x), j]
            return term == 0

    # -------------------------------------------------------------------------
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
        calculate_variable_from_constraint(self.area_column, self.area_column_eqn)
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

    def scale_log_concentrations(self, floor: float = FLOW_FLOOR) -> None:
        """Apply :func:`~echem_cc.properties.liquid.scale_log_concentrations` at every liquid node.

        The concentrations in the scaling are limited below by floor times the total
        concentration of the liquid inlet (sum of flow_mol_comp over flow_vol), the
        concentration equivalent of the flow floor of :meth:`scale_constraints`: species
        below the resolution of the material balances are not resolved relative to their
        own magnitude. Call before each solve, after the state has changed.

        Parameters
        ----------
        floor : float, optional
            Lower limit of the concentrations relative to the total inlet concentration,
            dimensionless; default :data:`FLOW_FLOOR`.
        """
        t0 = self.flowsheet().time.first()
        lin = self.liquid_phase.properties[t0, self.liquid_phase.length_domain.last()]
        c_tot = sum(value(v) for v in lin.flow_mol_comp.values()) / value(lin.flow_vol)
        for sb in self.liquid_phase.properties.values():
            if sb.is_property_constructed("log_conc_mol_phase_comp_true"):
                scale_log_concentrations(sb, floor=floor * c_tot)

    def scale_constraints(self, floor: float = FLOW_FLOOR) -> None:
        """Scale the balance, transfer and coefficient constraints at the current values.

        Each constraint is divided by the magnitude of its terms (``constraint_scaling_transform``):
        material balances by the component flow, transfer and extent equations by the transfer
        or extent, and coefficient equations by the coefficient. Magnitudes are limited below
        by floor times the inlet flow of each phase, so that trace species are resolved
        relative to the phase flow rather than to the solver's absolute tolerance. Call
        before each solve, after the state has changed.

        Parameters
        ----------
        floor : float, optional
            Lower limit of the flow magnitudes relative to the inlet flow of the phase,
            dimensionless; default :data:`FLOW_FLOOR`.
        """
        t0 = self.flowsheet().time.first()
        lx, vx = self.liquid_phase.length_domain, self.vapor_phase.length_domain
        lin = self.liquid_phase.properties[t0, lx.last()]
        vin = self.vapor_phase.properties[t0, vx.first()]
        f_l = floor * sum(value(v) for v in lin.flow_mol_comp.values())
        f_v = floor * value(vin.flow_mol)
        f_n = min(f_l, f_v) / value(self.length_column)

        def _sc(con: Any, mag: float, lo: float) -> None:
            constraint_scaling_transform(con, 1 / max(abs(mag), lo), overwrite=True)

        for (t, x, j), con in self.liquid_phase.material_balances.items():
            _sc(con, value(self.liquid_phase.properties[t, x].flow_mol_comp[j]), f_l)
        for (t, x, j), con in self.vapor_phase.material_balances.items():
            vs = self.vapor_phase.properties[t, x]
            _sc(con, value(vs.flow_mol * vs.mole_frac_comp[j]), f_v)
        stoich = self.config.liquid_phase.reaction_package.rate_reaction_stoichiometry
        for (t, x, r), con in self.rate_reaction_extent_eqn.items():
            if r in self.config.inactive_reactions:
                _sc(con, 0, f_n)
                continue
            # Gross forward rate per length, A_CS f_L k_f prod c_i^nu_i over the reactants
            rb = self.liquid_phase.reactions[t, x]
            c = self.liquid_phase.properties[t, x].conc_mol_phase_comp_true
            fwd = value(rb.k_rxn[r])
            for (rr, p, j), nu in stoich.items():
                if rr == r and nu < 0:
                    fwd *= value(c[p, j]) ** -nu
            fwd *= value(self.area_column * self.holdup_liq)
            _sc(con, max(fwd, abs(value(self.liquid_phase.rate_reaction_extent[t, x, r]))), f_n)
        for (t, x, j), con in self.interphase_mass_transfer_eqn.items():
            vs = self.vapor_phase.properties[t, x]
            n_ref = value(self.K_ya_e[t, x, j] * self.area_column * vs.mole_frac_comp[j])
            _sc(con, max(n_ref, abs(value(self.interphase_mass_transfer[t, x, j]))), f_n)
        for (t, x, j), con in self.vapor_mass_transfer_eqn.items():
            _sc(con, value(self.vapor_phase.mass_transfer_term[t, x, "Vap", j]), f_n)
        for (t, x, j), con in self.liquid_mass_transfer_eqn.items():
            _sc(con, value(self.liquid_phase.mass_transfer_term[t, x, "Liq", j]), f_n)
        coeffs = [
            (self.k_L_eqn, self.k_L),
            (self.k_La_e_eqn, self.k_La_e),
            (self.k_ya_e_eqn, self.k_ya_e),
            (self.K_ya_e_eqn, self.K_ya_e),
        ]
        if self.config.enhancement == "model":
            coeffs.append((self.enhancement_factor_eqn, self.enhancement_factor))
        for eqn, var in coeffs:
            for k, con in eqn.items():
                _sc(con, value(var[k]), 1e-30)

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
        re-fixed at the Billet-Schultes value of the current liquid inlet (§4). The log
        concentrations and constraints are rescaled at the current values and IPOPT is run
        with :data:`WARM_IPOPT_OPTIONS`.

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
        calculate_variable_from_constraint(self.area_column, self.area_column_eqn)
        if self.holdup_mode == 1:
            self.holdup_liq.fix(self.holdup_from_inlet())
        self.scale_log_concentrations()
        self.scale_constraints()
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")
        opt = get_solver(solver, {**WARM_IPOPT_OPTIONS, **(optarg or {})})
        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            res = opt.solve(self, tee=slc.tee)
        if not check_optimal_termination(res):
            raise RuntimeError(
                f"{self.name}: warm solve did not converge ({res.solver.termination_condition})"
            )
        return res

    def _solve(self, opt: Any, solve_log: Any, scale: bool = True) -> bool:
        """Scale the constraints and solve the unit; return True if optimal."""
        self.scale_log_concentrations()
        if scale:
            self.scale_constraints()
        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            res = opt.solve(self, tee=slc.tee)
        return check_optimal_termination(res)

    def _transfer_nodes(self) -> list[tuple[Any, Any]]:
        """(t, x) of the vapor nodes with transfer (x > 0)."""
        x0 = self.vapor_phase.length_domain.first()
        return [
            (t, x) for t in self.flowsheet().time for x in self.vapor_phase.length_domain if x != x0
        ]

    def _e_model_values(self) -> dict:
        """E of §5.1 evaluated at the current state of each transfer node."""
        out = {}
        for t, x in self._transfer_nodes():
            ls, rb = self._liquid_at(t, x)
            out[t, x] = value(
                enhancement_factor(
                    ls.diffus_phase_comp["Liq", "CO2"],
                    pseudo_first_order_constant(rb),
                    self.k_L[t, x],
                )
            )
        return out

    def initialize_build(
        self,
        vapor_phase_state_args: dict | None = None,
        liquid_phase_state_args: dict | None = None,
        outlvl: int = idaeslog.NOTSET,
        solver: str | None = None,
        optarg: dict | None = None,
    ) -> None:
        """Initialize the column in stages from the fixed inlets.

        0. With ``holdup`` = 1, fix f_L at the Billet-Schultes value of the liquid inlet (§4).
        1. State blocks at the feeds; transfer and rate extents fixed at 0 (equilibria only).
        2. Rate reactions on.
        3. Transfer of CO2, O2 and H2O on, with E = 1.
        4. E of §5.1 (``"model"``) or the user's fixed E, with continuation in E if needed.

        IPOPT is run with :data:`IPOPT_OPTIONS` and the log concentrations are rescaled
        before every solve.

        Parameters
        ----------
        vapor_phase_state_args, liquid_phase_state_args : dict, optional
            Initial state guesses for the control volumes; default: the inlet state.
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
        nodes = self._transfer_nodes()
        lx = self.liquid_phase.length_domain
        rate_eqn = self.rate_reaction_extent_eqn
        film_eqns = [self.k_L_eqn, self.k_La_e_eqn, self.k_ya_e_eqn, self.K_ya_e_eqn]
        transfer_eqns = [self.interphase_mass_transfer_eqn, self.vapor_saturation_eqn]
        e_model = self.config.enhancement == "model"
        e_user = {k: value(self.enhancement_factor[k]) for k in nodes}

        def _check(ok: bool, step: str) -> None:
            if not ok:
                raise InitializationError(f"{self.name} failed to initialize at {step}")
            init_log.info(f"{step}: optimal")

        # Step 1
        for c in [rate_eqn, *film_eqns, *transfer_eqns]:
            c.deactivate()
        if e_model:
            self.enhancement_factor_eqn.deactivate()
        self.interphase_mass_transfer.fix(0)
        self.liquid_phase.rate_reaction_extent.fix(0)
        self.enhancement_factor.fix(1)
        vflag = self.vapor_phase.initialize(
            state_args=vapor_phase_state_args, outlvl=outlvl, solver=solver, optarg=optarg
        )
        lflag = self.liquid_phase.initialize(
            state_args=liquid_phase_state_args, outlvl=outlvl, solver=solver, optarg=optarg
        )
        # Step 0, after the inlet state block is initialized
        calculate_variable_from_constraint(self.area_column, self.area_column_eqn)
        if self.holdup_mode == 1:
            self.holdup_liq.fix(self.holdup_from_inlet())
        _check(self._solve(opt, solve_log, scale=False), "step 1 (equilibria)")

        # Step 2
        for t in self.flowsheet().time:
            for x in lx:
                if x != lx.last():
                    for r in self.config.liquid_phase.reaction_package.rate_reaction_idx:
                        self.liquid_phase.rate_reaction_extent[t, x, r].unfix()
        rate_eqn.activate()
        _check(self._solve(opt, solve_log), "step 2 (rate reactions)")

        # Step 3
        film_vars = [self.k_L, self.k_La_e, self.k_ya_e, self.K_ya_e]
        for c, v in zip(film_eqns, film_vars, strict=True):
            c.activate()
            for k, con in c.items():
                calculate_variable_from_constraint(v[k], con)
        for t, x in nodes:
            self.interphase_mass_transfer[t, x, SOLVENT].unfix()
        self.vapor_saturation_eqn.activate()
        _check(self._solve(opt, solve_log), "step 3a (water saturation)")

        # Step 3b: continuation in K_ya_e, fixed at s K_ya_e
        k0 = {k: value(v) for k, v in self.K_ya_e.items() if k[:2] in set(nodes)}
        self.K_ya_e_eqn.deactivate()
        for t, x in nodes:
            for j in FILM_COMPONENTS:
                self.interphase_mass_transfer[t, x, j].unfix()
        self.interphase_mass_transfer_eqn.activate()
        for s in K_CONTINUATION:
            for k, v in k0.items():
                self.K_ya_e[k].fix(s * v)
            _check(self._solve(opt, solve_log), f"step 3b (K_ya_e x {s:.1e})")

        # Step 3c
        for k in k0:
            self.K_ya_e[k].unfix()
        self.K_ya_e_eqn.activate()
        _check(self._solve(opt, solve_log), "step 3c (transfer, E = 1)")

        # Step 4
        if e_model:
            target = self._e_model_values()
        else:
            target = e_user
        if any(abs(v - 1) > 0 for v in target.values()):
            state = to_json(self, return_dict=True)
            ok = False
            if e_model:
                for k, v in target.items():
                    self.enhancement_factor[k].set_value(v)
                self.enhancement_factor.unfix()
                self.enhancement_factor_eqn.activate()
                ok = self._solve(opt, solve_log)
            else:
                for k, v in target.items():
                    self.enhancement_factor[k].fix(v)
                ok = self._solve(opt, solve_log)
            if not ok:
                init_log.info("step 4: continuation in E")
                from_json(self, sd=state)
                if e_model:
                    self.enhancement_factor_eqn.deactivate()
                for s in E_CONTINUATION:
                    if e_model:
                        target = self._e_model_values()
                    for k, v in target.items():
                        self.enhancement_factor[k].fix(1 + s * (v - 1))
                    _check(self._solve(opt, solve_log), f"step 4 (E continuation s = {s})")
                if e_model:
                    self.enhancement_factor.unfix()
                    self.enhancement_factor_eqn.activate()
                    ok = self._solve(opt, solve_log)
                else:
                    ok = True
            _check(ok, "step 4 (enhancement)")
        elif e_model:
            self.enhancement_factor.unfix()
            self.enhancement_factor_eqn.activate()
            _check(self._solve(opt, solve_log), "step 4 (enhancement)")

        self.vapor_phase.release_state(vflag, outlvl)
        self.liquid_phase.release_state(lflag, outlvl)


def column_parameters(path: str | PathLike | None = None) -> dict[str, Any]:
    """Read the column parameters as Pyomo quantities.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict of str to pyomo expression
        ``D_COL`` and ``H_COL`` (m), ``N_ELEM``, ``HOLDUP`` and ``f_L`` (dimensionless), each
        as ``value * units``.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    return {k: v * u for k, (v, u) in par.items()}
