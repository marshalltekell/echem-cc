r"""Aqueous quinone electrolyte property package (verdox_pilot reference §1--4, §11, §12).

Built on the IDAES modular property framework (``GenericParameterBlock``) with true species
as the state (component flows, T, P). Parameter values are read from a CSV
(``data/liquid_parameters.csv`` by default) by :func:`liquid_config`. Every property is an
expression in the state-block temperature T.

Components
----------
The 17 species of §1, the spectator cation Na+ and the supporting electrolyte anion X
(charge z_X, §8.6). Quinone and adduct species carry the backbone charge z_Q in addition to
their own charge.

Inherent reactions (fast acid--base equilibria, §2, §11.3)
----------------------------------------------------------
R4, R5, R6, R9 and R10, in log form on a molar concentration basis (mol m^-3). The
hydroxide routes R15--R17 are R6 - R10, R9 - R10 and R5 - R10 (§11.4) and add no equilibria.
With water an explicit species, R10 carries the neat-water concentration (§3):

.. math::

   \frac{[\mathrm{H^+}][\mathrm{OH^-}]}{[\mathrm{H_2O}]} = \frac{K_{10}}{C_{\mathrm{H_2O}}}

Liquid volume
-------------
Solutes take no volume: the molar density is C_H2O / x_H2O, so [H2O] = C_H2O(T) (§3, §12.1).

Properties
----------
- Water density, Kell (1975); C_H2O = ρ_sol / M_w (§12.1).
- Water activity (§3.1.5, ideal, SIT = 0): ln a_w = -M_w Σ_k m_k, m_k = c_k / ρ_sol.
- Water vapor pressure, Antoine (§4.1).
- Henry's constants of CO2 (van't Hoff) and O2 (CRC 5-134), as p = H M_w c / ρ_sol (§4, §4.2).
- Liquid viscosity (Vogel), surface tension (quadratic) and Stokes--Einstein diffusivities
  (§12.1).
"""

from math import log as _ln
from os import PathLike
from pathlib import Path
from typing import Any

from idaes.core import Anion, AqueousPhase, Cation, Solute, Solvent
from idaes.core.base.components import ComponentData
from idaes.core.base.phases import PhaseData
from idaes.core.util.constants import Constants
from idaes.core.util.misc import set_param_from_config
from idaes.core.util.scaling import constraint_scaling_transform
from idaes.models.properties.modular_properties.base.generic_property import StateIndex
from idaes.models.properties.modular_properties.base.generic_reaction import (
    ConcentrationForm,
)
from idaes.models.properties.modular_properties.eos.ideal import Ideal
from idaes.models.properties.modular_properties.phase_equil.henry import HenryType
from idaes.models.properties.modular_properties.pure.NIST import NIST
from idaes.models.properties.modular_properties.reactions.equilibrium_forms import (
    log_power_law_equil,
)
from idaes.models.properties.modular_properties.state_definitions import FcTP
from pyomo.environ import Var, exp, log, log10, value
from pyomo.environ import units as pyunits

from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "liquid_parameters.csv"
"""Path: default liquid parameter CSV."""

SPECIES = {
    "Q": ("Q", 0, True),
    "Q_-": ("Qr", -1, True),
    "Q_2-": ("Q2", -2, True),
    "QH": ("QHr", 0, True),
    "QH_-": ("QH", -1, True),
    "QH2": ("QH2", 0, True),
    "H_+": ("H", 1, False),
    "OH_-": ("OH", -1, False),
    "CO2": ("CO2", 0, False),
    "HCO3_-": ("HCO3", -1, False),
    "CO3_2-": ("CO3", -2, False),
    "H2O": ("H2O", 0, False),
    "Q(CO2)_2-": ("QC", -2, True),
    "Q(CO2)2_2-": ("QC2", -2, True),
    "Q(CO2)_-": ("QCr", -1, True),
    "Q(CO2)2_-": ("QC2r", -1, True),
    "O2": ("O2", 0, False),
    "Na_+": ("Na", 1, False),
    "X": ("X", None, False),
}
"""dict: component name to (CSV key, charge without z_Q, carries z_Q). In §1 order, then
Na+ and X; the charge of X is z_X."""

SOLVENT = "H2O"
"""str: solvent component."""

BASE_UNITS = {
    "time": pyunits.s,
    "length": pyunits.m,
    "mass": pyunits.kg,
    "amount": pyunits.mol,
    "temperature": pyunits.K,
}
"""dict: SI base units of the liquid property and reaction packages."""


# -----------------------------------------------------------------------------
# Water density and neat-water concentration
class DensMolWater:
    r"""Neat-water molar concentration C_H2O = ρ_sol / M_w (§12.1); ``dens_mol_liq_comp``.

    ρ_sol is the Kell (1975) form, with t = T - 273.15 K:

    .. math::

       \rho_{sol} = \frac{a_0 + a_1 t + a_2 t^2 + a_3 t^3 + a_4 t^4 + a_5 t^5}{1 + b\,t}
    """

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create the Kell coefficients on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Water component; gets ``dens_kell_a0``--``a5`` (kg m^-3 K^-n) and ``dens_kell_b``
            (K^-1).
        """
        for n in range(6):
            name = f"a{n}"
            u = pyunits.kg / pyunits.m**3 / pyunits.K**n
            cobj.add_component(f"dens_kell_{name}", Var(units=u, doc=f"Kell {name}"))
            set_param_from_config(cobj, param="dens_kell", index=name)
        cobj.dens_kell_b = Var(units=pyunits.K**-1, doc="Kell b")
        set_param_from_config(cobj, param="dens_kell", index="b")

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return C_H2O (mol m^-3).

        Parameters
        ----------
        b : StateBlockData
            State block.
        cobj : idaes.core.base.components.ComponentData
            Water component.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Neat-water molar concentration, mol m^-3.
        """
        return dens_mass_water(cobj, T) / cobj.mw


def dens_mass_water(cobj: ComponentData, T: Any) -> Any:
    """Return the Kell (1975) water density ρ_sol (kg m^-3) (§12.1).

    Parameters
    ----------
    cobj : idaes.core.base.components.ComponentData
        Water component with the Kell coefficients.
    T : pyomo Var
        Temperature, K.

    Returns
    -------
    pyomo expression
        Water density, kg m^-3.
    """
    t = T - 273.15 * pyunits.K
    num = sum(getattr(cobj, f"dens_kell_a{n}") * t**n for n in range(6))
    return num / (1 + cobj.dens_kell_b * t)


def _rho(b: Any, T: Any) -> Any:
    """Water density ρ_sol(T) (kg m^-3) from the state block's parameters."""
    return dens_mass_water(b.params.get_component(SOLVENT), T)


# -----------------------------------------------------------------------------
# Equation of state
class DiluteAqueous(Ideal):
    r"""Ideal aqueous solution in which solutes take no volume (§3, §3.1, §12.1).

    .. math::

       \rho_L = \frac{C_{\mathrm{H_2O}}}{x_{\mathrm{H_2O}}}, \qquad
       a_i = c_i \ (\gamma_i = 1), \qquad
       \ln a_w = -M_w \sum_{k \ne w} \frac{c_k}{\rho_{sol}}

    a_w is the ideal (SIT = 0) water activity of §3.1.5, with 1/M_w = 55.5084 mol kg^-1.
    """

    @staticmethod
    def dens_mol_phase(b: Any, p: str) -> Any:
        """Return the liquid molar density (mol m^-3).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.

        Returns
        -------
        pyomo expression
            C_H2O / x_H2O, mol m^-3.
        """
        cobj = b.params.get_component(SOLVENT)
        c_w = DensMolWater.return_expression(b, cobj, b.temperature)
        return c_w / b.mole_frac_phase_comp_true[p, SOLVENT]

    @staticmethod
    def act_phase_comp(b: Any, p: str, j: str) -> Any:
        """Return the activity of a component.

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.

        Returns
        -------
        pyomo expression
            a_w (dimensionless) for water; c_j (mol m^-3) for solutes.
        """
        conc = b.conc_mol_phase_comp_true
        if j != SOLVENT:
            return conc[p, j]
        cobj = b.params.get_component(SOLVENT)
        rho = _rho(b, b.temperature)
        m_sum = sum(
            conc[p, k] / rho for pp, k in b.params.true_phase_component_set if pp == p and k != j
        )
        return exp(-cobj.mw * m_sum)

    @staticmethod
    def act_phase_comp_true(b: Any, p: str, j: str) -> Any:
        """Return the activity of a true component; see :meth:`act_phase_comp`.

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.

        Returns
        -------
        pyomo expression
            Activity.
        """
        return DiluteAqueous.act_phase_comp(b, p, j)

    @staticmethod
    def act_coeff_phase_comp(b: Any, p: str, j: str) -> Any:
        """Return the activity coefficient, 1 (SIT = 0).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.

        Returns
        -------
        int
            1.
        """
        return 1


# -----------------------------------------------------------------------------
# Vapor pressure of non-volatile species
class PressureSatNone:
    """Vapor pressure of a non-volatile species, 0 Pa (§4: only H2O, CO2 and O2 transfer)."""

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create no parameters.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        """

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any, dT: bool = False) -> Any:
        """Return 0 Pa (0 Pa K^-1 with ``dT``).

        Parameters
        ----------
        b : StateBlockData
            State block.
        cobj : idaes.core.base.components.ComponentData
            Component object.
        T : pyomo Var
            Temperature, K.
        dT : bool, optional
            Return the temperature derivative.

        Returns
        -------
        pyomo expression
            Vapor pressure, Pa (or Pa K^-1).
        """
        return 0 * pyunits.Pa / (pyunits.K if dT else 1)


# -----------------------------------------------------------------------------
# Henry's constants
def _henry_kpc(b: Any, H: Any, T: Any) -> Any:
    """Convert a mole-fraction Henry's constant H (bar) to Kpc = H M_w / ρ_sol (Pa m^3 mol^-1)."""
    cobj = b.params.get_component(SOLVENT)
    units = b.params.get_metadata().derived_units
    return pyunits.convert(H * cobj.mw / _rho(b, T), to_units=units.PRESSURE / units.DENSITY_MOLE)


class HenryCO2:
    r"""CO2 Henry's constant, van't Hoff (§4, §12.1), as Kpc (Pa m^3 mol^-1).

    .. math::

       H_{CO_2} = H_\mathrm{ref}\exp\left[-B\left(\frac{1}{T}-\frac{1}{T_\mathrm{ref}}\right)
       \right], \qquad p_{CO_2} = \frac{H_{CO_2} M_w}{\rho_{sol}}[\mathrm{CO_2}]
    """

    @staticmethod
    def build_parameters(cobj: ComponentData, p: str, h_type: HenryType) -> None:
        """Create H_ref (bar) and B (K) on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        p : str
            Phase name.
        h_type : HenryType
            Henry's constant type (Kpc).
        """
        cobj.henry_Href = Var(units=pyunits.bar, doc="H at T_ref")
        set_param_from_config(cobj, param="henry_Href")
        cobj.henry_B = Var(units=pyunits.K, doc="van't Hoff slope")
        set_param_from_config(cobj, param="henry_B")

    @staticmethod
    def return_expression(b: Any, p: str, j: str, T: Any) -> Any:
        """Return Kpc (Pa m^3 mol^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Henry's constant, Pa m^3 mol^-1.
        """
        cobj = b.params.get_component(j)
        Tr = b.params.temperature_ref
        H = cobj.henry_Href * exp(-cobj.henry_B * (1 / T - 1 / Tr))
        return _henry_kpc(b, H, T)


class HenryO2:
    r"""O2 Henry's constant from the CRC 5-134 solubility (§4.2, §12.1), as Kpc.

    .. math::

       H_{O_2} = \frac{p^\circ}{X_1}, \qquad \ln X_1 = A + \frac{B}{T^*} + C\ln T^*,
       \qquad T^* = \frac{T}{100\ \mathrm{K}}
    """

    @staticmethod
    def build_parameters(cobj: ComponentData, p: str, h_type: HenryType) -> None:
        """Create A, B, C (dimensionless) and p° (bar) on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        p : str
            Phase name.
        h_type : HenryType
            Henry's constant type (Kpc).
        """
        for i in ("A", "B", "C"):
            cobj.add_component(
                f"henry_coeff_{i}", Var(units=pyunits.dimensionless, doc=f"ln X1 {i}")
            )
            set_param_from_config(cobj, param="henry_coeff", index=i)
        cobj.henry_p0 = Var(units=pyunits.bar, doc="Reference pressure")
        set_param_from_config(cobj, param="henry_p0")

    @staticmethod
    def return_expression(b: Any, p: str, j: str, T: Any) -> Any:
        """Return Kpc (Pa m^3 mol^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Henry's constant, Pa m^3 mol^-1.
        """
        cobj = b.params.get_component(j)
        Ts = T / (100 * pyunits.K)
        ln_x1 = cobj.henry_coeff_A + cobj.henry_coeff_B / Ts + cobj.henry_coeff_C * log(Ts)
        return _henry_kpc(b, cobj.henry_p0 / exp(ln_x1), T)


# -----------------------------------------------------------------------------
# Transport properties
def visc_d_water(pobj: PhaseData, T: Any) -> Any:
    """Return the Vogel liquid viscosity μ_sol (Pa s) (§12.1).

    Parameters
    ----------
    pobj : idaes.core.base.phases.PhaseData
        Liquid phase with the Vogel coefficients.
    T : pyomo expression
        Temperature, K.

    Returns
    -------
    pyomo expression
        Dynamic viscosity, Pa s.
    """
    return exp(pobj.visc_d_A + pobj.visc_d_B / (T - pobj.visc_d_C)) * pyunits.Pa * pyunits.s


class ViscosityVogel:
    r"""Liquid dynamic viscosity, Vogel form (§12.1); phase property ``visc_d_phase``.

    .. math::

       \ln\frac{\mu_{sol}}{\mathrm{Pa\ s}} = A_\mu + \frac{B_\mu}{T - C_\mu}
    """

    @staticmethod
    def build_parameters(pobj: PhaseData) -> None:
        """Create A_μ (dimensionless), B_μ and C_μ (K) on the phase.

        Parameters
        ----------
        pobj : idaes.core.base.phases.PhaseData
            Liquid phase object.
        """
        pobj.visc_d_A = Var(units=pyunits.dimensionless, doc="Vogel A")
        set_param_from_config(pobj, param="visc_d_A")
        pobj.visc_d_B = Var(units=pyunits.K, doc="Vogel B")
        set_param_from_config(pobj, param="visc_d_B")
        pobj.visc_d_C = Var(units=pyunits.K, doc="Vogel C")
        set_param_from_config(pobj, param="visc_d_C")

    @staticmethod
    def return_expression(b: Any, p: str) -> Any:
        """Return μ_sol (Pa s).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.

        Returns
        -------
        pyomo expression
            Dynamic viscosity, Pa s.
        """
        return visc_d_water(b.params.get_phase(p), b.temperature)


class SurfTensQuadratic:
    r"""Liquid surface tension, quadratic in t = T - 273.15 K (§12.1); ``surf_tens_phase``.

    .. math::

       \sigma = s_0 + s_1 t + s_2 t^2
    """

    @staticmethod
    def build_parameters(pobj: PhaseData) -> None:
        """Create s_0 (N m^-1), s_1 (N m^-1 K^-1) and s_2 (N m^-1 K^-2) on the phase.

        Parameters
        ----------
        pobj : idaes.core.base.phases.PhaseData
            Liquid phase object.
        """
        for n in range(3):
            u = pyunits.N / pyunits.m / pyunits.K**n
            pobj.add_component(f"surf_tens_coeff_s{n}", Var(units=u, doc=f"Surface tension s{n}"))
            set_param_from_config(pobj, param="surf_tens_coeff", index=f"s{n}")

    @staticmethod
    def return_expression(b: Any, p: str) -> Any:
        """Return σ (N m^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.

        Returns
        -------
        pyomo expression
            Surface tension, N m^-1.
        """
        pobj = b.params.get_phase(p)
        t = b.temperature - 273.15 * pyunits.K
        return (
            pobj.surf_tens_coeff_s0 + pobj.surf_tens_coeff_s1 * t + pobj.surf_tens_coeff_s2 * t**2
        )


class DiffusStokesEinstein:
    r"""Liquid diffusivity scaled from 25 °C by Stokes--Einstein (§12.1).

    .. math::

       D_i(T) = D_{i,25}\,\frac{T/\mu_{sol}(T)}{T_\mathrm{ref}/\mu_{sol}(T_\mathrm{ref})}
    """

    @staticmethod
    def build_parameters(cobj: ComponentData, phase: str) -> None:
        """Create D_25 (m^2 s^-1) on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        phase : str
            Phase name (unused).
        """
        cobj.diffus_D25 = Var(units=pyunits.m**2 / pyunits.s, doc="D at T_ref")
        set_param_from_config(cobj, param="diffus_D25")

    @staticmethod
    def return_expression(b: Any, p: str, j: str, T: Any) -> Any:
        """Return D_i (m^2 s^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.
        j : str
            Component name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Liquid diffusivity, m^2 s^-1.
        """
        cobj = b.params.get_component(j)
        pobj = b.params.get_phase(p)
        Tr = b.params.temperature_ref
        return cobj.diffus_D25 * (T / visc_d_water(pobj, T)) / (Tr / visc_d_water(pobj, Tr))


# -----------------------------------------------------------------------------
# Equilibrium constants (log form, K in mol m^-3)
_LN_M3_PER_L = _ln(1e3)


class KaConstant:
    r"""Temperature-independent acid dissociation constant (§11, §12.1); R4--R6.

    .. math::

       K_{a,j} = 10^{-\mathrm{p}K_{a,j}} \times 10^3\ \mathrm{mol\ m^{-3}}
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create pKa (dimensionless) on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        rblock.k_eq_pKa = Var(units=pyunits.dimensionless, doc="pKa")
        set_param_from_config(rblock, param="k_eq_pKa", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return K_a (mol m^-3) from ``log_k_eq``.

        Parameters
        ----------
        b : StateBlockData
            State block.
        rblock : pyomo Block
            Reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Equilibrium constant, mol m^-3.
        """
        return exp(b.log_k_eq[r_idx]) * pyunits.mol / pyunits.m**3

    @staticmethod
    def return_log_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the constraint ln(K_a / mol m^-3) = -pKa ln 10 + ln 10^3.

        Parameters
        ----------
        b : StateBlockData
            State block.
        rblock : pyomo Block
            Reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo relational expression
            Constraint on ``log_k_eq``.
        """
        return b.log_k_eq[r_idx] == -rblock.k_eq_pKa * _ln(10) + _LN_M3_PER_L

    @staticmethod
    def calculate_scaling_factors(b: Any, rblock: Any) -> int:
        """Return the default scaling factor of ``log_k_eq``, 1."""
        return 1


class KaClarkeGlew(KaConstant):
    r"""Acid dissociation constant, Clarke and Glew with constant Δ_r C_p (§12.1); R9.

    .. math::

       \mathrm{p}K(T) = \mathrm{p}K_\mathrm{ref} - \frac{1}{R\ln 10}\left[\Delta_r H^\circ
       \left(\frac{1}{T_\mathrm{ref}} - \frac{1}{T}\right) + \Delta_r C_p^\circ
       \left(\frac{T_\mathrm{ref}}{T} - 1 + \ln\frac{T}{T_\mathrm{ref}}\right)\right]
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create pK_ref (dimensionless), Δ_r H (J mol^-1) and Δ_r C_p (J mol^-1 K^-1).

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        rblock.k_eq_pK_ref = Var(units=pyunits.dimensionless, doc="pK at T_ref")
        set_param_from_config(rblock, param="k_eq_pK_ref", config=config)
        rblock.k_eq_dH = Var(units=pyunits.J / pyunits.mol, doc="Reaction enthalpy")
        set_param_from_config(rblock, param="k_eq_dH", config=config)
        rblock.k_eq_dCp = Var(units=pyunits.J / pyunits.mol / pyunits.K, doc="Reaction cp")
        set_param_from_config(rblock, param="k_eq_dCp", config=config)

    @staticmethod
    def return_log_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the constraint ln(K_a / mol m^-3) = -pK(T) ln 10 + ln 10^3.

        Parameters
        ----------
        b : StateBlockData
            State block.
        rblock : pyomo Block
            Reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo relational expression
            Constraint on ``log_k_eq``.
        """
        pK = pk_clarke_glew(rblock, T, b.params.temperature_ref)
        return b.log_k_eq[r_idx] == -pK * _ln(10) + _LN_M3_PER_L


def pk_clarke_glew(rblock: Any, T: Any, T_ref: Any) -> Any:
    r"""Return pK(T) in the Clarke and Glew form with constant Δ_r C_p (§12.1).

    .. math::

       \mathrm{p}K(T) = \mathrm{p}K_\mathrm{ref} - \frac{1}{R\ln 10}\left[\Delta_r H^\circ
       \left(\frac{1}{T_\mathrm{ref}} - \frac{1}{T}\right) + \Delta_r C_p^\circ
       \left(\frac{T_\mathrm{ref}}{T} - 1 + \ln\frac{T}{T_\mathrm{ref}}\right)\right]

    Parameters
    ----------
    rblock : pyomo Block
        Reaction parameter block with ``k_eq_pK_ref`` (dimensionless), ``k_eq_dH``
        (J mol^-1) and ``k_eq_dCp`` (J mol^-1 K^-1), as built by
        :meth:`KaClarkeGlew.build_parameters`.
    T : pyomo Var or expression
        Temperature, K.
    T_ref : pyomo Param or expression
        Reference temperature, K.

    Returns
    -------
    pyomo expression
        pK, dimensionless.
    """
    R = Constants.gas_constant
    return rblock.k_eq_pK_ref - (
        rblock.k_eq_dH * (1 / T_ref - 1 / T) + rblock.k_eq_dCp * (T_ref / T - 1 + log(T / T_ref))
    ) / (R * _ln(10))


class KwBanduraLvov(KaConstant):
    r"""Water autoionization, Bandura and Lvov (2006) Eq. 39, for R10 (§3, §12.1).

    K_w is on a molality basis with ρ = ρ_sol in g cm^-3 and M_w in kg mol^-1:

    .. math::

       \mathrm{p}K_w = -2n\left[\log_{10}(1 + Z) - \frac{Z}{Z + 1}\,\rho\left(\beta_0
       + \frac{\beta_1}{T} + \beta_2\rho\right)\right] + \mathrm{p}K_w^G + 2\log_{10} M_w

    .. math::

       Z = \rho\exp\left(\alpha_0 + \frac{\alpha_1}{T} + \frac{\alpha_2}{T^2}\rho^{2/3}\right),
       \qquad \mathrm{p}K_w^G = g_0 + \frac{g_1}{T} + \frac{g_2}{T^2} + \frac{g_3}{T^3}

    The equilibrium constant of R10, with [H2O] in the quotient, is

    .. math::

       K = \frac{K_{10}}{C_{\mathrm{H_2O}}}, \qquad K_{10} = K_w\rho_{sol}^2, \qquad
       C_{\mathrm{H_2O}} = \frac{\rho_{sol}}{M_w}
    """

    _COEFFS = (
        ("n", pyunits.dimensionless),
        ("a0", pyunits.dimensionless),
        ("a1", pyunits.K),
        ("a2", pyunits.K**2),
        ("b0", pyunits.dimensionless),
        ("b1", pyunits.K),
        ("b2", pyunits.dimensionless),
        ("g0", pyunits.dimensionless),
        ("g1", pyunits.K),
        ("g2", pyunits.K**2),
        ("g3", pyunits.K**3),
    )

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create the Eq. 39 coefficients ``k_eq_coeff_<name>`` on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        for name, u in KwBanduraLvov._COEFFS:
            rblock.add_component(f"k_eq_coeff_{name}", Var(units=u, doc=f"Kw {name}"))
            set_param_from_config(rblock, param="k_eq_coeff", index=name, config=config)

    @staticmethod
    def return_log_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the constraint ln(K / mol m^-3) = ln(K_10 / C_H2O).

        Parameters
        ----------
        b : StateBlockData
            State block.
        rblock : pyomo Block
            Reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo relational expression
            Constraint on ``log_k_eq``.
        """
        k = {name: getattr(rblock, f"k_eq_coeff_{name}") for name, _ in KwBanduraLvov._COEFFS}
        cw = b.params.get_component(SOLVENT)
        rho_si = _rho(b, T)
        rho = rho_si / (1000 * pyunits.kg / pyunits.m**3)
        mw = cw.mw / (pyunits.kg / pyunits.mol)
        Z = rho * exp(k["a0"] + k["a1"] / T + k["a2"] / T**2 * rho ** (2 / 3))
        pKw_G = k["g0"] + k["g1"] / T + k["g2"] / T**2 + k["g3"] / T**3
        pKw = (
            -2
            * k["n"]
            * (log10(1 + Z) - Z / (Z + 1) * rho * (k["b0"] + k["b1"] / T + k["b2"] * rho))
            + pKw_G
            + 2 * log10(mw)
        )
        rho_kg = rho_si / (pyunits.kg / pyunits.m**3)
        ln_K10 = -pKw * _ln(10) + 2 * log(rho_kg)
        ln_C_H2O = log(rho_kg / mw)
        return b.log_k_eq[r_idx] == ln_K10 - ln_C_H2O


# -----------------------------------------------------------------------------
INHERENT = {
    "R4": ({"QH": -1, "Q_-": 1, "H_+": 1}, KaConstant),
    "R5": ({"QH2": -1, "QH_-": 1, "H_+": 1}, KaConstant),
    "R6": ({"QH_-": -1, "Q_2-": 1, "H_+": 1}, KaConstant),
    "R9": ({"HCO3_-": -1, "CO3_2-": 1, "H_+": 1}, KaClarkeGlew),
    "R10": ({"H2O": -1, "H_+": 1, "OH_-": 1}, KwBanduraLvov),
}
"""dict: inherent reaction name to (stoichiometry, equilibrium-constant class) (§2)."""


def charges(par: dict[str, tuple[float, Any]]) -> dict[str, int]:
    """Return the charge of every component, including z_Q and z_X (§8.6).

    Parameters
    ----------
    par : dict
        Parameters from :func:`~echem_cc.properties.parameters.read_parameters`.

    Returns
    -------
    dict of str to int
        Component name to charge.
    """
    z_q = int(par["z_Q"][0])
    z = {}
    for j, (_, z0, backbone) in SPECIES.items():
        z[j] = int(par["z_X"][0]) if z0 is None else z0 + (z_q if backbone else 0)
    return z


def scale_log_concentrations(b: Any, floor: float = 1e-12) -> None:
    """Scale each ``exp(log c) = c`` constraint of a state block by 1/c at the current values.

    IPOPT's absolute tolerance is comparable to the smallest concentrations (to about
    1e-10 mol m^-3), so these constraints need relative scaling. Call after initialization.

    Parameters
    ----------
    b : StateBlockData
        Liquid state block with ``log_conc_mol_phase_comp_true`` built.
    floor : float, optional
        Lower limit on c in the scaling factor, mol m^-3.
    """
    for idx, con in b.log_conc_mol_phase_comp_true_eq.items():
        c = value(b.conc_mol_phase_comp_true[idx])
        constraint_scaling_transform(con, 1 / max(c, floor), overwrite=True)


def conc_supporting_electrolyte(path: str | PathLike | None = None) -> Any:
    """Return the supporting electrolyte anion concentration C_SE (mol m^-3) (§8.6).

    C_SE is a feed specification (the concentration of component X), not a property
    parameter; it is stored in the parameter CSV with z_X.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    pyomo expression
        C_SE with units, mol m^-3.
    """
    value, units = read_parameters(DEFAULT_PARAMETERS if path is None else path)["C_SE"]
    return value * units


def liquid_config(path: str | PathLike | None = None) -> dict[str, Any]:
    """Build the ``GenericParameterBlock`` configuration from a parameter CSV.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict
        Configuration for ``GenericParameterBlock(**liquid_config())``.

    Raises
    ------
    KeyError
        If a required parameter is missing from the CSV.
    ValueError
        If z_X is not negative.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    z = charges(par)
    if z["X"] >= 0:
        raise ValueError("z_X must be negative")

    components = {}
    for j, (key, _, _) in SPECIES.items():
        data = {"mw": par[f"mw_{key}"], "diffus_D25": par[f"D25_{key}"]}
        comp = {"parameter_data": data, "diffus_phase_comp": {"Liq": DiffusStokesEinstein}}
        if j == SOLVENT:
            comp["type"] = Solvent
            comp["dens_mol_liq_comp"] = DensMolWater
            comp["pressure_sat_comp"] = NIST
            data["dens_kell"] = {f"a{n}": par[f"rho_a{n}"] for n in range(6)}
            data["dens_kell"]["b"] = par["rho_b"]
            data["pressure_sat_comp_coeff"] = {i: par[f"{i}_w"] for i in ("A", "B", "C")}
        elif z[j] > 0:
            comp.update(type=Cation, charge=z[j])
        elif z[j] < 0:
            comp.update(type=Anion, charge=z[j])
        else:
            comp["type"] = Solute
        if j not in (SOLVENT, "CO2", "O2"):
            comp["pressure_sat_comp"] = PressureSatNone
        if j == "CO2":
            comp["henry_component"] = {
                "Liq": {"method": HenryCO2, "type": HenryType.Kpc, "basis": StateIndex.true}
            }
            data["henry_Href"] = par["Href_H_CO2"]
            data["henry_B"] = par["B_H_CO2"]
        elif j == "O2":
            comp["henry_component"] = {
                "Liq": {"method": HenryO2, "type": HenryType.Kpc, "basis": StateIndex.true}
            }
            data["henry_coeff"] = {i: par[f"{i}_H_O2"] for i in ("A", "B", "C")}
            data["henry_p0"] = par["p0_H_O2"]
        components[j] = comp

    reaction_data = {
        "R4": {"k_eq_pKa": par["pKa4"]},
        "R5": {"k_eq_pKa": par["pKa5"]},
        "R6": {"k_eq_pKa": par["pKa6"]},
        "R9": {
            "k_eq_pK_ref": par["pK_pKa9"],
            "k_eq_dH": par["dH_pKa9"],
            "k_eq_dCp": par["dCp_pKa9"],
        },
        "R10": {"k_eq_coeff": {name: par[f"{name}_Kw"] for name, _ in KwBanduraLvov._COEFFS}},
    }
    inherent = {
        r: {
            "stoichiometry": {("Liq", j): nu for j, nu in stoich.items()},
            "equilibrium_constant": k_eq,
            "equilibrium_form": log_power_law_equil,
            "concentration_form": ConcentrationForm.molarity,
            "parameter_data": reaction_data[r],
        }
        for r, (stoich, k_eq) in INHERENT.items()
    }

    return {
        "components": components,
        "phases": {
            "Liq": {
                "type": AqueousPhase,
                "equation_of_state": DiluteAqueous,
                "visc_d_phase": ViscosityVogel,
                "surf_tens_phase": SurfTensQuadratic,
                "parameter_data": {
                    "visc_d_A": par["A_mu"],
                    "visc_d_B": par["B_mu"],
                    "visc_d_C": par["C_mu"],
                    "surf_tens_coeff": {f"s{n}": par[f"s{n}"] for n in range(3)},
                },
            }
        },
        "base_units": BASE_UNITS,
        "state_definition": FcTP,
        "state_bounds": {
            "flow_mol_comp": (0, 1, 1e4, pyunits.mol / pyunits.s),
            "temperature": (273.15, 298.15, 373.15, pyunits.K),
            "pressure": (1e4, 101325, 1e6, pyunits.Pa),
        },
        "state_components": StateIndex.true,
        "pressure_ref": (101325, pyunits.Pa),
        "temperature_ref": par["T_ref"],
        "inherent_reactions": inherent,
    }
