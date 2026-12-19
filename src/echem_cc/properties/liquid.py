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
R4, R5, R6, R9 and R10, in log form on a molar concentration basis (mol m^-3), with the SIT
activity coefficients for SIT = 1 (§3.1.1). The
hydroxide routes R15--R17 are R6 - R10, R9 - R10 and R5 - R10 (§11.4) and add no equilibria.
With water an explicit species, R10 carries the neat-water concentration (§3):

.. math::

   \frac{[\mathrm{H^+}][\mathrm{OH^-}]}{[\mathrm{H_2O}]} = \frac{K_{10}}{C_{\mathrm{H_2O}}}

Each inherent reaction has ``dh_rxn`` consistent with its K(T), on the molality basis
(Δ_r H = -R d ln K°/d(1/T), without the concentration-scale factors ρ_sol^2 and C_H2O):
van 't Hoff (Δ_r H in the CSV) for R4--R6, R13 and R14, Clarke and Glew for R9, Bandura and
Lvov for R10 and -F(E_1 - E_2) for R1.

Liquid volume
-------------
Solutes take no volume: the molar density is C_H2O / x_H2O, so [H2O] = C_H2O(T) (§3, §12.1).

Properties
----------
- Water density, Kell (1975); C_H2O = ρ_sol / M_w (§12.1).
- Water activity (§3.1.5): ln a_w = -M_w Φ Σ_k m_k, m_k = c_k / ρ_sol, with Φ = 1 for
  SIT = 0.
- Water vapor pressure, Antoine (§4.1).
- Henry's constants of CO2 (van't Hoff) and O2 (CRC 5-134), as p = H M_w c / ρ_sol (§4, §4.2).
- Heats of solution of CO2 and O2 from d ln H/d(1/T) of the Henry's constants, mole-fraction
  basis (``dh_sol_comp``); latent heat of water, Δ_vap H = h_ig - h, with Δ_vap H at T_ref
  from the CSV (``dh_vap_H2O``). See :class:`DiluteAqueous`.
- Liquid viscosity (Vogel), surface tension (quadratic) and Stokes--Einstein diffusivities
  (§12.1).
- Heat capacity and enthalpy of a water-like solution: every component takes the specific
  heat capacity of water (CRC 6-1 fit), c_p,j = M_j c_p,w(T), with no heats of formation and
  h_j = 0 at T_ref; chemistry heat enters through the heats of reaction.

Activity (§3.1)
---------------
The SIT switch and parameters are in ``data/liquid_sit_parameters.csv``. With SIT = 0 the
solution is ideal (:class:`DiluteAqueous`, γ_i = 1); with SIT = 1, :class:`DiluteAqueousSIT`
gives SIT activity coefficients and the inherent equilibria hold on activities
(:class:`LogPowerLawActivityEquil`), with ``log_k_eq`` = ln K_j,0.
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
    LogPowerLawEquilScaler,
    log_power_law_equil,
)
from idaes.models.properties.modular_properties.state_definitions import FcTP
from pyomo.environ import Expression, Var, exp, log, log10, value
from pyomo.environ import units as pyunits

from echem_cc.properties.parameters import read_parameters
from echem_cc.properties.sit import (
    LN10,
    debye_huckel_slope,
    debye_huckel_term,
    osmotic_excess,
    permittivity_water,
)
from echem_cc.properties.vapor import CpMolIG, EnthMolIG

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "liquid_parameters.csv"
"""Path: default liquid parameter CSV."""

DEFAULT_SIT_PARAMETERS = Path(__file__).parent / "data" / "liquid_sit_parameters.csv"
"""Path: default SIT parameter CSV."""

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

SPECTATOR = "Na_+"
"""str: spectator cation; the only cation with SIT interaction coefficients (§3.1.3, §8.6)."""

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


def dens_mass_water_dT(cobj: ComponentData, T: Any) -> Any:
    r"""Return dρ_sol/dT of the Kell (1975) water density (kg m^-3 K^-1).

    With N = Σ a_n t^n and D = 1 + b t, t = T - 273.15 K:

    .. math::

       \frac{d\rho_{sol}}{dT} = \frac{N'D - N b}{D^2}, \qquad N' = \sum_{n=1}^{5} n a_n t^{n-1}

    Parameters
    ----------
    cobj : idaes.core.base.components.ComponentData
        Water component with the Kell coefficients.
    T : pyomo Var
        Temperature, K.

    Returns
    -------
    pyomo expression
        Temperature derivative of the water density, kg m^-3 K^-1.
    """
    t = T - 273.15 * pyunits.K
    num = sum(getattr(cobj, f"dens_kell_a{n}") * t**n for n in range(6))
    dnum = sum(n * getattr(cobj, f"dens_kell_a{n}") * t ** (n - 1) for n in range(1, 6))
    den = 1 + cobj.dens_kell_b * t
    return (dnum * den - num * cobj.dens_kell_b) / den**2


def _rho(b: Any, T: Any) -> Any:
    """Water density ρ_sol(T) (kg m^-3) from the state block's parameters."""
    return dens_mass_water(b.params.get_component(SOLVENT), T)


# -----------------------------------------------------------------------------
# Heat capacity and enthalpy: water-like solution
_N_CP = 5


def cp_mass_water(cobj: ComponentData, T: Any) -> Any:
    r"""Return the specific heat capacity of liquid water c_p,w (J kg^-1 K^-1).

    Quartic in t = T - 273.15 K, fitted to CRC Table 6-1 (IAPWS-95, 1 bar, 0--99.6 °C):

    .. math::

       c_{p,w} = \sum_{n=0}^{4} c_n t^n

    Parameters
    ----------
    cobj : idaes.core.base.components.ComponentData
        Water component with ``cp_mass_coeff_c0``--``c4`` (J kg^-1 K^-(n+1)).
    T : pyomo Var or expression
        Temperature, K.

    Returns
    -------
    pyomo expression
        Specific heat capacity, J kg^-1 K^-1.
    """
    t = T - 273.15 * pyunits.K
    return sum(getattr(cobj, f"cp_mass_coeff_c{n}") * t**n for n in range(_N_CP))


def enth_mass_water(cobj: ComponentData, T: Any, T_ref: Any) -> Any:
    r"""Return the specific enthalpy of liquid water h_w (J kg^-1), zero at T_ref.

    Integral of :func:`cp_mass_water`, with t = T - 273.15 K and t_r = T_ref - 273.15 K:

    .. math::

       h_w = \int_{T_\mathrm{ref}}^{T} c_{p,w}\,dT
       = \sum_{n=0}^{4} \frac{c_n}{n+1}\left(t^{n+1} - t_r^{n+1}\right)

    Parameters
    ----------
    cobj : idaes.core.base.components.ComponentData
        Water component with ``cp_mass_coeff_c0``--``c4`` (J kg^-1 K^-(n+1)).
    T : pyomo Var or expression
        Temperature, K.
    T_ref : pyomo Param or expression
        Reference temperature, K.

    Returns
    -------
    pyomo expression
        Specific enthalpy, J kg^-1.
    """
    t = T - 273.15 * pyunits.K
    t_r = T_ref - 273.15 * pyunits.K
    return sum(
        getattr(cobj, f"cp_mass_coeff_c{n}") / (n + 1) * (t ** (n + 1) - t_r ** (n + 1))
        for n in range(_N_CP)
    )


class CpMolWaterLike:
    r"""Molar heat capacity of a component in a water-like solution; ``cp_mol_liq_comp``.

    Every component takes the specific heat capacity of water, so the solution has the mass
    heat capacity of water at any composition; chemistry heat enters through the heats of
    reaction:

    .. math::

       c_{p,j} = M_j\,c_{p,w}(T)

    with c_p,w from :func:`cp_mass_water`. The c_p,w coefficients are built on the water
    component only.
    """

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create c_0--c_4 (J kg^-1 K^-(n+1)) on the water component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object; parameters are created only for water.
        """
        if cobj.local_name != SOLVENT or hasattr(cobj, "cp_mass_coeff_c0"):
            return
        for n in range(_N_CP):
            u = pyunits.J / pyunits.kg / pyunits.K ** (n + 1)
            cobj.add_component(f"cp_mass_coeff_c{n}", Var(units=u, doc=f"Water cp c{n}"))
            set_param_from_config(cobj, param="cp_mass_coeff", index=f"c{n}")

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return c_p,j (J mol^-1 K^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        cobj : idaes.core.base.components.ComponentData
            Component object.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Molar heat capacity, J mol^-1 K^-1.
        """
        return cobj.mw * cp_mass_water(b.params.get_component(SOLVENT), T)


class EnthMolWaterLike:
    r"""Molar enthalpy of a component in a water-like solution; ``enth_mol_liq_comp``.

    No heats of formation; h_j = 0 at T_r = T_ref, the reference of the vapor package:

    .. math::

       h_j = M_j\,h_w(T) = M_j\int_{T_\mathrm{ref}}^{T} c_{p,w}\,dT

    with h_w from :func:`enth_mass_water`.
    """

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create the c_p,w coefficients on the water component if absent.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        """
        CpMolWaterLike.build_parameters(cobj)

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return h_j (J mol^-1) relative to T_ref.

        Parameters
        ----------
        b : StateBlockData
            State block.
        cobj : idaes.core.base.components.ComponentData
            Component object.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Molar enthalpy, J mol^-1.
        """
        cw = b.params.get_component(SOLVENT)
        return cobj.mw * enth_mass_water(cw, T, b.params.temperature_ref)


class EnthMolIGWater:
    r"""Ideal-gas enthalpy of water on the liquid reference; ``enth_mol_ig_comp`` of H2O.

    Liquid water has h = 0 at T_ref (:class:`EnthMolWaterLike`), so the vapor lies
    Δ_vap H_ref above it at T_ref; c_p,ig is that of the vapor package
    (:class:`~echem_cc.properties.vapor.CpMolIG`, Hilliard 1998):

    .. math::

       h_\mathrm{ig}(T) = \Delta_\mathrm{vap}H_\mathrm{ref}
       + \int_{T_\mathrm{ref}}^{T} c_{p,\mathrm{ig}}\,dT
    """

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create Δ_vap H_ref (J mol^-1) and the c_p,ig coefficients on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Water component; gets ``dh_vap_ref`` (J mol^-1) and ``cp_mol_ig_comp_coeff_1``
            (dimensionless), ``_2`` (K^-1) and ``_3`` (K^2).
        """
        EnthMolIG.build_parameters(cobj)
        if hasattr(cobj, "dh_vap_ref"):
            return
        cobj.dh_vap_ref = Var(units=pyunits.J / pyunits.mol, doc="Enthalpy of vaporization")
        set_param_from_config(cobj, param="dh_vap_ref")

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return h_ig (J mol^-1) relative to liquid water at T_ref.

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
            Ideal-gas molar enthalpy, J mol^-1.
        """
        return cobj.dh_vap_ref + EnthMolIG.return_expression(b, cobj, T)


# -----------------------------------------------------------------------------
# Equation of state
class DiluteAqueous(Ideal):
    r"""Ideal aqueous solution in which solutes take no volume (§3, §3.1, §12.1).

    .. math::

       \rho_L = \frac{C_{\mathrm{H_2O}}}{x_{\mathrm{H_2O}}}, \qquad
       a_i = c_i \ (\gamma_i = 1), \qquad
       \ln a_w = -M_w \sum_{k \ne w} \frac{c_k}{\rho_{sol}}

    a_w is the ideal (SIT = 0) water activity of §3.1.5, with 1/M_w = 55.5084 mol kg^-1.

    State-block expressions
    -----------------------
    ``dh_sol_comp`` (J mol^-1), indexed by the Henry components (CO2, O2): the heat of
    solution from the ideal gas to infinite dilution, from the method's ``dh_sol``
    (:meth:`HenryCO2.dh_sol`, :meth:`HenryO2.dh_sol`). ``dh_vap_H2O`` (J mol^-1): the
    latent heat of water,

    .. math::

       \Delta_\mathrm{vap}H(T) = h_\mathrm{ig,H_2O}(T) - h_\mathrm{H_2O}(T)

    with h_ig from :class:`EnthMolIGWater` and h from :class:`EnthMolWaterLike`, so
    dΔ_vap H/dT = c_p,ig - c_p,H2O. Both are ideal-solution values: the temperature
    dependence of the activity coefficients (excess enthalpy) is not included.
    """

    @staticmethod
    def common(b: Any, pobj: PhaseData) -> None:
        """Build ``dh_sol_comp`` and ``dh_vap_H2O`` on the state block.

        Parameters
        ----------
        b : StateBlockData
            State block.
        pobj : idaes.core.base.phases.PhaseData
            Liquid phase.
        """
        p = pobj.local_name
        T = b.temperature
        henry = {
            j: b.params.get_component(j).config.henry_component[p]["method"]
            for pp, j in b.params.true_phase_component_set
            if pp == p and b.params.get_component(j).config.henry_component is not None
        }
        b.dh_sol_comp = Expression(
            list(henry),
            rule=lambda b, j: henry[j].dh_sol(b, j, T),
            doc="Heat of solution, ideal gas to infinite dilution",
        )
        cw = b.params.get_component(SOLVENT)
        b.dh_vap_H2O = Expression(
            expr=EnthMolIGWater.return_expression(b, cw, T)
            - EnthMolWaterLike.return_expression(b, cw, T),
            doc="Latent heat of water",
        )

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


def _charge(b: Any, j: str) -> int:
    """Charge of component j (0 for a neutral species)."""
    return getattr(b.params.get_component(j).config, "charge", None) or 0


class DiluteAqueousSIT(DiluteAqueous):
    r"""Dilute aqueous solution with SIT activity coefficients (SIT = 1; §3.1, §8.6, §12.1).

    Solutes take no volume, as in :class:`DiluteAqueous`. With c_i and I in mol m^-3:

    .. math::

       \log_{10}\gamma_i = -z_i^2 D + \sum_j c_j\varepsilon_{ij}, \qquad
       D = \frac{A\sqrt{I}}{1 + B\rho_{sol}^{-1/2}\sqrt{I}}, \qquad
       I = \frac{1}{2}\sum_i z_i^2 c_i

    I includes Na+ and the supporting electrolyte anion X. ε_ij is nonzero only for Na+
    with an anion, so for an anion a, log10 γ_a = -z_a^2 D + ε_Na,a [Na+], and for Na+,
    log10 γ_Na = -D + Σ_a ε_Na,a c_a. Other cations get the Debye--Hückel term only and
    neutral species, water included, γ = 1 (§3.1.2). A and ε_r follow
    :func:`~echem_cc.properties.sit.debye_huckel_slope` and
    :func:`~echem_cc.properties.sit.permittivity_water` in the state-block temperature.

    Solute activities are a_i = γ_i c_i (mol m^-3). The water activity (§3.1.5) is

    .. math::

       \ln a_w = -M_w\Phi\sum_k m_k, \qquad m_k = \frac{c_k}{\rho_{sol}}

    with (Φ - 1) Σ m_k from :func:`~echem_cc.properties.sit.osmotic_excess`; the
    activity coefficient of water is γ_w = exp[-M_w (Φ - 1) Σ m_k].

    State-block expressions
    -----------------------
    ``sit_ionic_strength`` (I, mol m^-3), ``sit_A`` (A, m^3/2 mol^-1/2), ``sit_dh``
    (D, dimensionless), ``log_gamma_sit`` (ln γ_i of §3.1.1 by phase and true component,
    dimensionless; 0 for neutral species and water), ``sit_molality_sum`` (Σ m_k,
    mol kg^-1), ``sit_osmotic_excess`` ((Φ - 1) Σ m_k, mol kg^-1) and
    ``sit_osmotic_coeff`` (Φ, dimensionless). Single liquid phase only.
    """

    @staticmethod
    def build_parameters(pobj: PhaseData) -> None:
        """Create the SIT parameters on the phase.

        Parameters
        ----------
        pobj : idaes.core.base.phases.PhaseData
            Liquid phase; gets ``sit_C_DH`` (m^3/2 mol^-1/2 K^3/2), ``sit_eps_r_a``
            (dimensionless), ``sit_eps_r_b`` (K^-1), ``sit_eps_r_c`` (K^-2), ``sit_B``
            (kg^1/2 mol^-1/2), ``sit_I_max`` (mol m^-3) and ``sit_eps_Na`` (m^3 mol^-1,
            indexed by the anions in ``parameter_data["sit_eps_Na"]``).
        """
        pobj.sit_C_DH = Var(
            units=pyunits.m**1.5 * pyunits.mol**-0.5 * pyunits.K**1.5, doc="Debye-Huckel C"
        )
        set_param_from_config(pobj, param="sit_C_DH")
        for name, u in (("a", pyunits.dimensionless), ("b", pyunits.K**-1), ("c", pyunits.K**-2)):
            pobj.add_component(f"sit_eps_r_{name}", Var(units=u, doc=f"eps_r {name}"))
            set_param_from_config(pobj, param="sit_eps_r", index=name)
        pobj.sit_B = Var(units=pyunits.kg**0.5 * pyunits.mol**-0.5, doc="SIT B")
        set_param_from_config(pobj, param="sit_B")
        pobj.sit_I_max = Var(units=pyunits.mol / pyunits.m**3, doc="SIT ionic strength limit")
        set_param_from_config(pobj, param="sit_I_max")
        eps = pobj.config.parameter_data["sit_eps_Na"]
        u = pyunits.m**3 / pyunits.mol
        pobj.sit_eps_Na = Var(list(eps), units=u, doc="SIT eps of Na+ with an anion")
        for j, (v, vu) in eps.items():
            pobj.sit_eps_Na[j].fix(pyunits.convert_value(v, from_units=vu, to_units=u))

    @staticmethod
    def common(b: Any, pobj: PhaseData) -> None:
        """Build the expressions of :meth:`DiluteAqueous.common` and the SIT expressions.

        Parameters
        ----------
        b : StateBlockData
            State block.
        pobj : idaes.core.base.phases.PhaseData
            Liquid phase with the SIT parameters.
        """
        DiluteAqueous.common(b, pobj)
        p = pobj.local_name
        T = b.temperature
        comps = [j for pp, j in b.params.true_phase_component_set if pp == p]
        conc = b.conc_mol_phase_comp_true
        rho = _rho(b, T)
        eps = pobj.sit_eps_Na

        b.sit_ionic_strength = Expression(
            expr=0.5 * sum(_charge(b, j) ** 2 * conc[p, j] for j in comps if _charge(b, j)),
            doc="Ionic strength, mol m^-3",
        )
        eps_r = permittivity_water(pobj.sit_eps_r_a, pobj.sit_eps_r_b, pobj.sit_eps_r_c, T)
        b.sit_A = Expression(
            expr=debye_huckel_slope(pobj.sit_C_DH, eps_r, T), doc="Debye-Huckel slope"
        )
        b.sit_dh = Expression(
            expr=debye_huckel_term(b.sit_A, pobj.sit_B, rho, b.sit_ionic_strength),
            doc="Debye-Huckel term",
        )

        def rule_log_gamma(b: Any, pp: str, j: str) -> Any:
            z = _charge(b, j)
            if z == 0:
                return 0
            lg = -(z**2) * b.sit_dh
            if j in eps:
                lg = lg + eps[j] * conc[pp, SPECTATOR]
            elif j == SPECTATOR:
                lg = lg + sum(eps[a] * conc[pp, a] for a in eps)
            return LN10 * lg

        b.log_gamma_sit = Expression(
            b.params.true_phase_component_set, rule=rule_log_gamma, doc="ln gamma (SIT)"
        )

        m = {j: conc[p, j] / rho for j in comps if j != SOLVENT}
        b.sit_molality_sum = Expression(expr=sum(m.values()), doc="Sum of molalities")
        m_eps = m[SPECTATOR] * sum(eps[a] * m[a] for a in eps)
        b.sit_osmotic_excess = Expression(
            expr=osmotic_excess(b.sit_A, pobj.sit_B, rho, b.sit_ionic_strength, m_eps),
            doc="(Phi - 1) sum(m_k)",
        )
        b.sit_osmotic_coeff = Expression(
            expr=1 + b.sit_osmotic_excess / b.sit_molality_sum, doc="Osmotic coefficient"
        )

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
            a_w (dimensionless) for water; γ_j c_j (mol m^-3) for solutes.
        """
        if j != SOLVENT:
            return exp(b.log_gamma_sit[p, j]) * b.conc_mol_phase_comp_true[p, j]
        mw = b.params.get_component(SOLVENT).mw
        return exp(-mw * (b.sit_molality_sum + b.sit_osmotic_excess))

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
        return DiluteAqueousSIT.act_phase_comp(b, p, j)

    @staticmethod
    def act_coeff_phase_comp(b: Any, p: str, j: str) -> Any:
        """Return the activity coefficient.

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
            γ_w = exp[-M_w (Φ - 1) Σ m_k] for water; γ_j for solutes; dimensionless.
        """
        if j != SOLVENT:
            return exp(b.log_gamma_sit[p, j])
        mw = b.params.get_component(SOLVENT).mw
        return exp(-mw * b.sit_osmotic_excess)

    @staticmethod
    def act_coeff_phase_comp_true(b: Any, p: str, j: str) -> Any:
        """Return the activity coefficient of a true component; see :meth:`act_coeff_phase_comp`.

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
            Activity coefficient, dimensionless.
        """
        return DiluteAqueousSIT.act_coeff_phase_comp(b, p, j)


def sit_enabled(params: Any) -> bool:
    """Return whether a liquid parameter block uses SIT activity coefficients.

    Parameters
    ----------
    params : GenericParameterBlock
        Liquid property parameter block.

    Returns
    -------
    bool
        True if a phase has the :class:`DiluteAqueousSIT` equation of state.
    """
    return any(
        issubclass(params.get_phase(p).config.equation_of_state, DiluteAqueousSIT)
        for p in params.phase_list
    )


def ionic_strength_in_range(b: Any) -> bool:
    """Return whether the ionic strength of a solved SIT state block is within I_MAX_SIT.

    Parameters
    ----------
    b : StateBlockData
        Liquid state block with the :class:`DiluteAqueousSIT` equation of state.

    Returns
    -------
    bool
        True if I <= I_MAX_SIT.
    """
    pobj = b.params.get_phase(b.params.phase_list.first())
    return value(b.sit_ionic_strength) <= value(pobj.sit_I_max)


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

    @staticmethod
    def dh_sol(b: Any, j: str, T: Any) -> Any:
        r"""Return the heat of solution of CO2 (J mol^-1), from d ln H/d(1/T).

        On the mole-fraction basis of H (equivalently molality), without the ρ_sol(T) of
        Kpc, which is solution expansion rather than heat; the basis of the heats of
        reaction. With the solubility K = 1/H:

        .. math::

           \Delta_\mathrm{sol}H = -R\frac{d\ln K}{d(1/T)} = R\frac{d\ln H}{d(1/T)} = -RB

        Parameters
        ----------
        b : StateBlockData
            State block.
        j : str
            Component name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of solution, J mol^-1 (negative: exothermic).
        """
        return -Constants.gas_constant * b.params.get_component(j).henry_B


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

    @staticmethod
    def dh_sol(b: Any, j: str, T: Any) -> Any:
        r"""Return the heat of solution of O2 (J mol^-1), from d ln X_1/d(1/T).

        Mole-fraction basis, as :meth:`HenryCO2.dh_sol`. With the solubility K = X_1/p°:

        .. math::

           \Delta_\mathrm{sol}H = -R\frac{d\ln X_1}{d(1/T)}
           = R\left(C\,T - B\cdot 100\ \mathrm{K}\right)

        Parameters
        ----------
        b : StateBlockData
            State block.
        j : str
            Component name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of solution, J mol^-1 (negative: exothermic).
        """
        cobj = b.params.get_component(j)
        return Constants.gas_constant * (
            cobj.henry_coeff_C * T - cobj.henry_coeff_B * 100 * pyunits.K
        )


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


class KaVantHoff:
    r"""Acid dissociation constant, van 't Hoff with constant Δ_r H (§11, §12.1); R4--R6.

    .. math::

       \mathrm{p}K_{a,j}(T) = \mathrm{p}K_{a,j,\mathrm{ref}} - \frac{\Delta_r H_j}{R\ln 10}
       \left(\frac{1}{T_\mathrm{ref}} - \frac{1}{T}\right), \qquad
       K_{a,j} = 10^{-\mathrm{p}K_{a,j}} \times 10^3\ \mathrm{mol\ m^{-3}}

    With Δ_r H = 0, K_a,j is independent of T. The heat of reaction is
    :class:`DhRxnVantHoff`.
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create pKa at T_ref (dimensionless) and Δ_r H (J mol^-1) on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        rblock.k_eq_pKa = Var(units=pyunits.dimensionless, doc="pKa at T_ref")
        set_param_from_config(rblock, param="k_eq_pKa", config=config)
        rblock.k_eq_dH = Var(units=pyunits.J / pyunits.mol, doc="Reaction enthalpy")
        set_param_from_config(rblock, param="k_eq_dH", config=config)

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
        """Return the constraint ln(K_a / mol m^-3) = -pKa(T) ln 10 + ln 10^3.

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
        pK = pk_vant_hoff(rblock, T, b.params.temperature_ref)
        return b.log_k_eq[r_idx] == -pK * _ln(10) + _LN_M3_PER_L

    @staticmethod
    def calculate_scaling_factors(b: Any, rblock: Any) -> int:
        """Return the default scaling factor of ``log_k_eq``, 1."""
        return 1


class KaClarkeGlew(KaVantHoff):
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


def pk_vant_hoff(rblock: Any, T: Any, T_ref: Any) -> Any:
    r"""Return pK(T) for a constant Δ_r H (van 't Hoff).

    .. math::

       \mathrm{p}K(T) = \mathrm{p}K_\mathrm{ref} - \frac{\Delta_r H}{R\ln 10}
       \left(\frac{1}{T_\mathrm{ref}} - \frac{1}{T}\right)

    Parameters
    ----------
    rblock : pyomo Block
        Reaction parameter block with ``k_eq_pKa`` (dimensionless) and ``k_eq_dH``
        (J mol^-1), as built by :meth:`KaVantHoff.build_parameters`.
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
    return rblock.k_eq_pKa - rblock.k_eq_dH * (1 / T_ref - 1 / T) / (R * _ln(10))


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


class KwBanduraLvov(KaVantHoff):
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
        cw = b.params.get_component(SOLVENT)
        rho_si = _rho(b, T)
        pKw = pkw_bandura_lvov(rblock, T, rho_si, cw.mw)
        mw = cw.mw / (pyunits.kg / pyunits.mol)
        rho_kg = rho_si / (pyunits.kg / pyunits.m**3)
        ln_K10 = -pKw * _ln(10) + 2 * log(rho_kg)
        ln_C_H2O = log(rho_kg / mw)
        return b.log_k_eq[r_idx] == ln_K10 - ln_C_H2O


def _kw_coeffs(rblock: Any) -> dict[str, Any]:
    """Bandura and Lvov Eq. 39 coefficients of a reaction block, by name."""
    return {name: getattr(rblock, f"k_eq_coeff_{name}") for name, _ in KwBanduraLvov._COEFFS}


def pkw_bandura_lvov(rblock: Any, T: Any, rho: Any, mw: Any) -> Any:
    r"""Return pK_w (molality basis) of Bandura and Lvov (2006) Eq. 39.

    See :class:`KwBanduraLvov` for the equation.

    Parameters
    ----------
    rblock : pyomo Block
        Reaction parameter block with the Eq. 39 coefficients.
    T : pyomo Var or expression
        Temperature, K.
    rho : pyomo expression
        Water density, kg m^-3.
    mw : pyomo Var or expression
        Water molar mass, kg mol^-1.

    Returns
    -------
    pyomo expression
        pK_w, dimensionless.
    """
    k = _kw_coeffs(rblock)
    r = rho / (1000 * pyunits.kg / pyunits.m**3)
    m = mw / (pyunits.kg / pyunits.mol)
    Z = r * exp(k["a0"] + k["a1"] / T + k["a2"] / T**2 * r ** (2 / 3))
    pKw_G = k["g0"] + k["g1"] / T + k["g2"] / T**2 + k["g3"] / T**3
    return (
        -2 * k["n"] * (log10(1 + Z) - Z / (Z + 1) * r * (k["b0"] + k["b1"] / T + k["b2"] * r))
        + pKw_G
        + 2 * log10(m)
    )


def dpkw_dT_bandura_lvov(rblock: Any, T: Any, rho: Any, drho_dT: Any) -> Any:
    r"""Return dpK_w/dT (K^-1) of Bandura and Lvov (2006) Eq. 39, ρ = ρ_sol(T) included.

    With r = ρ / (1000 kg m^-3), r' = dr/dT, E = α_0 + α_1/T + α_2 r^(2/3) / T^2,
    Z = r e^E and B = r (β_0 + β_1/T + β_2 r):

    .. math::

       E' = -\frac{\alpha_1}{T^2} - \frac{2\alpha_2 r^{2/3}}{T^3}
       + \frac{2\alpha_2 r^{-1/3} r'}{3T^2}, \qquad
       Z' = Z\left(\frac{r'}{r} + E'\right), \qquad
       B' = r'\left(\beta_0 + \frac{\beta_1}{T} + \beta_2 r\right)
       + r\left(-\frac{\beta_1}{T^2} + \beta_2 r'\right)

    .. math::

       \frac{d\mathrm{p}K_w}{dT} = -2n\left[\frac{Z'}{(1 + Z)\ln 10}
       - \frac{Z' B}{(1 + Z)^2} - \frac{Z B'}{1 + Z}\right]
       - \frac{g_1}{T^2} - \frac{2 g_2}{T^3} - \frac{3 g_3}{T^4}

    Parameters
    ----------
    rblock : pyomo Block
        Reaction parameter block with the Eq. 39 coefficients.
    T : pyomo Var or expression
        Temperature, K.
    rho : pyomo expression
        Water density, kg m^-3.
    drho_dT : pyomo expression
        Temperature derivative of the water density, kg m^-3 K^-1.

    Returns
    -------
    pyomo expression
        dpK_w/dT, K^-1.
    """
    k = _kw_coeffs(rblock)
    ref = 1000 * pyunits.kg / pyunits.m**3
    r = rho / ref
    rp = drho_dT / ref
    E = k["a0"] + k["a1"] / T + k["a2"] / T**2 * r ** (2 / 3)
    Ep = (
        -k["a1"] / T**2
        - 2 * k["a2"] / T**3 * r ** (2 / 3)
        + 2 / 3 * k["a2"] / T**2 * r ** (-1 / 3) * rp
    )
    Z = r * exp(E)
    Zp = Z * (rp / r + Ep)
    Bc = k["b0"] + k["b1"] / T + k["b2"] * r
    B = r * Bc
    Bp = rp * Bc + r * (-k["b1"] / T**2 + k["b2"] * rp)
    Fp = Zp / ((1 + Z) * _ln(10)) - Zp * B / (1 + Z) ** 2 - Z * Bp / (1 + Z)
    dG = -k["g1"] / T**2 - 2 * k["g2"] / T**3 - 3 * k["g3"] / T**4
    return -2 * k["n"] * Fp + dG


class KComproportionationEquil:
    r"""Comproportionation equilibrium constant from the redox potentials (§11.2); R1 as inherent.

    .. math::

       K_1 = \exp\!\Big[\frac{F(E_1-E_2)}{RT}\Big]
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create E_1 and E_2 (V) on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        for e in ("E1", "E2"):
            rblock.add_component(f"k_eq_{e}", Var(units=pyunits.V, doc=f"Potential {e}"))
            set_param_from_config(rblock, param=f"k_eq_{e}", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return K_1 (dimensionless) from ``log_k_eq``.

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
            Equilibrium constant, dimensionless.
        """
        return exp(b.log_k_eq[r_idx])

    @staticmethod
    def return_log_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the constraint ln K_1 = F(E_1 - E_2)/(RT).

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
        F = Constants.faraday_constant
        R = Constants.gas_constant
        return b.log_k_eq[r_idx] == F * (rblock.k_eq_E1 - rblock.k_eq_E2) / (R * T)

    @staticmethod
    def calculate_scaling_factors(b: Any, rblock: Any) -> int:
        """Return the default scaling factor of ``log_k_eq``, 1."""
        return 1


class KBindingVantHoff:
    r"""Binding constant, van 't Hoff with constant Δ_r H (§11.1, §12.1); R13, R14 as inherent.

    .. math::

       K_j(T) = K_{j,\mathrm{ref}}\exp\left[-\frac{\Delta_r H_j}{R}
       \left(\frac{1}{T} - \frac{1}{T_\mathrm{ref}}\right)\right]

    K_j has units (mol m^-3)^Δν_j, with Δν_j the sum of the stoichiometric coefficients.
    With Δ_r H = 0, K_j is independent of T. The heat of reaction is :class:`DhRxnVantHoff`.
    """

    @staticmethod
    def _delta_nu(b: Any, r_idx: str) -> int:
        """Return Δν_j, the sum of the stoichiometric coefficients of reaction r_idx."""
        return int(sum(b.params.config.inherent_reactions[r_idx].stoichiometry.values()))

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create K_j,ref ((mol m^-3)^Δν) and Δ_r H (J mol^-1) on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Inherent reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        dnu = int(sum(config.stoichiometry.values()))
        u = (pyunits.mol / pyunits.m**3) ** dnu
        rblock.k_eq_ref = Var(units=u, doc="Equilibrium constant at T_ref")
        set_param_from_config(rblock, param="k_eq_ref", config=config)
        rblock.k_eq_dH = Var(units=pyunits.J / pyunits.mol, doc="Reaction enthalpy")
        set_param_from_config(rblock, param="k_eq_dH", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return K_j ((mol m^-3)^Δν) from ``log_k_eq``.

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
            Equilibrium constant, (mol m^-3)^Δν.
        """
        dnu = KBindingVantHoff._delta_nu(b, r_idx)
        return exp(b.log_k_eq[r_idx]) * (pyunits.mol / pyunits.m**3) ** dnu

    @staticmethod
    def return_log_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the constraint ln(K_j / (mol m^-3)^Δν) = ln K_j(T), van 't Hoff.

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
        dnu = KBindingVantHoff._delta_nu(b, r_idx)
        return b.log_k_eq[r_idx] == ln_k_vant_hoff(
            rblock, T, b.params.temperature_ref, (pyunits.mol / pyunits.m**3) ** dnu
        )

    @staticmethod
    def calculate_scaling_factors(b: Any, rblock: Any) -> int:
        """Return the default scaling factor of ``log_k_eq``, 1."""
        return 1


def ln_k_vant_hoff(rblock: Any, T: Any, T_ref: Any, units: Any) -> Any:
    r"""Return ln(K(T) / units) for a constant Δ_r H (van 't Hoff).

    .. math::

       \ln K(T) = \ln K_\mathrm{ref} - \frac{\Delta_r H}{R}
       \left(\frac{1}{T} - \frac{1}{T_\mathrm{ref}}\right)

    Parameters
    ----------
    rblock : pyomo Block
        Reaction parameter block with ``k_eq_ref`` (in ``units``) and ``k_eq_dH``
        (J mol^-1).
    T : pyomo Var or expression
        Temperature, K.
    T_ref : pyomo Param or expression
        Reference temperature, K.
    units : pyomo units
        Units of K, (mol m^-3)^Δν.

    Returns
    -------
    pyomo expression
        ln K, dimensionless.
    """
    R = Constants.gas_constant
    return log(rblock.k_eq_ref / units) - rblock.k_eq_dH / R * (1 / T - 1 / T_ref)


class LogPowerLawActivityEquil:
    r"""Log-form equilibrium on activities a_i = γ_i c_i, for SIT = 1 (§3.1.1, §3.1.2).

    ``log_k_eq`` stays ln K_j,0; the activity coefficients ``log_gamma_sit`` of
    :class:`DiluteAqueousSIT` give the effective, concentration-based constant:

    .. math::

       \ln K_{j,0} = \sum_i \nu_{ij}\left(\ln c_i + \ln\gamma_i\right)
       \iff K_j = \frac{\prod_P c_i^{\nu_{ij}}}{\prod_R c_i^{\nu_{ij}}}
       = K_{j,0}\frac{\prod_R\gamma_i^{\nu_{ij}}}{\prod_P\gamma_i^{\nu_{ij}}}
    """

    default_scaler = LogPowerLawEquilScaler

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return the equilibrium constraint.

        Parameters
        ----------
        b : StateBlockData
            State block.
        rblock : pyomo Block
            Inherent reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo relational expression
            ln K_j,0 = Σ ν_ij (ln c_i + ln γ_i).
        """
        e = 0
        for p, j in b.params.true_phase_component_set:
            o = rblock.reaction_order[p, j]
            if o.value != 0:
                e = e + o * (b.log_conc_mol_phase_comp_true[p, j] + b.log_gamma_sit[p, j])
        return b.log_k_eq[r_idx] == e

    @staticmethod
    def calculate_scaling_factors(b: Any, sf_keq: float) -> float:
        """Return the scaling factor of the constraint, that of ``log_k_eq``."""
        return sf_keq


# -----------------------------------------------------------------------------
# Heats of reaction (molality basis, consistent with K(T))
_DH_SCALE = 1e-4
"""float: default scaling factor of a heat of reaction, mol J^-1."""


def _temperature_ref(b: Any) -> Any:
    """T_ref of the liquid package from a state block or a reaction block."""
    return getattr(b, "state_ref", b).params.temperature_ref


class DhRxnVantHoff:
    r"""Heat of reaction of a van 't Hoff equilibrium constant; ``heat_of_reaction``.

    Δ_r H is the ``k_eq_dH`` of the equilibrium constant (:class:`KaVantHoff`,
    :class:`KBindingVantHoff`), so that

    .. math::

       \Delta_r H = -R\,\frac{d\ln K}{d(1/T)} = \mathrm{constant}
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create nothing; Δ_r H is built by the equilibrium-constant class.

        Parameters
        ----------
        rblock : pyomo Block
            Reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H (J mol^-1).

        Parameters
        ----------
        b : StateBlockData or ReactionBlockData
            State block (inherent reaction) or reaction block (rate reaction).
        rblock : pyomo Block
            Reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo Var
            Heat of reaction, J mol^-1.
        """
        return rblock.k_eq_dH

    @staticmethod
    def calculate_scaling_factors(b: Any, rblock: Any) -> float:
        """Return the default scaling factor of ``dh_rxn``, mol J^-1."""
        return _DH_SCALE


class DhRxnClarkeGlew(DhRxnVantHoff):
    r"""Heat of reaction of a Clarke and Glew pK (constant Δ_r C_p); R7 and R9.

    Consistent with :func:`pk_clarke_glew`:

    .. math::

       \Delta_r H(T) = -R\,\frac{d\ln K}{d(1/T)}
       = \Delta_r H^\circ + \Delta_r C_p^\circ\,(T - T_\mathrm{ref})
    """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H(T) (J mol^-1).

        Parameters
        ----------
        b : StateBlockData or ReactionBlockData
            State block (inherent reaction) or reaction block (rate reaction).
        rblock : pyomo Block
            Reaction parameter block with ``k_eq_dH`` and ``k_eq_dCp``.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of reaction, J mol^-1.
        """
        return rblock.k_eq_dH + rblock.k_eq_dCp * (T - _temperature_ref(b))


class DhRxnBanduraLvov(DhRxnVantHoff):
    r"""Heat of reaction of water autoionization from Bandura and Lvov (2006) Eq. 39; R10.

    On the molality basis (K_w), without the concentration-scale factors ρ_sol^2 and C_H2O
    of the R10 quotient constant; ρ_sol(T) inside Eq. 39 is included:

    .. math::

       \Delta_r H = RT^2\frac{d\ln K_w}{dT} = -RT^2\ln 10\,\frac{d\mathrm{p}K_w}{dT}

    with dpK_w/dT from :func:`dpkw_dT_bandura_lvov`.
    """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H(T) (J mol^-1).

        Parameters
        ----------
        b : StateBlockData
            Liquid state block.
        rblock : pyomo Block
            Reaction parameter block with the Eq. 39 coefficients.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of reaction, J mol^-1.
        """
        cw = b.params.get_component(SOLVENT)
        dpkw = dpkw_dT_bandura_lvov(rblock, T, dens_mass_water(cw, T), dens_mass_water_dT(cw, T))
        return -Constants.gas_constant * T**2 * _ln(10) * dpkw


class DhRxnComproportionation(DhRxnVantHoff):
    r"""Heat of reaction of comproportionation with T-independent E_1 and E_2; R1 as inherent.

    Consistent with :class:`KComproportionationEquil`, ln K_1 = F(E_1 - E_2)/(RT):

    .. math::

       \Delta_r H_1 = -R\,\frac{d\ln K_1}{d(1/T)} = -F(E_1 - E_2)
    """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H_1 (J mol^-1).

        Parameters
        ----------
        b : StateBlockData or ReactionBlockData
            State block (inherent reaction) or reaction block (rate reaction).
        rblock : pyomo Block
            Reaction parameter block with ``k_eq_E1`` and ``k_eq_E2``.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of reaction, J mol^-1.
        """
        return -Constants.faraday_constant * (rblock.k_eq_E1 - rblock.k_eq_E2)


# -----------------------------------------------------------------------------
INHERENT = {
    "R4": ({"QH": -1, "Q_-": 1, "H_+": 1}, KaVantHoff, DhRxnVantHoff),
    "R5": ({"QH2": -1, "QH_-": 1, "H_+": 1}, KaVantHoff, DhRxnVantHoff),
    "R6": ({"QH_-": -1, "Q_2-": 1, "H_+": 1}, KaVantHoff, DhRxnVantHoff),
    "R9": ({"HCO3_-": -1, "CO3_2-": 1, "H_+": 1}, KaClarkeGlew, DhRxnClarkeGlew),
    "R10": ({"H2O": -1, "H_+": 1, "OH_-": 1}, KwBanduraLvov, DhRxnBanduraLvov),
}
"""dict: inherent reaction name to (stoichiometry, equilibrium-constant class, heat-of-reaction
class) (§2)."""

FAST_REACTIONS = {
    "R1": ({"Q": -1, "Q_2-": -1, "Q_-": 2}, KComproportionationEquil, DhRxnComproportionation),
    "R13": ({"Q_-": -1, "CO2": -1, "Q(CO2)_-": 1}, KBindingVantHoff, DhRxnVantHoff),
    "R14": ({"Q(CO2)_-": -1, "CO2": -1, "Q(CO2)2_-": 1}, KBindingVantHoff, DhRxnVantHoff),
}
"""dict: kinetic reactions (§2) that may be treated as inherent equilibria instead, name to
(stoichiometry, equilibrium-constant class, heat-of-reaction class); see the ``equilibrium``
argument of :func:`liquid_config`."""

DEFAULT_REACTION_PARAMETERS = Path(__file__).parent / "data" / "liquid_reaction_parameters.csv"
"""Path: reaction parameter CSV with E1, E2, K13, K14, dH13 and dH14."""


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


def liquid_config(
    path: str | PathLike | None = None,
    sit_path: str | PathLike | None = None,
    equilibrium: tuple[str, ...] = (),
    reaction_path: str | PathLike | None = None,
) -> dict[str, Any]:
    """Build the ``GenericParameterBlock`` configuration from the parameter CSVs.

    With SIT = 0 in the SIT CSV, the equation of state is :class:`DiluteAqueous` and the
    inherent equilibria are ``log_power_law_equil`` on molar concentrations; with SIT = 1,
    :class:`DiluteAqueousSIT` and :class:`LogPowerLawActivityEquil` (§3.1).

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.
    sit_path : str or os.PathLike, optional
        SIT parameter CSV; defaults to :data:`DEFAULT_SIT_PARAMETERS`.
    equilibrium : tuple of str, optional
        Reactions of :data:`FAST_REACTIONS` to add as inherent equilibria. Pass the same
        tuple to :func:`~echem_cc.properties.liquid_reactions.liquid_reaction_config`, which
        then leaves them out of the rate reactions.
    reaction_path : str or os.PathLike, optional
        Reaction parameter CSV with E1, E2, K13, K14, dH13 and dH14; defaults to
        :data:`DEFAULT_REACTION_PARAMETERS`.

    Returns
    -------
    dict
        Configuration for ``GenericParameterBlock(**liquid_config())``.

    Raises
    ------
    KeyError
        If a required parameter is missing from the CSV.
    ValueError
        If z_X is not negative, or if a reaction in ``equilibrium`` is not in
        :data:`FAST_REACTIONS`.
    """
    unknown = set(equilibrium) - set(FAST_REACTIONS)
    if unknown:
        raise ValueError(f"not in FAST_REACTIONS: {sorted(unknown)}")
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    sit = read_parameters(DEFAULT_SIT_PARAMETERS if sit_path is None else sit_path)
    sit_on = sit["SIT"][0] != 0
    z = charges(par)
    if z["X"] >= 0:
        raise ValueError("z_X must be negative")

    components = {}
    for j, (key, _, _) in SPECIES.items():
        data = {"mw": par[f"mw_{key}"], "diffus_D25": par[f"D25_{key}"]}
        comp = {
            "parameter_data": data,
            "diffus_phase_comp": {"Liq": DiffusStokesEinstein},
            "cp_mol_liq_comp": CpMolWaterLike,
            "enth_mol_liq_comp": EnthMolWaterLike,
        }
        if j == SOLVENT:
            comp["type"] = Solvent
            comp["dens_mol_liq_comp"] = DensMolWater
            comp["pressure_sat_comp"] = NIST
            data["dens_kell"] = {f"a{n}": par[f"rho_a{n}"] for n in range(6)}
            data["dens_kell"]["b"] = par["rho_b"]
            data["cp_mass_coeff"] = {f"c{n}": par[f"cp{n}_w"] for n in range(_N_CP)}
            comp["cp_mol_ig_comp"] = CpMolIG
            comp["enth_mol_ig_comp"] = EnthMolIGWater
            data["cp_mol_ig_comp_coeff"] = {i: par[f"cpig{i}_w"] for i in ("1", "2", "3")}
            data["dh_vap_ref"] = par["dHvap_w"]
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
        "R4": {"k_eq_pKa": par["pKa4"], "k_eq_dH": par["dH_pKa4"]},
        "R5": {"k_eq_pKa": par["pKa5"], "k_eq_dH": par["dH_pKa5"]},
        "R6": {"k_eq_pKa": par["pKa6"], "k_eq_dH": par["dH_pKa6"]},
        "R9": {
            "k_eq_pK_ref": par["pK_pKa9"],
            "k_eq_dH": par["dH_pKa9"],
            "k_eq_dCp": par["dCp_pKa9"],
        },
        "R10": {"k_eq_coeff": {name: par[f"{name}_Kw"] for name, _ in KwBanduraLvov._COEFFS}},
    }
    if equilibrium:
        rpar = read_parameters(
            DEFAULT_REACTION_PARAMETERS if reaction_path is None else reaction_path
        )
        reaction_data.update(
            R1={"k_eq_E1": rpar["E1"], "k_eq_E2": rpar["E2"]},
            R13={"k_eq_ref": rpar["K13"], "k_eq_dH": rpar["dH13"]},
            R14={"k_eq_ref": rpar["K14"], "k_eq_dH": rpar["dH14"]},
        )
    inherent = {
        r: {
            "stoichiometry": {("Liq", j): nu for j, nu in stoich.items()},
            "equilibrium_constant": k_eq,
            "heat_of_reaction": dh,
            "equilibrium_form": LogPowerLawActivityEquil if sit_on else log_power_law_equil,
            "concentration_form": ConcentrationForm.molarity,
            "parameter_data": reaction_data[r],
        }
        for r, (stoich, k_eq, dh) in {
            **INHERENT,
            **{r: FAST_REACTIONS[r] for r in equilibrium},
        }.items()
    }

    phase_data = {
        "visc_d_A": par["A_mu"],
        "visc_d_B": par["B_mu"],
        "visc_d_C": par["C_mu"],
        "surf_tens_coeff": {f"s{n}": par[f"s{n}"] for n in range(3)},
    }
    if sit_on:
        phase_data.update(
            sit_C_DH=sit["C_DH"],
            sit_eps_r={i: sit[f"{i}_eps"] for i in ("a", "b", "c")},
            sit_B=sit["B_SIT"],
            sit_I_max=sit["I_MAX_SIT"],
            sit_eps_Na={j: sit[f"eps_Na_{SPECIES[j][0]}"] for j in SPECIES if z[j] < 0},
        )

    return {
        "components": components,
        "phases": {
            "Liq": {
                "type": AqueousPhase,
                "equation_of_state": DiluteAqueousSIT if sit_on else DiluteAqueous,
                "visc_d_phase": ViscosityVogel,
                "surf_tens_phase": SurfTensQuadratic,
                "parameter_data": phase_data,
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
