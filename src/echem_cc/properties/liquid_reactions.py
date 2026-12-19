r"""Kinetic reactions of the aqueous quinone electrolyte (verdox_pilot reference §2, §3, §11, §12.1).

Built on the IDAES ``GenericReactionParameterBlock`` with rate reactions, for the liquid
property package :mod:`echem_cc.properties.liquid`. Parameter values are read from a CSV
(``data/liquid_reaction_parameters.csv`` by default) by :func:`liquid_reaction_config`.
Every rate constant and equilibrium constant is an expression in the state-block
temperature T.

Rate reactions
--------------
R1--R3 (comproportionation), R7 (CO2 hydration), R8 (CO2 + OH-) and R11--R14
(nucleophilic capture). The fast acid--base reactions R4--R6, R9 and R10 are inherent
equilibria of the liquid package, and the hydroxide routes R15--R17 depend on them (§11.3,
§11.4). Each rate is mass action, per liquid volume (mol m^-3 s^-1), with the reverse rate
set by the equilibrium constant so that the rate is zero at equilibrium (§3):

.. math::

   r_j = k_{j,f}\Big(\prod_{i\in R_j}c_i^{\nu_{ij}}
   - \frac{1}{K_j}\prod_{i\in P_j}c_i^{\nu_{ij}}\Big)

With SIT = 0 in the liquid package, activity is ideal (all γ_i = 1), so K_j = K_{j,0} and
k'_{j,f} = k_{j,f}. With SIT = 1, the rates are on activities a_i = γ_i c_i, with the
transition-state activity coefficient γ_TS,j (§3.1.1); see :class:`ReversibleMassAction`.
The switch is that of the liquid package; the reaction package has none of its own.

Heats of reaction
-----------------
Each reaction has ``dh_rxn`` consistent with its K_j(T), on the molality basis
(Δ_r H = -R d ln K°/d(1/T), without the concentration-scale factor C_H2O):
Clarke and Glew for R7, Δ_r H_8 = Δ_r H_7 - Δ_r H_10, Δ_r H_1 = -F(E_1 - E_2) plus the
acid terms for R2 and R3, and van 't Hoff (Δ_r H in the CSV) for R11--R14.

Thermodynamic closures
----------------------
Ka5, Ka6 and the quotient constant of R10, K10 / C_H2O, are the ``log_k_eq`` of the liquid
state block; they are not defined again here (§11.1, §11.2):

.. math::

   K_2 = K_1K_{a,6}, \quad K_3 = K_1K_{a,5}K_{a,6}, \quad
   K_7 = \frac{K_{a,7}}{C_{\mathrm{H_2O}}}, \quad
   K_8 = \frac{K_7}{K_{10}/C_{\mathrm{H_2O}}} = \frac{K_{a,7}}{K_{10}}
"""

from os import PathLike
from pathlib import Path
from typing import Any

from idaes.core.util.constants import Constants
from idaes.core.util.math import smooth_max, smooth_min
from idaes.core.util.misc import set_param_from_config
from idaes.models.properties.modular_properties.base.generic_reaction import (
    ConcentrationForm,
)
from idaes.models.properties.modular_properties.base.utility import (
    get_concentration_term,
)
from pyomo.environ import Var, exp, log
from pyomo.environ import units as pyunits

from echem_cc.properties.liquid import (
    _LN_M3_PER_L,
    BASE_UNITS,
    FAST_REACTIONS,
    SOLVENT,
    DensMolWater,
    DhRxnClarkeGlew,
    DhRxnVantHoff,
    KaClarkeGlew,
    ln_k_vant_hoff,
    pk_clarke_glew,
    sit_enabled,
)
from echem_cc.properties.parameters import read_parameters
from echem_cc.properties.sit import LN10

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "liquid_reaction_parameters.csv"
"""Path: default liquid reaction parameter CSV."""

CAP_EPS = 1e-4
"""float: smoothing width of the k_D cap in ln k (dimensionless); the capped constant is
within a relative CAP_EPS / 2 of min(k'_f, max(k_f, k_D))."""


def _units(rblock: Any) -> Any:
    """Derived units of the reaction parameter block."""
    return rblock.parent_block().get_metadata().derived_units


def _reactant_order(config: Any) -> int:
    """Sum of the reactant stoichiometric coefficients (overall forward order)."""
    return sum(-nu for nu in config.stoichiometry.values() if nu < 0)


def _charge(state: Any, j: str) -> int:
    """Charge of component j of the liquid package (0 for a neutral species)."""
    return getattr(state.params.get_component(j).config, "charge", None) or 0


def _delta_nu(b: Any, r_idx: str) -> int:
    """Sum of the stoichiometric coefficients of a reaction (products minus reactants)."""
    return sum(nu for (r, _, _), nu in b.params.rate_reaction_stoichiometry.items() if r == r_idx)


def _conc_h2o(b: Any, T: Any) -> Any:
    """Neat-water concentration C_H2O(T) (mol m^-3) from the liquid state block (§12.1)."""
    state = b.state_ref
    return DensMolWater.return_expression(state, state.params.get_component(SOLVENT), T)


def _stoich(b: Any, r_idx: str) -> list[tuple[str, str, int]]:
    """Nonzero (phase, component, coefficient) of a rate reaction."""
    return [
        (p, j, nu)
        for (r, p, j), nu in b.params.rate_reaction_stoichiometry.items()
        if r == r_idx and nu != 0
    ]


def _sit_sums(b: Any, r_idx: str) -> tuple[Any, Any]:
    """Sums of ν_ij ln γ_i over the reactants and over the products of a reaction (SIT = 1)."""
    lg = b.state_ref.log_gamma_sit
    stoich = _stoich(b, r_idx)
    s_r = sum(-nu * lg[p, j] for p, j, nu in stoich if nu < 0)
    s_p = sum(nu * lg[p, j] for p, j, nu in stoich if nu > 0)
    return s_r, s_p


def effective_rate_constant(b: Any, r_idx: str) -> Any:
    r"""Return the effective forward rate constant k'_j,f of a rate reaction (§3.1.1).

    With SIT = 0, k'_j,f = k_j,f. With SIT = 1:

    .. math::

       \ln k'_{j,f} = \ln k_{j,f} + \sum_{i\in R_j}\nu_{ij}\ln\gamma_i
       - \ln\gamma_{\ddagger,j}, \qquad
       \log_{10}\gamma_{\ddagger,j} = -z_{\ddagger,j}^2 D

    capped smoothly at the diffusion limit if the reaction has ``k_D``; see
    :class:`ReversibleMassAction`.

    Parameters
    ----------
    b : ReactionBlockData
        Reaction block of the liquid reaction package.
    r_idx : str
        Rate reaction name.

    Returns
    -------
    pyomo expression
        Effective forward rate constant, (m^3 mol^-1)^(n-1) s^-1 for forward order n.
    """
    k_f = b.k_rxn[r_idx]
    state = b.state_ref
    if not sit_enabled(state.params):
        return k_f
    rblock = getattr(b.params, "reaction_" + r_idx)
    s_r, _ = _sit_sums(b, r_idx)
    z_ts = sum(-nu * _charge(state, j) for _, j, nu in _stoich(b, r_idx) if nu < 0)
    ln_g_ts = -LN10 * z_ts**2 * state.sit_dh
    u_k = pyunits.get_units(k_f)
    ln_kf = log(k_f / u_k)
    ln_k = ln_kf + s_r - ln_g_ts
    if hasattr(rblock, "k_D"):
        ln_cap = smooth_max(ln_kf, log(rblock.k_D / u_k), CAP_EPS)
        ln_k = smooth_min(ln_k, ln_cap, CAP_EPS)
    return exp(ln_k) * u_k


# -----------------------------------------------------------------------------
# Rate constants
class RateConstant:
    r"""Temperature-independent forward rate constant (§11.1, §11.2, §12.1); R1--R3, R11--R14.

    .. math::

       k_{j,f} = \mathrm{constant}
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create k_f on the reaction block, in (m^3 mol^-1)^(n-1) s^-1 for forward order n.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        u = _units(rblock)
        order = _reactant_order(config)
        rblock.k_f = Var(units=u.DENSITY_MOLE ** (1 - order) / u.TIME, doc="Forward rate constant")
        set_param_from_config(rblock, param="k_f", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return k_f.

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo Var
            Forward rate constant, (m^3 mol^-1)^(n-1) s^-1.
        """
        return rblock.k_f


class ArrheniusRef:
    r"""Forward rate constant, Arrhenius about T_ref (§12.1, Wang et al. 2010); R8.

    .. math::

       k(T) = k_\mathrm{ref}\exp\!\left[-\frac{E_a}{R}\left(\frac{1}{T}
       - \frac{1}{T_\mathrm{ref}}\right)\right]

    T_ref is the ``temperature_ref`` of the liquid property package.
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create k_ref ((m^3 mol^-1)^(n-1) s^-1) and E_a (J mol^-1) on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        u = _units(rblock)
        order = _reactant_order(config)
        rblock.k_ref = Var(units=u.DENSITY_MOLE ** (1 - order) / u.TIME, doc="k at T_ref")
        set_param_from_config(rblock, param="k_ref", config=config)
        rblock.energy_activation = Var(units=u.ENERGY_MOLE, doc="Activation energy")
        set_param_from_config(rblock, param="energy_activation", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return k(T).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Forward rate constant, (m^3 mol^-1)^(n-1) s^-1.
        """
        Tr = b.state_ref.params.temperature_ref
        R = Constants.gas_constant
        return rblock.k_ref * exp(-rblock.energy_activation / R * (1 / T - 1 / Tr))


class ArrheniusRefWater(ArrheniusRef):
    r"""CO2 hydration forward rate constant with explicit water (§11.1, §12.1); R7.

    The apparent pseudo-first-order constant k_7f^app follows :class:`ArrheniusRef` and is
    divided by the neat-water concentration:

    .. math::

       k_{7,f} = \frac{k_{7,f}^\mathrm{app}(T)}{C_{\mathrm{H_2O}}(T)}
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create k_ref (s^-1) and E_a (J mol^-1) of k_7f^app on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        u = _units(rblock)
        rblock.k_ref = Var(units=1 / u.TIME, doc="Apparent k at T_ref")
        set_param_from_config(rblock, param="k_ref", config=config)
        rblock.energy_activation = Var(units=u.ENERGY_MOLE, doc="Activation energy")
        set_param_from_config(rblock, param="energy_activation", config=config)

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return k_7f (m^3 mol^-1 s^-1).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Forward rate constant, m^3 mol^-1 s^-1.
        """
        return ArrheniusRef.return_expression(b, rblock, r_idx, T) / _conc_h2o(b, T)


# -----------------------------------------------------------------------------
# Rate forms
class ReversibleMassAction:
    r"""Reversible mass-action rate with the reverse rate set by K (§3, §3.1.1); base class.

    With SIT = 0 in the liquid package (all γ_i = 1):

    .. math::

       r_j = k_{j,f}\Big(\prod_{i\in R_j}c_i^{\nu_{ij}}
       - \frac{1}{K_{j,0}}\prod_{i\in P_j}c_i^{\nu_{ij}}\Big)

    With SIT = 1, on activities a_i = γ_i c_i, with γ_i the ``log_gamma_sit`` of the liquid
    state block (§3.1.1):

    .. math::

       r_j = \frac{k_{j,f}}{\gamma_{\ddagger,j}}\Big(\prod_{i\in R_j}a_i^{\nu_{ij}}
       - \frac{1}{K_{j,0}}\prod_{i\in P_j}a_i^{\nu_{ij}}\Big)
       = k'_{j,f}\Big(\prod_{i\in R_j}c_i^{\nu_{ij}}
       - \frac{1}{K_j}\prod_{i\in P_j}c_i^{\nu_{ij}}\Big)

    .. math::

       k'_{j,f} = \frac{k_{j,f}}{\gamma_{\ddagger,j}}\prod_{i\in R_j}\gamma_i^{\nu_{ij}},
       \qquad K_j = K_{j,0}\frac{\prod_{i\in R_j}\gamma_i^{\nu_{ij}}}
       {\prod_{i\in P_j}\gamma_i^{\nu_{ij}}}, \qquad
       \log_{10}\gamma_{\ddagger,j} = -z_{\ddagger,j}^2 D, \qquad
       z_{\ddagger,j} = \sum_{i\in R_j}\nu_{ij}z_i

    with D the Debye--Hückel term ``sit_dh``. If ``k_D`` is in ``parameter_data``, k'_j,f is
    capped at the diffusion limit, k'_j,f <= max(k_j,f, k_D), in both directions, so K_j is
    unchanged. The cap is smooth in ln k (width :data:`CAP_EPS`):

    .. math::

       \ln k'_{j,f,\mathrm{cap}} = \mathrm{smooth\_min}\big(\ln k'_{j,f},\
       \mathrm{smooth\_max}(\ln k_{j,f}, \ln k_D)\big)

    c_i are the true molar concentrations (mol m^-3). K_j,0 has units (mol m^-3)^Δν, where
    Δν is the sum of the stoichiometric coefficients. Subclasses give ln(K_j,0 / (mol m^-3)^Δν)
    in :meth:`log_k_eq`.
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create k_D ((m^3 mol^-1)^(n-1) s^-1) on the reaction block if given in ``parameter_data``.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        if "k_D" in config.parameter_data:
            u = _units(rblock)
            order = _reactant_order(config)
            rblock.k_D = Var(units=u.DENSITY_MOLE ** (1 - order) / u.TIME, doc="Diffusion limit")
            set_param_from_config(rblock, param="k_D", config=config)

    @staticmethod
    def log_k_eq(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return ln(K_j,0 / (mol m^-3)^Δν).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Dimensionless log equilibrium constant.

        Raises
        ------
        NotImplementedError
            Always; subclasses define K_j,0.
        """
        raise NotImplementedError

    @classmethod
    def k_eq(cls, b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return K_j,0 ((mol m^-3)^Δν).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Zero-ionic-strength equilibrium constant, (mol m^-3)^Δν.
        """
        u = _units(rblock)
        return exp(cls.log_k_eq(b, rblock, r_idx, T)) * u.DENSITY_MOLE ** _delta_nu(b, r_idx)

    @classmethod
    def return_expression(cls, b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return r_j (mol m^-3 s^-1).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Net reaction rate, mol m^-3 s^-1.
        """
        c = get_concentration_term(b, r_idx)
        fwd = 1
        bwd = 1
        for p, j, nu in _stoich(b, r_idx):
            term = c[p, j] if abs(nu) == 1 else c[p, j] ** abs(nu)
            if nu < 0:
                fwd = fwd * term
            else:
                bwd = bwd * term
        K0 = cls.k_eq(b, rblock, r_idx, T)
        if not sit_enabled(b.state_ref.params):
            return b.k_rxn[r_idx] * (fwd - bwd / K0)
        s_r, s_p = _sit_sums(b, r_idx)
        return effective_rate_constant(b, r_idx) * (fwd - bwd * exp(s_p - s_r) / K0)


class KVantHoff(ReversibleMassAction):
    r"""Equilibrium constant, van 't Hoff with constant Δ_r H (§11.1, §12.1); R11--R14.

    .. math::

       K_j(T) = K_{j,\mathrm{ref}}\exp\left[-\frac{\Delta_r H_j}{R}
       \left(\frac{1}{T} - \frac{1}{T_\mathrm{ref}}\right)\right]

    With Δ_r H = 0, K_j is independent of T. The heat of reaction is
    :class:`~echem_cc.properties.liquid.DhRxnVantHoff`.
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create K_j,ref ((mol m^-3)^Δν), Δ_r H (J mol^-1) and k_D on the reaction block.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        ReversibleMassAction.build_parameters(rblock, config)
        u = _units(rblock)
        dnu = sum(config.stoichiometry.values())
        rblock.k_eq_ref = Var(units=u.DENSITY_MOLE**dnu, doc="Equilibrium constant at T_ref")
        set_param_from_config(rblock, param="k_eq_ref", config=config)
        rblock.k_eq_dH = Var(units=u.ENERGY_MOLE, doc="Reaction enthalpy")
        set_param_from_config(rblock, param="k_eq_dH", config=config)

    @staticmethod
    def log_k_eq(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return ln(K_j(T) / (mol m^-3)^Δν).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Dimensionless log equilibrium constant.
        """
        u = _units(rblock)
        Tr = b.state_ref.params.temperature_ref
        return ln_k_vant_hoff(rblock, T, Tr, u.DENSITY_MOLE ** _delta_nu(b, r_idx))


class KComproportionation(ReversibleMassAction):
    r"""Comproportionation equilibrium constants from the redox potentials (§11.2); R1--R3.

    .. math::

       K_1 = \exp\!\Big[\frac{F(E_1-E_2)}{RT}\Big], \qquad
       K_2 = K_1K_{a,6}, \qquad K_3 = K_1K_{a,5}K_{a,6}

    E_1 and E_2 are parameters of the reaction that has ``k_eq_E1`` and ``k_eq_E2`` in its
    ``parameter_data`` (R1); R2 and R3 name it as ``k_eq_redox``. If R1 is an inherent
    reaction of the liquid package, ln K_1 is its ``log_k_eq``. The acid dissociation
    constants are the ``log_k_eq`` of the liquid inherent reactions listed in
    ``k_eq_acids``.
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create E_1 and E_2 (V) if given in ``parameter_data``, and k_D (:class:`ReversibleMassAction`).

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        ReversibleMassAction.build_parameters(rblock, config)
        if "k_eq_E1" in config.parameter_data:
            for e in ("E1", "E2"):
                rblock.add_component(f"k_eq_{e}", Var(units=pyunits.V, doc=f"Potential {e}"))
                set_param_from_config(rblock, param=f"k_eq_{e}", config=config)

    @staticmethod
    def log_k_eq(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return ln(K_j / (mol m^-3)^Δν).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Dimensionless log equilibrium constant.
        """
        data = b.params.config.rate_reactions[r_idx].parameter_data
        name = data.get("k_eq_redox", r_idx)
        if name in b.params.rate_reaction_idx:
            redox = getattr(b.params, "reaction_" + name)
            F = Constants.faraday_constant
            R = Constants.gas_constant
            ln_k1 = F * (redox.k_eq_E1 - redox.k_eq_E2) / (R * T)
        else:
            # R1 is an inherent reaction of the liquid package (FAST_REACTIONS)
            ln_k1 = b.state_ref.log_k_eq[name]
        return ln_k1 + sum(b.state_ref.log_k_eq[a] for a in data.get("k_eq_acids", ()))


class KHydration(ReversibleMassAction):
    r"""CO2 hydration equilibrium constant with explicit water (§3, §11.1, §12.1); R7.

    pKa7 follows Clarke and Glew (:func:`~echem_cc.properties.liquid.pk_clarke_glew`):

    .. math::

       K_7 = \frac{K_{a,7}}{C_{\mathrm{H_2O}}}, \qquad
       K_{a,7} = 10^{-\mathrm{p}K_{a,7}(T)} \times 10^3\ \mathrm{mol\ m^{-3}}
    """

    @staticmethod
    def build_parameters(rblock: Any, config: Any) -> None:
        """Create pK_ref, Δ_r H and Δ_r C_p of pKa7 (:class:`KaClarkeGlew`) and k_D.

        Parameters
        ----------
        rblock : pyomo Block
            Rate reaction parameter block.
        config : ConfigBlock
            Reaction configuration.
        """
        ReversibleMassAction.build_parameters(rblock, config)
        KaClarkeGlew.build_parameters(rblock, config)

    @staticmethod
    def log_k_eq(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return ln K_7 (dimensionless).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block of R7.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Dimensionless log equilibrium constant.
        """
        u = _units(rblock)
        pK = pk_clarke_glew(rblock, T, b.state_ref.params.temperature_ref)
        ln_ka7 = -pK * log(10) + _LN_M3_PER_L
        return ln_ka7 - log(_conc_h2o(b, T) / u.DENSITY_MOLE)


class KHydroxide(ReversibleMassAction):
    r"""CO2 + OH- equilibrium constant by detailed balance, R8 = R7 - R10 (§11.1).

    .. math::

       K_8 = \frac{K_7}{K_{10}/C_{\mathrm{H_2O}}} = \frac{K_{a,7}}{K_{10}}

    K_7 is :class:`KHydration` of the reaction named ``k_eq_hydration`` (R7) and
    K_10 / C_H2O is the ``log_k_eq`` of the liquid inherent reaction R10.
    """

    @staticmethod
    def log_k_eq(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return ln(K_8 / m^3 mol^-1).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Dimensionless log equilibrium constant.
        """
        data = b.params.config.rate_reactions[r_idx].parameter_data
        r7 = data["k_eq_hydration"]
        ln_k7 = KHydration.log_k_eq(b, getattr(b.params, "reaction_" + r7), r7, T)
        return ln_k7 - b.state_ref.log_k_eq["R10"]


# -----------------------------------------------------------------------------
# Heats of reaction (molality basis, consistent with K_j(T))
class DhRxnComproportionationRate(DhRxnVantHoff):
    r"""Heat of reaction of R1--R3, consistent with :class:`KComproportionation`.

    .. math::

       \Delta_r H_1 = -F(E_1 - E_2), \qquad \Delta_r H_2 = \Delta_r H_1 + \Delta_r H_6,
       \qquad \Delta_r H_3 = \Delta_r H_1 + \Delta_r H_5 + \Delta_r H_6

    If R1 is an inherent reaction of the liquid package, Δ_r H_1 is its ``dh_rxn``; the
    acid terms are the ``dh_rxn`` of the inherent reactions in ``k_eq_acids``.
    """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H_j (J mol^-1).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of reaction, J mol^-1.
        """
        data = b.params.config.rate_reactions[r_idx].parameter_data
        name = data.get("k_eq_redox", r_idx)
        if name in b.params.rate_reaction_idx:
            redox = getattr(b.params, "reaction_" + name)
            dh1 = -Constants.faraday_constant * (redox.k_eq_E1 - redox.k_eq_E2)
        else:
            dh1 = b.state_ref.dh_rxn[name]
        return dh1 + sum(b.state_ref.dh_rxn[a] for a in data.get("k_eq_acids", ()))


class DhRxnHydroxide(DhRxnVantHoff):
    r"""Heat of reaction of R8 = R7 - R10, consistent with :class:`KHydroxide`.

    .. math::

       \Delta_r H_8 = \Delta_r H_7 - \Delta_r H_{10}

    Δ_r H_7 is :class:`~echem_cc.properties.liquid.DhRxnClarkeGlew` of the reaction named
    ``k_eq_hydration`` (R7) and Δ_r H_10 the ``dh_rxn`` of the liquid inherent reaction R10.
    """

    @staticmethod
    def return_expression(b: Any, rblock: Any, r_idx: str, T: Any) -> Any:
        """Return Δ_r H_8 (J mol^-1).

        Parameters
        ----------
        b : ReactionBlockData
            Reaction block.
        rblock : pyomo Block
            Rate reaction parameter block.
        r_idx : str
            Reaction name.
        T : pyomo Var
            Temperature, K.

        Returns
        -------
        pyomo expression
            Heat of reaction, J mol^-1.
        """
        r7 = b.params.config.rate_reactions[r_idx].parameter_data["k_eq_hydration"]
        r7block = getattr(b.params, "reaction_" + r7)
        dh7 = DhRxnClarkeGlew.return_expression(b, r7block, r7, T)
        return dh7 - b.state_ref.dh_rxn["R10"]


# -----------------------------------------------------------------------------
RATE_REACTIONS = {
    "R1": FAST_REACTIONS["R1"][0],
    "R2": {"Q": -1, "QH_-": -1, "Q_-": 2, "H_+": 1},
    "R3": {"Q": -1, "QH2": -1, "Q_-": 2, "H_+": 2},
    "R7": {"CO2": -1, "H2O": -1, "H_+": 1, "HCO3_-": 1},
    "R8": {"CO2": -1, "OH_-": -1, "HCO3_-": 1},
    "R11": {"Q_2-": -1, "CO2": -1, "Q(CO2)_2-": 1},
    "R12": {"Q(CO2)_2-": -1, "CO2": -1, "Q(CO2)2_2-": 1},
    "R13": FAST_REACTIONS["R13"][0],
    "R14": FAST_REACTIONS["R14"][0],
}
"""dict: rate reaction name to stoichiometry (§2)."""


def liquid_reaction_config(
    path: str | PathLike | None = None, equilibrium: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Build the ``GenericReactionParameterBlock`` configuration from a parameter CSV.

    Use as ``GenericReactionParameterBlock(property_package=liq, **liquid_reaction_config())``
    with ``liq`` built from :func:`~echem_cc.properties.liquid.liquid_config`.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.
    equilibrium : tuple of str, optional
        Reactions of :data:`~echem_cc.properties.liquid.FAST_REACTIONS` that are inherent
        equilibria of the liquid package (the same tuple as its ``equilibrium``); they are
        left out of the rate reactions.

    Returns
    -------
    dict
        Configuration with ``base_units`` and ``rate_reactions``.

    Raises
    ------
    KeyError
        If a required parameter is missing from the CSV.
    ValueError
        If a reaction in ``equilibrium`` is not in
        :data:`~echem_cc.properties.liquid.FAST_REACTIONS`.
    """
    unknown = set(equilibrium) - set(FAST_REACTIONS)
    if unknown:
        raise ValueError(f"not in FAST_REACTIONS: {sorted(unknown)}")
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)
    methods = {
        "R1": (
            RateConstant,
            KComproportionation,
            DhRxnComproportionationRate,
            {"k_eq_E1": par["E1"], "k_eq_E2": par["E2"]},
        ),
        "R2": (
            RateConstant,
            KComproportionation,
            DhRxnComproportionationRate,
            {"k_eq_redox": "R1", "k_eq_acids": ("R6",)},
        ),
        "R3": (
            RateConstant,
            KComproportionation,
            DhRxnComproportionationRate,
            {"k_eq_redox": "R1", "k_eq_acids": ("R5", "R6")},
        ),
        "R7": (
            ArrheniusRefWater,
            KHydration,
            DhRxnClarkeGlew,
            {
                "k_ref": par["kref_k7f_app"],
                "energy_activation": par["Ea_k7f_app"],
                "k_eq_pK_ref": par["pK_pKa7"],
                "k_eq_dH": par["dH_pKa7"],
                "k_eq_dCp": par["dCp_pKa7"],
            },
        ),
        "R8": (
            ArrheniusRef,
            KHydroxide,
            DhRxnHydroxide,
            {
                "k_ref": par["kref_k8f"],
                "energy_activation": par["Ea_k8f"],
                "k_eq_hydration": "R7",
            },
        ),
    }
    for r in ("R1", "R2", "R3"):
        methods[r][3]["k_f"] = par[f"k{r[1:]}f"]
    for r in ("R11", "R12", "R13", "R14"):
        n = r[1:]
        data = {"k_f": par[f"k{n}f"], "k_eq_ref": par[f"K{n}"], "k_eq_dH": par[f"dH{n}"]}
        methods[r] = (RateConstant, KVantHoff, DhRxnVantHoff, data)

    for r in methods:
        methods[r][3]["k_D"] = par["k_D"]

    rate_reactions = {
        r: {
            "stoichiometry": {("Liq", j): nu for j, nu in RATE_REACTIONS[r].items()},
            "rate_constant": methods[r][0],
            "rate_form": methods[r][1],
            "heat_of_reaction": methods[r][2],
            "concentration_form": ConcentrationForm.molarity,
            "parameter_data": methods[r][3],
        }
        for r in RATE_REACTIONS
        if r not in equilibrium
    }
    return {"base_units": BASE_UNITS, "rate_reactions": rate_reactions}
