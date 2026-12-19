r"""Ideal-gas vapor property package: N2, O2, CO2 and H2O.

Built on the IDAES modular property framework (``GenericParameterBlock``). Parameter values
are read from a CSV (``data/vapor_parameters.csv`` by default) by :func:`vapor_config`.

Properties
----------
- Molar density: ideal gas, rho_G = P/(R T).
- Dynamic viscosity of the gas (air), Sutherland form (verdox_pilot reference §12.1):

  .. math::

     \mu_g = \mu_{0,g}\left(\frac{T}{300\ \mathrm{K}}\right)^{3/2}
     \frac{300\ \mathrm{K} + S_g}{T + S_g}

- Thermal conductivity of the gas (air), Sutherland form fitted to CRC 97th ed. p. 6-252
  (Huber and Harvey; air at 100 kPa, 200-500 K), with lambda_0 the tabulated 300 K value:

  .. math::

     \lambda_G = \lambda_{0,G}\left(\frac{T}{300\ \mathrm{K}}\right)^{3/2}
     \frac{300\ \mathrm{K} + S_\lambda}{T + S_\lambda}

- Gas diffusivity of CO2 and O2, power law in T at 1 atm (§12.1), scaled inversely with
  pressure (§4):

  .. math::

     D_g = D_{20}\left(\frac{T}{293.15\ \mathrm{K}}\right)^m \frac{101325\ \mathrm{Pa}}{P}

- Ideal-gas heat capacity and enthalpy (Hilliard 1998, as in IDAES ``MEA_vapor``):

  .. math::

     c_p = R\left(c_1 + c_2 T + c_3 T^{-2}\right), \qquad
     h = R\left(c_1 (T - T_r) + \frac{c_2}{2}(T^2 - T_r^2) - c_3 (T^{-1} - T_r^{-1})\right)

No heats of formation; T_r = 298.15 K.
"""

from os import PathLike
from pathlib import Path
from typing import Any

from idaes.core import Component, VaporPhase
from idaes.core.base.components import ComponentData
from idaes.core.base.phases import PhaseData
from idaes.core.util.constants import Constants
from idaes.core.util.misc import set_param_from_config
from idaes.models.properties.modular_properties.base.generic_property import StateIndex
from idaes.models.properties.modular_properties.eos.ideal import Ideal
from idaes.models.properties.modular_properties.state_definitions import FTPx
from pyomo.environ import Var
from pyomo.environ import units as pyunits

from echem_cc.properties.parameters import read_parameters

DEFAULT_PARAMETERS = Path(__file__).parent / "data" / "vapor_parameters.csv"
"""Path: default vapor parameter CSV."""

COMPONENTS = ("N2", "O2", "CO2", "H2O")
"""tuple of str: vapor components."""

DIFFUSING = ("CO2", "O2")
"""tuple of str: components with a gas diffusivity."""


class ViscositySutherland:
    """Gas dynamic viscosity, Sutherland form (§12.1); phase property ``visc_d_phase``."""

    @staticmethod
    def build_parameters(pobj: PhaseData) -> None:
        """Create the Sutherland parameters on the phase.

        Parameters
        ----------
        pobj : idaes.core.base.phases.PhaseData
            Vapor phase object; gets ``visc_d_mu0`` (Pa s) and ``visc_d_S`` (K).
        """
        pobj.visc_d_mu0 = Var(units=pyunits.Pa * pyunits.s, doc="Viscosity at 300 K")
        set_param_from_config(pobj, param="visc_d_mu0")
        pobj.visc_d_S = Var(units=pyunits.K, doc="Sutherland constant")
        set_param_from_config(pobj, param="visc_d_S")

    @staticmethod
    def return_expression(b: Any, p: str) -> Any:
        """Return mu_g (Pa s).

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
        pobj = b.params.get_phase(p)
        T = b.temperature
        T0 = 300 * pyunits.K
        return pobj.visc_d_mu0 * (T / T0) ** 1.5 * (T0 + pobj.visc_d_S) / (T + pobj.visc_d_S)


class ThermCondSutherland:
    r"""Gas thermal conductivity, Sutherland form (CRC p. 6-252 fit); ``therm_cond_phase``.

    .. math::

       \lambda_G = \lambda_{0,G}\left(\frac{T}{300\ \mathrm{K}}\right)^{3/2}
       \frac{300\ \mathrm{K} + S_\lambda}{T + S_\lambda}
    """

    @staticmethod
    def build_parameters(pobj: PhaseData) -> None:
        """Create the Sutherland parameters on the phase.

        Parameters
        ----------
        pobj : idaes.core.base.phases.PhaseData
            Vapor phase object; gets ``therm_cond_lambda0`` (W m^-1 K^-1) and
            ``therm_cond_S`` (K).
        """
        pobj.therm_cond_lambda0 = Var(
            units=pyunits.W / pyunits.m / pyunits.K, doc="Thermal conductivity at 300 K"
        )
        set_param_from_config(pobj, param="therm_cond_lambda0")
        pobj.therm_cond_S = Var(units=pyunits.K, doc="Sutherland constant")
        set_param_from_config(pobj, param="therm_cond_S")

    @staticmethod
    def return_expression(b: Any, p: str) -> Any:
        """Return lambda_G (W m^-1 K^-1).

        Parameters
        ----------
        b : StateBlockData
            State block.
        p : str
            Phase name.

        Returns
        -------
        pyomo expression
            Thermal conductivity, W m^-1 K^-1.
        """
        pobj = b.params.get_phase(p)
        T = b.temperature
        T0 = 300 * pyunits.K
        return (
            pobj.therm_cond_lambda0
            * (T / T0) ** 1.5
            * (T0 + pobj.therm_cond_S)
            / (T + pobj.therm_cond_S)
        )


class DiffusPowerLaw:
    """Gas diffusivity, power law in T at 1 atm scaled by 1 atm/P (§4, §12.1)."""

    @staticmethod
    def build_parameters(cobj: ComponentData, phase: str) -> None:
        """Create the power-law parameters on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object; gets ``diffus_D20`` (m^2 s^-1) and ``diffus_m`` (dimensionless).
        phase : str
            Phase name (unused).
        """
        cobj.diffus_D20 = Var(units=pyunits.m**2 / pyunits.s, doc="D at 293.15 K and 1 atm")
        set_param_from_config(cobj, param="diffus_D20")
        cobj.diffus_m = Var(units=pyunits.dimensionless, doc="Temperature exponent")
        set_param_from_config(cobj, param="diffus_m")

    @staticmethod
    def return_expression(b: Any, p: str, j: str, T: Any) -> Any:
        """Return D_g (m^2 s^-1).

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
            Gas diffusivity at T and the state pressure, m^2 s^-1.
        """
        cobj = b.params.get_component(j)
        return (
            cobj.diffus_D20
            * (T / (293.15 * pyunits.K)) ** cobj.diffus_m
            * (101325 * pyunits.Pa)
            / b.pressure
        )


class CpMolIG:
    """Ideal-gas molar heat capacity, R (c_1 + c_2 T + c_3 T^-2); ``cp_mol_ig_comp``."""

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create c_1 (dimensionless), c_2 (K^-1) and c_3 (K^2) on the component.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        """
        if hasattr(cobj, "cp_mol_ig_comp_coeff_1"):
            return
        for i, u in (("1", pyunits.dimensionless), ("2", pyunits.K**-1), ("3", pyunits.K**2)):
            setattr(cobj, f"cp_mol_ig_comp_coeff_{i}", Var(units=u, doc=f"cp coefficient {i}"))
            set_param_from_config(cobj, param="cp_mol_ig_comp_coeff", index=i)

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return c_p (J mol^-1 K^-1).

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
            Ideal-gas molar heat capacity, J mol^-1 K^-1.
        """
        return (
            cobj.cp_mol_ig_comp_coeff_1
            + cobj.cp_mol_ig_comp_coeff_2 * T
            + cobj.cp_mol_ig_comp_coeff_3 * T**-2
        ) * Constants.gas_constant


class EnthMolIG:
    """Ideal-gas molar enthalpy, integral of :class:`CpMolIG` from T_r; ``enth_mol_ig_comp``."""

    @staticmethod
    def build_parameters(cobj: ComponentData) -> None:
        """Create the c_p coefficients if absent.

        Parameters
        ----------
        cobj : idaes.core.base.components.ComponentData
            Component object.
        """
        CpMolIG.build_parameters(cobj)

    @staticmethod
    def return_expression(b: Any, cobj: ComponentData, T: Any) -> Any:
        """Return h (J mol^-1) relative to T_r.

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
            Ideal-gas molar enthalpy, J mol^-1.
        """
        Tr = b.params.temperature_ref
        return (
            cobj.cp_mol_ig_comp_coeff_1 * (T - Tr)
            + 0.5 * cobj.cp_mol_ig_comp_coeff_2 * (T**2 - Tr**2)
            - cobj.cp_mol_ig_comp_coeff_3 * (T**-1 - Tr**-1)
        ) * Constants.gas_constant


def vapor_config(path: str | PathLike | None = None) -> dict[str, Any]:
    """Build the ``GenericParameterBlock`` configuration from a parameter CSV.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Parameter CSV; defaults to :data:`DEFAULT_PARAMETERS`.

    Returns
    -------
    dict
        Configuration for ``GenericParameterBlock(**vapor_config())``.

    Raises
    ------
    KeyError
        If a required parameter is missing from the CSV.
    """
    par = read_parameters(DEFAULT_PARAMETERS if path is None else path)

    components = {}
    for j in COMPONENTS:
        data = {
            "mw": par[f"mw_{j}"],
            "cp_mol_ig_comp_coeff": {i: par[f"cp{i}_{j}"] for i in ("1", "2", "3")},
        }
        comp = {
            "type": Component,
            "cp_mol_ig_comp": CpMolIG,
            "enth_mol_ig_comp": EnthMolIG,
            "parameter_data": data,
        }
        if j in DIFFUSING:
            comp["diffus_phase_comp"] = {"Vap": DiffusPowerLaw}
            data["diffus_D20"] = par[f"D20_{j}_g"]
            data["diffus_m"] = par[f"m_{j}_g"]
        components[j] = comp

    return {
        "components": components,
        "phases": {
            "Vap": {
                "type": VaporPhase,
                "equation_of_state": Ideal,
                "visc_d_phase": ViscositySutherland,
                "therm_cond_phase": ThermCondSutherland,
                "parameter_data": {
                    "visc_d_mu0": par["mu0_g"],
                    "visc_d_S": par["S_g"],
                    "therm_cond_lambda0": par["lambda0_g"],
                    "therm_cond_S": par["S_lambda_g"],
                },
            }
        },
        "base_units": {
            "time": pyunits.s,
            "length": pyunits.m,
            "mass": pyunits.kg,
            "amount": pyunits.mol,
            "temperature": pyunits.K,
        },
        "state_definition": FTPx,
        "state_bounds": {
            "flow_mol": (0, 1, 1e4, pyunits.mol / pyunits.s),
            "temperature": (273.15, 298.15, 373.15, pyunits.K),
            "pressure": (1e4, 101325, 1e6, pyunits.Pa),
        },
        "state_components": StateIndex.true,
        "pressure_ref": (101325, pyunits.Pa),
        "temperature_ref": (298.15, pyunits.K),
    }
