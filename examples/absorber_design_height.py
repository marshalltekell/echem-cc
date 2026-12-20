"""Packed height of an adiabatic PackedAbsorber for a specified CO2 capture.

The column is initialized as a simulation (packed height fixed, capture computed). The packed
height is then unfixed and the capture fixed in its place, so the degrees of freedom stay at 0
and the solve returns the height that reaches each target capture.

Run with ``uv run python examples/absorber_design_height.py``.
"""

import idaes.logger as idaeslog
from idaes.core import FlowsheetBlock
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties import (
    GenericParameterBlock,
    GenericReactionParameterBlock,
)
from pyomo.environ import ConcreteModel, Constraint, Param, check_optimal_termination, value

from echem_cc.properties.liquid import SOLVENT, DensMolWater, liquid_config
from echem_cc.properties.liquid_reactions import liquid_reaction_config
from echem_cc.properties.vapor import vapor_config
from echem_cc.unit_models.packed_absorber import WARM_IPOPT_OPTIONS, PackedAbsorber

NFE = 20
"""int: finite elements in the length domain."""
T = 298.15
"""float: liquid feed temperature, K."""
T_GAS = 303.15
"""float: gas feed temperature, K."""
P = 1.05e5
"""float: column pressure, Pa."""
L_DOT = 5e-6
"""float: liquid volumetric feed, m^3 s^-1."""
GAS_IN = 0.027
"""float: gas molar feed, mol s^-1."""
Y_IN = {"CO2": 0.01, "O2": 0.21, "H2O": 1e-12}
"""dict: gas feed mole fractions; N2 the balance."""
C_IN = {"Q": 108.0, "Q_-": 283.0, "Q_2-": 106.0, "QH_-": 2.85, "OH_-": 12.9}
"""dict: reduced-solvent feed, mol m^-3; other species at C_FLOOR, Na+ from electroneutrality."""
C_FLOOR = 1e-9
"""float: concentration of species absent from the feed, mol m^-3."""
TARGETS = (0.5, 0.7, 0.8, 0.9, 0.95)
"""tuple of float: specified CO2 capture fractions, solved in order from the previous one."""


def build() -> ConcreteModel:
    """Build the flowsheet with the column and its fixed inlets.

    Returns
    -------
    pyomo.environ.ConcreteModel
        Model with the absorber at ``m.fs.abs``, 0 degrees of freedom.
    """
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config(equilibrium=("R1",)))
    m.fs.vap = GenericParameterBlock(**vapor_config())
    m.fs.rxn = GenericReactionParameterBlock(
        property_package=m.fs.liq, **liquid_reaction_config(equilibrium=("R1",))
    )
    m.fs.abs = PackedAbsorber(
        finite_elements=NFE,
        energy_balance="adiabatic",
        vapor_phase={"property_package": m.fs.vap},
        liquid_phase={"property_package": m.fs.liq, "reaction_package": m.fs.rxn},
    )
    u = m.fs.abs
    u.temperature.fix(T)
    u.pressure.fix(P)

    vin = u.vapor_inlet
    vin.flow_mol[0].fix(GAS_IN)
    vin.temperature[0].fix(T_GAS)
    vin.pressure[0].fix(P)
    for j, y in Y_IN.items():
        vin.mole_frac_comp[0, j].fix(y)
    vin.mole_frac_comp[0, "N2"].fix(1 - sum(Y_IN.values()))

    sb = u.liquid_phase.properties[0, u.liquid_phase.length_domain.last()]
    c = {j: C_FLOOR for j in m.fs.liq.component_list}
    c.update(C_IN)
    c[SOLVENT] = value(DensMolWater.return_expression(sb, sb.params.H2O, T))
    z = {j: getattr(m.fs.liq.get_component(j).config, "charge", None) or 0 for j in c}
    c["Na_+"] = -sum(z[j] * cj for j, cj in c.items() if j != "Na_+")
    lin = u.liquid_inlet
    for j, cj in c.items():
        lin.flow_mol_comp[0, j].fix(cj * L_DOT)
    lin.temperature[0].fix(T)
    lin.pressure[0].fix(P)
    return m


def report(m: ConcreteModel) -> str:
    """Return one table row: capture, packed height and outlet temperatures."""
    u = m.fs.abs
    t_g = value(u.vapor_outlet.temperature[0])
    t_l = value(u.liquid_outlet.temperature[0])
    return f"{value(u.co2_capture[0]):9.4f} {value(u.length_column):9.4f} {t_g:9.2f} {t_l:9.2f}"


def main() -> None:
    """Simulate at the CSV packed height, then solve for the height at each target capture."""
    m = build()
    u = m.fs.abs
    u.initialize(outlvl=idaeslog.WARNING)
    print("capture  H_col / m  T_G,out / K  T_L,out / K")
    print(report(m), " (simulation, H fixed)")

    # Design: swap the fixed packed height for a fixed capture
    m.fs.capture_target = Param(initialize=TARGETS[0], mutable=True)
    m.fs.capture_spec = Constraint(expr=u.co2_capture[0] == m.fs.capture_target)
    u.length_column.unfix()
    u.length_column.setlb(1e-3)
    assert degrees_of_freedom(m) == 0

    opt = get_solver("ipopt", WARM_IPOPT_OPTIONS)
    for target in TARGETS:
        m.fs.capture_target = target
        u.scale()
        res = opt.solve(m)
        if not check_optimal_termination(res):
            raise RuntimeError(f"capture {target}: {res.solver.termination_condition}")
        print(report(m), f" (design, capture fixed at {target})")


if __name__ == "__main__":
    main()
