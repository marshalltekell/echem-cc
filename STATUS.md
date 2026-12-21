# echem-cc: status

Updated 2026-12-21 (flow-cell option A merged, option B set aside; adiabatic PackedAbsorber 2026-12-19).

## Components

- Property packages (`echem_cc.properties`): vapor (N2, O2, CO2, H2O; ideal gas, Sutherland viscosity and thermal
  conductivity); liquid (aqueous quinone electrolyte, true species, inherent fast equilibria, SIT optional,
  water-like c_p and h, heats of solution and vaporization); liquid reactions (rate reactions with heats of
  reaction consistent with K(T)).
- Mass and heat transfer (`echem_cc.mass_transfer`): Song (2018) packing correlations, CO2 enhancement factor,
  Billet-Schultes holdup, h a_e from k_y a_e (Chilton-Colburn).
- `PackedAbsorber` (`echem_cc.unit_models`): steady-state countercurrent column on the staggered IDAES
  `PackedColumn` grid; two-film CO2 and O2 transfer, water saturation, rate and inherent reactions; staged
  initialization and warm-start solve. 40 elements is the finest grid used.

## Energy balances (done, 2026-12-19)

- `energy_balance = "isothermal"` (default) or `"adiabatic"`. Adiabatic: gas and liquid enthalpy balances after
  Saimpert et al. (2013) Eqs. 18-19 (sensible heat of the transferred species in the liquid only) and Eq. 38;
  heats of solution, condensation, rate and inherent reactions at T_L. P uniform.
- Initialization ramps from the isothermal solution to adiabatic (`HEAT_CONTINUATION`).
- Tests: overall enthalpy balance, large-h limit, DOF and units.
- Pilot absorber: adiabatic capture within 0.25 % of isothermal for dry and saturated gas feeds at 298.15 and
  313.15 K (20 and 40 elements).

## Electrochemical flow cell (started 2026-12-20)

Port of the verdox_stack cell to an equation-oriented IDAES unit, co-current first. Plan, decisions and scratch
results in `.implementation/flow_cell/README.md`.

- Option A agreed:
  - No reactions in the fiber film (-9.9 % in I against the full film).
  - Felt by the exact semi-infinite first integral (+5e-6 against the felt BVP), as a quadrature over potential.
  - Film reactions (option B) to follow.
- Couples 1, 2, 16, 17, 19; single k_e and alpha; rho_lyte fixed effective; R_OHM renamed R_SEP; the unit takes
  the N_ST-stack flow and behaves as one cell.
- Stage 1 done: felt and electrode parameter CSVs and modules (`mass_transfer/felt.py`,
  `properties/electrode.py`), cell CSV, tests; identical to verdox_stack on the same inputs.
- Stage 2 done: `properties/feed.py` (initial composition and equilibrium of the OX_US and RED_US feeds,
  echem-cc water convention), tests; matches verdox_stack to 2e-13 at fixed volume, and differs by the
  water convention only (+0.72 % OX_US, +0.15 % RED_US on all species but H+ and CO2).
- Stage 3 done: `unit_models/flow_cell.py` (`FlowCell` scaffold, zero electrode transfer; cell CSV reader), tests;
  solves at 4, 20 and 40 elements; a CO2-perturbed feed matches an independent implicit-Euler march to 3e-11. Absent
  feed species (O2, X) are fed at 1e-6 mol m^-3, not 1e-12.
- Stage 4 done (scratch, `.implementation/flow_cell/stage4/`): option-A slice in Pyomo (smooth at zero current via
  j' and surface-concentration sensitivities); matches verdox_stack (fine settings) to <= 1e-7 in i and <= 4e-6 in
  every species source. Couple 17 needs only term-magnitude scaling. Agreed: tau grid clustered at the separator
  (beta 10), TAU_MAX 8, N_QUAD 100.
- Stage 5 done: option-A electrode at every node of both sides of `FlowCell` (`electrode=True`, the default),
  closure i = F b Σ r_i, I of one cell; staged initialization with a DV continuation (0.05 V steps, capped secant
  predictor). Against verdox_stack co-current (reactions=(), N 500/1000, same bulk kinetics): extrapolated I agrees to
  <= 2.5e-5 at DV 0.1, 0.3, 0.6 V; echem-cc length error -0.33 % in I at 40 elements (first order). Electron balance
  exact (<= 3e-15). 40 elements: 186k Vars, about 26 s per continuation step, 21 min in all.
- Stage 6 done: electrode tests in `tests/test_flow_cell.py` (quadrature, interval rule, film and zero-current
  functions; DOF and units; zero-current limit; electron and quinone balances, closure, film vs numpy and a regression
  I = 51.497766 A at 0.1 V, nfe 4); module 29 s. Docstrings of `flow_cell.py` brought to CLAUDE.md. Sphinx -W: only
  the pre-existing FLOW_FLOOR warning.
- Stage 7 done (scratch, `.implementation/flow_cell/stage7/`): option-B slice (reactions in the fiber film).
  Agreed: the bulk inherent/kinetic split in the film (R1, R4-R6, R9, R10 at equilibrium, unlike verdox_stack's
  finite k_rec, which is 11-17 % below that limit in i). Reaction invariants on a Hermite-Simpson film in ln c, with
  the E-derivative film; 9 invariant sources to the bulk. 50 mV DV steps, 3 iterations each. Matches the verdox_stack
  equilibrium limit (extrapolated in k) to <= 2.7e-5 in i and 1.3e-5 i/(F b) in the sources; charge exact.
  Agreed: FILM_N 10 (uniform), N_QUAD 50 for option B (i 3.7e-5 vs N_QUAD 200); unit about 1.6 M Vars at nfe 20,
  3.2 M at nfe 40.
- Stage 7b (set aside, branch `flow-cell-option-b`, not merged): option B in `FlowCell` (`film_reactions`). At nfe 1
  it reproduces the Stage 7 slice to round-off (i <= 2e-13). At nfe 4 (0.33 M Vars, 3.6 GB, about 65 s per 50 mV
  step) I = 63.13 A at 0.1 V (option A 51.50 A, +23 %), but MUMPS and MA57 stall inside the numeric factorization
  at some continuation steps (cause not found; dense node columns removed without effect). Too slow for flowsheet
  use as it stands. Options if resumed: option A with a correction fitted to option B, or each node's film and
  felt solved implicitly (bulk-sized model).
- Open from Stage 5: near-singular continuation step at 0.39-0.44 V (nfe 40), first-order length error (0.33 % in
  I at nfe 40), IPOPT `output_file`; a continuation step can run far past its CPU limit (IPOPT checks it only
  between iterations; a wall-clock limit is on `flow-cell-option-b`).

## Open (PackedAbsorber)

1. Liquid enthalpy not closed with T-dependent heats of solution and reaction (c_p,j = M_j c_p,w); about 0.75 %
   of Δ_sol H per K for CO2. Would change the liquid property package.
2. Water saturation within the first element puts all bottom humidification or condensation heat at one node;
   rate-based H2O transfer would spread it.
3. Bulk gas supersaturated when T_G < T_L; no fog model.
4. Desorption (N_j < 0): the liquid supplies the sensible heat to T_G.
5. No wall heat loss (`heat_external_vapor`, `heat_external_liquid` could carry U A (T - T_amb)).
6. No pressure-drop balance.
7. No validation against measured column temperature profiles.
8. Isothermal capture rises with feed-gas humidity; not traced.
9. Sphinx `-W` build fails on the FLOW_FLOOR docstring in `packed_absorber.py` (pre-existing).
