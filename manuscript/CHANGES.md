# Manuscript changes

## v0.1 (2026-12-01) — first full draft
- Written from docs/STATUS_KO.md (A1–A7) and the design tab "원고 설계 (W1–W2)" of the research-plan doc.
- Figures: figures/fig1–fig6 from scripts/s5_figures.py and scripts/s5_fig_overview.py (no change of calculations).
- Open items before review (R0):
  - Ref. [PaperI]: add arXiv number when posted (key TODO-PaperI).
  - Ref. [Lipkin1965]: add DOI after checking the publisher page.
  - Data availability: make cywon-commits/lozenge-xxz-tiling public and mint a Zenodo DOI for the tagged version.
  - Appendix figures A1 (e_par crossover) and A2 (transverse SSE vs ED) planned in W2 are given as text/tables only.

## v0.2 (2026-12-02) — Ising limit
- Sec. V.A: exact large-Delta functional A_T (Eq. ising), hull table (Table III), 1/Delta scaling of all steps, locality explains degenerate mixtures. Data: data/stage7/ising_limit.json (scripts/s7_ising_limit.py).
- Sec. V.B: Ising limit for a transverse field (selection by <1/z>, no plateaus).
- Sec. VI: range of validity updated; fate of the 3/5 phase for a hard-axis field below Delta = 0.95 stated as open (work order A8).
- Calculations changed: none of the existing ones; one new analytic/enumeration result added.

## v0.3 (2026-12-02) — Ising / charge-order correspondence
- Sec. VI: new paragraph (tiling = NN triangular Ising AF ground state = lattice gas at filling 1/3–2/3; 3/5 crystal = five-sublattice state, filling 2/5; selected by V2, V3 for 0 < V3/V2 < 1; proposed 2/5 configuration of Jin et al. is the 3/5 crystal).
- Appendix D (mapping) with Fig. 7 (figures/figS_mapping.pdf); data/stage7/classical_selection.json.
- New references: Wannier 1950, Blöte–Hilhorst 1982, Kaburagi–Kanamori 1978 (original not read; cited only as the model), Jin et al. 2021 (Fig. S11 compared directly).
- Order of references in the list is not yet the order of first citation; fix at R0.

## v0.4 (2026-12-03) — A8 (hard-axis field, Delta = 0.93, 0.90)
- Sec. V.A: 3/5 window 0.015(1) J at Delta = 0.93 (tilted, no plateau), closed at Delta = 0.90 (triple point within error); square -> dice below.
- Fig. 2: rows Delta = 0.93, 0.90 added; start-field fit now 0.036 + 0.92 sqrt|x| through |x| = 0.10.
- Sec. VI range of validity: the open question replaced by the result and by the limits of the first-order rotor at |x| >= 0.07.

## v0.5 (2026-12-03) — A9 (approach to the Ising limit)
- Sec. V.A: QMC for Delta = 1.5–6 (Neel start, energies from integrated exchange energy); -Delta e_xy -> A_T within 2.2e-4 for 12 crystals;
  Delta*h of 3/5->dice 0.268 -> 0.215 (limit 0.214), 1/3->3/5 -> 0.119; 3/5 window x Delta = 0.093–0.096.
- New figure fig_ising_approach (Fig. 5 in the text; later figures shift by one). Table of runs and Sec. VI/VII updated.
- Abstract not changed yet (A8 and the Ising limit are in the conclusion only).

## v0.6 (2026-12-03) — abstract
- Abstract: quasi-plateau sentence shortened; new sentence on the easy-axis (Ising limit) versus hard-axis (Delta ~ 0.90) fate of the 3/5 plateau.
