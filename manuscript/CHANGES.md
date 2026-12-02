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
