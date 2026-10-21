# ML-XLPA (HCP): diagnosis and corrected forward model

Material for the final-semester meeting.

| File | What it is |
|------|------------|
| `briefing.tex`, `briefing.pdf` | Beamer briefing (Summary, Overview, Analysis, Next steps, Questions/Risks, Appendix) |
| `figures/` | Figures used by the briefing (two new comparison figures + two from last semester) |
| `hcp_generator_v2.py` | Corrected HCP forward model (drop-in alongside `hcp_generator.py`) |
| `test_forward_model.py` | 17 physics sanity tests for v2: `pytest -q test_forward_model.py` |
| `diagnose_v1.py` | Runs the same checks on the original `hcp_generator.py`; all 9 fail |
| `make_figures.py` | Regenerates `figures/fig_generator_compare.pdf` and `figures/fig_terms.pdf` |
| `run_prototype_experiment.py` | XGBoost experiment behind the R^2 table in the briefing |

Put these files in the repository root (next to `hcp_generator.py`), then:

```bash
pip install numpy scipy matplotlib xgboost scikit-learn pytest
pytest -q test_forward_model.py
python diagnose_v1.py
python make_figures.py
python run_prototype_experiment.py --n 20000 --noise 0.01 --fix-rstar
pdflatex briefing.tex   # twice, for the outline
```

Open points before production use: verify the v2 formulas (size term, Wilkens
function, HCP Warren faults, contrast factor) against CMWP; replace the Ti
placeholder constants `C_hk0`, `q1`, `q2`; extend `L_max` (512 nm) or narrow
the sigma range so all sampled sizes are covered.
