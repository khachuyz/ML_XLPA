<<<<<<< HEAD
# ML-XLPA for HCP Structures

**Machine Learning-based X-ray Line Profile Analysis for hexagonal (HCP) crystals.**

Extension of the cubic ML-XLPA method (Nagy et al., *Nanomaterials* 2022) and the
DifFault library (Kaszás et al., *SoftwareX* 2024) to hexagonal close-packed materials.

---

## Pipeline overview

```
Parameter sampling  →  HCP pattern generation  →  Augmentation  →
Preprocessing  →  [ XGBoost | 1D-CNN/MLP ]  →  Evaluation & maps
```

| Stage | Script | Key physics |
|-------|--------|-------------|
| Forward model | `hcp_generator.py` | HCP reflections, Wilkens dislocation broadening, Warren fault model |
| Augmentation | `augmentation.py` | Noise, peak jitter, intensity perturbation |
| Preprocessing | `preprocessor.py` | ARPLS baseline subtraction, max-normalisation |
| ML model 1 | `models/xgb_model.py` | XGBoost + Optuna hyperparameter search |
| ML model 2 | `models/cnn_model.py` | 1D-CNN (PyTorch) / MLP fallback (sklearn) |
| Evaluation | `evaluate.py` | RMSE, R², scatter plots, model comparison |

---

## Predicted microstructural parameters

| Symbol | Description | Unit | Sampling range |
|--------|-------------|------|----------------|
| `m` | Crystallite size median | nm | 8 – 60 |
| `sigma` | Log-normal variance (sqrt) | — | 0.01 – 0.8 |
| `rho` | Dislocation density | nm⁻² | 0.001 – 0.06 |
| `R_star` | Effective outer cut-off radius | nm | 3 – 25 |
| `alpha` | Stacking fault probability | — | 0 – 0.08 |
| `beta` | Twin fault probability | — | 0 – 0.05 |

---

## Quick start

### 1. Install dependencies
```bash
pip install numpy scipy scikit-learn xgboost pybaselines optuna matplotlib
# For GPU-accelerated CNN:
pip install torch
```

### 2. Generate dataset (adjust `--n` for scale)
```bash
python generate_dataset.py --n 100000 --out hcp_dataset.npz
```

### 3a. Train XGBoost (with optional Optuna search)
```bash
python train_xgb.py --data hcp_dataset.npz --optuna --n-trials 50 --out-dir results_xgb
```

### 3b. Train 1D-CNN / MLP
```bash
python train_cnn.py --data hcp_dataset.npz --grid-search --out-dir results_cnn
```

### 4. Run full pipeline
```bash
# Quick demo (2 000 patterns)
python run_pipeline.py --n 2000 --cnn-epochs 50 --xgb-trials 10

# Production (100 000 patterns, with hyperparameter search)
python run_pipeline.py --n 100000 --optuna --xgb-trials 50 --cnn-grid --cnn-epochs 200
```

### 5. Reuse existing dataset
```bash
python run_pipeline.py --data hcp_dataset.npz --optuna
```

---

## Physics notes

### HCP reflection rules
Reflections absent when `(h + 2k) mod 3 == 0` AND `l` is odd.

### d-spacing (HCP)
```
1/d²_hkl = (4/3)(h²+hk+k²)/a²  +  l²/c²
```

### Peak broadening model
```
A(L) = A_S(L) · A_d(L) · A_f(L)
```
- **A_S**: log-normal size distribution (Eq. 4, DifFault)
- **A_d**: Wilkens (1970) dislocation model with HCP contrast factors (Dragomir & Ungár 2002)
- **A_f**: Warren (1969) stacking/twin fault model for HCP

### HCP contrast factor (Dragomir & Ungár 2002)
```
C_hkl = C_a · (1 + q₁Γ + q₂Γ²)
Γ = (h²+k²+hk)·l² / [(h²+k²+hk) + (3a²)/(4c²)·l²]²
```

Default parameters for Ti: `a=0.295 nm`, `c=0.468 nm`, `C_a=0.28`, `q₁=-0.35`

---

## Performance targets
| Parameter | Target R² | Notes |
|-----------|-----------|-------|
| m | > 0.88 | Needs ~100K patterns |
| sigma | > 0.90 | Strongest signal |
| rho | > 0.80 | Sensitive to preprocessing |
| R_star | > 0.75 | Weakly constrained |
| alpha | > 0.85 | Clear peak shift/broadening |
| beta | > 0.85 | Clear peak shift/broadening |

---

## File structure
```
hcp_xlpa/
├── hcp_generator.py      # Physics forward model (HCP)
├── augmentation.py       # Noise / jitter / intensity perturbation
├── preprocessor.py       # ARPLS baseline + normalisation
├── dataset.py            # PyTorch Dataset wrapper
├── generate_dataset.py   # Synthetic dataset generation
├── train_xgb.py          # XGBoost training + Optuna search
├── train_cnn.py          # CNN / MLP training + grid search
├── evaluate.py           # Metrics, scatter plots, comparison
├── run_pipeline.py       # End-to-end pipeline runner
├── models/
│   ├── xgb_model.py      # XGBoost multi-output regressor
│   └── cnn_model.py      # 1D-CNN (PyTorch) + MLP fallback (sklearn)
└── README.md
```

---

## References
1. Kaszás et al. (2024) *SoftwareX* 27, 101860 — DifFault
2. Nagy et al. (2022) *Nanomaterials* 12, 4407 — ML-XLPA (cubic)
3. Warren B.E. (1969) *X-ray Diffraction*. Dover. — HCP fault model
4. Wilkens M. (1970) *Phys. Status Solidi (a)* 2, 359–370 — Dislocation broadening
5. Dragomir & Ungár (2002) *J. Appl. Cryst.* 35, 556–564 — HCP contrast factors
=======
# ML_XLPA
>>>>>>> c8612e8fb8881a46e0d31558ddea6760cc51ce48
