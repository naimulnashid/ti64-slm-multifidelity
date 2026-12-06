# Multi-Fidelity Surrogate Modeling & Inverse Design for Ti-6Al-4V SLM

Pure-PyTorch multi-fidelity surrogate pipeline combining **94 thermal conduction runs (`solidFoam`)** and **14 3D powder-bed ray-tracing VOF runs (`laserbeamFoam`)** with **Sequential Bayesian Active Learning** and **differentiable inverse optimization**, anchored against **Vaglio et al. (2020)** single-track SEM experiments.

---

## Key Highlights

* **Multi-Fidelity Physics (`OpenFOAM v2606` + `laserbeamFoam`):**
  * **Low-Fidelity (`solidFoam`):** `94` simulations (`49` Vaglio grid + `45` LHS) across $P \in [50, 300]\ \text{W}$, $v \in [500, 2500]\ \text{mm/s}$, $\text{EDL} = P/v \le 0.30\ \text{J/mm}$ (`~18 s/case`).
  * **High-Fidelity (`laserbeamFoam`):** `14` 3D powder-bed simulations (`506` Ti-6Al-4V spheres, `1,800`-ray Fresnel reflections at $1070\ \text{nm}$, vapor recoil pressure, Marangoni flow), including `3` sequential Bayesian Active Learning picks + a `3.5 um` (`1.36M`-cell) 2-mesh convergence check (`0.7–7.4%` agreement at `t = 120 us`).
* **Pure-PyTorch Surrogates (`no scikit-learn`):**
  * Physics features `[P, v, P/v, P/sqrt(v)]` reduced LF width test error by `38.5%`.
  * **14-Fold LOOCV Results:**
    * **Width `W`:** `HF-only ARD GP` $\rightarrow$ **`MAE = 3.79 um`**, **`RMSE = 4.71 um`**, **`R² = 0.965`**
    * **Depth `D`:** `Hybrid MFNN + Residual ARD GP` $\rightarrow$ **`MAE = 4.23 um`**, **`RMSE = 6.34 um`**, **`R² = 0.9882`** (`20%` better than HF-only GP, `87%` better than LF-only)
    * **Length `L`:** `HF-only ARD GP` $\rightarrow$ **`MAE = 9.10 um`**, **`RMSE = 10.88 um`**, **`R² = 0.948`**
* **Vaglio et al. (2020) SEM Validation (`49` in-window points, `37` completely unseen by HF):**
  * Zero generalization drop (`W MAE = 16.3 um`, `D MAE = 30.8 um` on `37` unseen points vs. `15.8 / 32.1 um` overall), cutting `solidFoam` depth error by `50%` in Regime IV.
* **Differentiable Inverse Design (`ml/inverse_optimize.py`):**
  * Identifies `14,601` robust defect-free `(P, v)` points (`D - 2σ >= 45 um`, `D/W <= 0.80`) and backpropagates through the frozen MFNN + ARD GP via PyTorch `autograd` (`P* = 257.94 W, v* = 2022.2 mm/s` for `D_target = 65 um`).

---

## 3D Powder-Bed VOF Simulation (`OpenFOAM v2606`)

<!-- Replace this comment by dragging and dropping your .mp4 video here in GitHub's web editor -->

*400-sphere Ti-6Al-4V powder bed (`2.21M` cells, `icoReactingMultiphaseInterFoam`, 16 MPI cores) before transitioning to `laserbeamFoam` ray-traced single-track HF runs.*

---

## Repository Structure

```text
ti64-slm-multifidelity/
├── data/
│   ├── dataset_LF.csv                # 94 solidFoam low-fidelity runs
│   ├── dataset_HF.csv                # 14 laserbeamFoam high-fidelity runs
│   ├── vaglio_80_clean.csv           # Full 80-row Vaglio et al. (2020) experimental dataset
│   ├── vaglio_49.csv                 # 49 Vaglio points inside EDL <= 0.30 window
│   └── vaglio_49_predictions.csv     # Surrogate vs. LF vs. SEM predictions
├── openfoam/
│   ├── lf_template/                  # solidFoam base case (200x64x48, dynamicCode-cached fvOptions)
│   ├── calcSolidMelt/                # C++ OpenFOAM utility extracting LF melt pool dimensions
│   └── calcVaglioLBF/                # C++ OpenFOAM utility extracting HF 10-bin steady W, D, L, H
├── scripts/
│   ├── run_phase2_lf.py              # 94-run LF sweep orchestrator
│   ├── resume_phase2_lf.py           # Fault-tolerant LF resume script with half-dt retry
│   ├── run_phase3_hf.py              # 8-run space-filling laserbeamFoam orchestrator
│   └── run_phase3_al.py              # 3-run Active Learning laserbeamFoam orchestrator
├── ml/
│   ├── lesson2_lf_surrogate.py       # Pure-PyTorch Linear vs. MLP baseline
│   ├── lesson3_features.py           # Physics feature engineering [P, v, P/v, P/sqrt(v)]
│   ├── lesson4_ensemble.py           # 10-MLP Deep Ensemble uncertainty study
│   ├── lesson5_gp.py                 # Exact Cholesky ARD Gaussian Process in pure PyTorch
│   ├── phase4_loocv_and_al.py        # 11-fold LOOCV + Sequential Batch Bayesian Active Learning
│   ├── phase5_train_compare.py       # 14-fold LOOCV + saved surrogate bundle + Fig 1
│   ├── phase6_validate_and_map.py    # 49-point Vaglio validation + Process Map (Figs 2–3)
│   ├── inverse_optimize.py           # Robust Grid Search + PyTorch Autograd Inverse Design (Fig 4)
│   ├── mf_surrogate_bundle.pt        # Trained PyTorch LF + MFNN + Residual ARD GP weights
│   └── requirements_win.txt          # Python dependencies
└── figures/
    ├── fig1_loocv_parity.png
    ├── fig2_vaglio_validation.png
    ├── fig3_process_map.png
    └── fig4_pareto_inverse.png
```

---

## Quickstart (Local Inverse Design & Re-evaluation)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r ml\requirements_win.txt
.\.venv\Scripts\python ml\inverse_optimize.py --target-d 65 --d-min 45 --ar-max 0.80
```

---

## References

1. Vaglio, E., De Monte, T., Lanzutti, A., Totis, G., Sortino, M., & Fedrizzi, L. (2020). *Single tracks dataset of Ti6Al4V produced by selective laser melting*. Data in Brief / Mendeley Data (`10.17632/s9438vb5xd.1`).
2. Flint, T. F., et al. (2023–2025). *LaserbeamFoam: Laser ray-tracing and thermally induced state transition simulation toolkit*. SoftwareX (`github.com/laserbeamfoam/LaserbeamFoam`).
