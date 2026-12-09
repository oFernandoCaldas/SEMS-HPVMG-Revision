# Manuscript 10868 — Supplementary revision audit (2026-12-08)

## Scope
This post-review, exploratory audit addresses the original-timestamp GHI eligibility rule (B-1.3), residual positive generation (B-1.2b), search-space boundaries (B-2.1), and mean-normalized RMSE (B-2.3). It does not replace the original V3 pipeline, exported models, or primary results. August 2026 was previously inspected; none of the supplemental results constitutes a new blind validation.

## Reproduction
Extract the two original V3 repository archives. From this supplementary folder run:

```bash
python auditar.py /path/to/training_V3 /path/to/external_V3 ./resultados
```

The script uses the archived hourly solar zenith and meteorological validity flags, not a fresh solar-position calculation. It verifies the hashes of the four serialized models against the training schema and the original training files, and reproduces the stored external predictions on all 311 original eligible intervals (maximum absolute discrepancy < 1e-5 kWh). Only load trusted author-provided serialized models. The execution environment and hashes of key inputs are in `resultados/environment.json`. The audit was run with Python 3.13.5 and XGBoost 3.1.3, rather than the original Python 3.12.14 and XGBoost 3.0.5; loading the XGBoost pickle emitted a version warning. Reproduction of the archived outputs was checked. The V3 requirements remain the authoritative environment for primary results.

## Results and interpretation
- Eligibility: replacing the original GHI zero filter by the aligned GHI zero filter, holding other eligibility conditions fixed, increases the training sample from 2,881 to 3,006 intervals (125 added, 27.60 kWh), the main-period paired mask from 2,823 to 2,929 (106 added, 25.12 kWh; the reference GHI condition is also aligned), and the external paired sample from 311 to 339 (28 added, 6.27 kWh). No originally eligible rows are removed. The 125 additional training intervals occur at 05:00–07:00; all 28 external additions occur at 07:00. The main-period paired count is a mask audit, not recomputed LOMO metrics.
- External mask sensitivity: unchanged V3 models remain best for KRR by RMSE and MAE on the expanded external population; all four outperform persistence in aggregate. On the 28 additional intervals alone, MLP and XGBoost have larger RMSE and MAE than persistence. This is evidence of limited edge-hour performance, not proof of sample representativeness.
- Training-mask sensitivity: supplementary refits with the original final selected hyperparameters, seed and fitting procedure were conducted for both masks (no new hyperparameter selection). Both sets are evaluated on the same external populations, including the 339 expanded intervals. KRR remains best by aggregate RMSE and MAE, and all models still outperform persistence in aggregate. On the additional 28 intervals, MLP and XGBoost still have higher RMSE and MAE than persistence. LOMO and chronological models were not retrained for this supplement. No external results were used for selecting new models or parameters.
- Residual generation: 292 of the 321 original positive-generation/zero-GHI records have midpoint zenith >90 degrees; SystemProduction ranges from 0.01 to 0.05 kWh and PV_kWh is zero in all 292. Of the remaining 29, all have positive aligned GHI; one is excluded from the paired evaluation due to zero persistence. The physical or export-related cause of the residual readings is unknown. PV_kWh is a separate field and was not substituted for SystemProduction.
- Search boundary: original final XGBoost search used depths 1–6 and 50,100,200,400 estimators. The MLP search includes 10 architectures, including single layers of 5–100 neurons. The targeted sensitivity varies only estimator count (1,5,10,20,30,40,50,60,100), retaining all other selected XGBoost parameters and the three original chronological internal validation splits. RMSE for 50 estimators reproduces the original 1.095839 kWh; none of the smaller tested counts improves it under the fixed configuration. 60 gives 1.094556 kWh, an improvement of about 0.12%; no claim of equivalence or global optimality is made. This one-dimensional check is not an exhaustive joint search. No external data were used in the boundary experiment. The primary V3 model is not replaced by this diagnostic.
- nRMSE = 100 × RMSE / mean observed hourly energy, calculated from full-precision archived metrics for each original protocol. The lower absolute RMSE in August does not imply lower relative error.

## Output files
`eligibility.csv`, `changed_*.csv`: mask counts and affected rows. `residual.json`, `residual_records.csv`: residual generation. `external_sensitivity.csv`, `external_predictions.csv`, `refit_diagnostics.csv`, `reproduction.csv`: frozen-model and fixed-hyperparameter refit sensitivity. `xgb_boundary_folds.csv`, `xgb_boundary_summary.csv`, `*_search_archive.csv`: internal boundary check and archived candidate lists. `nrmse.csv`: normalized errors. `environment.json`: environment and source fingerprints.

The original source archives and original results should remain unchanged. If adopting the aligned filter as the new primary protocol, the complete original nested model-selection and evaluation procedure must be rerun; the supplemental fixed-parameter refits alone do not constitute a fully revised primary pipeline.

## Supplementary Revision Audit

Additional experiments addressing the third-round
review comments for IEEE Latin America Transactions
manuscript 10868 are available in the supplementary
audit folder of the external evaluation repository:

https://github.com/oFernandoCaldas/SEMS-HPVMG-External

The audit includes GHI eligibility-filter sensitivity,
residual generation characterization, hyperparameter
boundary analysis, and normalized prediction errors.

The original V3 pipeline, trained models, and primary
evaluation results remain unchanged.
