# Machine Learning-Based Prediction of Pneumothorax Requiring Intervention After Lung Tumor Ablation

Interpretable Random Forest model for point-of-care risk stratification of pneumothorax requiring intervention after percutaneous lung tumor ablation.

> **Full code lineage & audit index:** see [`../CODE_INDEX.md`](../CODE_INDEX.md) (authoritative map of all 151 analysis scripts, data assets, and reproducibility notes). This repository is a **curated subset** of the canonical pipeline.

---

## Repository Structure

```
R/           # Curated analysis scripts (data import → cleaning → engineering → feature selection → modeling → validation)
  data/      #   (raw derivation dataset)
shiny/       # Point-of-care web calculator (8-feature model + app.R + model objects)
README.md
requirements.txt
```

## Final Model

- **Algorithm**: Random Forest (num.trees = 1000, mtry = 4, min.node.size = 10, class-weighted)
- **8 features**: `total_ablation_time`, `ablation_number`, `tumor_pleura_distance_Far`, `max_ablation_time`, `mean_power`, `max_power`, `cea`, `procalcitonin`
- **Performance**: nested 5×5 CV AUC 0.865 (0.835–0.895); external validation AUC 0.857 (0.809–0.905); Hosmer–Lemeshow P = 0.235

## Requirements

- R ≥ 4.6 (developed on R 4.6.1, Windows 10 x64). See `../R_session_info.md` for the full versioned snapshot.

**Core pipeline (RF + preprocessing + reporting):**
`tidyverse`, `recipes`, `parsnip`, `rsample`, `themis`, `ranger`, `pROC`, `PRROC`, `shapviz`, `tableone`, `broom`, `ggplot2`, `patchwork`, `shiny`, `officer`, `flextable`, `readxl`

**Additional (only for the 9-model comparison and SHAP dependency plots):**
`glmnet`, `xgboost`, `kernlab`, `C50`, `kknn`, `rpart`, `nnet`, `discrim`, `klaR`, `yardstick`, `mice`, `fastshap`, `gtsummary`, `survminer`

> Note: several comparison-model packages (kernlab, kknn, klaR, C50, fastshap, yardstick, mice, …) are **not installed** in the current R environment; they are required only to re-run the multi-model benchmark, not the final RF pipeline.

## Reproducibility

1. Set `set.seed(2026)` (used throughout).
2. Run curated scripts in order: `01` → `02` → `03` → `04` → `05` → `08` → `13` → `20_k8_full_pipeline.R`.
3. Web calculator:
   ```bash
   Rscript -e "shiny::runApp('shiny/app.R', port = 3838)"
   ```

## Citation

[Authors]. Machine Learning-Based Prediction of Pneumothorax Requiring Intervention After Percutaneous Lung Tumor Ablation: A Multicenter Study with Nested Cross-Validation and External Validation. *npj Digital Medicine*.

## License

MIT
