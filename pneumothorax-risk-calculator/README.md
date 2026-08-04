# Machine Learning-Based Prediction of Pneumothorax Requiring Intervention After Lung Tumor Ablation

## Repository Structure
```
R/           # R analysis scripts (01-20)
shiny/       # Shiny web calculator
figures/     # Publication figures (PNG, 300 DPI)
tables/      # Publication tables (DOCX/CSV)
```

## Requirements
- R >= 4.5.1
- Packages: tidyverse, tidymodels, ranger, glmnet, xgboost, kernlab, C50, kknn, rpart, nnet, discrim, themis, pROC, mice, recipes, shapviz, fastshap, tableone, ggplot2, patchwork, shiny, officer, flextable

## Reproducibility
1. Run scripts in numbered order (01-08 then 13-17)
2. Final k=8 pipeline: `R/20_k8_full_pipeline.R`
3. Shiny app: `Rscript -e 'shiny::runApp("shiny/app.R")'`

## Citation
[Authors]. Machine Learning-Based Prediction of Pneumothorax Requiring Intervention After Percutaneous Lung Tumor Ablation: A Multicenter Study with Nested Cross-Validation and External Validation. npj Digital Medicine (2025).

## License
MIT
