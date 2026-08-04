# pneumothorax-risk-calculator
A Shiny web application for predicting intervention-requiring pneumothorax after lung tumor ablation. Powered by a Random Forest model (AUC=0.865) with SHAP explainability. Features out-of-distribution safeguards for safe point-of-care use. | For research purposes only.
# Pneumothorax Risk Calculator

A Shiny web application for predicting intervention-requiring pneumothorax after percutaneous lung tumor ablation.

## Features
- Individualized risk prediction based on 8 clinical variables
- Four-tier risk stratification (<15%, 15–30%, 30–50%, >50%)
- SHAP-based local explainability (waterfall plots)
- Out-of-distribution applicability safeguard

## Model Performance
- AUROC: 0.865 (95% CI: 0.835–0.895)
- Brier score: 0.095
- Internal validation: 5×5 nested cross-validation

## How to Run Locally
\```r
# Install required packages
install.packages(c("shiny", "randomForest", "ranger", "shapviz", "ggplot2"))

# Run the application
shiny::runApp("app.R")
\```

## Data Disclaimer
The sample data provided in this repository is fully synthetic and does not contain real patient information.

## Citation
If you use this code, please cite: [Insert DOI or citation details upon publication]

## License
MIT
How to run the Shiny app
Open `shiny/app.R` in RStudio and click "Run App", or run `shiny::runApp("shiny/")` in the R console.
