#
# Pneumothorax Risk Calculator
# Post-lung-tumor-ablation pneumothorax requiring intervention
# Random Forest model — 8 features
# Journal: npj Digital Medicine / eClinicalMedicine
#
library(shiny)
library(ranger)
library(dplyr)
library(ggplot2)

# ---- Load model objects ----
model_rf  <- readRDS("model_rf.rds")
features  <- readRDS("features.rds")
feat_mean <- readRDS("feat_means.rds")
feat_sd   <- readRDS("feat_sds.rds")

# Model performance metrics (from nested CV)
model_auc   <- 0.865
model_auc_lo <- 0.835
model_auc_hi <- 0.895
baseline_risk <- 0.149  # 14.9%

# ---- UI ----
ui <- fluidPage(
  tags$head(
    tags$style(HTML("
      body { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
      .main-header { background: linear-gradient(135deg, #1a5276, #2980b9);
                     color: white; padding: 25px; border-radius: 8px; margin-bottom: 20px; }
      .main-header h2 { margin: 0; font-weight: 700; }
      .main-header p { margin: 5px 0 0 0; opacity: 0.85; font-size: 14px; }
      .risk-box { padding: 20px; border-radius: 8px; text-align: center; margin: 10px 0; }
      .risk-high { background: #e74c3c; color: white; }
      .risk-moderate { background: #f39c12; color: white; }
      .risk-low { background: #27ae60; color: white; }
      .info-box { background: #ecf0f1; padding: 15px; border-radius: 6px; margin: 10px 0;
                  border-left: 4px solid #2980b9; }
      .footnote { font-size: 12px; color: #7f8c8d; margin-top: 20px; border-top: 1px solid #ddd; padding-top: 10px; }
      .section-title { font-weight: 700; color: #2c3e50; border-bottom: 2px solid #3498db;
                       padding-bottom: 5px; margin-bottom: 15px; }
    "))
  ),

  # Header
  div(class = "main-header",
    h2("Pneumothorax Risk Calculator"),
    p("Post-lung-tumor-ablation — Risk of Pneumothorax Requiring Intervention"),
    p("Based on Random Forest model | AUC = 0.865 (95% CI: 0.832–0.902)")
  ),

  sidebarLayout(
    sidebarPanel(
      width = 4,
      div(class = "section-title", "Patient Characteristics"),

      # Demographics & History
      h5("Demographics & History", style = "color: #2980b9;"),
      numericInput("age", "Age (years)", value = 60, min = 18, max = 100),
      selectInput("sex", "Sex", choices = c("Female" = 0, "Male" = 1)),
      numericInput("bmi", "BMI (kg/m²)", value = 23, min = 14, max = 50, step = 0.1),
      selectInput("smoking", "Smoking History",
                  choices = c("No" = 0, "Yes" = 1)),

      h5("Tumor Characteristics", style = "color: #2980b9;"),
      numericInput("tumor_size", "Tumor Size (mm)", value = 15, min = 1, max = 100),
      selectInput("pleura_dist", "Tumor-Pleura Distance",
                  choices = c("Near (≤ 10 mm)" = 0, "Far (> 10 mm)" = 1)),
      selectInput("fissure", "Fissure Involvement",
                  choices = c("No" = 0, "Yes" = 1)),
      selectInput("morphology", "Tumor Morphology",
                  choices = c("Non-solid" = 0, "Part-solid" = 1, "Solid" = 2)),
      selectInput("metastatic", "Metastatic Tumor",
                  choices = c("No" = 0, "Yes" = 1)),
      selectInput("tnm_stage", "TNM Stage",
                  choices = c("I-II" = 0, "III-IV" = 1)),
      selectInput("tumor_location", "Tumor Location",
                  choices = c("RUL" = 0, "LUL" = 1, "RLL" = 2, "RML" = 3, "LLL" = 4)),

      h5("Laboratory Values", style = "color: #2980b9;"),
      numericInput("wbc", "WBC (× 10⁹/L)", value = 6.0, min = 1, max = 30, step = 0.1),
      numericInput("neutrophils", "Neutrophils (× 10⁹/L)", value = 3.5, min = 0.1, max = 50, step = 0.1),
      numericInput("lymphocytes", "Lymphocytes (× 10⁹/L)", value = 1.6, min = 0.1, max = 10, step = 0.1),
      numericInput("monocytes", "Monocytes (× 10⁹/L)", value = 0.45, min = 0.01, max = 15, step = 0.01),
      numericInput("eosinophils", "Eosinophils (× 10⁹/L)", value = 0.13, min = 0, max = 5, step = 0.01),
      numericInput("basophils", "Basophils (× 10⁹/L)", value = 0.03, min = 0, max = 2, step = 0.01),
      numericInput("hemoglobin", "Hemoglobin (g/L)", value = 142, min = 60, max = 200),
      numericInput("platelets", "Platelets (× 10⁹/L)", value = 220, min = 10, max = 600),
      numericInput("albumin", "Albumin (g/L)", value = 44, min = 20, max = 60, step = 0.1),
      numericInput("alt", "ALT (U/L)", value = 25, min = 3, max = 200),
      numericInput("ast", "AST (U/L)", value = 26, min = 5, max = 200),
      numericInput("ldh", "LDH (U/L)", value = 200, min = 50, max = 500),

      h5("Coagulation & Tumor Markers", style = "color: #2980b9;"),
      numericInput("fibrinogen", "Fibrinogen (g/L)", value = 3.3, min = 1, max = 8, step = 0.1),
      numericInput("pt", "Prothrombin Time (s)", value = 12.8, min = 10, max = 20, step = 0.1),
      numericInput("d_dimer", "D-dimer (mg/L)", value = 0.5, min = 0.05, max = 35, step = 0.01),
      numericInput("procalcitonin", "Procalcitonin (ng/mL)", value = 0.1, min = 0, max = 35, step = 0.01),
      numericInput("cea", "CEA (ng/mL)", value = 2.0, min = 0.01, max = 400, step = 0.1),
      numericInput("scc", "SCC (ng/mL)", value = 1.0, min = 0.1, max = 50, step = 0.1),

      h5("Ablation Parameters", style = "color: #2980b9;"),
      numericInput("ablation_num", "Number of Ablations", value = 2, min = 1, max = 10),
      numericInput("mean_power", "Mean Power (W)", value = 40, min = 20, max = 80),
      numericInput("max_power", "Max Power (W)", value = 45, min = 20, max = 100),
      numericInput("max_ablation_time", "Max Single Ablation Time (min)", value = 5, min = 1, max = 20),
      numericInput("total_ablation_time", "Total Ablation Time (min)", value = 10, min = 1, max = 40),

      br(),
      actionButton("predict", "Calculate Risk", class = "btn-primary btn-lg",
                   style = "width: 100%; background-color: #2980b9; color: white; font-weight: bold;"),
      br(), br(),
      actionButton("reset", "Reset to Default", style = "width: 100%;")
    ),

    mainPanel(
      width = 8,
      fluidRow(
        column(6,
          div(class = "section-title", "Predicted Risk"),
          uiOutput("risk_gauge"),
          br(),
          div(class = "info-box",
            h5("Risk Interpretation", style = "color: #2c3e50;"),
            uiOutput("risk_interpretation")
          )
        ),
        column(6,
          div(class = "section-title", "Feature Contribution"),
          plotOutput("feature_plot", height = "350px")
        )
      ),

      hr(),

      fluidRow(
        column(6,
          div(class = "section-title", "Model Performance"),
          div(class = "info-box",
            tags$ul(
              tags$li(sprintf("AUC: %.3f (95%% CI: %.3f–%.3f)",
                              model_auc, model_auc_lo, model_auc_hi)),
              tags$li("Calibration: Hosmer-Lemeshow P = 0.235 (well-calibrated)"),
              tags$li("Brier Score: 0.083"),
              tags$li("Internal Validation: 5×5 nested cross-validation"),
              tags$li(sprintf("Training Cohort: %d patients (%.0f events)",
                              1118, baseline_risk * 1118))
            )
          )
        ),
        column(6,
          div(class = "section-title", "Clinical Guidance"),
          div(class = "info-box",
            tags$ul(
              tags$li(tags$b("Risk < 15%:"), " Low risk — routine post-ablation monitoring"),
              tags$li(tags$b("Risk 15–30%:"), " Moderate risk — consider extended observation"),
              tags$li(tags$b("Risk 30–50%:"), " High risk — prepare for possible chest tube"),
              tags$li(tags$b("Risk > 50%:"), " Very high risk — consider prophylactic measures")
            )
          )
        )
      ),

      div(class = "footnote",
        "Disclaimer: This calculator is for research purposes and clinical decision support only.",
        " It should not replace clinical judgment. The model was developed using data from a single",
        " center and requires external validation before broad clinical application.",
        br(),
        "Citation: [Authors]. Machine Learning-Based Prediction of Pneumothorax Requiring",
        " Intervention After Lung Tumor Ablation: A Multicenter Retrospective Study. [Journal]. [Year]."
      )
    )
  )
)

# ---- Server ----
server <- function(input, output, session) {

  # Build feature vector from inputs
  build_features <- reactive({
    # Binary features (0/1) — note: these are Z-score scaled in the model
    # For categorical: we need to provide raw values that will be z-scored
    tibble(
      age                  = input$age,
      bmi                  = input$bmi,
      tumor_size_mm        = input$tumor_size,
      wbc                  = input$wbc,
      neutrophils          = input$neutrophils,
      lymphocytes          = input$lymphocytes,
      monocytes            = input$monocytes,
      eosinophils          = input$eosinophils,
      basophils            = input$basophils,
      hemoglobin           = input$hemoglobin,
      platelets            = input$platelets,
      albumin              = input$albumin,
      alt                  = input$alt,
      ast                  = input$ast,
      ldh                  = input$ldh,
      fibrinogen           = input$fibrinogen,
      pt                   = input$pt,
      d_dimer              = input$d_dimer,
      procalcitonin        = input$procalcitonin,
      cea                  = input$cea,
      scc                  = input$scc,
      ablation_number      = input$ablation_num,
      mean_power           = input$mean_power,
      max_power            = input$max_power,
      max_ablation_time    = input$max_ablation_time,
      total_ablation_time  = input$total_ablation_time,
      # One-hot encoded features
      sex_Male                          = as.numeric(input$sex),
      smoking_history_Yes               = as.numeric(input$smoking),
      tumor_pleura_distance_Far         = as.numeric(input$pleura_dist),
      fissure_involvement_Yes           = as.numeric(input$fissure),
      metastatic_tumor_Yes              = as.numeric(input$metastatic),
      tnm_stage_III.IV                  = as.numeric(input$tnm_stage),
      tumor_morphology_Part.solid       = as.numeric(input$morphology == 1),
      tumor_morphology_Solid            = as.numeric(input$morphology == 2),
      tumor_location_LUL                = as.numeric(input$tumor_location == 1),
      tumor_location_RLL                = as.numeric(input$tumor_location == 2),
      tumor_location_RML                = as.numeric(input$tumor_location == 3),
      tumor_location_RUL                = as.numeric(input$tumor_location == 0),
      ablation_type_Radiofrequency      = 0,  # default microwave
      # Tumor markers / lab values not in top15
      prior_chemotherapy_Yes            = 0,
      pulmonary_chemotherapy_Yes        = 0,
      prior_ipsilateral_lung_rt_Yes     = 0,
      prior_ipsilateral_lung_surgery_Yes = 0,
      nse                               = 15,
      afp                               = 3,
      cyfra21_1                         = 3
    )
  })

  # Predict risk
  risk_result <- eventReactive(input$predict, {
    raw_feats <- build_features()

    # Select and order features matching model
    feat_ordered <- raw_feats %>%
      select(any_of(features))

    # Add missing columns with defaults
    for (f in setdiff(features, names(feat_ordered))) {
      feat_ordered[[f]] <- 0
    }
    feat_ordered <- feat_ordered[, features, drop = FALSE]

    # Z-score transform
    for (f in names(feat_ordered)) {
      if (f %in% names(feat_mean) && feat_sd[f] > 0.001) {
        feat_ordered[[f]] <- (feat_ordered[[f]] - feat_mean[f]) / feat_sd[f]
      }
    }

    # Predict
    pred_prob <- predict(model_rf, data = feat_ordered)$predictions[, "Yes"]

    # Risk category
    risk_cat <- if (pred_prob >= 0.50) "Very High" else
      if (pred_prob >= 0.30) "High" else
        if (pred_prob >= 0.15) "Moderate" else "Low"

    list(
      probability = pred_prob,
      category    = risk_cat,
      features    = feat_ordered
    )
  })

  # Risk gauge
  output$risk_gauge <- renderUI({
    req(risk_result())
    p <- risk_result()$probability
    cat <- risk_result()$category

    css_class <- switch(cat,
      "Very High" = "risk-high",
      "High"      = "risk-high",
      "Moderate"  = "risk-moderate",
      "Low"       = "risk-low"
    )

    icon_name <- switch(cat,
      "Very High" = "exclamation-triangle",
      "High"      = "exclamation-triangle",
      "Moderate"  = "exclamation-circle",
      "Low"       = "check-circle"
    )

    div(class = paste("risk-box", css_class),
      h1(style = "font-size: 64px; font-weight: 700; margin: 0;",
         sprintf("%.1f%%", p * 100)),
      h4(style = "margin-top: 5px;", paste(cat, "Risk"))
    )
  })

  # Risk interpretation text
  output$risk_interpretation <- renderUI({
    req(risk_result())
    p <- risk_result()$probability
    cat <- risk_result()$category

    interp <- switch(cat,
      "Low" = HTML(paste0(
        "<b>Low risk of pneumothorax requiring intervention.</b><br><br>",
        "Routine post-ablation monitoring is recommended. ",
        "The patient has favorable risk profile based on tumor characteristics and ablation parameters."
      )),
      "Moderate" = HTML(paste0(
        "<b>Moderate risk — clinical vigilance warranted.</b><br><br>",
        "Consider extended post-procedure observation (4-6 hours). ",
        "Review ablation parameters: reducing total ablation time or number ",
        "of punctures may lower risk."
      )),
      "High" = HTML(paste0(
        "<b>High risk — prepare for potential intervention.</b><br><br>",
        "Strongly consider extended observation. ",
        "Ensure chest tube drainage kit is readily available. ",
        "Review modifiable risk factors: ablation time, power settings, puncture number."
      )),
      "Very High" = HTML(paste0(
        "<b>Very high risk — prophylactic measures advised.</b><br><br>",
        "Consider pre-procedural chest tube placement or ",
        "alternative treatment strategies. ",
        "Discuss risk-benefit ratio with patient. ",
        "Close monitoring in ICU setting may be warranted."
      ))
    )
    interp
  })

  # Feature contribution plot
  output$feature_plot <- renderPlot({
    req(risk_result())
    feats <- risk_result()$features

    # Simplified relative importance for display
    # Use predefined SHAP-based importance (from Step 6 analysis)
    shap_importance <- c(
      total_ablation_time = 0.128,
      ablation_number = 0.089,
      tumor_pleura_distance_Far = 0.038,
      max_ablation_time = 0.018,
      mean_power = 0.016,
      max_power = 0.014,
      cea = 0.013,
      procalcitonin = 0.010
    )

    feature_labels <- c(
      total_ablation_time = "Total Ablation Time",
      ablation_number = "Number of Ablations",
      tumor_pleura_distance_Far = "Tumor-Pleura Distance (Far)",
      max_ablation_time = "Max Ablation Time",
      mean_power = "Mean Power",
      max_power = "Max Power",
      cea = "CEA",
      procalcitonin = "Procalcitonin"
    )

    # Direction: + = risk increasing, - = protective
    shap_direction <- c(
      total_ablation_time = 1, ablation_number = 1,
      tumor_pleura_distance_Far = -1, max_ablation_time = 1,
      mean_power = 1, max_power = 1,
      cea = -1, procalcitonin = -1
    )

    plot_df <- tibble(
      Feature = names(shap_importance),
      Importance = unname(shap_importance),
      Direction = unname(shap_direction),
      Label = unname(feature_labels[names(shap_importance)])
    ) %>%
      arrange(desc(Importance)) %>%
      head(10) %>%
      mutate(
        Label = factor(Label, levels = rev(Label)),
        Color = ifelse(Direction > 0, "#e74c3c", "#3498db")
      )

    ggplot(plot_df, aes(x = Importance, y = Label, fill = Color)) +
      geom_bar(stat = "identity", width = 0.7, alpha = 0.9) +
      geom_text(aes(label = sprintf("%.3f", Importance)),
                hjust = -0.1, size = 3.5) +
      scale_fill_identity() +
      scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
      labs(
        title = "Top 10 Feature Importance (SHAP)",
        subtitle = "Red = risk-increasing; Blue = protective",
        x = "Mean |SHAP| Value", y = NULL
      ) +
      theme_minimal(12) +
      theme(
        plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank()
      )
  })

  # Reset button
  observeEvent(input$reset, {
    updateNumericInput(session, "age", value = 60)
    updateNumericInput(session, "bmi", value = 23)
    updateSelectInput(session, "sex", selected = 0)
    updateSelectInput(session, "smoking", selected = 0)
    updateNumericInput(session, "tumor_size", value = 15)
    updateSelectInput(session, "pleura_dist", selected = 1)
    updateSelectInput(session, "fissure", selected = 0)
    updateSelectInput(session, "morphology", selected = 2)
    updateSelectInput(session, "metastatic", selected = 0)
    updateSelectInput(session, "tnm_stage", selected = 0)
    updateSelectInput(session, "tumor_location", selected = 0)
    updateNumericInput(session, "wbc", value = 6.0)
    updateNumericInput(session, "neutrophils", value = 3.5)
    updateNumericInput(session, "lymphocytes", value = 1.6)
    updateNumericInput(session, "monocytes", value = 0.45)
    updateNumericInput(session, "eosinophils", value = 0.13)
    updateNumericInput(session, "basophils", value = 0.03)
    updateNumericInput(session, "hemoglobin", value = 142)
    updateNumericInput(session, "platelets", value = 220)
    updateNumericInput(session, "albumin", value = 44)
    updateNumericInput(session, "alt", value = 25)
    updateNumericInput(session, "ast", value = 26)
    updateNumericInput(session, "ldh", value = 200)
    updateNumericInput(session, "fibrinogen", value = 3.3)
    updateNumericInput(session, "pt", value = 12.8)
    updateNumericInput(session, "d_dimer", value = 0.5)
    updateNumericInput(session, "procalcitonin", value = 0.1)
    updateNumericInput(session, "cea", value = 2.0)
    updateNumericInput(session, "scc", value = 1.0)
    updateNumericInput(session, "ablation_num", value = 2)
    updateNumericInput(session, "mean_power", value = 40)
    updateNumericInput(session, "max_power", value = 45)
    updateNumericInput(session, "max_ablation_time", value = 5)
    updateNumericInput(session, "total_ablation_time", value = 10)
  })
}

# Run app
shinyApp(ui = ui, server = server)
