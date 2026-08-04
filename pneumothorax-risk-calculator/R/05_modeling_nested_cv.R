# ============================================================
# Step 4: Imbalance Handling + 9 ML Models + Nested CV
# - SMOTE oversampling (inner CV only)
# - Nested CV (5 outer × 5 inner)
# - Models: LR, RF, XGBoost, DT, KNN, NNET, NB, SVM, C5.0
# - Primary: Consensus features (3); Sensitivity: Full features (46)
# ============================================================
rm(list = ls())
set.seed(2026)

library(tidyverse)
library(tidymodels)
library(glmnet)
library(ranger)
library(xgboost)
library(rpart)
library(kknn)
library(nnet)
library(discrim)
library(kernlab)
library(C50)
library(themis)    # SMOTE
library(pROC)
library(yardstick)
library(ggplot2)
library(patchwork)

# ---- Paths ----
out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
tab_dir <- file.path(out_dir, "table")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

# Style
nblue <- "#4472C4"; nred <- "#C00000"; ngreen <- "#548235"
norange <- "#ED7D31"; npurple <- "#7030A0"; ngrey <- "#7F7F7F"
ncolors <- c(nblue, nred, ngreen, norange, npurple, ngrey,
             "#A65628", "#F781BF", "#999999")

theme_nature <- function(bs = 10) {
  theme_classic(base_size = bs) +
    theme(
      plot.title = element_text(face = "bold", size = bs + 1, color = "black"),
      plot.subtitle = element_text(size = bs - 1, color = "grey40"),
      axis.title = element_text(size = bs, color = "black"),
      axis.text = element_text(size = bs - 1, color = "black"),
      axis.line = element_line(color = "black", linewidth = 0.4),
      legend.position = "bottom",
      panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
      panel.grid.minor = element_blank()
    )
}

# ============================================================
# 1. Load Data & Setup Feature Sets
# ============================================================
cat("===== Step 4: Nested CV + 9 Models =====\n\n")
cat("[1/6] Setup data and feature sets...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
sel <- readRDS(file.path(out_dir, "selected_features.rds"))

# Feature sets
# Top 15 by RF importance (primary model)
feat_top15 <- c(
  "total_ablation_time", "ablation_number", "tumor_pleura_distance_Far",
  "max_ablation_time", "mean_power", "max_power",
  "cea", "procalcitonin", "hemoglobin", "d_dimer",
  "pt", "tumor_size_mm", "ast", "albumin", "neutrophils"
)
feat_top15 <- intersect(feat_top15, names(df))  # ensure all exist

feat_consensus <- sel$consensus  # 3 features (reference)
feat_full <- setdiff(names(df), "outcome_pneumothorax")  # 46 features (sensitivity)

cat(sprintf("  Top 15 features (primary): %d\n", length(feat_top15)))
cat(sprintf("  Consensus features: %d\n", length(feat_consensus)))
cat(sprintf("  Full features (sensitivity): %d\n", length(feat_full)))
cat(sprintf("  Top 15: %s\n", paste(feat_top15, collapse = ", ")))

# Ensure outcome is factor with correct levels
df$outcome_pneumothorax <- factor(df$outcome_pneumothorax, levels = c("No", "Yes"))

# ============================================================
# 2. Nested CV Framework
# ============================================================
cat("[2/6] Setting up nested CV framework...\n")

# Outer CV: 5-fold stratified
n_outer <- 5
n_inner <- 5

set.seed(2026)
outer_folds <- vfold_cv(df, v = n_outer, strata = outcome_pneumothorax)

# SMOTE ratio: target 50% minority
smote_over <- 0.5
event_rate <- mean(df$outcome_pneumothorax == "Yes")

# ---- Metric set ----
cls_metrics <- metric_set(roc_auc, accuracy, sensitivity, specificity,
                           f_meas, brier_class, kap)

# ============================================================
# 3. Model Definitions
# ============================================================
cat("[3/6] Defining 9 models with tuning grids...\n")

# ---- Logistic Regression (glmnet) ----
model_lr <- logistic_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet") %>%
  set_mode("classification")

grid_lr <- crossing(
  penalty = 10^seq(-3, 0, length.out = 6),
  mixture = c(0, 0.5, 1)
)

# ---- Random Forest (ranger) ----
model_rf <- rand_forest(mtry = tune(), trees = 500, min_n = tune()) %>%
  set_engine("ranger", importance = "impurity", probability = TRUE, seed = 2026) %>%
  set_mode("classification")

grid_rf <- crossing(
  mtry  = c(2, 3, 4, 6, 8),
  min_n = c(5, 10, 20, 30)
)

# ---- XGBoost ----
model_xgb <- boost_tree(
  trees = 500, mtry = tune(), min_n = tune(),
  tree_depth = tune(), learn_rate = tune(), loss_reduction = tune()
) %>%
  set_engine("xgboost", nthread = 4, scale_pos_weight = (1 - event_rate) / event_rate) %>%
  set_mode("classification")

grid_xgb <- grid_latin_hypercube(
  mtry(c(2, 10)), min_n(c(5, 30)),
  tree_depth(c(3, 8)), learn_rate(c(-3, -0.5)),
  loss_reduction(c(-6, 0)),
  size = 12
)

# ---- Decision Tree (rpart) ----
model_dt <- decision_tree(cost_complexity = tune(), tree_depth = tune(), min_n = tune()) %>%
  set_engine("rpart") %>%
  set_mode("classification")

grid_dt <- crossing(
  cost_complexity = 10^seq(-4, -1, length.out = 5),
  tree_depth = c(3, 6, 10, 15),
  min_n = c(5, 15, 30)
)

# ---- KNN ----
model_knn <- nearest_neighbor(neighbors = tune(), weight_func = tune()) %>%
  set_engine("kknn") %>%
  set_mode("classification")

grid_knn <- crossing(
  neighbors = c(5, 10, 15, 20),
  weight_func = c("optimal", "triangular")
)

# ---- Neural Network (nnet) ----
model_nnet <- mlp(hidden_units = tune(), penalty = tune(), epochs = 200) %>%
  set_engine("nnet", trace = FALSE, MaxNWts = 5000) %>%
  set_mode("classification")

grid_nnet <- crossing(
  hidden_units = c(3, 5, 8, 12),
  penalty = 10^seq(-3, -0.5, length.out = 4)
)

# ---- Naive Bayes ----
model_nb <- naive_Bayes(smoothness = tune()) %>%
  set_engine("klaR") %>%
  set_mode("classification")

grid_nb <- tibble(smoothness = c(0.5, 1, 1.5, 2))

# ---- SVM (radial kernel) ----
model_svm <- svm_rbf(cost = tune(), rbf_sigma = tune()) %>%
  set_engine("kernlab") %>%
  set_mode("classification")

grid_svm <- crossing(
  cost = 10^seq(-1, 2, length.out = 4),
  rbf_sigma = 10^seq(-2, 0, length.out = 3)
)

# ---- C5.0 Boosting ----
model_c50 <- boost_tree(trees = tune(), min_n = tune()) %>%
  set_engine("C5.0", trials = 10) %>%
  set_mode("classification")

grid_c50 <- crossing(
  trees = c(10, 20, 50, 100),
  min_n = c(5, 15)
)

# ---- Model registry ----
model_registry <- list(
  LR   = list(model = model_lr,   grid = grid_lr,   name = "Logistic Regression"),
  RF   = list(model = model_rf,   grid = grid_rf,   name = "Random Forest"),
  XGB  = list(model = model_xgb,  grid = grid_xgb,  name = "XGBoost"),
  DT   = list(model = model_dt,   grid = grid_dt,   name = "Decision Tree"),
  KNN  = list(model = model_knn,  grid = grid_knn,  name = "K-Nearest Neighbors"),
  NNET = list(model = model_nnet, grid = grid_nnet, name = "Neural Network"),
  NB   = list(model = model_nb,   grid = grid_nb,   name = "Naive Bayes"),
  SVM  = list(model = model_svm,  grid = grid_svm,  name = "SVM (RBF)"),
  C50  = list(model = model_c50,  grid = grid_c50,  name = "C5.0 Boosting")
)

# ============================================================
# 4. Nested CV — Inner Tuning + Outer Evaluation
# ============================================================
cat("[4/6] Running nested CV (5 outer x 5 inner)...\n")

# This function does nested CV for ONE model on ONE feature set
run_nested_cv <- function(model_spec, param_grid, feat_set, model_name) {
  cat(sprintf("  %s (%d features)...\n", model_name, length(feat_set)))

  outer_results <- map_dfr(seq_len(n_outer), function(outer_i) {
    cat(sprintf("    Outer fold %d/%d\n", outer_i, n_outer))

    # Split
    train_idx <- outer_folds$splits[[outer_i]]$in_id
    test_idx  <- setdiff(seq_len(nrow(df)), train_idx)

    train_df <- df[train_idx, ]
    test_df  <- df[test_idx, ]

    # Inner 5-fold CV for tuning
    inner_folds <- vfold_cv(train_df, v = n_inner, strata = outcome_pneumothorax)

    # Build recipe
    fmla <- as.formula(paste("outcome_pneumothorax ~",
                             paste(feat_set, collapse = " + ")))

    wf <- workflow() %>%
      add_model(model_spec) %>%
      add_recipe(
        recipe(fmla, data = train_df) %>%
          step_smote(outcome_pneumothorax, over_ratio = smote_over, seed = 2026)
      )

    # Tune on inner folds
    tuned <- tryCatch({
      tune_grid(
        wf,
        resamples = inner_folds,
        grid      = param_grid,
        metrics   = metric_set(roc_auc),
        control   = control_grid(save_pred = FALSE, verbose = FALSE)
      )
    }, error = function(e) {
      cat(sprintf("      Tuning error: %s\n", e$message))
      return(NULL)
    })

    if (is.null(tuned)) return(NULL)

    # Best params by AUC
    best_params <- collect_metrics(tuned) %>%
      slice_max(mean, n = 1, with_ties = FALSE)

    if (nrow(best_params) == 0) return(NULL)

    # Finalize and fit on full training
    final_wf <- finalize_workflow(wf, best_params %>% select(-.metric, -.estimator, -mean, -n, -std_err, -.config))

    final_fit <- tryCatch({
      fit(final_wf, train_df)
    }, error = function(e) {
      cat(sprintf("      Fit error: %s\n", e$message))
      return(NULL)
    })

    if (is.null(final_fit)) return(NULL)

    # Predict on test fold
    pred_prob <- predict(final_fit, test_df, type = "prob")$.pred_Yes
    pred_class <- predict(final_fit, test_df, type = "class")$.pred_class

    truth <- test_df$outcome_pneumothorax

    # Metrics
    roc_obj <- roc(truth, pred_prob, levels = c("No", "Yes"), direction = "<")
    auc_val <- as.numeric(auc(roc_obj))
    ci <- ci.auc(roc_obj)

    tibble(
      Outer_Fold   = outer_i,
      AUC          = auc_val,
      AUC_lo       = ci[1],
      AUC_up       = ci[3],
      Brier        = brier_class_vec(truth, pred_prob, event_level = "second"),
      Sensitivity  = sens_vec(truth, pred_class, event_level = "second"),
      Specificity  = spec_vec(truth, pred_class, event_level = "second"),
      Accuracy     = accuracy_vec(truth, pred_class, event_level = "second"),
      F1           = f_meas_vec(truth, pred_class, event_level = "second"),
      Kappa        = kap_vec(truth, pred_class, event_level = "second"),
      PPV          = ppv_vec(truth, pred_class, event_level = "second"),
      NPV          = npv_vec(truth, pred_class, event_level = "second"),
      BestParams   = paste(names(best_params)[1:3], collapse = "; ")
    )
  })

  if (nrow(outer_results) == 0) {
    cat(sprintf("    WARNING: No valid results for %s\n", model_name))
    return(NULL)
  }

  # Aggregate
  outer_results %>%
    summarise(
      AUC_mean      = mean(AUC),
      AUC_sd        = sd(AUC),
      AUC_lo        = mean(AUC_lo),
      AUC_up        = mean(AUC_up),
      Brier_mean    = mean(Brier),
      Sens_mean     = mean(Sensitivity),
      Spec_mean     = mean(Specificity),
      Accuracy_mean = mean(Accuracy),
      F1_mean       = mean(F1),
      Kappa_mean    = mean(Kappa),
      PPV_mean      = mean(PPV),
      NPV_mean      = mean(NPV),
      N_Folds       = n()
    ) %>%
    mutate(Model = model_name, N_Features = length(feat_set))
}

# ---- Run nested CV for Top 15 features (primary) ----
cat("\n--- Top 15 Features (primary) ---\n")
results_top15 <- map_dfr(names(model_registry), function(mn) {
  spec <- model_registry[[mn]]
  run_nested_cv(spec$model, spec$grid, feat_top15, spec$name)
})

# ---- Run nested CV for full features (sensitivity) ----
cat("\n--- Full Features (n=46, sensitivity) ---\n")
results_full <- map_dfr(names(model_registry), function(mn) {
  spec <- model_registry[[mn]]
  run_nested_cv(spec$model, spec$grid, feat_full, spec$name)
})

# Combine
results_top15 <- results_top15 %>% mutate(FeatureSet = "Top 15")
results_full <- results_full %>% mutate(FeatureSet = "Full (46)")

results_all <- bind_rows(results_top15, results_full)

cat("\n  Nested CV complete!\n")

# ============================================================
# 5. Results & Visualization
# ============================================================
cat("[5/6] Generating comparison tables and figures...\n")

# Save raw results
write_csv(results_all, file.path(tab_dir, "Table_NestedCV_Results.csv"))

# ---- Rank by AUC ----
rank_top15 <- results_top15 %>%
  arrange(desc(AUC_mean)) %>%
  mutate(Rank = row_number())

rank_full <- results_full %>%
  arrange(desc(AUC_mean)) %>%
  mutate(Rank = row_number())

cat("\n=== Top 15 Features — Nested CV Results ===\n")
print(rank_top15 %>% select(Rank, Model, AUC_mean, AUC_sd, Brier_mean, Sens_mean, Spec_mean, F1_mean), n = 20, width = 120)

cat("\n=== Full Features (46, Sensitivity) — Nested CV Results ===\n")
print(rank_full %>% select(Rank, Model, AUC_mean, AUC_sd, Brier_mean, Sens_mean, Spec_mean, F1_mean), n = 20, width = 120)

# ---- AUC Bar Chart (Top 15) ----
p_auc_top15 <- rank_top15 %>%
  mutate(Model = factor(Model, levels = rev(Model))) %>%
  ggplot(aes(x = AUC_mean, y = Model, fill = Model)) +
  geom_bar(stat = "identity", width = 0.7, alpha = 0.85) +
  geom_errorbarh(aes(xmin = AUC_mean - AUC_sd, xmax = AUC_mean + AUC_sd), height = 0.2) +
  geom_text(aes(label = sprintf("%.3f", AUC_mean)), hjust = -0.1, size = 3) +
  scale_fill_manual(values = ncolors, guide = "none") +
  scale_x_continuous(limits = c(0.5, 1.0), breaks = seq(0.5, 1, 0.1)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = ngrey, linewidth = 0.4) +
  labs(
    title = "Model Comparison: AUC (Nested CV, Outer 5-fold)",
    subtitle = sprintf("Top 15 features; SMOTE in inner CV"),
    x = "AUC (mean +/- SD)", y = NULL
  ) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_ModelComparison_AUC_Top15.png"),
       p_auc_top15, width = 10, height = 6, dpi = 300, bg = "white")

# ---- AUC Bar Chart (Full) ----
p_auc_full <- rank_full %>%
  mutate(Model = factor(Model, levels = rev(Model))) %>%
  ggplot(aes(x = AUC_mean, y = Model, fill = Model)) +
  geom_bar(stat = "identity", width = 0.7, alpha = 0.85) +
  geom_errorbarh(aes(xmin = AUC_mean - AUC_sd, xmax = AUC_mean + AUC_sd), height = 0.2) +
  geom_text(aes(label = sprintf("%.3f", AUC_mean)), hjust = -0.1, size = 3) +
  scale_fill_manual(values = ncolors, guide = "none") +
  scale_x_continuous(limits = c(0.5, 1.0), breaks = seq(0.5, 1, 0.1)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = ngrey, linewidth = 0.4) +
  labs(
    title = "Model Comparison: AUC (Nested CV, Outer 5-fold)",
    subtitle = sprintf("Full features (n=%d); SMOTE in inner CV", length(feat_full)),
    x = "AUC (mean +/- SD)", y = NULL
  ) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_ModelComparison_AUC_Full.png"),
       p_auc_full, width = 10, height = 6, dpi = 300, bg = "white")

# ---- Top 15 vs Full comparison ----
p_compare <- results_all %>%
  filter(Model %in% results_top15$Model) %>%
  mutate(Model = factor(Model, levels = rev(rank_top15$Model))) %>%
  ggplot(aes(x = AUC_mean, y = Model, color = FeatureSet, shape = FeatureSet)) +
  geom_point(size = 4, position = position_dodge(width = 0.5)) +
  geom_errorbarh(aes(xmin = AUC_mean - AUC_sd, xmax = AUC_mean + AUC_sd),
                  height = 0.15, position = position_dodge(width = 0.5)) +
  scale_color_manual(values = c("Top 15" = nblue, "Full (46)" = nred)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = ngrey, linewidth = 0.4) +
  scale_x_continuous(limits = c(0.45, NA)) +
  labs(
    title = "Top 15 vs Full (46) Feature Sets",
    subtitle = "Nested CV AUC comparison across 9 models",
    x = "AUC (mean +/- SD)", y = NULL, color = "Feature Set", shape = "Feature Set"
  ) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_ModelComparison_FeatureSetCompare.png"),
       p_compare, width = 10, height = 6, dpi = 300, bg = "white")

# ---- Heatmap: All metrics (Top 15) ----
metrics_heat <- rank_top15 %>%
  select(Model, AUC = AUC_mean, Sensitivity = Sens_mean,
         Specificity = Spec_mean, F1 = F1_mean, Kappa = Kappa_mean,
         Brier = Brier_mean) %>%
  pivot_longer(-Model, names_to = "Metric", values_to = "Value") %>%
  mutate(
    Metric = factor(Metric, levels = c("AUC", "Sensitivity", "Specificity", "F1", "Kappa", "Brier")),
    Model = factor(Model, levels = rev(rank_top15$Model))
  )

p_heat <- metrics_heat %>%
  ggplot(aes(x = Metric, y = Model, fill = Value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.3f", Value)), size = 3) +
  scale_fill_gradient2(low = ngrey, mid = "white", high = nblue, midpoint = 0.5) +
  labs(
    title = "Model Performance Heatmap (Top 15 Features)",
    subtitle = "Nested CV outer fold averages",
    x = NULL, y = NULL
  ) +
  theme_nature(10) +
  theme(legend.position = "none")

ggsave(file.path(fig_dir, "Figure_ModelComparison_Heatmap.png"),
       p_heat, width = 9, height = 6, dpi = 300, bg = "white")

# ============================================================
# 6. Best Model — Detailed Evaluation
# ============================================================
cat("[6/6] Detailed evaluation of best models...\n")

# Identify best model per feature set
best_top15 <- rank_top15 %>% slice_max(AUC_mean, n = 1) %>% pull(Model)
best_full  <- rank_full  %>% slice_max(AUC_mean, n = 1) %>% pull(Model)

cat(sprintf("  Best (Top 15): %s (AUC=%.3f)\n",
            best_top15, rank_top15$AUC_mean[rank_top15$Model == best_top15]))
cat(sprintf("  Best (Full):   %s (AUC=%.3f)\n",
            best_full, rank_full$AUC_mean[rank_full$Model == best_full]))

# ---- Final rankings table ----
final_ranking <- results_all %>%
  select(Model, FeatureSet, AUC_mean, AUC_sd, AUC_lo, AUC_up,
         Brier_mean, Sens_mean, Spec_mean, F1_mean, Kappa_mean,
         PPV_mean, NPV_mean, Accuracy_mean) %>%
  arrange(FeatureSet, desc(AUC_mean))

write_csv(final_ranking, file.path(tab_dir, "Table_FinalModelRanking.csv"))

# ---- Save all nested CV objects ----
saveRDS(results_all, file.path(out_dir, "nested_cv_results.rds"))
saveRDS(list(top15 = feat_top15, consensus = feat_consensus, full = feat_full),
        file.path(out_dir, "feature_sets.rds"))

# ============================================================
# Summary
# ============================================================
cat("\n========================================\n")
cat("Step 4: Nested CV + 9 Models — COMPLETE\n")
cat("========================================\n")
cat(sprintf("Models evaluated: %d\n", length(model_registry)))
cat(sprintf("Feature sets: 2 (Top 15=%d, Full=%d)\n",
            length(feat_top15), length(feat_full)))
cat(sprintf("Nested CV: %d outer x %d inner folds\n", n_outer, n_inner))
cat(sprintf("SMOTE: over_ratio=%.1f (inner CV only)\n", smote_over))
cat("\nBest per feature set:\n")
cat(sprintf("  Top 15: %s\n", best_top15))
cat(sprintf("  Full:   %s\n", best_full))
cat(sprintf("\nOutput: %d figures, %d tables\n",
            length(list.files(fig_dir, "\\.png$")),
            length(list.files(tab_dir, "\\.csv$"))))
cat("========================================\n")
