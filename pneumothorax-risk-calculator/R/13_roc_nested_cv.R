# ============================================================
# ROC_9models from TRUE 5x5 Nested CV (Step 4 architecture)
# Outer 5-fold evaluation x Inner 5-fold tuning = unbiased AUC
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(tidymodels); library(themis)
library(glmnet); library(ranger); library(xgboost); library(rpart)
library(kknn); library(nnet); library(discrim); library(kernlab); library(C50)
library(pROC); library(ggplot2)

out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure"); dir.create(fig_dir, FALSE, TRUE)
tab_dir <- file.path(out_dir, "table")

ncolors9 <- c("#C00000","#4472C4","#548235","#ED7D31","#7030A0",
              "#17BECF","#E7298A","#D4A800","#7F7F7F")

theme_nature <- function(bs = 11) {
  theme_classic(base_size = bs) +
    theme(plot.title = element_text(face = "bold", size = bs + 2, color = "black"),
          plot.subtitle = element_text(size = bs, color = "grey40"),
          axis.title = element_text(size = bs, color = "black"),
          axis.text = element_text(size = bs - 1, color = "black"),
          axis.line = element_line(color = "black", linewidth = 0.5),
          panel.grid.major = element_line(color = "grey92", linewidth = 0.2),
          panel.grid.minor = element_blank())
}

# ============================================================
# 1. Load & Setup
# ============================================================
cat("===== ROC from 5x5 Nested CV =====\n\n[1/4] Setup...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
feat_top15 <- readRDS(file.path(out_dir, "shiny_app/features.rds"))
event_rate <- mean(df$outcome_pneumothorax == "Yes")
smote_ratio <- 0.5

cat(sprintf("  N=%d, Events=%d (%.1f%%)\n", nrow(df), sum(df$outcome_pneumothorax=="Yes"), event_rate*100))

fmla <- as.formula(paste("outcome_pneumothorax ~", paste(feat_top15, collapse = " + ")))

# Outer 5-fold CV (stratified)
set.seed(2026)
outer_folds <- vfold_cv(df, v = 5, strata = outcome_pneumothorax)

# ============================================================
# 2. Model Definitions (matching Step 4 exactly)
# ============================================================
cat("[2/4] Defining models...\n")

model_specs <- list(
  LR = logistic_reg(penalty = tune(), mixture = tune()) %>%
    set_engine("glmnet") %>% set_mode("classification"),
  RF = rand_forest(mtry = tune(), trees = 500, min_n = tune()) %>%
    set_engine("ranger", probability = TRUE, seed = 2026) %>% set_mode("classification"),
  XGB = boost_tree(trees = 500, mtry = tune(), min_n = tune(),
                   tree_depth = tune(), learn_rate = tune(), loss_reduction = tune()) %>%
    set_engine("xgboost", nthread = 4) %>% set_mode("classification"),
  DT = decision_tree(cost_complexity = tune(), tree_depth = tune(), min_n = tune()) %>%
    set_engine("rpart") %>% set_mode("classification"),
  KNN = nearest_neighbor(neighbors = tune(), weight_func = tune()) %>%
    set_engine("kknn") %>% set_mode("classification"),
  NNET = mlp(hidden_units = tune(), penalty = tune(), epochs = 150) %>%
    set_engine("nnet", trace = FALSE, MaxNWts = 5000) %>% set_mode("classification"),
  NB = naive_Bayes(smoothness = tune()) %>%
    set_engine("klaR") %>% set_mode("classification"),
  SVM = svm_rbf(cost = tune(), rbf_sigma = tune()) %>%
    set_engine("kernlab") %>% set_mode("classification"),
  C50 = boost_tree(trees = tune(), min_n = tune()) %>%
    set_engine("C5.0") %>% set_mode("classification")
)

# Tuning grids (matching Step 4)
grids <- list(
  LR  = crossing(penalty = 10^seq(-3, 0, len = 6), mixture = c(0, 0.5, 1)),
  RF  = crossing(mtry = c(2, 3, 4, 6, 8), min_n = c(5, 10, 20, 30)),
  XGB = grid_latin_hypercube(mtry(c(2, 10)), min_n(c(5, 30)), tree_depth(c(3, 8)),
                              learn_rate(c(-3, -0.5)), loss_reduction(c(-6, 0)), size = 12),
  DT  = crossing(cost_complexity = 10^seq(-4, -1, len = 5), tree_depth = c(3, 6, 10, 15),
                  min_n = c(5, 15, 30)),
  KNN = crossing(neighbors = c(5, 10, 15, 20), weight_func = c("optimal", "triangular")),
  NNET = crossing(hidden_units = c(3, 5, 8, 12), penalty = 10^seq(-3, -0.5, len = 4)),
  NB  = tibble(smoothness = c(0.5, 1, 1.5, 2)),
  SVM = crossing(cost = 10^seq(-1, 2, len = 4), rbf_sigma = 10^seq(-2, 0, len = 3)),
  C50 = crossing(trees = c(10, 20, 50, 100), min_n = c(5, 15))
)

model_names <- c(LR = "Logistic Regression", RF = "Random Forest", XGB = "XGBoost",
  DT = "Decision Tree", KNN = "K-Nearest Neighbors", NNET = "Neural Network",
  NB = "Naive Bayes", SVM = "SVM (RBF)", C50 = "C5.0 Boosting")

# ============================================================
# 3. Nested CV — Save ALL outer-fold predictions
# ============================================================
cat("[3/4] 5x5 Nested CV (outer=5, inner=5)...\n")

all_preds <- list()
for (nm in names(model_specs)) all_preds[[nm]] <- list()

for (outer_i in 1:5) {
  cat(sprintf("  Outer %d/5: ", outer_i))

  train_idx <- outer_folds$splits[[outer_i]]$in_id
  test_idx  <- setdiff(seq_len(nrow(df)), train_idx)
  tr_df <- df[train_idx, ]; te_df <- df[test_idx, ]

  inner_folds <- vfold_cv(tr_df, v = 5, strata = outcome_pneumothorax)
  rec <- recipe(fmla, data = tr_df) %>%
    step_smote(outcome_pneumothorax, over_ratio = smote_ratio, seed = 2026)

  for (nm in names(model_specs)) {
    tryCatch({
      wf <- workflow() %>% add_recipe(rec) %>% add_model(model_specs[[nm]])
      tuned <- tune_grid(wf, resamples = inner_folds, grids[[nm]],
        metrics = metric_set(roc_auc),
        control = control_grid(save_pred = FALSE, verbose = FALSE))

      best <- collect_metrics(tuned) %>%
        slice_max(mean, n = 1, with_ties = FALSE)
      if (nrow(best) == 0) { cat(sprintf("%s(fail) ", nm)); next }

      final_wf <- finalize_workflow(wf,
        best %>% select(-.metric, -.estimator, -mean, -n, -std_err, -.config))
      final_fit <- fit(final_wf, tr_df)
      pred <- predict(final_fit, te_df, type = "prob")$.pred_Yes

      all_preds[[nm]][[outer_i]] <- tibble(
        truth = te_df$outcome_pneumothorax, pred = pred, fold = outer_i)
      cat(sprintf("%s ", nm))
    }, error = function(e) { cat(sprintf("%s(err) ", nm)) })
  }
  cat("\n")
}

# Combine all outer-fold predictions per model
combined <- map_dfr(names(all_preds), function(nm) {
  bind_rows(all_preds[[nm]]) %>% mutate(Model = nm)
})
cat(sprintf("  Total predictions: %d\n", nrow(combined)))

# ============================================================
# 4. AUC + ROC Curve
# ============================================================
cat("[4/4] Computing AUC + plotting...\n")

# Compute AUC from pooled outer-fold predictions
roc_tbl <- map_dfr(names(all_preds), function(nm) {
  sub <- combined %>% filter(Model == nm)
  r <- roc(sub$truth, sub$pred, levels = c("No", "Yes"), direction = "<")
  ci <- ci.auc(r, method = "delong")
  roc_df <- tibble(spec = r$specificities, sens = r$sensitivities) %>%
    arrange(spec) %>% mutate(FPR = 1 - spec)
  tibble(Model = nm, AUC = as.numeric(auc(r)), CI_low = ci[1], CI_high = ci[3],
         ROC = list(roc_df))
}) %>% arrange(desc(AUC))

cat("\n=== Nested CV AUC (5x5, pooled outer predictions) ===\n")
roc_tbl %>% mutate(Model_full = model_names[Model]) %>%
  select(Model_full, AUC, CI_low, CI_high) %>% print(n = 20)

write_csv(roc_tbl %>% select(-ROC) %>% mutate(Model = model_names[Model]),
          file.path(tab_dir, "Table_NestedCV_AUC_9models.csv"))

# ---- ROC Plot ----
p <- ggplot() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey55", linewidth = 0.5)

for (i in 1:nrow(roc_tbl)) {
  p <- p + geom_line(data = roc_tbl$ROC[[i]], aes(FPR, sens),
                      color = ncolors9[i], linewidth = 0.85)
}

ann_text <- roc_tbl %>%
  mutate(txt = sprintf("%s  AUC=%.3f (%.3f–%.3f)",
                        model_names[Model], AUC, CI_low, CI_high))

p <- p +
  annotate("text", x = 0.62, y = seq(0.36, 0.02, length.out = nrow(roc_tbl)),
           label = ann_text$txt, color = ncolors9[1:nrow(roc_tbl)],
           size = 2.7, hjust = 0) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_x_continuous(breaks = seq(0, 1, 0.2)) +
  scale_y_continuous(breaks = seq(0, 1, 0.2)) +
  labs(title = "ROC Curves — 9 Machine Learning Models",
       subtitle = sprintf("Nested 5x5 CV pooled outer predictions; Top 15 features; N=%d (Events=%.0f, %.1f%%)",
                          nrow(df), sum(df$outcome_pneumothorax=="Yes"), event_rate*100),
       x = "1 – Specificity (False Positive Rate)",
       y = "Sensitivity (True Positive Rate)") +
  theme_nature(11)

ggsave(file.path(fig_dir, "Figure_ROC_9models.png"), p, w = 8.5, h = 8.5, dpi = 300, bg = "white")
ggsave(file.path(fig_dir, "Figure_ROC_9models_compact.png"), p, w = 7, h = 7, dpi = 300, bg = "white")

cat("\nFigure saved: Figure_ROC_9models.png\n")
cat("========================================\n")
cat("AUC source: 5x5 nested CV pooled outer predictions\n")
cat("These AUC values should match Step 4 results.\n")
cat("========================================\n")
