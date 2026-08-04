# ============================================================
# k=8 Full Pipeline: Nested CV -> 4D Eval -> SHAP -> Validation -> All Figures
# Method: EXACT replication of Steps 3-8 with k=8 features
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(tidymodels); library(themis)
library(glmnet); library(ranger); library(xgboost); library(rpart)
library(kknn); library(nnet); library(discrim); library(kernlab); library(C50)
library(randomForest); library(fastshap); library(shapviz)
library(pROC); library(yardstick); library(rms)
library(readxl); library(recipes)
library(ggplot2); library(patchwork)

out_dir  <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir  <- file.path(out_dir, "figure_k8")
tab_dir  <- file.path(out_dir, "table_k8")
dir.create(fig_dir, FALSE, TRUE); dir.create(tab_dir, FALSE, TRUE)

# ---- Style ----
nblue <- "#4472C4"; nred <- "#C00000"; ngreen <- "#548235"
norange <- "#ED7D31"; npurple <- "#7030A0"; ngrey <- "#7F7F7F"
ncolors9 <- c(nred, nblue, ngreen, norange, npurple, "#17BECF", "#E7298A", "#D4A800", ngrey)

tn <- function(bs = 10) {
  theme_classic(base_size = bs) +
    theme(plot.title = element_text(face = "bold", size = bs + 1, color = "black"),
          plot.subtitle = element_text(size = bs - 1, color = "grey40"),
          axis.title = element_text(size = bs, color = "black"),
          axis.text = element_text(size = bs - 1, color = "black"),
          axis.line = element_line(color = "black", linewidth = 0.4),
          legend.position = "bottom",
          panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
          panel.grid.minor = element_blank())
}

# ============================================================
# 1. Setup: k=8 features
# ============================================================
cat("===== k=8 Full Pipeline =====\n\n[1/8] Setup...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
feat_k8 <- c("total_ablation_time","ablation_number","tumor_pleura_distance_Far",
             "max_ablation_time","mean_power","max_power","cea","procalcitonin")
feat_k8 <- intersect(feat_k8, names(df))
cat(sprintf("  Features: %d, Samples: %d, Events: %d (%.1f%%)\n",
            length(feat_k8), nrow(df), sum(df$outcome_pneumothorax=="Yes"),
            mean(df$outcome_pneumothorax=="Yes")*100))

event_rate <- mean(df$outcome_pneumothorax == "Yes")
fmla <- as.formula(paste("outcome_pneumothorax ~", paste(feat_k8, collapse = " + ")))
rec_smote <- recipe(fmla, data = df) %>%
  step_smote(outcome_pneumothorax, over_ratio = 0.5, seed = 2026)

# ============================================================
# 2. 5x5 Nested CV — 9 models
# ============================================================
cat("[2/8] 5x5 Nested CV (9 models)...\n")

set.seed(2026)
outer_folds <- vfold_cv(df, v = 5, strata = outcome_pneumothorax)

models <- list(
  LR = logistic_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet") %>% set_mode("classification"),
  RF = rand_forest(mtry = tune(), trees = 500, min_n = tune()) %>% set_engine("ranger", probability = TRUE, seed = 2026) %>% set_mode("classification"),
  XGB = boost_tree(trees = 500, mtry = tune(), min_n = tune(), tree_depth = tune(), learn_rate = tune(), loss_reduction = tune()) %>% set_engine("xgboost", nthread = 4) %>% set_mode("classification"),
  DT = decision_tree(cost_complexity = tune(), tree_depth = tune(), min_n = tune()) %>% set_engine("rpart") %>% set_mode("classification"),
  KNN = nearest_neighbor(neighbors = tune(), weight_func = tune()) %>% set_engine("kknn") %>% set_mode("classification"),
  NNET = mlp(hidden_units = tune(), penalty = tune(), epochs = 150) %>% set_engine("nnet", trace = FALSE, MaxNWts = 5000) %>% set_mode("classification"),
  NB = naive_Bayes(smoothness = tune()) %>% set_engine("klaR") %>% set_mode("classification"),
  SVM = svm_rbf(cost = tune(), rbf_sigma = tune()) %>% set_engine("kernlab") %>% set_mode("classification"),
  C50 = boost_tree(trees = tune(), min_n = tune()) %>% set_engine("C5.0") %>% set_mode("classification")
)

grids <- list(
  LR  = crossing(penalty = 10^seq(-3, 0, len = 6), mixture = c(0, 0.5, 1)),
  RF  = crossing(mtry = c(2, 3, 4, 6, 8), min_n = c(5, 10, 20, 30)),
  XGB = grid_latin_hypercube(mtry(c(2, 8)), min_n(c(5, 30)), tree_depth(c(3, 8)), learn_rate(c(-3, -0.5)), loss_reduction(c(-6, 0)), size = 10),
  DT  = crossing(cost_complexity = 10^seq(-4, -1, len = 4), tree_depth = c(3, 6, 10), min_n = c(5, 15, 30)),
  KNN = crossing(neighbors = c(5, 10, 15, 20), weight_func = c("optimal", "triangular")),
  NNET = crossing(hidden_units = c(3, 5, 8, 12), penalty = 10^seq(-3, -0.5, len = 4)),
  NB  = tibble(smoothness = c(0.5, 1, 1.5, 2)),
  SVM = crossing(cost = 10^seq(-1, 2, len = 4), rbf_sigma = 10^seq(-2, 0, len = 3)),
  C50 = crossing(trees = c(10, 20, 50, 100), min_n = c(5, 15))
)

model_names <- c(LR = "Logistic Regression", RF = "Random Forest", XGB = "XGBoost",
  DT = "Decision Tree", KNN = "K-Nearest Neighbors", NNET = "Neural Network",
  NB = "Naive Bayes", SVM = "SVM (RBF)", C50 = "C5.0 Boosting")

all_preds <- list(); for (nm in names(models)) all_preds[[nm]] <- list()

for (outer_i in 1:5) {
  cat(sprintf("  Outer %d/5: ", outer_i))
  tr_idx <- outer_folds$splits[[outer_i]]$in_id
  te_idx <- setdiff(seq_len(nrow(df)), tr_idx)
  tr_df <- df[tr_idx, ]; te_df <- df[te_idx, ]
  inner_folds <- vfold_cv(tr_df, v = 5, strata = outcome_pneumothorax)
  rec <- recipe(fmla, data = tr_df) %>%
    step_smote(outcome_pneumothorax, over_ratio = 0.5, seed = 2026)

  for (nm in names(models)) {
    tryCatch({
      wf <- workflow() %>% add_recipe(rec) %>% add_model(models[[nm]])
      tuned <- tune_grid(wf, resamples = inner_folds, grids[[nm]],
        metrics = metric_set(roc_auc), control = control_grid(save_pred = FALSE, verbose = FALSE))
      best <- collect_metrics(tuned) %>% slice_max(mean, n = 1, with_ties = FALSE)
      if (nrow(best) == 0) { cat(sprintf("%s(fail) ", nm)); next }
      final_wf <- finalize_workflow(wf, best %>% select(-.metric, -.estimator, -mean, -n, -std_err, -.config))
      pred <- predict(fit(final_wf, tr_df), te_df, type = "prob")$.pred_Yes
      all_preds[[nm]][[outer_i]] <- tibble(truth = te_df$outcome_pneumothorax, pred = pred, fold = outer_i)
      cat(sprintf("%s ", nm))
    }, error = function(e) { cat(sprintf("%s(err) ", nm)) })
  }
  cat("\n")
}

combined <- map_dfr(names(all_preds), function(nm) bind_rows(all_preds[[nm]]) %>% mutate(Model = nm))
cat(sprintf("  Total predictions: %d\n", nrow(combined)))

# ============================================================
# 3. AUC + ROC from nested CV
# ============================================================
cat("[3/8] AUC + ROC from nested CV predictions...\n")

auc_tbl <- map_dfr(names(all_preds), function(nm) {
  sub <- combined %>% filter(Model == nm)
  r <- roc(sub$truth, sub$pred, levels = c("No", "Yes"), direction = "<")
  ci <- ci.auc(r, method = "delong")
  roc_df <- tibble(spec = r$specificities, sens = r$sensitivities) %>% arrange(spec) %>% mutate(FPR = 1 - spec)
  tibble(Model = nm, AUC = as.numeric(auc(r)), CI_low = ci[1], CI_high = ci[3], ROC = list(roc_df))
}) %>% arrange(desc(AUC))

cat("=== Nested CV AUC (k=8) ===\n")
auc_tbl %>% mutate(Name = model_names[Model]) %>% select(Name, AUC, CI_low, CI_high) %>% print(n = 20)
write_csv(auc_tbl %>% select(-ROC) %>% mutate(Model = model_names[Model]), file.path(tab_dir, "Table_AUC_k8.csv"))

# ROC_9models figure
p_roc9 <- ggplot() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey55", linewidth = 0.5)
for (i in 1:nrow(auc_tbl)) {
  p_roc9 <- p_roc9 + geom_line(data = auc_tbl$ROC[[i]], aes(FPR, sens), color = ncolors9[i], linewidth = 0.85)
}
p_roc9 <- p_roc9 +
  annotate("text", x = 0.62, y = seq(0.36, 0.02, len = nrow(auc_tbl)),
    label = sprintf("%s  AUC=%.3f (%.3f-%.3f)", model_names[auc_tbl$Model], auc_tbl$AUC, auc_tbl$CI_low, auc_tbl$CI_high),
    color = ncolors9[1:nrow(auc_tbl)], size = 2.7, hjust = 0) +
  coord_equal() + scale_x_continuous(breaks = seq(0, 1, 0.2)) + scale_y_continuous(breaks = seq(0, 1, 0.2)) +
  labs(title = "ROC Curves — 9 Models (k=8)", subtitle = sprintf("5x5 Nested CV pooled predictions; N=%d", nrow(df)),
       x = "1 - Specificity", y = "Sensitivity") + tn(11)
ggsave(file.path(fig_dir, "Figure_ROC_9models_k8.png"), p_roc9, w = 8.5, h = 8.5, dpi = 300, bg = "white")

# AUC bar chart
p_bar <- auc_tbl %>% mutate(Name = factor(model_names[Model], levels = rev(model_names[Model]))) %>%
  ggplot(aes(AUC, Name, fill = Name)) +
  geom_bar(stat = "identity", width = 0.7, alpha = 0.85) +
  geom_errorbarh(aes(xmin = CI_low, xmax = CI_high), height = 0.2) +
  geom_text(aes(label = sprintf("%.3f", AUC)), hjust = -0.1, size = 3.5) +
  scale_fill_manual(values = ncolors9, guide = "none") +
  scale_x_continuous(limits = c(0.5, 1.0), breaks = seq(0.5, 1, 0.1)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = ngrey, linewidth = 0.4) +
  labs(title = "Model AUC Comparison (k=8)", subtitle = "5x5 Nested CV; DeLong 95% CI",
       x = "AUC", y = NULL) + tn(10)
ggsave(file.path(fig_dir, "Figure_AUC_Bar_k8.png"), p_bar, w = 10, h = 6, dpi = 300, bg = "white")

# ============================================================
# 4. Four-Dimensional Evaluation (LR vs RF from CV preds)
# ============================================================
cat("[4/8] Four-Dimensional Evaluation...\n")

pred_lr <- combined %>% filter(Model == "LR"); pred_rf <- combined %>% filter(Model == "RF")

# ROC
roc_lr <- roc(pred_lr$truth, pred_lr$pred, levels = c("No","Yes"), direction = "<")
roc_rf <- roc(pred_rf$truth, pred_rf$pred, levels = c("No","Yes"), direction = "<")
delong_p <- roc.test(roc_rf, roc_lr, method = "delong")$p.value

roc_lr_df <- tibble(spec = roc_lr$specificities, sens = roc_lr$sensitivities) %>% arrange(spec) %>% mutate(FPR = 1 - spec)
roc_rf_df <- tibble(spec = roc_rf$specificities, sens = roc_rf$sensitivities) %>% arrange(spec) %>% mutate(FPR = 1 - spec)

p_roc2 <- ggplot() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_line(data = roc_lr_df, aes(FPR, sens), color = norange, linewidth = 0.9) +
  geom_line(data = roc_rf_df, aes(FPR, sens), color = nblue, linewidth = 0.9) +
  annotate("text", x = 0.62, y = 0.22, label = sprintf("LR  AUC=%.3f (%.3f-%.3f)", auc_tbl$AUC[auc_tbl$Model=="LR"], auc_tbl$CI_low[auc_tbl$Model=="LR"], auc_tbl$CI_high[auc_tbl$Model=="LR"]), color = norange, size = 3.5, hjust = 0) +
  annotate("text", x = 0.62, y = 0.14, label = sprintf("RF  AUC=%.3f (%.3f-%.3f)", auc_tbl$AUC[auc_tbl$Model=="RF"], auc_tbl$CI_low[auc_tbl$Model=="RF"], auc_tbl$CI_high[auc_tbl$Model=="RF"]), color = nblue, size = 3.5, hjust = 0) +
  annotate("text", x = 0.62, y = 0.06, label = sprintf("DeLong P=%.3f", delong_p), color = ngrey, size = 3, hjust = 0) +
  coord_equal() + labs(title = "A. ROC Curves", subtitle = sprintf("k=8; 5x5 Nested CV; N=%d", nrow(df)), x = "1 - Specificity", y = "Sensitivity") + tn(11) + theme(plot.title = element_text(hjust = 0, size = 11, face = "bold"))

# Calibration
calib_raw <- bind_rows(
  tibble(pred = pred_lr$pred, obs = as.numeric(pred_lr$truth == "Yes"), Model = "Logistic Regression"),
  tibble(pred = pred_rf$pred, obs = as.numeric(pred_rf$truth == "Yes"), Model = "Random Forest"))
calib_binned <- calib_raw %>%
  mutate(bin = cut(pred, breaks = seq(0, 1, 0.1), include.lowest = TRUE, labels = seq(0.05, 0.95, 0.1))) %>%
  group_by(Model, bin) %>% summarise(pred_m = mean(pred), obs_r = mean(obs), n = n(), .groups = "drop") %>% filter(!is.na(bin))

hl_test <- function(probs, obs, g = 10) {
  breaks <- unique(quantile(probs, probs = seq(0, 1, len = g + 1), na.rm = TRUE))
  if (length(breaks) < 3) return(tibble(P = NA))
  grps <- cut(probs, breaks = breaks, include.lowest = TRUE)
  df_hl <- tibble(g = grps, p = probs, o = as.numeric(obs == "Yes")) %>% group_by(g) %>% summarise(N = n(), Obs = sum(o), Exp = sum(p), .groups = "drop") %>% filter(N > 0)
  chi2 <- sum((df_hl$Obs - df_hl$Exp)^2 / (df_hl$Exp * (1 - df_hl$Exp / df_hl$N)))
  tibble(P = pchisq(chi2, nrow(df_hl) - 2, lower.tail = FALSE))
}
hl_lr <- hl_test(pred_lr$pred, pred_lr$truth); hl_rf <- hl_test(pred_rf$pred, pred_rf$truth)
brier_lr <- mean((pred_lr$pred - as.numeric(pred_lr$truth == "Yes"))^2)
brier_rf <- mean((pred_rf$pred - as.numeric(pred_rf$truth == "Yes"))^2)

p_cal <- ggplot(calib_binned, aes(pred_m, obs_r, color = Model)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_point(aes(size = n), alpha = 0.8) + geom_line(linewidth = 0.7) +
  geom_smooth(data = calib_raw, aes(pred, obs), method = "loess", se = TRUE, alpha = 0.15, linewidth = 0.5) +
  scale_color_manual(values = c("Logistic Regression" = norange, "Random Forest" = nblue)) +
  scale_size_continuous(range = c(2, 7), guide = "none") + coord_equal() +
  labs(title = "B. Calibration", subtitle = sprintf("RF HL P=%.3f | LR HL P=%.3f | RF Brier=%.3f", hl_rf$P, hl_lr$P, brier_rf), x = "Predicted", y = "Observed", color = NULL) + tn(11) + theme(plot.title = element_text(hjust = 0, size = 11, face = "bold"))

# DCA
dca_pt <- seq(0.01, 0.50, by = 0.01)
compute_nb <- function(probs, obs, pt) { pp <- probs >= pt; sum(pp & obs == "Yes")/length(obs) - sum(pp & obs == "No")/length(obs) * (pt/(1 - pt)) }
dca_df <- tibble(Threshold = rep(dca_pt, 3),
  NetBenefit = c(sapply(dca_pt, function(t) compute_nb(rep(1, nrow(df)), pred_lr$truth, t)),
                 sapply(dca_pt, function(t) compute_nb(pred_lr$pred, pred_lr$truth, t)),
                 sapply(dca_pt, function(t) compute_nb(pred_rf$pred, pred_rf$truth, t))),
  Strategy = rep(c("Treat All", "Logistic Regression", "Random Forest"), each = length(dca_pt)))
p_dca <- dca_df %>% ggplot(aes(Threshold, NetBenefit, color = Strategy, linetype = Strategy)) +
  geom_line(linewidth = 0.8) + scale_color_manual(values = c("Treat All" = ngrey, "Logistic Regression" = norange, "Random Forest" = nblue)) +
  scale_linetype_manual(values = c("Treat All" = "dotted", "Logistic Regression" = "solid", "Random Forest" = "solid")) +
  labs(title = "C. Decision Curve Analysis", subtitle = "Net benefit across risk thresholds", x = "Risk Threshold", y = "Net Benefit", color = NULL, linetype = NULL) + tn(11) + theme(plot.title = element_text(hjust = 0, size = 11, face = "bold"))

# NRI/IDI
event <- pred_lr$truth == "Yes"; non_event <- !event; n_ev <- sum(event); n_nev <- sum(non_event)
ev_up <- sum(pred_rf$pred[event] > pred_lr$pred[event]); ev_dn <- sum(pred_rf$pred[event] < pred_lr$pred[event])
nev_up <- sum(pred_rf$pred[non_event] > pred_lr$pred[non_event]); nev_dn <- sum(pred_rf$pred[non_event] < pred_lr$pred[non_event])
nri_val <- (ev_up - ev_dn)/n_ev - (nev_up - nev_dn)/n_nev
idi_val <- (mean(pred_rf$pred[event]) - mean(pred_lr$pred[event])) - (mean(pred_rf$pred[non_event]) - mean(pred_lr$pred[non_event]))
p_nri <- tibble(Metric = c("NRI","IDI"), Value = c(nri_val, idi_val)) %>%
  ggplot(aes(Value, Metric, fill = Metric)) + geom_bar(stat = "identity", width = 0.4, alpha = 0.85) +
  geom_text(aes(label = sprintf("%.4f", Value)), hjust = -0.1, size = 3.5) +
  scale_fill_manual(values = c("NRI" = ngreen, "IDI" = npurple), guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.3))) +
  labs(title = "D. Reclassification (LR->RF)", subtitle = sprintf("NRI=%.4f | IDI=%.4f", nri_val, idi_val), x = NULL, y = NULL) + tn(10) + theme(plot.title = element_text(hjust = 0, size = 11, face = "bold"))

p_4d <- (p_roc2 | p_cal) / (p_dca | p_nri) +
  plot_annotation(title = "Four-Dimensional Evaluation (k=8)", subtitle = sprintf("5x5 Nested CV pooled predictions; RF AUC=%.3f", auc_tbl$AUC[auc_tbl$Model=="RF"]),
    theme = theme(plot.title = element_text(face = "bold", size = 13)))
ggsave(file.path(fig_dir, "Figure_4D_Evaluation_k8.png"), p_4d, w = 14, h = 12, dpi = 300, bg = "white")

# ============================================================
# 5. SHAP Analysis (on final RF using all data)
# ============================================================
cat("[5/8] SHAP analysis...\n")

X_k8 <- df %>% select(all_of(feat_k8)); y_k8 <- df$outcome_pneumothorax
rf_final <- ranger(x = X_k8, y = y_k8, probability = TRUE, num.trees = 1000, mtry = 4, min.node.size = 10,
  class.weights = c("No" = 1, "Yes" = (1 - event_rate) / event_rate), importance = "permutation", seed = 2026)

pred_wrap <- function(object, newdata) predict(object, data = as.data.frame(newdata))$predictions[, "Yes"]
set.seed(2026); shap_idx <- sort(sample(nrow(df), 80))
shap_vals <- fastshap::explain(rf_final, X = as.data.frame(X_k8[shap_idx, ]), pred_wrapper = pred_wrap, nsim = 100)
shap_vals[is.na(shap_vals)] <- 0
shp <- shapviz(as.matrix(shap_vals), X = as.data.frame(X_k8[shap_idx, ]), baseline = mean(pred_wrap(rf_final, X_k8)))

shap_imp <- tibble(Feature = colnames(shap_vals), Mean_SHAP = colMeans(abs(shap_vals))) %>% arrange(desc(Mean_SHAP))
write_csv(shap_imp, file.path(tab_dir, "Table_SHAP_k8.csv"))

p_shap_imp <- shap_imp %>% mutate(Feature = factor(Feature, levels = rev(Feature))) %>%
  ggplot(aes(Mean_SHAP, Feature)) + geom_bar(stat = "identity", fill = npurple, alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.4f", Mean_SHAP)), hjust = -0.1, size = 3) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(title = "SHAP Feature Importance (k=8)", subtitle = sprintf("Mean |SHAP|; n=%d patients", length(shap_idx)), x = "Mean |SHAP|", y = NULL) + tn(10)
ggsave(file.path(fig_dir, "Figure_SHAP_Importance_k8.png"), p_shap_imp, w = 8, h = 4.5, dpi = 300, bg = "white")

p_beeswarm <- sv_importance(shp, kind = "beeswarm", show_numbers = TRUE, max_display = 8) +
  scale_color_gradient2(low = nblue, mid = "grey90", high = nred, midpoint = 0) +
  labs(title = "SHAP Bee Swarm (k=8)", subtitle = sprintf("%d patients", length(shap_idx)), x = "SHAP Value", y = NULL) + tn(10) + theme(legend.position = "right")
ggsave(file.path(fig_dir, "Figure_SHAP_BeeSwarm_k8.png"), p_beeswarm, w = 10, h = 5, dpi = 300, bg = "white")

p_shap_dir <- shap_imp %>% left_join(tibble(Feature = colnames(shap_vals), Mean_Raw = colMeans(shap_vals)), by = "Feature") %>%
  mutate(Dir = ifelse(Mean_Raw > 0, "Risk (+)", "Protective (-)"), Feature = factor(Feature, levels = rev(shap_imp$Feature))) %>%
  ggplot(aes(Mean_Raw, Feature, fill = Dir)) + geom_vline(xintercept = 0, linetype = "dashed", color = ngrey, linewidth = 0.4) +
  geom_bar(stat = "identity", width = 0.7, alpha = 0.85) + scale_fill_manual(values = c("Risk (+)" = nred, "Protective (-)" = nblue)) +
  labs(title = "SHAP Direction (k=8)", subtitle = "+ = risk-increasing; - = protective", x = "Mean SHAP", y = NULL, fill = NULL) + tn(10)
ggsave(file.path(fig_dir, "Figure_SHAP_Direction_k8.png"), p_shap_dir, w = 8, h = 4.5, dpi = 300, bg = "white")

# Waterfall for top 2 patients
rf_preds <- pred_wrap(rf_final, X_k8)
high_idx <- which.max(rf_preds[shap_idx]); low_idx <- which.min(rf_preds[shap_idx])
for (i in seq_along(c(high_idx, low_idx))) {
  rid <- c(high_idx, low_idx)[i]
  nm <- c("HighRisk", "LowRisk")[i]
  p_wf <- sv_waterfall(shp, row_id = rid, max_display = 8, fill_colors = c(nblue, nred)) +
    labs(title = paste("SHAP Waterfall:", nm), x = "SHAP Value", y = NULL) + tn(10)
  ggsave(file.path(fig_dir, sprintf("Figure_SHAP_Waterfall_%s_k8.png", nm)), p_wf, w = 9, h = 5, dpi = 300, bg = "white")
}

# ============================================================
# 6. Internal Bootstrap Validation
# ============================================================
cat("[6/8] Internal Bootstrap validation...\n")

n_boot <- 200
boot_res <- map_dfr(1:n_boot, function(b) {
  idx_in <- sample(nrow(X_k8), replace = TRUE); idx_oob <- setdiff(seq_len(nrow(X_k8)), unique(idx_in))
  if (length(idx_oob) < 10 || length(unique(y_k8[idx_in])) < 2) return(NULL)
  n_pos <- sum(y_k8[idx_in] == "Yes"); n_neg <- sum(y_k8[idx_in] == "No")
  rf_b <- ranger(x = X_k8[idx_in, , drop = FALSE], y = y_k8[idx_in], probability = TRUE, num.trees = 500, mtry = 4, min.node.size = 10,
    class.weights = c("No" = 1, "Yes" = (1 - n_pos/length(y_k8[idx_in])) / (n_pos/length(y_k8[idx_in]))), seed = b * 2026)
  pred_oob <- predict(rf_b, data = X_k8[idx_oob, , drop = FALSE])$predictions[, "Yes"]
  r_oob <- roc(y_k8[idx_oob], pred_oob, levels = c("No","Yes"), direction = "<")
  pred_app <- predict(rf_b, data = X_k8[idx_in, , drop = FALSE])$predictions[, "Yes"]
  r_app <- roc(y_k8[idx_in], pred_app, levels = c("No","Yes"), direction = "<")
  tibble(AUC_App = as.numeric(auc(r_app)), AUC_OOB = as.numeric(auc(r_oob)),
         Brier_OOB = mean((pred_oob - as.numeric(y_k8[idx_oob] == "Yes"))^2))
})
boot_auc <- mean(boot_res$AUC_OOB, na.rm = TRUE)
boot_auc_ci <- quantile(boot_res$AUC_OOB, c(0.025, 0.975), na.rm = TRUE)
cat(sprintf("  Bootstrap OOB AUC: %.3f (%.3f-%.3f)\n", boot_auc, boot_auc_ci[1], boot_auc_ci[2]))

# ============================================================
# 7. External Validation (B + C)
# ============================================================
cat("[7/8] External validation...\n")

recipe_oh <- readRDS(file.path(out_dir, "recipe_onehot.rds"))
recipe_z  <- readRDS(file.path(out_dir, "recipe_zscore.rds"))

prep_ext <- function(path, label) {
  raw <- read_excel(path)
  nm <- c("sex"="性别描述","age"="年龄","bmi"="BMI","smoking_history"="吸烟史","prior_ipsilateral_lung_rt"="既往同侧肺放疗史","prior_ipsilateral_lung_surgery"="既往同侧肺手术史","prior_chemotherapy"="既往化疗史","pulmonary_chemotherapy"="是否肺部化疗","tumor_location"="肿瘤位置","tumor_pleura_distance"="肿瘤与胸膜距离","fissure_involvement"="是否位于叶间裂","tumor_size_mm"="肿瘤大小","tumor_morphology"="肿瘤形态","metastatic_tumor"="是否转移瘤","tnm_stage"="肿瘤分期0-V","wbc"="白细胞","neutrophils"="中性粒细胞","lymphocytes"="淋巴细胞","monocytes"="单核细胞","eosinophils"="嗜酸性粒细胞","basophils"="嗜碱性粒细胞","hemoglobin"="血红蛋白","platelets"="血小板","albumin"="白蛋白","alt"="谷丙转氨酶","ast"="谷草转氨酶","ldh"="乳酸脱氢酶","fibrinogen"="纤维蛋白原","pt"="凝血酶原时间","d_dimer"="D-二聚体","procalcitonin"="降钙素原","cyfra21_1"="细胞角蛋白19片段","nse"="神经元特异性烯醇化酶","afp"="甲胎蛋白","cea"="癌胚抗原","scc"="鳞状抗原","ablation_type"="手术名称","ablation_number"="消融次数","mean_power"="平均功率","max_power"="最大功率","max_ablation_time"="单次最长消融时间","total_ablation_time"="总消融时间","pneumothorax_raw"="气胸","lung_compression"="肺压缩")
  df <- raw %>% rename(!!!nm)
  for (v in c("neutrophils","lymphocytes","monocytes","eosinophils","basophils","d_dimer","procalcitonin","cyfra21_1","nse","afp","cea","scc"))
    df[[v]] <- suppressWarnings(as.numeric(as.character(df[[v]])))
  loc <- c("右肺上叶"="RUL","右肺中叶"="RML","右肺下叶"="RLL","左肺上叶"="LUL","左肺下叶"="LLL")
  df$tumor_location <- sapply(str_trim(as.character(df$tumor_location)), function(x) if (x %in% names(loc)) loc[x] else if (x %in% c("RUL","RML","RLL","LUL","LLL")) x else "RUL")
  df$tumor_location <- factor(df$tumor_location, levels = c("LLL","LUL","RLL","RML","RUL"))
  df$ablation_type <- factor(ifelse(grepl("微波", as.character(df$ablation_type)), "Microwave", "Radiofrequency"), levels = c("Microwave","Radiofrequency"))
  for (v in c("smoking_history","prior_ipsilateral_lung_rt","prior_ipsilateral_lung_surgery","prior_chemotherapy","pulmonary_chemotherapy","fissure_involvement","metastatic_tumor"))
    df[[v]] <- factor(ifelse(str_trim(as.character(df[[v]])) %in% c("是","Yes"), "Yes", "No"), levels = c("No","Yes"))
  df$sex <- factor(ifelse(str_trim(as.character(df$sex)) == "男", "Male", "Female"), levels = c("Female","Male"))
  df$tumor_pleura_distance <- factor(ifelse(str_trim(as.character(df$tumor_pleura_distance)) == "近", "Near", "Far"), levels = c("Near","Far"))
  df$tnm_stage <- factor(str_trim(as.character(df$tnm_stage)), levels = c("I-II","III-IV"))
  mf <- c("实性"="Solid","部分实性"="Part-solid","非实性"="Non-solid")
  df$tumor_morphology <- factor(sapply(str_trim(as.character(df$tumor_morphology)), function(x) if (x %in% names(mf)) mf[x] else if (x %in% c("Solid","Part-solid","Non-solid")) x else "Solid"), levels = c("Non-solid","Part-solid","Solid"))
  pn <- str_trim(as.character(df$pneumothorax_raw)); lc <- str_trim(as.character(df$lung_compression))
  df$outcome_pneumothorax <- factor(ifelse(pn == "是" & lc == "大-中等量", "Yes", "No"), levels = c("No","Yes"))
  meds <- c(age=59,bmi=22.8,tumor_size_mm=12,wbc=5.78,neutrophils=3.32,lymphocytes=1.63,monocytes=0.45,eosinophils=0.13,basophils=0.03,hemoglobin=142,platelets=211,albumin=44.4,alt=21,ast=23,ldh=188,fibrinogen=3.22,pt=12.7,d_dimer=0.435,procalcitonin=0.07,cyfra21_1=2.67,nse=13.1,afp=3.24,cea=1.82,scc=0.9,ablation_number=2,mean_power=40,max_power=40,max_ablation_time=4,total_ablation_time=9)
  for (v in names(meds)) { if (v %in% names(df)) df[[v]][is.na(df[[v]])] <- meds[v] }
  modes <- c(sex="Female",smoking_history="Yes",prior_ipsilateral_lung_rt="No",prior_ipsilateral_lung_surgery="No",prior_chemotherapy="Yes",pulmonary_chemotherapy="No",tumor_location="RUL",tumor_pleura_distance="Far",fissure_involvement="No",tumor_morphology="Solid",metastatic_tumor="No",tnm_stage="III-IV",ablation_type="Microwave")
  for (v in names(modes)) { if (v %in% names(df) && is.factor(df[[v]])) df[[v]][is.na(df[[v]])] <- modes[v] }
  cat(sprintf("  [%s] N=%d, Events=%d (%.1f%%)\n", label, nrow(df), sum(df$outcome_pneumothorax=="Yes",na.rm=TRUE), mean(df$outcome_pneumothorax=="Yes",na.rm=TRUE)*100))
  df
}

eval_center <- function(df_proc, center_name) {
  for (v in names(df_proc)) { if (is.character(df_proc[[v]]) && !v %in% c("outcome_pneumothorax","pneumothorax_raw","lung_compression")) df_proc[[v]] <- suppressWarnings(as.numeric(df_proc[[v]])) }
  df_oh <- bake(recipe_oh, newdata = df_proc)
  for (v in setdiff(names(df_oh), "outcome_pneumothorax")) { if (!is.numeric(df_oh[[v]])) df_oh[[v]] <- suppressWarnings(as.numeric(as.character(df_oh[[v]]))) }
  df_z <- bake(recipe_z, newdata = df_oh)
  v <- !is.na(df_z$outcome_pneumothorax)
  X <- df_z[v, feat_k8, drop = FALSE]; X[is.na(X)] <- 0; y <- df_z$outcome_pneumothorax[v]
  pred <- predict(rf_final, data = as.data.frame(X))$predictions[, "Yes"]
  r <- roc(y, pred, levels = c("No","Yes"), direction = "<"); ci <- ci.auc(r, method = "delong")
  tibble(Center = center_name, N = nrow(X), Events = sum(y == "Yes"), AUC = as.numeric(auc(r)), AUC_lo = ci[1], AUC_hi = ci[3], Brier = mean((pred - as.numeric(y == "Yes"))^2), Pred = list(pred), Truth = list(y))
}

df_b <- prep_ext("C:/Users/Administrator/Desktop/B.xlsx", "Center B")
df_c <- prep_ext("C:/Users/Administrator/Desktop/C.xlsx", "Center C")
res_b <- eval_center(df_b, "Center B"); res_c <- eval_center(df_c, "Center C")
res_pool <- eval_center(bind_rows(df_b, df_c), "Pooled (B+C)")

pred_tr <- pred_wrap(rf_final, X_k8)
app_auc <- as.numeric(auc(roc(y_k8, pred_tr, levels = c("No","Yes"), direction = "<")))

val_res <- bind_rows(
  tibble(Center = "Training (Apparent)", N = nrow(X_k8), Events = sum(y_k8 == "Yes"), AUC = app_auc, AUC_lo = NA, AUC_hi = NA, Brier = mean((pred_tr - as.numeric(y_k8 == "Yes"))^2)),
  tibble(Center = "Training (Bootstrap OOB)", N = nrow(X_k8), Events = sum(y_k8 == "Yes"), AUC = boot_auc, AUC_lo = boot_auc_ci[1], AUC_hi = boot_auc_ci[2], Brier = mean(boot_res$Brier_OOB, na.rm = TRUE)),
  res_b %>% select(Center, N, Events, AUC, AUC_lo, AUC_hi, Brier),
  res_c %>% select(Center, N, Events, AUC, AUC_lo, AUC_hi, Brier),
  res_pool %>% select(Center, N, Events, AUC, AUC_lo, AUC_hi, Brier))
write_csv(val_res, file.path(tab_dir, "Table_Validation_k8.csv"))

cat("\n=== Validation Results (k=8) ===\n")
print(val_res %>% select(Center, N, AUC, AUC_lo, AUC_hi, Brier), n = 20)

# ============================================================
# 8. Validation Figures
# ============================================================
cat("[8/8] Validation figures...\n")

roc_to_df <- function(r) tibble(spec = r$specificities, sens = r$sensitivities) %>% arrange(spec) %>% mutate(FPR = 1 - spec)
roc_B <- roc(res_b$Truth[[1]], res_b$Pred[[1]], levels = c("No","Yes"), direction = "<")
roc_C <- roc(res_c$Truth[[1]], res_c$Pred[[1]], levels = c("No","Yes"), direction = "<")
roc_P <- roc(res_pool$Truth[[1]], res_pool$Pred[[1]], levels = c("No","Yes"), direction = "<")
roc_A <- roc(y_k8, pred_tr, levels = c("No","Yes"), direction = "<")

p_val_roc <- ggplot() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_line(data = roc_to_df(roc_A), aes(FPR, sens), color = ngrey, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_B), aes(FPR, sens), color = nblue, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_C), aes(FPR, sens), color = norange, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_P), aes(FPR, sens), color = nred, linewidth = 1.0) +
  annotate("text", x = 0.60, y = seq(0.32, 0.08, len = 4),
    label = c(sprintf("Training (A): AUC=%.3f", app_auc), sprintf("Center B: AUC=%.3f", res_b$AUC), sprintf("Center C: AUC=%.3f", res_c$AUC), sprintf("Pooled (B+C): AUC=%.3f", res_pool$AUC)),
    color = c(ngrey, nblue, norange, nred), size = 3.2, hjust = 0) +
  coord_equal() + labs(title = "ROC Curves — Internal + External Validation (k=8)", subtitle = sprintf("Bootstrap OOB AUC=%.3f (%.3f-%.3f)", boot_auc, boot_auc_ci[1], boot_auc_ci[2]), x = "1 - Specificity", y = "Sensitivity") + tn(11)
ggsave(file.path(fig_dir, "Figure_Validation_ROC_k8.png"), p_val_roc, w = 8, h = 7.5, dpi = 300, bg = "white")

# Calibration
cal_val <- bind_rows(
  tibble(pred = pred_tr, obs = as.numeric(y_k8 == "Yes"), Center = "Training (A)"),
  tibble(pred = res_b$Pred[[1]], obs = as.numeric(res_b$Truth[[1]] == "Yes"), Center = "Center B"),
  tibble(pred = res_c$Pred[[1]], obs = as.numeric(res_c$Truth[[1]] == "Yes"), Center = "Center C"),
  tibble(pred = res_pool$Pred[[1]], obs = as.numeric(res_pool$Truth[[1]] == "Yes"), Center = "Pooled (B+C)")) %>%
  mutate(bin = cut(pred, breaks = seq(0, 1, 0.1), include.lowest = TRUE, labels = seq(0.05, 0.95, 0.1))) %>%
  group_by(Center, bin) %>% summarise(pred_m = mean(pred), obs_r = mean(obs), n = n(), .groups = "drop") %>% filter(!is.na(bin))

p_val_cal <- ggplot(cal_val, aes(pred_m, obs_r, color = Center)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_point(aes(size = n), alpha = 0.8) + geom_line(linewidth = 0.7) +
  scale_color_manual(values = c("Training (A)" = ngrey, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred)) +
  scale_size_continuous(range = c(2, 8), guide = "none") + coord_equal() +
  labs(title = "Calibration — Internal + External (k=8)", x = "Predicted", y = "Observed", color = NULL) + tn(11)
ggsave(file.path(fig_dir, "Figure_Validation_Calibration_k8.png"), p_val_cal, w = 8, h = 7, dpi = 300, bg = "white")

# Forest
p_val_for <- val_res %>% filter(!is.na(AUC_lo)) %>%
  mutate(Center = factor(Center, levels = rev(c("Training (Bootstrap OOB)","Center B","Center C","Pooled (B+C)")))) %>%
  ggplot(aes(AUC, Center, color = Center)) + geom_point(size = 4) +
  geom_errorbarh(aes(xmin = AUC_lo, xmax = AUC_hi), height = 0.2, linewidth = 1) +
  geom_text(aes(label = sprintf("%.3f (%.3f-%.3f)", AUC, AUC_lo, AUC_hi)), hjust = -0.1, size = 3.2) +
  scale_color_manual(values = c("Training (Bootstrap OOB)" = npurple, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred), guide = "none") +
  scale_x_continuous(limits = c(0.72, 0.98), breaks = seq(0.75, 0.95, 0.05)) +
  labs(title = "AUC Forest Plot — Validation (k=8)", subtitle = "DeLong 95% CI", x = "AUC (95% CI)", y = NULL) + tn(11)
ggsave(file.path(fig_dir, "Figure_Validation_Forest_k8.png"), p_val_for, w = 10, h = 4.5, dpi = 300, bg = "white")

# Composite
p_val_comp <- (p_val_roc | p_val_cal) / p_val_for +
  plot_annotation(title = "External Validation (k=8)", subtitle = sprintf("Centers B (n=%d) + C (n=%d)", res_b$N, res_c$N),
    theme = theme(plot.title = element_text(face = "bold", size = 14)))
ggsave(file.path(fig_dir, "Figure_Validation_Composite_k8.png"), p_val_comp, w = 16, h = 12, dpi = 300, bg = "white")

# ============================================================
# Final Comparison: k=8 vs k=15
# ============================================================
cat("\n========================================\n")
cat("k=8 Full Pipeline — COMPLETE\n========================================\n")
cat(sprintf("Features: %d\n", length(feat_k8)))
cat(sprintf("Nested CV RF AUC: %.3f (%.3f-%.3f)\n", auc_tbl$AUC[auc_tbl$Model=="RF"], auc_tbl$CI_low[auc_tbl$Model=="RF"], auc_tbl$CI_high[auc_tbl$Model=="RF"]))
cat(sprintf("Bootstrap OOB AUC: %.3f (%.3f-%.3f)\n", boot_auc, boot_auc_ci[1], boot_auc_ci[2]))
cat(sprintf("Center B: %.3f | Center C: %.3f | Pooled: %.3f\n", res_b$AUC, res_c$AUC, res_pool$AUC))
cat(sprintf("Output: %s (%d figures), %s (%d tables)\n", fig_dir, length(list.files(fig_dir, "\\.png$")), tab_dir, length(list.files(tab_dir, "\\.csv$"))))
cat("========================================\n")
