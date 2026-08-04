# ============================================================
# Step 3: Feature Selection — RFE + LASSO Dual-Path
# - RFE (Recursive Feature Elimination) with Random Forest + 10-fold CV
# - LASSO regression with 10-fold CV
# - Consensus feature set for clinical parsimony
# ============================================================
rm(list = ls())
set.seed(2026)

library(tidyverse)
library(tidymodels)
library(glmnet)
library(ranger)
library(pROC)
library(ggplot2)
library(patchwork)

# ---- Paths ----
out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
tab_dir <- file.path(out_dir, "table")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

# Nature palette
nblue   <- "#4472C4"; nred    <- "#C00000"
ngreen  <- "#548235"; norange <- "#ED7D31"
npurple <- "#7030A0"; ngrey   <- "#7F7F7F"
ncolors <- c(nblue, nred, ngreen, norange, npurple, ngrey)

theme_nature <- function(bs = 10) {
  theme_classic(base_size = bs) +
    theme(
      plot.title       = element_text(face = "bold", size = bs + 1, color = "black"),
      plot.subtitle    = element_text(size = bs - 1, color = "grey40"),
      axis.title       = element_text(size = bs, color = "black"),
      axis.text        = element_text(size = bs - 1, color = "black"),
      axis.line        = element_line(color = "black", linewidth = 0.4),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      legend.position  = "bottom",
      panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", color = "grey80"),
      strip.text       = element_text(size = bs - 1, face = "bold"),
      plot.margin      = margin(12, 12, 8, 8)
    )
}

# ============================================================
# 1. Load Data & Setup
# ============================================================
cat("===== Step 3: Feature Selection (RFE + LASSO) =====\n\n")
cat("[1/5] Loading data and setting up CV...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
outcome_var <- "outcome_pneumothorax"

# Create binary numeric outcome for glmnet
y <- ifelse(df[[outcome_var]] == "Yes", 1, 0)

# Feature matrix (numeric only, glmnet requires matrix)
X_mat <- df %>%
  select(-all_of(outcome_var)) %>%
  as.matrix()

feature_names <- colnames(X_mat)
n_features <- length(feature_names)

cat(sprintf("  Samples: %d\n", nrow(df)))
cat(sprintf("  Features: %d\n", n_features))
cat(sprintf("  Prevalence: %.1f%% (n=%d)\n", mean(y) * 100, sum(y)))

# 10-fold CV indices
nfolds <- 10
fold_ids <- sample(rep(1:nfolds, length.out = nrow(df)))

# ============================================================
# 2. LASSO Regression with 10-fold CV
# ============================================================
cat("[2/5] LASSO regression (glmnet, 10-fold CV)...\n")

# Class weights for imbalance
cw <- ifelse(y == 1, (1 - mean(y)) / mean(y), 1)

# Run cv.glmnet
cv_lasso <- cv.glmnet(
  X_mat, y,
  family     = "binomial",
  alpha      = 1,
  nfolds     = 10,
  weights    = cw,
  type.measure = "auc",
  seed       = 2026
)

# Extract coefficients at lambda.min and lambda.1se
coef_min <- coef(cv_lasso, s = "lambda.min")
coef_1se <- coef(cv_lasso, s = "lambda.1se")

# Identify selected features
lasso_selected_min <- rownames(coef_min)[which(coef_min[, 1] != 0)][-1]  # exclude intercept
lasso_selected_1se <- rownames(coef_1se)[which(coef_1se[, 1] != 0)][-1]

cat(sprintf("  LASSO (lambda.min): %d features selected\n", length(lasso_selected_min)))
cat(sprintf("  LASSO (lambda.1se): %d features selected\n", length(lasso_selected_1se)))

# Use lambda.min for clinically useful feature set (lambda.1se too conservative)
# Report both; primary = lambda.min
cat(sprintf("  Using lambda.min (%d features) as primary LASSO set\n", length(lasso_selected_min)))
lasso_selected <- lasso_selected_min

# All LASSO coefficients (for importance ranking)
lasso_coef_df <- tibble(
  Feature    = rownames(coef_min)[-1],
  Coefficient = coef_min[, 1][-1]
) %>%
  filter(Coefficient != 0) %>%
  mutate(
    AbsCoef   = abs(Coefficient),
    Direction = ifelse(Coefficient > 0, "Risk", "Protective")
  ) %>%
  arrange(desc(AbsCoef))

write_csv(lasso_coef_df, file.path(tab_dir, "Table_LASSO_Coefficients.csv"))

# ---- LASSO Path Plot ----
# Extract full path for visualization
lasso_full <- glmnet(X_mat, y, family = "binomial", alpha = 1, weights = cw)

# Prepare path data
coef_path <- as.matrix(coef(lasso_full))
coef_path_long <- coef_path[-1, ] %>%
  as.data.frame() %>%
  mutate(Feature = rownames(.)) %>%
  pivot_longer(-Feature, names_to = "Step", values_to = "Coefficient") %>%
  mutate(
    Step = as.numeric(str_remove(Step, "s")),
    Lambda = rep(lasso_full$lambda, each = n_features)
  )

# Highlight selected features
coef_path_long <- coef_path_long %>%
  mutate(Selected = Feature %in% lasso_selected)

# Top LASSO features for labeling
top_lasso <- lasso_coef_df %>% slice_max(AbsCoef, n = 15) %>% pull(Feature)

p_lasso_path <- coef_path_long %>%
  filter(Feature %in% top_lasso) %>%
  ggplot(aes(x = log(Lambda), y = Coefficient, color = Feature, group = Feature)) +
  geom_line(linewidth = 0.5) +
  geom_vline(xintercept = log(cv_lasso$lambda.min), linetype = "dashed",
             color = ngrey, linewidth = 0.5, alpha = 0.7) +
  geom_vline(xintercept = log(cv_lasso$lambda.1se), linetype = "dashed",
             color = nred, linewidth = 0.5, alpha = 0.7) +
  annotate("text", x = log(cv_lasso$lambda.min), y = max(coef_path_long$Coefficient) * 0.9,
           label = "lambda.min", color = ngrey, size = 3, hjust = -0.1) +
  annotate("text", x = log(cv_lasso$lambda.1se), y = max(coef_path_long$Coefficient) * 0.75,
           label = "lambda.1se", color = nred, size = 3, hjust = -0.1) +
  scale_color_manual(values = rep(ncolors, length.out = length(top_lasso))) +
  labs(
    title = "LASSO Coefficient Path",
    subtitle = sprintf("Top %d features; lambda.1se selects %d features", length(top_lasso), length(lasso_selected)),
    x = expression(log(lambda)), y = "Coefficient", color = NULL
  ) +
  theme_nature(9) +
  theme(legend.position = "right", legend.text = element_text(size = 7))

# ---- LASSO CV Curve ----
cv_lasso_df <- tibble(
  log_lambda = log(cv_lasso$lambda),
  AUC        = cv_lasso$cvm,
  AUC_lo     = cv_lasso$cvlo,
  AUC_up     = cv_lasso$cvup,
  nzero      = cv_lasso$nzero
)

p_lasso_cv <- ggplot(cv_lasso_df, aes(x = log_lambda, y = AUC)) +
  geom_ribbon(aes(ymin = AUC_lo, ymax = AUC_up), alpha = 0.15, fill = nblue) +
  geom_line(color = nblue, linewidth = 0.7) +
  geom_vline(xintercept = log(cv_lasso$lambda.min), linetype = "dashed",
             color = ngrey, linewidth = 0.5) +
  geom_vline(xintercept = log(cv_lasso$lambda.1se), linetype = "dashed",
             color = nred, linewidth = 0.5) +
  geom_point(aes(x = log(cv_lasso$lambda.min), y = cv_lasso$cvm[which(cv_lasso$lambda == cv_lasso$lambda.min)]),
             color = ngrey, size = 2) +
  geom_point(aes(x = log(cv_lasso$lambda.1se), y = cv_lasso$cvm[which(cv_lasso$lambda == cv_lasso$lambda.1se)]),
             color = nred, size = 2) +
  labs(
    title = "LASSO Cross-Validation (10-fold)",
    subtitle = sprintf("Optimal AUC=%.3f (lambda.1se), %d features",
                       max(cv_lasso$cvm[which(cv_lasso$lambda == cv_lasso$lambda.1se)]),
                       cv_lasso$nzero[which(cv_lasso$lambda == cv_lasso$lambda.1se)]),
    x = expression(log(lambda)), y = "AUC"
  ) +
  theme_nature(9)

p_lasso_combined <- p_lasso_cv / p_lasso_path +
  plot_annotation(
    title = "LASSO Feature Selection",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggsave(file.path(fig_dir, "Figure_LASSO_Selection.png"),
       p_lasso_combined, width = 11, height = 12, dpi = 300, bg = "white")

cat(sprintf("  LASSO selected: %d features\n", length(lasso_selected)))

# ============================================================
# 3. RFE with Random Forest + 10-fold CV
# ============================================================
cat("[3/5] RFE with Random Forest (10-fold CV)...\n")

# RFE algorithm:
# 1. Train RF on all features → get importance
# 2. Remove least important feature
# 3. Repeat until 1 feature remains
# 4. Use 10-fold CV to evaluate each subset size

# RF importance ranking via permutation on full data
rf_full <- ranger(
  x = as.data.frame(X_mat),
  y = factor(y, levels = c(0, 1), labels = c("No", "Yes")),
  importance      = "permutation",
  num.trees        = 1000,
  min.node.size    = 10,
  probability      = TRUE,
  class.weights    = c("No" = 1, "Yes" = (1 - mean(y)) / mean(y)),
  seed             = 2026
)

rf_imp <- tibble(
  Feature    = names(rf_full$variable.importance),
  Importance = rf_full$variable.importance
) %>%
  arrange(desc(Importance))

# Feature ranking by importance
feature_rank <- rf_imp$Feature

# ---- RFE with 10-fold CV ----
# Evaluate subsets of sizes: 1, 2, 3, ... up to all features
subset_sizes <- unique(c(
  seq(1, min(15, n_features)),
  seq(16, min(30, n_features), by = 2),
  seq(32, n_features, by = 3)
))
subset_sizes <- subset_sizes[subset_sizes >= 1 & subset_sizes <= n_features]

rfe_results <- map_dfr(subset_sizes, function(k) {
  # Top k features
  top_k <- feature_rank[1:k]

  # 10-fold CV AUC
  fold_aucs <- sapply(1:nfolds, function(f) {
    idx_train <- which(fold_ids != f)
    idx_test  <- which(fold_ids == f)

    X_tr <- X_mat[idx_train, top_k, drop = FALSE]
    y_tr <- factor(y[idx_train], levels = c(0, 1), labels = c("No", "Yes"))
    X_te <- X_mat[idx_test, top_k, drop = FALSE]
    y_te <- factor(y[idx_test], levels = c(0, 1), labels = c("No", "Yes"))

    rf_cv <- ranger(
      x = as.data.frame(X_tr),
      y = y_tr,
      probability   = TRUE,
      num.trees     = 500,
      min.node.size = 10,
      class.weights = c("No" = 1, "Yes" = (1 - mean(y_tr == "Yes")) / mean(y_tr == "Yes")),
      seed          = f * 2026
    )
    pred <- predict(rf_cv, as.data.frame(X_te))$predictions[, "Yes"]
    as.numeric(auc(y_te, pred, levels = c("No", "Yes"), direction = "<"))
  })

  tibble(
    N_Features = k,
    AUC_mean   = mean(fold_aucs),
    AUC_sd     = sd(fold_aucs),
    AUC_se     = sd(fold_aucs) / sqrt(nfolds),
    AUC_lo     = AUC_mean - AUC_se,
    AUC_up     = AUC_mean + AUC_se
  )
})

# Optimal k: maximum AUC
best_k <- rfe_results$N_Features[which.max(rfe_results$AUC_mean)]
cat(sprintf("  RFE optimal k: %d features (AUC=%.4f)\n", best_k, max(rfe_results$AUC_mean)))

# ---- Also find "parsimonious k": smallest k within 1 SE of best ----
best_auc <- max(rfe_results$AUC_mean)
best_se  <- rfe_results$AUC_se[which.max(rfe_results$AUC_mean)]
auc_threshold <- best_auc - best_se

parsimonious_k <- rfe_results %>%
  filter(AUC_mean >= auc_threshold) %>%
  slice_min(N_Features, n = 1)

cat(sprintf("  RFE parsimonious k (1-SE): %d features (AUC=%.4f)\n",
            parsimonious_k$N_Features, parsimonious_k$AUC_mean))

rfe_selected <- feature_rank[1:parsimonious_k$N_Features]

# RF importance ranking
write_csv(rf_imp, file.path(tab_dir, "Table_RF_Importance.csv"))
write_csv(rfe_results, file.path(tab_dir, "Table_RFE_CVResults.csv"))

# ---- RFE Profile Plot ----
p_rfe <- ggplot(rfe_results, aes(x = N_Features, y = AUC_mean)) +
  geom_ribbon(aes(ymin = AUC_lo, ymax = AUC_up), alpha = 0.15, fill = ngreen) +
  geom_line(color = ngreen, linewidth = 0.8) +
  geom_point(size = 1.5, color = ngreen) +
  # Best point
  geom_point(data = rfe_results %>% filter(N_Features == best_k),
             aes(N_Features, AUC_mean), color = nred, size = 3, shape = 18) +
  geom_vline(xintercept = best_k, linetype = "dashed", color = ngrey, linewidth = 0.5) +
  geom_vline(xintercept = parsimonious_k$N_Features, linetype = "dotted",
             color = nblue, linewidth = 0.5) +
  annotate("text", x = best_k + 2, y = best_auc, label = sprintf("Optimal k=%d", best_k),
           color = nred, size = 3.5, hjust = 0) +
  annotate("text", x = parsimonious_k$N_Features + 2, y = parsimonious_k$AUC_mean - 0.008,
           label = sprintf("1-SE k=%d", parsimonious_k$N_Features),
           color = nblue, size = 3.5, hjust = 0) +
  scale_x_continuous(breaks = seq(0, n_features, by = 5)) +
  labs(
    title = "RFE Profile: AUC vs Number of Features",
    subtitle = sprintf("10-fold CV; Random Forest base learner; optimal k=%d, 1-SE k=%d",
                       best_k, parsimonious_k$N_Features),
    x = "Number of Features", y = "AUC (10-fold CV)"
  ) +
  theme_nature(10)

# ---- RF Importance Barplot ----
top30_rf <- rf_imp %>% slice_max(Importance, n = 30)

p_rf_imp <- top30_rf %>%
  mutate(Feature = factor(Feature, levels = rev(Feature))) %>%
  ggplot(aes(x = Importance, y = Feature)) +
  geom_bar(stat = "identity", fill = ngreen, alpha = 0.8, width = 0.7) +
  geom_vline(xintercept = 0, linewidth = 0.3) +
  labs(
    title = "Random Forest Variable Importance (Permutation)",
    subtitle = sprintf("Top 30 features; full training set"),
    x = "Mean Decrease in Accuracy", y = NULL
  ) +
  theme_nature(9)

p_rfe_combined <- p_rfe / p_rf_imp +
  plot_layout(heights = c(1, 1.5)) +
  plot_annotation(
    title = "Recursive Feature Elimination (RFE) with Random Forest",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggsave(file.path(fig_dir, "Figure_RFE_Selection.png"),
       p_rfe_combined, width = 11, height = 13, dpi = 300, bg = "white")

# ---- Cumulative Importance Plot ----
rf_imp_cum <- rf_imp %>%
  mutate(
    CumSum = cumsum(Importance) / sum(Importance),
    Rank   = row_number()
  )

p_cum <- ggplot(rf_imp_cum, aes(x = Rank, y = CumSum)) +
  geom_area(fill = ngreen, alpha = 0.3) +
  geom_line(color = ngreen, linewidth = 0.8) +
  geom_hline(yintercept = c(0.5, 0.8, 0.9, 0.95), linetype = "dashed",
             color = ngrey, linewidth = 0.3) +
  geom_vline(xintercept = parsimonious_k$N_Features, color = nred, linewidth = 0.6) +
  annotate("text", x = parsimonious_k$N_Features + 2, y = 0.2,
           label = sprintf("k=%d (%.0f%%)", parsimonious_k$N_Features,
                           rf_imp_cum$CumSum[parsimonious_k$N_Features] * 100),
           color = nred, size = 3.5, hjust = 0) +
  scale_y_continuous(labels = scales::percent, breaks = seq(0, 1, 0.2)) +
  labs(
    title = "Cumulative Importance of RF Features",
    subtitle = sprintf("Top %d features capture %.0f%% of total importance",
                       parsimonious_k$N_Features,
                       rf_imp_cum$CumSum[parsimonious_k$N_Features] * 100),
    x = "Feature Rank", y = "Cumulative Importance"
  ) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_RF_CumulativeImportance.png"),
       p_cum, width = 9, height = 5.5, dpi = 300, bg = "white")

# ============================================================
# 4. Consensus Features
# ============================================================
cat("[4/5] Building consensus feature set...\n")

# Intersection and union
consensus_intersect <- intersect(lasso_selected, rfe_selected)
consensus_union     <- union(lasso_selected, rfe_selected)
lasso_only          <- setdiff(lasso_selected, rfe_selected)
rfe_only            <- setdiff(rfe_selected, lasso_selected)

cat(sprintf("  LASSO selected:        %d features\n", length(lasso_selected)))
cat(sprintf("  RFE selected:          %d features\n", length(rfe_selected)))
cat(sprintf("  Consensus (intersection): %d features\n", length(consensus_intersect)))
cat(sprintf("  Combined (union):        %d features\n", length(consensus_union)))

# Consensus feature details
consensus_df <- bind_rows(
  tibble(Feature = lasso_selected, LASSO = TRUE, RFE = Feature %in% rfe_selected),
  tibble(Feature = rfe_selected, LASSO = Feature %in% lasso_selected, RFE = TRUE)
) %>%
  distinct(Feature, .keep_all = FALSE) %>%
  mutate(
    LASSO = Feature %in% lasso_selected,
    RFE   = Feature %in% rfe_selected,
    Both  = LASSO & RFE
  ) %>%
  left_join(rf_imp %>% rename(RF_Importance = Importance), by = "Feature") %>%
  left_join(
    lasso_coef_df %>% select(Feature, LASSO_Coefficient = Coefficient, Direction),
    by = "Feature"
  ) %>%
  arrange(desc(Both), desc(RF_Importance))

write_csv(consensus_df, file.path(tab_dir, "Table_ConsensusFeatures.csv"))

# ---- Feature Overlap Visualization ----
# UpSet-style or Venn-like bar chart
overlap_summary <- tibble(
  Selection = c("LASSO Only", "RFE Only", "Both (Consensus)"),
  N         = c(length(lasso_only), length(rfe_only), length(consensus_intersect)),
  Features  = c(
    paste(lasso_only, collapse = "; "),
    paste(rfe_only, collapse = "; "),
    paste(consensus_intersect, collapse = "; ")
  )
)

p_overlap <- overlap_summary %>%
  mutate(Selection = factor(Selection, levels = c("LASSO Only", "Both (Consensus)", "RFE Only"))) %>%
  ggplot(aes(x = Selection, y = N, fill = Selection)) +
  geom_bar(stat = "identity", width = 0.5, alpha = 0.85) +
  geom_text(aes(label = N), vjust = -0.3, size = 4, fontface = "bold") +
  scale_fill_manual(values = c("LASSO Only" = norange, "RFE Only" = ngreen,
                                "Both (Consensus)" = nblue), guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "Feature Selection Overlap: LASSO vs RFE",
    subtitle = sprintf("Consensus: %d features identified by both methods", length(consensus_intersect)),
    x = NULL, y = "Number of Features"
  ) +
  theme_nature(10)

# Feature-level overlap grid (top 30 features)
top30_consensus <- consensus_df %>%
  slice_max(RF_Importance, n = 30) %>%
  mutate(Feature = factor(Feature, levels = rev(Feature)))

p_consensus_detail <- top30_consensus %>%
  select(Feature, LASSO, RFE) %>%
  pivot_longer(-Feature, names_to = "Method", values_to = "Selected") %>%
  ggplot(aes(x = Method, y = Feature, fill = Selected)) +
  geom_tile(color = "white", linewidth = 0.5) +
  scale_fill_manual(values = c("TRUE" = nblue, "FALSE" = "grey90"),
                     labels = c("TRUE" = "Selected", "FALSE" = "Not"), name = NULL) +
  labs(
    title = "Feature Selection Pattern (Top 30 by RF Importance)",
    x = NULL, y = NULL
  ) +
  theme_nature(9) +
  theme(axis.text.x = element_text(face = "bold"))

p_overlap_combined <- p_overlap / p_consensus_detail +
  plot_layout(heights = c(1, 2)) +
  plot_annotation(
    title = "Consensus Feature Selection: LASSO + RFE",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggsave(file.path(fig_dir, "Figure_FeatureOverlap.png"),
       p_overlap_combined, width = 10, height = 11, dpi = 300, bg = "white")

# ---- LASSO Coefficient Forest Plot ----
# Show LASSO coefficients with direction
lasso_plot_df <- lasso_coef_df %>%
  slice_max(AbsCoef, n = 20) %>%
  mutate(Feature = factor(Feature, levels = rev(Feature)))

p_lasso_coef <- lasso_plot_df %>%
  ggplot(aes(x = Coefficient, y = Feature, fill = Direction)) +
  geom_vline(xintercept = 0, linewidth = 0.4, linetype = "dashed", color = ngrey) +
  geom_bar(stat = "identity", width = 0.6, alpha = 0.85) +
  scale_fill_manual(values = c("Risk" = nred, "Protective" = nblue)) +
  labs(
    title = "LASSO Coefficients: Direction of Association",
    subtitle = sprintf("Top %d features by absolute coefficient; lambda.1se", nrow(lasso_plot_df)),
    x = "Coefficient (Z-score scale)", y = NULL, fill = "Direction"
  ) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_LASSO_Coefficients.png"),
       p_lasso_coef, width = 9, height = 6.5, dpi = 300, bg = "white")

# ============================================================
# 5. Final Selected Feature Set & Save
# ============================================================
cat("[5/5] Saving final feature sets...\n")

# Primary set: Consensus (intersection)
# Extended set: Union (for comparison)
selected_features <- list(
  consensus      = consensus_intersect,
  lasso_only     = lasso_selected,
  rfe_only       = rfe_selected,
  union          = consensus_union
)

# Save all
saveRDS(selected_features, file.path(out_dir, "selected_features.rds"))
writeLines(consensus_intersect, file.path(tab_dir, "selected_features_consensus.txt"))
writeLines(lasso_selected, file.path(tab_dir, "selected_features_lasso.txt"))
writeLines(rfe_selected, file.path(tab_dir, "selected_features_rfe.txt"))

# Feature selection summary table
selection_summary <- tibble(
  Method               = c("LASSO (lambda.1se)", "RFE (Random Forest, 1-SE)", "Consensus (Intersection)", "Combined (Union)"),
  N_Features           = c(length(lasso_selected), length(rfe_selected), length(consensus_intersect), length(consensus_union)),
  Key_Features         = c(
    paste(head(lasso_selected, 8), collapse = ", "),
    paste(head(rfe_selected, 8), collapse = ", "),
    paste(consensus_intersect, collapse = ", "),
    paste(head(consensus_union, 15), collapse = ", ")
  ),
  Best_CV_AUC = c(
    sprintf("%.3f", max(cv_lasso_df$AUC)),
    sprintf("%.3f", best_auc),
    "—",
    "—"
  )
)

write_csv(selection_summary, file.path(tab_dir, "Table_FeatureSelectionSummary.csv"))

cat("\n  === FEATURE SELECTION SUMMARY ===\n")
print(selection_summary, n = 10, width = 120)

# ---- Output Summary ----
cat("\n========================================\n")
cat("Step 3: Feature Selection - COMPLETE\n")
cat("========================================\n")
cat(sprintf("Total features in full model: %d\n", n_features))
cat(sprintf("LASSO selected:               %d\n", length(lasso_selected)))
cat(sprintf("RFE selected:                 %d\n", length(rfe_selected)))
cat(sprintf("CONSENSUS (intersection):     %d << recommended\n", length(consensus_intersect)))
cat(sprintf("Combined (union):             %d\n", length(consensus_union)))
cat("\nConsensus features:\n")
for (f in consensus_intersect) {
  dir <- if (f %in% lasso_coef_df$Feature) {
    lasso_coef_df$Direction[lasso_coef_df$Feature == f]
  } else { "—" }
  cat(sprintf("  %-35s [%s]\n", f, dir))
}
cat(sprintf("\nOutput: %d figures, %d tables, selected_features.rds\n",
            length(list.files(fig_dir, "\\.png$")),
            length(list.files(tab_dir, "\\.csv$"))))
cat("========================================\n")
