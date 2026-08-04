# ============================================================
# Step 2: Feature Engineering - One-Hot Encoding + Scaling
# 3 scaling methods comparison: Z-score / MinMax / Robust
# Nature journal style output
# ============================================================
rm(list = ls())
set.seed(2026)

library(tidyverse)
library(tidymodels)
library(recipes)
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

# Nature ggplot2 theme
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
# 1. Load data & fix remaining Chinese values
# ============================================================
cat("===== Step 2: Feature Engineering =====\n\n")
cat("[1/5] Loading data...\n")

df <- readRDS(file.path(out_dir, "data_imputed.rds"))

# Translate tumor_morphology values
df <- df %>%
  mutate(
    tumor_morphology = case_when(
      tumor_morphology == "实性" ~ "Solid",
      tumor_morphology == "部分实性" ~ "Part-solid",
      tumor_morphology == "非实性" ~ "Non-solid",
      TRUE ~ as.character(tumor_morphology)
    ),
    tumor_morphology = factor(tumor_morphology, levels = c("Non-solid", "Part-solid", "Solid"))
  )

cat(sprintf("  Data: %d x %d\n", nrow(df), ncol(df)))
cat(sprintf("  Factors: %d, Numeric: %d\n", sum(sapply(df, is.factor)), sum(sapply(df, is.numeric))))

outcome_var <- "outcome_pneumothorax"
factor_vars <- names(df)[sapply(df, is.factor) & names(df) != outcome_var]
numeric_vars <- names(df)[sapply(df, is.numeric)]

binary_factors <- factor_vars[sapply(df[factor_vars], function(x) nlevels(x) == 2)]
multi_factors  <- setdiff(factor_vars, binary_factors)

cat(sprintf("  Binary factors: %d\n", length(binary_factors)))
cat(sprintf("  Multi-category factors: %d\n", length(multi_factors)))
cat(sprintf("  Numeric variables: %d\n", length(numeric_vars)))

# ============================================================
# 2. One-Hot Encoding
# ============================================================
cat("[2/5] One-Hot Encoding...\n")

# Create recipe: binary to 0/1, multi-level to k-1 dummies
recipe_oh <- recipe(as.formula(paste(outcome_var, "~ .")), data = df) %>%
  step_dummy(all_nominal_predictors(), -all_outcomes(), one_hot = FALSE) %>%
  prep(training = df)

df_encoded <- bake(recipe_oh, new_data = df)

cat(sprintf("  After One-Hot: %d x %d\n", nrow(df_encoded), ncol(df_encoded)))

# Identify numeric features (excluding outcome)
X_num <- df_encoded %>%
  select(where(is.numeric), -any_of(outcome_var)) %>%
  names()

# Exclude one-hot dummies from scaling (already 0/1)
oh_patterns <- paste0("^(", paste(factor_vars, collapse = "|"), ")_")
X_cont <- X_num[!str_detect(X_num, oh_patterns)]

cat(sprintf("  Continuous vars to scale: %d\n", length(X_cont)))
cat(sprintf("  One-hot dummies: %d\n", length(X_num) - length(X_cont)))

# ---- One-Hot encoding map ----
oh_map <- tibble(
  original = factor_vars,
  n_levels = sapply(df[factor_vars], nlevels),
  new_columns = sapply(factor_vars, function(v) {
    cols <- grep(paste0("^", v, "_"), names(df_encoded), value = TRUE)
    if (length(cols) == 0) cols <- v
    paste(cols, collapse = "; ")
  })
)
write_csv(oh_map, file.path(tab_dir, "Table_OneHotMapping.csv"))

# ---- Visualize: One-Hot demo for tumor_location ----
if (length(multi_factors) > 0) {
  demo_var <- multi_factors[1]
  encoded_cols <- grep(paste0("^", demo_var, "_"), names(df_encoded), value = TRUE)

  p1 <- ggplot(df, aes(x = .data[[demo_var]], fill = .data[[demo_var]])) +
    geom_bar(width = 0.6, alpha = 0.85) +
    scale_fill_manual(values = ncolors[1:nlevels(df[[demo_var]])], guide = "none") +
    labs(title = paste("Original:", demo_var),
         subtitle = paste(nlevels(df[[demo_var]]), "categories"),
         x = NULL, y = "Count") +
    theme_nature(9)

  df_oh_long <- df_encoded %>%
    select(all_of(encoded_cols)) %>%
    mutate(row_id = row_number()) %>%
    pivot_longer(-row_id, names_to = "Dummy", values_to = "Value") %>%
    mutate(Dummy = str_remove(Dummy, paste0(demo_var, "_")))

  p2 <- df_oh_long %>%
    count(Dummy, Value) %>%
    mutate(Value = factor(Value, levels = c(1, 0))) %>%
    ggplot(aes(x = Dummy, y = n, fill = Value)) +
    geom_bar(stat = "identity", position = "fill", width = 0.6, alpha = 0.85) +
    scale_fill_manual(values = c("1" = nblue, "0" = ngrey),
                       labels = c("1" = "Yes", "0" = "No")) +
    scale_y_continuous(labels = scales::percent) +
    labs(title = paste("One-Hot Encoded:", demo_var),
         subtitle = paste(length(encoded_cols), "dummy variables"),
         x = NULL, y = "Proportion", fill = NULL) +
    theme_nature(9)

  p_combined <- p1 + p2 +
    plot_annotation(
      title = "One-Hot Encoding Demonstration",
      subtitle = paste("Multi-category variable ->", length(encoded_cols), "binary dummies"),
      theme = theme(plot.title = element_text(face = "bold", size = 13))
    )

  ggsave(file.path(fig_dir, "Figure_OneHotEncoding.png"),
         p_combined, width = 12, height = 5.5, dpi = 300, bg = "white")
}

# ============================================================
# 3. Three Scaling Methods Comparison
# ============================================================
cat("[3/5] Applying three scaling methods...\n")

# Method 1: Z-score standardization
recipe_z <- recipe(as.formula(paste(outcome_var, "~ .")), data = df_encoded) %>%
  step_normalize(all_of(X_cont)) %>%
  prep(training = df_encoded)
df_z <- bake(recipe_z, new_data = df_encoded)

# Method 2: Min-Max scaling (0-1)
recipe_mm <- recipe(as.formula(paste(outcome_var, "~ .")), data = df_encoded) %>%
  step_range(all_of(X_cont), min = 0, max = 1) %>%
  prep(training = df_encoded)
df_mm <- bake(recipe_mm, new_data = df_encoded)

# Method 3: Robust scaling (median/IQR)
scale_robust <- function(x) {
  (x - median(x, na.rm = TRUE)) / (IQR(x, na.rm = TRUE) + 1e-8)
}
df_rb <- df_encoded
df_rb[X_cont] <- lapply(df_rb[X_cont], scale_robust)

cat("  Three methods applied: Z-score, MinMax, Robust\n")

# ---- Scaling assessment ----
assess_scaling <- function(df_scaled, X_vars, method_name) {
  means <- sapply(df_scaled[X_vars], mean, na.rm = TRUE)
  sds   <- sapply(df_scaled[X_vars], sd, na.rm = TRUE)
  tibble(
    Method          = method_name,
    Mean_of_means   = mean(means),
    SD_of_means     = sd(means),
    Mean_of_SDs     = mean(sds),
    SD_of_SDs       = sd(sds),
    Min_SD          = min(sds),
    Max_SD          = max(sds),
    Range_SD        = max(sds) - min(sds)
  )
}

scaling_comparison <- bind_rows(
  assess_scaling(df_encoded, X_cont, "Original"),
  assess_scaling(df_z, X_cont, "Z-score"),
  assess_scaling(df_mm, X_cont, "MinMax"),
  assess_scaling(df_rb, X_cont, "Robust")
)
write_csv(scaling_comparison, file.path(tab_dir, "Table_ScalingComparison.csv"))

cat("\n  Scaling comparison:\n")
print(scaling_comparison, n = 10, width = 100)

# ---- Visualize: Density overlay for 9 demo variables ----
demo_vars <- intersect(c("age", "bmi", "tumor_size_mm", "wbc", "neutrophils",
                         "hemoglobin", "albumin", "alt", "mean_power"),
                       X_cont)

df_demo <- bind_rows(
  df_encoded %>% select(all_of(demo_vars)) %>%
    pivot_longer(everything(), names_to = "Variable", values_to = "Value") %>%
    mutate(Method = "Original"),
  df_z %>% select(all_of(demo_vars)) %>%
    pivot_longer(everything(), names_to = "Variable", values_to = "Value") %>%
    mutate(Method = "Z-score"),
  df_mm %>% select(all_of(demo_vars)) %>%
    pivot_longer(everything(), names_to = "Variable", values_to = "Value") %>%
    mutate(Method = "MinMax"),
  df_rb %>% select(all_of(demo_vars)) %>%
    pivot_longer(everything(), names_to = "Variable", values_to = "Value") %>%
    mutate(Method = "Robust")
) %>% mutate(Method = factor(Method, levels = c("Original", "Z-score", "MinMax", "Robust")))

p_scale <- df_demo %>%
  ggplot(aes(x = Value, fill = Method, color = Method)) +
  geom_density(alpha = 0.25, linewidth = 0.4) +
  facet_wrap(~ Variable, scales = "free", ncol = 3) +
  scale_fill_manual(values = c("Original" = ngrey, "Z-score" = nblue,
                                "MinMax" = norange, "Robust" = ngreen)) +
  scale_color_manual(values = c("Original" = ngrey, "Z-score" = nblue,
                                 "MinMax" = norange, "Robust" = ngreen), guide = "none") +
  labs(
    title = "Comparison of Scaling Methods: Density Distribution",
    subtitle = sprintf("%d continuous variables (original vs scaled)", length(demo_vars)),
    x = "Value", y = "Density", fill = "Method"
  ) +
  theme_nature(9) +
  theme(strip.text = element_text(size = 7))

ggsave(file.path(fig_dir, "Figure_ScalingComparison.png"),
       p_scale, width = 14, height = 10, dpi = 300, bg = "white")

# ---- Scale heterogeneity before standardization ----
df_orig_sd <- df_encoded %>%
  select(all_of(X_cont)) %>%
  summarise(across(everything(), ~ sd(.x))) %>%
  pivot_longer(everything(), names_to = "Variable", values_to = "SD") %>%
  arrange(desc(SD)) %>%
  mutate(Variable = factor(Variable, levels = rev(Variable)))

p_range <- ggplot(df_orig_sd, aes(x = SD, y = Variable)) +
  geom_bar(stat = "identity", fill = nblue, alpha = 0.8, width = 0.7) +
  scale_x_log10() +
  labs(
    title = "Scale Heterogeneity Before Standardization",
    subtitle = sprintf("SD of each variable (log scale); %d continuous variables", length(X_cont)),
    x = "Standard Deviation (log10)", y = NULL
  ) +
  theme_nature(9)

ggsave(file.path(fig_dir, "Figure_ScaleHeterogeneity.png"),
       p_range, width = 9, height = 10, dpi = 300, bg = "white")

# ---- Mean heatmap after scaling ----
# Pick top 15 variables by original SD for cleaner display
top15 <- df_orig_sd %>% slice_max(SD, n = 15) %>% pull(Variable) %>% as.character()

scaling_stats_detail <- bind_rows(
  tibble(Variable = top15, Mean = sapply(df_encoded[top15], mean), Method = "Original"),
  tibble(Variable = top15, Mean = sapply(df_z[top15], mean), Method = "Z-score"),
  tibble(Variable = top15, Mean = sapply(df_mm[top15], mean), Method = "MinMax"),
  tibble(Variable = top15, Mean = sapply(df_rb[top15], mean), Method = "Robust")
) %>% mutate(Method = factor(Method, levels = c("Original", "Z-score", "MinMax", "Robust")))

p_mean_hm <- scaling_stats_detail %>%
  mutate(Variable = factor(Variable, levels = rev(top15))) %>%
  ggplot(aes(x = Method, y = Variable, fill = Mean)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", Mean)), size = 2.5) +
  scale_fill_gradient2(low = nblue, mid = "grey90", high = nred, midpoint = 0) +
  labs(
    title = "Effect of Scaling on Variable Means",
    subtitle = "Top 15 variables by original SD",
    x = NULL, y = NULL
  ) +
  theme_nature(9) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1),
        legend.position = "none")

ggsave(file.path(fig_dir, "Figure_ScalingMeanHeatmap.png"),
       p_mean_hm, width = 8, height = 6, dpi = 300, bg = "white")

# ============================================================
# 4. Feature Correlation Matrix
# ============================================================
cat("[4/5] Feature correlation matrix...\n")

cor_vars <- intersect(c(
  "age", "bmi", "tumor_size_mm",
  "wbc", "neutrophils", "lymphocytes", "hemoglobin", "platelets",
  "albumin", "alt", "ast", "ldh",
  "fibrinogen", "pt", "d_dimer",
  "ablation_number", "mean_power", "max_power",
  "max_ablation_time", "total_ablation_time"
), names(df_z))

if (length(cor_vars) > 4) {
  cor_mat <- cor(df_z[, cor_vars], method = "spearman")
  hc <- hclust(as.dist(1 - abs(cor_mat)), method = "average")
  ord <- hc$order
  cor_melt <- cor_mat[ord, ord] %>%
    as.data.frame() %>%
    rownames_to_column("Var1") %>%
    pivot_longer(-Var1, names_to = "Var2", values_to = "Correlation") %>%
    mutate(
      Var1 = factor(Var1, levels = colnames(cor_mat)[ord]),
      Var2 = factor(Var2, levels = colnames(cor_mat)[ord])
    )

  p_cor <- ggplot(cor_melt, aes(Var1, Var2, fill = Correlation)) +
    geom_tile(color = "white", linewidth = 0.3) +
    scale_fill_gradient2(low = nblue, mid = "white", high = nred,
                          midpoint = 0, limits = c(-1, 1)) +
    labs(
      title = "Feature Correlation Matrix (Spearman)",
      subtitle = sprintf("Z-score scaled; %d features, hierarchically clustered", length(cor_vars)),
      x = NULL, y = NULL, fill = "rho"
    ) +
    theme_nature(9) +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, size = 7),
      axis.text.y = element_text(size = 7),
      legend.key.height = unit(0.7, "cm"),
      legend.key.width  = unit(0.3, "cm")
    )

  ggsave(file.path(fig_dir, "Figure_FeatureCorrelation.png"),
         p_cor, width = 11, height = 9, dpi = 300, bg = "white")
}

# ============================================================
# 5. Feature List & Final Save
# ============================================================
cat("[5/5] Building final feature matrix...\n")

final_features <- setdiff(names(df_z), outcome_var)
cat(sprintf("  Final feature count: %d\n", length(final_features)))
cat(sprintf("  Samples: %d\n", nrow(df_z)))
cat(sprintf("  Outcome: No=%d, Yes=%d\n",
            sum(df_z[[outcome_var]] == "No"), sum(df_z[[outcome_var]] == "Yes")))

# Feature category mapping
feature_list <- tibble(
  Index     = seq_along(final_features),
  Feature   = final_features,
  Type      = ifelse(str_detect(Feature, "_$|_[A-Z]"), "One-Hot Dummy", "Continuous"),
  Category  = case_when(
    str_detect(Feature, "^(sex|age|bmi|smoking)") ~ "Demographics",
    str_detect(Feature, "^prior|^pulmonary") ~ "Prior Treatment",
    str_detect(Feature, "^tumor_location|^tumor_pleura|^fissure|^tumor_size|^tumor_morph|^metastatic|^tnm") ~ "Tumor Characteristics",
    str_detect(Feature, "^(wbc|neutrophils|lymphocytes|monocytes|eosinophils|basophils|hemoglobin|platelets)") ~ "Complete Blood Count",
    str_detect(Feature, "^(albumin|alt|ast|ldh)") ~ "Biochemistry",
    str_detect(Feature, "^(fibrinogen|pt|d_dimer)") ~ "Coagulation",
    str_detect(Feature, "^(procalcitonin|cyfra|nse|afp|cea|scc)") ~ "Tumor Markers",
    str_detect(Feature, "^(ablation|mean_power|max_power|max_ablation|total_ablation)") ~ "Ablation Parameters",
    TRUE ~ "Other"
  )
)
write_csv(feature_list, file.path(tab_dir, "Table_FinalFeatureList.csv"))

# Save final datasets
saveRDS(df_z, file.path(out_dir, "data_final_zscore.rds"))
saveRDS(df_encoded, file.path(out_dir, "data_final_raw.rds"))
saveRDS(df_rb, file.path(out_dir, "data_final_robust.rds"))
saveRDS(df_mm, file.path(out_dir, "data_final_minmax.rds"))

# Save recipes for new data
saveRDS(recipe_oh, file.path(out_dir, "recipe_onehot.rds"))
saveRDS(recipe_z, file.path(out_dir, "recipe_zscore.rds"))

# Save feature names
saveRDS(final_features, file.path(out_dir, "final_feature_names.rds"))

# ============================================================
# Summary
# ============================================================
cat("\n========================================\n")
cat("Step 2: Feature Engineering - COMPLETE\n")
cat("========================================\n")
cat(sprintf("Input:  %d x %d (imputed, 14 factors + 29 numeric)\n", nrow(df), ncol(df)))
cat(sprintf("Output: %d x %d (One-Hot + Z-score scaled)\n", nrow(df_z), ncol(df_z)))
cat(sprintf("  Continuous features (scaled): %d\n", length(X_cont)))
cat(sprintf("  One-hot dummies:             %d\n", length(X_num) - length(X_cont)))
cat(sprintf("  Total features:              %d\n", length(final_features)))
cat("\nScaling recommendation by model type:\n")
cat("  Linear models (LR/EN):    Z-score [recommended]\n")
cat("  Tree models (RF/XGBoost):  No scaling needed (raw version saved)\n")
cat("  Distance models (KNN):     Z-score [critical]\n")
cat("  SVM:                       Z-score [recommended]\n")
cat("  Neural Network (NNET):     Z-score or MinMax\n")
cat(sprintf("\nFiles: %d figures, %d tables, %d datasets\n",
            length(list.files(fig_dir, "\\.png$")),
            length(list.files(tab_dir, "\\.csv$")),
            length(list.files(out_dir, "data_final.*\\.rds$"))))
cat("========================================\n")
