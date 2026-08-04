# ============================================================
# Step 8 CORRECTED: Internal + External Validation
# NOW uses ranger engine (same as nested CV), consistent AUC
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(readxl); library(recipes)
library(ranger); library(pROC); library(yardstick)
library(ggplot2); library(patchwork)

out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
tab_dir <- file.path(out_dir, "table")
shiny_dir <- file.path(out_dir, "shiny_app")
dir.create(fig_dir, FALSE, TRUE); dir.create(tab_dir, FALSE, TRUE)

nblue <- "#4472C4"; nred <- "#C00000"; ngreen <- "#548235"
norange <- "#ED7D31"; npurple <- "#7030A0"; ngrey <- "#7F7F7F"

theme_nature <- function(bs = 10) {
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
# 1. Train Final Ranger Model + Save for Shiny
# ============================================================
cat("===== Step 8 Corrected: Validation (ranger engine) =====\n\n[1/5] Training final model...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
feat_top15 <- readRDS(file.path(shiny_dir, "features.rds"))
recipe_oh <- readRDS(file.path(out_dir, "recipe_onehot.rds"))
recipe_z  <- readRDS(file.path(out_dir, "recipe_zscore.rds"))

event_rate <- mean(df$outcome_pneumothorax == "Yes")
sw <- (1 - event_rate) / event_rate

# Prepare training matrix — df is already z-scored with one-hot features
X_tr <- df %>% select(all_of(feat_top15))
y_tr <- df$outcome_pneumothorax

# Train with ranger (SAME engine as nested CV)
rf_final <- ranger(
  x = X_tr, y = y_tr,
  probability   = TRUE,
  num.trees     = 1000,
  mtry          = 4,
  min.node.size = 10,
  class.weights = c("No" = 1, "Yes" = sw),
  importance    = "permutation",
  seed          = 2026
)

cat(sprintf("  Ranger model trained: %d trees, OOB error = %.1f%%\n",
            rf_final$num.trees, rf_final$prediction.error * 100))

# SAVE for Shiny (replaces old randomForest model)
saveRDS(rf_final, file.path(shiny_dir, "model_rf.rds"))
cat("  Model saved to shiny_app/model_rf.rds (ranger engine)\n")

# ============================================================
# 2. Internal Bootstrap Validation (ranger-based)
# ============================================================
cat("[2/5] Internal Bootstrap OOB validation...\n")

n_boot <- 200
boot_results <- map_dfr(1:n_boot, function(b) {
  idx_in <- sample(nrow(X_tr), replace = TRUE)
  idx_oob <- setdiff(seq_len(nrow(X_tr)), unique(idx_in))
  if (length(idx_oob) < 10 || length(unique(y_tr[idx_in])) < 2) return(NULL)

  n_pos <- sum(y_tr[idx_in] == "Yes"); n_neg <- sum(y_tr[idx_in] == "No")
  rf_b <- ranger(x = X_tr[idx_in, , drop = FALSE], y = y_tr[idx_in],
    probability = TRUE, num.trees = 500, mtry = 4, min.node.size = 10,
    class.weights = c("No" = 1, "Yes" = (1 - n_pos / length(y_tr[idx_in])) / (n_pos / length(y_tr[idx_in]))),
    seed = b * 2026)

  pred_oob <- predict(rf_b, data = X_tr[idx_oob, , drop = FALSE])$predictions[, "Yes"]
  r_oob <- roc(y_tr[idx_oob], pred_oob, levels = c("No", "Yes"), direction = "<")
  pred_app <- predict(rf_b, data = X_tr[idx_in, , drop = FALSE])$predictions[, "Yes"]
  r_app <- roc(y_tr[idx_in], pred_app, levels = c("No", "Yes"), direction = "<")

  tibble(AUC_App = as.numeric(auc(r_app)), AUC_OOB = as.numeric(auc(r_oob)),
         Brier_OOB = mean((pred_oob - as.numeric(y_tr[idx_oob] == "Yes"))^2))
})

boot_auc <- mean(boot_results$AUC_OOB, na.rm = TRUE)
boot_auc_ci <- quantile(boot_results$AUC_OOB, c(0.025, 0.975), na.rm = TRUE)
boot_brier <- mean(boot_results$Brier_OOB, na.rm = TRUE)
boot_optimism <- mean(boot_results$AUC_App - boot_results$AUC_OOB, na.rm = TRUE)

cat(sprintf("  Bootstrap OOB AUC: %.3f (95%%CI: %.3f-%.3f)\n", boot_auc, boot_auc_ci[1], boot_auc_ci[2]))
cat(sprintf("  Optimism: %.4f, Brier: %.4f\n", boot_optimism, boot_brier))

# Apparent
pred_app_all <- predict(rf_final, data = X_tr)$predictions[, "Yes"]
app_auc <- as.numeric(auc(roc(y_tr, pred_app_all, levels = c("No", "Yes"), direction = "<")))

# ============================================================
# 3. External Validation (B + C)
# ============================================================
cat("[3/5] External validation...\n")

# Preprocessing function (same as Step 1 logic, using saved recipes)
preprocess_external <- function(path, label) {
  raw <- read_excel(path)
  nm <- c("sex"="性别描述","age"="年龄","bmi"="BMI","smoking_history"="吸烟史",
    "prior_ipsilateral_lung_rt"="既往同侧肺放疗史","prior_ipsilateral_lung_surgery"="既往同侧肺手术史",
    "prior_chemotherapy"="既往化疗史","pulmonary_chemotherapy"="是否肺部化疗",
    "tumor_location"="肿瘤位置","tumor_pleura_distance"="肿瘤与胸膜距离",
    "fissure_involvement"="是否位于叶间裂","tumor_size_mm"="肿瘤大小",
    "tumor_morphology"="肿瘤形态","metastatic_tumor"="是否转移瘤","tnm_stage"="肿瘤分期0-V",
    "wbc"="白细胞","neutrophils"="中性粒细胞","lymphocytes"="淋巴细胞",
    "monocytes"="单核细胞","eosinophils"="嗜酸性粒细胞","basophils"="嗜碱性粒细胞",
    "hemoglobin"="血红蛋白","platelets"="血小板","albumin"="白蛋白",
    "alt"="谷丙转氨酶","ast"="谷草转氨酶","ldh"="乳酸脱氢酶",
    "fibrinogen"="纤维蛋白原","pt"="凝血酶原时间","d_dimer"="D-二聚体",
    "procalcitonin"="降钙素原","cyfra21_1"="细胞角蛋白19片段","nse"="神经元特异性烯醇化酶",
    "afp"="甲胎蛋白","cea"="癌胚抗原","scc"="鳞状抗原",
    "ablation_type"="手术名称","ablation_number"="消融次数",
    "mean_power"="平均功率","max_power"="最大功率",
    "max_ablation_time"="单次最长消融时间","total_ablation_time"="总消融时间",
    "pneumothorax_raw"="气胸","lung_compression"="肺压缩")
  df <- raw %>% rename(!!!nm)

  # Lab to numeric
  for (v in c("neutrophils","lymphocytes","monocytes","eosinophils","basophils",
    "d_dimer","procalcitonin","cyfra21_1","nse","afp","cea","scc")) {
    df[[v]] <- suppressWarnings(as.numeric(as.character(df[[v]]))) }

  # Tumor location: Chinese -> English
  loc <- c("右肺上叶"="RUL","右肺中叶"="RML","右肺下叶"="RLL","左肺上叶"="LUL","左肺下叶"="LLL")
  df$tumor_location <- sapply(str_trim(as.character(df$tumor_location)), function(x)
    if (x %in% names(loc)) loc[x] else if (x %in% c("RUL","RML","RLL","LUL","LLL")) x else "RUL")
  df$tumor_location <- factor(df$tumor_location, levels=c("LLL","LUL","RLL","RML","RUL"))

  # Ablation type
  df$ablation_type <- ifelse(grepl("微波", as.character(df$ablation_type)), "Microwave", "Radiofrequency")
  df$ablation_type <- factor(df$ablation_type, levels=c("Microwave","Radiofrequency"))

  # Binary factors
  for (v in c("smoking_history","prior_ipsilateral_lung_rt","prior_ipsilateral_lung_surgery",
    "prior_chemotherapy","pulmonary_chemotherapy","fissure_involvement","metastatic_tumor")) {
    x <- str_trim(as.character(df[[v]]))
    df[[v]] <- factor(ifelse(x %in% c("是","Yes"), "Yes", "No"), levels=c("No","Yes")) }

  df$sex <- factor(ifelse(str_trim(as.character(df$sex))=="男","Male","Female"), levels=c("Female","Male"))
  df$tumor_pleura_distance <- factor(ifelse(str_trim(as.character(df$tumor_pleura_distance))=="近","Near","Far"), levels=c("Near","Far"))
  df$tnm_stage <- factor(str_trim(as.character(df$tnm_stage)), levels=c("I-II","III-IV"))
  morph <- c("实性"="Solid","部分实性"="Part-solid","非实性"="Non-solid")
  df$tumor_morphology <- sapply(str_trim(as.character(df$tumor_morphology)), function(x)
    if (x %in% names(morph)) morph[x] else if (x %in% c("Solid","Part-solid","Non-solid")) x else "Solid")
  df$tumor_morphology <- factor(df$tumor_morphology, levels=c("Non-solid","Part-solid","Solid"))

  # Outcome
  pn <- str_trim(as.character(df$pneumothorax_raw))
  lc <- str_trim(as.character(df$lung_compression))
  df$outcome_pneumothorax <- factor(
    ifelse(pn == "是" & lc == "大-中等量", "Yes", "No"), levels=c("No","Yes"))

  # Fill NAs with training medians/modes
  meds <- c(age=59, bmi=22.8, tumor_size_mm=12, wbc=5.78, neutrophils=3.32, lymphocytes=1.63,
    monocytes=0.45, eosinophils=0.13, basophils=0.03, hemoglobin=142, platelets=211,
    albumin=44.4, alt=21, ast=23, ldh=188, fibrinogen=3.22, pt=12.7, d_dimer=0.435,
    procalcitonin=0.07, cyfra21_1=2.67, nse=13.1, afp=3.24, cea=1.82, scc=0.9,
    ablation_number=2, mean_power=40, max_power=40, max_ablation_time=4, total_ablation_time=9)
  for (v in names(meds)) { if (v %in% names(df)) { df[[v]][is.na(df[[v]])] <- meds[v] } }
  modes <- c(sex="Female", smoking_history="Yes", prior_ipsilateral_lung_rt="No",
    prior_ipsilateral_lung_surgery="No", prior_chemotherapy="Yes", pulmonary_chemotherapy="No",
    tumor_location="RUL", tumor_pleura_distance="Far", fissure_involvement="No",
    tumor_morphology="Solid", metastatic_tumor="No", tnm_stage="III-IV",
    ablation_type="Microwave")
  for (v in names(modes)) { if (v %in% names(df) && is.factor(df[[v]]))
    df[[v]][is.na(df[[v]])] <- modes[v] }

  cat(sprintf("  [%s] N=%d, Events=%d (%.1f%%)\n", label, nrow(df),
    sum(df$outcome_pneumothorax=="Yes",na.rm=TRUE),
    mean(df$outcome_pneumothorax=="Yes",na.rm=TRUE)*100))
  df
}

df_b <- preprocess_external("C:/Users/Administrator/Desktop/B.xlsx", "Center B")
df_c <- preprocess_external("C:/Users/Administrator/Desktop/C.xlsx", "Center C")

evaluate_center <- function(df_processed, center_name) {
  # Ensure all character columns that should be numeric are fixed
  for (v in names(df_processed)) {
    if (is.character(df_processed[[v]]) && !v %in% c("outcome_pneumothorax", "pneumothorax_raw", "lung_compression")) {
      df_processed[[v]] <- suppressWarnings(as.numeric(df_processed[[v]]))
    }
  }
  df_oh <- bake(recipe_oh, new_data = df_processed)
  # Force all predictor columns to numeric before z-score
  pred_cols <- setdiff(names(df_oh), "outcome_pneumothorax")
  for (v in pred_cols) {
    if (!is.numeric(df_oh[[v]])) df_oh[[v]] <- suppressWarnings(as.numeric(as.character(df_oh[[v]])))
  }
  df_z  <- bake(recipe_z, new_data = df_oh)
  v <- !is.na(df_z$outcome_pneumothorax)
  X <- df_z[v, feat_top15, drop = FALSE]
  y <- df_z$outcome_pneumothorax[v]
  X[is.na(X)] <- 0
  pred <- predict(rf_final, data = as.data.frame(X))$predictions[, "Yes"]
  r <- roc(y, pred, levels = c("No", "Yes"), direction = "<")
  ci <- ci.auc(r, method = "delong")
  cls <- factor(ifelse(pred >= 0.3, "Yes", "No"), levels = c("No", "Yes"))
  tibble(Center = center_name, N = nrow(X), Events = sum(y == "Yes"),
    AUC = as.numeric(auc(r)), AUC_lo = ci[1], AUC_hi = ci[3],
    Brier = mean((pred - as.numeric(y == "Yes"))^2),
    Sensitivity = sens_vec(y, cls, event_level = "second"),
    Specificity = spec_vec(y, cls, event_level = "second"),
    Accuracy = accuracy_vec(y, cls, event_level = "second"),
    Pred = list(pred), Truth = list(y))
}

res_b <- evaluate_center(df_b, "Center B")
res_c <- evaluate_center(df_c, "Center C")
res_pool <- evaluate_center(bind_rows(df_b, df_c), "Pooled (B+C)")

# Training predictions for comparison
pred_tr_full <- predict(rf_final, data = as.data.frame(X_tr))$predictions[, "Yes"]

all_res <- bind_rows(
  tibble(Center = "Training (Apparent)", N = nrow(X_tr), Events = sum(y_tr == "Yes"),
    AUC = app_auc, AUC_lo = NA, AUC_hi = NA,
    Brier = mean((pred_tr_full - as.numeric(y_tr == "Yes"))^2),
    Sensitivity = NA, Specificity = NA, Accuracy = NA,
    Pred = list(pred_tr_full), Truth = list(y_tr)),
  tibble(Center = "Training (Bootstrap OOB)", N = nrow(X_tr), Events = sum(y_tr == "Yes"),
    AUC = boot_auc, AUC_lo = boot_auc_ci[1], AUC_hi = boot_auc_ci[2],
    Brier = boot_brier, Sensitivity = NA, Specificity = NA, Accuracy = NA,
    Pred = list(NA), Truth = list(NA)),
  res_b %>% select(-Pred, -Truth),
  res_c %>% select(-Pred, -Truth),
  res_pool %>% select(-Pred, -Truth)
)

write_csv(all_res %>% select(-Pred, -Truth), file.path(tab_dir, "Table_ExternalValidation_v3.csv"))

cat("\n=== Validation Results ===\n")
print(all_res %>% select(Center, N, Events, AUC, AUC_lo, AUC_hi, Brier), n = 20, width = 110)

# ============================================================
# 4. Figures
# ============================================================
cat("[4/5] Generating figures...\n")

# ROC
roc_tr <- roc(y_tr, pred_tr_full, levels = c("No", "Yes"), direction = "<")
roc_to_df <- function(roc_obj) {
  tibble(spec = roc_obj$specificities, sens = roc_obj$sensitivities) %>% arrange(spec) %>% mutate(FPR = 1 - spec)
}
roc_b <- roc(res_b$Truth[[1]], res_b$Pred[[1]], levels = c("No", "Yes"), direction = "<")
roc_c <- roc(res_c$Truth[[1]], res_c$Pred[[1]], levels = c("No", "Yes"), direction = "<")
roc_pool <- roc(res_pool$Truth[[1]], res_pool$Pred[[1]], levels = c("No", "Yes"), direction = "<")

p_roc <- ggplot() +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_line(data = roc_to_df(roc_tr), aes(FPR, sens), color = ngrey, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_b), aes(FPR, sens), color = nblue, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_c), aes(FPR, sens), color = norange, linewidth = 0.8) +
  geom_line(data = roc_to_df(roc_pool), aes(FPR, sens), color = nred, linewidth = 1.0) +
  annotate("text", x = 0.60, y = seq(0.32, 0.08, length.out = 4),
    label = c(sprintf("Training (A): AUC=%.3f", app_auc),
              sprintf("Center B: AUC=%.3f", res_b$AUC),
              sprintf("Center C: AUC=%.3f", res_c$AUC),
              sprintf("Pooled (B+C): AUC=%.3f", res_pool$AUC)),
    color = c(ngrey, nblue, norange, nred), size = 3.2, hjust = 0) +
  coord_equal() +
  labs(title = "ROC Curves — Internal + External Validation",
       subtitle = sprintf("Ranger RF; Bootstrap OOB AUC=%.3f (%.3f-%.3f)", boot_auc, boot_auc_ci[1], boot_auc_ci[2]),
       x = "1 - Specificity", y = "Sensitivity") +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_ROC_v3.png"), p_roc, w = 8, h = 7.5, dpi = 300, bg = "white")

# Calibration
calib_all <- bind_rows(
  tibble(pred = pred_tr_full, obs = as.numeric(y_tr == "Yes"), Center = "Training (A)"),
  tibble(pred = res_b$Pred[[1]], obs = as.numeric(res_b$Truth[[1]] == "Yes"), Center = "Center B"),
  tibble(pred = res_c$Pred[[1]], obs = as.numeric(res_c$Truth[[1]] == "Yes"), Center = "Center C"),
  tibble(pred = res_pool$Pred[[1]], obs = as.numeric(res_pool$Truth[[1]] == "Yes"), Center = "Pooled (B+C)")
) %>%
  mutate(bin = cut(pred, breaks = seq(0, 1, 0.1), include.lowest = TRUE, labels = seq(0.05, 0.95, 0.1))) %>%
  group_by(Center, bin) %>%
  summarise(pred_m = mean(pred), obs_r = mean(obs), n = n(), .groups = "drop") %>%
  filter(!is.na(bin))

p_cal <- ggplot(calib_all, aes(pred_m, obs_r, color = Center)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey60", linewidth = 0.4) +
  geom_point(aes(size = n), alpha = 0.8) + geom_line(linewidth = 0.7) +
  scale_color_manual(values = c("Training (A)" = ngrey, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred)) +
  scale_size_continuous(range = c(2, 8), guide = "none") + coord_equal() +
  labs(title = "Calibration — Internal + External", x = "Predicted Probability", y = "Observed Proportion", color = NULL) +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_Calibration_v3.png"), p_cal, w = 8, h = 7, dpi = 300, bg = "white")

# Risk Distribution — use raw predictions
risk_raw <- bind_rows(
  tibble(pred = pred_tr_full, Center = "Training (A)"),
  tibble(pred = res_b$Pred[[1]], Center = "Center B"),
  tibble(pred = res_c$Pred[[1]], Center = "Center C"),
  tibble(pred = res_pool$Pred[[1]], Center = "Pooled (B+C)")
)
p_risk <- risk_raw %>%
  ggplot(aes(pred * 100, fill = Center, color = Center)) +
  geom_density(alpha = 0.3, linewidth = 0.7) +
  scale_fill_manual(values = c("Training (A)" = ngrey, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred)) +
  scale_color_manual(values = c("Training (A)" = ngrey, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred)) +
  labs(title = "Predicted Risk Distribution — Three Centers",
       subtitle = sprintf("Bootstrap OOB AUC=%.3f; External Pooled AUC=%.3f", boot_auc, res_pool$AUC),
       x = "Predicted Probability (%)", y = "Density", fill = NULL, color = NULL) +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_RiskDist_v3.png"), p_risk, w = 8, h = 5, dpi = 300, bg = "white")

# Forest Plot
p_for <- all_res %>%
  filter(!is.na(AUC_lo)) %>%
  mutate(Center = factor(Center, levels = rev(c("Training (Bootstrap OOB)", "Center B", "Center C", "Pooled (B+C)")))) %>%
  ggplot(aes(AUC, Center, color = Center)) +
  geom_point(size = 4) +
  geom_errorbarh(aes(xmin = AUC_lo, xmax = AUC_hi), height = 0.2, linewidth = 1) +
  geom_text(aes(label = sprintf("%.3f (%.3f-%.3f)", AUC, AUC_lo, AUC_hi)), hjust = -0.1, size = 3.2) +
  scale_color_manual(values = c("Training (Bootstrap OOB)" = npurple, "Center B" = nblue, "Center C" = norange, "Pooled (B+C)" = nred), guide = "none") +
  scale_x_continuous(limits = c(0.72, 0.98), breaks = seq(0.75, 0.95, 0.05)) +
  labs(title = "AUC Forest Plot — Internal + External Validation",
       subtitle = "Ranger RF; DeLong 95% CI for external centers",
       x = "AUC (95% CI)", y = NULL) +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_Forest_v3.png"), p_for, w = 10, h = 4.5, dpi = 300, bg = "white")

# Composite
p_comp <- (p_roc | p_cal) / (p_risk | p_for) +
  plot_annotation(title = "External Validation — Ranger Random Forest",
    subtitle = sprintf("Centers B (n=%d) + C (n=%d); Internal Bootstrap OOB AUC=%.3f",
                       res_b$N, res_c$N, boot_auc),
    theme = theme(plot.title = element_text(face = "bold", size = 14)))
ggsave(file.path(fig_dir, "Figure_Validation_Composite_v3.png"), p_comp, w = 16, h = 13, dpi = 300, bg = "white")

# ============================================================
# 5. Summary
# ============================================================
cat("[5/5] Summary\n")
cat("\n========================================\n")
cat("Step 8 Corrected — COMPLETE\n========================================\n")
cat(sprintf("Engine: ranger (consistent with nested CV)\n"))
cat(sprintf("Internal Bootstrap OOB: AUC=%.3f (%.3f-%.3f) | Brier=%.4f\n", boot_auc, boot_auc_ci[1], boot_auc_ci[2], boot_brier))
cat(sprintf("Center B: AUC=%.3f (%.3f-%.3f) | N=%d | Events=%d\n", res_b$AUC, res_b$AUC_lo, res_b$AUC_hi, res_b$N, res_b$Events))
cat(sprintf("Center C: AUC=%.3f (%.3f-%.3f) | N=%d | Events=%d\n", res_c$AUC, res_c$AUC_lo, res_c$AUC_hi, res_c$N, res_c$Events))
cat(sprintf("Pooled:   AUC=%.3f (%.3f-%.3f) | N=%d | Events=%d\n", res_pool$AUC, res_pool$AUC_lo, res_pool$AUC_hi, res_pool$N, res_pool$Events))
cat(sprintf("Model saved: shiny_app/model_rf.rds (ranger)\n"))
cat("========================================\n")
