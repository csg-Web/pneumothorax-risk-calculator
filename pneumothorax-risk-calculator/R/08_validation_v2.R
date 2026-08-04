# ============================================================
# Step 8 v2: Internal + External Validation
# Uses SAVED recipes for exact preprocessing consistency
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(readxl); library(recipes)
library(randomForest); library(pROC); library(yardstick)
library(ggplot2); library(patchwork)

# ---- Paths ----
out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
tab_dir <- file.path(out_dir, "table")
dir.create(fig_dir, FALSE, TRUE); dir.create(tab_dir, FALSE, TRUE)

# Style
nblue <- "#4472C4"; nred <- "#C00000"; ngreen <- "#548235"
norange <- "#ED7D31"; npurple <- "#7030A0"; ngrey <- "#7F7F7F"
theme_nature <- function(bs=10) {
  theme_classic(base_size=bs) +
    theme(plot.title=element_text(face="bold",size=bs+1,color="black"),
          plot.subtitle=element_text(size=bs-1,color="grey40"),
          axis.title=element_text(size=bs,color="black"),
          axis.text=element_text(size=bs-1,color="black"),
          axis.line=element_line(color="black",linewidth=0.4),
          legend.position="bottom",
          panel.grid.major=element_line(color="grey90",linewidth=0.2),
          panel.grid.minor=element_blank())
}

# ============================================================
# 1. Load training artifacts
# ============================================================
cat("===== Step 8 v2: Validation with Saved Recipes =====\n\n[1/5] Loading artifacts...\n")

recipe_oh <- readRDS(file.path(out_dir, "recipe_onehot.rds"))
recipe_z  <- readRDS(file.path(out_dir, "recipe_zscore.rds"))
rf_model  <- readRDS(file.path(out_dir, "shiny_app/model_rf.rds"))
feat_top15 <- readRDS(file.path(out_dir, "shiny_app/features.rds"))
df_imp    <- readRDS(file.path(out_dir, "data_imputed.rds"))

cat(sprintf("  Top 15 features: %d\n", length(feat_top15)))
cat(sprintf("  Training ref: %d x %d\n", nrow(df_imp), ncol(df_imp)))

# Extract reference factor levels from training
ref_levels <- list()
for (v in names(df_imp)) {
  if (is.factor(df_imp[[v]])) {
    ref_levels[[v]] <- levels(df_imp[[v]])
  }
}

# ============================================================
# 2. Preprocessing function (matching training EXACTLY)
# ============================================================
cat("[2/5] Defining preprocessing...\n")

preprocess_external <- function(file_path, center_name) {
  cat(sprintf("  [%s] Loading raw data...\n", center_name))
  df_raw <- read_excel(file_path)

  # --- Same renaming as Step 1 ---
  name_map <- c(
    "sex" = "性别描述", "age" = "年龄", "bmi" = "BMI",
    "smoking_history" = "吸烟史",
    "prior_ipsilateral_lung_rt" = "既往同侧肺放疗史",
    "prior_ipsilateral_lung_surgery" = "既往同侧肺手术史",
    "prior_chemotherapy" = "既往化疗史",
    "pulmonary_chemotherapy" = "是否肺部化疗",
    "tumor_location" = "肿瘤位置",
    "tumor_pleura_distance" = "肿瘤与胸膜距离",
    "fissure_involvement" = "是否位于叶间裂",
    "tumor_size_mm" = "肿瘤大小",
    "tumor_morphology" = "肿瘤形态",
    "metastatic_tumor" = "是否转移瘤",
    "tnm_stage" = "肿瘤分期0-V",
    "wbc" = "白细胞", "neutrophils" = "中性粒细胞",
    "lymphocytes" = "淋巴细胞", "monocytes" = "单核细胞",
    "eosinophils" = "嗜酸性粒细胞", "basophils" = "嗜碱性粒细胞",
    "hemoglobin" = "血红蛋白", "platelets" = "血小板",
    "albumin" = "白蛋白", "alt" = "谷丙转氨酶", "ast" = "谷草转氨酶",
    "ldh" = "乳酸脱氢酶", "fibrinogen" = "纤维蛋白原",
    "pt" = "凝血酶原时间", "d_dimer" = "D-二聚体",
    "procalcitonin" = "降钙素原", "cyfra21_1" = "细胞角蛋白19片段",
    "nse" = "神经元特异性烯醇化酶", "afp" = "甲胎蛋白",
    "cea" = "癌胚抗原", "scc" = "鳞状抗原",
    "ablation_type" = "手术名称", "ablation_number" = "消融次数",
    "mean_power" = "平均功率", "max_power" = "最大功率",
    "max_ablation_time" = "单次最长消融时间",
    "total_ablation_time" = "总消融时间",
    "pneumothorax_raw" = "气胸", "lung_compression" = "肺压缩"
  )
  df <- df_raw %>% rename(!!!name_map)

  # --- Fix character lab values → numeric (same as Step 1) ---
  lab_vars <- c("neutrophils","lymphocytes","monocytes","eosinophils",
                "basophils","d_dimer","procalcitonin","cyfra21_1",
                "nse","afp","cea","scc")
  for (v in intersect(lab_vars, names(df))) {
    df[[v]] <- suppressWarnings(as.numeric(as.character(df[[v]])))
  }

  # --- Fix tumor_location: Chinese → English (match training A levels) ---
  loc_map <- c(
    "右肺上叶" = "RUL", "右肺中叶" = "RML", "右肺下叶" = "RLL",
    "左肺上叶" = "LUL", "左肺下叶" = "LLL"
  )
  df <- df %>% mutate(
    tumor_location_raw = str_trim(as.character(tumor_location)),
    tumor_location = case_when(
      tumor_location_raw %in% names(loc_map) ~ loc_map[tumor_location_raw],
      tumor_location_raw %in% c("RUL","RML","RLL","LUL","LLL") ~ tumor_location_raw,
      TRUE ~ NA_character_
    ),
    # Set factor with training levels
    tumor_location = factor(tumor_location, levels = c("LLL","LUL","RLL","RML","RUL"))
  )

  # --- Fix ablation_type ---
  df <- df %>% mutate(
    ablation_type = case_when(
      str_detect(str_trim(as.character(ablation_type)), "微波") ~ "Microwave",
      str_detect(str_trim(as.character(ablation_type)), "射频") ~ "Radiofrequency",
      TRUE ~ NA_character_
    ),
    ablation_type = factor(ablation_type, levels = c("Microwave","Radiofrequency"))
  )

  # --- Binary factors: Chinese Yes/No → English ---
  binarize <- function(x, ref_levs = c("No","Yes")) {
    x <- str_trim(as.character(x))
    x[x %in% c("NA","","N/A")] <- NA_character_
    x <- case_when(x %in% c("是","Yes","yes","1","有") ~ "Yes",
                    x %in% c("否","No","no","0","无")  ~ "No",
                    TRUE ~ x)
    factor(x, levels = ref_levs)
  }
  bin_vars <- c("smoking_history","prior_ipsilateral_lung_rt",
                "prior_ipsilateral_lung_surgery","prior_chemotherapy",
                "pulmonary_chemotherapy","fissure_involvement","metastatic_tumor")
  for (v in intersect(bin_vars, names(df))) {
    df[[v]] <- binarize(df[[v]])
  }

  # --- Sex ---
  df <- df %>% mutate(
    sex = case_when(str_trim(as.character(sex)) == "男" ~ "Male",
                    str_trim(as.character(sex)) == "女" ~ "Female",
                    TRUE ~ NA_character_),
    sex = factor(sex, levels = c("Female","Male"))
  )

  # --- Pleura distance ---
  df <- df %>% mutate(
    tumor_pleura_distance = case_when(
      str_trim(as.character(tumor_pleura_distance)) == "近" ~ "Near",
      str_trim(as.character(tumor_pleura_distance)) == "远" ~ "Far",
      TRUE ~ NA_character_),
    tumor_pleura_distance = factor(tumor_pleura_distance, levels = c("Near","Far"))
  )

  # --- TNM ---
  df <- df %>% mutate(
    tnm_stage = str_trim(as.character(tnm_stage)),
    tnm_stage = factor(tnm_stage, levels = c("I-II","III-IV"))
  )

  # --- Tumor morphology → English (recipe was trained on translated values) ---
  morph_map <- c("实性"="Solid","部分实性"="Part-solid","非实性"="Non-solid")
  df <- df %>% mutate(
    tumor_morphology = str_trim(as.character(tumor_morphology)),
    tumor_morphology = case_when(
      tumor_morphology %in% names(morph_map) ~ morph_map[tumor_morphology],
      tumor_morphology %in% c("Solid","Part-solid","Non-solid") ~ tumor_morphology,
      TRUE ~ NA_character_),
    tumor_morphology = factor(tumor_morphology, levels = c("Non-solid","Part-solid","Solid"))
  )

  # --- Outcome ---
  df <- df %>% mutate(
    pneumothorax_yn = case_when(
      str_trim(as.character(pneumothorax_raw)) == "是" ~ "Yes",
      str_trim(as.character(pneumothorax_raw)) == "否" ~ "No",
      TRUE ~ NA_character_),
    lung_comp_cat = case_when(
      str_trim(as.character(lung_compression)) == "大-中等量" ~ "Moderate-Large",
      str_trim(as.character(lung_compression)) == "少量"     ~ "Small",
      str_trim(as.character(lung_compression)) == "无"       ~ "None",
      TRUE ~ NA_character_),
    outcome_pneumothorax = case_when(
      pneumothorax_yn == "Yes" & lung_comp_cat == "Moderate-Large" ~ "Yes",
      pneumothorax_yn == "No"  ~ "No",
      pneumothorax_yn == "Yes" & lung_comp_cat %in% c("Small","None") ~ "No",
      TRUE ~ NA_character_),
    outcome_pneumothorax = factor(outcome_pneumothorax, levels = c("No","Yes"))
  )

  # Ensure factor columns' levels match training recipe expectations
  # Skip tumor_morphology (already translated to English above)
  skip_vars <- c("tumor_morphology", "outcome_pneumothorax")
  for (v in setdiff(names(ref_levels), skip_vars)) {
    if (v %in% names(df) && is.factor(df[[v]])) {
      current_levs <- levels(df[[v]])
      target_levs  <- ref_levels[[v]]
      new_levs <- setdiff(current_levs, target_levs)
      if (length(new_levs) > 0) {
        df[[v]] <- suppressWarnings(factor(as.character(df[[v]]), levels = target_levs))
      }
    }
  }

  # --- Impute missing values (training data had 0 missing after MICE) ---
  # Use training medians for numeric, modes for factors
  tr_num_median <- list(
    age=59, bmi=22.8, tumor_size_mm=12, wbc=5.78, neutrophils=3.32,
    lymphocytes=1.63, monocytes=0.45, eosinophils=0.13, basophils=0.03,
    hemoglobin=142, platelets=211, albumin=44.4, alt=21, ast=23, ldh=188,
    fibrinogen=3.22, pt=12.7, d_dimer=0.435,
    procalcitonin=0.07, cyfra21_1=2.67, nse=13.1, afp=3.24, cea=1.82, scc=0.9,
    ablation_number=2, mean_power=40, max_power=40,
    max_ablation_time=4, total_ablation_time=9
  )
  tr_fact_mode <- list(
    sex="Female", smoking_history="Yes", prior_ipsilateral_lung_rt="No",
    prior_ipsilateral_lung_surgery="No", prior_chemotherapy="Yes",
    pulmonary_chemotherapy="No", tumor_location="RUL",
    tumor_pleura_distance="Far", fissure_involvement="No",
    tumor_morphology="Solid", metastatic_tumor="No", tnm_stage="III-IV",
    ablation_type="Microwave"
  )

  for (v in names(df)) {
    if (v == "outcome_pneumothorax") next
    x <- df[[v]]
    na_idx <- is.na(x)
    if (!any(na_idx)) next
    if (v %in% names(tr_num_median)) {
      df[[v]][na_idx] <- tr_num_median[[v]]
    } else if (v %in% names(tr_fact_mode)) {
      df[[v]][na_idx] <- tr_fact_mode[[v]]
    }
  }

  # Final: force numeric columns (recipe_z needs them numeric)
  numeric_cols <- c("age","bmi","tumor_size_mm","wbc","neutrophils","lymphocytes",
    "monocytes","eosinophils","basophils","hemoglobin","platelets","albumin",
    "alt","ast","ldh","fibrinogen","pt","d_dimer","procalcitonin","cyfra21_1",
    "nse","afp","cea","scc","ablation_number","mean_power","max_power",
    "max_ablation_time","total_ablation_time")
  for (v in intersect(numeric_cols, names(df))) {
    if (!is.numeric(df[[v]])) {
      df[[v]] <- suppressWarnings(as.numeric(as.character(df[[v]])))
    }
  }

  cat(sprintf("    N=%d, Events=%d (%.1f%%)\n",
              nrow(df), sum(df$outcome_pneumothorax=="Yes",na.rm=TRUE),
              mean(df$outcome_pneumothorax=="Yes",na.rm=TRUE)*100))
  df
}

# ============================================================
# 3. Internal Bootstrap Validation
# ============================================================
cat("[3/5] Internal Bootstrap validation...\n")

# Apply recipes to training data to get final feature matrix
df_tr_baked <- bake(recipe_oh, new_data = df_imp)
df_tr_z <- bake(recipe_z, new_data = df_tr_baked)

X_tr <- df_tr_z %>% select(all_of(feat_top15))
y_tr <- df_tr_z$outcome_pneumothorax

cat(sprintf("  Training matrix: %d x %d\n", nrow(X_tr), ncol(X_tr)))

# Bootstrap OOB validation
n_boot <- 200
cat(sprintf("  Bootstrap: %d iterations...\n", n_boot))

boot_results <- map_dfr(1:n_boot, function(b) {
  idx_in <- sample(nrow(X_tr), replace = TRUE)
  idx_oob <- setdiff(seq_len(nrow(X_tr)), unique(idx_in))
  if (length(idx_oob) < 10 || length(unique(y_tr[idx_in])) < 2) return(NULL)

  n_pos <- sum(y_tr[idx_in] == "Yes")
  n_neg <- sum(y_tr[idx_in] == "No")

  rf_b <- randomForest(
    x = X_tr[idx_in, , drop=FALSE], y = y_tr[idx_in],
    ntree = 500, mtry = 4, nodesize = 10,
    sampsize = c("No"=min(n_neg,n_pos*3),"Yes"=n_pos))

  pred_oob <- predict(rf_b, newdata=X_tr[idx_oob,,drop=FALSE], type="prob")[,"Yes"]
  r_oob <- roc(y_tr[idx_oob], pred_oob, levels=c("No","Yes"), direction="<")

  pred_app <- predict(rf_b, newdata=X_tr[idx_in,,drop=FALSE], type="prob")[,"Yes"]
  r_app <- roc(y_tr[idx_in], pred_app, levels=c("No","Yes"), direction="<")

  tibble(AUC_App = as.numeric(auc(r_app)),
         AUC_OOB = as.numeric(auc(r_oob)),
         Brier_OOB = mean((pred_oob - as.numeric(y_tr[idx_oob]=="Yes"))^2))
})

boot_auc <- mean(boot_results$AUC_OOB, na.rm=TRUE)
boot_auc_ci <- quantile(boot_results$AUC_OOB, c(0.025, 0.975), na.rm=TRUE)
boot_brier <- mean(boot_results$Brier_OOB, na.rm=TRUE)
boot_optimism <- mean(boot_results$AUC_App - boot_results$AUC_OOB, na.rm=TRUE)

cat(sprintf("  Bootstrap OOB AUC: %.3f (95%%CI: %.3f-%.3f)\n",
            boot_auc, boot_auc_ci[1], boot_auc_ci[2]))
cat(sprintf("  Optimism: %.4f, Brier: %.4f\n", boot_optimism, boot_brier))

# Apparent performance
pred_tr <- predict(rf_model, newdata=as.data.frame(X_tr), type="prob")[,"Yes"]
roc_tr <- roc(y_tr, pred_tr, levels=c("No","Yes"), direction="<")
app_auc <- as.numeric(auc(roc_tr))

# ============================================================
# 4. External Validation
# ============================================================
cat("[4/5] External validation...\n")

# Pre-compute training medians/modes for imputation
tr_medians <- list()
tr_modes   <- list()
for (v in names(df_imp)) {
  if (is.numeric(df_imp[[v]])) {
    tr_medians[[v]] <- median(df_imp[[v]], na.rm = TRUE)
  } else if (is.factor(df_imp[[v]]) && v != "outcome_pneumothorax") {
    tbl <- table(df_imp[[v]])
    tr_modes[[v]] <- names(tbl)[which.max(tbl)]
  }
}

evaluate <- function(df_processed, center_name) {
  # Apply recipes (data already imputed in preprocess_external)
  df_oh <- bake(recipe_oh, new_data = df_processed)
  df_z  <- bake(recipe_z,  new_data = df_oh)

  # Outcome and features
  valid_idx <- !is.na(df_z$outcome_pneumothorax)
  X <- df_z[valid_idx, feat_top15, drop=FALSE]
  y <- df_z$outcome_pneumothorax[valid_idx]

  if (nrow(X) < 5) return(NULL)

  # Clean NAs in feature matrix (replace with 0 = training mean for z-scored data)
  X_mat <- as.data.frame(X)
  X_mat[is.na(X_mat)] <- 0

  # Predict
  pred <- predict(rf_model, newdata=X_mat, type="prob")[,"Yes"]

  # ROC
  r <- roc(y, pred, levels=c("No","Yes"), direction="<")
  auc_v <- as.numeric(auc(r))
  ci <- ci.auc(r, method="delong")

  # Brier
  brier_v <- mean((pred - as.numeric(y=="Yes"))^2)

  # At threshold 0.30
  cls <- factor(ifelse(pred >= 0.30, "Yes", "No"), levels=c("No","Yes"))

  tibble(
    Center = center_name, N = nrow(X),
    Events = sum(y=="Yes"), EventRate = mean(y=="Yes"),
    AUC = auc_v, AUC_CI_low = ci[1], AUC_CI_high = ci[3],
    Brier = brier_v,
    Sensitivity = sens_vec(y, cls, event_level="second"),
    Specificity = spec_vec(y, cls, event_level="second"),
    Accuracy = accuracy_vec(y, cls, event_level="second")
  )
}

# Process B and C
df_b <- preprocess_external("C:/Users/Administrator/Desktop/B.xlsx", "Center B")
df_c <- preprocess_external("C:/Users/Administrator/Desktop/C.xlsx", "Center C")

res_b <- evaluate(df_b, "Center B")
res_c <- evaluate(df_c, "Center C")

# Pooled
df_bc <- bind_rows(df_b, df_c)
res_pool <- evaluate(df_bc, "Pooled (B+C)")

# Combined results
res_int_app <- tibble(Center="Training (Apparent)", N=nrow(X_tr),
  Events=sum(y_tr=="Yes"), EventRate=mean(y_tr=="Yes"),
  AUC=app_auc, AUC_CI_low=NA, AUC_CI_high=NA,
  Brier=mean((pred_tr-as.numeric(y_tr=="Yes"))^2),
  Sensitivity=NA, Specificity=NA, Accuracy=NA)

res_int_boot <- tibble(Center="Training (Bootstrap OOB)", N=nrow(X_tr),
  Events=sum(y_tr=="Yes"), EventRate=mean(y_tr=="Yes"),
  AUC=boot_auc, AUC_CI_low=boot_auc_ci[1], AUC_CI_high=boot_auc_ci[2],
  Brier=boot_brier, Sensitivity=NA, Specificity=NA, Accuracy=NA)

all_res <- bind_rows(res_int_app, res_int_boot, res_b, res_c, res_pool)
write_csv(all_res, file.path(tab_dir, "Table_ExternalValidation_v2.csv"))

cat("\n=== Validation Results ===\n")
print(all_res %>% select(Center, N, Events, AUC, AUC_CI_low, AUC_CI_high, Brier),
      n=20, width=120)

# ============================================================
# 5. Figures
# ============================================================
cat("[5/5] Generating figures...\n")

# ROC
roc_data <- function(df_proc, label, color) {
  df_oh <- bake(recipe_oh, new_data=df_proc)
  df_z  <- bake(recipe_z, new_data=df_oh)
  v <- !is.na(df_z$outcome_pneumothorax)
  X <- df_z[v, feat_top15, drop=FALSE]
  X_mat <- as.data.frame(X)
  X_mat[is.na(X_mat)] <- 0
  y <- df_z$outcome_pneumothorax[v]
  pred <- predict(rf_model, newdata=X_mat, type="prob")[,"Yes"]
  r <- roc(y, pred, levels=c("No","Yes"), direction="<")
  df <- tibble(spec=r$specificities, sens=r$sensitivities) %>% arrange(spec) %>%
    mutate(FPR=1-spec)
  list(df=df, auc=as.numeric(auc(r)), label=label, color=color, pred=pred, y=y)
}

rd_tr <- roc_data(df_imp, "Training (A)", ngrey)
rd_b  <- roc_data(df_b, "Center B", nblue)
rd_c  <- roc_data(df_c, "Center C", norange)
rd_p  <- roc_data(df_bc, "Pooled (B+C)", nred)

p_roc <- ggplot() +
  geom_abline(intercept=0, slope=1, linetype="dashed", color=ngrey, linewidth=0.4) +
  geom_line(data=rd_tr$df, aes(FPR, sens), color=ngrey, linewidth=0.8) +
  geom_line(data=rd_b$df, aes(FPR, sens), color=nblue, linewidth=0.8) +
  geom_line(data=rd_c$df, aes(FPR, sens), color=norange, linewidth=0.8) +
  geom_line(data=rd_p$df, aes(FPR, sens), color=nred, linewidth=1.0) +
  annotate("text", x=0.62, y=0.32, color=ngrey, size=3.5, hjust=0,
           label=sprintf("Training (A): AUC=%.3f", rd_tr$auc)) +
  annotate("text", x=0.62, y=0.26, color=nblue, size=3.5, hjust=0,
           label=sprintf("Center B: AUC=%.3f (95%%CI %.3f-%.3f)",
                         rd_b$auc, res_b$AUC_CI_low, res_b$AUC_CI_high)) +
  annotate("text", x=0.62, y=0.20, color=norange, size=3.5, hjust=0,
           label=sprintf("Center C: AUC=%.3f (95%%CI %.3f-%.3f)",
                         rd_c$auc, res_c$AUC_CI_low, res_c$AUC_CI_high)) +
  annotate("text", x=0.62, y=0.14, color=nred, size=3.5, hjust=0,
           label=sprintf("Pooled (B+C): AUC=%.3f (%.3f-%.3f)",
                         rd_p$auc, res_pool$AUC_CI_low, res_pool$AUC_CI_high)) +
  coord_equal() +
  labs(title="ROC Curves: Internal + External Validation",
       subtitle=sprintf("RF model (Top 15); Bootstrap OOB AUC=%.3f", boot_auc),
       x="1 - Specificity", y="Sensitivity") +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_ROC_v2.png"), p_roc, w=8, h=7.5, dpi=300, bg="white")

# Calibration
calib_df <- bind_rows(
  tibble(pred=rd_tr$pred, obs=as.numeric(rd_tr$y=="Yes"), Center="Training (A)"),
  tibble(pred=rd_b$pred, obs=as.numeric(rd_b$y=="Yes"), Center="Center B"),
  tibble(pred=rd_c$pred, obs=as.numeric(rd_c$y=="Yes"), Center="Center C"),
  tibble(pred=rd_p$pred, obs=as.numeric(rd_p$y=="Yes"), Center="Pooled (B+C)")
) %>%
  mutate(bin=cut(pred, breaks=seq(0,1,0.1), include.lowest=TRUE,
                 labels=seq(0.05,0.95,0.1))) %>%
  group_by(Center, bin) %>%
  summarise(pred_m=mean(pred), obs_r=mean(obs), n=n(), .groups="drop") %>%
  filter(!is.na(bin))

p_cal <- ggplot(calib_df, aes(pred_m, obs_r, color=Center)) +
  geom_abline(intercept=0, slope=1, linetype="dashed", color=ngrey, linewidth=0.4) +
  geom_point(aes(size=n), alpha=0.8) + geom_line(linewidth=0.7) +
  scale_color_manual(values=c("Training (A)"=ngrey,"Center B"=nblue,
                               "Center C"=norange,"Pooled (B+C)"=nred)) +
  scale_size_continuous(range=c(2,8), guide="none") + coord_equal() +
  labs(title="Calibration: Internal + External", x="Predicted", y="Observed", color=NULL) +
  theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_Calibration_v2.png"), p_cal, w=8, h=7, dpi=300, bg="white")

# Forest plot
p_for <- all_res %>%
  filter(!is.na(AUC_CI_low)) %>%
  mutate(Center=factor(Center, levels=rev(c("Training (Bootstrap OOB)",
         "Center B","Center C","Pooled (B+C)")))) %>%
  ggplot(aes(AUC, Center, color=Center)) +
  geom_point(size=4) +
  geom_errorbarh(aes(xmin=AUC_CI_low, xmax=AUC_CI_high), height=0.2, linewidth=1) +
  geom_text(aes(label=sprintf("%.3f", AUC)), vjust=-1.2, size=3.5, fontface="bold") +
  scale_color_manual(values=c("Training (Bootstrap OOB)"=npurple,
                               "Center B"=nblue,"Center C"=norange,
                               "Pooled (B+C)"=nred), guide="none") +
  scale_x_continuous(limits=c(0.4,1.0), breaks=seq(0.4,1,0.1)) +
  geom_vline(xintercept=0.5, linetype="dashed", color=ngrey, linewidth=0.4) +
  labs(title="AUC Forest Plot: Internal + External Validation",
       subtitle="Random Forest (Top 15); DeLong 95% CI for external",
       x="AUC (95% CI)", y=NULL) + theme_nature(11)
ggsave(file.path(fig_dir, "Figure_Validation_Forest_v2.png"), p_for, w=9, h=4.5, dpi=300, bg="white")

# Composite
p_comp <- (p_roc | p_cal) / p_for + plot_layout(heights=c(2,1)) +
  plot_annotation(title="External Validation: RF Pneumothorax Prediction Model",
    subtitle=sprintf("Centers B (n=%d) + C (n=%d)", res_b$N, res_c$N),
    theme=theme(plot.title=element_text(face="bold",size=14)))
ggsave(file.path(fig_dir, "Figure_Validation_Composite_v2.png"), p_comp, w=16, h=14, dpi=300, bg="white")

# ============================================================
# Summary
# ============================================================
cat("\n========================================\n")
cat("Step 8 v2: Validation — COMPLETE\n========================================\n")
cat(sprintf("Internal Bootstrap OOB AUC: %.3f (%.3f-%.3f)\n", boot_auc, boot_auc_ci[1], boot_auc_ci[2]))
cat(sprintf("Center B: AUC=%.3f (%.3f-%.3f) N=%d Events=%d\n",
            res_b$AUC, res_b$AUC_CI_low, res_b$AUC_CI_high, res_b$N, res_b$Events))
cat(sprintf("Center C: AUC=%.3f (%.3f-%.3f) N=%d Events=%d\n",
            res_c$AUC, res_c$AUC_CI_low, res_c$AUC_CI_high, res_c$N, res_c$Events))
cat(sprintf("Pooled:   AUC=%.3f (%.3f-%.3f) N=%d Events=%d\n",
            res_pool$AUC, res_pool$AUC_CI_low, res_pool$AUC_CI_high, res_pool$N, res_pool$Events))
cat("========================================\n")
