# ============================================================
# Step 1: 数据清洗 — 异常值检测 + MICE多重插补 + CC敏感性分析
# 研究：基于机器学习与多源临床信息的肺肿瘤消融术后
#       需干预气胸风险预测模型构建及其临床转化的研究
# Nature 期刊风格图表输出
# ============================================================
rm(list = ls())
set.seed(2026)

library(tidyverse)
library(readxl)
library(janitor)
library(skimr)
library(naniar)
library(mice)
library(ggplot2)
library(ggpubr)
library(patchwork)

# ---- 路径设置 ----
data_file  <- "C:/Users/Administrator/Desktop/A.xlsx"
out_dir    <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir    <- file.path(out_dir, "figure")
tab_dir    <- file.path(out_dir, "table")

dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

# Nature 期刊配色方案
nature_blue   <- "#4472C4"
nature_red    <- "#C00000"
nature_green  <- "#548235"
nature_orange <- "#ED7D31"
nature_purple <- "#7030A0"
nature_grey   <- "#7F7F7F"
nature_colors <- c(nature_blue, nature_red, nature_green, nature_orange, nature_purple, nature_grey)

# Nature 期刊 ggplot2 主题
theme_nature <- function(base_size = 10) {
  theme_classic(base_size = base_size) +
  theme(
    plot.title        = element_text(face = "bold", size = base_size + 1, color = "black"),
    plot.subtitle     = element_text(size = base_size - 1, color = "grey40"),
    axis.title        = element_text(size = base_size, color = "black"),
    axis.text         = element_text(size = base_size - 1, color = "black"),
    axis.line         = element_line(color = "black", linewidth = 0.4),
    axis.ticks        = element_line(color = "black", linewidth = 0.4),
    legend.title      = element_text(size = base_size - 1),
    legend.text       = element_text(size = base_size - 2),
    legend.position   = "bottom",
    panel.grid.major  = element_line(color = "grey90", linewidth = 0.2),
    panel.grid.minor  = element_blank(),
    strip.background  = element_rect(fill = "grey95", color = "grey80"),
    strip.text        = element_text(size = base_size - 1, face = "bold"),
    plot.margin       = margin(12, 12, 8, 8)
  )
}

# ============================================================
# 1. 导入与变量英文化
# ============================================================
cat("===== Step 1: 数据清洗 =====\n\n")
cat("[1/6] 导入训练队列A...\n")

df_raw <- read_excel(data_file)

# 中→英列名映射
name_map <- c(
  "sex"                           = "性别描述",
  "age"                           = "年龄",
  "bmi"                           = "BMI",
  "smoking_history"               = "吸烟史",
  "prior_ipsilateral_lung_rt"     = "既往同侧肺放疗史",
  "prior_ipsilateral_lung_surgery"= "既往同侧肺手术史",
  "prior_chemotherapy"            = "既往化疗史",
  "pulmonary_chemotherapy"        = "是否肺部化疗",
  "tumor_location"                = "肿瘤位置",
  "tumor_pleura_distance"         = "肿瘤与胸膜距离",
  "fissure_involvement"           = "是否位于叶间裂",
  "tumor_size_mm"                 = "肿瘤大小",
  "tumor_morphology"              = "肿瘤形态",
  "metastatic_tumor"              = "是否转移瘤",
  "tnm_stage"                     = "肿瘤分期0-V",
  "wbc"                           = "白细胞",
  "neutrophils"                   = "中性粒细胞",
  "lymphocytes"                   = "淋巴细胞",
  "monocytes"                     = "单核细胞",
  "eosinophils"                   = "嗜酸性粒细胞",
  "basophils"                     = "嗜碱性粒细胞",
  "hemoglobin"                    = "血红蛋白",
  "platelets"                     = "血小板",
  "albumin"                       = "白蛋白",
  "alt"                           = "谷丙转氨酶",
  "ast"                           = "谷草转氨酶",
  "ldh"                           = "乳酸脱氢酶",
  "fibrinogen"                    = "纤维蛋白原",
  "pt"                            = "凝血酶原时间",
  "d_dimer"                       = "D-二聚体",
  "procalcitonin"                 = "降钙素原",
  "cyfra21_1"                     = "细胞角蛋白19片段",
  "nse"                           = "神经元特异性烯醇化酶",
  "afp"                           = "甲胎蛋白",
  "cea"                           = "癌胚抗原",
  "scc"                           = "鳞状抗原",
  "ablation_type"                 = "手术名称",
  "ablation_number"               = "消融次数",
  "mean_power"                    = "平均功率",
  "max_power"                     = "最大功率",
  "max_ablation_time"             = "单次最长消融时间",
  "total_ablation_time"           = "总消融时间",
  "pneumothorax_raw"              = "气胸",
  "lung_compression"              = "肺压缩"
)

df <- df_raw %>% rename(!!!name_map)

# ============================================================
# 2. 变量类型修正
# ============================================================
cat("[2/6] 变量类型修正...\n")

# 2a. 字符型实验室变量 → numeric
char_to_numeric <- function(x) {
  x_clean <- str_trim(as.character(x))
  x_clean[x_clean %in% c("NA", "", "N/A", "null", "NULL", "阴性", "阳性")] <- NA_character_
  as.numeric(x_clean)
}

lab_vars <- c("neutrophils", "lymphocytes", "monocytes", "eosinophils",
              "basophils", "d_dimer", "procalcitonin", "cyfra21_1",
              "nse", "afp", "cea", "scc")

df <- df %>% mutate(across(all_of(lab_vars), char_to_numeric))

# 2b. 分类变量 → factor (统一处理)
binarize <- function(x) {
  x <- str_trim(as.character(x))
  x[x %in% c("NA", "", "N/A")] <- NA_character_
  x <- case_when(
    x %in% c("是", "Yes", "yes", "1", "有") ~ "Yes",
    x %in% c("否", "No", "no", "0", "无")  ~ "No",
    TRUE ~ x
  )
  factor(x)
}

cat_vars_binary <- c("smoking_history", "prior_ipsilateral_lung_rt",
                     "prior_ipsilateral_lung_surgery", "prior_chemotherapy",
                     "pulmonary_chemotherapy", "fissure_involvement",
                     "metastatic_tumor")

df <- df %>% mutate(across(all_of(cat_vars_binary), binarize))

# tumor_pleura_distance: 近/远 → Near/Far
df <- df %>% mutate(
  tumor_pleura_distance = case_when(
    str_trim(as.character(tumor_pleura_distance)) == "近" ~ "Near",
    str_trim(as.character(tumor_pleura_distance)) == "远" ~ "Far",
    TRUE ~ NA_character_
  ),
  tumor_pleura_distance = factor(tumor_pleura_distance, levels = c("Near", "Far"))
)

# sex: 男/女 → Male/Female
df <- df %>% mutate(
  sex = case_when(
    str_trim(as.character(sex)) == "男" ~ "Male",
    str_trim(as.character(sex)) == "女" ~ "Female",
    TRUE ~ NA_character_
  ),
  sex = factor(sex, levels = c("Female", "Male"))
)

# tumor_location: 标准化
df <- df %>% mutate(
  tumor_location = str_trim(as.character(tumor_location)),
  tumor_location = case_when(
    tumor_location %in% c("NA", "", "N/A") ~ NA_character_,
    TRUE ~ tumor_location
  ),
  tumor_location = factor(tumor_location)
)

# tumor_morphology: 标准化
df <- df %>% mutate(
  tumor_morphology = str_trim(as.character(tumor_morphology)),
  tumor_morphology = case_when(
    tumor_morphology %in% c("NA", "", "N/A") ~ NA_character_,
    TRUE ~ tumor_morphology
  ),
  tumor_morphology = factor(tumor_morphology)
)

# tnm_stage: 标准化
df <- df %>% mutate(
  tnm_stage = str_trim(as.character(tnm_stage)),
  tnm_stage = case_when(
    tnm_stage %in% c("NA", "", "N/A") ~ NA_character_,
    TRUE ~ tnm_stage
  ),
  tnm_stage = factor(tnm_stage)
)

# ablation_type: 标准化
df <- df %>% mutate(
  ablation_type = str_trim(as.character(ablation_type)),
  ablation_type = case_when(
    ablation_type %in% c("NA", "", "N/A") ~ NA_character_,
    str_detect(ablation_type, "微波") ~ "Microwave",
    str_detect(ablation_type, "射频") ~ "Radiofrequency",
    TRUE ~ ablation_type
  ),
  ablation_type = factor(ablation_type)
)

# ============================================================
# 3. 结局变量定义
# ============================================================
cat("[3/6] 定义结局变量...\n")

# 气胸 → binary
df <- df %>% mutate(
  pneumothorax_yn = case_when(
    str_trim(as.character(pneumothorax_raw)) %in% c("是") ~ "Yes",
    str_trim(as.character(pneumothorax_raw)) %in% c("否") ~ "No",
    TRUE ~ NA_character_
  )
)

# 肺压缩 → ordered category
df <- df %>% mutate(
  lung_compression = str_trim(as.character(lung_compression)),
  lung_compression_cat = case_when(
    lung_compression == "大-中等量" ~ "Moderate-Large",
    lung_compression == "少量"     ~ "Small",
    lung_compression == "无"       ~ "None",
    TRUE ~ NA_character_
  ),
  lung_compression_cat = factor(lung_compression_cat,
                                levels = c("None", "Small", "Moderate-Large"),
                                ordered = TRUE)
)

# 主要结局: 需干预气胸 = 气胸=是 AND 肺压缩=大-中等量
df <- df %>% mutate(
  outcome_pneumothorax = case_when(
    pneumothorax_yn == "Yes" & lung_compression_cat == "Moderate-Large" ~ "Yes",
    pneumothorax_yn == "No"  ~ "No",
    # 有气胸但肺压缩为少量/未知→归为No（不需干预）
    pneumothorax_yn == "Yes" & lung_compression_cat %in% c("Small", "None") ~ "No",
    TRUE ~ NA_character_
  ),
  outcome_pneumothorax = factor(outcome_pneumothorax, levels = c("No", "Yes"))
)

cat(sprintf("  结局分布: No=%d, Yes=%d (%.1f%%)\n",
            sum(df$outcome_pneumothorax == "No", na.rm = TRUE),
            sum(df$outcome_pneumothorax == "Yes", na.rm = TRUE),
            mean(df$outcome_pneumothorax == "Yes", na.rm = TRUE) * 100))

# ============================================================
# 4. 异常值检测 — 箱线图
# ============================================================
cat("[4/6] 异常值检测（箱线图）...\n")

# 所有连续变量
cont_vars <- df %>%
  select(where(is.numeric), -matches("lung_compression_num|pneumothorax")) %>%
  names()

# 计算每个变量的异常值
outlier_summary <- map_dfr(cont_vars, function(v) {
  x <- df[[v]]
  x_clean <- x[!is.na(x)]
  if (length(x_clean) < 10) return(NULL)

  Q1 <- quantile(x_clean, 0.25, na.rm = TRUE)
  Q3 <- quantile(x_clean, 0.75, na.rm = TRUE)
  IQR <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR

  low_out  <- sum(x_clean < lower, na.rm = TRUE)
  high_out <- sum(x_clean > upper, na.rm = TRUE)

  tibble(
    Variable        = v,
    N               = length(x_clean),
    Mean            = mean(x_clean),
    SD              = sd(x_clean),
    Median          = median(x_clean),
    Q1              = Q1,
    Q3              = Q3,
    IQR             = IQR,
    Lower_Bound     = lower,
    Upper_Bound     = upper,
    Low_Outliers    = low_out,
    High_Outliers   = high_out,
    Total_Outliers  = low_out + high_out,
    Pct_Outliers    = round((low_out + high_out) / length(x_clean) * 100, 2),
    Min             = min(x_clean),
    Max             = max(x_clean)
  )
}) %>% arrange(desc(Pct_Outliers))

cat("  异常值汇总:\n")
print(outlier_summary, n = 30)

# 保存异常值汇总表
write_csv(outlier_summary, file.path(tab_dir, "Table_OutlierSummary.csv"))

# ---- 箱线图（分页，Nature风格） ----
# 为每个变量生成独立的优雅箱线图，然后合并分页
n_vars <- length(cont_vars)
vars_per_page <- 6
n_pages <- ceiling(n_vars / vars_per_page)

for (page in 1:n_pages) {
  idx_start <- (page - 1) * vars_per_page + 1
  idx_end   <- min(page * vars_per_page, n_vars)
  page_vars <- cont_vars[idx_start:idx_end]

  # 整理为长格式
  df_long <- df %>%
    select(all_of(page_vars)) %>%
    pivot_longer(everything(), names_to = "Variable", values_to = "Value") %>%
    filter(!is.na(Value)) %>%
    mutate(Variable = factor(Variable, levels = page_vars))

  p <- ggplot(df_long, aes(x = Variable, y = Value)) +
    geom_boxplot(aes(fill = Variable), width = 0.6, outlier.color = nature_red,
                 outlier.size = 1.2, outlier.alpha = 0.6, linewidth = 0.35) +
    scale_fill_manual(values = rep(nature_colors, length.out = length(page_vars)), guide = "none") +
    facet_wrap(~ Variable, scales = "free", ncol = 2) +
    labs(
      title = if(page == 1) "Boxplot of Continuous Variables with Outlier Detection" else NULL,
      subtitle = if(page == 1) sprintf("Training Cohort A (n = %d), page %d/%d", nrow(df), page, n_pages) else sprintf("Page %d/%d", page, n_pages),
      x = NULL, y = "Value"
    ) +
    theme_nature(9) +
    theme(
      axis.text.x = element_blank(),
      axis.ticks.x = element_blank(),
      strip.text = element_text(size = 7.5, face = "bold"),
      panel.grid.major.x = element_blank()
    )

  ggsave(file.path(fig_dir, sprintf("Figure_Boxplot_page%d.png", page)),
         p, width = 10, height = 8, dpi = 300, bg = "white")
  cat(sprintf("  Boxplot page %d/%d saved (%d variables)\n", page, n_pages, length(page_vars)))
}

# ---- 高异常值变量摘要图 ----
top_outlier_vars <- outlier_summary %>%
  filter(Total_Outliers > 0) %>%
  slice_max(Pct_Outliers, n = 12)

if (nrow(top_outlier_vars) > 0) {
  p_top <- ggplot(top_outlier_vars, aes(x = Pct_Outliers, y = reorder(Variable, Pct_Outliers))) +
    geom_bar(stat = "identity", fill = nature_red, alpha = 0.8, width = 0.7) +
    geom_text(aes(label = sprintf("%.0f (%.1f%%)", Total_Outliers, Pct_Outliers)),
              hjust = -0.1, size = 2.8) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
    labs(
      title = "Variables with Highest Outlier Rates",
      subtitle = "IQR method (Q1 - 1.5×IQR, Q3 + 1.5×IQR)",
      x = "Outlier percentage (%)", y = NULL
    ) +
    theme_nature(10)

  ggsave(file.path(fig_dir, "Figure_OutlierSummary.png"),
         p_top, width = 9, height = 5.5, dpi = 300, bg = "white")
}

# ============================================================
# 5. 多重插补 (MICE)
# ============================================================
cat("[5/6] MICE 多重插补...\n")

# 选择建模变量（排除原始中文字段和中间变量）
model_vars <- df %>%
  select(
    # Demographics
    age, sex, bmi, smoking_history,
    # Prior treatment
    prior_ipsilateral_lung_rt, prior_ipsilateral_lung_surgery, prior_chemotherapy,
    pulmonary_chemotherapy,
    # Tumor characteristics
    tumor_location, tumor_pleura_distance, fissure_involvement,
    tumor_size_mm, tumor_morphology, metastatic_tumor, tnm_stage,
    # Lab values
    wbc, neutrophils, lymphocytes, monocytes, eosinophils, basophils,
    hemoglobin, platelets, albumin, alt, ast, ldh,
    fibrinogen, pt, d_dimer,
    # Tumor markers
    procalcitonin, cyfra21_1, nse, afp, cea, scc,
    # Ablation parameters
    ablation_type, ablation_number, mean_power, max_power,
    max_ablation_time, total_ablation_time,
    # Outcome
    outcome_pneumothorax
  ) %>%
  names()

df_model <- df %>% select(all_of(model_vars))

# 缺失值总览
missing_before <- df_model %>%
  summarise(across(everything(), ~ sum(is.na(.)))) %>%
  pivot_longer(everything(), names_to = "Variable", values_to = "N_Missing_Before")

cat(sprintf("  建模变量数: %d\n", length(model_vars)))
cat(sprintf("  插补前总缺失: %d cells\n", sum(is.na(df_model))))

# ---- MICE 配置 ----
# 为每列选择适当的插补方法
imp_method <- rep("pmm", ncol(df_model))
names(imp_method) <- names(df_model)

# 二分类factor → logreg
binary_vars <- names(which(sapply(df_model, function(x) {
  is.factor(x) && length(levels(x)) == 2
})))
imp_method[binary_vars] <- "logreg"

# 多分类factor → polyreg (n > 2)
multi_vars <- names(which(sapply(df_model, function(x) {
  is.factor(x) && length(levels(x)) > 2
})))
imp_method[multi_vars] <- "polyreg"

cat("  插补方法:\n")
print(table(imp_method))

# 创建预测矩阵（排除outcome作为预测子）
pred_mat <- make.predictorMatrix(df_model)
pred_mat[, "outcome_pneumothorax"] <- 0  # 结局不用于插补预测

# 执行MICE
n_imputations <- 5
max_iterations <- 20

cat(sprintf("  执行 MICE: m=%d, maxit=%d\n", n_imputations, max_iterations))
imp <- mice(df_model, m = n_imputations, maxit = max_iterations,
            method = imp_method, predictorMatrix = pred_mat,
            seed = 2026, printFlag = TRUE)

# ---- 插补收敛诊断 ----
# 绘制部分变量的迭代轨迹
trace_vars <- intersect(c("age", "bmi", "tumor_size_mm", "wbc", "hemoglobin",
                          "albumin", "mean_power", "total_ablation_time"),
                        names(df_model))

png(file.path(fig_dir, "Figure_MICE_Convergence.png"),
    width = 12, height = 10, units = "in", res = 300, bg = "white")
plot(imp, trace_vars)
dev.off()
cat("  MICE 收敛图已保存\n")

# ---- 提取完整数据集 ----
# 使用第1个插补数据集作为主要分析集
df_imputed <- complete(imp, 1)

# 所有5个数据集列表（用于后续敏感性分析）
imputed_list <- lapply(1:n_imputations, function(i) complete(imp, i))

# 确保factor级别一致
df_imputed <- df_imputed %>% mutate(across(where(is.factor), ~ factor(.x)))

cat(sprintf("  插补后数据集: %d rows × %d columns\n", nrow(df_imputed), ncol(df_imputed)))
cat(sprintf("  插补后结局分布: No=%d, Yes=%d (%.1f%%)\n",
            sum(df_imputed$outcome_pneumothorax == "No"),
            sum(df_imputed$outcome_pneumothorax == "Yes"),
            mean(df_imputed$outcome_pneumothorax == "Yes") * 100))

# ---- 插补前后分布对比 ----
# 选择关键变量绘制密度对比图
key_num_vars <- intersect(c("age", "bmi", "tumor_size_mm", "wbc", "neutrophils",
                            "hemoglobin", "platelets", "albumin", "alt", "ast",
                            "ldh", "fibrinogen", "pt", "d_dimer",
                            "ablation_number", "mean_power", "max_power",
                            "max_ablation_time", "total_ablation_time"),
                          names(df_model))

df_compare <- bind_rows(
  df_model %>%
    select(all_of(key_num_vars)) %>%
    mutate(Source = "Before Imputation"),
  df_imputed %>%
    select(all_of(key_num_vars)) %>%
    mutate(Source = "After MICE")
) %>%
  pivot_longer(-Source, names_to = "Variable", values_to = "Value") %>%
  filter(!is.na(Value))

n_key <- length(key_num_vars)
n_pages_density <- ceiling(n_key / 8)

for (page in 1:n_pages_density) {
  idx_s <- (page - 1) * 8 + 1
  idx_e <- min(page * 8, n_key)
  page_vars_d <- key_num_vars[idx_s:idx_e]

  p_dens <- df_compare %>%
    filter(Variable %in% page_vars_d) %>%
    ggplot(aes(x = Value, fill = Source, color = Source)) +
    geom_density(alpha = 0.3, linewidth = 0.5) +
    facet_wrap(~ Variable, scales = "free", ncol = 2) +
    scale_fill_manual(values = c("Before Imputation" = nature_grey,
                                 "After MICE" = nature_blue)) +
    scale_color_manual(values = c("Before Imputation" = nature_grey,
                                  "After MICE" = nature_blue)) +
    labs(
      title = if(page == 1) "Distribution Before vs After MICE Imputation" else NULL,
      subtitle = if(page == 1) sprintf("Density plots, page %d/%d", page, n_pages_density) else sprintf("Page %d/%d", page, n_pages_density),
      x = NULL, y = "Density"
    ) +
    theme_nature(9) +
    theme(strip.text = element_text(size = 7))

  ggsave(file.path(fig_dir, sprintf("Figure_ImputationDensity_page%d.png", page)),
         p_dens, width = 11, height = 9, dpi = 300, bg = "white")
}
cat(sprintf("  插补前后密度对比图 %d pages saved\n", n_pages_density))

# ============================================================
# 6. CC 敏感性分析 (Complete Case Sensitivity Analysis)
# ============================================================
cat("[6/6] Complete Case 敏感性分析...\n")

# 提取完整病例
df_cc <- df_model %>% drop_na()
cat(sprintf("  完整病例: %d / %d (%.1f%%)\n",
            nrow(df_cc), nrow(df_model),
            nrow(df_cc) / nrow(df_model) * 100))

# ---- 6a. 人群特征对比 (Table 1) ----
# 比较CC人群 vs MICE人群的基线特征
library(tableone)

# 定义所有用于Table 1的变量
table1_vars <- setdiff(names(df_model), "outcome_pneumothorax")

# 创建分组变量
df_cc_labeled <- df_cc %>% mutate(Population = "Complete Cases")
df_imp_labeled <- df_imputed %>% mutate(Population = "MICE Imputed")

df_combined <- bind_rows(df_cc_labeled, df_imp_labeled) %>%
  mutate(Population = factor(Population, levels = c("Complete Cases", "MICE Imputed")))

# 为tableone修正变量类型
fact_vars <- names(which(sapply(df_combined[, table1_vars], is.factor)))

tab_cc_vs_mice <- CreateTableOne(
  vars    = table1_vars,
  strata  = "Population",
  data    = df_combined,
  factorVars = fact_vars,
  test    = TRUE,
  smd     = TRUE
)

# 导出
tab_cc_print <- print(tab_cc_vs_mice, smd = TRUE, showAllLevels = TRUE,
                      nonnormal = key_num_vars, noSpaces = TRUE)

write.csv(tab_cc_print, file.path(tab_dir, "Table_CC_vs_MICE_Comparison.csv"))
cat("  CC vs MICE 人群对比表已保存\n")

# ---- 6b. 插补前后变量分布统计对比 ----
dist_comparison <- map_dfr(cont_vars, function(v) {
  if (!v %in% names(df_imputed)) return(NULL)

  before <- df_model[[v]]
  after  <- df_imputed[[v]]

  ks_test <- tryCatch(ks.test(before[!is.na(before)], after[!is.na(after)]),
                       error = function(e) list(p.value = NA, statistic = NA))

  tibble(
    Variable        = v,
    Mean_Before     = mean(before, na.rm = TRUE),
    Mean_After      = mean(after, na.rm = TRUE),
    Mean_Diff       = Mean_After - Mean_Before,
    SD_Before       = sd(before, na.rm = TRUE),
    SD_After        = sd(after, na.rm = TRUE),
    Median_Before   = median(before, na.rm = TRUE),
    Median_After    = median(after, na.rm = TRUE),
    KS_D            = ks_test$statistic,
    KS_P            = ks_test$p.value,
    N_Missing       = sum(is.na(before))
  )
}) %>% arrange(desc(N_Missing))

write_csv(dist_comparison, file.path(tab_dir, "Table_ImputationDistributionCompare.csv"))

# ---- 6c. 可视化: CC vs MICE 关键变量森林图 ----
dist_plot_vars <- dist_comparison %>%
  filter(N_Missing > 10) %>%
  slice_max(N_Missing, n = 15) %>%
  pull(Variable)

if (length(dist_plot_vars) > 0) {
  p_dist <- dist_comparison %>%
    filter(Variable %in% dist_plot_vars) %>%
    mutate(Variable = factor(Variable, levels = rev(dist_plot_vars))) %>%
    ggplot(aes(x = Mean_Diff, y = Variable)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = nature_grey, linewidth = 0.5) +
    geom_point(aes(color = abs(Mean_Diff)), size = 3) +
    scale_color_gradient(low = nature_blue, high = nature_red, guide = "none") +
    labs(
      title = "Mean Difference: MICE Imputed vs Before Imputation",
      subtitle = sprintf("Training Cohort A; CC n=%d, MICE n=%d", nrow(df_cc), nrow(df_imputed)),
      x = expression(Delta * " Mean (After - Before)"), y = NULL
    ) +
    theme_nature(10)

  ggsave(file.path(fig_dir, "Figure_ImputationMeanDiff.png"),
         p_dist, width = 9, height = 5.5, dpi = 300, bg = "white")
}

# ---- 6d. 标准化均值差异 (SMD) 热图 ----
# 计算CC和MICE人群在关键变量上的SMD
smd_data <- map_dfr(intersect(cont_vars, names(df_imputed)), function(v) {
  cc_vals <- df_cc[[v]]
  imp_vals <- df_imputed[[v]]

  # Cohen's d
  pooled_sd <- sqrt((var(cc_vals) + var(imp_vals)) / 2)
  d <- (mean(imp_vals) - mean(cc_vals)) / pooled_sd

  tibble(Variable = v, SMD = abs(d))
}) %>% arrange(desc(SMD))

write_csv(smd_data, file.path(tab_dir, "Table_CCvsMICE_SMD.csv"))

# 生成详细SMD报告
cat("\n  === SMD (CC vs MICE) Top 10 ===\n")
smd_data %>% slice_max(SMD, n = 10) %>%
  mutate(SMD = sprintf("%.4f", SMD)) %>%
  print()

# ---- 6e. 缺失模式可视化 ----
p_miss <- df_model %>%
  select(where(is.numeric)) %>%
  gg_miss_var() +
  labs(title = "Missing Values per Variable (Model Dataset)",
       subtitle = sprintf("Total: %d missing cells (%.2f%%)",
                          sum(is.na(df_model)),
                          sum(is.na(df_model)) / (nrow(df_model) * ncol(df_model)) * 100),
       x = "Number of missing", y = NULL) +
  theme_nature(10)

ggsave(file.path(fig_dir, "Figure_MissingCount.png"),
       p_miss, width = 9, height = 6, dpi = 300, bg = "white")

# 缺失值相关性矩阵（upset或pattern）
p_pattern <- df_model %>%
  select(where(is.numeric), outcome_pneumothorax) %>%
  vis_miss(cluster = TRUE) +
  labs(title = "Missing Data Pattern",
       subtitle = sprintf("Training Cohort A (n = %d)", nrow(df_model))) +
  theme(plot.title = element_text(face = "bold"))

ggsave(file.path(fig_dir, "Figure_MissingPattern_Detailed.png"),
       p_pattern, width = 14, height = 8, dpi = 300, bg = "white")

# ============================================================
# 7. Winsorization (基于异常值检测结果)
# ============================================================
cat("\n[附] 离群值缩尾处理 (Winsorization)...\n")

# 对高异常值比例的变量进行 1st/99th percentile Winsorization
high_outlier_vars <- outlier_summary %>%
  filter(Pct_Outliers > 5) %>%
  pull(Variable)

df_winsorized <- df_imputed

winsor_summary <- map_dfr(cont_vars, function(v) {
  if (!v %in% names(df_winsorized)) return(NULL)
  x <- df_winsorized[[v]]

  lower_pct <- quantile(x, 0.01, na.rm = TRUE)
  upper_pct <- quantile(x, 0.99, na.rm = TRUE)
  n_below <- sum(x < lower_pct, na.rm = TRUE)
  n_above <- sum(x > upper_pct, na.rm = TRUE)

  if (n_below > 0 || n_above > 0) {
    df_winsorized[[v]] <<- pmax(pmin(x, upper_pct), lower_pct)
  }

  tibble(
    Variable   = v,
    Pct1_Lower = lower_pct,
    Pct99_Upper = upper_pct,
    Winsorized_Below = n_below,
    Winsorized_Above = n_above
  )
}) %>% filter(Winsorized_Below > 0 | Winsorized_Above > 0)

write_csv(winsor_summary, file.path(tab_dir, "Table_Winsorization.csv"))

if (nrow(winsor_summary) > 0) {
  cat(sprintf("  Winsorized %d variables (1st/99th percentile)\n", nrow(winsor_summary)))
  print(winsor_summary)
}

# ============================================================
# 8. 保存处理后的数据集
# ============================================================
cat("\n===== 保存处理结果 =====\n")

# 保存多个版本：
# 1. 插补后完整数据 (主要分析用)
saveRDS(df_imputed, file.path(out_dir, "data_imputed.rds"))
write_csv(df_imputed, file.path(out_dir, "data_imputed.csv"))

# 2. 缩尾后数据
saveRDS(df_winsorized, file.path(out_dir, "data_winsorized.rds"))
write_csv(df_winsorized, file.path(out_dir, "data_winsorized.csv"))

# 3. 完整病例数据 (敏感性分析用)
saveRDS(df_cc, file.path(out_dir, "data_complete_cases.rds"))

# 4. MICE对象 (用于后续Rubin's rules合并)
saveRDS(imp, file.path(out_dir, "mice_object.rds"))

# 5. 完整数据 (含中间变量)
saveRDS(df, file.path(out_dir, "data_full.rds"))

# ---- 输出汇总 ----
cat("\n========================================\n")
cat("Step 1: 数据清洗 — 完成！\n")
cat("========================================\n")
cat(sprintf("原始数据: %d rows × %d columns\n", nrow(df_raw), ncol(df_raw)))
cat(sprintf("异常值检测: %d 连续变量, %d 含异常值\n",
            length(cont_vars), sum(outlier_summary$Total_Outliers > 0)))
cat(sprintf("MICE插补: m=%d, 插补后 %d × %d (0 缺失)\n",
            n_imputations, nrow(df_imputed), ncol(df_imputed)))
cat(sprintf("CC敏感性: CC=%d vs MICE=%d (%.1f%% retention)\n",
            nrow(df_cc), nrow(df_imputed),
            nrow(df_cc) / nrow(df_imputed) * 100))
cat(sprintf("Winsorization: %d variables\n", nrow(winsor_summary)))
cat("\n输出文件:\n")
cat(sprintf("  figures/: %d 个图表\n",
            length(list.files(fig_dir, pattern = "\\.png$"))))
cat(sprintf("  tables/:  %d 个表格\n",
            length(list.files(tab_dir, pattern = "\\.csv$"))))
cat(sprintf("  data/:    %d 个R数据文件\n",
            length(list.files(out_dir, pattern = "\\.rds$|\\.csv$"))))
cat("========================================\n")
