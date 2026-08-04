# ============================================================
# 01_import_explore.R — 训练队列A 数据导入与初步探索
# 研究：基于机器学习与多源临床信息的肺肿瘤消融术后
#       需干预气胸风险预测模型构建及其临床转化的研究
# 目标期刊：Nature 系列（npj Digital Medicine / eClinicalMedicine）
# ============================================================
rm(list = ls())
set.seed(2026)

library(tidyverse)
library(readxl)
library(janitor)
library(skimr)
library(naniar)

# ---- 路径设置 ----
data_file   <- "C:/Users/Administrator/Desktop/A.xlsx"
out_dir     <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir     <- file.path(out_dir, "figure")
tab_dir     <- file.path(out_dir, "table")

# ---- 1. 导入数据 ----
cat("===== 导入训练队列A =====\n")
df_raw <- read_excel(data_file)
cat(sprintf("导入完成: %d 行 × %d 列\n\n", nrow(df_raw), ncol(df_raw)))

# ---- 2. 列名英文化（Nature期刊标准命名） ----
# 建立中→英映射表
# rename(new = old), so map: new_name = old_chinese_name
name_map <- c(
  "sex"                        = "性别描述",
  "age"                        = "年龄",
  "bmi"                        = "BMI",
  "smoking_history"            = "吸烟史",
  "prior_ipsilateral_lung_rt"  = "既往同侧肺放疗史",
  "prior_ipsilateral_lung_surgery" = "既往同侧肺手术史",
  "prior_chemotherapy"         = "既往化疗史",
  "pulmonary_chemotherapy"     = "是否肺部化疗",
  "tumor_location"             = "肿瘤位置",
  "tumor_pleura_distance"      = "肿瘤与胸膜距离",
  "fissure_involvement"        = "是否位于叶间裂",
  "tumor_size_mm"              = "肿瘤大小",
  "tumor_morphology"           = "肿瘤形态",
  "metastatic_tumor"           = "是否转移瘤",
  "tnm_stage"                  = "肿瘤分期0-V",
  "wbc"                        = "白细胞",
  "neutrophils"                = "中性粒细胞",
  "lymphocytes"                = "淋巴细胞",
  "monocytes"                   = "单核细胞",
  "eosinophils"                = "嗜酸性粒细胞",
  "basophils"                  = "嗜碱性粒细胞",
  "hemoglobin"                 = "血红蛋白",
  "platelets"                  = "血小板",
  "albumin"                    = "白蛋白",
  "alt"                        = "谷丙转氨酶",
  "ast"                        = "谷草转氨酶",
  "ldh"                        = "乳酸脱氢酶",
  "fibrinogen"                 = "纤维蛋白原",
  "pt"                         = "凝血酶原时间",
  "d_dimer"                    = "D-二聚体",
  "procalcitonin"              = "降钙素原",
  "cyfra21_1"                  = "细胞角蛋白19片段",
  "nse"                        = "神经元特异性烯醇化酶",
  "afp"                        = "甲胎蛋白",
  "cea"                        = "癌胚抗原",
  "scc"                        = "鳞状抗原",
  "ablation_type"              = "手术名称",
  "ablation_number"            = "消融次数",
  "mean_power"                 = "平均功率",
  "max_power"                  = "最大功率",
  "max_ablation_time"          = "单次最长消融时间",
  "total_ablation_time"        = "总消融时间",
  "pneumothorax"               = "气胸",
  "lung_compression"           = "肺压缩"
)

df <- df_raw %>% rename(!!!name_map)

# ---- 3. 结局变量定义 ----
# 气胸 = 发生气胸（是/否）
# 肺压缩 = 肺压缩程度（% 或数值）
cat("===== 结局变量分布 =====\n")
cat("--- 气胸 (pneumothorax) ---\n")
print(table(df$pneumothorax, useNA = "ifany"))
cat(sprintf("气胸发生率: %.1f%%\n\n", mean(df$pneumothorax == "是" | df$pneumothorax == "Yes", na.rm = TRUE) * 100))

cat("--- 肺压缩 (lung_compression) ---\n")
print(summary(df$lung_compression))

# 创建二分类结局变量（用于建模）
# 需干预气胸: 肺压缩 >= 2cm 或 需胸腔闭式引流
# 根据研究方案定义
df <- df %>%
  mutate(
    # 标准化气胸变量为 factor
    pneumothorax_yn = case_when(
      pneumothorax %in% c("是", "Yes", "yes", "1", "有") ~ "Yes",
      pneumothorax %in% c("否", "No", "no", "0", "无") ~ "No",
      TRUE ~ NA_character_
    ),
    # 肺压缩数值化
    lung_compression_num = as.numeric(lung_compression)
  )

# 定义需干预气胸: 气胸为 Yes 且肺压缩 >= 2cm（或>=20%）
# 如无肺压缩数据，则以气胸变量为准
if (sum(!is.na(df$lung_compression_num)) > 10) {
  df <- df %>%
    mutate(
      outcome_pneumothorax = case_when(
        pneumothorax_yn == "Yes" & lung_compression_num >= 20 ~ "Yes",
        pneumothorax_yn == "No" ~ "No",
        # 有气胸但肺压缩具体值未知的情况
        pneumothorax_yn == "Yes" & is.na(lung_compression_num) ~ "Yes",
        TRUE ~ "No"
      ),
      outcome_pneumothorax = factor(outcome_pneumothorax, levels = c("No", "Yes"))
    )
} else {
  df <- df %>%
    mutate(outcome_pneumothorax = factor(pneumothorax_yn, levels = c("No", "Yes")))
}

cat(sprintf("\n需干预气胸: %d / %d (%.1f%%)\n",
            sum(df$outcome_pneumothorax == "Yes", na.rm = TRUE),
            sum(!is.na(df$outcome_pneumothorax)),
            mean(df$outcome_pneumothorax == "Yes", na.rm = TRUE) * 100))

# ---- 4. 数据类型修正 ----
# 分类变量转为 factor
char_to_factor <- function(x) {
  if (is.character(x)) {
    x <- str_trim(x)
    x[x %in% c("NA", "", "N/A", "未知")] <- NA_character_
    return(factor(x))
  }
  return(x)
}

df <- df %>% mutate(across(where(is.character), char_to_factor))

# ---- 5. 变量字典 ----
var_dict <- tibble(
  variable      = names(df),
  label_en      = c(
    "Sex", "Age (years)", "BMI (kg/m²)", "Smoking history",
    "Prior ipsilateral lung RT", "Prior ipsilateral lung surgery",
    "Prior chemotherapy", "Pulmonary chemotherapy",
    "Tumor location", "Tumor-pleura distance",
    "Fissure involvement", "Tumor size (mm)",
    "Tumor morphology", "Metastatic tumor", "TNM stage",
    "WBC (×10⁹/L)", "Neutrophils (×10⁹/L)", "Lymphocytes (×10⁹/L)",
    "Monocytes (×10⁹/L)", "Eosinophils (×10⁹/L)", "Basophils (×10⁹/L)",
    "Hemoglobin (g/L)", "Platelets (×10⁹/L)", "Albumin (g/L)",
    "ALT (U/L)", "AST (U/L)", "LDH (U/L)",
    "Fibrinogen (g/L)", "PT (s)", "D-dimer (mg/L)",
    "Procalcitonin (ng/mL)", "CYFRA21-1 (ng/mL)", "NSE (ng/mL)",
    "AFP (ng/mL)", "CEA (ng/mL)", "SCC (ng/mL)",
    "Ablation type", "Number of ablations",
    "Mean power (W)", "Max power (W)",
    "Max single ablation time (min)", "Total ablation time (min)",
    "Pneumothorax (raw)", "Lung compression",
    "Pneumothorax (yes/no)", "Lung compression (numeric)",
    "Outcome: pneumothorax requiring intervention"
  ),
  type = sapply(df, class),
  n_missing = colSums(is.na(df)),
  pct_missing = round(colSums(is.na(df)) / nrow(df) * 100, 1)
)

cat("\n===== 完整变量一览 =====\n")
print(var_dict, n = 100)

# ---- 6. 缺失值评估 ----
cat("\n===== 缺失值概览 =====\n")
missing_summary <- var_dict %>%
  filter(n_missing > 0) %>%
  arrange(desc(pct_missing))
print(missing_summary, n = 50)

cat(sprintf("\n完全观测行数: %d / %d (%.1f%%)\n",
            sum(complete.cases(df)), nrow(df),
            sum(complete.cases(df)) / nrow(df) * 100))

# ---- 7. 数值变量分布概览 ----
cat("\n===== 数值变量描述统计 =====\n")
df %>%
  select(where(is.numeric)) %>%
  skim() %>%
  as_tibble() %>%
  select(skim_variable, n_missing, complete_rate,
         numeric.mean, numeric.sd, numeric.p0,
         numeric.p25, numeric.p50, numeric.p75, numeric.p100,
         numeric.hist) %>%
  print(n = 50)

# ---- 8. 分类变量分布概览 ----
cat("\n===== 分类变量分布 =====\n")
df %>%
  select(where(is.factor), -matches("pneumothorax|outcome")) %>%
  skim() %>%
  as_tibble() %>%
  select(skim_variable, n_missing, factor.n_unique, factor.top_counts) %>%
  print(n = 50)

# ---- 9. 保存处理后的数据 ----
saveRDS(df, file.path(out_dir, "data_imported.rds"))
write_csv(var_dict, file.path(tab_dir, "Variable_Dictionary.csv"))

# ---- 10. 生成缺失值模式图 ----
library(ggplot2)
library(naniar)

# 选取关键变量绘制缺失模式
key_vars <- c("age", "sex", "bmi", "smoking_history",
              "tumor_location", "tumor_pleura_distance",
              "fissure_involvement", "tumor_size_mm",
              "tumor_morphology", "metastatic_tumor", "tnm_stage",
              "wbc", "neutrophils", "lymphocytes",
              "hemoglobin", "platelets", "albumin",
              "alt", "ast", "ldh", "fibrinogen", "pt", "d_dimer",
              "ablation_type", "ablation_number", "mean_power",
              "max_power", "max_ablation_time", "total_ablation_time",
              "outcome_pneumothorax")

key_vars <- intersect(key_vars, names(df))

p_miss <- df %>%
  select(all_of(key_vars)) %>%
  gg_miss_var(facet = outcome_pneumothorax) +
  labs(title = "Missing Data Pattern by Outcome",
       subtitle = "Training Cohort A (n = 1,118)",
       x = "Number of missing values",
       y = "Variable") +
  theme_minimal(base_size = 11) +
  theme(
    plot.title    = element_text(face = "bold", size = 13),
    plot.subtitle = element_text(color = "grey40", size = 10),
    panel.grid.minor = element_blank(),
    strip.text    = element_text(face = "bold")
  )

ggsave(file.path(fig_dir, "Figure_MissingPattern.png"),
       p_miss, width = 12, height = 8, dpi = 300, bg = "white")
cat("\n缺失模式图已保存: Figure_MissingPattern.png\n")

# ---- 11. 输出汇总 ----
cat("\n========================================\n")
cat("数据导入与探索完成！\n")
cat(sprintf("数据集: %d rows × %d columns\n", nrow(df), ncol(df)))
cat(sprintf("结局变量: outcome_pneumothorax\n"))
cat(sprintf("  No : %d\n", sum(df$outcome_pneumothorax == "No", na.rm = TRUE)))
cat(sprintf("  Yes: %d\n", sum(df$outcome_pneumothorax == "Yes", na.rm = TRUE)))
cat(sprintf("变量字典: %s\n", file.path(tab_dir, "Variable_Dictionary.csv")))
cat(sprintf("处理后数据: %s\n", file.path(out_dir, "data_imported.rds")))
cat("========================================\n")
