# ============================================================
# Restricted Cubic Splines — Continuous Variable Dose-Response
# Nature style; Top predictors
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(rms); library(ggplot2); library(patchwork)

out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
dir.create(fig_dir, FALSE, TRUE)

nblue <- "#4472C4"; nred <- "#C00000"; ngrey <- "#7F7F7F"

theme_nature <- function(bs = 10) {
  theme_classic(base_size = bs) +
    theme(plot.title = element_text(face = "bold", size = bs + 1, color = "black"),
          plot.subtitle = element_text(size = bs - 1, color = "grey40"),
          axis.title = element_text(size = bs, color = "black"),
          axis.text = element_text(size = bs - 1, color = "black"),
          axis.line = element_line(color = "black", linewidth = 0.4),
          panel.grid.major = element_line(color = "grey92", linewidth = 0.2),
          panel.grid.minor = element_blank())
}

# ============================================================
# 1. Load Data
# ============================================================
cat("===== RCS Plots =====\n\n[1/3] Loading data...\n")

df <- readRDS(file.path(out_dir, "data_imputed.rds"))
cat(sprintf("  N=%d, Events=%d\n", nrow(df), sum(df$outcome_pneumothorax=="Yes")))

# Variables for RCS analysis
rcs_vars <- c(
  "total_ablation_time", "ablation_number", "tumor_size_mm",
  "mean_power", "max_power", "max_ablation_time",
  "age", "bmi", "hemoglobin", "albumin",
  "cea", "d_dimer", "neutrophils", "ast", "pt"
)

# Variable labels for plotting
var_labels <- c(
  total_ablation_time = "Total Ablation Time, min",
  ablation_number     = "Number of Ablations",
  tumor_size_mm       = "Tumor Size, mm",
  mean_power          = "Mean Power, W",
  max_power           = "Max Power, W",
  max_ablation_time   = "Max Single Ablation Time, min",
  age                 = "Age, years",
  bmi                 = "BMI, kg/m<U+00B2>",
  hemoglobin          = "Hemoglobin, g/L",
  albumin             = "Albumin, g/L",
  cea                 = "CEA, ng/mL",
  d_dimer             = "D-dimer, mg/L",
  neutrophils         = "Neutrophils, x10<U+2079>/L",
  ast                 = "AST, U/L",
  pt                  = "Prothrombin Time, s"
)

# ============================================================
# 2. Fit RCS Models
# ============================================================
cat("[2/3] Fitting RCS models...\n")

# Prepare outcome numeric
df$y_num <- as.numeric(df$outcome_pneumothorax == "Yes")

# Set datadist for rms
dd <<- datadist(df)
options(datadist = "dd")

rcs_results <- list()

for (v in rcs_vars) {
  # Fit logistic model with RCS (4 knots)
  fmla <- as.formula(sprintf("y_num ~ rcs(%s, 4)", v))
  fit <- tryCatch(lrm(fmla, data = df, x = TRUE, y = TRUE), error = function(e) NULL)
  if (is.null(fit)) next

  # Predict over variable range
  x_range <- seq(quantile(df[[v]], 0.01, na.rm = TRUE),
                 quantile(df[[v]], 0.99, na.rm = TRUE), length.out = 200)
  pred <- Predict(fit, .x = x_range, name = v)

  # Overall P-value and non-linearity P-value
  anova_fit <- anova(fit)
  p_overall <- anova_fit[1, "P"]
  p_nonlin  <- if (nrow(anova_fit) >= 2) anova_fit[2, "P"] else NA

  rcs_results[[v]] <- list(
    pred_df = as.data.frame(pred),
    p_overall = p_overall,
    p_nonlin  = p_nonlin,
    var = v,
    label = var_labels[v]
  )

  cat(sprintf("  %-30s P_overall=%.4f P_nonlin=%.4f\n",
              v, p_overall, ifelse(is.na(p_nonlin), NA, p_nonlin)))
}

# ============================================================
# 3. Generate RCS Figures (3x5 grid, 2 pages)
# ============================================================
cat("[3/3] Generating figures...\n")

# Individual plots
plot_list <- list()
for (v in names(rcs_results)) {
  r <- rcs_results[[v]]
  df_plot <- r$pred_df

  # Get actual data distribution for rug
  x_vals <- df[[v]]
  x_vals <- x_vals[!is.na(x_vals)]

  p_overall_str <- sprintf("P = %.3f", r$p_overall)
  p_nonlin_str  <- if (!is.na(r$p_nonlin) && r$p_nonlin < 0.1)
    sprintf("P<sub>non-linear</sub> = %.3f", r$p_nonlin) else ""

  subtitle <- if (nchar(p_nonlin_str) > 0) paste(p_overall_str, "|", p_nonlin_str) else p_overall_str

  p <- ggplot(df_plot, aes(x = .data[[v]], y = yhat)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = nblue, alpha = 0.12) +
    geom_line(color = nblue, linewidth = 1.0) +
    geom_rug(data = tibble(x = x_vals), aes(x = x), sides = "b",
             color = "grey50", alpha = 0.3, length = unit(0.03, "npc"),
             inherit.aes = FALSE) +
    labs(title = r$label,
         subtitle = subtitle,
         x = r$label, y = "Predicted Probability") +
    theme_nature(9)

  plot_list[[v]] <- p
}

# Save each RCS plot individually
for (v in names(plot_list)) {
  ggsave(file.path(fig_dir, sprintf("Figure_RCS_%s.png", v)),
         plot_list[[v]], w = 5.5, h = 4.5, dpi = 300, bg = "white")
}

# Page 1 composite (8 plots arranged manually)
page1_vars <- c("total_ablation_time", "ablation_number", "tumor_size_mm",
                "mean_power", "max_power", "max_ablation_time",
                "hemoglobin", "albumin")
page1_vars <- intersect(page1_vars, names(plot_list))
if (length(page1_vars) >= 4) {
  p1 <- (plot_list[[page1_vars[1]]] | plot_list[[page1_vars[2]]]) /
        (plot_list[[page1_vars[3]]] | plot_list[[page1_vars[4]]])
  if (length(page1_vars) >= 6)
    p1 <- p1 / (plot_list[[page1_vars[5]]] | plot_list[[page1_vars[6]]])
  if (length(page1_vars) >= 8)
    p1 <- p1 / (plot_list[[page1_vars[7]]] | plot_list[[page1_vars[8]]])
  p1 <- p1 + plot_annotation(
    title = "RCS Dose-Response (Page 1): Ablation & Lab Parameters",
    subtitle = sprintf("4-knot RCS logistic regression; N=%d", nrow(df)),
    theme = theme(plot.title = element_text(face = "bold", size = 13)))
  ggsave(file.path(fig_dir, "Figure_RCS_Page1.png"), p1, w = 11, h = 4 * ceiling(length(page1_vars)/2), dpi = 300, bg = "white")
}

# Page 2 composite
page2_vars <- c("age", "bmi", "cea", "d_dimer", "neutrophils", "ast", "pt")
page2_vars <- intersect(page2_vars, names(plot_list))
if (length(page2_vars) >= 4) {
  p2 <- (plot_list[[page2_vars[1]]] | plot_list[[page2_vars[2]]]) /
        (plot_list[[page2_vars[3]]] | plot_list[[page2_vars[4]]])
  if (length(page2_vars) >= 6)
    p2 <- p2 / (plot_list[[page2_vars[5]]] | plot_list[[page2_vars[6]]])
  if (length(page2_vars) >= 7)
    p2 <- p2 / (plot_list[[page2_vars[7]]] | plot_spacer())
  p2 <- p2 + plot_annotation(
    title = "RCS Dose-Response (Page 2): Demographics & Biomarkers",
    subtitle = sprintf("4-knot RCS logistic regression; N=%d", nrow(df)),
    theme = theme(plot.title = element_text(face = "bold", size = 13)))
  ggsave(file.path(fig_dir, "Figure_RCS_Page2.png"), p2, w = 11, h = 4 * ceiling(length(page2_vars)/2), dpi = 300, bg = "white")
}

cat(sprintf("\nRCS figures saved to %s\n", fig_dir))
cat("========================================\n")
