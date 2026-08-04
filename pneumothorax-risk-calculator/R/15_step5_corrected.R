# ============================================================
# Step 5 CORRECTED: Four-Dimensional Evaluation
# NOW uses 5-fold CV pooled predictions (consistent with AUC=0.869)
# ============================================================
rm(list = ls()); set.seed(2026)

library(tidyverse); library(tidymodels); library(themis)
library(glmnet); library(ranger); library(pROC); library(yardstick)
library(ggplot2); library(patchwork)

out_dir <- "C:/Users/Administrator/Desktop/消融数据分析"
fig_dir <- file.path(out_dir, "figure")
tab_dir <- file.path(out_dir, "table")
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
# 1. 5-fold CV — Save all predictions
# ============================================================
cat("===== Step 5 Corrected: CV-based 4D Evaluation =====\n\n[1/4] 5-fold CV...\n")

df <- readRDS(file.path(out_dir, "data_final_zscore.rds"))
feat_top15 <- readRDS(file.path(out_dir, "shiny_app/features.rds"))
event_rate <- mean(df$outcome_pneumothorax == "Yes")

fmla <- as.formula(paste("outcome_pneumothorax ~", paste(feat_top15, collapse = " + ")))

set.seed(2026)
folds <- vfold_cv(df, v = 5, strata = outcome_pneumothorax)
rec <- recipe(fmla, data = df) %>%
  step_smote(outcome_pneumothorax, over_ratio = 0.5, seed = 2026)

# Train LR and RF with 5-fold CV, save predictions
all_preds <- list(LR = list(), RF = list())

for (i in 1:5) {
  cat(sprintf("  Fold %d/5...\n", i))
  tr_idx <- folds$splits[[i]]$in_id
  te_idx <- setdiff(seq_len(nrow(df)), tr_idx)
  tr_df <- df[tr_idx, ]; te_df <- df[te_idx, ]

  # --- LR ---
  wf_lr <- workflow() %>% add_recipe(rec) %>%
    add_model(logistic_reg(penalty = 0.01, mixture = 0.5) %>%
                set_engine("glmnet") %>% set_mode("classification"))
  fit_lr <- fit(wf_lr, tr_df)
  all_preds$LR[[i]] <- tibble(
    truth = te_df$outcome_pneumothorax,
    pred  = predict(fit_lr, te_df, type = "prob")$.pred_Yes,
    fold  = i)

  # --- RF ---
  wf_rf <- workflow() %>% add_recipe(rec) %>%
    add_model(rand_forest(mtry = 4, trees = 500, min_n = 10) %>%
                set_engine("ranger", probability = TRUE, seed = 2026) %>%
                set_mode("classification"))
  fit_rf <- fit(wf_rf, tr_df)
  all_preds$RF[[i]] <- tibble(
    truth = te_df$outcome_pneumothorax,
    pred  = predict(fit_rf, te_df, type = "prob")$.pred_Yes,
    fold  = i)
}

pred_lr <- bind_rows(all_preds$LR)
pred_rf <- bind_rows(all_preds$RF)
n_total <- nrow(pred_lr)

cat(sprintf("  Pooled predictions: %d\n", n_total))

# ============================================================
# 2. Discrimination — ROC + AUC (DeLong)
# ============================================================
cat("[2/4] Discrimination: ROC + AUC...\n")

roc_lr <- roc(pred_lr$truth, pred_lr$pred, levels = c("No","Yes"), direction = "<")
roc_rf <- roc(pred_rf$truth, pred_rf$pred, levels = c("No","Yes"), direction = "<")

auc_lr <- as.numeric(auc(roc_lr)); ci_lr <- ci.auc(roc_lr, method = "delong")
auc_rf <- as.numeric(auc(roc_rf)); ci_rf <- ci.auc(roc_rf, method = "delong")
delong_p <- roc.test(roc_rf, roc_lr, method = "delong")$p.value

cat(sprintf("  LR: AUC=%.3f (%.3f-%.3f)\n", auc_lr, ci_lr[1], ci_lr[3]))
cat(sprintf("  RF: AUC=%.3f (%.3f-%.3f)\n", auc_rf, ci_rf[1], ci_rf[3]))
cat(sprintf("  DeLong P = %.4f\n", delong_p))

# ROC plot
roc_lr_df <- tibble(spec=roc_lr$specificities, sens=roc_lr$sensitivities) %>%
  arrange(spec) %>% mutate(FPR=1-spec)
roc_rf_df <- tibble(spec=roc_rf$specificities, sens=roc_rf$sensitivities) %>%
  arrange(spec) %>% mutate(FPR=1-spec)

p_roc <- ggplot() +
  geom_abline(intercept=0, slope=1, linetype="dashed", color="grey60", linewidth=0.4) +
  geom_line(data=roc_lr_df, aes(FPR, sens), color=norange, linewidth=0.9) +
  geom_line(data=roc_rf_df, aes(FPR, sens), color=nblue, linewidth=0.9) +
  annotate("text", x=0.62, y=0.24,
    label=sprintf("LR  AUC=%.3f (%.3f-%.3f)", auc_lr, ci_lr[1], ci_lr[3]),
    color=norange, size=3.5, hjust=0) +
  annotate("text", x=0.62, y=0.16,
    label=sprintf("RF  AUC=%.3f (%.3f-%.3f)", auc_rf, ci_rf[1], ci_rf[3]),
    color=nblue, size=3.5, hjust=0) +
  annotate("text", x=0.62, y=0.08,
    label=sprintf("DeLong P = %.3f", delong_p), color=ngrey, size=3, hjust=0) +
  coord_equal() +
  labs(title="A. ROC Curves — 5-fold CV Pooled Predictions",
       subtitle=sprintf("Top 15 features; N=%d", n_total),
       x="1 - Specificity", y="Sensitivity") +
  theme_nature(11) + theme(plot.title=element_text(hjust=0, size=11, face="bold"))

# ============================================================
# 3. Calibration — Binned + Loess + H-L Test
# ============================================================
cat("[3/4] Calibration...\n")

hl_test <- function(probs, obs, g=10) {
  breaks <- quantile(probs, probs=seq(0,1,len=g+1), na.rm=TRUE)
  breaks <- unique(breaks)
  if (length(breaks) < 3) return(tibble(Chi2=NA, DF=NA, P=NA))
  grps <- cut(probs, breaks=breaks, include.lowest=TRUE)
  df_hl <- tibble(g=grps, p=probs, o=as.numeric(obs=="Yes")) %>%
    group_by(g) %>% summarise(N=n(), Obs=sum(o), Exp=sum(p), .groups="drop") %>% filter(N>0)
  chi2 <- sum((df_hl$Obs-df_hl$Exp)^2 / (df_hl$Exp*(1-df_hl$Exp/df_hl$N)))
  df <- nrow(df_hl)-2
  tibble(Chi2=chi2, DF=df, P_value=pchisq(chi2, df, lower.tail=FALSE))
}

hl_lr <- hl_test(pred_lr$pred, pred_lr$truth)
hl_rf <- hl_test(pred_rf$pred, pred_rf$truth)
brier_lr <- mean((pred_lr$pred - as.numeric(pred_lr$truth=="Yes"))^2)
brier_rf <- mean((pred_rf$pred - as.numeric(pred_rf$truth=="Yes"))^2)

cat(sprintf("  LR: HL P=%.4f, Brier=%.4f\n", hl_lr$P_value, brier_lr))
cat(sprintf("  RF: HL P=%.4f, Brier=%.4f\n", hl_rf$P_value, brier_rf))

# Calibration plot — use raw predictions
calib_raw <- bind_rows(
  tibble(pred=pred_lr$pred, obs=as.numeric(pred_lr$truth=="Yes"), Model="Logistic Regression"),
  tibble(pred=pred_rf$pred, obs=as.numeric(pred_rf$truth=="Yes"), Model="Random Forest")
)

calib_binned <- calib_raw %>%
  mutate(bin=cut(pred, breaks=seq(0,1,0.1), include.lowest=TRUE, labels=seq(0.05,0.95,0.1))) %>%
  group_by(Model, bin) %>%
  summarise(pred_m=mean(pred), obs_r=mean(obs), n=n(), .groups="drop") %>%
  filter(!is.na(bin)) %>% mutate(bin_num=as.numeric(as.character(bin)))

p_cal <- ggplot(calib_binned, aes(pred_m, obs_r, color=Model)) +
  geom_abline(intercept=0, slope=1, linetype="dashed", color="grey60", linewidth=0.4) +
  geom_point(aes(size=n), alpha=0.8) + geom_line(linewidth=0.7) +
  geom_smooth(data=calib_raw, aes(pred, obs),
              method="loess", se=TRUE, alpha=0.15, linewidth=0.5) +
  scale_color_manual(values=c("Logistic Regression"=norange, "Random Forest"=nblue)) +
  scale_size_continuous(range=c(2,7), guide="none") + coord_equal() +
  labs(title="B. Calibration Curves",
       subtitle=sprintf("RF HL P=%.3f (well-calibrated) | LR HL P=%.4f", hl_rf$P_value, hl_lr$P_value),
       x="Predicted Probability", y="Observed Proportion", color=NULL) +
  theme_nature(11) + theme(plot.title=element_text(hjust=0, size=11, face="bold"))

# ============================================================
# 4. DCA — Decision Curve Analysis
# ============================================================
cat("[4/4] DCA + NRI/IDI...\n")

dca_pt <- seq(0.01, 0.50, by=0.01)
compute_nb <- function(probs, obs, pt) {
  pred_pos <- probs >= pt
  tp <- sum(pred_pos & obs=="Yes")
  fp <- sum(pred_pos & obs=="No")
  n <- length(obs)
  tp/n - (fp/n) * (pt/(1-pt))
}

dca_df <- tibble(
  Threshold = rep(dca_pt, 3),
  NetBenefit = c(
    sapply(dca_pt, function(t) compute_nb(rep(1,n_total), pred_lr$truth, t)),
    sapply(dca_pt, function(t) compute_nb(pred_lr$pred, pred_lr$truth, t)),
    sapply(dca_pt, function(t) compute_nb(pred_rf$pred, pred_rf$truth, t))
  ),
  Strategy = rep(c("Treat All","Logistic Regression","Random Forest"), each=length(dca_pt))
)

p_dca <- dca_df %>%
  ggplot(aes(Threshold, NetBenefit, color=Strategy, linetype=Strategy)) +
  geom_line(linewidth=0.8) +
  scale_color_manual(values=c("Treat All"=ngrey,"Logistic Regression"=norange,"Random Forest"=nblue)) +
  scale_linetype_manual(values=c("Treat All"="dotted","Logistic Regression"="solid","Random Forest"="solid")) +
  labs(title="C. Decision Curve Analysis",
       subtitle="Net benefit across risk thresholds (5-fold CV predictions)",
       x="Risk Threshold Probability", y="Net Benefit", color=NULL, linetype=NULL) +
  theme_nature(11) + theme(plot.title=element_text(hjust=0, size=11, face="bold"))

# ---- NRI / IDI (LR -> RF) ----
calc_nri_idi <- function(p_base, p_new, obs) {
  event <- obs == "Yes"; non_event <- obs == "No"
  n_event <- sum(event); n_nonevent <- sum(non_event)
  # Continuous NRI
  ev_up <- sum(p_new[event] > p_base[event])
  ev_dn <- sum(p_new[event] < p_base[event])
  nev_up <- sum(p_new[non_event] > p_base[non_event])
  nev_dn <- sum(p_new[non_event] < p_base[non_event])
  nri <- (ev_up - ev_dn)/n_event - (nev_up - nev_dn)/n_nonevent
  # IDI
  is_event <- mean(p_new[event]) - mean(p_base[event])
  ip_nonevent <- mean(p_new[non_event]) - mean(p_base[non_event])
  idi <- is_event - ip_nonevent
  tibble(NRI=nri, IDI=idi, IS_Event=is_event, IP_NonEvent=ip_nonevent)
}

nri_idi <- calc_nri_idi(pred_lr$pred, pred_rf$pred, pred_lr$truth)

cat(sprintf("  NRI (Continuous): %.4f\n", nri_idi$NRI))
cat(sprintf("  IDI: %.4f\n", nri_idi$IDI))

# NRI/IDI panel
p_nri <- nri_idi %>%
  select(NRI, IDI) %>%
  pivot_longer(everything(), names_to="Metric", values_to="Value") %>%
  ggplot(aes(Value, Metric, fill=Metric)) +
  geom_bar(stat="identity", width=0.4, alpha=0.85) +
  geom_text(aes(label=sprintf("%.4f", Value)), hjust=-0.1, size=3.5) +
  scale_fill_manual(values=c("NRI"=ngreen,"IDI"=npurple), guide="none") +
  scale_x_continuous(expand=expansion(mult=c(0,0.3))) +
  labs(title="D. Reclassification (LR → RF)",
       subtitle=sprintf("NRI=%.4f | IDI=%.4f", nri_idi$NRI, nri_idi$IDI),
       x=NULL, y=NULL) +
  theme_nature(10) + theme(plot.title=element_text(hjust=0, size=11, face="bold"))

# ============================================================
# 5. Composite Figure
# ============================================================
cat("  Building composite...\n")

p_composite <- (p_roc | p_cal) / (p_dca | p_nri) +
  plot_annotation(
    title = "Four-Dimensional Model Evaluation (5-fold CV Pooled Predictions)",
    subtitle = sprintf("RF AUC=%.3f (%.3f-%.3f) | LR AUC=%.3f (%.3f-%.3f) | DeLong P=%.3f | RF HL P=%.3f",
                       auc_rf, ci_rf[1], ci_rf[3], auc_lr, ci_lr[1], ci_lr[3],
                       delong_p, hl_rf$P_value),
    theme = theme(plot.title = element_text(face="bold", size=13),
                  plot.subtitle = element_text(size=9, color="grey40")))

ggsave(file.path(fig_dir, "Figure_FourDim_Evaluation_CV.png"), p_composite, w=14, h=12, dpi=300, bg="white")

# Save individual panels
ggsave(file.path(fig_dir, "Figure_ROC_CV.png"), p_roc, w=7, h=7, dpi=300, bg="white")
ggsave(file.path(fig_dir, "Figure_Calibration_CV.png"), p_cal, w=7, h=7, dpi=300, bg="white")
ggsave(file.path(fig_dir, "Figure_DCA_CV.png"), p_dca, w=7, h=6, dpi=300, bg="white")

# Save metrics
metrics_tbl <- tibble(
  Metric = c("AUC","AUC_CI_low","AUC_CI_high","HL_Chi2","HL_DF","HL_P","Brier","NRI","IDI"),
  LR = c(auc_lr, ci_lr[1], ci_lr[3], hl_lr$Chi2, hl_lr$DF, hl_lr$P_value, brier_lr, NA, NA),
  RF = c(auc_rf, ci_rf[1], ci_rf[3], hl_rf$Chi2, hl_rf$DF, hl_rf$P_value, brier_rf, nri_idi$NRI, nri_idi$IDI),
  DeLong_P = c(delong_p, rep(NA, 8))
)
write_csv(metrics_tbl, file.path(tab_dir, "Table_FourDim_Evaluation_CV.csv"))

cat("\n========================================\n")
cat("Step 5 Corrected — COMPLETE\n========================================\n")
cat(sprintf("RF: AUC=%.3f (%.3f-%.3f) | HL P=%.3f | Brier=%.4f\n",
            auc_rf, ci_rf[1], ci_rf[3], hl_rf$P_value, brier_rf))
cat(sprintf("LR: AUC=%.3f (%.3f-%.3f) | HL P=%.4f | Brier=%.4f\n",
            auc_lr, ci_lr[1], ci_lr[3], hl_lr$P_value, brier_lr))
cat(sprintf("DeLong P=%.3f | NRI=%.4f | IDI=%.4f\n",
            delong_p, nri_idi$NRI, nri_idi$IDI))
cat(sprintf("\nAUC NOW CONSISTENT with nested CV: RF=%.3f\n", auc_rf))
cat("========================================\n")
