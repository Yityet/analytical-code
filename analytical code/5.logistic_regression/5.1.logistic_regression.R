setwd("D:/project/NHANES/5.logistic_regression")

library(dplyr)   # 数据处理
library(gtsummary)
library(readr)
library(survey)
library(mice)
library(skimr)
library(car)

rm(list = ls())#清空环境变量
options(survey.lonely.psu = "adjust")

# 提取插补后的数据集列表
df <- readRDS("D:\\project\\NHANES\\2.合并与预处理\\complete_data.rds")
df <- df %>% select(-c("LBDBANO"))
df$PISA_log <- log(df$PISA+1)
######################设置分组变量PISA#######################
df <- df %>%
  mutate(pisa_q = case_when(
    PISA <  110.16           ~ "0",
    PISA >= 110.16 & PISA < 447.01 ~ "1",
    PISA >= 447.01 & PISA < 790.30 ~ "2",
    PISA >= 790.30           ~ "3"
  ))
######################权重处理########################
NHANES_design <- svydesign(data = df,
                           ids = ~SDMVPSU,
                           strata = ~SDMVSTRA,
                           nest = T,
                           weights = ~WTSAF2YR,
                           survey.lonely.psu = "adjust")
######################逻辑回归#######################
####CVD####
lm_cvd <- svyglm(cvd ~ PISA_log, design = NHANES_design,family = quasibinomial)#model1-未调整
tbl <- tbl_regression(lm_cvd,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/1.1.logistic_continuous_model1.docx")

lm2_cvd <- svyglm(cvd ~ PISA_log+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2_cvd,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/1.2.logistic_continuous_model2.docx")

lm3_cvd <- svyglm(cvd ~ PISA_log+BPQ020+BPXSAR+ckd+egfr_ckdepi
                  +LBXB12+LBXBPB+LBDLDL+LBXGH+LBXGLU
                  +LBXIN+LBXPLTSI+LBXRBF+LBXSCR+LBXTC
                  +MCQ220+RIDAGEYR+uacr+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量

vif_cvd <- vif(lm3_cvd)#model3多重共线性的VIF(方差膨胀因子)计算，大于10认为存在共线性
vif_df <- data.frame(variable = dimnames(vif_cvd)[1],VIF = round(vif_cvd,2))
write.csv(vif_cvd,"1.cvd/vif_cvd.csv")

#lbxgh vif>10
lm3_cvd <- svyglm(cvd ~ PISA_log+BPQ020+BPXSAR+ckd+egfr_ckdepi
                  +LBXB12+LBXBPB+LBDLDL+LBXGLU
                  +LBXIN+LBXPLTSI+LBXRBF+LBXSCR+LBXTC
                  +MCQ220+RIDAGEYR+uacr+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量
tbl <- tbl_regression(lm3_cvd,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/1.3.logistic_continuous_model3.docx")
####CAD####
lm_cad <- svyglm(cad ~ PISA_log, design = NHANES_design,family = quasibinomial)#model1-未调整
tbl <- tbl_regression(lm_cad,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/1.1.logistic_continuous_model1.docx")

lm2_cad <- svyglm(cad ~ PISA_log+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2_cad,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/1.2.logistic_continuous_model2.docx")

lm3_cad <- svyglm(cad ~ PISA_log+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
                  +INDFMPIR+LBDLDL+LBXBPB+LBXGH+LBXGLU
                  +LBXIN+LBXPLTSI+LBXSCR+LBXTC+RIAGENDR+RIDAGEYR
                  +uacr+URXUCR, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量
tbl <- tbl_regression(lm3_cad,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/1.3.logistic_continuous_model3.docx")

vif_cad <- vif(lm3_cad)#model3多重共线性的VIF(方差膨胀因子)计算，大于10认为存在共线性
write.csv(vif_cad,"2.cad/vif_cad.csv")

####CHF####
lm_chf <- svyglm(chf ~ PISA_log, design = NHANES_design,family = quasibinomial)#model1-未调整
tbl <- tbl_regression(lm_chf,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/1.1.logistic_continuous_model1.docx")

lm2_chf <- svyglm(chf ~ PISA_log+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2_chf,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/1.2.logistic_continuous_model2.docx")

lm3_chf <- svyglm(chf ~ PISA_log+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
                  +INDFMPIR+LBDNENO+LBXBPB+LBXGH+LBXIN+LBXPLTSI
                  +LBXRBCSI+LBXSCR+LBXSUA+LBXTC+LBXTR+RIDAGEYR
                  +uacr+URXUCR+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量
tbl <- tbl_regression(lm3_chf,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/1.3.logistic_continuous_model3.docx")

vif_chf <- vif(lm3_chf)#model3多重共线性的VIF(方差膨胀因子)计算，大于10认为存在共线性
write.csv(vif_cad,"3.chf/vif_chf.csv")

####STK####
lm_stk <- svyglm(stk ~ PISA_log, design = NHANES_design,family = quasibinomial)#model1-未调整
tbl <- tbl_regression(lm_stk,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/1.1.logistic_continuous_model1.docx")

lm2_stk <- svyglm(stk ~ PISA_log+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2_stk,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/1.2.logistic_continuous_model2.docx")

lm3_stk <- svyglm(stk ~ PISA_log+BPQ020+BPXDAR+ckd+egfr_ckdepi+LBXFOL
                  +LBXGH+LBXGLU+LBXHGB+LBXIN+LBXRBCSI+LBXRBF
                  +LBXSCR+LBXSGB+LBXSTP+LBXTC+LBXTR+MCQ220
                  +RIAGENDR+RIDAGEYR+uacr+URXUCR+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量

vif_stk <- vif(lm3_stk)#model3多重共线性的VIF(方差膨胀因子)计算，大于10认为存在共线性
write.csv(vif_stk,"4.stk/vif_stk.csv")

#egfr_ckdepi,LBXGH,LBXGLU,LBXHGB,LBXRBCSI vif>10
lm3_stk <- svyglm(stk ~ PISA_log+BPQ020+BPXDAR+ckd+LBXFOL
                  +LBXIN+LBXRBF
                  +LBXSCR+LBXSGB+LBXSTP+LBXTC+LBXTR+MCQ220
                  +RIAGENDR+RIDAGEYR+uacr+URXUCR+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整人口学以及协变量
tbl <- tbl_regression(lm3_stk,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/1.3.logistic_continuous_model3.docx")


######################趋势效应p值#####################
####CVD####
lm <- svyglm(cvd ~ pisa_q,design = NHANES_design,family = quasibinomial)#model1-一分位为ref，未调整
tbl <- tbl_regression(lm,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/2.1.logistic_quartile_model1.docx")

mt <- svyglm(cvd ~ ordered(pisa_q),design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/2.2.logistic_trend_model1.docx")

lm2 <- svyglm(cvd ~ pisa_q+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/3.1.logistic_quartile_model2.docx")

mt2 <- svyglm(cvd ~ ordered(pisa_q)+RIAGENDR+RIDAGEYR+RIDRETH1,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/3.2.logistic_trend_model2.docx")

lm3 <- svyglm(cvd ~ pisa_q+BPQ020+BPXSAR+ckd+egfr_ckdepi
              +LBXB12+LBXBPB+LBDLDL+LBXGLU
              +LBXIN+LBXPLTSI+LBXRBF+LBXSCR+LBXTC
              +MCQ220+RIDAGEYR+uacr+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整协变量
tbl <- tbl_regression(lm3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/4.1.logistic_quartile_model3.docx")

mt3 <- svyglm(cvd ~ ordered(pisa_q)+BPQ020+BPXSAR+ckd+egfr_ckdepi
              +LBXB12+LBXBPB+LBDLDL+LBXGLU
              +LBXIN+LBXPLTSI+LBXRBF+LBXSCR+LBXTC
              +MCQ220+RIDAGEYR+uacr+URXUMA,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "1.cvd/4.2.logistic_trend_model3.docx")
####CAD####
lm <- svyglm(cad ~ pisa_q,design = NHANES_design,family = quasibinomial)#model1-一分位为ref，未调整
tbl <- tbl_regression(lm,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/2.1.logistic_quartile_model1.docx")

mt <- svyglm(cad ~ ordered(pisa_q),design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/2.2.logistic_trend_model1.docx")

lm2 <- svyglm(cad ~ pisa_q+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/3.1.logistic_quartile_model2.docx")

mt2 <- svyglm(cad ~ ordered(pisa_q)+RIAGENDR+RIDAGEYR+RIDRETH1,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/3.2.logistic_trend_model2.docx")

lm3 <- svyglm(cad ~ pisa_q+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
              +INDFMPIR+LBDLDL+LBXBPB+LBXGH+LBXGLU
              +LBXIN+LBXPLTSI+LBXSCR+LBXTC+RIAGENDR+RIDAGEYR
              +uacr+URXUCR, design = NHANES_design,family = quasibinomial)#model3-调整协变量
tbl <- tbl_regression(lm3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/4.1.logistic_quartile_model3.docx")

mt3 <- svyglm(cad ~ ordered(pisa_q)+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
              +INDFMPIR+LBDLDL+LBXBPB+LBXGH+LBXGLU
              +LBXIN+LBXPLTSI+LBXSCR+LBXTC+RIAGENDR+RIDAGEYR
              +uacr+URXUCR,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "2.cad/4.2.logistic_trend_model3.docx")
####CHF####
lm <- svyglm(chf ~ pisa_q,design = NHANES_design,family = quasibinomial)#model1-一分位为ref，未调整
tbl <- tbl_regression(lm,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/2.1.logistic_quartile_model1.docx")

mt <- svyglm(chf ~ ordered(pisa_q),design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/2.2.logistic_trend_model1.docx")

lm2 <- svyglm(chf ~ pisa_q+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/3.1.logistic_quartile_model2.docx")

mt2 <- svyglm(chf ~ ordered(pisa_q)+RIAGENDR+RIDAGEYR+RIDRETH1,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/3.2.logistic_trend_model2.docx")

lm3 <- svyglm(chf ~ pisa_q+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
              +INDFMPIR+LBDNENO+LBXBPB+LBXGH+LBXIN+LBXPLTSI
              +LBXRBCSI+LBXSCR+LBXSUA+LBXTC+LBXTR+RIDAGEYR
              +uacr+URXUCR+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整协变量
tbl <- tbl_regression(lm3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/4.1.logistic_quartile_model3.docx")

mt3 <- svyglm(chf ~ ordered(pisa_q)+BPQ020+BPXSAR+ckd+DIQ010+egfr_ckdepi
              +INDFMPIR+LBDNENO+LBXBPB+LBXGH+LBXIN+LBXPLTSI
              +LBXRBCSI+LBXSCR+LBXSUA+LBXTC+LBXTR+RIDAGEYR
              +uacr+URXUCR+URXUMA,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "3.chf/4.2.logistic_trend_model3.docx")
####STK####
lm <- svyglm(stk ~ pisa_q,design = NHANES_design,family = quasibinomial)#model1-一分位为ref，未调整
tbl <- tbl_regression(lm,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/2.1.logistic_quartile_model1.docx")

mt <- svyglm(stk ~ ordered(pisa_q),design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/2.2.logistic_trend_model1.docx")

lm2 <- svyglm(stk ~ pisa_q+RIAGENDR+RIDAGEYR+RIDRETH1, design = NHANES_design,family = quasibinomial)#model2-调整人口学
tbl <- tbl_regression(lm2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/3.1.logistic_quartile_model2.docx")

mt2 <- svyglm(stk ~ ordered(pisa_q)+RIAGENDR+RIDAGEYR+RIDRETH1,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt2,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/3.2.logistic_trend_model2.docx")

lm3 <- svyglm(stk ~ pisa_q+BPQ020+BPXDAR+ckd+LBXFOL
              +LBXIN+LBXRBF
              +LBXSCR+LBXSGB+LBXSTP+LBXTC+LBXTR+MCQ220
              +RIAGENDR+RIDAGEYR+uacr+URXUCR+URXUMA, design = NHANES_design,family = quasibinomial)#model3-调整协变量
tbl <- tbl_regression(lm3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/4.1.logistic_quartile_model3.docx")

mt3 <- svyglm(stk ~ ordered(pisa_q)+BPQ020+BPXDAR+ckd+LBXFOL
              +LBXIN+LBXRBF
              +LBXSCR+LBXSGB+LBXSTP+LBXTC+LBXTR+MCQ220
              +RIAGENDR+RIDAGEYR+uacr+URXUCR+URXUMA,design = NHANES_design,family = quasibinomial)#趋势效应
tbl <- tbl_regression(mt3,exponentiate = T)
tbl %>% as_flex_table() %>% flextable::save_as_docx(path = "4.stk/4.2.logistic_trend_model3.docx")
