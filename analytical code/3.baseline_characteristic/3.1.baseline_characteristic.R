setwd("D:/project/NHANES/3.基线特征")

library(dplyr)
library(gtsummary)
library(forcats)
library(survey)
library(srvyr)
################工作目录下 .csv 文件##############
rm(list = ls())
df <- readRDS("D:\\project\\NHANES\\2.Cleaning and Preprocessing\\baseline.rds")  # 导入未插补数据
str(df)  # 检查数据结构

# 定义新旧列名映射表
# name_mapping <- c("Gender" ,"Age"  , "Race"  , "Education" ,   
#                   "Marital_status","PIR","SDMVSTRA","SDMVPSU","BPXSAR","BPXDAR","BMI","PISA",
#                   "Perio_status" ,"Alcohol_use"   , "Hypertension" , "Cancer" ,     
#                   "Gastroenterology" , "Diabetes"  , "CKD" , "Smoking" ,     
#                   "URXUMA" ,"URXUCR" , "LBDRFOSI"  , "LBDFOTSI" ,   
#                   "LBDTRSI" ,"LBDLDLSI" , "LBDTCSI"  , "LBDHDDSI"  ,  
#                   "LBXSAL", "LBDGLUSI"  , "LBDINSI"  ,   
#                   "LBXGH", "sii","cvd","cad","chf","stk","WTMEC6YR"
# )

# 批量重命名
#names(df) <- name_mapping

####################设置分组变量PISA####################
pisa_quartiles <- quantile(df$PISA, probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = TRUE)
print(pisa_quartiles)

df <- df %>%
  mutate(
    pisa_q = cut(
      PISA,
      breaks = pisa_quartiles,
      include.lowest = TRUE,
      labels = c("Q1", "Q2", "Q3", "Q4")
    )
  )

qlabs <- c(
  paste0("Q1 (≤", round(pisa_quartiles[2], 2), ")"),
  paste0("Q2 (", round(pisa_quartiles[2], 2), "-", round(pisa_quartiles[3], 2), ")"),
  paste0("Q3 (", round(pisa_quartiles[3], 2), "-", round(pisa_quartiles[4], 2), ")"),
  paste0("Q4 (>", round(pisa_quartiles[4], 2), ")")
)
df$pisa_q <- cut(df$PISA, breaks=pisa_quartiles, include.lowest=TRUE, labels=qlabs)


#####################基线表_PISA分组##################
df <- df %>%
  mutate(pisa_q = case_when(
    PISA <  110.16           ~ "0",
    PISA >= 110.16 & PISA < 447.01 ~ "1",
    PISA >= 447.01 & PISA < 790.30 ~ "2",
    PISA >= 790.30           ~ "3"
  ))

df <- df %>%
  mutate(
    LBDBANO = as.numeric(LBDBANO)
  )
####################权重处理#########################
nhanes_design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  data = df,
  nest = TRUE
)

# 将 survey 设计转换为 dplyr 兼容设计（srvyr）
nhanes_srvyr <- as_survey_design(nhanes_design)

# 生成基线表，by 参数指定分组变量sii_q
tbl <- nhanes_srvyr %>%
  select("RIAGENDR","RIDAGEYR","RIDRETH1","DMDEDUC2","DMDMARTL","INDFMPIR",
         "BPXSAR","BPXDAR","BMXBMI","PERIO_STATUS",
         "ckd","alcohol_use","smoke_status",
         "BPQ020","DIQ010","MCQ220","cvd","cad","chf","stk",
         "URXUMA","URXUCR","LBXBPB","LBXBCD","LBXIRN",
         "LBXFOL","LBXB12","LBXRBF","LBXCOT","LBXTR","LBDLDL",
         "LBXTC","LBXWBCSI","LBDLYMNO","LBDMONO","LBDNENO","LBDEONO",
         "LBXRBCSI","LBXHGB","LBXPLTSI","LBXGH","LBXGLU",
         "LBXIN","LBXSCA","LBXSTB","LBXSTP","LBXSUA","LBXSGB","LBXSAL",
         "LBXSCR","LBXVIDMS",
         "egfr_ckdepi","uacr",
         "pisa_q") %>%
  tbl_svysummary(
    by = pisa_q,
    statistic = list(
      all_continuous() ~  "{mean} ({sd})",
      all_categorical() ~ "{n_unweighted} ({p}%)"
    ),
    digits = list(all_categorical() ~ c(0, 2)),  #计数为整数，百分比保留两位小数
    missing = "no"
  ) %>%
  add_p() %>%       
  add_n(statistic = "{N_nonmiss_unweighted}",
        col_label = "**N**",
        footnote = TRUE)

tbl <- tbl %>%
  add_overall(last = FALSE) # 在最左侧位置插入 Overall 列

tbl %>%
  modify_header(
    label ~ "**Variable**",
    # 用 all_stat_cols() 选中所有统计列，然后仅保留组别标签
    all_stat_cols() ~ "**{level}**"
  )

#导出
tbl %>% 
  as_flex_table() %>% 
  flextable::save_as_docx(path = "baseline_pisa.docx")
