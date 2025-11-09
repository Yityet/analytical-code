setwd("D:/project/NHANES/2.合并与预处理")

library(foreign) #读取xpt文件
library(dplyr)   # 数据处理
library(tidyr)
rm(list = ls())
###########文件读取#########
###demo文件读取
demo <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\demo/DEMO_C.xpt")

###exam
bpx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\exam/BPX_C.xpt")
bmx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\exam/BMX_C.xpt")
OHX1 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\exam/OHXPRL_C.xpt")
OHX2 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\exam/OHXPRU_C.xpt")
OHX1 <- OHX1[,-(2:3)]
OHX <- merge(OHX2,OHX1,by = "SEQN")
#牙周炎状态以及pisa计算
# 只保留完成口腔检查样本
df0 <- OHX %>% filter(OHAEXSTS == 1)
# 将 99 和 9 转为 NA
df0 <- df0 %>%
  mutate(across(starts_with("OHD"), ~na_if(., 99))) %>%
  mutate(across(matches("^OHX\\d{2}BP[MSD]$"), ~na_if(., 9)))
#抽取长表：site 级别的 CAL/PD ——————————————
df_long <- df0 %>%
  pivot_longer(
    cols      = matches("^OHD\\d{2}(PC|LA)[MSD]$"),
    names_to  = c("tooth","measure","site"),
    names_pattern = "OHD(\\d{2})(PC|LA)([MSD])",
    values_to = "value"
  ) %>%
  pivot_wider(names_from = measure, values_from = value) %>%
  mutate(
    CAL = as.numeric(LA),
    PD  = as.numeric(PC)
  ) %>%
  filter(!is.na(CAL) | !is.na(PD))

#site 级别的 BOP ——————————————————————
df_bop <- df0 %>%
  pivot_longer(
    cols      = matches("^OHX\\d{2}BP[MSD]$"),
    names_to  = c("tooth","site"),
    names_pattern = "OHX(\\d{2})BP([MSD])",
    values_to = "BOP"
  ) %>%
  mutate(BOP = as.integer(BOP)) %>%
  filter(!is.na(BOP))

#合并 CAL/PD 与 BOP，然后分牙汇总出最大值 —————————
df_tooth <- inner_join(df_long, df_bop, by = c("SEQN","tooth","site")) %>%
  group_by(SEQN, tooth) %>%
  summarise(
    max_AL = max(CAL, na.rm = TRUE),
    max_PD = max(PD,  na.rm = TRUE),
    any_BOP = any(BOP == 1, na.rm = TRUE),
    .groups = "drop"
  )


#每人级别的计数 & 诊断 ——————————————————————
df_perio <- df_tooth %>%
  group_by(SEQN) %>%
  summarise(
    count_al_6  = sum(max_AL >= 6, na.rm = TRUE),
    count_al_4  = sum(max_AL >= 4, na.rm = TRUE),
    count_al_3  = sum(max_AL >= 3, na.rm = TRUE),
    count_pd_5  = sum(max_PD >= 5, na.rm = TRUE),
    count_pd_4  = sum(max_PD >= 4, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    PERIO_STATUS = case_when(
      count_al_6 >= 2 & count_pd_5 >= 2                   ~ 3L,  # 重度
      count_al_4 >= 2 | count_pd_5 >= 2                    ~ 2L,  # 中度
      (count_al_3 >= 2 & count_pd_4 >= 2) | (count_pd_5 >= 1) ~ 1L, # 轻度
      TRUE                                                ~ 0L   # 无
    )
  ) %>%
  select(SEQN, PERIO_STATUS)

#PESA 插值函数 & PISA 计算 ——————————————————
pesa_tbl <- tibble(
  CAL_mm = 0:8,
  PESA_mm2 = c(0, 5.21,13.38,27.71,48.33,75.26,108.51,148.08,193.98)
)
pesa_fun <- with(pesa_tbl, approxfun(CAL_mm, PESA_mm2, rule = 2))

pisa_summary <- df_long %>%
  inner_join(df_bop, by = c("SEQN","tooth","site")) %>%
  mutate(
    PESA_site = pesa_fun(CAL),
    PISA_pt   = if_else(BOP == 1, PESA_site, 0)
  ) %>%
  group_by(SEQN) %>%
  summarise(
    PESA_total = sum(PESA_site, na.rm = TRUE),
    PISA       = sum(PISA_pt,    na.rm = TRUE),
    .groups = "drop"
  )

# ——— 8. 合并最终结果 & 写盘 —————————————————————
OHX <- df_perio %>%
  left_join(pisa_summary, by = "SEQN")

#write.csv(OHX, "nhanes2003_2004_perio_pisa.csv",row.names = F)

###lab
l16 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L16_C.xpt")
l06bmt <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06BMT_C.xpt")
l39epp <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L39EPP_C.xpt")
l40fe <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L40FE_C.xpt")
l06tfr <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06TFR_C.xpt")
l06nb <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06NB_C.xpt")
l06cot <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06COT_C.xpt")
l39epp <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L39EPP_C.xpt")
l45vit <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L45VIT_C.xpt")
l06vit <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06VIT_C.xpt")
vid <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/VID_C.xpt")
l06uhg <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L06UHG_C.xpt")
l13am <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L13AM_C.xpt")
l13 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L13_C.xpt")
l25 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L25_C.xpt")
l11 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L11_C.xpt")
#sscard <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/SSCARD_A.xpt")
l10 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L10_C.xpt")
l10am <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L10AM_C.xpt")
l40 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\lab/L40_C.xpt")


###ques
alq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/ALQ_C.xpt")
bpq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/BPQ_C.xpt")
diq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/DIQ_C.xpt")
kiq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/KIQ_U_C.xpt")
mcq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/MCQ_C.xpt")
smq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2003-2004\\ques/SMQ_C.xpt")

########变量提取########
##按seqn合并所有文件
# 将所有数据框放入列表中
df_list <- list(alq, bmx, bpq, bpx, demo, 
                diq, kiq, l06bmt, l06cot, l06nb,  
                l06tfr, l06uhg, l06vit, l10, l10am, 
                l11, l13, l13am, l16, l25, 
                l39epp, l40, l40fe, l45vit, mcq,
                OHX, smq, vid)
# 使用 Reduce 和 merge 进行迭代全外连接
merged_df <- Reduce(
  function(x, y) merge(x, y, by = "SEQN", all = TRUE),
  df_list
)
#提取列名
# 指定列名向量
selected_columns <- c("SEQN","RIAGENDR","RIDAGEYR","RIDRETH1","DMDEDUC2",
                      "DMDMARTL","INDFMPIR","SDMVSTRA","SDMVPSU","BPXSAR",
                      "BPXDAR","BMXBMI","PERIO_STATUS","PESA_total","PISA",
                      "URXUMA","URXUCR.x","LBXBPB","LBXBCD","LBXEPP",
                      "LBXIRN","LBXTIB","LBDFER","LBXFOL","LBXB12",
                      "LBXTHG","LBXIHG","LBXRBF","LBXCOT","LBXSEL",
                      "LBXVIA","LBXVIC","LBDVIDMS","URXUHG","LBXTR",
                      "LBDLDL","LBXTC","LBXHDD","LBXWBCSI","LBDLYMNO",
                      "LBDMONO","LBDNENO","LBDEONO","LBDBANO","LBXRBCSI",
                      "LBXHGB","LBXPLTSI","LBXCRP","LBXBAP",
                      "LBXGH","LBXGLU","LBXIN","WTSAF2YR.x",
                      "LBXSCA","LBXSTB","LBXSTP","LBXSUA","LBXSGB",
                      "LBXSAL","LBXSCR","ALQ101","ALQ110","ALQ120Q",
                      "ALQ120U","ALQ130","ALQ140Q","ALQ140U","ALQ150",
                      "BPQ020","DIQ010","KIQ022","MCQ160B","MCQ160C",
                      "MCQ160D","MCQ160E","MCQ160F","MCQ220","SMQ020",
                      "SMQ040")

# 匹配列名
subset_df <- merged_df %>% 
  select(all_of(selected_columns))
# 修改部分列名匹配1999-2000列名
name_mapping <- c(
  "LBXFER" = "LBDFER",
  "LBDHDL" = "LBXHDD",
  "ALQ100" = "ALQ101",
  "KIQ020" = "KIQ022",
  "URXUCR" = "URXUCR.x",
  "LBXVIDMS" = "LBDVIDMS"
)
subset_df <- subset_df %>% rename(!!!name_mapping)

write.csv(subset_df, "nhanes2003_2004_merge.csv",row.names = F)
