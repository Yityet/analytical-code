setwd("D:/project/NHANES/2.合并与预处理")

library(foreign) #读取xpt文件
library(dplyr)   # 数据处理
library(tidyr)
rm(list = ls())
###########文件读取#########
###demo文件读取
demo <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\demo/DEMO_B.xpt")

###exam
bpx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\exam/BPX_B.xpt")
bmx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\exam/BMX_B.xpt")
OHX1 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\exam/OHXPRL_B.xpt")
OHX2 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\exam/OHXPRU_B.xpt")
OHX1 <- OHX1[,-(2:3)]
OHX <- merge(OHX2,OHX1,by = "SEQN")
#牙周炎状态以及pisa计算
# 只保留完成口腔检查样本
df0 <- OHX %>% filter(OHAEXSTS == 1)
# 将 99 和 9 转为 NA
df0 <- df0 %>%
  mutate(across(starts_with("OHD"), ~na_if(., 99))) %>%
  mutate(across(matches("^OHX\\d{2}BP[MSD]$"), ~na_if(., 9)))
# ——— 3. 抽取长表：site 级别的 CAL/PD ——————————————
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

# ——— 4. site 级别的 BOP ——————————————————————
df_bop <- df0 %>%
  pivot_longer(
    cols      = matches("^OHX\\d{2}BP[MSD]$"),
    names_to  = c("tooth","site"),
    names_pattern = "OHX(\\d{2})BP([MSD])",
    values_to = "BOP"
  ) %>%
  mutate(BOP = as.integer(BOP)) %>%
  filter(!is.na(BOP))

# ——— 5. 合并 CAL/PD 与 BOP，然后分牙汇总出最大值 —————————
df_tooth <- inner_join(df_long, df_bop, by = c("SEQN","tooth","site")) %>%
  group_by(SEQN, tooth) %>%
  summarise(
    max_AL = max(CAL, na.rm = TRUE),
    max_PD = max(PD,  na.rm = TRUE),
    any_BOP = any(BOP == 1, na.rm = TRUE),
    .groups = "drop"
  )

# ——— 6. 每人级别的计数 & 诊断 ——————————————————————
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

# ——— 7. PESA 插值函数 & PISA 计算 ——————————————————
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

#write.csv(OHX, "nhanes2001_2002_perio_pisa.csv",row.names = F)

###lab
l16 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L16_B.xpt")
l06 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L06_B.xpt")
l39 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L39_B.xpt")
l40fe <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L40FE_B.xpt")
l06vit <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L06VIT_B.xpt")
vid <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/VID_B.xpt")
l13am <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L13AM_B.xpt")
l13 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L13_B.xpt")
l25 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L25_B.xpt")
l11 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L11_B.xpt")
#sscard <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/SSCARD_A.xpt")
l10 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L10_B.xpt")
l10am <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L10AM_B.xpt")
l40 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\lab/L40_B.xpt")

###ques
alq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/ALQ_B.xpt")
bpq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/BPQ_B.xpt")
diq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/DIQ_B.xpt")
kiq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/KIQ_U_B.xpt")
mcq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/MCQ_B.xpt")
smq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2001-2002\\ques/SMQ_B.xpt")

########变量提取########
##按seqn合并所有文件
# 将所有数据框放入列表中
df_list <- list(alq, bmx, bpq, bpx, demo, 
                diq, kiq, l06, l06vit, l10,  
                l10am, l11, l13, l13am, l16, 
                l25, l39, l40, l40fe, mcq, 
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
                      "URXUMA","URXUCR","LBXBPB","LBXBCD","LBXEPP",
                      "LBXIRN","LBDTIB","LBXFER","LBXFOL","LBXB12",
                      "LBXTHG","LBXIHG","LBXRBF","LBXCOT",
                      "LBXVIA","LBXVIE","LBDVIDMS","URXUHG","LBXTR",
                      "LBDLDL","LBXTC","LBDHDL","LBXWBCSI","LBDLYMNO",
                      "LBDMONO","LBDNENO","LBDEONO","LBDBANO","LBXRBCSI",
                      "LBXHGB","LBXPLTSI","LBXCRP","LBXFB","LBDBAP",
                      "LBXGH","LBXGLU","LBXIN","WTSAF2YR.x",
                      "LBXSCA","LBDSTB","LBXSTP","LBXSUA","LBXSGB",
                      "LBXSAL","LBDSCR","ALD100","ALQ110","ALQ120Q",
                      "ALQ120U","ALQ130","ALQ140Q","ALQ140U","ALQ150",
                      "BPQ020","DIQ010","KIQ022","MCQ160B","MCQ160C",
                      "MCQ160D","MCQ160E","MCQ160F","MCQ220","SMQ020",
                      "SMQ040")

# 匹配列名
subset_df <- merged_df %>% 
  select(all_of(selected_columns))
# 修改部分列名匹配1999-2000列名
name_mapping <- c(
  "LBXTIB" = "LBDTIB",
  "LBXBAP" = "LBDBAP",
  "LBXSTB" = "LBDSTB",
  "LBXSCR" = "LBDSCR",
  "ALQ100" = "ALD100",
  "KIQ020" = "KIQ022",
  "LBXVIDMS" = "LBDVIDMS"
)
subset_df <- subset_df %>% rename(!!!name_mapping)

write.csv(subset_df, "nhanes2001_2002_merge.csv",row.names = F)
