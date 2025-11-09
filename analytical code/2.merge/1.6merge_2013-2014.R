setwd("D:/project/NHANES/2.合并与预处理")

library(foreign) #读取xpt文件
library(dplyr)   # 数据处理
library(tidyr)
rm(list = ls())
###########文件读取#########
###demo文件读取
demo <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\demo/DEMO_H.xpt")

###exam
bpx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\exam/BPX_H.xpt")
# 血压处理
bpx <- bpx %>%
  rowwise() %>%
  mutate(
    # 原始四次读数，先把 0 和 NA 全部设为 NA，再剔除
    sbp_all = list(c(BPXSY1, BPXSY2, BPXSY3, BPXSY4)),
    dbp_all = list(c(BPXDI1, BPXDI2, BPXDI3, BPXDI4)),
    
    # 先把 0->NA，再去掉 NA
    sbp_readings = list( na.omit( ifelse(sbp_all == 0, NA, sbp_all) ) ),
    dbp_readings = list( na.omit( ifelse(dbp_all == 0, NA, dbp_all) ) ),
    # 排除第1次读数并计算平均
    BPXSAR = {
      v <- sbp_readings
      if (length(v) >= 3) mean(v[-1]) else if (length(v) == 2) v[2] else v[1]
    },
    BPXDAR = {
      v <- dbp_readings
      if (length(v) >= 3) mean(v[-1]) else if (length(v) == 2) v[2] else v[1]
    }
  ) %>%
  ungroup()

bmx <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\exam/BMX_H.xpt")
OHX <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\exam/OHXPER_H.xpt")

#牙周炎状态以及pisa计算
# 只保留完成口腔检查样本
df0 <- OHX %>% filter(OHDEXSTS == 1)
# 将 99 和 9 转为 NA
df0 <- df0 %>%
  mutate(across(starts_with("OHX"), ~na_if(., 99)))
#抽取长表：site 级别的 CAL/PD ——————————————
df_long <- df0 %>%
  pivot_longer(
    cols      = matches("^OHX\\d{2}(PC|LA)[MSDPLA]$"),
    names_to  = c("tooth","measure","site"),
    names_pattern = "OHX(\\d{2})(PC|LA)([MSDPLA])",
    values_to = "value"
  ) %>%
  pivot_wider(names_from = measure, values_from = value) %>%
  mutate(
    CAL = as.numeric(LA),
    PD  = as.numeric(PC)
  ) %>%
  filter(!is.na(CAL) | !is.na(PD))


#合并 CAL/PD 与 BOP，然后分牙汇总出最大值 —————————
df_tooth <- df_long %>% group_by(SEQN, tooth) %>%
  summarise(
    max_AL = max(CAL, na.rm = TRUE),
    max_PD = max(PD,  na.rm = TRUE),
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
  mutate(
    BOP_proxy = if_else(PC >= 4, 1L, 0L),    # PD>=4 mm 代替出血
    PESA_site = pesa_fun(CAL),               # 每个探点的 PESA
    PISA_pt   = if_else(BOP_proxy == 1L,     #每个出血位点计算pisa
                        PESA_site,
                        0)                  
  ) %>%
  group_by(SEQN) %>%
  summarise(
    PESA_total = sum(PESA_site, na.rm = TRUE),
    PISA = sum(PISA_pt,    na.rm = TRUE),
    .groups    = "drop"
  )

#合并最终结果 & 写盘 —————————————————————
OHX <- df_perio %>%
  left_join(pisa_summary, by = "SEQN")

write.csv(OHX, "nhanes2013_2014_perio_pisa.csv",row.names = F)

###lab
alb_cr <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/ALB_CR_H.xpt")
pbcd <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/PBCD_H.xpt")
biopro <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/BIOPRO_H.xpt")
folfms <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/FOLFMS_H.xpt")
vitb12 <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/VITB12_H.xpt")
ihg <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/IHGEM_H.xpt")
folate <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/FOLATE_H.xpt")
cot <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/COT_H.xpt")
vid <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/VID_H.xpt")
uhg <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/UHG_H.xpt")
trigly <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/TRIGLY_H.xpt")
tchol <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/TCHOL_H.xpt")
hdl <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/HDL_H.xpt")
cbc <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/CBC_H.xpt")
ghb <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/GHB_H.xpt")
glu <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/GLU_H.xpt")
ins <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\lab/INS_H.xpt")

###ques
alq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/ALQ_H.xpt")
bpq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/BPQ_H.xpt")
diq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/DIQ_H.xpt")
kiq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/KIQ_U_H.xpt")
mcq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/MCQ_H.xpt")
smq <- read.xport("D:\\project\\NHANES\\1.ori_data\\2013-2014\\ques/SMQ_H.xpt")

########变量提取########
##按seqn合并所有文件
# 将所有数据框放入列表中
df_list <- list(alb_cr, alq, biopro, bmx, bpq,
                bpx, cbc, cot, demo, 
                diq, folate, folfms, ghb, glu, 
                hdl, ihg, ins, kiq, mcq, OHX, 
                pbcd, smq, tchol, trigly, uhg, vid, vitb12)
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
                      "URXUMA","URXUCR.x","LBXBPB","LBXBCD",
                      "LBXSIR","LBDFOT","LBDB12",
                      "LBXTHG","LBXIHG","LBDRFO","LBXCOT","LBXBSE",
                      "LBXVIDMS","URXUHG","LBXTR",
                      "LBDLDL","LBXTC","LBDHDD","LBXWBCSI","LBDLYMNO",
                      "LBDMONO","LBDNENO","LBDEONO","LBDBANO","LBXRBCSI",
                      "LBXHGB","LBXPLTSI",
                      "LBXGH","LBXGLU","LBXIN","WTSAF2YR.x",
                      "LBXSCA","LBXSTB","LBXSTP","LBXSUA","LBXSGB",
                      "LBXSAL","LBXSCR","ALQ101","ALQ110","ALQ120Q",
                      "ALQ120U","ALQ130","ALQ141Q","ALQ141U","ALQ151",
                      "BPQ020","DIQ010","KIQ022","MCQ160B","MCQ160C",
                      "MCQ160D","MCQ160E","MCQ160F","MCQ220","SMQ020",
                      "SMQ040")

# 匹配列名
subset_df <- merged_df %>% 
  select(all_of(selected_columns))
# 修改部分列名匹配1999-2000列名
name_mapping <- c(
  "LBXIRN" = "LBXSIR",
  "LBXFOL" = "LBDFOT",
  "LBXB12" = "LBDB12",
  "LBXRBF" = "LBDRFO",
  "LBXSEL" = "LBXBSE",
  "ALQ100" = "ALQ101",
  "ALQ140Q" = "ALQ141Q",
  "ALQ140U" = "ALQ141U",
  "ALQ150" = "ALQ151",
  "KIQ020" = "KIQ022",
  "URXUCR" = "URXUCR.x"
)
subset_df <- subset_df %>% rename(!!!name_mapping)

write.csv(subset_df, "nhanes2013_2014_merge.csv",row.names = F)
