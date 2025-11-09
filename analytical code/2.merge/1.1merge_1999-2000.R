setwd("D:/project/NHANES/2.合并与预处理")

library(foreign) #读取xpt文件
library(dplyr)   # 数据处理
library(tidyr)
rm(list = ls())
###########文件读取#########
###demo文件读取
demo <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\demo/DEMO.xpt")

###exam
bpx <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\exam/BPX.xpt")
bmx <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\exam/BMX.xpt")
##ohx
OHX <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\exam/OHXPERIO.xpt")
#牙周炎状态以及pisa计算
# 只保留完成口腔检查样本
df <- OHX %>% filter(OHAEXSTS == 1)
# 将 99 和 9 转为 NA
df <- df %>%
  mutate(across(starts_with("OHD"), ~na_if(., 99))) %>%
  mutate(across(c(OHXURGIN, OHXULGIN, OHXLLGIN, OHXLRGIN), ~na_if(., 9)))
#提取邻面 CAL 和 PD 并汇总到牙齿层面
#先筛除所有 CAL 和 PD 全为 NA 的行，再转为长格式，提高内存效率
temp <- df %>% select(matches("^OHD\\d{2}(PC|LA)[MS]$"))
valid_ids <- rowSums(is.na(temp)) < ncol(temp)
df <- df[valid_ids, ]
#牙齿编号和位点
teeth <- sprintf("%02d", 2:31)
positions <- c("M", "S")
#定义诊断函数
diagnose <- function(row) {
  # 每颗牙齿最大AL
  max_al <- sapply(teeth, function(t) {
    al_cols <- paste0("OHD", t, "LA", positions)
    al_vals <- as.numeric(row[al_cols])
    if(all(is.na(al_vals))) return(NA)
    max(al_vals, na.rm = TRUE)
  })
  # 每颗牙齿最大PD
  max_pd <- sapply(teeth, function(t) {
    pd_cols <- paste0("OHD", t, "PC", positions)
    pd_vals <- as.numeric(row[pd_cols])
    if(all(is.na(pd_vals))) return(NA)
    max(pd_vals, na.rm = TRUE)
  })
  # 所有牙齿都没有数据
  if (all(is.na(max_al)) && all(is.na(max_pd))) {
    return(NA)
  }
  # 统计满足标准的牙齿数
  count_al_6 <- sum(max_al >= 6, na.rm = TRUE)
  count_al_4 <- sum(max_al >= 4, na.rm = TRUE)
  count_al_3 <- sum(max_al >= 3, na.rm = TRUE)
  count_pd_5 <- sum(max_pd >= 5, na.rm = TRUE)
  count_pd_4 <- sum(max_pd >= 4, na.rm = TRUE)
  # 判断严重程度（优先级从高到低）
  if (count_al_6 >= 2 && count_pd_5 >= 2) {
    return(3)  # 重度
  } else if (count_al_4 >= 2 || count_pd_5 >= 2) {
    return(2)  # 中度
  } else if ((count_al_3 >= 2 && count_pd_4 >= 2)||count_pd_5 >= 1) {
    return(1)  # 轻度
  } else {
    return(0)  # 无牙周炎
  }
}
#应用诊断函数
df$PERIO_STATUS <- apply(df, 1, diagnose)
df1 <- df[,c("SEQN","PERIO_STATUS")]
#构建 CAL->PESA 插值函数
pesa_tbl <- tibble(
  CAL_mm = 0:8,
  PESA_mm2 = c(0, 5.21,13.38,27.71,48.33,75.26,108.51,148.08,193.98)
)
pesa_fun <- with(pesa_tbl, approxfun(CAL_mm, PESA_mm2, rule = 2))
#逐点计算 PISA
#先重用长表数据以获取 site 级别 CAL 和 PD
#添加筛选：仅保留含 PD/CAL 的测点
df_long <- df %>%
  pivot_longer(
    cols = matches("^OHD\\d{2}(PC|LA)[MS]$"),
    names_to  = c("tooth","measure","site"),
    names_pattern = "OHD(\\d{2})(PC|LA)([MS])",
    values_to = "value"
  ) %>%
  mutate(
    tooth = as.integer(tooth),
    PD    = if_else(measure == "PC", as.numeric(value), NA_real_),
    CAL   = if_else(measure == "LA", as.numeric(value), NA_real_)
  ) %>%
  filter(!(is.na(PD) & is.na(CAL)))
pisa_pt <- df_long %>%
  mutate(
    # 象限映射
    quadrant = case_when(
      tooth <=  8  ~ "UR",
      tooth <= 16  ~ "UL",
      tooth <= 24  ~ "LL",
      TRUE         ~ "LR"
    ),
    # 对应象限出血状态
    BOP_orig = case_when(
      quadrant == "UR" ~ OHXURGIN,
      quadrant == "UL" ~ OHXULGIN,
      quadrant == "LL" ~ OHXLLGIN,
      quadrant == "LR" ~ OHXLRGIN
    ),
    # 弥补点位出血标记
    BOP_flag = case_when(
      BOP_orig == 1       ~ 1L,
      BOP_orig == 0 & PD>3 ~ 1L,
      TRUE                 ~ 0L
    ),
    PESA_site = pesa_fun(CAL),
    PISA_pt   = PESA_site * BOP_flag
  )
#汇总 PISA 与 PESA_total
pisa_summary <- pisa_pt %>%
  group_by(SEQN) %>%
  summarise(
    PESA_total = sum(PESA_site, na.rm = TRUE),
    PISA       = sum(PISA_pt,    na.rm = TRUE),
    .groups = "drop"
  )
#合并结果并保存
OHX <- left_join(df1, pisa_summary, by = "SEQN")
write.csv(OHX, "nhanes1999_2000_perio_pisa.csv",row.names = F)

###lab
lab16 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB16.xpt")
lab06 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB06.xpt")
lab13am <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB13AM.xpt")
lab13 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB13.xpt")
lab25 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB25.xpt")
lab11 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB11.xpt")
#sscard_a <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/SSCARD_A.xpt")
lab10 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB10.xpt")
lab10am <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB10AM.xpt")
lab18 <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\lab/LAB18.xpt")

###ques
alq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/ALQ.xpt")
bpq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/BPQ.xpt")
diq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/DIQ.xpt")
kiq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/KIQ.xpt")
mcq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/MCQ.xpt")
smq <- read.xport("D:\\project\\NHANES\\1.ori_data\\1999-2000\\ques/SMQ.xpt")

########变量提取########
##按seqn合并所有文件
# 将所有数据框放入列表中
df_list <- list(alq, bmx, bpq, bpx, demo, 
                diq, kiq, lab06, lab10, lab10am, 
                lab11, lab13, lab13am, lab16, lab18, 
                lab25, mcq, OHX, smq)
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
                      "LBXIRN","LBXTIB","LBXFER","LBXFOL","LBXB12",
                      "LBXTHG","LBXIHG","LBXRBF","LBXCOT","LBXSEL",
                      "LBXGTC","LBXVIA","LBXVIE","URXUHG","LBXTR",
                      "LBDLDL","LBXTC","LBDHDL","LBXWBCSI","LBDLYMNO",
                      "LBDMONO","LBDNENO","LBDEONO","LBDBANO","LBXRBCSI",
                      "LBXHGB","LBXPLTSI","LBXCRP","LBXFB","LBXBAP",
                      "LBXGH","LBXGLU","LBXIN","WTSAF2YR.x",
                      "LBXSCA","LBXSTB","LBXSTP","LBXSUA","LBXSGB",
                      "LBXSAL","LBXSCR","ALQ100","ALQ110","ALQ120Q",
                      "ALQ120U","ALQ130","ALQ140Q","ALQ140U","ALQ150",
                      "BPQ020","DIQ010","KIQ020","MCQ160B","MCQ160C",
                      "MCQ160D","MCQ160E","MCQ160F","MCQ220","SMQ020",
                      "SMQ040")

# 匹配列名
subset_df <- merged_df %>% 
  select(all_of(selected_columns))
write.csv(subset_df, "nhanes1999_2000_merge.csv",row.names = F)

# 重命名列名
# 定义新列名向量
new_names <- c("id", "category", "value")
# 批量更改列名
colnames(df) <- new_names