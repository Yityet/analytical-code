setwd("D:\\课题\\NHANES\\ori_data/2001-2002")

library(foreign)
library(dplyr)   # 数据处理
library(tidyr)   # 数据整形

rm(list = ls())
######demo/年龄、性别、种族、教育水平成人、婚姻状况、家庭收入与贫困率（PIR）#####
demo <- read.xport("demo/DEMO_B.xpt")

demo_merge <- demo[,c("SEQN",
                      "RIAGENDR",#性别
                      "RIDAGEYR",#年龄
                      "RIDRETH1",#种族
                      "DMDEDUC2",#教育水平
                      "DMDMARTL",#婚姻状况
                      "INDFMPIR",#pir水平
                      "WTMEC4YR",#权重
                      "SDMVSTRA",#分层变量
                      "SDMVPSU"#主抽样单元
)]
demo_merge$WTMEC4YR <- demo_merge$WTMEC4YR*2
demo_merge <- demo_merge %>% 
  rename(WTMEC2YR = WTMEC4YR)
######examination/血压(收缩压、舒张压)、体重指数（BMI）、心血管健康、牙周炎诊断#####
bpx <- read.xport("exam/BPX_B.xpt")
bmx <- read.xport("exam/BMX_B.xpt")
OHX1 <- read.xport("exam/OHXPRL_B.xpt")
OHX2 <- read.xport("exam/OHXPRU_B.xpt")

OHX1 <- OHX1[,-(2:3)]
OHX <- merge(OHX2,OHX1,by = "SEQN")

##PISA计算
# 1. 筛选完成检查的个体，保留 PD（PCD/PCM…PCA）与 CAL（LAD/LAM…LAA）
df_raw <- OHX %>%
  filter(OHAEXSTS == 1) %>%  # 仅保留有效 LOA 检查者
  select(
    SEQN,
    starts_with("OHD"),
    starts_with("OHX"),
    -ends_with("CJM"),        # 可按需删除 CEJ 变量，不影响 CAL 已提供
    -ends_with("CJS"),
    -ends_with("CJD")
  )
df_raw <- df_raw %>%
  mutate(across(starts_with("OHX"), ~replace(., . == 9, NA)))

df_raw <- df_raw %>%
  mutate(across(starts_with("OHD"), ~replace(., . == 99, NA)))
# 2. 转为长格式，提取 PD 与 CAL
df_long <- df_raw %>%
  pivot_longer(
    cols = matches("^OHD\\d{2}(PC|LA)[MSD]$"),
    names_to  = c("tooth", "measure", "site"),
    names_pattern = "OHD(\\d{2})(PC|LA)([MSD])",
    values_to = "value"
  ) %>%
  mutate(
    tooth = as.integer(tooth),
    PD    = if_else(measure == "PC", as.numeric(value), NA_real_),
    CAL   = if_else(measure == "LA", as.numeric(value), NA_real_)
  ) %>%
  select(SEQN, tooth, site, PD, CAL)

#pivot 出血数据 
bleed_long <- df_raw %>%
  pivot_longer(
    cols        = matches("^OHX\\d{2}BP[DMS]$"),
    names_to    = c("tooth","bp_pos"),
    names_pattern = "OHX(\\d{2})BP([DMS])",
    values_to   = "bleed"
  ) %>%
  mutate(
    tooth = as.integer(tooth),
    # 假设 BP1→D (Distal), BP2→M (Mid), BP3→B (Buccal) —— 根据实际对应关系调整
    site = case_when(
      bp_pos == "D" ~ "D",
      bp_pos == "M" ~ "M",
      bp_pos == "S" ~ "S",
      TRUE          ~ NA_character_
    )
  ) %>%
  select(SEQN, tooth, site, bleed)

# 3. 构建 CAL→PESA 插值函数
pesa_tbl <- tibble(
  CAL_mm   = 0:8,
  PESA_mm2 = c(0, 5.21, 13.38, 27.71, 48.33, 75.26, 108.51, 148.08, 193.98)
)
pesa_fun <- with(pesa_tbl, approxfun(CAL_mm, PESA_mm2, rule = 2))

#4.计算每点 PESA_site 与 PISA
df_pisa_pt <- df_long %>%
  left_join(bleed_long, by = c("SEQN","tooth","site")) %>%
  mutate(
    # 出血判定：bleed==1 或 PD>3
    BOP_flag   = if_else(bleed == 1 | PD > 3, 1L, 0L),
    PESA_site  = pesa_fun(CAL),
    PISA_pt    = PESA_site * BOP_flag
  )
#5.汇总至受试者层面
df_pisa <- df_pisa_pt %>%
  group_by(SEQN) %>%
  summarise(
    PESA_total = sum(PESA_site, na.rm = TRUE),
    PISA       = sum(PISA_pt,    na.rm = TRUE),
    .groups    = "drop"
  )


#牙周炎诊断的处理
#轻度牙周炎：≥ 2个AL≥3mm的邻面间部位和≥2个PD≥4mm的邻间部位||1个PD≥5mm的部位
#中度牙周炎：≥ 2个AL≥4mm的邻面间部||≥ 2个PD≥5mm的邻间部位
#重度牙周炎：≥ 2个AL≥6mm的邻间部位和≥1个PD≥5mm的邻间部位

df <- OHX
# 替换值为99为NA（缺失）
df <- df %>% mutate(across(everything(), ~if_else(. == 99, NA_real_, .)))

# 牙齿编号和位点
teeth <- sprintf("%02d", 2:31)
positions <- c("M", "S", "D")

# 定义诊断函数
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
  if (count_al_6 >= 2 && count_pd_5 >= 1) {
    return(3)  # 重度
  } else if (count_al_4 >= 2 || count_pd_5 >= 2) {
    return(2)  # 中度
  } else if (count_al_3 >= 2 && count_pd_4 >= 2) {
    return(1)  # 轻度
  } else {
    return(0)  # 无牙周炎
  }
}

# 应用诊断函数
df$PERIO_STATUS <- apply(df, 1, diagnose)
df1 <- df[,c("SEQN","PERIO_STATUS")]
OHX <- merge(df_pisa,df1,by = "SEQN")

#合并
exam_list <- list(bpx,bmx,OHX)#要合并的数据框列表
all_merge <- function(df_list) {
  merged <- df_list[[1]]
  for (i in 2:length(df_list)) {
    merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
  }
  return(merged)
}#合并函数

merged_data <- all_merge(exam_list)

#变量提取
exam_merge <- merged_data[,c("SEQN",
                             "BPXSAR" ,#收缩压
                             "BPXDAR" ,#舒张压
                             "BMXBMI",#bmi
                             "PISA",#牙周病诊断情况
                             "PERIO_STATUS"
)]

#######laboratory######
LAB16 <- read.xport("lab/L16_B.xpt")
LAB06 <- read.xport("lab/L06_B.xpt")
LAB13AM <- read.xport("lab/L13AM_B.xpt")
LAB13 <- read.xport("lab/L13_B.xpt")
LAB25 <- read.xport("lab/L25_B.xpt")
LAB10 <- read.xport("lab/L10_B.xpt")
SSCARD_A <- read.xport("lab/SSCARD_A.xpt")
LAB10AM <- read.xport("lab/L10AM_B.xpt")

##简化合并版本
all_merge <- function(df_list) {
  merged <- df_list[[1]]
  for (i in 2:length(df_list)) {
    merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
  }
  return(merged)
}

lab_list <- list(LAB06,LAB10,LAB10AM,LAB13,LAB13AM,LAB16,
                 LAB25,SSCARD_A)

merged_data <- all_merge(lab_list)

#筛选变量
lab_merge <- merged_data[,c("SEQN",
                            "URXUMA",#尿液白蛋白
                            "URXUCR",#尿液肌酐
                            "LBDRBFSI",#红细胞叶酸
                            "LBDFOLSI",#血清叶酸
                            "LBDTRSI",#甘油三脂
                            "LBDLDLSI",#ldl
                            "LBDTCSI",#总胆固醇
                            "LBDHDLSI",#hdl
                            "LBDLYMNO",#淋巴细胞计数
                            "LBDNENO",#中性粒细胞计数
                            "LBXPLTSI",#血小板计数
                            "SSALB",#白蛋白
                            "LBXGLUSI",#空腹血糖
                            "LBXINSI",#空腹胰岛素
                            "LBXGH"#糖化血红蛋白
)]

######questionaire####
alq <- read.xport("ques/ALQ_B.xpt")
bpq <- read.xport("ques/BPQ_B.xpt")
mcq <- read.xport("ques/MCQ_B.xpt")
hsq <- read.xport("ques/HSQ_B.xpt")
diq <- read.xport("ques/DIQ_B.xpt")
kiq <- read.xport("ques/KIQ_U_B.xpt")
smq <- read.xport("ques/SMQ_B.xpt")

##简化版合并函数
all_merge <- function(df_list) {
  merged <- df_list[[1]]
  for (i in 2:length(df_list)) {
    merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
  }
  return(merged)
}

ques_list <- list(alq,bpq,mcq,hsq,diq,kiq,smq)
merged_data <- all_merge(ques_list)
#筛选变量
ques_merge <- merged_data[,c("SEQN"
                             #"ALQ101"#
                             ,"ALQ110"
                             ,"ALQ120Q"
                             ,"ALQ120U"
                             ,"ALQ130"#
                             ,"BPQ020"
                             ,"MCQ160B"
                             ,"MCQ160C"
                             ,"MCQ160D"
                             ,"MCQ160E"
                             ,"MCQ160F"
                             ,"MCQ220"
                             ,"HSQ510"
                             ,"DIQ010"
                             ,"KIQ022"
                             ,"SMQ020"
                             ,"SMQ040"
)]

#####合并各项检查数据#######
##简化版合并函数
all_merge <- function(df_list) {
  merged <- df_list[[1]]
  for (i in 2:length(df_list)) {
    merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
  }
  return(merged)
}

all_list <- list(demo_merge,exam_merge,ques_merge,lab_merge)
all_data <- all_merge(all_list)

write.csv(all_data,"2001-2002_PISA.csv",row.names = F)
