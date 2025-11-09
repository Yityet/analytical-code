setwd("D:\\课题\\NHANES\\ori_data\\2013-2014")
library(foreign)
library(dplyr)   # 数据处理
library(tidyr)   # 数据整形
######demo/年龄、性别、种族、教育水平成人、婚姻状况、家庭收入与贫困率（PIR）#####
demo <- read.xport("demo/DEMO_H.xpt")

demo_merge <- demo[,c("SEQN",
                      "RIAGENDR",#性别
                      "RIDAGEYR",#年龄
                      "RIDRETH1",#种族
                      "DMDEDUC2",#教育水平
                      "DMDMARTL",#婚姻状况
                      "INDFMPIR",#pir水平
                      "WTMEC2YR",#权重
                      "SDMVSTRA",#分层变量
                      "SDMVPSU"#主抽样单元#pir水平
)]
######examination/血压(收缩压、舒张压)、体重指数（BMI）、心血管健康、牙周炎诊断#####
bpx <- read.xport("exam/BPX_H.xpt")
bmx <- read.xport("exam/BMX_H.xpt")
OHX <- read.xport("exam/OHXPER_H.xpt")

#血压的处理
#收缩压
bpx <- bpx %>%
  mutate(BPXSAR = rowMeans(across(c(BPXSY1, BPXSY2, BPXSY3,BPXSY4)), na.rm = TRUE))
#舒张压
bpx <- bpx %>%
  mutate(BPXDAR = rowMeans(across(c(BPXDI1, BPXDI2, BPXDI3,BPXDI4)), na.rm = TRUE))

##PISA计算
# 1. 筛选完成检查的个体，保留 PD（PCD/PCM…PCA）与 CAL（LAD/LAM…LAA）
df <- OHX %>%
  filter(OHDEXSTS == 1, OHDPDSTS == 1, OHDEXCLU == 2) %>%  # 仅保留有效 LOA 检查者
  select(
    SEQN,
    starts_with("OHX"),       # 包含所有 LOA 相关变量
    -ends_with("CJD"),        # 可按需删除 CEJ 变量，不影响 CAL 已提供
    -ends_with("CJM"),
    -ends_with("CJS"),
    -ends_with("CJP"),
    -ends_with("CJL"),
    -ends_with("CJA")
  )
df[df==99] <- NA
# 2. 整理为长格式，便于按“牙位+探诊位”循环计算
df_long <- df %>%
  pivot_longer(
    cols = matches("^OHX\\d{2}(PC|LA)[DMSPLA]$"),  # 筛选符合结构的变量
    names_to = c("tooth", "measure", "site"),
    names_pattern = "OHX(\\d{2})(PC|LA)([DMSPLA])",
    values_to = "value"
  ) %>%
  mutate(
    tooth = as.numeric(tooth),
    PD  = if_else(measure == "PC", as.numeric(value), NA_real_),
    CAL = if_else(measure == "LA", as.numeric(value), NA_real_)
  ) %>%
  select(SEQN, tooth, site, PD, CAL) %>%
  group_by(SEQN, tooth, site) %>%
  summarise(across(c(PD, CAL), ~ first(na.omit(.))), .groups = "drop")

#3.定义 NHANES/文献通用的 PESA 映射表
pesa_tbl <- data.frame(
  CAL_mm = 0:8,
  PESA_mm2 = c(0, 5.21, 13.38, 27.71, 48.33, 75.26, 108.51, 148.08, 193.98)
)
pesa_fun <- approxfun(pesa_tbl$CAL_mm, pesa_tbl$PESA_mm2, rule=2)

#4.计算每点 PESA_site 与 PISA
df_pisa_pt <- df_long %>%
  mutate(
    PESA_site = pesa_fun(CAL),          # CAL → PESA (mm²) 转换&#8203;:contentReference[oaicite:7]{index=7}
    BOP_proxy = as.integer(PD > 3),     # PD>3mm 近似 BOP 阳性&#8203;:contentReference[oaicite:8]{index=8}
    PISA_pt   = PESA_site * BOP_proxy   # 仅出血点位计入
  )

#5.汇总至受试者层面
df_pisa <- df_pisa_pt %>%
  group_by(SEQN) %>%
  summarise(
    PESA_total = sum(PESA_site, na.rm=TRUE),
    PISA       = sum(PISA_pt,    na.rm=TRUE),
    .groups = "drop"
  )

#牙周炎诊断的处理
#轻度牙周炎：≥ 2个AL≥3mm的邻面间部位和≥2个PD≥4mm的邻间部位||1个PD≥5mm的部位
#中度牙周炎：≥ 2个AL≥4mm的邻面间部||≥ 2个PD≥5mm的邻间部位
#重度牙周炎：≥ 2个AL≥6mm的邻间部位和≥1个PD≥5mm的邻间部位

OHX <- OHX[OHX$OHDEXCLU==2,]#取口腔健康检查完全的人群

df <- OHX
# 替换值为99为NA（缺失）
df <- df %>% mutate(across(everything(), ~if_else(. == 99, NA_real_, .)))

# 牙齿编号和位点
teeth <- sprintf("%02d", 2:31)
positions <- c("D", "M", "S", "P", "L", "A")

# 定义诊断函数
diagnose <- function(row) {
  # 每颗牙齿最大AL
  max_al <- sapply(teeth, function(t) {
    al_cols <- paste0("OHX", t, "LA", positions)
    al_vals <- as.numeric(row[al_cols])
    if(all(is.na(al_vals))) return(NA)
    max(al_vals, na.rm = TRUE)
  })
  
  # 每颗牙齿最大PD
  max_pd <- sapply(teeth, function(t) {
    pd_cols <- paste0("OHX", t, "PC", positions)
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
OHX <- merge(df_pisa,df,by = "SEQN")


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
alb_cr_f <- read.xport("lab/ALB_CR_H.xpt")
folate_f <- read.xport("lab/FOLATE_H.xpt")
folfms <- read.xport("lab/FOLFMS_H.xpt")
trigly_f <- read.xport("lab/TRIGLY_H.xpt")
tchol_f <- read.xport("lab/TCHOL_H.xpt")
hdl_f <- read.xport("lab/HDL_H.xpt")
cbc_f <- read.xport("lab/CBC_H.xpt")
biopro_f <- read.xport("lab/BIOPRO_H.xpt")
glu_f <- read.xport("lab/GLU_H.xpt")
ins <- read.xport("lab/INS_H.xpt")
apob_f <- read.xport("lab/APOB_H.xpt")
ghb_f <- read.xport("lab/GHB_H.xpt")
lbxvidms <- read.xport("lab/VID_H.xpt")
##简化合并版本
all_merge <- function(df_list) {
  merged <- df_list[[1]]
  for (i in 2:length(df_list)) {
    merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
  }
  return(merged)
}

lab_list <- list(alb_cr_f,folate_f,folfms,trigly_f,tchol_f,hdl_f,
                 cbc_f,biopro_f,glu_f,ins,apob_f,ghb_f,lbxvidms)

merged_data <- all_merge(lab_list)

#筛选变量
lab_merge <- merged_data[,c("SEQN",
                            "URXUMA",#尿液白蛋白
                            "URXUCR",#尿液肌酐
                            "LBDRFOSI",#红细胞叶酸
                            "LBDFOTSI",#血清叶酸
                            #  "LBDFERSI",#铁蛋白
                            "LBDTRSI",#甘油三脂
                            "LBDLDLSI",#ldl
                            "LBDTCSI",#总胆固醇
                            "LBDHDDSI",#hdl
                            "LBDLYMNO",#淋巴细胞计数
                            "LBDNENO",#中性粒细胞计数
                            "LBXPLTSI",#血小板计数
                            # "LBXCRP",#c反应蛋白
                            "LBXSAL",#白蛋白
                            "LBDGLUSI",#空腹血糖
                            "LBDINSI",#空腹胰岛素
                            "LBDAPBSI",#载脂蛋白
                            "LBXGH",#糖化血红蛋白
                            "LBXVIDMS"#维生素d
)]

##简化合并版本
# all_merge <- function(df_list) {
#   merged <- df_list[[1]]
#   for (i in 2:length(df_list)) {
#     merged <- merge(merged, df_list[[i]], by = "SEQN", all = FALSE)
#   }
#   return(merged)
# }
# 
# mt <- all_merge(lab_list)

######questionaire####
alq <- read.xport("ques/ALQ_H.xpt")
bpq <- read.xport("ques/BPQ_H.xpt")
mcq <- read.xport("ques/MCQ_H.xpt")
hsq <- read.xport("ques/HSQ_H.xpt")
diq <- read.xport("ques/DIQ_H.xpt")
kiq <- read.xport("ques/KIQ_U_H.xpt")
smq <- read.xport("ques/SMQ_H.xpt")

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
ques_merge <- merged_data[,c("SEQN",
                             "ALQ101"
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

write.csv(all_data,"2013-2014_PISA.csv",row.names = F)
