setwd("D:/project/NHANES/2.合并与预处理")
library(foreign)
library(dplyr)   # 数据处理
library(tidyr)   # 数据整形
library(skimr)
library(purrr)
#####重新定义分类变量#######
#读取不同年份数据
rm(list = ls())#清空环境变量
y1 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes1999_2000_merge.csv")
y2 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes2001_2002_merge.csv")
y3 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes2003_2004_merge.csv")
y4 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes2009_2010_merge.csv")
y5 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes2011_2012_merge.csv")
y6 <- read.csv("D:/project/NHANES/2.合并与预处理/nhanes2013_2014_merge.csv")

# 将所有数据框放入一个列表
list_of_dfs <- list(y1,y2,y3,y4,y5,y6)

df <- bind_rows(list_of_dfs)
write.csv(df,"nhanes_merged_all.csv",row.names = F)

##########按流程进行数据筛选
#1.未筛选样本总数：61594
N1 <- nrow(df)

#2.牙周炎诊断为na数：37193
non_paragdise <- sum(is.na(df$PERIO_STATUS))
table(df$PERIO_STATUS,useNA = "ifany")
df1 <- df[!is.na(df$PERIO_STATUS),]
#3.结局变量na数：4174
non_outcom <- df1 %>%
  filter(is.na(MCQ160B) & is.na(MCQ160C) & is.na(MCQ160D) & is.na(MCQ160E) & 
           is.na(MCQ160F)) %>%nrow()
df2 <- df1[!(is.na(df1$MCQ160B) & is.na(df1$MCQ160C) & is.na(df1$MCQ160D) & is.na(df1$MCQ160E) & 
             is.na(df1$MCQ160F)),]
#4.权重为0或者na数：11302
non_wt <- sum(is.na(df2$WTSAF2YR.x) | df2$WTSAF2YR.x == 0)
df3 <- df2[!(is.na(df2$WTSAF2YR.x) | df2$WTSAF2YR.x == 0),]

year <- sum(df3$RIDAGEYR<20)
#去除以上缺失行
df1<- df[!(is.na(df$WTSAF2YR.x) | df$WTSAF2YR.x == 0), ]

df2<- df1[!(is.na(df1$MCQ160B) & is.na(df1$MCQ160C) & is.na(df1$MCQ160D) & 
                   is.na(df1$MCQ160E) & is.na(df1$MCQ160F)), ]

df3 <- df2[!(is.na(df2$PERIO_STATUS)), ]

skim(df3)

###########对数据进行缺失模式探索
vis_miss(df3)

#按变量的缺失值数量/百分比
gg_miss_var(df3, show_pct = TRUE) +
  labs(title = "各变量缺失值百分比")

#按观测值的缺失值数量
gg_miss_case(df3, order_cases = TRUE) +
  labs(title = "各观测值缺失值数量")

##vim
library(VIM)
#汇总缺失模式
aggr(df3, numbers = TRUE, prop = FALSE, cex.axis = .7, gap = 3)
#矩阵图
matrixplot(df3, cex.axis = 0.7)

#########分类变量处理
df <- df3
#教育水平
df$DMDEDUC2[df$DMDEDUC2==7] <- NA
df$DMDEDUC2[df$DMDEDUC2==9] <- NA
df$DMDEDUC2 <- cut(df$DMDEDUC2,
                   breaks = c(-Inf, 2, 4, Inf), 
                   labels = c(1, 2, 3))

#婚姻状况
df$DMDMARTL[df$DMDMARTL==77] <- NA
df$DMDMARTL[df$DMDMARTL==99] <- NA
table(df$DMDMARTL,useNA = "ifany")
df <- df %>%
  mutate(DMDMARTL = factor(case_when(
    DMDMARTL %in% c("1", "6") ~ "1",
    DMDMARTL %in% c("5") ~ "2",
    DMDMARTL %in% c("2","3","4") ~ "3",
    TRUE ~ as.character(DMDMARTL)
  )))
table(df$DMDMARTL,useNA = "ifany")

#PIR
df <- df %>%
  mutate(INDFMPIR = case_when(
    INDFMPIR < 1.5           ~ "1",
    INDFMPIR >= 1.5 & INDFMPIR <= 4.0 ~ "2",
    INDFMPIR > 4.0           ~ "3"
  ))
table(df$INDFMPIR,useNA = "ifany")

#bmi
df <- df %>%
  mutate(BMXBMI = case_when(
    BMXBMI < 25           ~ "1",
    BMXBMI >= 25 & BMXBMI < 30 ~ "2",
    BMXBMI >= 30           ~ "3"
  ))
table(df$BMXBMI,useNA = "ifany")

#饮酒频率
df$ALQ100[df$ALQ100==7] <- NA   
df$ALQ100[df$ALQ100==9] <- NA 
df$ALQ110[df$ALQ110==7] <- NA 
df$ALQ110[df$ALQ110==9] <- NA 
df$ALQ120U[df$ALQ120U==7] <- NA 
df$ALQ120U[df$ALQ120U==9] <- NA 
df$ALQ140U[df$ALQ140U==7] <- NA 
df$ALQ140U[df$ALQ140U==9] <- NA
df$ALQ120Q[df$ALQ120Q==777] <- NA
df$ALQ120Q[df$ALQ120Q==999] <- NA
df$ALQ140Q[df$ALQ140Q==777] <- NA
df$ALQ140Q[df$ALQ140Q==999] <- NA

df <- df %>%
  #频次 & 年饮酒量
  mutate(
    days_per_year = case_when(
      ALQ120U == 1 ~ ALQ120Q * 52,
      ALQ120U == 2 ~ ALQ120Q * 12,
      ALQ120U == 3 ~ ALQ120Q,
      TRUE         ~ NA_real_
    ),
    drinks_per_year = days_per_year * ALQ130,
    #日均饮酒量
    drinks_per_day = drinks_per_year / 365
  ) %>%
  #分组
  mutate(
    alcohol_use = case_when(
      ALQ100 == 2                                    ~ "0",
      drinks_per_day >  0 & drinks_per_day <=  5     ~ "1",
      drinks_per_day >  5 & drinks_per_day <= 10     ~ "2",
      drinks_per_day > 10                           ~ "3",
      TRUE                                         ~ NA_character_
    ),
    alcohol_use = factor(
      alcohol_use,
      levels = c("0", "1", "2", "3"),
      ordered = TRUE
    )
  )

table(df$alcohol_use, useNA = "ifany")

#高血压
df$BPQ020[df$BPQ020==7] <- NA
df$BPQ020[df$BPQ020==9] <- NA
table(df$BPQ020, useNA = "ifany")

##结局变量定义
#CVD
df <- df %>%
  mutate(
    cvd= if_else(
      (MCQ160B == 1) | (MCQ160C == 1) | (MCQ160D == 1) | (MCQ160E == 1) | (MCQ160F == 1),
      1,
      0
    )
  )
table(df$cvd, useNA = "ifany")
#CAD
df <- df %>%
  mutate(
    cad= if_else(
      (MCQ160C == 1) | (MCQ160D == 1) | (MCQ160E == 1),
      1,
      0
    )
  )
table(df$cad, useNA = "ifany")
#CHF
df <- df %>%
  mutate(
    chf= if_else(
      (MCQ160B == 1),
      1,
      0
    )
  )
table(df$chf, useNA = "ifany")
#strock
df <- df %>%
  mutate(
    stk= if_else(
      (MCQ160F == 1),
      1,
      0
    )
  )
table(df$stk, useNA = "ifany")

#CKD‑EPI eGFR（2009 年更新版）
df <- df %>%
  mutate(
    kappa = if_else(RIAGENDR == 2, 0.7, 0.9),
    alpha = if_else(RIAGENDR == 2, -0.329, -0.411),
    scr_k = LBXSCR / kappa,
    
    egfr_ckdepi = 141 *
      pmin(scr_k, 1) ^ alpha *
      pmax(scr_k, 1) ^ -1.209 *
      (0.993 ^ RIDAGEYR) *
      if_else(RIAGENDR == 2, 1.018, 1) *
      if_else(
        (RIDRETH1 %in% 4),
        1.159,
        1
      )
  )

#UACR
df <- df %>%
  #计算 UACR
  mutate(
    uacr = round((URXUMA / URXUCR) * 100, 2)
  )

#ckd
df <- df %>%
  mutate(
    ckd = if_else(
      coalesce(KIQ020 == 1,      FALSE) |
        coalesce(uacr      > 30,   FALSE) |
        coalesce(egfr_ckdepi < 60, FALSE),
      1,
      0
    )
  )
table(df$ckd, useNA = "ifany")

#糖尿病
df$DIQ010[df$DIQ010==9] <- NA
table(df$DIQ010,useNA = "ifany")

#癌症
df$MCQ220[df$MCQ220==9] <- NA
table(df$MCQ220,useNA = "ifany")

#吸烟
df <- df %>%
  #统一缺失值
  mutate(
    SMQ020 = na_if(SMQ020, 7),
    SMQ020 = na_if(SMQ020, 9),
    SMQ040 = na_if(SMQ040, 7),
    SMQ040 = na_if(SMQ040, 9)
  ) %>%
  #整合分类
  mutate(
    smoke_status = case_when(
      # a) 从不吸烟：一生未抽过 100 支
      SMQ020 == 2                                            ~ "0",
      # b) 当前吸烟：曾经抽过且现在每天/有时抽
      SMQ020 == 1 & SMQ040 %in% c(1, 2)                       ~ "2",
      # c) 以前吸烟：曾经抽过但现在完全不抽
      SMQ020 == 1 & SMQ040 == 3                              ~ "1",
      # d) 其它（包括所有缺失） 
      TRUE                                                   ~ NA_character_
    )
  )
table(df$smoke_status,useNA = "ifany")

#处理样本权重(6个周期)
df <- df %>%
  mutate(WTSAF2YR =WTSAF2YR.x/ 6)

#去除不需要变量
df <- df %>% select(-c("WTSAF2YR.x","ALQ100","ALQ110","ALQ120Q","ALQ120U","ALQ130","ALQ140Q",
                       "ALQ140U","ALQ150","KIQ020","MCQ160B","MCQ160C","MCQ160D",
                       "MCQ160E","MCQ160F","SMQ020","SMQ040","days_per_year","drinks_per_year",
                       "drinks_per_day","kappa","alpha","scr_k"))

# write.csv(df,"1.nhanes_预处理.csv",row.names = F)
# df <- read.csv("1.nhanes_预处理.csv")

#将部分变量转化为因子
factor_list <- c("RIAGENDR","RIDRETH1","DMDEDUC2","DMDMARTL","INDFMPIR",
                 "BMXBMI","PERIO_STATUS",
                 "BPQ020","DIQ010","MCQ220","alcohol_use","ckd","smoke_status",
                 "cvd","cad","chf","stk")

df[factor_list] <- lapply(df[factor_list],as.factor)

# 定义新旧列名映射表
# name_mapping <- c("SEQN","Gender" ,"Age"  , "Race/Ethnicity"  , "Education level" ,   
#                   "Marital status","Poverty-to-income ratio","SDMVSTRA","SDMVPSU",
#                   "Systolic blood pressure","Diastolic blood pressure","BMI",
#                   "Perio_status","PESA_total","PISA","Alcohol use"   , "Hypertension" , "Cancer" ,     
#                   "Gastroenterology" , "Diabetes"  , "CKD" , "Smoking" ,     
#                   "URXUMA" ,"URXUCR" , "LBDRFOSI"  , "LBDFOTSI" ,   
#                   "LBDTRSI" ,"LBDLDLSI" , "LBDTCSI"  , "LBDHDDSI"  ,  
#                   "LBXSAL", "LBDGLUSI"  , "LBDINSI"  ,   
#                   "LBXGH", "sii","cvd","cad","chf","stk","WTMEC6YR"
# )

# 批量重命名
#names(df) <- name_mapping

#缺失率大于20%的变量去除
df1 <- df %>% select(-c("LBXEPP","LBXTIB","LBXFER","LBXTHG","LBXIHG",
                        "LBXSEL","LBXGTC","LBXVIA","LBXVIE","URXUHG",
                        "LBDHDL","LBXCRP","LBXFB","LBXBAP","LBXVIC",
                        "LBDHDD","SEQN"))

saveRDS(df1,"baseline.rds")
#############多重插补
library(mice)
# 对数据框df进行多重插补，生成5个完整数据集
imp_data <- mice(df1,
                 m = 5, 
                 seed = 500,
                 n.imp.core = 8
)

#查看bmi插补效果
imp_data$method
imp_data
plot(imp_data)

stripplot(imp_data)

densityplot(imp_data)


complete_data <- complete(imp_data,1)
#提取插补结果
saveRDS(imp_data,"imp_data.rds")
saveRDS(complete_data,"complete_data.rds")
