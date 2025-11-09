setwd("D:/project/NHANES/6.RCS")
library(survey)
library(mice)
library(ggrcs)
library(rcssci)
library(foreign)
library(rms)

rm(list = ls())#清空环境变量
# 提取插补后的数据集列表
df <- readRDS("D:\\project\\NHANES\\2.Cleaning and Preprocessing\\complete_data.rds")
df <- df %>% select(-c("LBDBANO"))
df$PISA_log <- log(df$PISA+1)
#####################RCS####################################
dd <- datadist(df)
options(datadist = "dd")
#拟合逻辑回归
#cvd
cov <- c("BPQ020","BPXSAR","ckd","egfr_ckdepi"
         ,"LBXB12","LBXBPB","LBDLDL","LBXGLU"
         ,"LBXIN","LBXPLTSI","LBXRBF","LBXSCR","LBXTC"
         ,"MCQ220","RIDAGEYR","uacr","URXUMA")
rcssci_logistic(data=df, y = "cvd",x = "PISA_log",covs = cov,
                prob=0.1,
                xlab="PISA",
                ylab="Odds ratio (95% CI)",
                filepath='1.cvd')

#cad
cov <- c("BPQ020","BPXSAR","ckd","DIQ010","egfr_ckdepi"
         ,"INDFMPIR","LBDLDL","LBXBPB","LBXGH","LBXGLU"
         ,"LBXIN","LBXPLTSI","LBXSCR","LBXTC","RIAGENDR","RIDAGEYR"
         ,"uacr","URXUCR")
rcssci_logistic(data=df, y = "cad",x = "PISA_log",covs = cov,
                prob=0.1,filepath='2.cad')


#chf
cov <- c("BPQ020","BPXSAR","ckd","DIQ010","egfr_ckdepi"
         ,"INDFMPIR","LBDNENO","LBXBPB","LBXGH","LBXIN","LBXPLTSI"
         ,"LBXRBCSI","LBXSCR","LBXSUA","LBXTC","LBXTR","RIDAGEYR"
         ,"uacr","URXUCR","URXUMA")
rcssci_logistic(data=df, y = "chf",x = "PISA_log",covs = cov,
                prob=0.1,filepath='3.chf')

#stk
cov <- c("BPQ020","BPXDAR","ckd","egfr_ckdepi","LBXFOL"
         ,"LBXGH","LBXGLU","LBXHGB","LBXIN","LBXRBCSI","LBXRBF"
         ,"LBXSCR","LBXSGB","LBXSTP","LBXTC","LBXTR","MCQ220"
         ,"RIAGENDR","RIDAGEYR","uacr","URXUCR","URXUMA")
rcssci_logistic(data=df, y = "stk",x = "PISA_log",covs = cov,
                prob=0.1,filepath='4.stk')
