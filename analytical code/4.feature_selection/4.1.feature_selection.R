rm(list = ls())#清空环境变量
setwd("D:\\project\\NHANES\\4.feature_selection")
library(dplyr)
library(Boruta)  
library(randomForest)
library(caret)            # 数据划分与预处理 
library(xgboost)          # XGBoost 主包 
library(SHAPforxgboost)   # SHAP 可视化 
library(Matrix)
library(e1071)
##############################数据准备############################
# 提取插补后的数据集列表
df <- readRDS("D:\\project\\NHANES\\2.Cleaning and Preprocessing\\complete_data.rds")
df <- df %>% select(-c("LBDBANO"))
#各结局指标数据提取
df.cvd <- df %>% select(-c("WTSAF2YR","SDMVSTRA","SDMVPSU","PESA_total","PERIO_STATUS","cad","chf","stk","PISA"))
df.chf <- df %>% select(-c("WTSAF2YR","SDMVSTRA","SDMVPSU","PESA_total","PERIO_STATUS","cvd","cad","stk","PISA"))
df.cad <- df %>% select(-c("WTSAF2YR","SDMVSTRA","SDMVPSU","PESA_total","PERIO_STATUS","cvd","chf","stk","PISA"))
df.stk <- df %>% select(-c("WTSAF2YR","SDMVSTRA","SDMVPSU","PESA_total","PERIO_STATUS","cad","chf","cvd","PISA"))
df.all <- df %>% select(-c("WTSAF2YR","SDMVSTRA","SDMVPSU","PESA_total","PERIO_STATUS"))
write.csv(df.cvd,"df_cvd.csv",row.names = F)
write.csv(df.cad,"df_cad.csv",row.names = F)
write.csv(df.chf,"df_chf.csv",row.names = F)
write.csv(df.stk,"df_stk.csv",row.names = F)
write.csv(df.all,"df_stk.csv",row.names = F)
#excel中修改列名
df.cvd <- read.csv("df_cvd.csv",check.names=FALSE)
df.cad <- read.csv("df_cad.csv",check.names=FALSE)
df.chf <- read.csv("df_chf.csv",check.names=FALSE)
df.stk <- read.csv("df_stk.csv",check.names=FALSE)
##############################Boruta##############################
#########cvd#########
Boruta.cvd <- Boruta(cvd ~ ., 
                     data = df.cvd, 
                     ntree = 500)
Boruta.cvd <- TentativeRoughFix(Boruta.cvd)# 处理未决特征
attStats(Boruta.cvd) #给出Boruta算法的结果

pdf("D:\\project\\NHANES\\4.feature_selection\\1.cvd/boruta.pdf",width = 12,height = 8)
par(mar=c(12,5,4,3))
plot(Boruta.cvd,las = 2, cex.axis = 0.8,xlab = NULL) #图形显示特征选择结果
dev.off()

pdf("D:\\project\\NHANES\\4.feature_selection\\1.cvd/boruta_2.pdf",width = 12,height = 8)
plotImpHistory(Boruta.cvd)
dev.off()
#########cad#########
Boruta.cad <- Boruta(cad ~ ., 
                     data = df.cad, 
                     ntree = 500)
Boruta.cad <- TentativeRoughFix(Boruta.cad)# 处理未决特征
attStats(Boruta.cad) #给出Boruta算法的结果
pdf("D:\\project\\NHANES\\4.feature_selection\\2.cad/boruta.pdf",width = 12,height = 10)
par(mar=c(12,5,4,3))
plot(Boruta.cad,las = 2, cex.axis = 0.8,xlab = NULL) #图形显示特征选择结果
dev.off()

pdf("D:\\project\\NHANES\\4.feature_selection\\2.cad/boruta_2.pdf",width = 12,height = 8)
plotImpHistory(Boruta.cad)
dev.off()
#########chf#########
Boruta.chf <- Boruta(chf ~ ., 
                     data = df.chf, 
                     ntree = 500)
Boruta.chf <- TentativeRoughFix(Boruta.chf)# 处理未决特征
attStats(Boruta.chf) #给出Boruta算法的结果

pdf("D:\\project\\NHANES\\4.feature_selection\\3.chf/boruta.pdf",width = 12,height = 8)
par(mar=c(12,5,4,3))
plot(Boruta.chf,las = 2, cex.axis = 0.8,xlab = NULL) #图形显示特征选择结果
dev.off()

pdf("D:\\project\\NHANES\\4.feature_selection\\3.chf/boruta_2.pdf",width = 12,height = 8)
plotImpHistory(Boruta.chf)
dev.off()
#########stk#########
Boruta.stk <- Boruta(stk ~ ., 
                     data = df.stk, 
                     ntree = 500)
Boruta.stk <- TentativeRoughFix(Boruta.stk)# 处理未决特征
attStats(Boruta.stk) #给出Boruta算法的结果
pdf("D:\\project\\NHANES\\4.feature_selection\\4.stk/boruta.pdf",width = 12,height = 8)
par(mar=c(12,5,4,3))
plot(Boruta.stk,las = 2, cex.axis = 0.8,xlab = NULL) #图形显示特征选择结果
dev.off()

pdf("D:\\project\\NHANES\\4.feature_selection\\4.stk/boruta_2.pdf",width = 12,height = 8)
plotImpHistory(Boruta.stk)
dev.off()

##############################XGBoost#############################
#########cvd##########
# — 1. 数据划分与编码 —
set.seed(123)
# 分层抽样：70% 训练 / 30% 测试
idx   <- createDataPartition(y = df.cvd$cvd, p = 0.7, list = FALSE)
train <- df.cvd[idx, ]
test  <- df.cvd[-idx, ]

# 将因子型 0/1 标签转换为数值型
train$cvd <- as.numeric(as.factor(train$cvd)) - 1  
test$cvd  <- as.numeric(as.factor(test$cvd))  - 1
stopifnot(min(train$cvd) >= 0, max(train$cvd) <= 1)

# 自变量哑变量化及稀疏矩阵转换
X_train_mat <- model.matrix(~ . + 0, data = train[, setdiff(names(train), "cvd")])
X_test_mat  <- model.matrix(~ . + 0, data = test[,  setdiff(names(test),  "cvd")])
X_train_sp  <- as(Matrix(X_train_mat), "dgCMatrix")
X_test_sp   <- as(Matrix(X_test_mat),  "dgCMatrix")
y_train     <- factor(ifelse(train$cvd == 1, "Yes", "No"), levels = c("Yes","No"))
y_test      <- factor(ifelse(test$cvd  == 1, "Yes", "No"), levels = c("Yes","No"))

# — 2. 定义交叉验证与评估指标 —
ctrl <- trainControl(
  method           = "cv",             # 交叉验证
  number           = 5,                # 5 折
  classProbs       = TRUE,             # 计算类别概率
  summaryFunction  = twoClassSummary,  # 使用 ROC 评价二分类
  allowParallel    = TRUE              # 并行加速
)                                    

# — 3. 构建调参网格 —
xgb_grid <- expand.grid(
  nrounds          = c(100, 200, 300),       # 迭代次数
  max_depth        = c(4, 6, 8),             # 树的最大深度
  eta              = c(0.01, 0.1),           # 学习率
  gamma            = c(0, 1),                # 最小分裂损失
  colsample_bytree = c(0.6, 0.8),            # 列抽样比例
  min_child_weight = c(1, 5),                # 子节点最小权重和
  subsample        = c(0.6, 0.8)             # 行抽样比例
)                                       

# — 4. 调用 caret::train 执行网格搜索 —
set.seed(123)
caret_model <- train(
  x           = X_train_sp,
  y           = y_train,
  method      = "xgbTree",    # caret 封装的 XGBoost 接口
  metric      = "ROC",        # 以 ROC 最大化为目标
  trControl   = ctrl,
  tuneGrid    = xgb_grid,
  verbose     = FALSE
)                         

# — 5. 输出与可视化 —
# 最优超参数组合
print(caret_model$bestTune)   

# 查看所有尝试过的参数与对应 ROC
print(head(caret_model$results))

# 可视化性能随参数变化的趋势
plot(caret_model)      

# — 6. 在测试集上评估最终模型 —
pred_probs <- predict(caret_model, X_test_sp, type = "prob")[, "Yes"]
roc_obj    <- pROC::roc(response = y_test, predictor = pred_probs)
print(pROC::auc(roc_obj))



# 7. 特征重要性排序（基于 xgb.importance）
# caret::train() 会在 caret_model$finalModel 中保留原生 xgboost 模型对象
xgb_native_model <- caret_model$finalModel

# 提取原生 xgboost 的特征重要性（Gain/Cover/Frequency）
importance_matrix <- xgb.importance(
  feature_names = colnames(X_train_mat),
  model         = xgb_native_model
)

# 按 Gain 排序并打印前 20
head(importance_matrix[order(-importance_matrix$Gain), ], 20)

# 可视化
pdf("D:\\project\\NHANES\\4.feature_selection\\1.cvd/xgboost_1.pdf",width = 12,height = 8)
xgb.plot.importance(importance_matrix = importance_matrix, top_n = 20)
dev.off()
# 8. Caret 的整体变量重要性（基于模型性能的增益）
# varImp 会根据 caret 内部对各参数组合的评估，给出每个特征对 ROC 的相对重要性
caret_imp <- varImp(caret_model, scale = TRUE)
print(caret_imp)

# 可视化（默认绘制前 20）
pdf("D:\\project\\NHANES\\4.feature_selection\\1.cvd/xgboost_2.pdf",width = 12,height = 8)
plot(caret_imp, top = 20, main = "Caret 模型变量重要性（前 20）")
dev.off()
# 9. SHAP 值排序与 Summary 图
# ——————————————————————————————
# 需要 SHAPforxgboost 包
if (!requireNamespace("SHAPforxgboost", quietly = TRUE)) {
  install.packages("SHAPforxgboost")
}
library(SHAPforxgboost)

# 9.1 计算 SHAP 值
# 注意：这里传入的 X_train 要是原始的数值矩阵（非稀疏）以便于 SHAPforxgboost 处理
shap_values <- shap.values(
  xgb_model = xgb_native_model,
  X_train   = X_train_mat
)

# 9.2 全局 SHAP 排序（Mean(|SHAP|)）
shap_importance <- shap_values$mean_shap_score
# 构造成数据框并排序
shap_df <- data.frame(
  Feature = names(shap_importance),
  MeanAbsSHAP = shap_importance
)
shap_df <- shap_df[order(-shap_df$MeanAbsSHAP), ]
head(shap_df, 20)

# 9.3 Summary 图
shap_long <- shap.prep(
  shap_contrib = shap_values$shap_score, 
  X_train      = X_train_mat
)
pdf("D:\\project\\NHANES\\4.feature_selection\\1.cvd/xgboost_3.pdf",width = 12,height = 8)
shap.plot.summary(shap_long)
dev.off()

#########cad#######
# — 1. 数据划分与编码 —
set.seed(123)
# 分层抽样：70% 训练 / 30% 测试
idx   <- createDataPartition(y = df.cad$cad, p = 0.7, list = FALSE)  # :contentReference[oaicite:6]{index=6}
train <- df.cad[idx, ]
test  <- df.cad[-idx, ]

# 将因子型 0/1 标签转换为数值型
train$cad <- as.numeric(as.factor(train$cad)) - 1  
test$cad  <- as.numeric(as.factor(test$cad))  - 1
stopifnot(min(train$cad) >= 0, max(train$cad) <= 1)

# 自变量哑变量化及稀疏矩阵转换
X_train_mat <- model.matrix(~ . + 0, data = train[, setdiff(names(train), "cad")])
X_test_mat  <- model.matrix(~ . + 0, data = test[,  setdiff(names(test),  "cad")])
X_train_sp  <- as(Matrix(X_train_mat), "dgCMatrix")
X_test_sp   <- as(Matrix(X_test_mat),  "dgCMatrix")
y_train     <- factor(ifelse(train$cad == 1, "Yes", "No"), levels = c("Yes","No"))
y_test      <- factor(ifelse(test$cad  == 1, "Yes", "No"), levels = c("Yes","No"))

# — 2. 定义交叉验证与评估指标 —
ctrl <- trainControl(
  method           = "cv",             # 交叉验证
  number           = 5,                # 5 折
  classProbs       = TRUE,             # 计算类别概率
  summaryFunction  = twoClassSummary,  # 使用 ROC 评价二分类
  allowParallel    = TRUE              # 并行加速
)                                    

# — 3. 构建调参网格 —
xgb_grid <- expand.grid(
  nrounds          = c(100, 200, 300),       # 迭代次数
  max_depth        = c(4, 6, 8),             # 树的最大深度
  eta              = c(0.01, 0.1),           # 学习率
  gamma            = c(0, 1),                # 最小分裂损失
  colsample_bytree = c(0.6, 0.8),            # 列抽样比例
  min_child_weight = c(1, 5),                # 子节点最小权重和
  subsample        = c(0.6, 0.8)             # 行抽样比例
)                                       

# — 4. 调用 caret::train 执行网格搜索 —
set.seed(123)
caret_model <- train(
  x           = X_train_sp,
  y           = y_train,
  method      = "xgbTree",    # caret 封装的 XGBoost 接口
  metric      = "ROC",        # 以 ROC 最大化为目标
  trControl   = ctrl,
  tuneGrid    = xgb_grid,
  verbose     = FALSE
)                         

# — 5. 输出与可视化 —
# 最优超参数组合
print(caret_model$bestTune)     

# 查看所有尝试过的参数与对应 ROC
print(head(caret_model$results))

# 可视化性能随参数变化的趋势
plot(caret_model)           

# — 6. 在测试集上评估最终模型 —
pred_probs <- predict(caret_model, X_test_sp, type = "prob")[, "Yes"]
roc_obj    <- pROC::roc(response = y_test, predictor = pred_probs)
print(pROC::auc(roc_obj))



# 7. 特征重要性排序（基于 xgb.importance）
# caret::train() 会在 caret_model$finalModel 中保留原生 xgboost 模型对象
xgb_native_model <- caret_model$finalModel

# 提取原生 xgboost 的特征重要性（Gain/Cover/Frequency）
importance_matrix <- xgb.importance(
  feature_names = colnames(X_train_mat),
  model         = xgb_native_model
)

# 按 Gain 排序并打印前 20
head(importance_matrix[order(-importance_matrix$Gain), ], 20)

# 可视化
pdf("D:\\project\\NHANES\\4.feature_selection\\2.cad/xgboost_1.pdf",width = 12,height = 8)
xgb.plot.importance(importance_matrix = importance_matrix, top_n = 20)
dev.off()
# 8. Caret 的整体变量重要性（基于模型性能的增益）
# ——————————————————————————————
# varImp 会根据 caret 内部对各参数组合的评估，给出每个特征对 ROC 的相对重要性
caret_imp <- varImp(caret_model, scale = TRUE)
print(caret_imp)

# 可视化（默认绘制前 20）
pdf("D:\\project\\NHANES\\4.feature_selection\\2.cad/xgboost_2.pdf",width = 12,height = 8)
plot(caret_imp, top = 20, main = "Caret 模型变量重要性（前 20）")
dev.off()
# 9. SHAP 值排序与 Summary 图
# ——————————————————————————————
# 需要 SHAPforxgboost 包
if (!requireNamespace("SHAPforxgboost", quietly = TRUE)) {
  install.packages("SHAPforxgboost")
}
library(SHAPforxgboost)

# 9.1 计算 SHAP 值
# 注意：这里传入的 X_train 要是原始的数值矩阵（非稀疏）以便于 SHAPforxgboost 处理
shap_values <- shap.values(
  xgb_model = xgb_native_model,
  X_train   = X_train_mat
)

# 9.2 全局 SHAP 排序（Mean(|SHAP|)）
shap_importance <- shap_values$mean_shap_score
# 构造成数据框并排序
shap_df <- data.frame(
  Feature = names(shap_importance),
  MeanAbsSHAP = shap_importance
)
shap_df <- shap_df[order(-shap_df$MeanAbsSHAP), ]
head(shap_df, 20)

# 9.3 Summary 图
shap_long <- shap.prep(
  shap_contrib = shap_values$shap_score, 
  X_train      = X_train_mat
)
pdf("D:\\project\\NHANES\\4.feature_selection\\2.cad/xgboost_3.pdf",width = 12,height = 8)
shap.plot.summary(shap_long)
dev.off()
#########chf#########
# — 1. 数据划分与编码 —
set.seed(123)
# 分层抽样：70% 训练 / 30% 测试
idx   <- createDataPartition(y = df.chf$chf, p = 0.7, list = FALSE)  # :contentReference[oaicite:6]{index=6}
train <- df.chf[idx, ]
test  <- df.chf[-idx, ]

# 将因子型 0/1 标签转换为数值型
train$chf <- as.numeric(as.factor(train$chf)) - 1  
test$chf  <- as.numeric(as.factor(test$chf))  - 1
stopifnot(min(train$chf) >= 0, max(train$chf) <= 1)

# 自变量哑变量化及稀疏矩阵转换
X_train_mat <- model.matrix(~ . + 0, data = train[, setdiff(names(train), "chf")])
X_test_mat  <- model.matrix(~ . + 0, data = test[,  setdiff(names(test),  "chf")])
X_train_sp  <- as(Matrix(X_train_mat), "dgCMatrix")
X_test_sp   <- as(Matrix(X_test_mat),  "dgCMatrix")
y_train     <- factor(ifelse(train$chf == 1, "Yes", "No"), levels = c("Yes","No"))
y_test      <- factor(ifelse(test$chf  == 1, "Yes", "No"), levels = c("Yes","No"))

# — 2. 定义交叉验证与评估指标 —
ctrl <- trainControl(
  method           = "cv",             # 交叉验证
  number           = 5,                # 5 折
  classProbs       = TRUE,             # 计算类别概率
  summaryFunction  = twoClassSummary,  # 使用 ROC 评价二分类
  allowParallel    = TRUE              # 并行加速
)                                    

# — 3. 构建调参网格 —
xgb_grid <- expand.grid(
  nrounds          = c(100, 200, 300),       # 迭代次数
  max_depth        = c(4, 6, 8),             # 树的最大深度
  eta              = c(0.01, 0.1),           # 学习率
  gamma            = c(0, 1),                # 最小分裂损失
  colsample_bytree = c(0.6, 0.8),            # 列抽样比例
  min_child_weight = c(1, 5),                # 子节点最小权重和
  subsample        = c(0.6, 0.8)             # 行抽样比例
)                                       

# — 4. 调用 caret::train 执行网格搜索 —
set.seed(123)
caret_model <- train(
  x           = X_train_sp,
  y           = y_train,
  method      = "xgbTree",    # caret 封装的 XGBoost 接口
  metric      = "ROC",        # 以 ROC 最大化为目标
  trControl   = ctrl,
  tuneGrid    = xgb_grid,
  verbose     = FALSE
)                         

# — 5. 输出与可视化 —
# 最优超参数组合
print(caret_model$bestTune)     

# 查看所有尝试过的参数与对应 ROC
print(head(caret_model$results))

# 可视化性能随参数变化的趋势
plot(caret_model)           

# — 6. 在测试集上评估最终模型 —
pred_probs <- predict(caret_model, X_test_sp, type = "prob")[, "Yes"]
roc_obj    <- pROC::roc(response = y_test, predictor = pred_probs)
print(pROC::auc(roc_obj))



# 7. 特征重要性排序（基于 xgb.importance）
# caret::train() 会在 caret_model$finalModel 中保留原生 xgboost 模型对象
xgb_native_model <- caret_model$finalModel

# 提取原生 xgboost 的特征重要性（Gain/Cover/Frequency）
importance_matrix <- xgb.importance(
  feature_names = colnames(X_train_mat),
  model         = xgb_native_model
)

# 按 Gain 排序并打印前 20
head(importance_matrix[order(-importance_matrix$Gain), ], 20)

# 可视化
pdf("D:\\project\\NHANES\\4.feature_selection\\3.chf/xgboost_1.pdf",width = 12,height = 8)
xgb.plot.importance(importance_matrix = importance_matrix, top_n = 20)
dev.off()
# 8. Caret 的整体变量重要性（基于模型性能的增益）
# ——————————————————————————————
# varImp 会根据 caret 内部对各参数组合的评估，给出每个特征对 ROC 的相对重要性
caret_imp <- varImp(caret_model, scale = TRUE)
print(caret_imp)

# 可视化（默认绘制前 20）
pdf("D:\\project\\NHANES\\4.feature_selection\\3.chf/xgboost_2.pdf",width = 12,height = 8)
plot(caret_imp, top = 20, main = "Caret 模型变量重要性（前 20）")
dev.off()
# 9. SHAP 值排序与 Summary 图
# ——————————————————————————————
# 需要 SHAPforxgboost 包
if (!requireNamespace("SHAPforxgboost", quietly = TRUE)) {
  install.packages("SHAPforxgboost")
}
library(SHAPforxgboost)

# 9.1 计算 SHAP 值
# 注意：这里传入的 X_train 要是原始的数值矩阵（非稀疏）以便于 SHAPforxgboost 处理
shap_values <- shap.values(
  xgb_model = xgb_native_model,
  X_train   = X_train_mat
)

# 9.2 全局 SHAP 排序（Mean(|SHAP|)）
shap_importance <- shap_values$mean_shap_score
# 构造成数据框并排序
shap_df <- data.frame(
  Feature = names(shap_importance),
  MeanAbsSHAP = shap_importance
)
shap_df <- shap_df[order(-shap_df$MeanAbsSHAP), ]
head(shap_df, 20)

# 9.3 Summary 图
shap_long <- shap.prep(
  shap_contrib = shap_values$shap_score, 
  X_train      = X_train_mat
)
pdf("D:\\project\\NHANES\\4.feature_selection\\3.chf/xgboost_3.pdf",width = 12,height = 8)
shap.plot.summary(shap_long)
dev.off()
#########stk########
# — 1. 数据划分与编码 —
set.seed(123)
# 分层抽样：70% 训练 / 30% 测试
idx   <- createDataPartition(y = df.stk$stk, p = 0.7, list = FALSE)  # :contentReference[oaicite:6]{index=6}
train <- df.stk[idx, ]
test  <- df.stk[-idx, ]

# 将因子型 0/1 标签转换为数值型
train$stk <- as.numeric(as.factor(train$stk)) - 1  
test$stk  <- as.numeric(as.factor(test$stk))  - 1
stopifnot(min(train$stk) >= 0, max(train$stk) <= 1)

# 自变量哑变量化及稀疏矩阵转换
X_train_mat <- model.matrix(~ . + 0, data = train[, setdiff(names(train), "stk")])
X_test_mat  <- model.matrix(~ . + 0, data = test[,  setdiff(names(test),  "stk")])
X_train_sp  <- as(Matrix(X_train_mat), "dgCMatrix")
X_test_sp   <- as(Matrix(X_test_mat),  "dgCMatrix")
y_train     <- factor(ifelse(train$stk == 1, "Yes", "No"), levels = c("Yes","No"))
y_test      <- factor(ifelse(test$stk  == 1, "Yes", "No"), levels = c("Yes","No"))

# — 2. 定义交叉验证与评估指标 —
ctrl <- trainControl(
  method           = "cv",             # 交叉验证
  number           = 5,                # 5 折
  classProbs       = TRUE,             # 计算类别概率
  summaryFunction  = twoClassSummary,  # 使用 ROC 评价二分类
  allowParallel    = TRUE              # 并行加速
)                                    

# — 3. 构建调参网格 —
xgb_grid <- expand.grid(
  nrounds          = c(100, 200, 300),       # 迭代次数
  max_depth        = c(4, 6, 8),             # 树的最大深度
  eta              = c(0.01, 0.1),           # 学习率
  gamma            = c(0, 1),                # 最小分裂损失
  colsample_bytree = c(0.6, 0.8),            # 列抽样比例
  min_child_weight = c(1, 5),                # 子节点最小权重和
  subsample        = c(0.6, 0.8)             # 行抽样比例
)                                       

# — 4. 调用 caret::train 执行网格搜索 —
set.seed(123)
caret_model <- train(
  x           = X_train_sp,
  y           = y_train,
  method      = "xgbTree",    # caret 封装的 XGBoost 接口
  metric      = "ROC",        # 以 ROC 最大化为目标
  trControl   = ctrl,
  tuneGrid    = xgb_grid,
  verbose     = FALSE
)                         

# — 5. 输出与可视化 —
# 最优超参数组合
print(caret_model$bestTune)     

# 查看所有尝试过的参数与对应 ROC
print(head(caret_model$results))

# 可视化性能随参数变化的趋势
plot(caret_model)           

# — 6. 在测试集上评估最终模型 —
pred_probs <- predict(caret_model, X_test_sp, type = "prob")[, "Yes"]
roc_obj    <- pROC::roc(response = y_test, predictor = pred_probs)
print(pROC::auc(roc_obj))



# 7. 特征重要性排序（基于 xgb.importance）
# caret::train() 会在 caret_model$finalModel 中保留原生 xgboost 模型对象
xgb_native_model <- caret_model$finalModel

# 提取原生 xgboost 的特征重要性（Gain/Cover/Frequency）
importance_matrix <- xgb.importance(
  feature_names = colnames(X_train_mat),
  model         = xgb_native_model
)

# 按 Gain 排序并打印前 20
head(importance_matrix[order(-importance_matrix$Gain), ], 20)

# 可视化
pdf("D:\\project\\NHANES\\4.feature_selection\\4.stk/xgboost_1.pdf",width = 12,height = 8)
xgb.plot.importance(importance_matrix = importance_matrix, top_n = 20)
dev.off()
# 8. Caret 的整体变量重要性（基于模型性能的增益）
# ——————————————————————————————
# varImp 会根据 caret 内部对各参数组合的评估，给出每个特征对 ROC 的相对重要性
caret_imp <- varImp(caret_model, scale = TRUE)
print(caret_imp)

# 可视化（默认绘制前 20）
pdf("D:\\project\\NHANES\\4.feature_selection\\4.stk/xgboost_2.pdf",width = 12,height = 8)
plot(caret_imp, top = 20, main = "Caret 模型变量重要性（前 20）")
dev.off()
# 9. SHAP 值排序与 Summary 图
# ——————————————————————————————
# 需要 SHAPforxgboost 包
if (!requireNamespace("SHAPforxgboost", quietly = TRUE)) {
  install.packages("SHAPforxgboost")
}
library(SHAPforxgboost)

# 9.1 计算 SHAP 值
# 注意：这里传入的 X_train 要是原始的数值矩阵（非稀疏）以便于 SHAPforxgboost 处理
shap_values <- shap.values(
  xgb_model = xgb_native_model,
  X_train   = X_train_mat
)

# 9.2 全局 SHAP 排序（Mean(|SHAP|)）
shap_importance <- shap_values$mean_shap_score
# 构造成数据框并排序
shap_df <- data.frame(
  Feature = names(shap_importance),
  MeanAbsSHAP = shap_importance
)
shap_df <- shap_df[order(-shap_df$MeanAbsSHAP), ]
head(shap_df, 20)

# 9.3 Summary 图
shap_long <- shap.prep(
  shap_contrib = shap_values$shap_score, 
  X_train      = X_train_mat
)
pdf("D:\\project\\NHANES\\4.feature_selection\\4.stk/xgboost_3.pdf",width = 12,height = 8)
shap.plot.summary(shap_long)
dev.off()



