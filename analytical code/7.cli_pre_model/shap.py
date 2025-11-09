import joblib
import numpy as np
import pandas as pd
import optuna
import pickle
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from boruta import BorutaPy
import matplotlib.pyplot as plt
import warnings

#%% 全局参数
N_SPLITS = 10           # 10折交叉验证
N_TRIALS = 50          # Optuna 实验次数
TOP_K = 30             # 选取前30特征
RANDOM_STATE = 42

#%% 读取并标准化数据
df = pd.read_csv('df_all.csv')
df = df.drop(columns=['cad','chf','stk'])
categorical_feats = ['Gender','Race','Education','Marital status','PIR',
                     'BMI','Hypertension','Diabetes','Cancer','Alcohol use','CKD','Smoking','cvd']
continuous_feats = df.columns.drop(categorical_feats)

# 标准化
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df[continuous_feats] = scaler.fit_transform(df[continuous_feats])

X = df.drop(columns=['cvd'])
y = df['cvd']

#%% 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

#%% Boruta 标注重要性并取前 TOP_K 特征
rf_base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
boruta = BorutaPy(estimator=rf_base, n_estimators='auto', random_state=RANDOM_STATE, max_iter=50)
boruta.fit(X_train.values, y_train.values)
ranks = boruta.ranking_
feat_order = X_train.columns[np.argsort(ranks)][:TOP_K].tolist()

#%%读取训练好的xgboost模型
import joblib
model = joblib.load(filename="D:/课题/NHANES/7.机器学习预测模型/0.ori/auc/model_XGBoost.pkl")
#%% ===== 用原始（未标准化）数值来显示 SHAP 图 =====
import os
import shap
OUT_DIR = "0.ori"
os.makedirs(OUT_DIR, exist_ok=True)

xgb_model = model  # 你已用 joblib 载入的模型

# feat_order 保持之前从 Boruta 得到的顺序（列名）
feat_order = list(feat_order)

# Xte 是变换/标准化后的测试集（用于 SHAP 值计算）
Xte = X_test[feat_order].reset_index(drop=True)   # 标准化后的输入
yte = np.asarray(y_test).reshape(-1)

# ===== 构建用于显示的原始（未标准化）值的 DataFrame =====
cont_all = [c for c in continuous_feats if c in X_test.columns]  

# 1) 对测试集上全部连续列做 inverse_transform
X_test_cont_scaled = X_test[cont_all].copy()  # 这些是标准化后的值
X_test_cont_orig_vals = scaler.inverse_transform(X_test_cont_scaled.values)
# 构造 DataFrame，列名与 cont_all 保持一致，索引与 X_test 对齐
X_test_cont_orig = pd.DataFrame(X_test_cont_orig_vals, columns=cont_all, index=X_test.index)

# 2) 对于 feat_order 中的每一列，从 X_test_cont_orig或 X_test中取原始值
display_cols = []
for col in feat_order:
    if col in cont_all:
        display_cols.append(X_test_cont_orig[col])
    else:
        display_cols.append(X_test[col])

# 合并并重设索引，得到用于显示的原始值 DataFrame
Xte_raw_display = pd.concat(display_cols, axis=1)
Xte_raw_display.columns = feat_order
Xte_raw_display = Xte_raw_display.reset_index(drop=True)

# 3) 格式化为字符串用于在 SHAP 图上显示（保留 1 位小数）
def fmt_one(v):
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    try:
        fv = float(v)
        return f"{fv:.1f}"
    except Exception:
        return str(v)

Xte_display = Xte_raw_display.applymap(fmt_one)

# --- 计算 SHAP 值（基于标准化后的 Xte） ---
explainer = shap.TreeExplainer(xgb_model)
shap_vals_raw = explainer.shap_values(Xte)

if isinstance(shap_vals_raw, (list, tuple)):
    shap_vals = np.asarray(shap_vals_raw[1]) if len(shap_vals_raw) >= 2 else np.asarray(shap_vals_raw[0])
else:
    shap_vals = np.asarray(shap_vals_raw)

# 预测概率
try:
    probs = xgb_model.predict_proba(Xte)[:, 1]
except Exception:
    try:
        sc = xgb_model.decision_function(Xte)
        probs = (sc - sc.min()) / (sc.max() - sc.min())
    except Exception:
        probs = np.zeros(len(Xte))

# 选 3 个代表样本（高 / 中 / 低）
idx_high = 443
idx_low = 1681
idx_med = 629
sample_indices = [idx_high, idx_med, idx_low]
print("Selected sample indices (high, med, low):", sample_indices)

# base value（expected value）
base_val_raw = explainer.expected_value
if isinstance(base_val_raw, (list, tuple, np.ndarray)):
    try:
        base_value = float(base_val_raw[1])
    except Exception:
        base_value = float(base_val_raw[0])
else:
    base_value = float(base_val_raw)

# ===== 绘图（waterfall / force）: 使用 Xte_display（原始数值）作为 data/display =====
import matplotlib
matplotlib.rcParams['axes.titlepad'] = 15

for idx in sample_indices:
    vals = shap_vals[idx]                    # SHAP 数值（仍基于标准化数据）
    feat_vals_display = Xte_display.iloc[idx]  # 原始数值（格式化后的字符串），用于显示在图上

    try:
        if hasattr(shap, "Explanation"):
            exp = shap.Explanation(values=vals,
                                   base_values=base_value,
                                   data=feat_vals_display.values.reshape(1, -1),
                                   feature_names=feat_order)
            plt.figure(figsize=(10, 4.4))
            shap.plots.waterfall(exp[0], show=False)

            outp = os.path.join(OUT_DIR, f"shap_waterfall_sample_{idx}.pdf")
            plt.tight_layout()
            plt.savefig(outp, dpi=300)
            plt.close()
            print("Saved waterfall (static) to:", outp)
            continue
    except Exception as e:
        print("waterfall new-API failed for idx", idx, ":", e)

    try:
        plt.figure(figsize=(10, 4.4))
        shap.force_plot(base_value, vals, feat_vals_display, matplotlib=True, show=False, figsize=(20,5))

        outp = os.path.join(OUT_DIR, f"shap_force_sample_{idx}.pdf")
        plt.tight_layout()
        plt.savefig(outp, dpi=300)
        plt.close()
        print("Saved force (static fallback) to:", outp)
    except Exception as e2:
        print("Static waterfall/force failed for idx", idx, "error:", e2)

#%%最高预测概率样本
# 取出模型保存时的特征顺序
feat_model = model.get_booster().feature_names

# 按照模型的顺序重排 Xte
Xte_aligned = Xte[feat_model]

# 获取所有样本的 f(x)（logit 值）
fx_all = xgb_model.predict(Xte_aligned, output_margin=True)

# 找到绝对值最大的样本 index
idx_max_abs = int(np.argmax(np.abs(fx_all)))

print("绝对值最大的 f(x):", fx_all[idx_max_abs])
print("对应的样本 idx:", idx_max_abs)

# 对应预测概率：
prob_max_abs = 1 / (1 + np.exp(-fx_all[idx_max_abs]))
print("对应的预测概率:", prob_max_abs)

#%%# 特定变量最高shap样本
target_var = "PISA"

# 找到它在 shap_vals 中的列索引
var_idx = feat_order.index(target_var)

# 取该列所有样本的 shap 值
shap_col = shap_vals[:, var_idx]

# 找到绝对值最大的样本 idx
idx_max_shap = int(np.argmax(np.abs(shap_col)))

print(f"变量 {target_var} 的 SHAP 值绝对值最大的是样本 {idx_max_shap}")
print("该样本的 shap 值:", shap_col[idx_max_shap])
print("该样本的原始值:", Xte_raw_display.loc[idx_max_shap, target_var])
