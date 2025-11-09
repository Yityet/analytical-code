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

#%% 模型文件路径
import pickle
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
model_names = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost"]
model_paths = [f"0.ori/colibration/model_{name}.pkl" for name in model_names]

#%% 读取模型
models = {}
for name, path in zip(model_names, model_paths):
    with open(path, "rb") as f:
        models[name] = joblib.load(f)

#%%feat_order 保持之前从 Boruta 得到的顺序
feat_order = list(models['XGBoost'].feature_names_in_)
Xte = X_test[feat_order].reset_index(drop=True)
yte = np.asarray(y_test).reshape(-1)

#%% 绘制校准曲线
plt.figure(figsize=(8, 6))

for name, model in models.items():
    if hasattr(model, "predict_proba"):
        prob_pos = model.predict_proba(Xte[feat_order])[:, 1]
    else:
        # 对没有 predict_proba 的模型使用 decision_function 并归一化
        scores = model.decision_function(Xte[feat_order])
        prob_pos = (scores - scores.min()) / (scores.max() - scores.min())

    # 计算校准曲线
    frac_pos, mean_pred = calibration_curve(yte, prob_pos, n_bins=10)

    # 绘制
    plt.plot(mean_pred, frac_pos, marker='o', label=f"{name}")

    # 打印 Brier 分数
    brier = brier_score_loss(yte, prob_pos)
    print(f"{name} Brier Score: {brier:.4f}")

# 参考线 
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.title("Calibration Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#%%校准模型
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

calibrated_models = {}
for name, model in models.items():
    calibrated = CalibratedClassifierCV(estimator=model, method="sigmoid", cv=10)
    calibrated.fit(X_train, y_train)
    calibrated_models[name] = calibrated

# =============================
#
#%%4. 绘制校准曲线
# =============================
plt.figure(figsize=(8, 6))

for name, model in calibrated_models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o', label=f"{name}")

# 参考线
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

plt.title("Calibration Curves")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('0.ori/colibration/colibration.pdf', dpi=300)
plt.show()