#%%导入包
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from boruta import BorutaPy
from sklearn.base import clone
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
#%% 1. 数据准备
data = pd.read_csv("df_cvd.csv")        # 特征列与目标列 'target'
X = data.drop("cvd", axis=1)
y = data["cvd"]

#%% 2. 定义交叉验证和超参数空间 (更大范围)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {
    'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
    'n_estimators': [100, 300, 500, 800, 1000],
    'max_depth': [2, 4, 6, 8, 10],
    'min_child_weight': [1, 3, 5, 7],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'gamma': [0, 0.1, 0.2, 0.5],
    'reg_alpha': [0, 0.1, 0.5, 1],
    'reg_lambda': [1, 5, 10]
}

#%% 3. 网格搜索 + 5 折交叉验证
xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv,
    return_train_score=True,
    n_jobs=-4,
    verbose=1
)
grid_search.fit(X, y)

print("Best params:", grid_search.best_params_)
print("Best CV AUC:", grid_search.best_score_)

# 将 cv_results_ 转成 DataFrame
results = pd.DataFrame(grid_search.cv_results_)

#%% 4. 可视化超参数调优结果 

# 4.1 不同 learning_rate 下，n_estimators vs 平均 CV AUC
plt.figure(figsize=(8, 6))
for lr in param_grid['learning_rate']:
    subset = results[results['param_learning_rate'] == lr]
    plt.plot(subset['param_n_estimators'], subset['mean_test_score'], marker='o', label=f'lr={lr}')
plt.xlabel('n_estimators')
plt.ylabel('Mean CV AUC')
plt.title('CV AUC vs n_estimators for different learning rates')
plt.legend()
plt.tight_layout()
plt.show()

# 4.2 热力图：learning_rate vs max_depth (固定 n_estimators, subsample)
best_ne = grid_search.best_params_['n_estimators']
best_ss = grid_search.best_params_['subsample']
heat_data = results[
    (results['param_n_estimators'] == best_ne) &
    (results['param_subsample'] == best_ss)
].pivot(index='param_max_depth', columns='param_learning_rate', values='mean_test_score')
plt.figure(figsize=(6, 5))
plt.imshow(heat_data, aspect='auto', origin='lower')
plt.colorbar(label='Mean CV AUC')
plt.xticks(range(len(heat_data.columns)), heat_data.columns)
plt.yticks(range(len(heat_data.index)), heat_data.index)
plt.xlabel('learning_rate')
plt.ylabel('max_depth')
plt.title(f'Heatmap of CV AUC @ n_estimators={best_ne}, subsample={best_ss}')
plt.tight_layout()
plt.show()

# 4.3 箱线图：不同 subsample 下 CV AUC 分布 (固定其他参数)
best_lr = grid_search.best_params_['learning_rate']
best_md = grid_search.best_params_['max_depth']
box_data = []
labels = []
for ss in param_grid['subsample']:
    vals = results[
        (results['param_learning_rate'] == best_lr) &
        (results['param_max_depth'] == best_md) &
        (results['param_subsample'] == ss) &
        (results['param_n_estimators'] == best_ne)
    ]
    fold_scores = [vals[f'split{i}_test_score'].values[0] for i in range(cv.n_splits)]
    box_data.append(fold_scores)
    labels.append(f'subsample={ss}')
plt.figure(figsize=(6, 5))
plt.boxplot(box_data, labels=labels)
plt.ylabel('CV AUC per fold')
plt.title(f'Fold-wise AUC Distribution @ lr={best_lr}, md={best_md}, ne={best_ne}')
plt.tight_layout()
plt.show()

# 4.4 热力图：subsample vs colsample_bytree (固定其他超参数)
best_lr = grid_search.best_params_['learning_rate']
best_md = grid_search.best_params_['max_depth']
heat_data2 = results[
    (results['param_learning_rate'] == best_lr) &
    (results['param_max_depth'] == best_md) &
    (results['param_n_estimators'] == best_ne)
].pivot(index='param_subsample', columns='param_colsample_bytree', values='mean_test_score')
plt.figure(figsize=(6, 5))
plt.imshow(heat_data2, aspect='auto', origin='lower')
plt.colorbar(label='Mean CV AUC')
plt.xticks(range(len(heat_data2.columns)), heat_data2.columns)
plt.yticks(range(len(heat_data2.index)), heat_data2.index)
plt.xlabel('colsample_bytree')
plt.ylabel('subsample')
plt.title(f'Heatmap of CV AUC @ lr={best_lr}, md={best_md}, ne={best_ne}')
plt.tight_layout()
plt.show()
#%% 5. 用最佳模型提取特征重要性 (gain)
best_model = grid_search.best_estimator_
booster = best_model.get_booster()
gain_scores = booster.get_score(importance_type='gain')  # gain 指标
feat_imp_df = pd.DataFrame(
    sorted(gain_scores.items(), key=lambda x: x[1], reverse=True),
    columns=["feature", "gain"]
)
print(feat_imp_df.head(20))


#%% 6. 自定义 Matplotlib 条形图 (gain)
top_n = 20
subset = feat_imp_df.head(top_n)
plt.figure(figsize=(8, 6))
plt.barh(subset["feature"], subset["gain"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Top 20 Features by Gain")
plt.tight_layout()
plt.show()