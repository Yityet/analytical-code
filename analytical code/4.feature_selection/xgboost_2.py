#%% 完整使用贝叶斯优化进行超参数调优
# 包含文献常用参数空间，使用 Optuna 在 5 折 CV 上最大化 ROC AUC
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, plot_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
import optuna
import joblib
#%% 1. 数据准备
# 假设含特征列与目标列 'cvd'
data = pd.read_csv("df_cvd.csv")
X = data.drop("cvd", axis=1)
y = data["cvd"]

#%% 2. 定义 5 折交叉验证
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

#%% 3. 定义贝叶斯优化目标函数与参数空间
#XGBoost 超参数搜索范围
def objective(trial):
    # 从试验中采样参数
    params = {
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-3, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_uniform('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_uniform('gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 1e-8, 1.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1e-8, 10.0)
    }
    # 构建模型并计算 CV AUC
    model = XGBClassifier(
        **params,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()

#%% 4. 创建 Optuna Study 并运行优化
study = optuna.create_study(
    direction='maximize',
    study_name='xgb_cvd_opt',
    sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=200, show_progress_bar=True)

print('=== Optuna 最优参数 ===')
print(study.best_params)
print('Best CV AUC: {:.4f}'.format(study.best_value))
#%%
joblib.dump(study, "study.pkl")
#%%
study = joblib.load("study.pkl")
#%% 4.1 Matplotlib 可视化贝叶斯优化过程（手动构造 trials DataFrame）
import optuna
from optuna.visualization import plot_contour
from optuna.visualization import plot_intermediate_values
from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_slice
optuna.logging.set_verbosity(optuna.logging.ERROR)
# 从 study.trials 手动构造 DataFrame
trials_list = []
for t in study.trials:
    if t.state.is_finished():
        entry = {'number': t.number, 'value': t.value}
        entry.update(t.params)
        trials_list.append(entry)
import pandas as _pd
trials_df = _pd.DataFrame(trials_list)

# 优化历史：目标值 vs 试验次数
plt.figure(figsize=(8, 4))
plt.plot(trials_df['number'], trials_df['value'], marker='o', linestyle='-')
plt.xlabel('Trial Number')
plt.ylabel('CV AUC')
plt.title('Optuna Optimization History')
plt.tight_layout()
plt.show()

# 参数重要性：基于参数影响度计算
importances = optuna.importance.get_param_importances(study)
params = list(importances.keys())
imp_vals = [importances[p] for p in params]

plt.figure(figsize=(8, 4))
plt.barh(params, imp_vals)
plt.xlabel('Importance')
plt.title('Parameter Importances')
plt.tight_layout()
plt.show()

# 平行坐标：多参数和目标分布
from pandas.plotting import parallel_coordinates
# 取前 30 次试验数据并加入 'value'
pc_df = trials_df.iloc[:30].copy()
pc_df['trial'] = pc_df['number'].astype(str)
plt.figure(figsize=(10, 6))
parallel_coordinates(pc_df, 'trial', cols=params+['value'], alpha=0.5)
plt.title('Parallel Coordinates (first 30 trials)')
plt.legend([],[])  # 隐藏图例以防拥挤
plt.tight_layout()
plt.show()
#%% Visualize the optimization history.
plot_optimization_history(study).show()

#%% Visualize the learning curves of the trials.
plot_intermediate_values(study).show()

#%% Visualize high-dimensional parameter relationships.
plot_parallel_coordinate(study).show()

# Select parameters to visualize.
#plot_parallel_coordinate(study, params=["lr_init", "n_units_l0"]).show()

#%% Visualize hyperparameter relationships.
plot_contour(study).show()

#%% Select parameters to visualize.
plot_contour(study, params=["n_units_l0", "n_units_l1"]).show()

#%% Visualize individual hyperparameters.
plot_slice(study).show()

# Select parameter
# Visualize parameter importances.
plot_param_importances(study).show()
#%% 5. 用最佳参数训练最终模型. 用最佳参数训练最终模型
best_params = study.best_params
final_model = XGBClassifier(
    **best_params,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
final_model.fit(X, y)

#%% 6. 特征重要性提取 (gain)
booster = final_model.get_booster()
gain_scores = booster.get_score(importance_type='gain')
feat_imp_df = pd.DataFrame(
    sorted(gain_scores.items(), key=lambda x: x[1], reverse=True),
    columns=['feature', 'gain']
)
print('\nTop 20 Features by Gain:')
print(feat_imp_df.head(20))

#%% 7. 可视化特征重要性
import matplotlib.pyplot as plt
import matplotlib as mpl
top_n = 20
subset = feat_imp_df.head(top_n)

# 归一化
norm = mpl.colors.Normalize(vmin=subset['gain'].min(),
                           vmax=subset['gain'].max())
cmap = plt.cm.Blues
colors = cmap(norm(subset['gain'].values))

plt.figure(figsize=(8, 6))
bars = plt.barh(subset['feature'], subset['gain'], color=colors)
plt.gca().invert_yaxis()

sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# 指定 ax
cbar = plt.colorbar(sm, ax=plt.gca(), orientation='vertical', pad=0.02)
cbar.set_label('Feature Importance')

plt.xlabel('Importance')
plt.title('Top 20 Features by Gain')
plt.tight_layout()
plt.savefig('1.cvd/xgb_select.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()

#%%cad
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, plot_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
import optuna
import joblib

data = pd.read_csv("df_cad.csv")
X = data.drop("cad", axis=1)
y = data["cad"]

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

def objective(trial):
    # 从试验中采样参数
    params = {
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-3, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_uniform('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_uniform('gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 1e-8, 1.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1e-8, 10.0)
    }
    # 构建模型并计算 CV AUC
    model = XGBClassifier(
        **params,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()

study = optuna.create_study(
    direction='maximize',
    study_name='xgb_cvd_opt',
    sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=200, show_progress_bar=True)

print('=== Optuna 最优参数 ===')
print(study.best_params)
print('Best CV AUC: {:.4f}'.format(study.best_value))

joblib.dump(study, "study_cad.pkl")

#study = joblib.load("study_cad.pkl")

import optuna
from optuna.visualization import plot_contour
from optuna.visualization import plot_intermediate_values
from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_slice
optuna.logging.set_verbosity(optuna.logging.ERROR)

# Visualize the optimization history.
#plot_optimization_history(study).show()

# Visualize the learning curves of the trials.
#plot_intermediate_values(study).show()

# Visualize high-dimensional parameter relationships.
#plot_parallel_coordinate(study).show()

# Select parameters to visualize.
#plot_parallel_coordinate(study, params=["lr_init", "n_units_l0"]).show()

# Visualize hyperparameter relationships.
#plot_contour(study).show()

# Select parameters to visualize.
#plot_contour(study, params=["n_units_l0", "n_units_l1"]).show()

# Visualize individual hyperparameters.
#plot_slice(study).show()

# Select parameter
# Visualize parameter importances.
plot_param_importances(study).show()

best_params = study.best_params
final_model = XGBClassifier(
    **best_params,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
final_model.fit(X, y)


booster = final_model.get_booster()
gain_scores = booster.get_score(importance_type='gain')
feat_imp_df = pd.DataFrame(
    sorted(gain_scores.items(), key=lambda x: x[1], reverse=True),
    columns=['feature', 'gain']
)
print('\nTop 20 Features by Gain:')
print(feat_imp_df.head(20))


import matplotlib.pyplot as plt
import matplotlib as mpl
top_n = 20
subset = feat_imp_df.head(top_n)

# 归一化
norm = mpl.colors.Normalize(vmin=subset['gain'].min(),
                           vmax=subset['gain'].max())
cmap = plt.cm.Blues
colors = cmap(norm(subset['gain'].values))

plt.figure(figsize=(8, 6))
bars = plt.barh(subset['feature'], subset['gain'], color=colors)
plt.gca().invert_yaxis()

sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# 指定 ax
cbar = plt.colorbar(sm, ax=plt.gca(), orientation='vertical', pad=0.02)
cbar.set_label('Feature Importance')

plt.xlabel('Importance')
plt.title('Top 20 Features by Gain')
plt.tight_layout()
plt.savefig('2.cad/xgb_select.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()

#%%chf
globals().clear()
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, plot_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
import optuna
import joblib

data = pd.read_csv("df_chf.csv")
X = data.drop("chf", axis=1)
y = data["chf"]

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

def objective(trial):
    # 从试验中采样参数
    params = {
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-3, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_uniform('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_uniform('gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 1e-8, 1.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1e-8, 10.0)
    }
    # 构建模型并计算 CV AUC
    model = XGBClassifier(
        **params,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()

study = optuna.create_study(
    direction='maximize',
    study_name='xgb_cvd_opt',
    sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=200, show_progress_bar=True)

print('=== Optuna 最优参数 ===')
print(study.best_params)
print('Best CV AUC: {:.4f}'.format(study.best_value))

joblib.dump(study, "study_chf.pkl")

#study = joblib.load("study_chf.pkl")

import optuna
from optuna.visualization import plot_contour
from optuna.visualization import plot_intermediate_values
from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_slice
optuna.logging.set_verbosity(optuna.logging.ERROR)

# Visualize the optimization history.
#plot_optimization_history(study).show()

# Visualize the learning curves of the trials.
#plot_intermediate_values(study).show()

# Visualize high-dimensional parameter relationships.
#plot_parallel_coordinate(study).show()

# Select parameters to visualize.
#plot_parallel_coordinate(study, params=["lr_init", "n_units_l0"]).show()

# Visualize hyperparameter relationships.
#plot_contour(study).show()

# Select parameters to visualize.
#plot_contour(study, params=["n_units_l0", "n_units_l1"]).show()

# Visualize individual hyperparameters.
#plot_slice(study).show()

# Select parameter
# Visualize parameter importances.
plot_param_importances(study).show()

best_params = study.best_params
final_model = XGBClassifier(
    **best_params,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
final_model.fit(X, y)


booster = final_model.get_booster()
gain_scores = booster.get_score(importance_type='gain')
feat_imp_df = pd.DataFrame(
    sorted(gain_scores.items(), key=lambda x: x[1], reverse=True),
    columns=['feature', 'gain']
)
print('\nTop 20 Features by Gain:')
print(feat_imp_df.head(20))


import matplotlib.pyplot as plt
import matplotlib as mpl
top_n = 20
subset = feat_imp_df.head(top_n)

# 归一化
norm = mpl.colors.Normalize(vmin=subset['gain'].min(),
                           vmax=subset['gain'].max())
cmap = plt.cm.Blues
colors = cmap(norm(subset['gain'].values))

plt.figure(figsize=(8, 6))
bars = plt.barh(subset['feature'], subset['gain'], color=colors)
plt.gca().invert_yaxis()

sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# 指定 ax
cbar = plt.colorbar(sm, ax=plt.gca(), orientation='vertical', pad=0.02)
cbar.set_label('Feature Importance')

plt.xlabel('Importance')
plt.title('Top 20 Features by Gain')
plt.tight_layout()
plt.savefig('3.chf/xgb_select.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()

#%%stk

import pandas as pd
import numpy as np
from xgboost import XGBClassifier, plot_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
import optuna
import joblib

data = pd.read_csv("df_stk.csv")
X = data.drop("stk", axis=1)
y = data["stk"]

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

def objective(trial):
    # 从试验中采样参数
    params = {
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-3, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_uniform('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_uniform('gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_loguniform('reg_alpha', 1e-8, 1.0),
        'reg_lambda': trial.suggest_loguniform('reg_lambda', 1e-8, 10.0)
    }
    # 构建模型并计算 CV AUC
    model = XGBClassifier(
        **params,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    return scores.mean()

study = optuna.create_study(
    direction='maximize',
    study_name='xgb_cvd_opt',
    sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=200, show_progress_bar=True)

print('=== Optuna 最优参数 ===')
print(study.best_params)
print('Best CV AUC: {:.4f}'.format(study.best_value))

joblib.dump(study, "study_stk.pkl")

#study = joblib.load("study_stk.pkl")

import optuna
from optuna.visualization import plot_contour
from optuna.visualization import plot_intermediate_values
from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_slice
optuna.logging.set_verbosity(optuna.logging.ERROR)

# Visualize the optimization history.
#plot_optimization_history(study).show()

# Visualize the learning curves of the trials.
#plot_intermediate_values(study).show()

# Visualize high-dimensional parameter relationships.
#plot_parallel_coordinate(study).show()

# Select parameters to visualize.
#plot_parallel_coordinate(study, params=["lr_init", "n_units_l0"]).show()

# Visualize hyperparameter relationships.
#plot_contour(study).show()

# Select parameters to visualize.
#plot_contour(study, params=["n_units_l0", "n_units_l1"]).show()

# Visualize individual hyperparameters.
#plot_slice(study).show()

# Select parameter
# Visualize parameter importances.
plot_param_importances(study).show()

best_params = study.best_params
final_model = XGBClassifier(
    **best_params,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
final_model.fit(X, y)


booster = final_model.get_booster()
gain_scores = booster.get_score(importance_type='gain')
feat_imp_df = pd.DataFrame(
    sorted(gain_scores.items(), key=lambda x: x[1], reverse=True),
    columns=['feature', 'gain']
)
print('\nTop 20 Features by Gain:')
print(feat_imp_df.head(20))


import matplotlib.pyplot as plt
import matplotlib as mpl
top_n = 20
subset = feat_imp_df.head(top_n)

# 归一化
norm = mpl.colors.Normalize(vmin=subset['gain'].min(),
                           vmax=subset['gain'].max())
cmap = plt.cm.Blues
colors = cmap(norm(subset['gain'].values))

plt.figure(figsize=(8, 6))
bars = plt.barh(subset['feature'], subset['gain'], color=colors)
plt.gca().invert_yaxis()

sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# 指定 ax
cbar = plt.colorbar(sm, ax=plt.gca(), orientation='vertical', pad=0.02)
cbar.set_label('Feature Importance')

plt.xlabel('Importance')
plt.title('Top 20 Features by Gain')
plt.tight_layout()
plt.savefig('4.stk/xgb_select.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()