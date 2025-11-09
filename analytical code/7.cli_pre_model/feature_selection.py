import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from boruta import BorutaPy
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from optuna.integration import LightGBMPruningCallback, XGBoostPruningCallback
from tqdm import tqdm
import pickle

#%% 参数设置
OUTER_CV = 5           # 外层 CV 折数
N_TRIALS = 50          # Optuna 每次试验次数
RANDOM_STATE = 42

#%% 读取数据
# df 已包含所有变量，目标列为 'cvd'
df = pd.read_csv('df_all.csv')
df = df.drop(columns=['cad','chf','stk'])
categorical_feats = ['Gender','Race','Education','Marital status','PIR',
                     'BMI','Hypertension','Diabetes','Cancer','Alcohol use','CKD','Smoking','cvd']
continuous_feats = df.columns.drop(categorical_feats)
# 针对每一列做 (x - mean) / std
df_std = df.copy()
for col in continuous_feats:
    mean = df_std[col].mean()
    std  = df_std[col].std(ddof=0)     # ddof=0 用总体标准差，ddof=1 用样本标准差
    df_std[col] = (df_std[col] - mean) / std

X = df_std.drop(columns=['cvd'])
y = df_std['cvd']

#%% 划分训练/测试集（80/20，分层）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

#%% 参数空间定义
def get_param_spaces():
    return {
        'LightGBM': {
            'n_estimators': (100, 300),
            'num_leaves': (20, 200),
            'learning_rate': (0.05, 0.25),
            'max_depth': (3, 12),
            'verbose': -1,
            'verbosity': -1
        },
        'LogisticRegression': {
            'C': (1e-3, 1e2),
            'penalty': ['l1', 'l2']
        },
        'RandomForest': {
            'n_estimators': (100, 300),
            'max_depth': (5, 50),
            'min_samples_split': (2, 10),
            'max_features': ['sqrt', 'log2']
        },
        'XGBoost': {
            'n_estimators': (100, 300),
            'max_depth': (3, 10),
            'learning_rate': (0.01, 0.3),
            'subsample': (0.5, 1.0),
            'colsample_bytree': (0.5, 1.0)
        }
    }

#%% 单次调参，返回最优参数
def tune_model(model_name, X, y):
    param_spaces = get_param_spaces()[model_name]

    def objective(trial):
        # 构造参数
        if model_name == 'LightGBM':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *param_spaces['n_estimators']),
                'num_leaves': trial.suggest_int('num_leaves', *param_spaces['num_leaves']),
                'learning_rate': trial.suggest_loguniform('learning_rate', *param_spaces['learning_rate']),
                'max_depth': trial.suggest_int('max_depth', *param_spaces['max_depth']),
                'random_state': RANDOM_STATE
            }
            model = LGBMClassifier(**params)
        elif model_name == 'LogisticRegression':
            params = {
                'C': trial.suggest_loguniform('C', *param_spaces['C']),
                'penalty': trial.suggest_categorical('penalty', param_spaces['penalty']),
                'solver': 'liblinear',
                'max_iter': 1000,
                'random_state': RANDOM_STATE
            }
            model = LogisticRegression(**params)
        elif model_name == 'RandomForest':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *param_spaces['n_estimators']),
                'max_depth': trial.suggest_int('max_depth', *param_spaces['max_depth']),
                'min_samples_split': trial.suggest_int('min_samples_split', *param_spaces['min_samples_split']),
                'max_features': trial.suggest_categorical('max_features', param_spaces['max_features']),
                'random_state': RANDOM_STATE
            }
            model = RandomForestClassifier(**params)
        else:  # XGBoost
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *param_spaces['n_estimators']),
                'max_depth': trial.suggest_int('max_depth', *param_spaces['max_depth']),
                'learning_rate': trial.suggest_loguniform('learning_rate', *param_spaces['learning_rate']),
                'subsample': trial.suggest_uniform('subsample', *param_spaces['subsample']),
                'colsample_bytree': trial.suggest_uniform('colsample_bytree', *param_spaces['colsample_bytree']),
                'random_state': RANDOM_STATE,
                'use_label_encoder': False,
                'eval_metric': 'logloss'
            }
            model = XGBClassifier(**params)
        # 内层 CV
        score = cross_val_score(model, X, y, cv=3, scoring='roc_auc', n_jobs=-1)
        return np.mean(score)

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=-1)
    return study.best_params

#%% 对所有模型调参一次
best_params_all = {}
for model_name in get_param_spaces().keys():
    print(f"Tuning {model_name}...")
    best_params_all[model_name] = tune_model(model_name, X_train, y_train)

# 保存调参结果
with open('best_params.pkl', 'wb') as f:
    pickle.dump(best_params_all, f)

#%% 嵌套 CV 评估（复用最优参数）
def evaluate_auc_vs_k(X, y, feature_order, model_name, best_params):
    ks = list(range(1, min(48, len(feature_order)) + 1))
    mean_auc, lo_ci, hi_ci = [], [], []
    for k in tqdm(ks, desc=f"Eval {model_name}" ):
        scores = []
        cols = feature_order[:k]
        Xk, yk = X[cols], y
        cv_outer = StratifiedKFold(n_splits=OUTER_CV, shuffle=True, random_state=RANDOM_STATE)
        for tr, te in cv_outer.split(Xk, yk):
            Xtr, Xte = Xk.iloc[tr], Xk.iloc[te]
            ytr, yte = yk.iloc[tr], yk.iloc[te]
            # 构建最终模型
            if model_name == 'LightGBM':
                mdl = LGBMClassifier(**best_params, random_state=RANDOM_STATE)
            elif model_name == 'LogisticRegression':
                mdl = LogisticRegression(**best_params, solver='liblinear', max_iter=1000)
            elif model_name == 'RandomForest':
                mdl = RandomForestClassifier(**best_params, random_state=RANDOM_STATE)
            else:
                mdl = XGBClassifier(**best_params, use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE)
            mdl.fit(Xtr, ytr)
            preds = mdl.predict_proba(Xte)[:, 1]
            scores.append(roc_auc_score(yte, preds))
        mean_auc.append(np.mean(scores))
        lo_ci.append(np.percentile(scores, 2.5))
        hi_ci.append(np.percentile(scores, 97.5))
    return ks, np.array(mean_auc), np.array(lo_ci), np.array(hi_ci)

#%% 特征排序
# LightGBM 排序
gbm = LGBMClassifier(random_state=0)
gbm.fit(X_train, y_train)
feat_ord_lgb = pd.Series(gbm.feature_importances_, index=X_train.columns)
feat_ord_lgb = feat_ord_lgb.sort_values(ascending=False).index.tolist()
# Boruta 排序
rf_base = RandomForestClassifier(n_estimators=100, random_state=0)
boruta = BorutaPy(estimator=rf_base, n_estimators='auto', random_state=0, max_iter=50)
boruta.fit(X_train.values, y_train.values)
ranks = boruta.ranking_
feat_ord_boruta = X_train.columns[np.argsort(ranks)].tolist()

#%% 收集结果
tests = {'LightGBM': feat_ord_lgb, 'Boruta': feat_ord_boruta}
results = {}
for method, order in tests.items():
    results[method] = {}
    for mname, params in best_params_all.items():
        ks, avg, lo, hi = evaluate_auc_vs_k(X_train, y_train, order, mname, params)
        results[method][mname] = (ks, avg, lo, hi)

#%% 保存并可视化
with open('results_refactor_cvd_9.1.pkl', 'wb') as f:
    pickle.dump(results, f)

#%%模型评估
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 5))
colors = ['orange', 'green', 'red', 'blue']
for idx, (method, order) in enumerate(tests.items(), 1):
    plt.subplot(1, 2, idx)
    for (name, color), (ks, avg, lo, hi) in zip(zip(results[method].keys(), colors), results[method].values()):
        plt.plot(ks, avg, label=name, color=color)
        plt.fill_between(ks, lo, hi, alpha=0.2, color=color)
    plt.xlabel('Number of features')
    plt.ylabel('AUC')
    plt.title(f'({chr(64+idx)}) {method}')
    plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('1.cvd/optuna_refactor_auc_9.1.pdf', dpi=300)
plt.show()

#%%模型指标输出
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import copy

CV_FOLDS = 10

def build_model(mname, params):
    p = params.copy() if isinstance(params, dict) else {}
    if mname == 'LightGBM':
        if 'random_state' not in p:
            p['random_state'] = RANDOM_STATE
        return LGBMClassifier(**p)
    if mname == 'LogisticRegression':
        if 'solver' not in p:
            p['solver'] = 'liblinear'
        if 'max_iter' not in p:
            p['max_iter'] = 1000
        if 'random_state' not in p:
            p['random_state'] = RANDOM_STATE
        return LogisticRegression(**p)
    if mname == 'RandomForest':
        if 'random_state' not in p:
            p['random_state'] = RANDOM_STATE
        return RandomForestClassifier(**p)
    # XGBoost
    if 'random_state' not in p:
        p['random_state'] = RANDOM_STATE
    return XGBClassifier(**p, use_label_encoder=False, eval_metric='logloss')

per_fold_rows = []   # 每一折的 validation 结果
cv_summary_rows = [] # CV mean/std 汇总
test_rows = []       # 最终在 test 集上的结果

# 两种特征选择方法
tests = {'LightGBM': feat_ord_lgb, 'Boruta': feat_ord_boruta}

for method, order in tests.items():
    cols = list(order)
    n_features = 30
    print(f"\nMethod={method}, n_features={n_features}")
    for mname, params in best_params_all.items():
        print(f"  Processing model: {mname} ...", end=' ')
        # CV：每折保存验证集指标
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_idx = 0
        aucs, accs, senss, specs = [], [], [], []
        for tr_idx, val_idx in skf.split(X_train[cols], y_train):
            fold_idx += 1
            Xtr, Xval = X_train.iloc[tr_idx][cols], X_train.iloc[val_idx][cols]
            ytr, yval = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            mdl = build_model(mname, params)
            mdl.fit(Xtr, ytr)
            probs = mdl.predict_proba(Xval)[:, 1]
            try:
                auc = roc_auc_score(yval, probs)
            except Exception:
                auc = float('nan')
            preds = (probs >= THRESH).astype(int)
            acc = accuracy_score(yval, preds)
            # 用 labels 保证输出 shape 一致
            cm = confusion_matrix(yval, preds, labels=[0,1])
            tn, fp, fn, tp = cm.ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
            spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')

            # 记录每折（validation fold）结果
            per_fold_rows.append({
                'method': method,
                'model': mname,
                'n_features': n_features,
                'fold': fold_idx,
                'auc': auc,
                'accuracy': acc,
                'sensitivity': sens,
                'specificity': spec
            })
            aucs.append(auc); accs.append(acc); senss.append(sens); specs.append(spec)

        # CV 均值/std（忽略 nan）
        def mean_std(arr):
            arr = np.array(arr, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                return (float('nan'), float('nan'))
            return (arr.mean(), arr.std(ddof=0))
        auc_mean, auc_std = mean_std(aucs)
        acc_mean, acc_std = mean_std(accs)
        sens_mean, sens_std = mean_std(senss)
        spec_mean, spec_std = mean_std(specs)
        cv_summary_rows.append({
            'method': method,
            'model': mname,
            'n_features': n_features,
            'auc_mean': auc_mean, 'auc_std': auc_std,
            'accuracy_mean': acc_mean, 'accuracy_std': acc_std,
            'sensitivity_mean': sens_mean, 'sensitivity_std': sens_std,
            'specificity_mean': spec_mean, 'specificity_std': spec_std
        })
        print("done")

        # 在训练集上用全部训练样本训练最终模型，然后在独立测试集上评估（hold-out test）
        final_mdl = build_model(mname, params)
        final_mdl.fit(X_train[cols], y_train)
        probs_test = final_mdl.predict_proba(X_test[cols])[:, 1]
        try:
            auc_test = roc_auc_score(y_test, probs_test)
        except Exception:
            auc_test = float('nan')
        preds_test = (probs_test >= THRESH).astype(int)
        acc_test = accuracy_score(y_test, preds_test)
        cm_test = confusion_matrix(y_test, preds_test, labels=[0,1])
        tn, fp, fn, tp = cm_test.ravel()
        sens_test = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        spec_test = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
        test_rows.append({
            'method': method,
            'model': mname,
            'n_features': n_features,
            'auc': auc_test,
            'accuracy': acc_test,
            'sensitivity': sens_test,
            'specificity': spec_test
        })

# 保存 CSV 文件
df_per_fold = pd.DataFrame(per_fold_rows)
df_cv_summary = pd.DataFrame(cv_summary_rows)
df_test = pd.DataFrame(test_rows)

df_per_fold.to_csv('cv5_per_fold_metrics.csv', index=False)
df_cv_summary.to_csv('cv5_metrics_train_max_features.csv', index=False)  # 覆盖/替换旧文件
df_test.to_csv('test_set_metrics.csv', index=False)

print("\nSaved:")
print(" - per-fold validation metrics -> cv5_per_fold_metrics.csv")
print(" - CV mean/std summary -> cv5_metrics_train_max_features.csv")
print(" - final test set metrics -> test_set_metrics.csv")

with pd.option_context('display.max_columns', None, 'display.width', 160):
    print("\n=== CV summary (mean/std) ===")
    print(df_cv_summary)
    print("\n=== Test set metrics ===")
    print(df_test)



