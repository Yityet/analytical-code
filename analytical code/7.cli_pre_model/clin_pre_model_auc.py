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
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder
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
#categorical_feats = ['Gender','Race','Education','Marital status','PIR',
#                    'BMI','Hypertension','Diabetes','Cancer','Alcohol use','CKD','Smoking']
#%%计算偏度并选出强偏态列（阈值可调整，如1或0.75）
skewness = df[continuous_feats].skew()
skewed_cols = skewness[skewness.abs() > 1].index.tolist()
print('Detected skewed columns:', skewed_cols)

#%%把分类变量转为 category 并保存映射，然后转成 code（整数）
cat_mappings = {}
for col in categorical_feats:
    # 如果列不存在跳过
    if col not in df.columns:
        continue
    df[col] = df[col].astype('category')
    # map: code -> category label
    cat_mappings[col] = dict(enumerate(df[col].cat.categories))
    # 将列替换为整数 code（-1 表示 NaN）
    df[col] = df[col].cat.codes

#%%准备 ColumnTransformer：对偏态用 PowerTransformer（Yeo-Johnson），其余连续用 StandardScaler
pt = PowerTransformer(method='yeo-johnson', standardize=True)
other_cont = [c for c in continuous_feats if c not in skewed_cols]

preprocessor = ColumnTransformer(transformers=[
    ('pt', pt, skewed_cols),                # 幂变换（Yeo-Johnson）
    ('scale', StandardScaler(), other_cont) # 其余标准化
], remainder='passthrough')  # passthrough 会把分类列（已是整数 code）原样放到输出末尾

#%%分离 X,y 并 fit_transform
X = df.drop(columns=['cvd'])
y = df['cvd']

X_trans = preprocessor.fit_transform(X)

#%%成输出的列名（顺序与 ColumnTransformer 输出一致）
# 输出顺序: transformers 的列顺序（pt -> scale）然后 remainder（passthrough）中的原始列（即分类列）
feature_names = []
feature_names += skewed_cols
feature_names += other_cont
#remainder 'passthrough' 会包含除了上面被处理过的列之外的其它原始列
#添加 categorical_feats 的顺序
feature_names += [c for c in categorical_feats if c in X.columns and c not in skewed_cols and c not in other_cont]

X_trans_df = pd.DataFrame(X_trans, columns=feature_names)
#%% 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_trans_df, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

#%% Boruta 标注重要性并取前 TOP_K 特征
rf_base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
boruta = BorutaPy(estimator=rf_base, n_estimators='auto', random_state=RANDOM_STATE, max_iter=50)
boruta.fit(X_train.values, y_train.values)
ranks = boruta.ranking_
feat_order = X_train.columns[np.argsort(ranks)][:TOP_K].tolist()

#%% 超参数空间定义
param_spaces = {
    'LightGBM': {
        'n_estimators': (100, 500),
        'num_leaves': (20, 200),
        'learning_rate': (0.05, 0.35),
        'max_depth': (3, 12),
        'verbose':-1,
        'verbosity':-1
    },
    'LogisticRegression': {
        'C': (1e-3, 1e2),
        'penalty': ['l1', 'l2']
    },
    'RandomForest': {
        'n_estimators': (100, 500),
        'max_depth': (5, 50),
        'min_samples_split': (2, 10),
        'max_features': ['sqrt', 'log2']
    },
    'XGBoost': {
        'n_estimators': (100, 500),
        'max_depth': (3, 10),
        'learning_rate': (0.0001, 0.5),
        'subsample': (0.1, 1.0),
        'reg_alpha':(1e-8,10),
        'reg_lambda':(1e-8,10),
        'colsample_bytree': (0.1, 1.0)
    }
}

#%% Optuna 优化函数
def optimize_cv(trial, X, y, model_name):
    space = param_spaces[model_name]
    # 计算类别不平衡比
    pos_weight = (y == 0).sum() / (y == 1).sum()
    if model_name == 'LightGBM':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', *space['n_estimators']),
            'num_leaves': trial.suggest_int('num_leaves', *space['num_leaves']),
            'learning_rate': trial.suggest_loguniform('learning_rate', *space['learning_rate']),
            'max_depth': trial.suggest_int('max_depth', *space['max_depth']),
            'random_state': 0,
            'class_weight': 'balanced'
        }
        model = LGBMClassifier(**params)
    elif model_name == 'LogisticRegression':
        params = {
            'C': trial.suggest_loguniform('C', *space['C']),
            'penalty': trial.suggest_categorical('penalty', space['penalty']),
            'solver': 'liblinear',
            'max_iter': 1000,
            'class_weight': 'balanced'
        }
        model = LogisticRegression(**params)
    elif model_name == 'RandomForest':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', *space['n_estimators']),
            'max_depth': trial.suggest_int('max_depth', *space['max_depth']),
            'min_samples_split': trial.suggest_int('min_samples_split', *space['min_samples_split']),
            'max_features': trial.suggest_categorical('max_features', space['max_features']),
            'random_state': 0,
            'class_weight': 'balanced'
        }
        model = RandomForestClassifier(**params)
    elif model_name == 'XGBoost':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', *space['n_estimators']),
            'max_depth': trial.suggest_int('max_depth', *space['max_depth']),
            'learning_rate': trial.suggest_loguniform('learning_rate', *space['learning_rate']),
            'reg_alpha':trial.suggest_loguniform('reg_alpha', *space['reg_alpha']),
            'reg_lambda':trial.suggest_loguniform('reg_lambda', *space['reg_lambda']),
            'subsample': trial.suggest_uniform('subsample', *space['subsample']),
            'colsample_bytree': trial.suggest_uniform('colsample_bytree', *space['colsample_bytree']),
            'eval_metric': 'logloss',
            'use_label_encoder': False,
            'random_state': 0,
            'scale_pos_weight': pos_weight
        }
        model = XGBClassifier(**params)
    score = cross_val_score(model, X, y, cv=N_SPLITS, scoring='roc_auc', n_jobs=-1)
    return np.mean(score)

#%% 针对每个模型优化&训练、保存、评估
models = {}
results = {}
for name in param_spaces.keys():
    # Optuna 调参
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: optimize_cv(trial, X_train[feat_order], y_train, name), n_trials=N_TRIALS)
    best_params = study.best_params
    # 再次加类别权重（最终模型）
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    # 实例化并训练最优模型
    if name == 'LightGBM':
        model = LGBMClassifier(**best_params, random_state=0,class_weight='balanced')
    elif name == 'LogisticRegression':
        model = LogisticRegression(**best_params, solver='liblinear', max_iter=1000, class_weight='balanced')
    elif name == 'RandomForest':
        model = RandomForestClassifier(**best_params, random_state=0, class_weight='balanced')
    else:
        model = XGBClassifier(**best_params, use_label_encoder=False, eval_metric='logloss', random_state=0, scale_pos_weight=pos_weight)
    model.fit(X_train[feat_order], y_train)
    # 保存模型
    with open(f'0.ori/model_{name}.pkl', 'wb') as f:
        pickle.dump(model, f)
    models[name] = model

    # 在训练集与测试集上预测并计算指标
    y_pred = model.predict(X_test[feat_order])
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test[feat_order])[:, 1]
    else:
        # 若模型无 predict_proba，用 decision_function 做替代并做 minmax
        try:
            scores_df = model.decision_function(X_test[feat_order])
            # scale to [0,1]
            y_prob = (scores_df - scores_df.min()) / (scores_df.max() - scores_df.min())
        except Exception:
            y_prob = np.zeros(len(y_test))

    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    tn = fp = fn = tp = 0
    try:
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    except:
        pass

    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

    results[name] = {'AUC': auc, 'Accuracy': acc,
                     'Sensitivity': sens, 'Specificity': spec,
                     'PPV': ppv, 'NPV': npv}

# 输出结果
for name, mets in results.items():
    print(f"{name}:", mets)

#%% ROC 曲线绘制
import os
from sklearn.metrics import roc_curve, roc_auc_score

OUT_DIR = "0.ori"
os.makedirs(OUT_DIR, exist_ok=True)

# 对每个模型单独画一张图：同一张图上显示 Train 和 Test 的 ROC
for name, model in models.items():
    plt.figure(figsize=(8, 6))
    # --- 训练集概率 / 分数 ---
    try:
        prob_train = model.predict_proba(X_train[feat_order])[:, 1]
    except Exception:
        try:
            sc = model.decision_function(X_train[feat_order])
            prob_train = (sc - sc.min()) / (sc.max() - sc.min())
        except Exception:
            prob_train = np.zeros(len(y_train))

    # --- 测试集概率 / 分数 ---
    try:
        prob_test = model.predict_proba(X_test[feat_order])[:, 1]
    except Exception:
        try:
            sc = model.decision_function(X_test[feat_order])
            prob_test = (sc - sc.min()) / (sc.max() - sc.min())
        except Exception:
            prob_test = np.zeros(len(y_test))

    # 计算 ROC 曲线与 AUC
    fpr_tr, tpr_tr, _ = roc_curve(y_train, prob_train)
    fpr_te, tpr_te, _ = roc_curve(y_test, prob_test)

    auc_tr = roc_auc_score(y_train, prob_train)
    auc_te = roc_auc_score(y_test, prob_test)

    # 绘图：训练集实线，测试集虚线（便于区分）
    plt.plot(fpr_tr, tpr_tr, label=f"Train (AUC={auc_tr:.4f})", linewidth=2)
    plt.plot(fpr_te, tpr_te, linestyle='--', label=f"Test (AUC={auc_te:.4f})", linewidth=2)

    # 参考对角线
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.6)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC - {name}')
    plt.legend(loc='lower right')
    plt.tight_layout()

    # 保存单张图（pdf）
    safe_name = name.replace(" ", "_").replace("/", "_")
    out_path = os.path.join(OUT_DIR, f"roc_{safe_name}_train_test.pdf")
    plt.savefig(out_path, dpi=300)
    plt.show()

###DCA曲线绘制
#%% 完整Robust DCA + 诊断脚本（含定制化坐标轴：x 0.0-1.0, y -0.01-0.07）
import os
from pathlib import Path
import pickle, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PowerTransformer

#%% ---------- 可配置参数 ----------
MODEL_DIR = Path('D:/projiect/NHANES/7.clin_pre_model/models')       
MODEL_PATTERN = 'model_*.pkl'       
DATA_CSV = 'df_all.csv'             
TEST_SIZE = 0.2
THRESH_MIN = 0.01     
THRESH_MAX = 0.99     
THRESH_POINTS = 99
BOOTSTRAP_CI = False               
N_BOOT = 0                        
CALIBRATE_IF_CONST = False          
POS_LABEL = 1                        
# ----------------------------------

# ---------- 助手函数 ----------
def load_models_from_dir(model_dir=MODEL_DIR, pattern=MODEL_PATTERN):
    models = {}
    for p in model_dir.glob(pattern):
        try:
            # 先尝试 joblib 再 pickle
            try:
                model = joblib.load(p)
            except Exception:
                with open(p, 'rb') as f:
                    model = pickle.load(f)
            name = p.stem.replace('model_', '')
            models[name] = model
            print(f'Loaded {p.name} -> models[\"{name}\"]')
        except Exception as e:
            print(f'Failed to load {p.name}: {e}')
    if not models:
        print('Warning: no models loaded.')
    return models

def build_preprocessor_and_transform(df, categorical_feats):
    # 重现之前的 preprocessor：Yeo-Johnson 处理强偏态，其他连续做StandardScaler
    continuous_feats = df.columns.drop(categorical_feats).tolist()
    skewness = df[continuous_feats].skew()
    skewed_cols = skewness[skewness.abs() > 1].index.tolist()
    other_cont = [c for c in continuous_feats if c not in skewed_cols]

    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    preprocessor = ColumnTransformer(transformers=[
        ('pt', pt, skewed_cols),
        ('scale', StandardScaler(), other_cont)
    ], remainder='passthrough')

    # 把分类变量先转成 category->code
    df2 = df.copy()
    for col in categorical_feats:
        if col in df2.columns:
            df2[col] = df2[col].astype('category').cat.codes

    X = df2.drop(columns=['cvd'])
    y = df2['cvd']
    X_trans = preprocessor.fit_transform(X)
    # 构造列名顺序：skewed_cols + other_cont + categorical（passthrough）
    feature_names = []
    feature_names += skewed_cols
    feature_names += other_cont
    # remainder 包含除上面之外的原始列
    feature_names += [c for c in categorical_feats if c in X.columns and c not in skewed_cols and c not in other_cont]
    X_trans_df = pd.DataFrame(X_trans, columns=feature_names)
    return preprocessor, X_trans_df, y, feature_names

def safe_get_prob(model, X, pos_label=POS_LABEL):
    """
    返回预测阳性概率（0..1）。
    处理 predict_proba, decision_function, class order 等情况。
    """
    try:
        if hasattr(model, 'predict_proba'):
            classes = getattr(model, 'classes_', None)
            probs = model.predict_proba(X)
            if classes is not None:
                # 找到pos_label在classes中的索引
                if pos_label in classes:
                    idx = int(np.where(classes == pos_label)[0][0])
                else:
                    # 若 pos_label 不在 classes 中，选择概率较大的一列
                    idx = probs.shape[1] - 1
            else:
                idx = probs.shape[1] - 1
            y_prob = probs[:, idx]
            method = 'predict_proba'
        elif hasattr(model, 'decision_function'):
            s = model.decision_function(X)
            # 线性缩放到 [0,1]
            y_prob = (s - s.min()) / (s.max() - s.min() + 1e-12)
            method = 'decision_function_scaled'
        else:
            # 无概率接口
            y_prob = np.zeros(X.shape[0])
            method = 'no_prob'
    except Exception as e:
        print('  error getting prob:', e)
        y_prob = np.zeros(X.shape[0])
        method = 'error'
    return y_prob, method

def compute_net_benefit(y_true, y_prob, thresholds):
    y_true = np.asarray(y_true).astype(int)
    N = len(y_true)
    nbs = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        TP = int(((preds==1)&(y_true==1)).sum())
        FP = int(((preds==1)&(y_true==0)).sum())
        nb = TP / N - (FP / N) * (t / (1.0 - t))
        nbs.append(nb)
    return np.array(nbs)

# ---------- 主流程 ----------
# 1) 加载已有 environment 中的 X_test,y_test,feat_order
try:
    X_test  # type: ignore
    y_test  # type: ignore
    feat_order  # type: ignore
    print('Using existing X_test, y_test, feat_order from environment.')
    use_from_env = True
except NameError:
    use_from_env = False

if not use_from_env:
    categorical_feats = ['Gender','Race','Education','Marital status','PIR',
                         'BMI','Hypertension','Diabetes','Cancer','Alcohol use','CKD','Smoking','cvd']
    if not Path(DATA_CSV).exists():
        raise FileNotFoundError(f"Cannot find {DATA_CSV} and X_test not present.     print('Loading data from', DATA_CSV)
    df = pd.read_csv(DATA_CSV)
    # drop列
    for c in ['cad','chf','stk']:
        if c in df.columns:
            df = df.drop(columns=[c])
    preprocessor, X_trans_df, y_all, feature_names = build_preprocessor_and_transform(df, categorical_feats)
    # train/test split 
    X_train, X_test, y_train, y_test = train_test_split(X_trans_df, y_all, test_size=TEST_SIZE,
                                                        stratify=y_all, random_state=RANDOM_STATE)
    feat_order = feature_names  
    print(f'Reconstructed X_test with shape {X_test.shape}, y_test length {len(y_test)}')
else:
    X_test = pd.DataFrame(X_test, columns=feat_order) if not isinstance(X_test, pd.DataFrame) else X_test
    y_test = pd.Series(y_test) if not isinstance(y_test, pd.Series) else y_test

# 2) 加载模型
models = load_models_from_dir()

# 3) 若有模型却 feat_order 与 model.feature_names_in_ 不一致，打印警告
for name, model in models.items():
    if hasattr(model, 'feature_names_in_'):
        model_feats = list(model.feature_names_in_)
        if model_feats != feat_order:
            print(f'Warning: model {name} feature_names_in_ does not exactly match current feat_order.')
            print(f'  model has {len(model_feats)} features, current feat_order has {len(feat_order)} features.')
            diff = [f for f in model_feats if f not in feat_order][:10]
            revdiff = [f for f in feat_order if f not in model_feats][:10]
            print('  features in model not in current:', diff)
            print('  features in current not in model:', revdiff)

# 4) 为每个模型获取概率并做诊断
thresholds = np.linspace(THRESH_MIN, THRESH_MAX, THRESH_POINTS)
probs_dict = {}
diagnostics = {}
for name, model in models.items():
    print('----', name)
    X_to_use = X_test.copy()
    if hasattr(model, 'feature_names_in_'):
        model_feats = list(model.feature_names_in_)
        # 保留模型需要的列
        missing = [c for c in model_feats if c not in X_to_use.columns]
        if missing:
            print(f'  ERROR: model {name} expects missing columns: {missing}')
                    else:
            X_to_use = X_to_use[model_feats]

    y_prob, method = safe_get_prob(model, X_to_use.values if not isinstance(X_to_use, pd.DataFrame) else X_to_use)
    print(f'  prob retrieval method: {method}')
    print(f'  prob min/max/mean/std: {np.min(y_prob):.6f}/{np.max(y_prob):.6f}/{np.mean(y_prob):.6f}/{np.std(y_prob):.6f}')
    print(f'  unique prob count (rounded 1e-6):', len(np.unique(np.round(y_prob,6))))

    if np.std(y_prob) < 1e-6:
        print('  Warning: predicted probabilities have extremely low variance (nearly constant).')
        if CALIBRATE_IF_CONST:
            print('  Trying calibration via CalibratedClassifierCV on training data (this will fit)...')
            try:
                clf = CalibratedClassifierCV(model, cv='prefit', method='sigmoid')
                clf.fit(X_train.values if not isinstance(X_train, pd.DataFrame) else X_train, y_train)
                y_prob, method = safe_get_prob(clf, X_to_use)
                print('  Calibration done. New prob std:', np.std(y_prob))
                models[name] = clf  # 替换为校准后的模型
            except Exception as e:
                print('  Calibration failed:', e)
    probs_dict[name] = y_prob
    diagnostics[name] = {'method': method, 'min': np.min(y_prob), 'max': np.max(y_prob),
                         'mean': np.mean(y_prob), 'std': np.std(y_prob)}

# 5) 计算 net benefit 并绘图
prevalence = np.mean(y_test.astype(int))
print('\nDataset N =', len(y_test), 'prevalence =', prevalence)

netbenefits = {}
for name, y_prob in probs_dict.items():
    netbenefits[name] = compute_net_benefit(y_test.values, y_prob, thresholds)

# treat none / treat all
treat_none = np.zeros_like(thresholds)
treat_all = prevalence - (1 - prevalence) * (thresholds / (1 - thresholds))

# 打印常用阈值的 NB 值
print('\nNet benefit at selected thresholds:')
for t in [0.05, 0.1, 0.2, 0.3]:
    print(' threshold', t)
    for name, nb in netbenefits.items():
        idx = np.argmin(np.abs(thresholds - t))
        print(f'  {name}: NB={nb[idx]:.6f}')
    idx = np.argmin(np.abs(thresholds - t))
    print(f'  treat_all: {treat_all[idx]:.6f}, treat_none: 0.0')

#%% ======= 绘图部分 =======
plt.figure(figsize=(9,6))

# 画模型曲线
for name, nb in netbenefits.items():
    plt.plot(thresholds, nb, label=name, linewidth=2)

# 参考线
plt.plot(thresholds, treat_all, linestyle='--', linewidth=2, label='Treat all')
plt.plot(thresholds, treat_none, linestyle=':', linewidth=2, label='Treat none')

# 横纵轴范围与刻度
plt.xlim(0.0, 1.0)                 # 横轴 0 到 1
plt.ylim(-0.01, 0.07)              # 纵轴固定范围

# 横轴主刻度每0.2，次刻度每0.1
plt.gca().xaxis.set_major_locator(MultipleLocator(0.2))
plt.gca().xaxis.set_minor_locator(MultipleLocator(0.1))
plt.gca().xaxis.set_major_formatter(FormatStrFormatter('%.1f'))

# 纵轴主刻度每0.01，次刻度每0.005
plt.gca().yaxis.set_major_locator(MultipleLocator(0.01))
plt.gca().yaxis.set_minor_locator(MultipleLocator(0.005))
plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

# 网格
plt.grid(which='major', linestyle='--', linewidth=0.6, alpha=0.6)
plt.grid(which='minor', linestyle=':', linewidth=0.4, alpha=0.3)

# 标签、标题、图例
plt.xlabel('Threshold probability', fontsize=12)
plt.ylabel('Net benefit', fontsize=12)
plt.title('Decision Curve Analysis', fontsize=14)
plt.legend(loc='best', fontsize=10)

plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

plt.tight_layout()
plt.savefig('1.cvd/decision_curve_custom_axes.pdf', dpi=300)
plt.show()

# 6) 如需 bootstrap CI
if BOOTSTRAP_CI:
    print('Bootstrap CI estimation (this may take a while)...')
    rng = np.random.RandomState(RANDOM_STATE)
    all_nbs = {name: [] for name in models.keys()}
    for b in range(N_BOOT):
        idxs = rng.randint(0, len(y_test), len(y_test))
        yb = y_test.values[idxs]
        for name, y_prob in probs_dict.items():
            pb = y_prob[idxs]
            nb_b = compute_net_benefit(yb, pb, thresholds)  # shape (len(thresholds),)
            all_nbs[name].append(nb_b)
    # 计算 2.5%/97.5% CI 并可视化
print('Done.')


#%%shap解释
# ====== XGBoost 的 SHAP 解释 ======
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

OUT_DIR = "0.ori"
os.makedirs(OUT_DIR, exist_ok=True)

# 检查 XGBoost 模型是否存在
xgb_key = 'XGBoost'   
if xgb_key not in models:
    raise KeyError(f"models 中未找到键 '{xgb_key}'，可用 keys: {list(models.keys())}")

xgb_model = models[xgb_key]

Xtr = X_train[feat_order]  # DataFrame
Xte = X_test[feat_order]
ytr = np.asarray(y_train)
yte = np.asarray(y_test)

# --- 1) 计算 SHAP 值 ---
explainer = shap.TreeExplainer(xgb_model)   # 对 tree-based model 推荐 TreeExplainer
shap_vals_raw = explainer.shap_values(Xte)  # 有时是 array，有时是 list（每个 class 一份）

# 兼容处理：得到形状 (n_samples, n_features)
if isinstance(shap_vals_raw, list) or isinstance(shap_vals_raw, tuple):
    if len(shap_vals_raw) == 2:
        shap_vals = np.array(shap_vals_raw[1])
    else:
        shap_vals = np.array(shap_vals_raw[1])
else:
    shap_vals = np.array(shap_vals_raw)

shap_df = pd.DataFrame(shap_vals, columns=feat_order)

# --- 2) SHAP summary (beeswarm) plot 保存 ---
plt.figure(figsize=(6, 10)) 
shap.summary_plot(shap_vals, Xte[feat_order], feature_names=feat_order, show=False, plot_size=(6,10))
plt.tight_layout()
out_beeswarm = os.path.join(OUT_DIR, f"shap_beeswarm_{xgb_key}_f.pdf")
plt.savefig(out_beeswarm, dpi=300)
plt.close()
print("Saved SHAP beeswarm to:", out_beeswarm)

# --- 3) 计算各特征的平均绝对 SHAP 值，并按 y=0/1 分组做堆叠条形图 ---
# 计算每个样本每个特征的绝对值
abs_shap = np.abs(shap_vals)
abs_shap_df = pd.DataFrame(abs_shap, columns=feat_order)

# 计算整体平均绝对值
mean_abs_all = abs_shap_df.mean(axis=0)

# 分别计算 y=0 与 y=1 的平均绝对 SHAP
mask0 = (yte == 0)
mask1 = (yte == 1)
if mask0.sum() == 0 or mask1.sum() == 0:
    print("警告：测试集中某一类别样本为0，无法计算按类别的平均 SHAP。将只画整体平均。")
    mean_abs_0 = pd.Series(0, index=feat_order)
    mean_abs_1 = mean_abs_all
else:
    mean_abs_0 = abs_shap_df[mask0].mean(axis=0)
    mean_abs_1 = abs_shap_df[mask1].mean(axis=0)

# 选择用于绘图的 top N 特征
top_n = min(len(feat_order), TOP_K)
top_feats = mean_abs_all.sort_values(ascending=False).index[:top_n]

# 构造堆叠条形数据
vals0 = mean_abs_0[top_feats]
vals1 = mean_abs_1[top_feats]
total = (vals0 + vals1)
order = total.sort_values(ascending=True).index  

# 绘制水平堆叠条形图
plt.figure(figsize=(6, 10))
y_pos = np.arange(len(order))
# 先画 class0
plt.barh(y_pos, vals0[order], label='Without CVD')
# 在其上堆叠 class1
plt.barh(y_pos, vals1[order], left=vals0[order], label='CVD')

plt.yticks(y_pos, order)
plt.xlabel('Mean |SHAP value|')
plt.title('Mean SHAP by feature')
plt.legend(loc='lower right')
plt.tight_layout()
out_bar = os.path.join(OUT_DIR, f"shap_mean_stacked_{xgb_key}_f.pdf")
plt.savefig(out_bar, dpi=300)
plt.close()
print("Saved SHAP mean stacked bar to:", out_bar)

# ===== end of SHAP block =====
#%% ===== 生成多个 SHAP dependence plots 的代码=====
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

OUT_DIR = "0.ori"
os.makedirs(OUT_DIR, exist_ok=True)

# 指定 XGBoost 在 models 字典里的键名
xgb_key = 'XGBoost'   # <- 若不同请改成你的键名
if xgb_key not in models:
    raise KeyError(f"models 中未发现 '{xgb_key}'，可用 keys: {list(models.keys())}")

xgb_model = models[xgb_key]

# 准备数据
Xte = X_test[feat_order].copy()
yte = np.asarray(y_test)

# 计算 SHAP 值（采用 TreeExplainer）
explainer = shap.TreeExplainer(xgb_model)
shap_vals_raw = explainer.shap_values(Xte)

# 兼容 shap 返回形式（list or array）
if isinstance(shap_vals_raw, (list, tuple)):
    if len(shap_vals_raw) >= 2:
        shap_vals = np.asarray(shap_vals_raw[1])
    else:
        shap_vals = np.asarray(shap_vals_raw[0])
else:
    shap_vals = np.asarray(shap_vals_raw)

# 计算 mean |SHAP|，并选 top features
abs_shap = np.abs(shap_vals)
abs_shap_df = pd.DataFrame(abs_shap, columns=feat_order)
mean_abs_all = abs_shap_df.mean(axis=0)

top_n = 30  
top_n = min(top_n, len(feat_order))
top_feats = mean_abs_all.sort_values(ascending=False).index[:top_n].tolist()

# 网格布局参数
n = len(top_feats)
cols = 5    
rows = (n + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), squeeze=False)
axes_flat = axes.ravel()

for i, feat in enumerate(top_feats):
    ax = axes_flat[i]
    try:
        shap.dependence_plot(ind=feat, shap_values=shap_vals, features=Xte, ax=ax, show=False)
        ax.set_title(feat)
    except Exception:
        idx = feat_order.index(feat)
        x = Xte[feat].values
        y_sh = shap_vals[:, idx]

        # Scatter
        ax.scatter(x, y_sh, s=8, alpha=0.35, linewidths=0)

        try:
            df_tmp = pd.DataFrame({'x': x, 'shap': y_sh}).dropna().sort_values('x')
            nbins = min(100, max(10, len(df_tmp)//20))
            bins = np.linspace(df_tmp['x'].min(), df_tmp['x'].max(), nbins+1)
            df_tmp['bin'] = pd.cut(df_tmp['x'], bins=bins, include_lowest=True)
            bin_mean = df_tmp.groupby('bin').agg({'x': 'mean', 'shap': 'mean'}).dropna()
            ax.plot(bin_mean['x'], bin_mean['shap'], color='C1', linewidth=2)
        except Exception:
            try:
                df_tmp = pd.DataFrame({'x': x, 'shap': y_sh}).dropna().sort_values('x').reset_index(drop=True)
                window = max(5, len(df_tmp)//50)
                df_tmp['shap_smooth'] = df_tmp['shap'].rolling(window=window, center=True, min_periods=1).mean()
                ax.plot(df_tmp['x'], df_tmp['shap_smooth'], color='C1', linewidth=2)
            except Exception:
                pass

        ax.set_xlabel(feat)
        ax.set_ylabel('SHAP value')
        ax.axhline(0, color='k', linewidth=0.8, alpha=0.6)
        ax.set_title(feat)

# 清理多余子轴
for j in range(n, rows*cols):
    fig.delaxes(axes_flat[j])

plt.tight_layout()
out_path = os.path.join(OUT_DIR, f"shap_dependence_grid_{xgb_key}_f.pdf")
plt.savefig(out_path, dpi=300)
plt.show()
plt.close(fig)
print("Saved dependence grid to:", out_path)
# ===== 结束 =====
#%% ===== SHAP force plots (static + interactive) - append to your script =====
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# 输出目录
OUT_DIR = "0.ori"
os.makedirs(OUT_DIR, exist_ok=True)

# XGBoost 在 models 中的键
xgb_key = 'XGBoost'
if xgb_key not in models:
    raise KeyError(f"models 中未找到 '{xgb_key}'，可用 keys: {list(models.keys())}")

xgb_model = models[xgb_key]

# 确保 feat_order 与模型输入一致
feat_order = list(feat_order)

# 测试集数据
Xte = X_test[feat_order].reset_index(drop=True)
yte = np.asarray(y_test).reshape(-1)

# --- 1) 计算 SHAP 值（TreeExplainer）并兼容返回形式 ---
explainer = shap.TreeExplainer(xgb_model)
shap_vals_raw = explainer.shap_values(Xte)

if isinstance(shap_vals_raw, (list, tuple)):
    shap_vals = np.asarray(shap_vals_raw[1]) if len(shap_vals_raw) >= 2 else np.asarray(shap_vals_raw[0])
else:
    shap_vals = np.asarray(shap_vals_raw)  # shape: (n_samples, n_features)

# 预测概率
try:
    probs = xgb_model.predict_proba(Xte)[:, 1]
except Exception:
    try:
        sc = xgb_model.decision_function(Xte)
        probs = (sc - sc.min()) / (sc.max() - sc.min())
    except Exception:
        probs = np.zeros(len(Xte))

# 选择代表样本：最高、中位、最低概率
idx_high = int(np.argmax(probs))
idx_low = int(np.argmin(probs))
idx_med = int(np.argsort(probs)[len(probs)//2])
sample_indices = [idx_high, idx_med, idx_low]
print("Selected sample indices (high, med, low):", sample_indices)

# --- 2) 格式化显示值 ---
def fmt_one(v):
    # 将数字格式化为一位小数，NaN 变为空字符串，非数值转为字符串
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

# Xte_display：所有单元格都格式化为字符串
Xte_display = Xte.copy().applymap(fmt_one)

base_val_raw = explainer.expected_value
if isinstance(base_val_raw, (list, tuple, np.ndarray)):
    try:
        base_value = float(base_val_raw[1])  
    except Exception:
        base_value = float(base_val_raw[0])
else:
    base_value = float(base_val_raw)

# ===== 3) 为每个代表样本生成静态 waterfall =====
import matplotlib
matplotlib.rcParams['axes.titlepad'] = 15    # 调整标题间距

for idx in sample_indices:
    vals = shap_vals[idx]           # 数值型 SHAP 值
    feat_vals_raw = Xte.iloc[idx]   # 原始数值
    feat_vals_display = Xte_display.iloc[idx]  # 格式化后的一位小数字符串

    try:
        if hasattr(shap, "Explanation"):
            exp = shap.Explanation(values=vals,
                                   base_values=base_value,
                                   data=feat_vals_display.values.reshape(1, -1),
                                   feature_names=feat_order)
            plt.figure(figsize=(10, 4.4))
            shap.plots.waterfall(exp[0], show=False)
            plt.title(f"SHAP waterfall (sample {idx}, prob={probs[idx]:.3f})")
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
        shap.force_plot(base_value, vals, feat_vals_display, matplotlib=True, show=False,figsize=(20,5))
        plt.title(f"SHAP force, prob={probs[idx]:.3f}")
        outp = os.path.join(OUT_DIR, f"shap_force_sample_{idx}_9.3.pdf")
        plt.tight_layout()
        plt.savefig(outp, dpi=300)
        plt.close()
        print("Saved force (static fallback) to:", outp)
    except Exception as e2:
        print("Static waterfall/force failed for idx", idx, "error:", e2)

#%%读取训练好的xgboost模型
import joblib
model = joblib.load(filename="D:/project/NHANES/7.clin_pre_model/models/7.21/model_XGBoost.pkl")
#%%
import  numpy as np
name = ['Age', 'UALB', 'Pb', 'LDL-C', 'FPG', 'PLT',
       'TC', 'Cr', 'Hypertension', 'eGFR', 'UACR', 'FA',
       'FINS', 'Diastolic blood pressure', 'RBC-FA', 'Systolic blood pressure', 'Cd', 'VitB12', 'HbA1c',
       'UCR', 'RBC', '25(OH)D', 'LYM', 'TG', 'UA',
       'Fe', 'Hb', 'COT', 'PISA', 'TBIL']

model.__dict__['_feature_names_in'] = np.array(name)     # 或 object.__setattr__(model, "_feature_names_in", np.array(new_names))
model.__dict__['n_features_in_'] = len(name)             # 或 object.__setattr__(...)
# 更新 Booster
model.get_booster().feature_names = list(name)

# 验证
print("feature_names_in_:", model.feature_names_in_)

# 验证
print("feature_names_in_:", model.feature_names_in_)

#%%修改版本力图，基于7.24xgboost
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# 输出目录
OUT_DIR = "2.cad"
os.makedirs(OUT_DIR, exist_ok=True)

# XGBoost 在 models 中的键
xgb_model = model

# 确保 feat_order 与模型输入一致
#feat_order = list(feat_order)

#%% 测试集数据
df = pd.read_csv('df_all.csv')
df = df.drop(columns=['cad','chf','stk'])
X = df.drop(columns=['cvd'])
y = df['cvd']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

Xte = X_test[feat_order].reset_index(drop=True)
yte = np.asarray(y_test).reshape(-1)
#%%
# --- 1) 计算 SHAP 值（TreeExplainer）并兼容返回形式 ---
explainer = shap.TreeExplainer(xgb_model)
shap_vals_raw = explainer.shap_values(Xte)

if isinstance(shap_vals_raw, (list, tuple)):
    shap_vals = np.asarray(shap_vals_raw[1]) if len(shap_vals_raw) >= 2 else np.asarray(shap_vals_raw[0])
else:
    shap_vals = np.asarray(shap_vals_raw)  # shape: (n_samples, n_features)

# 预测概率
try:
    probs = xgb_model.predict_proba(Xte)[:, 1]
except Exception:
    try:
        sc = xgb_model.decision_function(Xte)
        probs = (sc - sc.min()) / (sc.max() - sc.min())
    except Exception:
        probs = np.zeros(len(Xte))

idx_high = int(np.argmax(probs))
idx_low = int(np.argmin(probs))
idx_med = int(np.argsort(probs)[len(probs)//2])
sample_indices = [idx_high, idx_med, idx_low]
print("Selected sample indices (high, med, low):", sample_indices)

# --- 2) 格式化显示值 ---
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

# Xte_display：所有单元格都格式化为字符串
Xte_display = Xte.copy().applymap(fmt_one)

# base value（expected value）
base_val_raw = explainer.expected_value
if isinstance(base_val_raw, (list, tuple, np.ndarray)):
    try:
        base_value = float(base_val_raw[1])  
    except Exception:
        base_value = float(base_val_raw[0])
else:
    base_value = float(base_val_raw)

# ===== 3) 为每个代表样本生成静态 waterfall（=====
import matplotlib
matplotlib.rcParams['axes.titlepad'] = 15

for idx in sample_indices:
    vals = shap_vals[idx]       
    feat_vals_raw = Xte.iloc[idx]  
    feat_vals_display = Xte_display.iloc[idx]  

    try:
        if hasattr(shap, "Explanation"):
            exp = shap.Explanation(values=vals,
                                   base_values=base_value,
                                   data=feat_vals_display.values.reshape(1, -1),
                                   feature_names=feat_order)
            plt.figure(figsize=(10, 4.4))
            shap.plots.waterfall(exp[0], show=False)
            plt.title(f"SHAP waterfall (sample {idx}, prob={probs[idx]:.3f})")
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
        shap.force_plot(base_value, vals, feat_vals_display, matplotlib=True, show=False,figsize=(20,5))
        plt.title(f"SHAP force, prob={probs[idx]:.3f}")
        outp = os.path.join(OUT_DIR, f"shap_force_sample_{idx}_f.pdf")
        plt.tight_layout()
        plt.savefig(outp, dpi=300)
        plt.close()
        print("Saved force (static fallback) to:", outp)
    except Exception as e2:
        print("Static waterfall/force failed for idx", idx, "error:", e2)

#%%修改散点图，8.31xgboost
import joblib
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# 输出目录
OUT_DIR = "1.cvd"
os.makedirs(OUT_DIR, exist_ok=True)

# 配置
n_features = len(feat_order)   
ncols = 5                
nrows = 6
fig_w_per_col = 3.0      
fig_h_per_row = 2.8    
figsize = (fig_w_per_col * ncols, fig_h_per_row * nrows)

# 绘图数据来源（使用测试集的 TOPK 特征）
X_plot_full = X_test[feat_order].copy()

max_pts = 8000
if max_pts is not None and len(X_plot_full) > max_pts:
    X_plot = X_plot_full.sample(n=max_pts, random_state=RANDOM_STATE)
else:
    X_plot = X_plot_full

# 使用训练好的 XGBoost 模型来计算 SHAP 值
model = joblib.load(filename="D:/project/NHANES/7.clin_pre_model/models/1.cvd/model_XGBoost.pkl")
xgb_model = model

explainer = shap.TreeExplainer(xgb_model)
shap_vals = explainer.shap_values(X_plot)  

if isinstance(shap_vals, list) and len(shap_vals) > 1:
    shap_vals = shap_vals[1]
shap_vals = np.array(shap_vals)

if shap_vals.shape[0] != X_plot.shape[0] and shap_vals.shape[1] == X_plot.shape[0]:
    shap_vals = shap_vals.T
if shap_vals.shape[0] != X_plot.shape[0] or shap_vals.shape[1] != X_plot.shape[1]:
    raise RuntimeError(f"shap_vals 维度不匹配：{shap_vals.shape} vs {X_plot.shape}")

use_original_scale = False  # 如果你想显示原始单位改为 True
cont_list = list(continuous_feats)

# 创建画布
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
axes = axes.flatten()

# 循环绘图
for i, feat in enumerate(feat_order):
    ax = axes[i]
    x_vals = X_plot[feat].values
    y_shap = shap_vals[:, i]

    # 原始尺度处理
    if use_original_scale and feat in cont_list:
        idx = cont_list.index(feat)
        scale = scaler.scale_[idx]
        mean = scaler.mean_[idx]
        x_plot_vals = x_vals * scale + mean
        xlabel = f"{feat} (orig)"
    else:
        x_plot_vals = x_vals
        xlabel = feat + (" (std)" if feat in cont_list else "")

    # jitter 防止竖线重叠
    std_x = np.nanstd(x_plot_vals)
    jitter_scale = (std_x if std_x > 0 else 1.0) * 1e-6
    x_jitter = x_plot_vals + np.random.normal(scale=jitter_scale, size=len(x_plot_vals))

    ax.scatter(x_jitter, y_shap, s=8, alpha=0.45, edgecolors='none')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_title(feat, fontsize=9, pad=2)
    # 在最下面一行显示 x 轴标签
    if i // ncols == nrows - 1:
        ax.set_xlabel(xlabel, fontsize=8)
    else:
        ax.set_xticklabels([], fontsize=6)
    ax.set_ylabel("SHAP", fontsize=8)

    # 自适应范围并留一点边距
    try:
        x_min, x_max = np.nanmin(x_jitter), np.nanmax(x_jitter)
        y_min, y_max = np.nanmin(y_shap), np.nanmax(y_shap)
        if x_max > x_min:
            ax.set_xlim(x_min - 0.05*(x_max-x_min), x_max + 0.05*(x_max-x_min))
        if y_max > y_min:
            ax.set_ylim(y_min - 0.05*(y_max-y_min), y_max + 0.05*(y_max-y_min))
    except:
        pass

# 隐藏多余的子图
for j in range(n_features, len(axes)):
    axes[j].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
out_pdf = os.path.join(OUT_DIR, "shap_all_features_grid.pdf")
plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Done. Saved merged figure to: {out_pdf}")