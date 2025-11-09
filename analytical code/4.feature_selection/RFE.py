#%%CVD
#数据准备
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv('df_cvd.csv')
X = df.drop(['cvd'], axis=1)
y = df['cvd']

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

#%%特征筛选 + 5 折 CV 评估
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

# 初始化存储结果的 DataFrame
selection_results = pd.DataFrame(columns=[
    'Feature',
    'Importance',  # 单次模型最后加入该特征时的重要性
    'Mean_AUC',  # K 折 CV 平均 AUC
    'Std_AUC'  # K 折 CV AUC 标准差
])

# 基模型
base_clf = RandomForestClassifier(random_state=42)

# 先用 RFE 得到特征加入顺序
rfe = RFE(estimator=base_clf, n_features_to_select=1, step=1)
rfe.fit(X_train, y_train)

# 得到每个特征的 ranking
rfe_features = (
    pd.DataFrame({
        'Feature': X_train.columns,
        'Ranking': rfe.ranking_
    })
    .sort_values('Ranking', ascending=True)
    .reset_index(drop=True)
)

# 交叉验证器
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

selected_features = []
for idx, row in rfe_features.iterrows():
    feat = row['Feature']
    selected_features.append(feat)

    # 每次只用当前选定的那些特征
    X_sub = X_train[selected_features].values
    y_sub = y_train.values

    # 在当前特征集上做 K 折 CV
    aucs = []
    for train_idx, valid_idx in skf.split(X_sub, y_sub):
        X_tr, X_val = X_sub[train_idx], X_sub[valid_idx]
        y_tr, y_val = y_sub[train_idx], y_sub[valid_idx]

        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_tr, y_tr)
        # 记录最后加入特征在该模型里的重要性
        imp = clf.feature_importances_[len(selected_features) - 1]

        y_pred = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, y_pred))

    # 保存结果：该特征的单次重要性 + CV 平均 AUC 和标准差
    selection_results.loc[len(selection_results)] = [
        feat,
        imp,
        np.mean(aucs),
        np.std(aucs)
    ]

# %% 将 Importance 列转成百分比并归一化
selection_results['Importance'] = (
                                          selection_results['Importance'] /
                                          selection_results['Importance'].sum()
                                  ) * 100

# %% 可视化
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# selection_results 已经准备好，包含 'Feature', 'Importance'
# 和 'Mean_AUC', 'Std_AUC' 三列

# 参数
n_highlight = 10  # 前 n_highlight 个要高亮
cmap = cm.get_cmap('Blues')  # 从深到浅的蓝色渐变

# 计算 bar 的颜色 — 根据 Importance 百分比映射到 [0,1]
imp_norm = (selection_results['Importance'] -
            selection_results['Importance'].min()) / (
            selection_results['Importance'].max() -
            selection_results['Importance'].min())

bar_colors = [cmap(v) for v in imp_norm]

ranks = np.arange(1, len(selection_results) + 1)

fig, ax1 = plt.subplots(figsize=(12,6))
ax2 = ax1.twinx()

# 1) 柱状图：渐变色填充
bars = ax1.bar(
    ranks,
    selection_results['Importance'],
    color=bar_colors,
    edgecolor='grey'
)

# 2) 折线图：黑色默认线+点
mean_auc = selection_results['Mean_AUC']
std_auc  = selection_results['Std_AUC']
ax2.plot(
    ranks, mean_auc,
    color='black',
    linestyle='-',
    marker='o',
    label='Mean AUC'
)
ax2.fill_between(
    ranks,
    mean_auc - std_auc,
    mean_auc + std_auc,
    alpha=0.2,
    color='black'
)

# 3) 前 n_highlight 特征折线高亮成红色
highlight_idx = np.arange(1, n_highlight+1)
ax2.plot(
    highlight_idx,
    mean_auc.iloc[:n_highlight],
    color='red',
    linestyle='-',
    marker='o',
    label=f'Top {n_highlight} AUC'
)

# 4) 坐标轴与标签
ax1.set_xlabel('Features')
ax1.set_ylabel('Feature Importance (%)')
ax2.set_ylabel('5×Cross‑Validated ROC AUC')

ax1.set_xticks(ranks)
ax1.set_xticklabels(selection_results['Feature'], rotation=90, fontsize=9)

# 5) 图例与标题
ax1.legend([],[], frameon=False)  # 隐藏左图例
ax2.legend(loc='lower right')
plt.title('Feature Contribution')

plt.tight_layout()

plt.savefig('1.cvd/rfm.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()


#%%CAD
# %% 数据准备
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv('df_cad.csv')
X = df.drop(['cad'], axis=1)
y = df['cad']

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

#%%特征筛选 + 5 折 CV 评估
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

# 初始化存储结果的 DataFrame
selection_results = pd.DataFrame(columns=[
    'Feature',
    'Importance',  # 单次模型最后加入该特征时的重要性
    'Mean_AUC',  # K 折 CV 平均 AUC
    'Std_AUC'  # K 折 CV AUC 标准差
])

# 基模型
base_clf = RandomForestClassifier(random_state=42)

# 先用 RFE 得到特征加入顺序
rfe = RFE(estimator=base_clf, n_features_to_select=1, step=1)
rfe.fit(X_train, y_train)

# 得到每个特征的 ranking（1 最后保留，数字越大越先被剔除）
rfe_features = (
    pd.DataFrame({
        'Feature': X_train.columns,
        'Ranking': rfe.ranking_
    })
    .sort_values('Ranking', ascending=True)
    .reset_index(drop=True)
)

# 交叉验证器
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

selected_features = []
for idx, row in rfe_features.iterrows():
    feat = row['Feature']
    selected_features.append(feat)

    # 每次只用当前选定的那些特征
    X_sub = X_train[selected_features].values
    y_sub = y_train.values

    # 在当前特征集上做 K 折 CV
    aucs = []
    for train_idx, valid_idx in skf.split(X_sub, y_sub):
        X_tr, X_val = X_sub[train_idx], X_sub[valid_idx]
        y_tr, y_val = y_sub[train_idx], y_sub[valid_idx]

        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_tr, y_tr)
        # 记录最后加入特征在该模型里的重要性
        imp = clf.feature_importances_[len(selected_features) - 1]

        y_pred = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, y_pred))

    # 保存结果：该特征的单次重要性 + CV 平均 AUC 和标准差
    selection_results.loc[len(selection_results)] = [
        feat,
        imp,
        np.mean(aucs),
        np.std(aucs)
    ]

# %% 将 Importance 列转成百分比并归一化
selection_results['Importance'] = (
                                          selection_results['Importance'] /
                                          selection_results['Importance'].sum()
                                  ) * 100

# %% 可视化
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 假设 selection_results 已经准备好，包含 'Feature', 'Importance'（百分比化后）
# 和 'Mean_AUC', 'Std_AUC' 三列
# 下面代码重点在可视化部分

# 参数
n_highlight = 10  # 前 n_highlight 个要高亮
cmap = cm.get_cmap('Blues')  # 从深到浅的蓝色渐变

# 计算 bar 的颜色 — 根据 Importance 百分比映射到 [0,1]
imp_norm = (selection_results['Importance'] -
            selection_results['Importance'].min()) / (
            selection_results['Importance'].max() -
            selection_results['Importance'].min())

bar_colors = [cmap(v) for v in imp_norm]

ranks = np.arange(1, len(selection_results) + 1)

fig, ax1 = plt.subplots(figsize=(12,6))
ax2 = ax1.twinx()

# 1) 柱状图：渐变色填充
bars = ax1.bar(
    ranks,
    selection_results['Importance'],
    color=bar_colors,
    edgecolor='grey'
)

# 2) 折线图：黑色默认线+点
mean_auc = selection_results['Mean_AUC']
std_auc  = selection_results['Std_AUC']
ax2.plot(
    ranks, mean_auc,
    color='black',
    linestyle='-',
    marker='o',
    label='Mean AUC'
)
ax2.fill_between(
    ranks,
    mean_auc - std_auc,
    mean_auc + std_auc,
    alpha=0.2,
    color='black'
)

# 3) 前 n_highlight 特征折线高亮成红色
highlight_idx = np.arange(1, n_highlight+1)
ax2.plot(
    highlight_idx,
    mean_auc.iloc[:n_highlight],
    color='red',
    linestyle='-',
    marker='o',
    label=f'Top {n_highlight} AUC'
)

# 4) 坐标轴与标签
ax1.set_xlabel('Features')
ax1.set_ylabel('Feature Importance (%)')
ax2.set_ylabel('Cross‑Validated ROC AUC')

ax1.set_xticks(ranks)
ax1.set_xticklabels(selection_results['Feature'], rotation=90, fontsize=9)

# 5) 图例与标题
ax1.legend([],[], frameon=False)  # 隐藏左图例
ax2.legend(loc='lower right')
plt.title(f'Feature Contribution & 5‑Fold CV AUC\n(Top {n_highlight} Features Highlighted)')

plt.tight_layout()

plt.savefig('2.cad/rfm.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()

#%%CHF
# %% 数据准备
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv('df_chf.csv')
X = df.drop(['chf'], axis=1)
y = df['chf']

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

#%%特征筛选 + 5 折 CV 评估
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

# 初始化存储结果的 DataFrame
selection_results = pd.DataFrame(columns=[
    'Feature',
    'Importance',  # 单次模型最后加入该特征时的重要性
    'Mean_AUC',  # K 折 CV 平均 AUC
    'Std_AUC'  # K 折 CV AUC 标准差
])

# 基模型
base_clf = RandomForestClassifier(random_state=42)

# 先用 RFE 得到特征加入顺序
rfe = RFE(estimator=base_clf, n_features_to_select=1, step=1)
rfe.fit(X_train, y_train)

# 得到每个特征的 ranking（1 最后保留，数字越大越先被剔除）
rfe_features = (
    pd.DataFrame({
        'Feature': X_train.columns,
        'Ranking': rfe.ranking_
    })
    .sort_values('Ranking', ascending=True)
    .reset_index(drop=True)
)

# 交叉验证器
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

selected_features = []
for idx, row in rfe_features.iterrows():
    feat = row['Feature']
    selected_features.append(feat)

    # 每次只用当前选定的那些特征
    X_sub = X_train[selected_features].values
    y_sub = y_train.values

    # 在当前特征集上做 K 折 CV
    aucs = []
    for train_idx, valid_idx in skf.split(X_sub, y_sub):
        X_tr, X_val = X_sub[train_idx], X_sub[valid_idx]
        y_tr, y_val = y_sub[train_idx], y_sub[valid_idx]

        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_tr, y_tr)
        # 记录最后加入特征在该模型里的重要性
        imp = clf.feature_importances_[len(selected_features) - 1]

        y_pred = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, y_pred))

    # 保存结果：该特征的单次重要性 + CV 平均 AUC 和标准差
    selection_results.loc[len(selection_results)] = [
        feat,
        imp,
        np.mean(aucs),
        np.std(aucs)
    ]

# %% 将 Importance 列转成百分比并归一化
selection_results['Importance'] = (
                                          selection_results['Importance'] /
                                          selection_results['Importance'].sum()
                                  ) * 100

# %% 可视化
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 假设 selection_results 已经准备好，包含 'Feature', 'Importance'（百分比化后）
# 和 'Mean_AUC', 'Std_AUC' 三列
# 下面代码重点在可视化部分

# 参数
n_highlight = 10  # 前 n_highlight 个要高亮
cmap = cm.get_cmap('Blues')  # 从深到浅的蓝色渐变

# 计算 bar 的颜色 — 根据 Importance 百分比映射到 [0,1]
imp_norm = (selection_results['Importance'] -
            selection_results['Importance'].min()) / (
            selection_results['Importance'].max() -
            selection_results['Importance'].min())

bar_colors = [cmap(v) for v in imp_norm]

ranks = np.arange(1, len(selection_results) + 1)

fig, ax1 = plt.subplots(figsize=(12,6))
ax2 = ax1.twinx()

# 1) 柱状图：渐变色填充
bars = ax1.bar(
    ranks,
    selection_results['Importance'],
    color=bar_colors,
    edgecolor='grey'
)

# 2) 折线图：黑色默认线+点
mean_auc = selection_results['Mean_AUC']
std_auc  = selection_results['Std_AUC']
ax2.plot(
    ranks, mean_auc,
    color='black',
    linestyle='-',
    marker='o',
    label='Mean AUC'
)
ax2.fill_between(
    ranks,
    mean_auc - std_auc,
    mean_auc + std_auc,
    alpha=0.2,
    color='black'
)

# 3) 前 n_highlight 特征折线高亮成红色
highlight_idx = np.arange(1, n_highlight+1)
ax2.plot(
    highlight_idx,
    mean_auc.iloc[:n_highlight],
    color='red',
    linestyle='-',
    marker='o',
    label=f'Top {n_highlight} AUC'
)

# 4) 坐标轴与标签
ax1.set_xlabel('Features')
ax1.set_ylabel('Feature Importance (%)')
ax2.set_ylabel('Cross‑Validated ROC AUC')

ax1.set_xticks(ranks)
ax1.set_xticklabels(selection_results['Feature'], rotation=90, fontsize=9)

# 5) 图例与标题
ax1.legend([],[], frameon=False)  # 隐藏左图例
ax2.legend(loc='lower right')
plt.title(f'Feature Contribution & 5‑Fold CV AUC\n(Top {n_highlight} Features Highlighted)')

plt.tight_layout()

plt.savefig('3.chf/rfm.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()

#%%STK
# %% 数据准备
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv('df_stk.csv')
X = df.drop(['stk'], axis=1)
y = df['stk']

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

#%%特征筛选 + 5 折 CV 评估
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

# 初始化存储结果的 DataFrame
selection_results = pd.DataFrame(columns=[
    'Feature',
    'Importance',  # 单次模型最后加入该特征时的重要性
    'Mean_AUC',  # K 折 CV 平均 AUC
    'Std_AUC'  # K 折 CV AUC 标准差
])

# 基模型
base_clf = RandomForestClassifier(random_state=42)

# 先用 RFE 得到特征加入顺序
rfe = RFE(estimator=base_clf, n_features_to_select=1, step=1)
rfe.fit(X_train, y_train)

# 得到每个特征的 ranking（1 最后保留，数字越大越先被剔除）
rfe_features = (
    pd.DataFrame({
        'Feature': X_train.columns,
        'Ranking': rfe.ranking_
    })
    .sort_values('Ranking', ascending=True)
    .reset_index(drop=True)
)

# 交叉验证器
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

selected_features = []
for idx, row in rfe_features.iterrows():
    feat = row['Feature']
    selected_features.append(feat)

    # 每次只用当前选定的那些特征
    X_sub = X_train[selected_features].values
    y_sub = y_train.values

    # 在当前特征集上做 K 折 CV
    aucs = []
    for train_idx, valid_idx in skf.split(X_sub, y_sub):
        X_tr, X_val = X_sub[train_idx], X_sub[valid_idx]
        y_tr, y_val = y_sub[train_idx], y_sub[valid_idx]

        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_tr, y_tr)
        # 记录最后加入特征在该模型里的重要性
        imp = clf.feature_importances_[len(selected_features) - 1]

        y_pred = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, y_pred))

    # 保存结果：该特征的单次重要性 + CV 平均 AUC 和标准差
    selection_results.loc[len(selection_results)] = [
        feat,
        imp,
        np.mean(aucs),
        np.std(aucs)
    ]

# %% 将 Importance 列转成百分比并归一化
selection_results['Importance'] = (
                                          selection_results['Importance'] /
                                          selection_results['Importance'].sum()
                                  ) * 100

# %% 可视化
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 假设 selection_results 已经准备好，包含 'Feature', 'Importance'（百分比化后）
# 和 'Mean_AUC', 'Std_AUC' 三列
# 下面代码重点在可视化部分

# 参数
n_highlight = 10  # 前 n_highlight 个要高亮
cmap = cm.get_cmap('Blues')  # 从深到浅的蓝色渐变

# 计算 bar 的颜色 — 根据 Importance 百分比映射到 [0,1]
imp_norm = (selection_results['Importance'] -
            selection_results['Importance'].min()) / (
            selection_results['Importance'].max() -
            selection_results['Importance'].min())

bar_colors = [cmap(v) for v in imp_norm]

ranks = np.arange(1, len(selection_results) + 1)

fig, ax1 = plt.subplots(figsize=(12,6))
ax2 = ax1.twinx()

# 1) 柱状图：渐变色填充
bars = ax1.bar(
    ranks,
    selection_results['Importance'],
    color=bar_colors,
    edgecolor='grey'
)

# 2) 折线图：黑色默认线+点
mean_auc = selection_results['Mean_AUC']
std_auc  = selection_results['Std_AUC']
ax2.plot(
    ranks, mean_auc,
    color='black',
    linestyle='-',
    marker='o',
    label='Mean AUC'
)
ax2.fill_between(
    ranks,
    mean_auc - std_auc,
    mean_auc + std_auc,
    alpha=0.2,
    color='black'
)

# 3) 前 n_highlight 特征折线高亮成红色
highlight_idx = np.arange(1, n_highlight+1)
ax2.plot(
    highlight_idx,
    mean_auc.iloc[:n_highlight],
    color='red',
    linestyle='-',
    marker='o',
    label=f'Top {n_highlight} AUC'
)

# 4) 坐标轴与标签
ax1.set_xlabel('Features')
ax1.set_ylabel('Feature Importance (%)')
ax2.set_ylabel('Cross‑Validated ROC AUC')

ax1.set_xticks(ranks)
ax1.set_xticklabels(selection_results['Feature'], rotation=90, fontsize=9)

# 5) 图例与标题
ax1.legend([],[], frameon=False)  # 隐藏左图例
ax2.legend(loc='lower right')
plt.title(f'Feature Contribution & 5‑Fold CV AUC\n(Top {n_highlight} Features Highlighted)')

plt.tight_layout()

plt.savefig('4.stk/rfm.pdf', format='pdf', dpi=300)  # 保存为 PDF
plt.show()