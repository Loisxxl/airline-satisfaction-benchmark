from pathlib import Path
from time import perf_counter
from itertools import combinations
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import statsmodels.api as sm
from scipy.stats import f as f_distribution
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from pytorch_tabnet.tab_model import TabNetClassifier


# ==================== 路径与随机种子 ====================
ZIP_PATH   = Path(r"data/playground-series-s6e10.zip")
OUTPUT_DIR = Path(r"output")
SEED = 42
POSITIVE_LABEL = 1  # satisfaction=False，即“不满意”

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 读取与划分 ====================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as archive:
    with archive.open("train.csv") as train_csv:
        data = pd.read_csv(train_csv)
data["satisfaction"] = data["satisfaction"].map({False: 1, True: 0}).astype("int8")
train_df, rest_df = train_test_split(
    data, test_size=0.4, random_state=SEED, stratify=data["satisfaction"]
)
val_df, test_df = train_test_split(
    rest_df, test_size=0.5, random_state=SEED, stratify=rest_df["satisfaction"]
)


# ==================== 训练集基础分析图 ====================
categorical_cols = ["Class", "Customer Type", "Gender", "Type of Travel"]
level_order = {
    "Class": ["Business", "Eco", "Eco Plus"],
    "Customer Type": ["Loyal Customer", "disloyal Customer"],
    "Gender": ["Female", "Male"],
    "Type of Travel": ["Business travel", "Personal Travel"],
}
fig, ax = plt.subplots(figsize=(12.5, 7))
levels = [(col, level) for col in categorical_cols for level in level_order[col]]
colors = plt.get_cmap("tab20", len(levels))
bottom = np.zeros(len(categorical_cols))
legend_handles = []
for j, (col, level) in enumerate(levels):
    i = categorical_cols.index(col)
    proportion = (train_df.loc[train_df[col] == level, col].size / train_df[col].notna().sum())
    ax.bar(i, proportion, bottom=bottom[i], color=colors(j), edgecolor="white", linewidth=1)
    if proportion >= 0.03:
        ax.text(i, bottom[i] + proportion / 2, f"{proportion:.2%}", ha="center", va="center", fontsize=9)
    bottom[i] += proportion
    legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=colors(j), label=f"{col}: {level}"))
ax.set_xticks(range(len(categorical_cols)), categorical_cols, fontsize=10)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
ax.set_ylabel("占比", fontsize=10)
ax.yaxis.grid(True, color="white", linewidth=1.0, alpha=0.7)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
          ncol=1, frameon=False, fontsize=9, handlelength=1.2, labelspacing=0.7)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "训练集分类变量水平分布.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(15, 7))
group_centers, tick_labels, tick_positions = [], [], []
xpos, group_gap = 0, 0.8
for col in categorical_cols:
    local_positions = []
    for level in level_order[col]:
        rows = train_df.loc[train_df[col] == level, "satisfaction"]
        counts = rows.value_counts(normalize=True)
        dissatisfied, satisfied = counts.get(1, 0), counts.get(0, 0)
        ax.bar(xpos, dissatisfied, color="#e76f51", edgecolor="white", linewidth=1)
        ax.bar(xpos, satisfied, bottom=dissatisfied, color="#2a9d8f", edgecolor="white", linewidth=1)
        if dissatisfied:
            ax.text(xpos, dissatisfied / 2, f"{dissatisfied:.2%}", ha="center", va="center", fontsize=8)
        if satisfied:
            ax.text(xpos, dissatisfied + satisfied / 2, f"{satisfied:.2%}", ha="center", va="center", fontsize=8)
        tick_positions.append(xpos)
        tick_labels.append(str(level))
        local_positions.append(xpos)
        xpos += 1
    group_centers.append((np.mean(local_positions), col))
    xpos += group_gap
ax.set_xticks(tick_positions, tick_labels, rotation=90, fontsize=9)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
ax.set_ylabel("组内占比", fontsize=10)
ax.yaxis.grid(True, color="white", linewidth=1.0, alpha=0.7)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#e76f51", label="不满意"),
                   plt.Rectangle((0, 0), 1, 1, color="#2a9d8f", label="满意")],
          loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1, frameon=False,
          handlelength=1.2, labelspacing=0.8)
fig.subplots_adjust(left=0.06, right=0.88, bottom=0.30, top=0.96)
for center, label in group_centers:
    ax.text(center, -0.42, label, ha="center", va="top", transform=ax.get_xaxis_transform(),
            fontsize=10, fontweight="bold", color="#333333")
fig.savefig(OUTPUT_DIR / "分类变量满意度分布.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ==================== 回归插补、特征工程、编码 ====================
class FeaturePreprocessor:
    def fit(self, frame):
        self.departure_col = "Departure Delay in Minutes"
        self.arrival_col = "Arrival Delay in Minutes"
        self.regression_rows = frame[self.arrival_col].notna()
        regression_x = pd.DataFrame({
            "const": 1.0,
            self.departure_col: frame.loc[self.regression_rows, self.departure_col].astype(float),
        }, index=frame.index[self.regression_rows])
        regression_y = frame.loc[self.regression_rows, self.arrival_col].astype(float)
        self.delay_model = sm.OLS(regression_y, regression_x).fit()
        self.numeric_cols = None
        self.categorical_features = None
        engineered = self._engineer(frame)
        self.numeric_cols = engineered.select_dtypes(include=np.number).columns.tolist()
        self.categorical_features = [c for c in engineered.columns if c not in self.numeric_cols]
        self.transformer = ColumnTransformer(
            [("num", StandardScaler(), self.numeric_cols),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_features)],
            remainder="drop",
        )
        self.transformer.fit(engineered)
        return self

    def _engineer(self, frame):
        x = frame.drop(columns=["id", "satisfaction"], errors="ignore").copy()
        x[self.departure_col] = x[self.departure_col].astype(float).round(2)
        x[self.arrival_col] = x[self.arrival_col].astype(float).round(2)
        missing = x[self.arrival_col].isna()
        if missing.any():
            x.loc[missing, self.arrival_col] = self.delay_model.predict(
                sm.add_constant(x.loc[missing, self.departure_col].astype(float), has_constant="add")
            )
        x[self.arrival_col] = x[self.arrival_col].round(2)
        x["total delay"] = (x[self.departure_col] + x[self.arrival_col]).round(2)
        x["Delay rate"] = (x["total delay"] / x["Flight Distance"]).round(2)
        x["Travel habits"] = (
            x["Type of Travel"].astype(str) + " × " + x["Class"].astype(str) + " | " +
            x["Customer Type"].astype(str) + " × " + x["Class"].astype(str) + " | " +
            x["Customer Type"].astype(str) + " × " + x["Type of Travel"].astype(str)
        )
        return x.drop(columns=[self.departure_col, self.arrival_col])

    def transform(self, frame):
        return self.transformer.transform(self._engineer(frame)).astype(np.float32)

    def feature_names(self):
        return self.transformer.get_feature_names_out()


# 对训练集的数值变量构造相关矩阵; 构建到达时间和出发时间的回归方程，进行插值.
initial_preprocessor = FeaturePreprocessor().fit(train_df)
train_arrival_missing = int(train_df["Arrival Delay in Minutes"].isna().sum())
numeric_train = train_df.select_dtypes(include=np.number).drop(columns=["id", "satisfaction"], errors="ignore").copy()
numeric_train["Departure Delay in Minutes"] = numeric_train["Departure Delay in Minutes"].astype(float).round(2)
numeric_train["Arrival Delay in Minutes"] = numeric_train["Arrival Delay in Minutes"].astype(float).round(2)
missing_arrival = numeric_train["Arrival Delay in Minutes"].isna()
numeric_train.loc[missing_arrival, "Arrival Delay in Minutes"] = initial_preprocessor.delay_model.predict(
    sm.add_constant(numeric_train.loc[missing_arrival, "Departure Delay in Minutes"].astype(float), has_constant="add")
)
correlation_data = numeric_train.drop(columns="satisfaction", errors="ignore")
fig, ax = plt.subplots(figsize=(13, 11))
heat = sns.heatmap(
    correlation_data.corr(), annot=True, fmt=".2f", annot_kws={"fontsize": 7.5},
    cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True,
    linewidths=0.6, linecolor="white",
    cbar_kws={"shrink": 0.72, "pad": 0.02}, ax=ax,
)
heat.collections[0].colorbar.set_label("Pearson 相关系数", fontsize=10)
heat.collections[0].colorbar.ax.tick_params(labelsize=9)
ax.tick_params(axis="x", rotation=90, labelsize=9, length=0)
ax.tick_params(axis="y", rotation=0, labelsize=9, length=0)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "训练集数字变量相关矩阵.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Regression ANOVA, coefficient test, equation, and training split missing-value count.
regression = initial_preprocessor.delay_model
k = regression.params["Departure Delay in Minutes"]
b = regression.params["const"]
with open(OUTPUT_DIR / "延误插值回归摘要.txt", "w", encoding="utf-8") as f:
    f.write(f"Arrival Delay in Minutes = {k:.6f} * Departure Delay in Minutes + {b:.6f}\n\n")
    f.write(regression.summary().as_text())
ss_reg = regression.ess
ss_resid = regression.ssr
n_obs = int(regression.nobs)
df_reg, df_resid = 1, n_obs - 2
f_value = (ss_reg / df_reg) / (ss_resid / df_resid)
anova_table = pd.DataFrame({
    "sum_sq": [ss_reg, ss_resid, ss_reg + ss_resid],
    "df": [df_reg, df_resid, n_obs - 1],
    "F": [f_value, np.nan, np.nan],
    "PR(>F)": [f_distribution.sf(f_value, df_reg, df_resid), np.nan, np.nan],
}, index=["Departure Delay in Minutes", "Residual", "Total"])
anova_table.to_csv(OUTPUT_DIR / "延误插值方差分析.csv", encoding="utf-8-sig")
initial_preprocessor.delay_model.summary2().tables[1].to_csv(OUTPUT_DIR / "延误插值回归系数检验.csv")
pd.DataFrame([{"训练集Arrival Delay缺失并插值数量": train_arrival_missing}]).to_csv(
    OUTPUT_DIR / "训练集缺失插值数量.csv", index=False, encoding="utf-8-sig"
)


# ==================== 训练/验证矩阵与指标 ====================
y_train = train_df["satisfaction"].to_numpy(dtype=np.int64)
y_val = val_df["satisfaction"].to_numpy(dtype=np.int64)
y_test = test_df["satisfaction"].to_numpy(dtype=np.int64)
X_train = initial_preprocessor.transform(train_df)
X_val = initial_preprocessor.transform(val_df)
X_test = initial_preprocessor.transform(test_df)
feature_names = initial_preprocessor.feature_names()


def oversample_minority(x, y, seed=SEED):
    rng = np.random.default_rng(seed)
    class_counts = np.bincount(y)
    minority = int(np.argmin(class_counts))
    majority_count = int(class_counts.max())
    minority_idx = np.flatnonzero(y == minority)
    extra = rng.choice(minority_idx, size=majority_count - class_counts[minority], replace=True)
    indices = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(indices)
    return x[indices], y[indices]


X_train_bal, y_train_bal = oversample_minority(X_train, y_train)


def metric_values(y, probability):
    pred = (probability >= 0.5).astype(np.int64)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": recall_score(y, pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": f1_score(y, pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "auc": roc_auc_score(y, probability),
    }


def make_model(name, params):
    if name == "xgboost":
        return XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            max_depth=params["max_depth"], min_child_weight=params["min_child_weight"],
            gamma=0, subsample=1, colsample_bytree=1, reg_lambda=1, reg_alpha=0,
            scale_pos_weight=1, random_state=SEED, n_jobs=-1,
        )
    if name in ("mlp1", "mlp2"):
        return MLPClassifier(
            hidden_layer_sizes=(64,) if name == "mlp1" else (64, 32),
            learning_rate_init=params["learning_rate_init"], alpha=params["alpha"],
            batch_size=256, activation="relu", solver="adam", max_iter=200,
            early_stopping=True, n_iter_no_change=10, tol=1e-4,
            momentum=0.9, random_state=SEED,
        )
    return TabNetClassifier(
        n_d=params["n_d"], n_a=params["n_d"], n_steps=params["n_steps"],
        gamma=1.3, mask_type="sparsemax", lambda_sparse=params["lambda_sparse"],
        momentum=0.02, n_independent=2, n_shared=2, cat_idxs=[], cat_dims=[], cat_emb_dim=1,
        clip_value=None, epsilon=1e-15, seed=SEED,
        optimizer_params={"lr": params["lr"]}, verbose=0,
    )


def fit_predict(name, params, x_train, y_train, x_eval, y_eval=None, max_epochs=200):
    model = make_model(name, params)
    if name == "tabnet":
        fit_kwargs = dict(X_train=x_train, y_train=y_train, max_epochs=max_epochs,
                          batch_size=1024, virtual_batch_size=128, patience=10, drop_last=False)
        if y_eval is not None:
            fit_kwargs.update(eval_set=[(x_eval, y_eval)], eval_name=["valid"], eval_metric=["auc"])
        model.fit(**fit_kwargs)
        best_epoch = getattr(model, "best_epoch", max_epochs)
    else:
        model.fit(x_train, y_train)
        best_epoch = None
    probability = model.predict_proba(x_eval)[:, 1]
    return model, probability, best_epoch


def report_fit(name, params, x_train, y_train, x_val, y_val):
    started = perf_counter()
    model, probability, best_epoch = fit_predict(name, params, x_train, y_train, x_val, y_val)
    scores = metric_values(y_val, probability)
    result = {"model": name, **scores, "seconds": perf_counter() - started}
    print("验证集指标：", result, flush=True)
    return model, probability, best_epoch, result


# ==================== 6.1 基线模型比较 ====================
xgb_init = {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1}
mlp1_init = {"learning_rate_init": 1e-3, "alpha": 1e-4}
mlp2_init = {"learning_rate_init": 1e-3, "alpha": 1e-4}
tabnet_init = {"lr": 2e-2, "n_d": 8, "n_steps": 3, "lambda_sparse": 1e-3}

baseline_models, baseline_results = {}, []
for model_name, params in [("xgboost", xgb_init), ("mlp1", mlp1_init),
                          ("mlp2", mlp2_init), ("tabnet", tabnet_init)]:
    fitted, probability, best_epoch, result = report_fit(
        model_name, params, X_train_bal, y_train_bal, X_val, y_val
    )
    baseline_models[model_name] = {"model": fitted, "probability": probability, "best_epoch": best_epoch}
    baseline_results.append(result)
pd.DataFrame(baseline_results).to_csv(OUTPUT_DIR / "基线模型验证集指标.csv", index=False, encoding="utf-8-sig")


# ==================== 6.2 SHAP：仅特征工程后，XGBoost 与 TabNet ====================
shap_rows = []
shap_sample_idx = val_df.sample(n=500, random_state=SEED).index
val_positions = val_df.index.get_indexer(shap_sample_idx)
X_shap = X_val[val_positions]
y_shap = y_val[val_positions]
background = shap.kmeans(X_train, 50)


def save_class_shap(model_name, method_name, values):
    if isinstance(values, shap.Explanation):
        values = values.values
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1 if values.shape[2] > 1 else 0]
    for class_value, class_label in [(1, "不满意"), (0, "满意")]:
        mean_abs = np.abs(values[y_shap == class_value]).mean(axis=0)
        top = np.argsort(mean_abs)[::-1][:10]
        shap_rows.extend({"model": model_name, "method": method_name, "label": class_label,
                          "rank": rank + 1, "feature": feature_names[idx],
                          "mean_abs_shap": mean_abs[idx]} for rank, idx in enumerate(top))


def explain_in_batches(explainer, matrix, batch_size=20):
    return np.concatenate([
        np.asarray(explainer.shap_values(matrix[i:i + batch_size], nsamples="auto"))
        for i in range(0, len(matrix), batch_size)
    ], axis=0)


for model_name in ["xgboost", "tabnet"]:
    model = baseline_models[model_name]["model"]
    explainer = shap.KernelExplainer(
        lambda values: model.predict_proba(np.asarray(values, dtype=np.float32))[:, 1], background
    )
    shap_values = explain_in_batches(explainer, X_shap)
    save_class_shap(model_name, "KernelSHAP_kmeans50_dissatisfaction_output", shap_values)
    if model_name == "xgboost":
        tree_explainer = shap.TreeExplainer(model)
        tree_values = np.concatenate([
            tree_explainer(X_shap[i:i + 256]).values
            for i in range(0, len(X_shap), 256)
        ], axis=0)
        save_class_shap(model_name, "TreeSHAP", tree_values)
shap_importance = pd.DataFrame(shap_rows)
shap_importance.to_csv(OUTPUT_DIR / "SHAP特征重要性.csv", index=False, encoding="utf-8-sig")
def pretty_feature(name):
    """压缩 ColumnTransformer 生成的列名，避免长标签侵占相邻子图。"""
    if "Travel habits_" in name:
        return "出行组合（舱位×常客×目的）"
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for prefix in ("Type of Travel_", "Customer Type_", "Class_", "Gender_"):
        if name.startswith(prefix):
            name = f"{name[len(prefix):]}（{prefix.rstrip('_')}）"
    return name


for model_name, method_name in shap_importance[["model", "method"]].drop_duplicates().itertuples(index=False, name=None):
    plot_data = shap_importance[(shap_importance["model"] == model_name) &
                                (shap_importance["method"] == method_name)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, label, bar_color in zip(axes, ["不满意", "满意"], ["#e76f51", "#2a9d8f"]):
        part = plot_data[plot_data["label"] == label].sort_values("mean_abs_shap")
        ax.barh([pretty_feature(f) for f in part["feature"]], part["mean_abs_shap"],
                color=bar_color, height=0.66, edgecolor="white", linewidth=0.6)
        for row, value in enumerate(part["mean_abs_shap"]):
            ax.text(value, row, f"{value:.3f}", va="center", ha="left",
                    fontsize=8, color="#444444")
        ax.set_xlim(0, part["mean_abs_shap"].max() * 1.18)
        ax.set_title(label, fontsize=12, pad=8)
        ax.set_xlabel("平均绝对 SHAP 值", fontsize=10)
        ax.xaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=9, length=0)
        ax.tick_params(axis="x", labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.90, bottom=0.13, wspace=0.55)
    fig.savefig(OUTPUT_DIR / f"SHAP_{model_name}_{method_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ==================== 7 贪心顺序调参 ====================
XGB_GRID = {
    "learning_rate": [1e-4, 1e-3, 3e-3, 6e-3, 1e-2, 5e-2, 1e-1, 3e-1, 1],
    "max_depth": [1, 3, 6, 10, 15, 20],
    "min_child_weight": [1, 2, 5, 10, 25, 50],
    "n_estimators": [50, 100, 400, 800, 1600],
}
MLP_GRID = {
    "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    "alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
}
TABNET_GRID = {
    "lr": [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2],
    "n_d": [4, 8, 64],
    "n_steps": [1, 2, 7, 10],
    "lambda_sparse": [0, 1e-4, 1e-3, 1e-2, 1e-1],
}


def choose_with_tolerance(rows):
    candidates = rows
    for key in ["auc", "f1", "precision", "accuracy"]:
        best = max(row[key] for row in candidates)
        candidates = [row for row in candidates if row[key] >= best - 0.005]
    return candidates[0]


def greedy_scan(model_name, start_params, grid, order):
    current = start_params.copy()
    scan_rows = []
    best_epoch_for_final = 200
    for parameter in order:
        stage_rows = []
        for value in grid[parameter]:
            trial = current.copy()
            trial[parameter] = value
            _, probability, best_epoch = fit_predict(
                model_name, trial, X_train_bal, y_train_bal, X_val, y_val
            )
            row = {"model": model_name, "parameter": parameter, "value": value,
                   **metric_values(y_val, probability), "best_epoch": best_epoch}
            stage_rows.append(row)
            scan_rows.append(row)
        winner = choose_with_tolerance(stage_rows)
        current[parameter] = winner["value"]
        if model_name == "tabnet":
            best_epoch_for_final = winner["best_epoch"]
        print(f"{model_name} {parameter} -> {current[parameter]}", flush=True)
    return current, best_epoch_for_final, scan_rows


xgb_best, _, xgb_scan = greedy_scan(
    "xgboost", xgb_init, XGB_GRID,
    ["learning_rate", "max_depth", "min_child_weight", "n_estimators"],
)
mlp2_best, _, mlp_scan = greedy_scan(
    "mlp2", mlp2_init, MLP_GRID, ["learning_rate_init", "alpha"]
)
tabnet_best, tabnet_best_epoch, tabnet_scan = greedy_scan(
    "tabnet", tabnet_init, TABNET_GRID, ["lr", "n_d", "n_steps", "lambda_sparse"]
)
all_scans = xgb_scan + mlp_scan + tabnet_scan
pd.DataFrame(all_scans).to_csv(OUTPUT_DIR / "贪心参数扫描.csv", index=False, encoding="utf-8-sig")
selected_params = {"xgboost": xgb_best, "mlp2": mlp2_best,
                   "tabnet": tabnet_best, "tabnet_final_best_epoch": tabnet_best_epoch}
with open(OUTPUT_DIR / "局部相对最优参数.json", "w", encoding="utf-8") as f:
    json.dump(selected_params, f, ensure_ascii=False, indent=2)
print("局部相对最优参数：", selected_params, flush=True)


# ==================== 8 测试集泛化：训练集+验证集重训 ====================
train_val_df = pd.concat([train_df, val_df], axis=0)
final_preprocessor = FeaturePreprocessor().fit(train_val_df)
X_train_val = final_preprocessor.transform(train_val_df)
X_test_final = final_preprocessor.transform(test_df)
y_train_val = train_val_df["satisfaction"].to_numpy(dtype=np.int64)
X_train_val_bal, y_train_val_bal = oversample_minority(X_train_val, y_train_val)

final_models, test_results = {}, []
for model_name, params, epochs in [
    ("xgboost", xgb_best, 200), ("mlp2", mlp2_best, 200),
    ("tabnet", tabnet_best, tabnet_best_epoch),
]:
    final_model, probability, _ = fit_predict(
        model_name, params, X_train_val_bal, y_train_val_bal,
        X_test_final, y_eval=None, max_epochs=epochs,
    )
    result = {"model": model_name, **metric_values(y_test, probability)}
    test_results.append(result)
    final_models[model_name] = (final_model, probability)
    print("测试集指标：", result, flush=True)
pd.DataFrame(test_results).to_csv(OUTPUT_DIR / "最终测试集指标.csv", index=False, encoding="utf-8-sig")


# ==================== 8.1 DeLong 检验：测试集 AUC 两两比较 ====================
def _compute_midrank(values):
    """计算中位秩，正确处理并列得分。"""
    order = np.argsort(values)
    ordered = values[order]
    n = len(values)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and ordered[j] == ordered[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _fast_delong(pred_sorted, n_pos):
    """pred_sorted: (k, n) 每行一个模型，前 n_pos 列是正类样本。"""
    n_neg = pred_sorted.shape[1] - n_pos
    k = pred_sorted.shape[0]
    pos, neg = pred_sorted[:, :n_pos], pred_sorted[:, n_pos:]
    tx, ty, tz = np.empty((k, n_pos)), np.empty((k, n_neg)), np.empty((k, n_pos + n_neg))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(pred_sorted[r])
    aucs = tz[:, :n_pos].sum(axis=1) / n_pos / n_neg - (n_pos + 1.0) / 2.0 / n_neg
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    cov = np.cov(v01) / n_pos + np.cov(v10) / n_neg
    return aucs, cov


def delong_test(y_true, prob_a, prob_b):
    """H0: AUC_a = AUC_b（同一测试集、配对比较）。返回 auc_a, auc_b, z, p。"""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true, kind="mergesort")          # 正类排前面
    preds = np.vstack([np.asarray(prob_a), np.asarray(prob_b)])[:, order]
    aucs, cov = _fast_delong(preds, int(y_true.sum()))
    contrast = np.array([1.0, -1.0])
    var = float(contrast @ cov @ contrast)
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    return aucs[0], aucs[1], z, float(2 * norm.sf(abs(z)))


# ---- 两两比较 + Bonferroni 校正 ----
delong_rows = []
for name_a, name_b in combinations(final_models, 2):
    auc_a, auc_b, z_value, p_value = delong_test(
        y_test, final_models[name_a][1], final_models[name_b][1]
    )
    delong_rows.append({
        "model_a": name_a, "model_b": name_b,
        "auc_a": auc_a, "auc_b": auc_b, "auc_diff": auc_a - auc_b,
        "z": z_value, "p_value": p_value,
    })
delong_df = pd.DataFrame(delong_rows)
delong_df["p_bonferroni"] = np.minimum(delong_df["p_value"] * len(delong_df), 1.0)
delong_df["显著(α=0.05)"] = delong_df["p_bonferroni"] < 0.05
delong_df.to_csv(OUTPUT_DIR / "DeLong检验_测试集AUC两两比较.csv", index=False, encoding="utf-8-sig")
print(delong_df.to_string(index=False), flush=True)


fig, ax = plt.subplots(figsize=(7.2, 7.2))
for model_name, (_, probability) in final_models.items():
    fpr, tpr, _ = roc_curve(y_test, probability, pos_label=POSITIVE_LABEL)
    auc_value = roc_auc_score(y_test, probability)
    ax.plot(fpr, tpr, linewidth=2, label=f"{model_name}（AUC = {auc_value:.3f}）")
ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.2, label="随机猜测")
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.01)
ax.set_aspect("equal")
ax.set_xlabel("假阳性率 FPR", fontsize=11)
ax.set_ylabel("真正率 TPR", fontsize=11)
ax.grid(True, color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "测试集ROC曲线.png", dpi=150, bbox_inches="tight")
plt.close(fig)