import os
import io
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, brier_score_loss,
    balanced_accuracy_score,
)
from risk_rules import get_risk_flags, summarize_bad, RULES, FEATURE_NAME_MAP

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 可选 plotly（动态图用）
try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ---------- 中文字体 ----------
font_path = "simhei.ttf"
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams["font.sans-serif"] = [prop.get_name()]
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_DICT = {
    "SEQN": "患者序列号",
    "CVD": "结局变量(有无心血管疾病)",
    "RIDAGEYR": "年龄 (Age)",
    "female": "性别 (Female)",
    "RIDRETH1": "种族/族裔 (Race/Ethnicity)",
    "INDFMPIR": "家庭收入贫困比 (Income-to-Poverty Ratio)",
    "SMQ020": "吸烟史 (Smoking History)",
    "SMQ040": "当前吸烟频率 (Smoking Frequency)",
    "BMXBMI": "体质指数 (BMI)",
    "Sleep_hours": "平均睡眠时长 (Sleep Hours)",
    "PA_days": "每周运动天数 (Physical Activity Days)",
    "SBP_mean": "平均收缩压 (Systolic BP)",
    "DBP_mean": "平均舒张压 (Diastolic BP)",
    "WHtR": "腰高比 (Waist-to-Height Ratio)",
    "LBXGLU": "空腹血糖 (Fasting Glucose)",
    "LBXGH": "糖化血红蛋白 (HbA1c)",
    "LBXTC": "总胆固醇 (Total Cholesterol)",
    "LBDHDD": "高密度脂蛋白 (HDL)",
    "LBDLDL": "低密度脂蛋白 (LDL)",
    "LBXTLG": "甘油三酯 (Triglycerides)",
    "LBXHSCRP": "C反应蛋白 (CRP)",
    "hypertension": "高血压史 (Hypertension)",
    "diabetes": "糖尿病史 (Diabetes)",
    "eGFR": "估算肾小球滤过率 (eGFR)",
    "SDMVPSU": "掩蔽方差伪初级抽样单元 (PSU)",
    "SDMVSTRA": "掩蔽方差分层变量 (Strata)",
    "WTMEC2YR": "2年体检样本权重 (Sample Weight)",
}


@st.cache_data(ttl=10)
def load_data():
    path = "data/nhanes_2021_2023_merged.csv"
    if not os.path.exists(path):
        path = "nhanes_2021_2023_merged.csv"
    return pd.read_csv(path)


st.sidebar.title("CVD预测风险模型")
page = st.sidebar.radio(
    "请选择功能模块",
    [
        "① 数据处理与自动训练",
        "② 模型评估与可视化",
        "③ 新患者智能预测",
        "④ 高风险人群与异常指标明细",
        "⑤ 模型性能对比（静态+动态）",
    ],
)

try:
    raw_df = load_data()
except Exception as e:
    st.error(f"❌ 未找到数据文件，请确保 `nhanes_2021_2023_merged.csv` 在当前目录。报错：{e}")
    st.stop()

META_COLS = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
CAT_COLS = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]


def compute_metrics(y_true, y_prob, thr):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    return {
        "阈值": round(float(thr), 2),
        "AUC": roc_auc_score_safe(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced_Acc": balanced_accuracy_score(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def roc_auc_score_safe(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return auc(fpr, tpr)


# ================= 页面 1：数据处理与训练 =================
if page == "① 数据处理与自动训练":
    st.title("⚙️ 数据处理与模型自动训练")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. 数据预览")
        preview_mode = st.radio("选择预览数据：", ["原始数据", "清洗后数据", "描述性统计"], horizontal=True)

        if preview_mode == "原始数据":
            df_show = raw_df.head()
            col_config = {col: st.column_config.TextColumn(help=FEATURE_DICT.get(col, "")) for col in df_show.columns}
            st.dataframe(df_show, height=250, use_container_width=True, column_config=col_config)

        elif preview_mode == "清洗后数据":
            if "processed_df" in st.session_state:
                df_show = st.session_state["processed_df"].head()
                col_config = {col: st.column_config.TextColumn(help=FEATURE_DICT.get(col, "")) for col in df_show.columns}
                st.dataframe(df_show, height=250, use_container_width=True, column_config=col_config)
            else:
                st.info("💡 清洗后的数据尚未生成，请先在右侧点击“开始训练”。")

        elif preview_mode == "描述性统计":
            if "processed_df" in st.session_state:
                df_proc = st.session_state["processed_df"]
                numeric_df = df_proc.select_dtypes(include=[np.number])
                stats_df = numeric_df.describe().T
                stats_df.columns = ["样本数", "均值", "标准差", "最小值", "25%分位数", "中位数", "75%分位数", "最大值"]
                stats_df = stats_df.reset_index().rename(columns={"index": "特征名称"})
                st.dataframe(stats_df.round(2), height=250, use_container_width=True)
            else:
                st.info("💡 清洗后的数据尚未生成，请先在右侧点击“开始训练”。")

    with col2:
        st.subheader("2. 数据处理与评估设置")
        mode = st.selectbox(
            "选择缺失值处理模式",
            ["中位数/众数填充 (推荐)", "删除缺失值", "保留缺失值", "混合处理"],
        )
        col_thr1, col_thr2 = st.columns([2, 1])
        with col_thr1:
            train_thr_slider = st.slider("模型评估判定阈值 (拖动)", 0.1, 0.9, 0.4, 0.01)
        with col_thr2:
            train_thr_input = st.number_input("直接输入阈值", 0.1, 0.9, train_thr_slider, 0.01)
        train_thr = float(train_thr_input)
        st.info(f"下调阈值可降低漏诊率（提高召回率）。当前评估阈值：{train_thr:.2f}")

    if st.button("🚀 开始清洗数据并训练 9 个模型", type="primary", use_container_width=True):
        with st.spinner("正在处理数据并训练模型中，请稍候..."):
            try:
                df = raw_df.copy()
                if "SMQ020" in df.columns and "SMQ040" in df.columns:
                    df.loc[(df["SMQ020"] == 2) & df["SMQ040"].isna(), "SMQ040"] = 3

                feats = [c for c in df.columns if c not in META_COLS]

                if mode == "删除缺失值":
                    df = df.dropna(subset=feats).reset_index(drop=True)
                elif mode == "保留缺失值":
                    pass
                elif mode == "混合处理":
                    for c in feats.copy():
                        miss_rate = df[c].isna().mean()
                        if miss_rate > 0.5:
                            df.drop(columns=[c], inplace=True)
                        elif miss_rate > 0:
                            if c in CAT_COLS:
                                df[c] = df[c].fillna(df[c].mode()[0])
                            else:
                                df[c] = df[c].fillna(df[c].median())
                else:
                    for c in feats:
                        if c in CAT_COLS:
                            df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else 0)
                        else:
                            df[c] = df[c].fillna(df[c].median())

                target = "CVD"
                use_feats = [c for c in df.columns if c not in META_COLS]
                X = df[use_feats].fillna(0)
                y = df[target]

                cat_use = [c for c in CAT_COLS if c in use_feats]
                cont_use = [c for c in use_feats if c not in CAT_COLS]

                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.2, stratify=y, random_state=42
                )

                # ★ 关键：保存测试集原始未标准化数据（含 SEQN），用于风险指标展示
                test_idx = X_te.index
                X_te_raw = df.loc[test_idx].reset_index(drop=True)
                X_te = X_te.reset_index(drop=True)
                y_te = y_te.reset_index(drop=True)

                algos = {
                    "LR": LogisticRegression(class_weight="balanced", max_iter=5000),
                    "KNN": KNeighborsClassifier(n_neighbors=11),
                    "SVM": SVC(probability=True, class_weight="balanced"),
                    "DT": DecisionTreeClassifier(class_weight="balanced", max_depth=5),
                    "RF": RandomForestClassifier(n_estimators=100, class_weight="balanced"),
                    "GBDT": GradientBoostingClassifier(n_estimators=100),
                    "NB": GaussianNB(),
                    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True),
                    "DNN": MLPClassifier(hidden_layer_sizes=(256, 128, 64, 32), max_iter=1000, early_stopping=True),
                }

                models, eval_metrics, test_probs = {}, [], {}
                progress = st.progress(0.0, text="训练中...")
                status = st.empty()

                for i, (name, clf) in enumerate(algos.items(), start=1):
                    status.info(f"正在训练 {name} ...")
                    preprocessor = ColumnTransformer([
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_use),
                        ("cont", StandardScaler(), cont_use),
                    ])
                    pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
                    pipe.fit(X_tr, y_tr)
                    models[name] = pipe

                    y_prob = pipe.predict_proba(X_te)[:, 1]
                    test_probs[name] = y_prob
                    y_pred = (y_prob >= train_thr).astype(int)

                    acc = accuracy_score(y_te, y_pred)
                    prec = precision_score(y_te, y_pred, zero_division=0)
                    rec = recall_score(y_te, y_pred, zero_division=0)
                    f1 = f1_score(y_te, y_pred, zero_division=0)
                    roc_auc = roc_auc_score_safe(y_te, y_prob)

                    eval_metrics.append({
                        "模型": name, "AUC": roc_auc, "Recall": rec,
                        "F1": f1, "Accuracy": acc, "Precision": prec,
                    })
                    progress.progress(i / len(algos), text=f"已训练 {i}/{len(algos)} 个模型")

                eval_metrics.sort(key=lambda x: (-x["Recall"], -x["AUC"]))

                # ★ 同步重排模型和预测概率字典，使下拉框/图表默认也按 Recall 排序
                ordered_names = [m["模型"] for m in eval_metrics]
                models = {k: models[k] for k in ordered_names}
                test_probs = {k: test_probs[k] for k in ordered_names}

                st.session_state["processed_df"] = df
                st.session_state["models"] = models
                st.session_state["eval_metrics"] = eval_metrics
                st.session_state["test_probs"] = test_probs
                st.session_state["X_te"] = X_te
                st.session_state["X_te_raw"] = X_te_raw
                st.session_state["y_te"] = y_te
                st.session_state["train_thr"] = train_thr
                st.session_state["use_feats"] = use_feats
                st.session_state["cat_use"] = cat_use
                st.session_state["cont_use"] = cont_use

                status.success(f"✔ 9 个模型训练完成！（评估阈值 = {train_thr:.2f}）请前往「② / ④ / ⑤」查看。")

            except Exception as e:
                st.error(f"训练失败：{e}")


# ================= 页面 2：模型评估与可视化 =================
elif page == "② 模型评估与可视化":
    st.title("📊 模型评估画廊与性能排名")

    if "models" not in st.session_state:
        st.warning("⚠️ 请先在「① 数据处理与自动训练」中完成模型训练！")
        st.stop()

    models = st.session_state["models"]
    eval_metrics = st.session_state["eval_metrics"]
    test_probs = st.session_state["test_probs"]
    X_te = st.session_state["X_te"]
    y_te = st.session_state["y_te"]
    eval_thr = st.session_state["train_thr"]
    use_feats = st.session_state["use_feats"]

    st.caption(f"当前评估阈值：**{eval_thr:.2f}**（可在页面 ① 调整后重新训练）")

    st.subheader("1. 性能排名（按 Recall 召回率降序）")
    metrics_df = pd.DataFrame(eval_metrics).sort_values("Recall", ascending=False).round(4)
    st.dataframe(
        metrics_df.style.highlight_max(subset=["AUC", "Recall", "F1", "Accuracy", "Precision"], color="#c6efce"),
        use_container_width=True, height=250,
    )

    st.divider()
    st.subheader("2. 可视化图表画廊")

    chart_type = st.selectbox("选择要查看的图表", [
        "模型ROC曲线", "多模型PR曲线", "混淆矩阵",
        "多模型预测概率小提琴图", "特征重要性对比分析", "特征投票排名图",
        "特征与心脏病关联强度", "目标变量分布", "原始数据缺失值矩阵", "特征相关性热图","模型性能排名表",
    ])
    if chart_type == "模型性能排名表":
        st.subheader("模型性能排名表")
        st.dataframe(
            metrics_df.style.highlight_max(
                subset=["AUC", "Recall", "F1", "Accuracy", "Precision"],
                color="#c6efce"
            ),
            use_container_width=True,
        )

    if chart_type == "模型ROC曲线":
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, prob in test_probs.items():
            fpr, tpr, _ = roc_curve(y_te, prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC 曲线")
        ax.legend(loc="lower right", fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "多模型PR曲线":
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, prob in test_probs.items():
            p, r, _ = precision_recall_curve(y_te, prob)
            ap = average_precision_score(y_te, prob)
            ax.plot(r, p, label=f"{name} (AP={ap:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall 曲线")
        ax.legend(loc="lower left", fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "混淆矩阵":
        sel_model = st.selectbox("选择要查看的模型", list(models.keys()))
        prob = test_probs[sel_model]
        y_pred = (prob >= eval_thr).astype(int)
        cm = confusion_matrix(y_te, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["无 CVD", "有 CVD"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{sel_model} 混淆矩阵（阈值={eval_thr:.2f}）")
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "多模型预测概率小提琴图":
        data = []
        for name, prob in test_probs.items():
            for p, y in zip(prob, y_te):
                data.append({"Model": name, "Prob": p, "Condition": "有心脏病" if y == 1 else "无心脏病"})
        df_v = pd.DataFrame(data)
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.violinplot(data=df_v, x="Model", y="Prob", hue="Condition", split=True, inner="quart",
                       palette={"无心脏病": "#4C72B0", "有心脏病": "#C44E52"}, ax=ax)
        ax.set_title("各模型预测概率分布对比")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right")
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "特征重要性对比分析":
        from sklearn.feature_selection import SelectKBest, f_classif
        X_plot = X_te[use_feats].fillna(0)
        X_scaled = StandardScaler().fit_transform(X_plot)

        f_sel = SelectKBest(f_classif, k="all").fit(X_scaled, y_te)
        f_scores = f_sel.scores_
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
        rf.fit(X_scaled, y_te)
        rf_imp = rf.feature_importances_

        f_scores_norm = f_scores / np.max(f_scores)
        rf_imp_norm = rf_imp / np.max(rf_imp)
        top_idx = np.argsort(rf_imp)[-15:]

        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = np.arange(len(top_idx))
        ax.barh(y_pos - 0.2, f_scores_norm[top_idx], 0.4, label="归一化 F 值 (线性)", color="#4C72B0")
        ax.barh(y_pos + 0.2, rf_imp_norm[top_idx], 0.4, label="随机森林重要性 (非线性)", color="#C44E52")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([use_feats[i] for i in top_idx])
        ax.set_xlabel("重要性得分 (归一化)")
        ax.set_title("Top 15 特征重要性对比评估")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "特征投票排名图":
        from sklearn.feature_selection import mutual_info_classif
        from scipy.stats import rankdata
        X_plot = X_te[use_feats].fillna(0)
        X_scaled = StandardScaler().fit_transform(X_plot)

        mi_scores = mutual_info_classif(X_scaled, y_te, random_state=42)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y_te)

        def rank_desc(s):
            return rankdata(-s, method="average")

        avg_rank = (rank_desc(mi_scores) + rank_desc(rf.feature_importances_)) / 2
        top_idx = np.argsort(avg_rank)[:15]

        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = np.arange(len(top_idx))
        ax.barh(y_pos, [len(use_feats) - avg_rank[i] for i in top_idx], color="#55A868")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([use_feats[i] for i in top_idx])
        ax.set_xlabel("综合得分 (基于排名的反向映射，越高越好)")
        ax.set_title("特征重要性综合排名 (基于互信息与随机森林)")
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "特征与心脏病关联强度":
        from scipy.stats import pointbiserialr, chi2_contingency
        df_proc = st.session_state["processed_df"]
        CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
        CONT = [c for c in df_proc.columns if c not in META_COLS and c not in CAT]

        def cramers_v(x, y):
            sub = pd.DataFrame({"x": x, "y": y}).dropna()
            ct = pd.crosstab(sub["x"], sub["y"])
            if ct.size == 0 or min(ct.shape) < 2:
                return np.nan
            return np.sqrt(chi2_contingency(ct)[0] / (ct.sum().sum() * (min(ct.shape) - 1)))

        cont_r, cat_v = {}, {}
        for col in CONT:
            sub = df_proc[[col, "CVD"]].dropna()
            if len(sub) > 10 and sub[col].nunique() > 2:
                cont_r[col] = pointbiserialr(sub["CVD"], sub[col])[0]
        for col in CAT:
            if col in df_proc.columns:
                cat_v[col] = cramers_v(df_proc[col], df_proc["CVD"])

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        s1 = pd.Series(cont_r).sort_values()
        axes[0].barh(s1.index, s1.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in s1.values])
        axes[0].set_title("连续变量 vs CVD (点二列相关)")

        s2 = pd.Series(cat_v).sort_values()
        axes[1].barh(s2.index, s2.values, color="#55A868")
        axes[1].set_title("分类变量 vs CVD (Cramér's V)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "目标变量分布":
        df_proc = st.session_state["processed_df"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        vc = df_proc["CVD"].value_counts().sort_index()
        total = len(df_proc)
        axes[0].bar(["无CVD", "有CVD"], vc.values, color=["#4C72B0", "#C44E52"])
        for i, v in enumerate(vc.values):
            axes[0].text(i, v, f"{v}\n({v / total * 100:.1f}%)", ha="center", va="bottom", fontsize=10)
        axes[0].set_title("目标变量分布")
        axes[1].pie(vc.values, labels=["无", "有"], autopct="%1.1f%%", colors=["#4C72B0", "#C44E52"])
        axes[1].set_title("比例")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "原始数据缺失值矩阵":
        sample = raw_df.drop(columns=["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"], errors="ignore").sample(
            min(1000, len(raw_df)), random_state=42
        )
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(sample.isna().T.values, aspect="auto", cmap="Greys", interpolation="nearest")
        ax.set_yticks(range(len(sample.columns)))
        ax.set_yticklabels(sample.columns, fontsize=8)
        ax.set_title("原始数据缺失值矩阵 (黑=缺失)")
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "特征相关性热图":
        df_proc = st.session_state["processed_df"]
        CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
        cont_cols = [c for c in df_proc.columns if c not in META_COLS and c not in CAT]
        corr = df_proc[cont_cols].corr(method="pearson")
        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
                    annot_kws={"size": 7}, ax=ax)
        ax.set_title("Pearson 相关系数矩阵")
        st.pyplot(fig)
        plt.close(fig)


# ================= 页面 3：患者智能预测（增强异常指标） =================
elif page == "③ 新患者智能预测":
    st.title("🩺 新患者风险智能预测")

    if "models" not in st.session_state:
        st.warning("⚠️ 请先在「① 数据处理与自动训练」中完成模型训练！")
        st.stop()

    models = st.session_state["models"]
    use_feats = st.session_state["use_feats"]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("预测设置")
        selected_model = st.selectbox("选择预测模型", list(models.keys()))
        col_thr1, col_thr2 = st.columns([2, 1])
        with col_thr1:
            pred_thr_slider = st.slider("判定阈值 (拖动)", 0.1, 0.9, 0.4, 0.01)
        with col_thr2:
            pred_thr_input = st.number_input("直接输入", 0.1, 0.9, pred_thr_slider, 0.01)
        pred_thr = float(pred_thr_input)
        st.info(f"当前使用阈值：{pred_thr:.2f}。下调阈值可降低漏诊率。")

    with col2:
        st.subheader("患者数据输入")
        uploaded_file = st.file_uploader("上传 TXT 或 CSV 数据文件", type=["txt", "csv"])

        if uploaded_file is not None:
            try:
                df_input = pd.read_csv(uploaded_file, sep=None, engine="python")
                st.write("数据预览：")
                st.dataframe(df_input.head())

                missing = [c for c in use_feats if c not in df_input.columns]
                if missing:
                    st.error(f"输入文件缺少训练所需特征列：{missing}")
                    st.stop()

                if st.button("开始预测", type="primary"):
                    model = models[selected_model]
                    X_test = df_input[use_feats].fillna(0)
                    probs = model.predict_proba(X_test)[:, 1]
                    preds = (probs >= pred_thr).astype(int)

                    df_input["预测概率"] = np.round(probs, 4)
                    df_input["预测结果"] = np.where(preds == 1, "⚠️ 高风险", "✅ 低风险")

                    # 风险指标逐人计算
                    summaries, details = [], []
                    for idx, (_, row) in enumerate(df_input.iterrows()):
                        flags = get_risk_flags(row)
                        bad = [f for f in flags if f["是否异常"]]
                        summaries.append({
                            "样本": idx + 1,
                            "预测概率": row["预测概率"],
                            "预测结果": row["预测结果"],
                            "异常项数": len(bad),
                            "主要异常指标": summarize_bad(flags),
                        })
                        details.append(flags)

                    df_input["异常项数"] = [s["异常项数"] for s in summaries]
                    df_input["异常指标摘要"] = [s["主要异常指标"] for s in summaries]

                    st.success(f"预测完成！(模型={selected_model}，阈值={pred_thr:.2f})")
                    st.dataframe(
                        pd.DataFrame(summaries),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.session_state["current_pred_df"] = df_input.copy()
                    st.session_state["current_pred_model"] = selected_model
                    st.session_state["current_pred_thr"] = pred_thr

                    st.subheader("🔍 逐样本异常指标明细（异常项已高亮）")
                    for idx, (_, row) in enumerate(df_input.iterrows()):
                        flags = details[idx]
                        n_bad = row["异常项数"]
                        with st.expander(
                            f"样本 {idx+1} | 概率={row['预测概率']:.4f} | {row['预测结果']} | 异常 {n_bad} 项",
                            expanded=(idx == 0 or row["预测结果"] == "⚠️ 高风险"),
                        ):
                            detail_df = pd.DataFrame(flags)
                            if not detail_df.empty:
                                def _hl(r):
                                    is_bad = bool(r.get("是否异常", False))
                                    return [
                                        "background-color:#ffd6d6;color:#b00020"
                                        if is_bad else ""
                                        for _ in r
                                    ]
                                cols_show = ["指标", "当前值", "正常参考", "异常标准", "严重度", "状态"]
                                st.dataframe(
                                    detail_df[cols_show].style.apply(_hl, axis=1),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                # 单独导出该患者异常指标
                                single_csv = detail_df[cols_show].to_csv(index=False).encode("utf-8-sig")
                                pid_val = (
                                    row["SEQN"]
                                    if "SEQN" in row.index and pd.notna(row.get("SEQN"))
                                    else idx + 1
                                )
                                st.download_button(
                                    label="📥 导出该患者异常指标 (CSV)",
                                    data=single_csv,
                                    file_name=f"患者_{pid_val}_异常指标.csv",
                                    mime="text/csv",
                                    key=f"dl_single_page3_{idx}_{pid_val}",
                                )
                                if n_bad > 0:
                                    st.warning("异常指标：" + summarize_bad(flags))
                            else:
                                st.success("该个体未触发明显临床异常阈值")

                    csv = df_input.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 下载预测结果与异常指标 (CSV)",
                        data=csv,
                        file_name="预测结果_含风险指标.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"数据格式错误：{e}")


# ================= 页面 4：高风险人群与异常指标明细 =================
elif page == "④ 高风险人群与异常指标明细":
    st.title("🚨 高风险人群与异常指标明细")
    st.caption("可查看测试集高风险人群，或查看页面③最新预测患者的高风险明细")

    source = st.radio(
        "数据来源",
        ["测试集数据(内置)", "最新预测患者(Tab③)"],
        horizontal=True,
    )

    if source == "测试集数据(内置)":
        if "test_probs" not in st.session_state or "X_te_raw" not in st.session_state:
            st.warning("⚠️ 请先在「① 数据处理与自动训练」中完成模型训练！")
            st.stop()

        test_probs = st.session_state["test_probs"]
        y_te = np.asarray(st.session_state["y_te"]).astype(int)
        X_te_raw = st.session_state["X_te_raw"].reset_index(drop=True)
        model_names = list(test_probs.keys())

        sel_model = st.selectbox("选择模型", model_names)
        probs = np.asarray(test_probs[sel_model])

        df_risk = X_te_raw.copy()
        df_risk["预测概率"] = probs
        df_risk["实际CVD"] = y_te
        df_risk["实际标签"] = np.where(y_te == 1, "有CVD", "无CVD")

        default_thr = float(st.session_state.get("train_thr", 0.4))
        model_label = sel_model
        filter_options = ["全部高风险", "仅真阳性(TP)", "仅假阳性(FP)", "全部测试样本"]
    else:
        if "current_pred_df" not in st.session_state:
            st.warning("⚠️ 尚未进行新患者预测，请先在「③ 新患者智能预测」完成预测！")
            st.stop()

        df_risk = st.session_state["current_pred_df"].copy()
        if "预测概率" not in df_risk.columns:
            st.error("最新预测结果缺少预测概率列")
            st.stop()

        df_risk["预测概率"] = df_risk["预测概率"].astype(float)

        if "CVD" in df_risk.columns:
            df_risk["实际CVD"] = pd.to_numeric(df_risk["CVD"], errors="coerce")
            df_risk["实际标签"] = np.where(
                df_risk["实际CVD"] == 1, "有CVD",
                np.where(df_risk["实际CVD"] == 0, "无CVD", "未知")
            )
        else:
            df_risk["实际CVD"] = np.nan
            df_risk["实际标签"] = "未知"

        default_thr = float(
            st.session_state.get("current_pred_thr", st.session_state.get("train_thr", 0.4))
        )
        model_label = st.session_state.get("current_pred_model", "最新预测模型")
        st.info(f"当前显示最新预测患者（模型：{model_label}）")
        filter_options = ["全部高风险", "全部样本"]

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        risk_thr = st.slider("高风险阈值 (prob ≥)", 0.05, 0.95, float(default_thr), 0.01)
    with c2:
        filter_mode = st.selectbox("筛选范围", filter_options)
    with c3:
        top_n = st.number_input("最多展示人数", 5, 500, 50, 5)

    records = []
    for i, row in df_risk.iterrows():
        flags = get_risk_flags(row)
        bad = [f for f in flags if f["是否异常"]]
        high_level_cnt = sum(1 for f in bad if f["严重度"] == "高")

        if "SEQN" in row.index and pd.notna(row["SEQN"]):
            seqn_val = int(row["SEQN"])
        else:
            seqn_val = i + 1

        records.append({
            "行索引": i,
            "SEQN": seqn_val,
            "预测概率": round(float(row["预测概率"]), 4),
            "实际CVD": row.get("实际CVD", np.nan),
            "实际标签": row.get("实际标签", "未知"),
            "异常项数": len(bad),
            "高危异常数": high_level_cnt,
            "异常指标摘要": summarize_bad(flags),
            "_flags": flags,
        })

    rec_df = pd.DataFrame(records)

    if filter_mode == "全部高风险":
        view_df = rec_df[rec_df["预测概率"] >= risk_thr]
    elif filter_mode == "仅真阳性(TP)":
        view_df = rec_df[(rec_df["预测概率"] >= risk_thr) & (rec_df["实际CVD"] == 1)]
    elif filter_mode == "仅假阳性(FP)":
        view_df = rec_df[(rec_df["预测概率"] >= risk_thr) & (rec_df["实际CVD"] == 0)]
    else:
        view_df = rec_df

    view_df = view_df.sort_values(["预测概率", "异常项数"], ascending=[False, False])
    high_all = rec_df[rec_df["预测概率"] >= risk_thr]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("总人数", len(rec_df))
    k2.metric(
        "判定高风险人数",
        int(len(high_all)),
        f"{(len(high_all) / len(rec_df) * 100 if len(rec_df) else 0):.1f}%",
    )
    if source == "测试集数据(内置)" and len(high_all) > 0:
        k3.metric("高风险中实际患病(PPV)", f"{(high_all['实际CVD'].mean() * 100):.1f}%")
    else:
        k3.metric("高风险中实际患病(PPV)", "未知")
    k4.metric(
        "高风险平均异常项数",
        f"{(high_all['异常项数'].mean() if len(high_all) else 0):.1f} 项",
    )

    st.subheader("📌 高风险人群最常见的异常风险指标（Top 12）")
    if len(high_all) == 0:
        st.info("当前阈值下没有高风险人员，可调低阈值查看。")
    else:
        freq_counter = {}
        for _, r in high_all.iterrows():
            for f in r["_flags"]:
                if f["是否异常"]:
                    freq_counter[f["指标"]] = freq_counter.get(f["指标"], 0) + 1

        if freq_counter:
            freq_df = pd.DataFrame([
                {
                    "风险指标": k,
                    "异常人数": v,
                    "占高风险比例(%)": round(v / len(high_all) * 100, 1),
                }
                for k, v in freq_counter.items()
            ]).sort_values("异常人数", ascending=False).head(12)

            if HAS_PLOTLY:
                fig_freq = px.bar(
                    freq_df.sort_values("异常人数"),
                    x="异常人数",
                    y="风险指标",
                    orientation="h",
                    text="占高风险比例(%)",
                    title="高风险人群中各风险指标异常频次",
                )
                fig_freq.update_layout(height=420, yaxis_title="")
                st.plotly_chart(fig_freq, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.barh(freq_df["风险指标"][::-1], freq_df["异常人数"][::-1], color="#C44E52")
                ax.set_title("高风险人群中各风险指标异常频次")
                st.pyplot(fig)
                plt.close(fig)

    st.divider()
    st.subheader(f"🔎 高风险人员名单（展示前 {min(int(top_n), len(view_df))} / 共 {len(view_df)} 人）")

    if view_df.empty:
        st.info("当前筛选条件下无记录。")
    else:
        show_rows = view_df.head(int(top_n)).reset_index(drop=True)
        for i, r in show_rows.iterrows():
            n_bad = int(r["异常项数"])
            badge = "🔴" if n_bad >= 5 else "🟠" if n_bad >= 3 else "🟡"
            title = (
                f"{badge} #{i+1:03d} | 患者ID={r['SEQN']} | 概率={r['预测概率']:.4f} "
                f"| 实际={r['实际标签']} | 异常 {n_bad} 项"
            )
            with st.expander(title, expanded=(i < 3)):
                flags = r["_flags"]
                if flags:
                    df_flags = pd.DataFrame(flags)
                    cols_show = ["指标", "当前值", "正常参考", "异常标准", "严重度", "状态"]


                    def _hl(row):
                        is_bad = bool(row.get("是否异常", False))
                        return [
                            "background-color:#ffd6d6;color:#b00020;font-weight:bold"
                            if is_bad else ""
                            for _ in row
                        ]

                    st.dataframe(
                        df_flags[cols_show].style.apply(_hl, axis=1),
                        use_container_width=True,
                        hide_index=True,
                    )
                    #  单独导出该患者异常指标
                    single_csv = df_flags[cols_show].to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 导出该患者异常指标 (CSV)",
                        data=single_csv,
                        file_name=f"患者_{r['SEQN']}_异常指标.csv",
                        mime="text/csv",
                        key=f"dl_single_page4_{source}_{i}_{r['SEQN']}",
                    )
                    if n_bad > 0:
                        st.warning("异常风险指标：" + r["异常指标摘要"])
                    else:
                        st.success("该个体未触发明显临床异常阈值")
                else:
                    st.info("原始数据中缺少可用于判定的指标列")

        export_df = view_df.drop(columns=["_flags"]).copy()
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 导出高风险人员及异常指标清单 (CSV)",
            data=csv_bytes,
            file_name=f"高风险明细_{model_label}_thr{risk_thr:.2f}.csv",
            mime="text/csv",
        )


# ================= 页面 5：模型性能对比（静态+动态） =================
elif page == "⑤ 模型性能对比（静态+动态）":
    st.title("📈 模型性能对比（静态图 + 动态交互图）")

    if "test_probs" not in st.session_state or "y_te" not in st.session_state:
        st.warning("⚠️ 请先在「① 数据处理与自动训练」中完成模型训练！")
        st.stop()

    test_probs = st.session_state["test_probs"]
    y_te = np.asarray(st.session_state["y_te"]).astype(int)
    model_names = list(test_probs.keys())
    default_thr = float(st.session_state.get("train_thr", 0.4))

    st.subheader("1. 动态阈值与模型指标总览")
    c1, c2 = st.columns([1, 2])
    with c1:
        cmp_thr = st.slider("统一评估阈值", 0.05, 0.95, default_thr, 0.01, key="cmp_thr")
    with c2:
        st.info("拖动阈值可动态重算各模型 Precision / Recall / F1 / 混淆矩阵。")

    # 动态指标表
    metric_rows = []
    for m in model_names:
        met = compute_metrics(y_te, test_probs[m], cmp_thr)
        met["模型"] = m
        metric_rows.append(met)
    metrics_full = pd.DataFrame(metric_rows).set_index("模型")
    metrics_full = metrics_full.sort_values(["Recall", "AUC"], ascending=[False, False])
    metrics_full.insert(0, "排名", range(1, len(metrics_full) + 1))
    cols_order = ["排名", "模型", "Recall", "AUC", "PR_AUC", "Precision",
                  "F1", "Accuracy", "Specificity", "Balanced_Acc", "Brier",
                  "TP", "FP", "FN", "TN", "阈值"]
    metrics_full = metrics_full[[c for c in cols_order if c in metrics_full.columns]]

    st.dataframe(
        metrics_full.style
        .highlight_max(subset=["AUC", "PR_AUC", "Accuracy", "Precision", "Recall",
                               "Specificity", "F1", "Balanced_Acc"], color="#c6efce")
        .highlight_min(subset=["Brier"], color="#c6efce")
        .format("{:.4f}", subset=["AUC", "PR_AUC", "Accuracy", "Precision", "Recall",
                                  "Specificity", "F1", "Balanced_Acc", "Brier"]),
        use_container_width=True,
    )

    tab_static, tab_dynamic = st.tabs(["🖼️ 静态对比图", "🎞️ 动态交互图"])

    # ---------------- 静态对比图 ----------------
    with tab_static:
        st.subheader("静态性能对比图（Matplotlib）")
        sc1, sc2 = st.columns([2, 2])
        with sc1:
            static_choice = st.selectbox(
                "选择静态对比图类型",
                [
                    "综合性能对比仪表板 (AUC/Recall/F1 + ROC + PR + CM)",
                    "多指标分组柱状图",
                    "多模型 ROC 曲线",
                    "多模型 PR 曲线",
                    "多模型混淆矩阵网格",
                    "模型指标雷达图",
                    "预测概率分布小提琴图",
                    "特征相关性热图",
                ],
            )
        with sc2:
            static_models = st.multiselect("选择参与对比的模型", model_names, default=model_names[:6])

        if not static_models:
            st.warning("请至少选择一个模型")
        else:
            fig = None
            if static_choice == "综合性能对比仪表板 (AUC/Recall/F1 + ROC + PR + CM)":
                fig = plt.figure(figsize=(15, 10))
                gs = fig.add_gridspec(2, 2)

                ax1 = fig.add_subplot(gs[0, 0])
                sub_m = metrics_full.loc[[m for m in static_models if m in metrics_full.index]]
                x = np.arange(len(sub_m))
                w = 0.25
                ax1.bar(x - w, sub_m["AUC"], width=w, label="AUC", color="#4C72B0")
                ax1.bar(x, sub_m["Recall"], width=w, label="Recall", color="#C44E52")
                ax1.bar(x + w, sub_m["F1"], width=w, label="F1", color="#55A868")
                ax1.set_xticks(x)
                ax1.set_xticklabels(sub_m.index, rotation=25, ha="right")
                ax1.set_ylim(0, 1.05)
                ax1.set_title("核心指标对比")
                ax1.legend(fontsize=8)
                ax1.grid(axis="y", alpha=0.3)

                ax2 = fig.add_subplot(gs[0, 1])
                for m in static_models:
                    fpr, tpr, _ = roc_curve(y_te, test_probs[m])
                    ax2.plot(fpr, tpr, lw=1.6, label=f"{m} ({auc(fpr,tpr):.3f})")
                ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
                ax2.set_title("ROC 曲线")
                ax2.set_xlabel("FPR")
                ax2.set_ylabel("TPR")
                ax2.legend(fontsize=7, loc="lower right")
                ax2.grid(alpha=0.3)

                ax3 = fig.add_subplot(gs[1, 0])
                for m in static_models:
                    p, r, _ = precision_recall_curve(y_te, test_probs[m])
                    ap = average_precision_score(y_te, test_probs[m])
                    ax3.plot(r, p, lw=1.6, label=f"{m} (AP={ap:.3f})")
                ax3.set_title("PR 曲线")
                ax3.set_xlabel("Recall")
                ax3.set_ylabel("Precision")
                ax3.legend(fontsize=7)
                ax3.grid(alpha=0.3)

                ax4 = fig.add_subplot(gs[1, 1])
                best_m = sub_m.sort_values(["Recall", "AUC"], ascending=[False, False]).index[0]
                y_pred = (np.asarray(test_probs[best_m]) >= cmp_thr).astype(int)
                cm = confusion_matrix(y_te, y_pred)
                ConfusionMatrixDisplay(cm, display_labels=["无CVD", "有CVD"]).plot(
                    ax=ax4, cmap="Blues", colorbar=False, values_format="d"
                )
                ax4.set_title(f"当前最佳模型 {best_m} 混淆矩阵 (thr={cmp_thr:.2f})")

                fig.suptitle("模型综合性能静态对比仪表板", fontsize=14, y=0.99)
                fig.tight_layout(rect=[0, 0, 1, 0.96])

            elif static_choice == "多指标分组柱状图":
                cols_plot = ["AUC", "PR_AUC", "Precision", "Recall", "Specificity", "F1", "Accuracy", "Balanced_Acc"]
                sub = metrics_full.loc[[m for m in static_models if m in metrics_full.index], cols_plot]
                fig, ax = plt.subplots(figsize=(12, 6))
                sub.plot(kind="bar", ax=ax, width=0.8)
                ax.set_ylim(0, 1.05)
                ax.set_title("各模型多指标分组对比")
                ax.set_ylabel("得分")
                ax.legend(ncol=4, fontsize=8)
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()

            elif static_choice == "多模型 ROC 曲线":
                fig, ax = plt.subplots(figsize=(8, 6))
                for m in static_models:
                    fpr, tpr, _ = roc_curve(y_te, test_probs[m])
                    ax.plot(fpr, tpr, lw=1.8, label=f"{m} (AUC={auc(fpr,tpr):.3f})")
                ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
                ax.set_title("多模型 ROC 曲线")
                ax.legend(fontsize=8, loc="lower right")
                ax.grid(alpha=0.3)
                fig.tight_layout()

            elif static_choice == "多模型 PR 曲线":
                fig, ax = plt.subplots(figsize=(8, 6))
                for m in static_models:
                    p, r, _ = precision_recall_curve(y_te, test_probs[m])
                    ap = average_precision_score(y_te, test_probs[m])
                    ax.plot(r, p, lw=1.8, label=f"{m} (AP={ap:.3f})")
                ax.set_title("多模型 PR 曲线")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                fig.tight_layout()

            elif static_choice == "多模型混淆矩阵网格":
                n = len(static_models)
                ncols = 3
                nrows = int(np.ceil(n / ncols))
                fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
                axes = np.atleast_1d(axes).flatten()
                for i, m in enumerate(static_models):
                    y_pred = (np.asarray(test_probs[m]) >= cmp_thr).astype(int)
                    cm = confusion_matrix(y_te, y_pred)
                    ConfusionMatrixDisplay(cm, display_labels=["无", "有"]).plot(
                        ax=axes[i], cmap="Blues", colorbar=False, values_format="d"
                    )
                    axes[i].set_title(f"{m}\nthr={cmp_thr:.2f}")
                for j in range(n, len(axes)):
                    axes[j].axis("off")
                fig.suptitle("多模型混淆矩阵对比", fontsize=13)
                fig.tight_layout(rect=[0, 0, 1, 0.96])

            elif static_choice == "模型指标雷达图":
                from math import pi
                cats = ["AUC", "PR_AUC", "Precision", "Recall", "Specificity", "F1", "Accuracy"]
                N = len(cats)
                angles = [n / float(N) * 2 * pi for n in range(N)]
                angles += angles[:1]
                fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
                for m in static_models:
                    vals = metrics_full.loc[m, cats].values.astype(float).tolist()
                    vals += vals[:1]
                    ax.plot(angles, vals, linewidth=1.6, label=m)
                    ax.fill(angles, vals, alpha=0.08)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(cats, fontsize=9)
                ax.set_ylim(0, 1.0)
                ax.set_title("模型多指标雷达图", pad=18)
                ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)
                fig.tight_layout()

            elif static_choice == "预测概率分布小提琴图":
                data = []
                for m in static_models:
                    for p, y in zip(test_probs[m], y_te):
                        data.append({"Model": m, "Prob": p, "Condition": "有心脏病" if y == 1 else "无心脏病"})
                df_v = pd.DataFrame(data)
                fig, ax = plt.subplots(figsize=(12, 5))
                sns.violinplot(data=df_v, x="Model", y="Prob", hue="Condition", split=True, inner="quart",
                               palette={"无心脏病": "#4C72B0", "有心脏病": "#C44E52"}, ax=ax)
                ax.set_title("各模型预测概率分布小提琴图")
                ax.set_ylim(-0.05, 1.05)
                ax.legend(loc="upper right")
                fig.tight_layout()

            elif static_choice == "特征相关性热图":
                df_proc = st.session_state["processed_df"]
                CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
                cont_cols = [c for c in df_proc.columns if c not in META_COLS and c not in CAT]
                corr = df_proc[cont_cols].corr()
                fig, ax = plt.subplots(figsize=(10, 8))
                mask = np.triu(np.ones_like(corr, dtype=bool))
                sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
                ax.set_title("特征相关性热图")
                fig.tight_layout()

            if fig is not None:
                st.pyplot(fig)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                plt.close(fig)
                st.download_button(
                    "📥 下载当前静态图 PNG",
                    data=buf.getvalue(),
                    file_name=f"模型静态对比_{static_choice[:10]}.png",
                    mime="image/png",
                )

        # 兼容读取已有本地静态评估图
        local_fig_dirs = [
            os.path.join("outputs", "figures", "07_evaluation"),
            os.path.join("gui_exports"),
        ]
        existing_pngs = []
        for d in local_fig_dirs:
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(".png"):
                        existing_pngs.append(os.path.join(d, f))
        if existing_pngs:
            with st.expander("📂 浏览已有本地静态评估图"):
                pick_png = st.selectbox("选择图片", [os.path.basename(p) for p in existing_pngs])
                full_p = [p for p in existing_pngs if os.path.basename(p) == pick_png][0]
                st.image(full_p, use_column_width=True)

    # ---------------- 动态交互图 ----------------
    with tab_dynamic:
        st.subheader("动态交互图（Plotly）")
        if not HAS_PLOTLY:
            st.warning("未安装 plotly，请执行 `pip install plotly` 后重启。")
            st.stop()

        dc1, dc2 = st.columns([2, 2])
        with dc1:
            dyn_models = st.multiselect("选择对比模型", model_names, default=model_names[:6], key="dyn_models")
        with dc2:
            dyn_type = st.selectbox(
                "选择动态图类型",
                [
                    "动态 ROC 曲线",
                    "动态 PR 曲线",
                    "动态多指标对比柱状图",
                    "动态阈值分析 (指标曲线 + 混淆矩阵)",
                    "动态预测概率分布 (小提琴/直方图)",
                ],
            )

        if not dyn_models:
            st.warning("请至少选择一个模型")
        else:
            if dyn_type == "动态 ROC 曲线":
                fig = go.Figure()
                for m in dyn_models:
                    fpr, tpr, _ = roc_curve(y_te, test_probs[m])
                    fig.add_trace(go.Scatter(
                        x=fpr, y=tpr, mode="lines",
                        name=f"{m} (AUC={auc(fpr, tpr):.4f})",
                        hovertemplate="FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra>" + m + "</extra>",
                    ))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                         line=dict(dash="dash", color="grey"), name="随机基线"))
                fig.update_layout(
                    title="动态 ROC 曲线（可缩放/悬停/点击图例隐藏模型）",
                    xaxis_title="假阳性率 FPR", yaxis_title="真阳性率 TPR",
                    height=600, legend=dict(font=dict(size=11)),
                )
                st.plotly_chart(fig, use_container_width=True)

            elif dyn_type == "动态 PR 曲线":
                fig = go.Figure()
                for m in dyn_models:
                    p, r, _ = precision_recall_curve(y_te, test_probs[m])
                    ap = average_precision_score(y_te, test_probs[m])
                    fig.add_trace(go.Scatter(
                        x=r, y=p, mode="lines",
                        name=f"{m} (AP={ap:.4f})",
                        hovertemplate="Recall=%{x:.3f}<br>Precision=%{y:.3f}<extra>" + m + "</extra>",
                    ))
                baseline = float(np.mean(y_te))
                fig.add_hline(y=baseline, line_dash="dash", line_color="grey",
                              annotation_text=f"随机基线={baseline:.3f}")
                fig.update_layout(
                    title="动态 PR 曲线",
                    xaxis_title="召回率 Recall", yaxis_title="精确率 Precision",
                    height=600,
                )
                st.plotly_chart(fig, use_container_width=True)

            elif dyn_type == "动态多指标对比柱状图":
                show_metrics = st.multiselect(
                    "选择要对比的指标",
                    ["AUC", "PR_AUC", "Accuracy", "Precision", "Recall", "Specificity", "F1", "Balanced_Acc", "Brier"],
                    default=["AUC", "Precision", "Recall", "F1", "Accuracy"],
                )
                sub = metrics_full.loc[[m for m in dyn_models if m in metrics_full.index], show_metrics].reset_index()
                long_df = sub.melt(id_vars="模型", var_name="指标", value_name="数值")
                fig = px.bar(
                    long_df, x="模型", y="数值", color="指标", barmode="group",
                    title=f"动态多指标对比（当前阈值={cmp_thr:.2f}）",
                    height=550,
                )
                fig.update_layout(yaxis_range=[0, 1.05])
                st.plotly_chart(fig, use_container_width=True)

            elif dyn_type == "动态阈值分析 (指标曲线 + 混淆矩阵)":
                sel_m = st.selectbox("选择单个模型查看阈值曲线与混淆矩阵", dyn_models)
                thr_grid = np.linspace(0.05, 0.95, 91)
                rows_t = []
                for t in thr_grid:
                    met = compute_metrics(y_te, test_probs[sel_m], t)
                    rows_t.append({
                        "阈值": t,
                        "Precision": met["Precision"],
                        "Recall": met["Recall"],
                        "F1": met["F1"],
                        "Accuracy": met["Accuracy"],
                    })
                curve_df = pd.DataFrame(rows_t)

                fig = go.Figure()
                for col_name, color in [("Precision", "#4C72B0"), ("Recall", "#C44E52"),
                                        ("F1", "#55A868"), ("Accuracy", "#8172B2")]:
                    fig.add_trace(go.Scatter(
                        x=curve_df["阈值"], y=curve_df[col_name],
                        mode="lines", name=col_name, line=dict(color=color, width=2),
                    ))
                fig.add_vline(x=cmp_thr, line_dash="dash", line_color="black",
                              annotation_text=f"当前阈值={cmp_thr:.2f}")
                fig.update_layout(
                    title=f"{sel_m} 阈值动态分析（拖动上方滑块或下方查看实时指标）",
                    xaxis_title="判定阈值", yaxis_title="指标值",
                    yaxis_range=[0, 1.05], height=480,
                )
                st.plotly_chart(fig, use_container_width=True)

                cur = compute_metrics(y_te, test_probs[sel_m], cmp_thr)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("AUC", f"{cur['AUC']:.4f}")
                c2.metric("Precision", f"{cur['Precision']:.4f}")
                c3.metric("Recall", f"{cur['Recall']:.4f}")
                c4.metric("F1", f"{cur['F1']:.4f}")
                c5.metric("Brier", f"{cur['Brier']:.4f}")

                cm = np.array([[cur["TN"], cur["FP"]], [cur["FN"], cur["TP"]]])
                fig_cm = px.imshow(
                    cm, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="预测", y="真实"),
                    x=["预测无", "预测有"], y=["真实无", "真实有"],
                )
                fig_cm.update_layout(title=f"{sel_m} 混淆矩阵 (阈值={cmp_thr:.2f})", height=380)
                st.plotly_chart(fig_cm, use_container_width=True)

            elif dyn_type == "动态预测概率分布 (小提琴/直方图)":
                plot_kind = st.radio("图类型", ["小提琴图", "直方图叠加"], horizontal=True)
                records_p = []
                for m in dyn_models:
                    for p, y in zip(test_probs[m], y_te):
                        records_p.append({
                            "模型": m, "预测概率": float(p),
                            "真实标签": "有CVD" if y == 1 else "无CVD",
                        })
                df_p = pd.DataFrame(records_p)
                if plot_kind == "小提琴图":
                    fig = px.violin(
                        df_p, x="模型", y="预测概率", color="真实标签",
                        box=True, points=False,
                        color_discrete_map={"无CVD": "#4C72B0", "有CVD": "#C44E52"},
                        title="各模型预测概率分布动态对比",
                        height=550,
                    )
                    fig.add_hline(y=cmp_thr, line_dash="dash", line_color="black",
                                  annotation_text=f"阈值={cmp_thr:.2f}")
                else:
                    fig = px.histogram(
                        df_p, x="预测概率", color="模型", facet_col="真实标签",
                        barmode="overlay", opacity=0.55, nbins=40,
                        title="预测概率分布直方图对比",
                        height=550,
                    )
                    fig.add_vline(x=cmp_thr, line_dash="dash", line_color="black")
                st.plotly_chart(fig, use_container_width=True)