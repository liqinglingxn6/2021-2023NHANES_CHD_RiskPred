import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.font_manager as fm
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
    confusion_matrix, ConfusionMatrixDisplay
)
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
    "WTMEC2YR": "2年体检样本权重 (Sample Weight)"
}
#动态加载上传的字体文件
font_path = "simhei.ttf"
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams["font.sans-serif"] = [prop.get_name()]
else:
    # 退回默认
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@st.cache_data(ttl=10)
def load_data():
    path = "data/nhanes_2021_2023_merged.csv"
    if not os.path.exists(path):
        path = "nhanes_2021_2023_merged.csv"
    return pd.read_csv(path)


st.sidebar.title("系统导航")
page = st.sidebar.radio(
    "请选择功能模块",
    ["① 数据处理与自动训练", "② 模型评估与可视化", "③ 新患者智能预测"]
)

try:
    raw_df = load_data()
except Exception as e:
    st.error(f"❌ 未找到数据文件，请确保 `nhanes_2021_2023_merged.csv` 在当前目录。报错：{e}")
    st.stop()

META_COLS = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
CAT_COLS = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]


# ================= 页面 1：数据处理与训练 =================
if page == "① 数据处理与自动训练":
    st.title("⚙️ 数据处理与模型自动训练")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. 数据预览")
        # “描述性统计”选项
        preview_mode = st.radio("选择预览数据：", ["原始数据", "清洗后数据", "描述性统计"], horizontal=True)

        if preview_mode == "原始数据":
            df_show = raw_df.head()
            col_config = {col: st.column_config.TextColumn(help=FEATURE_DICT.get(col, "")) for col in df_show.columns}
            st.dataframe(df_show, height=250, use_container_width=True, column_config=col_config)

        elif preview_mode == "清洗后数据":
            if "processed_df" in st.session_state:
                df_show = st.session_state["processed_df"].head()
                col_config = {col: st.column_config.TextColumn(help=FEATURE_DICT.get(col, "")) for col in
                              df_show.columns}
                st.dataframe(df_show, height=250, use_container_width=True, column_config=col_config)
            else:
                st.info("💡 清洗后的数据尚未生成，请先在右侧点击“开始训练”。")

        elif preview_mode == "描述性统计":
            if "processed_df" in st.session_state:
                df_proc = st.session_state["processed_df"]
                # 提取数值型特征进行统计
                numeric_df = df_proc.select_dtypes(include=[np.number])
                stats_df = numeric_df.describe().T

                # 重命名统计指标为中文
                stats_df.columns = ["样本数", "均值", "标准差", "最小值", "25%分位数", "中位数", "75%分位数", "最大值"]

                # 把原来的 index（特征名）转为一列
                stats_df = stats_df.reset_index().rename(columns={"index": "特征名称"})

                st.dataframe(stats_df.round(2), height=250, use_container_width=True)
            else:
                st.info("💡 清洗后的数据尚未生成，请先在右侧点击“开始训练”。")
    with col2:
        st.subheader("2. 数据处理与评估设置")
        mode = st.selectbox(
            "选择缺失值处理模式",
            ["中位数/众数填充 (推荐)", "删除缺失值", "保留缺失值", "混合处理"]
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
                else:  # 中位数/众数填充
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

                algos = {
                    "LR":   LogisticRegression(class_weight="balanced", max_iter=5000),
                    "KNN":  KNeighborsClassifier(n_neighbors=11),
                    "SVM":  SVC(probability=True, class_weight="balanced"),
                    "DT":   DecisionTreeClassifier(class_weight="balanced", max_depth=5),
                    "RF":   RandomForestClassifier(n_estimators=100, class_weight="balanced"),
                    "GBDT": GradientBoostingClassifier(n_estimators=100),
                    "NB":   GaussianNB(),
                    "MLP":  MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True),
                    "DNN":  MLPClassifier(hidden_layer_sizes=(256, 128, 64, 32), max_iter=1000, early_stopping=True),
                }

                models, eval_metrics, test_probs = {}, [], {}
                progress = st.progress(0.0, text="训练中...")
                status = st.empty()

                # ★ 每个模型独立创建 preprocessor，避免状态共享污染
                for i, (name, clf) in enumerate(algos.items(), start=1):
                    status.info(f"正在训练 {name} ...")
                    preprocessor = ColumnTransformer([
                        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_use),
                        ('cont', StandardScaler(), cont_use),
                    ])
                    pipe = Pipeline([('pre', preprocessor), ('clf', clf)])
                    pipe.fit(X_tr, y_tr)
                    models[name] = pipe

                    y_prob = pipe.predict_proba(X_te)[:, 1]
                    test_probs[name] = y_prob
                    y_pred = (y_prob >= train_thr).astype(int)

                    acc = accuracy_score(y_te, y_pred)
                    prec = precision_score(y_te, y_pred, zero_division=0)
                    rec = recall_score(y_te, y_pred, zero_division=0)
                    f1 = f1_score(y_te, y_pred, zero_division=0)
                    fpr, tpr, _ = roc_curve(y_te, y_prob)
                    roc_auc = auc(fpr, tpr)

                    eval_metrics.append({
                        "模型": name, "AUC": roc_auc, "Recall": rec,
                        "F1": f1, "Accuracy": acc, "Precision": prec,
                    })
                    progress.progress(i / len(algos), text=f"已训练 {i}/{len(algos)} 个模型")

                eval_metrics.sort(key=lambda x: x["AUC"], reverse=True)

                # 写入 session_state，供页面 ② / ③ 使用
                # 把清洗后的数据存入 session_state
                st.session_state["processed_df"] = df
                st.session_state["models"] = models
                st.session_state["eval_metrics"] = eval_metrics
                st.session_state["test_probs"] = test_probs
                st.session_state["X_te"] = X_te
                st.session_state["y_te"] = y_te
                st.session_state["train_thr"] = train_thr
                st.session_state["use_feats"] = use_feats
                st.session_state["cat_use"] = cat_use
                st.session_state["cont_use"] = cont_use

                status.success(f"✔ 9 个模型训练完成！（评估阈值 = {train_thr:.2f}）请前往「② 模型评估与可视化」查看。")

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

    st.subheader("1. 性能排名（按 AUC 降序）")
    metrics_df = pd.DataFrame(eval_metrics).round(4)
    st.dataframe(
        metrics_df.style.highlight_max(subset=["AUC", "Recall", "F1", "Accuracy", "Precision"], color="#c6efce"),
        use_container_width=True, height=250,
    )

    st.divider()
    st.subheader("2. 可视化图表画廊")

    chart_type = st.selectbox("选择要查看的图表", [
        "模型ROC曲线", "多模型PR曲线", "混淆矩阵",
        "多模型预测概率小提琴图", "特征重要性对比分析", "特征投票排名图",
        "特征与心脏病关联强度", "目标变量分布", "原始数据缺失值矩阵", "特征相关性热图"
    ])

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

    # ★ 新增：多模型预测概率小提琴图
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
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_plot)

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
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_plot)

        mi_scores = mutual_info_classif(X_scaled, y_te, random_state=42)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y_te)


        def rank_desc(s):
            return rankdata(-s, method="average")


        rank_mi = rank_desc(mi_scores)
        rank_rf = rank_desc(rf.feature_importances_)
        avg_rank = (rank_mi + rank_rf) / 2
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

    # 特征与心脏病关联强度
    elif chart_type == "特征与心脏病关联强度":
        from scipy.stats import pointbiserialr, chi2_contingency

        df_proc = st.session_state["processed_df"]
        META = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
        CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
        CONT = [c for c in df_proc.columns if c not in META and c not in CAT]


        def cramers_v(x, y):
            ct = pd.crosstab(x, y)
            if ct.size == 0 or min(ct.shape) < 2: return np.nan
            return np.sqrt(chi2_contingency(ct)[0] / (ct.sum().sum() * (min(ct.shape) - 1)))


        cont_r = {col: pointbiserialr(df_proc[col], df_proc["CVD"])[0] for col in CONT if df_proc[col].nunique() > 2}
        cat_v = {col: cramers_v(df_proc[col], df_proc["CVD"]) for col in CAT if col in df_proc.columns}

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

    # 目标变量分布 (带数字标注)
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

    # 原始数据缺失值矩阵
    elif chart_type == "原始数据缺失值矩阵":
        sample = raw_df.drop(columns=["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"], errors='ignore').sample(
            min(1000, len(raw_df)), random_state=42)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(sample.isna().T.values, aspect="auto", cmap="Greys", interpolation="nearest")
        ax.set_yticks(range(len(sample.columns)))
        ax.set_yticklabels(sample.columns, fontsize=8)
        ax.set_title("原始数据缺失值矩阵 (黑=缺失)")
        st.pyplot(fig)
        plt.close(fig)

    # 特征相关性热图
    elif chart_type == "特征相关性热图":
        df_proc = st.session_state["processed_df"]
        META = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
        CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
        cont_cols = [c for c in df_proc.columns if c not in META and c not in CAT]

        corr = df_proc[cont_cols].corr(method="pearson")
        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, annot_kws={"size": 7},
                    ax=ax)
        ax.set_title("Pearson 相关系数矩阵")
        st.pyplot(fig)
        plt.close(fig)


# ================= 页面 3：患者智能预测 =================
elif page == "③ 新患者智能预测":
    st.title("🩺 新患者风险智能预测")

    if "models" not in st.session_state:
        st.warning("⚠️ 请先在「① 数据处理与自动训练」中完成模型训练！")
        st.stop()

    models    = st.session_state["models"]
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

                # 用训练时确定的 use_feats 对齐列，防止特征错位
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

                    st.success(f"预测完成！(模型={selected_model}，阈值={pred_thr:.2f})")
                    res_config = {
                        "预测概率": st.column_config.NumberColumn(format="%.4f", help="模型预测患病的绝对概率"),
                        "预测结果": st.column_config.TextColumn(help="根据设定阈值给出的定性判断")
                    }
                    st.dataframe(df_input[["预测概率", "预测结果"]], column_config=res_config, use_container_width=True)

                    csv = df_input.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 下载预测结果 (CSV)",
                        data=csv,
                        file_name="预测结果.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"数据格式错误：{e}")