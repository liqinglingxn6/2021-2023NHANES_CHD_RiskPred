import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, accuracy_score, \
    recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from scipy.stats import pointbiserialr, chi2_contingency
import os

# 设置页面宽屏模式
st.set_page_config(page_title="NHANES 心脏病智能预测系统", layout="wide")

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================= 数据加载与缓存 =================
@st.cache_data
def load_data():
    # 请确保 csv 文件在当前目录或 data 目录下
    path = "data/nhanes_2021_2023_merged.csv"
    if not os.path.exists(path):
        path = "nhanes_2021_2023_merged.csv"
    return pd.read_csv(path)


# ================= 侧边栏导航 =================
st.sidebar.title("系统导航")
page = st.sidebar.radio("请选择功能模块", ["① 数据处理与自动训练", "② 模型评估与可视化", "③ 新患者智能预测"])

# 读取数据
try:
    raw_df = load_data()
except Exception as e:
    st.error(f"❌ 未找到数据文件，请确保 `nhanes_2021_2023_merged.csv` 在当前目录。报错：{e}")
    st.stop()

# ================= 页面 1：数据处理与训练 =================
if page == "① 数据处理与自动训练":
    st.title("⚙️ 数据处理与模型自动训练")
    st.markdown("本模块将自动进行数据清洗，并一键训练 9 个主流机器学习模型。")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. 原始数据预览")
        st.dataframe(raw_df.head(), height=200)
    with col2:
        st.subheader("2. 缺失值处理选项")
        mode = st.selectbox("选择缺失值处理模式",
                            ["中位数/众数填充 (推荐)", "删除缺失值", "混合处理"])

    if st.button("🚀 开始清洗数据并训练 9 个模型", type="primary", use_container_width=True):
        with st.spinner("正在处理数据并训练模型中，请稍候..."):
            # 1. 清洗逻辑 (简化版)
            df = raw_df.copy()
            meta_cols = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
            cat_cols = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
            feats = [c for c in df.columns if c not in meta_cols]

            if "SMQ020" in df.columns and "SMQ040" in df.columns:
                df.loc[(df["SMQ020"] == 2) & df["SMQ040"].isna(), "SMQ040"] = 3

            if mode == "删除缺失值":
                df = df.dropna(subset=feats).reset_index(drop=True)
            else:
                for c in feats:
                    if c in cat_cols:
                        df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else 0)
                    else:
                        df[c] = df[c].fillna(df[c].median())

            # 2. 准备训练
            target = "CVD"
            use_feats = [c for c in df.columns if c not in meta_cols]
            X = df[use_feats].fillna(0)
            y = df[target]

            cat_use = [c for c in cat_cols if c in use_feats]
            cont_use = [c for c in use_feats if c not in cat_cols]
            preprocessor = ColumnTransformer(
                [('cat', OneHotEncoder(handle_unknown='ignore'), cat_use), ('cont', 'passthrough', cont_use)])

            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

            algos = {
                "LR": LogisticRegression(class_weight="balanced", max_iter=1000),
                "KNN": KNeighborsClassifier(n_neighbors=11),
                "SVM": SVC(probability=True, class_weight="balanced"),
                "DT": DecisionTreeClassifier(class_weight="balanced", max_depth=5),
                "RF": RandomForestClassifier(n_estimators=100, class_weight="balanced"),
                "GBDT": GradientBoostingClassifier(n_estimators=100),
                "NB": GaussianNB(),
                "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True),
                "DNN": MLPClassifier(hidden_layer_sizes=(256, 128, 64, 32), max_iter=1000, early_stopping=True)
            }

            models, eval_metrics, test_probs = {}, [], {}

            # 训练
            for name, clf in algos.items():
                pipe = Pipeline([('pre', preprocessor), ('clf', clf)])
                pipe.fit(X_tr, y_tr)
                models[name] = pipe

                y_prob = pipe.predict_proba(X_te)[:, 1]
                test_probs[name] = y_prob
                y_pred = (y_prob >= 0.4).astype(int)

                acc = accuracy_score(y_te, y_pred)
                rec = recall_score(y_te, y_pred, zero_division=0)
                f1 = f1_score(y_te, y_pred, zero_division=0)
                fpr, tpr, _ = roc_curve(y_te, y_prob)
                roc_auc = auc(fpr, tpr)

                eval_metrics.append({"模型": name, "AUC": roc_auc, "Recall": rec, "F1": f1, "Accuracy": acc})

            eval_metrics.sort(key=lambda x: x["AUC"], reverse=True)

            # 将训练结果存入 Session State 供其他页面使用
            st.session_state['models'] = models
            st.session_state['eval_metrics'] = eval_metrics
            st.session_state['test_probs'] = test_probs
            st.session_state['y_te'] = y_te
            st.session_state['processed_df'] = df

        st.success("✅ 9 个模型训练完成！请点击左侧导航栏进入“② 模型评估与可视化”查看报告。")

# ================= 页面 2：模型评估与可视化 =================
elif page == "② 模型评估与可视化":
    st.title("📊 模型评估画廊与性能排名")

    if 'eval_metrics' not in st.session_state:
        st.warning("⚠️ 请先在“① 数据处理与自动训练”中完成模型训练！")
        st.stop()

    metrics = st.session_state['eval_metrics']
    models = st.session_state['models']
    test_probs = st.session_state['test_probs']
    y_te = st.session_state['y_te']
    df_proc = st.session_state['processed_df']

    # 展示排名表格
    st.subheader("🏆 模型性能综合排名（按 AUC 降序）")
    metrics_df = pd.DataFrame(metrics)
    metrics_df.index = range(1, len(metrics_df) + 1)
    st.dataframe(metrics_df.style.highlight_max(subset=['AUC'], color='lightgreen'), use_container_width=True)

    st.divider()

    # 图表画廊
    st.subheader("🎨 可视化图表库")
    chart_type = st.selectbox("选择要查看的图表",
                              ["模型ROC曲线", "多模型PR曲线", "多模型预测概率小提琴图",
                               "最优模型混淆矩阵", "特征与心脏病关联强度", "特征相关性热图"])

    fig = None

    if chart_type == "模型ROC曲线":
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in models.keys():
            fpr, tpr, _ = roc_curve(y_te, test_probs[name])
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlabel("假阳性率");
        ax.set_ylabel("真阳性率");
        ax.set_title("9个模型 ROC 曲线");
        ax.legend();
        ax.grid(alpha=0.3)

    elif chart_type == "多模型PR曲线":
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in models.keys():
            prec, rec, _ = precision_recall_curve(y_te, test_probs[name])
            ap = average_precision_score(y_te, test_probs[name])
            ax.plot(rec, prec, lw=2, label=f"{name} (AP={ap:.3f})")
        ax.set_xlabel("召回率");
        ax.set_ylabel("精确率");
        ax.set_title("PR 曲线");
        ax.legend();
        ax.grid(alpha=0.3)

    elif chart_type == "多模型预测概率小提琴图":
        data = []
        for name in models.keys():
            for p, y in zip(test_probs[name], y_te):
                data.append({"Model": name, "Prob": p, "Condition": "有心脏病" if y == 1 else "无心脏病"})
        df_v = pd.DataFrame(data)
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.violinplot(data=df_v, x="Model", y="Prob", hue="Condition", split=True, inner="quart",
                       palette={"无心脏病": "#4C72B0", "有心脏病": "#C44E52"}, ax=ax)
        ax.set_title("预测概率分布 (按真实标签劈分)")

    elif chart_type == "最优模型混淆矩阵":
        best_model = metrics[0]['模型']
        y_pred = (test_probs[best_model] >= 0.4).astype(int)
        cm = confusion_matrix(y_te, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["无", "有"]).plot(ax=ax, cmap="Blues")
        ax.set_title(f"{best_model} 混淆矩阵 (阈值=0.4)")

    elif chart_type == "特征与心脏病关联强度":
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
        axes[0].set_title("连续变量 vs CVD 点二列相关")
        s2 = pd.Series(cat_v).sort_values()
        axes[1].barh(s2.index, s2.values, color="#55A868")
        axes[1].set_title("分类变量 vs CVD 的 Cramér's V")

    elif chart_type == "特征相关性热图":
        META = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
        CAT = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
        cont_cols = [c for c in df_proc.columns if c not in META and c not in CAT]
        corr = df_proc[cont_cols].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                    ax=ax)
        ax.set_title("Pearson 相关系数矩阵")

    if fig:
        st.pyplot(fig)

# ================= 页面 3：新患者智能预测 =================
elif page == "③ 新患者智能预测":
    st.title("🩺 新患者风险智能预测")

    if 'models' not in st.session_state:
        st.warning("⚠️ 请先在“① 数据处理与自动训练”中完成模型训练！")
        st.stop()

    models = st.session_state['models']

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("预测设置")
        selected_model = st.selectbox("选择预测模型", list(models.keys()))
        threshold = st.slider("判定阈值 (概率超过此值判定为高风险)", 0.1, 0.9, 0.4, 0.05)
        st.info(f"当前使用阈值：{threshold}。下调阈值可降低漏诊率。")

    with col2:
        st.subheader("患者数据输入")
        uploaded_file = st.file_uploader("上传 TXT 或 CSV 数据文件", type=["txt", "csv"])

        if uploaded_file is not None:
            try:
                df_input = pd.read_csv(uploaded_file)
                st.write("数据预览：")
                st.dataframe(df_input.head())

                if st.button("开始预测", type="primary"):
                    model = models[selected_model]
                    meta_cols = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
                    use_feats = [c for c in df_input.columns if c not in meta_cols]

                    X_test = df_input[use_feats].fillna(0)
                    probs = model.predict_proba(X_test)[:, 1]
                    preds = (probs >= threshold).astype(int)

                    df_input['预测概率'] = np.round(probs, 4)
                    df_input['预测结果'] = np.where(preds == 1, "⚠️ 高风险", "✅ 低风险")

                    st.success("预测完成！")
                    st.dataframe(df_input[['预测概率', '预测结果']])

                    # 提供下载按钮
                    csv = df_input.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="📥 下载预测结果 (CSV)",
                        data=csv,
                        file_name="预测结果.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"数据格式错误：{e}")