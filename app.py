import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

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

st.set_page_config(page_title="NHANES 心脏病智能预测系统", layout="wide")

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
        st.subheader("1. 原始数据预览")
        st.dataframe(raw_df.head(), height=200)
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

                # ★ 关键修复：写入 session_state，供页面 ② / ③ 使用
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

    models        = st.session_state["models"]
    eval_metrics  = st.session_state["eval_metrics"]
    test_probs    = st.session_state["test_probs"]
    X_te          = st.session_state["X_te"]
    y_te          = st.session_state["y_te"]
    eval_thr      = st.session_state["train_thr"]

    st.caption(f"当前评估阈值：**{eval_thr:.2f}**（可在页面 ① 调整后重新训练）")

    st.subheader("1. 性能排名（按 AUC 降序）")
    metrics_df = pd.DataFrame(eval_metrics).round(4)
    st.dataframe(
        metrics_df.style.highlight_max(subset=["AUC", "Recall", "F1", "Accuracy", "Precision"], color="#c6efce"),
        use_container_width=True, height=380,
    )

    st.subheader("2. ROC 曲线对比")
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

    st.subheader("3. Precision-Recall 曲线对比")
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

    st.subheader("4. 混淆矩阵")
    sel_model = st.selectbox("选择要查看的模型", list(models.keys()))
    prob = test_probs[sel_model]
    y_pred = (prob >= eval_thr).astype(int)
    cm = confusion_matrix(y_te, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["无 CVD", "有 CVD"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{sel_model} 混淆矩阵（阈值={eval_thr:.2f}）")
    st.pyplot(fig)
    plt.close(fig)


# ================= 页面 3：新患者智能预测 =================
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

                # ★ 关键修复：用训练时确定的 use_feats 对齐列，防止特征错位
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
                    st.dataframe(df_input[["预测概率", "预测结果"]])

                    csv = df_input.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 下载预测结果 (CSV)",
                        data=csv,
                        file_name="预测结果.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"数据格式错误：{e}")