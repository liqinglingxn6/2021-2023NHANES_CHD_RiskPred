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

st.set_page_config(page_title="NHANES 心脏病智能预测系统", layout="wide")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@st.cache_data(ttl=10) # 设置缓存有效期为 10 秒，10秒后自动重新读取
def load_data():
    path = "data/nhanes_2021_2023_merged.csv"
    if not os.path.exists(path):
        path = "nhanes_2021_2023_merged.csv"
    return pd.read_csv(path)


st.sidebar.title("系统导航")
page = st.sidebar.radio("请选择功能模块", ["① 数据处理与自动训练", "② 模型评估与可视化", "③ 新患者智能预测"])

try:
    raw_df = load_data()
except Exception as e:
    st.error(f"❌ 未找到数据文件，请确保 `nhanes_2021_2023_merged.csv` 在当前目录。报错：{e}")
    st.stop()

# ================= 页面 1：数据处理与训练 =================
if page == "① 数据处理与自动训练":
    st.title("⚙️ 数据处理与模型自动训练")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. 原始数据预览")
        st.dataframe(raw_df.head(), height=200)
    with col2:
        st.subheader("2. 数据处理与评估设置")
        # ★ 补上了“保留缺失值”选项
        mode = st.selectbox("选择缺失值处理模式",
                            ["中位数/众数填充 (推荐)", "删除缺失值", "保留缺失值", "混合处理"])
        # ★ 增加评估阈值滑块
        col_thr1, col_thr2 = st.columns([2, 1])
        with col_thr1:
            train_thr_slider = st.slider("模型评估判定阈值 (拖动)", 0.1, 0.9, 0.4, 0.01)
        with col_thr2:
            train_thr_input = st.number_input("直接输入阈值", 0.1, 0.9, train_thr_slider, 0.01)

        # 以输入框的数字为准，兼容滑块
        train_thr = train_thr_input
        st.info(f"下调阈值可降低漏诊率（提高召回率）。当前评估阈值：{train_thr:.2f}")

    if st.button("🚀 开始清洗数据并训练 9 个模型", type="primary", use_container_width=True):
        with st.spinner("正在处理数据并训练模型中，请稍候..."):
            df = raw_df.copy()
            meta_cols = ["SEQN", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
            cat_cols = ["female", "RIDRETH1", "SMQ020", "SMQ040", "hypertension", "diabetes"]
            feats = [c for c in df.columns if c not in meta_cols]

            if "SMQ020" in df.columns and "SMQ040" in df.columns:
                df.loc[(df["SMQ020"] == 2) & df["SMQ040"].isna(), "SMQ040"] = 3

            if mode == "删除缺失值":
                df = df.dropna(subset=feats).reset_index(drop=True)
            elif mode == "保留缺失值":
                pass  # 保留缺失值，后续用 fillna(0) 兜底
            elif mode == "混合处理":
                for c in feats.copy():
                    miss_rate = df[c].isna().mean()
                    if miss_rate > 0.5:
                        df.drop(columns=[c], inplace=True)
                    elif miss_rate > 0:
                        if c in cat_cols:
                            df[c] = df[c].fillna(df[c].mode()[0])
                        else:
                            df[c] = df[c].fillna(df[c].median())
            else:  # 中位数/众数填充
                for c in feats:
                    if c in cat_cols:
                        df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else 0)
                    else:
                        df[c] = df[c].fillna(df[c].median())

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

            for name, clf in algos.items():
                pipe = Pipeline([('pre', preprocessor), ('clf', clf)])
                pipe.fit(X_tr, y_tr)
                models[name] = pipe

                y_prob = pipe.predict_proba(X_te)[:, 1]
                test_probs[name] = y_prob
                y_pred = (y_prob >= train_thr).astype(int)  # 使用滑块阈值

                acc = accuracy_score(y_te, y_pred)
                rec = recall_score(y_te, y_pred, zero_division=0)
                f1 = f1_score(y_te, y_pred, zero_division=0)
                fpr, tpr, _ = roc_curve(y_te, y_prob)
                roc_auc = auc(fpr, tpr)

                eval_metrics.append({"模型": name, "AUC": roc_auc, "Recall": rec, "F1": f1, "Accuracy": acc})

            eval_metrics.sort(key=lambda x: x["AUC"], reverse=True)

            st.session_state['models'] = models
            st.session_state['eval_metrics'] = eval_metrics
            st.session_state['test_probs'] = test_probs
            st.session_state['y_te'] = y_te
            st.session_state['processed_df'] = df

        st.success("✅ 9 个模型训练完成！请点击左侧导航栏进入“② 模型评估与可视化”查看报告。")

# ================= 页面 2：模型评估与可视化 (保持不变，为节省篇幅省略) =================
elif page == "② 模型评估与可视化":
    pass  # 保持你原本的代码即可
    st.title("📊 模型评估画廊与性能排名")
    if 'eval_metrics' not in st.session_state:
        st.warning("⚠️ 请先在“① 数据处理与自动训练”中完成模型训练！")
        st.stop()
    # ... (代码不变，直接复制之前的) ...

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
        # 预测阈值滑块
        col_thr1, col_thr2 = st.columns([2, 1])
        with col_thr1:
            pred_thr_slider = st.slider("判定阈值 (拖动)", 0.1, 0.9, 0.4, 0.01)
        with col_thr2:
            pred_thr_input = st.number_input("直接输入", 0.1, 0.9, pred_thr_slider, 0.01)

        # 以输入框的数字为准
        pred_thr = pred_thr_input
        st.info(f"当前使用阈值：{pred_thr:.2f}。下调阈值可降低漏诊率。")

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
                    preds = (probs >= pred_thr).astype(int)  # 使用滑块阈值

                    df_input['预测概率'] = np.round(probs, 4)
                    df_input['预测结果'] = np.where(preds == 1, "⚠️ 高风险", "✅ 低风险")

                    st.success(f"预测完成！(使用阈值 {pred_thr})")
                    st.dataframe(df_input[['预测概率', '预测结果']])

                    csv = df_input.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="📥 下载预测结果 (CSV)",
                        data=csv,
                        file_name="预测结果.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"数据格式错误：{e}")