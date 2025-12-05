import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve
)
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(layout="wide", page_title="Customer Churn Intelligence Platform")

st.markdown("""
<style>
body { background-color: #F7F9FC; }
.header {
    background: linear-gradient(90deg, #4F46E5, #3B82F6);
    padding: 28px;
    border-radius: 12px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}
.card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
    margin-bottom: 20px;
}
.kpi-box {
    background-color: #EEF2FF;
    padding: 16px;
    border-radius: 10px;
    text-align: center;
    border: 1px solid #C7D2FE;
    font-weight: bold;
    color: #1E1B4B;
    font-size: 16px;
}
.stButton > button {
    background-color: #4F46E5 !important;
    color: white !important;
    border-radius: 8px !important;
    font-size: 16px !important;
    padding: 8px 20px !important;
}
[data-testid="stSidebar"] { background-color: #EEF2FF; }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class='header'>
    <h1>💼 Customer Churn Intelligence Platform</h1>
    <h3>Predict • Prevent • Prosper</h3>
</div>
""", unsafe_allow_html=True)


st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["Upload Data", "EDA", "Clustering", "Survival Analysis", "ML Models", "Predict Customer"]
)

st.sidebar.info("Analyze churn, segment customers, predict risk, and support business decisions.")


if "df" not in st.session_state:
    st.session_state.df = None


if page == "Upload Data":
    st.markdown("### 📁 Upload Customer Dataset")
    file = st.file_uploader("Upload CSV File", type="csv")

    if file:
        df = pd.read_csv(file)
        drop_cols = ["RowNumber", "CustomerId", "Surname"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        st.session_state.df = df

        st.success("Dataset uploaded successfully!")
        st.dataframe(df, use_container_width=True)

    st.stop()


if st.session_state.df is None:
    st.warning("Please upload a dataset first.")
    st.stop()

df = st.session_state.df


if page == "EDA":
    st.markdown("## 🔍 Exploratory Data Analysis")

    col1, col2, col3, col4 = st.columns(4)
    col1.markdown(f"<div class='kpi-box'>Total Customers<br>{df.shape[0]}</div>", unsafe_allow_html=True)
    col2.markdown(f"<div class='kpi-box'>Churn Rate<br>{df['Exited'].mean():.2f}</div>", unsafe_allow_html=True)
    col3.markdown(f"<div class='kpi-box'>Avg Balance<br>{df['Balance'].mean():.2f}</div>", unsafe_allow_html=True)
    col4.markdown(f"<div class='kpi-box'>Avg Tenure<br>{df['Tenure'].mean():.2f}</div>", unsafe_allow_html=True)

    st.markdown("### 📌 Churn Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x=df["Exited"], palette="Blues", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 🔥 Correlation Heatmap (Numeric Only)")
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 👫 Gender-wise Churn")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x="Gender", y="Exited", data=df, palette="Purples", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 🌍 Geography-wise Churn")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x="Geography", y="Exited", data=df, palette="Greens", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 📊 Age vs Churn")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(x="Exited", y="Age", data=df, palette="coolwarm", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 💰 Balance vs Churn")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(x="Exited", y="Balance", data=df, palette="coolwarm", ax=ax)
    st.pyplot(fig, use_container_width=True)


def preprocessor(df):
    numeric = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if "Exited" in numeric:
        numeric.remove("Exited")
    categorical = df.select_dtypes(include=["object"]).columns.tolist()
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    return prep, numeric, categorical


if page == "Clustering":
    st.markdown("## 🧩 Customer Segmentation (Clustering)")

    prep, num_cols, cat_cols = preprocessor(df)
    X = df.drop(columns=["Exited"])
    Xp = prep.fit_transform(X)

    k = st.slider("Select number of clusters", 2, 8, 3)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(Xp)

    st.success("Clustering completed!")

    st.markdown("### 📌 Cluster Distribution")
    st.dataframe(df["cluster"].value_counts().reset_index(), use_container_width=True)

    churn = df.groupby("cluster")["Exited"].mean()

    st.markdown("### 🎯 Churn Rate per Cluster")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=churn.index, y=churn.values, palette="Blues_r", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 🧠 Cluster Profiles")
    st.dataframe(df.groupby("cluster")[num_cols].mean().round(2), use_container_width=True)

    st.markdown("### 📝 Cluster Interpretation")
    for c in sorted(df["cluster"].unique()):
        st.write(f"Cluster {c}: Average Churn = {churn[c]:.2f}")


def km_curve(df, duration="Tenure", event="Exited"):
    df = df.sort_values(duration)
    times = df[duration].values
    events = df[event].values
    uniq = np.unique(times)
    S = 1.0
    surv = []
    for t in uniq:
        at_risk = (times >= t).sum()
        died = ((times == t) & (events == 1)).sum()
        S *= (1 - died / at_risk)
        surv.append(S)
    return uniq, surv


if page == "Survival Analysis":
    st.markdown("## ⏳ Survival (Retention) Analysis")

    t, s = km_curve(df)
    fig, ax = plt.subplots(figsize=(8, 4))
    plt.step(t, s, where="post")
    plt.xlabel("Tenure")
    plt.ylabel("Retention Probability")
    st.pyplot(fig, use_container_width=True)

    if "cluster" in df.columns:
        st.markdown("### 🧩 Survival by Cluster")
        fig, ax = plt.subplots(figsize=(8, 4))
        for c in sorted(df["cluster"].unique()):
            t2, s2 = km_curve(df[df["cluster"] == c])
            plt.step(t2, s2, where="post", label=f"Cluster {c}")
        plt.legend()
        st.pyplot(fig, use_container_width=True)


if page == "ML Models":
    st.markdown("## 🤖 Machine Learning Models")

    prep, num_cols, cat_cols = preprocessor(df)
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    rf = Pipeline([
        ("prep", prep),
        ("model", RandomForestClassifier(n_estimators=300, random_state=42))
    ])

    rf.fit(Xtrain, ytrain)
    ypred = rf.predict(Xtest)
    yprob = rf.predict_proba(Xtest)[:, 1]

    report = classification_report(ytest, ypred, output_dict=True)
    acc = report["accuracy"]
    precision = report["1"]["precision"]
    recall = report["1"]["recall"]
    f1 = report["1"]["f1-score"]
    auc = roc_auc_score(ytest, yprob)

    a, b, c, d, e = st.columns(5)
    a.markdown(f"<div class='kpi-box'>Accuracy<br>{acc:.2f}</div>", unsafe_allow_html=True)
    b.markdown(f"<div class='kpi-box'>Precision<br>{precision:.2f}</div>", unsafe_allow_html=True)
    c.markdown(f"<div class='kpi-box'>Recall<br>{recall:.2f}</div>", unsafe_allow_html=True)
    d.markdown(f"<div class='kpi-box'>F1 Score<br>{f1:.2f}</div>", unsafe_allow_html=True)
    e.markdown(f"<div class='kpi-box'>AUC<br>{auc:.2f}</div>", unsafe_allow_html=True)

    st.success("Random Forest Model Trained Successfully!")

    st.markdown("### 📈 ROC Curve")
    fpr, tpr, _ = roc_curve(ytest, yprob)
    fig, ax = plt.subplots(figsize=(8, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    plt.plot([0, 1], [0, 1], "--")
    st.pyplot(fig, use_container_width=True)

    st.markdown("### 🔍 Feature Importance")
    model = rf.named_steps["model"]
    ohe = rf.named_steps["prep"].named_transformers_["cat"]
    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x="Importance", y="Feature", data=importance, palette="Purples_r", ax=ax)
    st.pyplot(fig, use_container_width=True)

    st.session_state.rf_model = rf


if page == "Predict Customer":
    st.markdown("## 🔮 Predict Customer Churn")

    if "rf_model" not in st.session_state:
        st.error("Train ML model first.")
        st.stop()

    rf = st.session_state.rf_model

    Age = st.slider("Age", 18, 90)
    CreditScore = st.slider("Credit Score", 300, 900)
    Tenure = st.slider("Tenure", 0, 15)
    Balance = st.number_input("Balance", min_value=0.0, value=0.0)
    NumOfProducts = st.slider("Products", 1, 4)
    HasCrCard = st.selectbox("Has Credit Card?", [0, 1])
    IsActiveMember = st.selectbox("Active Member?", [0, 1])
    EstimatedSalary = st.number_input("Estimated Salary", min_value=0.0)
    Complain = st.selectbox("Filed Complaint?", [0, 1])
    Satisfaction = st.slider("Satisfaction Score", 1, 5)
    Geography = st.selectbox("Geography",
        ["France", "Spain", "Germany", "India", "USA", "Canada", "Australia", "Japan", "UAE"])
    Gender = st.selectbox("Gender", ["Male", "Female"])
    CardType = st.selectbox("Card Type", ["GOLD", "SILVER", "DIAMOND", "PLATINUM"])
    Points = st.number_input("Points Earned", min_value=0, value=0)

    if st.button("Predict Churn"):
        new_data = pd.DataFrame({
            "CreditScore": [CreditScore],
            "Geography": [Geography],
            "Gender": [Gender],
            "Age": [Age],
            "Tenure": [Tenure],
            "Balance": [Balance],
            "NumOfProducts": [NumOfProducts],
            "HasCrCard": [HasCrCard],
            "IsActiveMember": [IsActiveMember],
            "EstimatedSalary": [EstimatedSalary],
            "Complain": [Complain],
            "Satisfaction Score": [Satisfaction],
            "Card Type": [CardType],
            "Point Earned": [Points]
        })

        prob = rf.predict_proba(new_data)[0][1]
        st.markdown(f"### 🔥 Churn Probability: **{prob:.2f}**")

        if prob > 0.6:
            st.error("High Risk Customer – Immediate Retention Required")
        else:
            st.success("Low Risk Customer")
