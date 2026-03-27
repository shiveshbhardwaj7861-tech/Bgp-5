
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide")
st.title("📊 Bhagalpuri Data Intelligence Dashboard (Advanced)")

file = st.file_uploader("Upload Dataset", type=["csv"])

if file:
    df = pd.read_csv(file)

    # ================= DESCRIPTIVE =================
    st.header("🔍 Descriptive Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Age Distribution")
        st.bar_chart(df['age_group'].value_counts())

    with col2:
        st.subheader("Income Distribution")
        st.bar_chart(df['income'].value_counts())

    interest_cols = [
        "interest_saree","interest_dupatta","interest_kurta",
        "interest_lelan","interest_home_decor","interest_gift"
    ]

    st.subheader("Product Interest Distribution")
    st.bar_chart(df[interest_cols].sum())

    # ================= DIAGNOSTIC =================
    st.header("🔎 Diagnostic Analysis (Charts)")

    # Barrier vs Intent
    st.subheader("Barrier vs Purchase Intent")
    cross = pd.crosstab(df['barrier'], df['purchase_intent'])
    fig1 = cross.plot(kind='bar', stacked=True).get_figure()
    st.pyplot(fig1)

    # Income vs Budget
    st.subheader("Income vs Saree Budget")
    cross2 = pd.crosstab(df['income'], df['saree_budget'])
    fig2 = cross2.plot(kind='bar').get_figure()
    st.pyplot(fig2)

    # Purchase Frequency vs Intent
    st.subheader("Purchase Frequency vs Intent")
    cross3 = pd.crosstab(df['purchase_frequency'], df['purchase_intent'])
    fig3 = cross3.plot(kind='bar', stacked=True).get_figure()
    st.pyplot(fig3)

    # Awareness vs Intent
    st.subheader("Awareness vs Purchase Intent")
    cross4 = pd.crosstab(df['awareness'], df['purchase_intent'])
    fig4 = cross4.plot(kind='bar').get_figure()
    st.pyplot(fig4)

    # ================= ML =================
    df_enc = df.copy()
    for col in df_enc.columns:
        if df_enc[col].dtype == 'object':
            df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))

    X = df_enc.drop("purchase_intent", axis=1)
    y = df_enc["purchase_intent"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Classification
    st.header("🤖 Classification")
    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1:", f1_score(y_test, y_pred, average='weighted'))

    st.subheader("Feature Importance")
    feat = pd.Series(clf.feature_importances_, index=X.columns)
    st.bar_chart(feat.sort_values(ascending=False))

    # Clustering
    st.header("🧠 Clustering")
    kmeans = KMeans(n_clusters=3)
    clusters = kmeans.fit_predict(X)
    df['cluster'] = clusters

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X)

    fig5 = plt.figure()
    plt.scatter(reduced[:,0], reduced[:,1], c=clusters)
    plt.title("Customer Segments")
    st.pyplot(fig5)

    # Regression
    st.header("💰 Regression")
    reg = RandomForestRegressor()
    reg.fit(X_train, y_train)
    preds = reg.predict(X_test)

    fig6 = plt.figure()
    plt.hist(preds)
    plt.title("Predicted Spend Distribution")
    st.pyplot(fig6)

    # Association Rules
    st.header("🔗 Association Rules")
    df_bool = df[interest_cols].applymap(lambda x: 1 if x>0 else 0)
    freq = apriori(df_bool, min_support=0.1, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1)

    if not rules.empty:
        st.dataframe(rules[['antecedents','consequents','support','confidence','lift']])
    else:
        st.write("No rules found")

    # Prediction
    st.header("🎯 Predict New Customer")
    input_data = {}
    for col in X.columns:
        input_data[col] = st.number_input(col, value=0)

    if st.button("Predict"):
        new_df = pd.DataFrame([input_data])
        pred = clf.predict(new_df)[0]
        st.success(f"Prediction: {pred}")
