import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

TARGET = "median_house_value"

st.title("Housing Regression Model Demo")

@st.cache_data
def load_data():
    if not os.path.exists("data/housing.csv"):
        st.error("data/housing.csv not found. Run: python -m src.load_data")
        return None
    return pd.read_csv("data/housing.csv")

@st.cache_resource
def load_model():
    if os.path.exists("model/model.joblib"):
        return joblib.load("model/model.joblib")
    st.error("Model not found. Run: python -m src.train")
    return None

df = load_data()

if df is not None:
    st.subheader("Dataset preview")
    st.write(df.head())

    st.subheader("Target distribution")
    fig, ax = plt.subplots()
    sns.histplot(df[TARGET], bins=40, ax=ax)
    st.pyplot(fig)

model = load_model()

if model and df is not None:
    st.subheader("Predict")
    X = df.drop(columns=[TARGET])

    inputs = {}
    cols = st.columns(3)
    for i, col in enumerate(X.columns):
        inputs[col] = cols[i % 3].number_input(col, value=float(df[col].median()))

    if st.button("Predict"):
        row = pd.DataFrame([inputs])
        pred = model.predict(row)[0]
        st.success(f"Predicted house value: {pred:,.2f}")
