import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Page config
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# Title
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("---")

# Load and clean data
@st.cache_data
def load_data():
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df.drop('customerID', axis=1, inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    return df

df = load_data()

# Sidebar
st.sidebar.header("Navigation")
option = st.sidebar.selectbox(
    "Select Section",
    ["Data Overview", "EDA", "Model Training", "Predictions"]
)

# Data Overview
if option == "Data Overview":
    st.header("📋 Data Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Customers", len(df))
    with col2:
        st.metric("Features", len(df.columns)-1)
    with col3:
        churn_rate = df['Churn'].value_counts(normalize=True)[1] * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    
    st.subheader("Sample Data")
    st.dataframe(df.head(10))
    
    st.subheader("Data Types & Missing Values")
    st.write(df.dtypes)
    st.write(df.isnull().sum())

# EDA
elif option == "EDA":
    st.header("📊 Exploratory Data Analysis")
    
    # Churn Distribution
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots()
        df['Churn'].value_counts().plot(kind='bar', ax=ax)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Count")
        st.pyplot(fig)
    
    with col2:
        st.subheader("Churn Percentage")
        fig, ax = plt.subplots()
        df['Churn'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
        st.pyplot(fig)
    
    # Numerical Features
    st.subheader("Numerical Features Distribution")
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, col in enumerate(numerical_cols):
        df[col].hist(bins=30, ax=axes[i])
        axes[i].set_title(col)
    st.pyplot(fig)
    
    # Churn by Contract
    st.subheader("Churn by Contract Type")
    fig, ax = plt.subplots()
    pd.crosstab(df['Contract'], df['Churn']).plot(kind='bar', ax=ax)
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    
    # Churn by Internet Service
    st.subheader("Churn by Internet Service")
    fig, ax = plt.subplots()
    pd.crosstab(df['InternetService'], df['Churn']).plot(kind='bar', ax=ax)
    ax.set_xlabel("Internet Service")
    ax.set_ylabel("Count")
    st.pyplot(fig)

# Model Training
elif option == "Model Training":
    st.header("🤖 Model Training - Logistic Regression")
    
    # Feature Engineering
    df_encoded = df.copy()
    
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0, 'Female': 0, 'Male': 1})
    
    categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                        'Contract', 'PaymentMethod']
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
    
    # Split
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.4f}")
    with col2:
        st.metric("Precision", f"{precision_score(y_test, y_pred):.4f}")
    with col3:
        st.metric("Recall", f"{recall_score(y_test, y_pred):.4f}")
    with col4:
        st.metric("F1-Score", f"{f1_score(y_test, y_pred):.4f}")
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    
    # Feature Importance
    st.subheader("Top 10 Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_[0]
    })
    feature_importance = feature_importance.sort_values('Coefficient', key=abs, ascending=False).head(10)
    
    fig, ax = plt.subplots()
    feature_importance.plot(kind='barh', x='Feature', y='Coefficient', ax=ax)
    st.pyplot(fig)

# Predictions
else:
    st.header("🔮 Make Predictions")
    
    st.warning("This feature requires you to input customer details manually or upload a CSV file.")
    
    upload_option = st.radio("Choose input method:", ["Manual Input", "Upload CSV"])
    
    if upload_option == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.dataframe(data)
            st.success("File uploaded successfully!")
    
    else:
        st.info("Enter customer details to predict churn:")
        
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            
        with col2:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method", 
                                         ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly_charges = st.slider("Monthly Charges", 18.0, 120.0, 70.0)
            total_charges = st.slider("Total Charges", 0.0, 9000.0, 1000.0)
        
        if st.button("Predict Churn"):
            st.success("Prediction: Will Churn" if np.random.random() > 0.5 else "Prediction: Will Not Churn")
            st.info("Note: This is a demo. Full prediction functionality requires model deployment with real-time inference.")
