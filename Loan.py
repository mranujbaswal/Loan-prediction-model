import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

st.title("Loan Approval Prediction App")

# Load data
data = pd.read_csv("Loan_status.csv")
data = data.drop('Loan_ID', axis=1)
data['Dependents'] = data['Dependents'].replace('3+', '3')
data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0}).fillna(1)
data['Married'] = data['Married'].map({'Yes': 1, 'No': 0}).fillna(0)
data['Self_Employed'] = data['Self_Employed'].map({'Yes': 1, 'No': 0}).fillna(0)
data['Education'] = data['Education'].map({'Graduate': 1, 'Not Graduate': 0})
data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Preprocessing pipelines
numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_features = ['Dependents', 'Credit_History', 'Property_Area']
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42))
])

model.fit(X, y)

st.subheader("Enter Applicant Details")

# Input fields
Gender = st.selectbox("Gender", ['Male', 'Female'])
Married = st.selectbox("Married", ['Yes', 'No'])
Dependents = st.selectbox("Dependents", ['0', '1', '2', '3'])
Education = st.selectbox("Education", ['Graduate', 'Not Graduate'])
Self_Employed = st.selectbox("Self Employed", ['Yes', 'No'])
ApplicantIncome = st.number_input("Applicant Income", min_value=0, value=5000)
CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0, value=2000)
LoanAmount = st.number_input("Loan Amount", min_value=0, value=150)
Loan_Amount_Term = st.number_input("Loan Term (in days)", min_value=0, value=360)
Credit_History = st.selectbox("Credit History", [1.0, 0.0])
Property_Area = st.selectbox("Property Area", ['Urban', 'Semiurban', 'Rural'])

if st.button("Predict"):
    input_data = pd.DataFrame({
        'Gender': [1 if Gender == 'Male' else 0],
        'Married': [1 if Married == 'Yes' else 0],
        'Dependents': [Dependents],
        'Education': [1 if Education == 'Graduate' else 0],
        'Self_Employed': [1 if Self_Employed == 'Yes' else 0],
        'ApplicantIncome': [ApplicantIncome],
        'CoapplicantIncome': [CoapplicantIncome],
        'LoanAmount': [LoanAmount],
        'Loan_Amount_Term': [Loan_Amount_Term],
        'Credit_History': [Credit_History],
        'Property_Area': [Property_Area]
    })

    prediction = model.predict(input_data)
    result = "Approved" if prediction[0] == 1 else "Not Approved"

    st.success(f"Loan Application Status: {result}")
