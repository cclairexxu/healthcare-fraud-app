import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import qrcode

# Train the model once
@st.cache_resource
def train_model():
    data = pd.read_csv("healthcare_fraud_detection.csv").drop_duplicates()

    data["Insurance_Type"] = data["Insurance_Type"].fillna("Unknown")
    data["Provider_Specialty"] = data["Provider_Specialty"].fillna("Unknown")

    # Remove ID, date, and potential data leakage variables
    data = data.drop(
        columns=[
            "Claim_ID", "Provider_ID", "Claim_Submission_Date",
            "Claim_Status", "Approved_Amount"
        ]
    )

    # Separate predictors and target
    y = data["Is_Fraud"]
    X = data.drop(columns=["Is_Fraud"])

    # Prepare categorical variables
    X["Procedure_Code"] = X["Procedure_Code"].astype(str)
    X = pd.get_dummies(X, drop_first=True)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fill missing values
    median_visits = X_train["Prior_Visits_12m"].median()
    X_train["Prior_Visits_12m"] = X_train["Prior_Visits_12m"].fillna(median_visits)

    # Train the Decision Tree model
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    return model, list(X_train.columns)


# Train the model
model, model_columns = train_model()

# Create the app title
st.title("Healthcare Insurance Fraud Detection")

st.write(
    "Enter healthcare claim information below "
    "to predict whether a claim may be fraudulent."
)

# Create input fields

st.header("Patient Information")

patient_age = st.number_input("Patient Age", min_value=1, max_value=95, value=40)

patient_gender = st.selectbox(
    "Patient Gender", ["Female", "Male"]
)

patient_state = st.selectbox(
    "Patient State", ["CA", "FL", "GA", "IL", "NY", "OH", "PA", "TX"]
)

st.header("Claim Information")

claim_amount = st.number_input(
    "Claim Amount ($)", min_value=0.0, value=500.0
)

procedure_code = st.selectbox(
    "Procedure Code",
    [36415, 71046, 80053, 85025, 87086, 93000, 97110, 99213, 99214]
)

diagnosis_code = st.selectbox(
    "Diagnosis Code",
    ["E11.9", "E78.5", "F41.9", "I10", "I25.10",
     "J06.9", "J18.9", "K21.9", "M54.5", "N39.0"]
)

insurance_type = st.selectbox(
    "Insurance Type", ["Medicare", "Medicaid", "Private", "Self-Pay", "Unknown"]
)

st.header("Provider and Visit Information")

provider_specialty = st.selectbox(
    "Provider Specialty",
    ["Cardiology", "General Practice", "Internal Medicine",
     "Neurology", "Orthopedics", "Pulmonology", "Unknown"]
)

days_between = st.number_input(
    "Days Between Service and Claim", min_value=0, value=5
)

monthly_claims = st.number_input(
    "Number of Claims Per Provider Monthly", min_value=0, value=10
)

length_of_stay = st.number_input(
    "Length of Stay", min_value=0, value=2
)

visit_type = st.selectbox(
    "Visit Type", ["Inpatient", "Outpatient", "Emergency"]
)

chronic_condition = st.selectbox(
    "Chronic Condition", [0, 1]
)

prior_visits = st.number_input(
    "Prior Visits in Last 12 Months", min_value=0, value=2
)

# Predict fraud
if st.button("Predict Fraud"):
    st.subheader("Prediction Result")

    # Create a row with the same columns used to train the model
    row = pd.DataFrame(0.0, index=[0], columns=model_columns)

    # Fill in the numerical inputs
    row["Patient_Age"] = patient_age
    row["Claim_Amount"] = claim_amount
    row["Days_Between_Service_and_Claim"] = days_between
    row["Number_of_Claims_Per_Provider_Monthly"] = monthly_claims
    row["Length_of_Stay"] = length_of_stay
    row["Chronic_Condition_Flag"] = chronic_condition
    row["Prior_Visits_12m"] = prior_visits

    # Match the categorical inputs to the model's dummy variables
    choices = {
        "Patient_Gender": patient_gender,
        "Patient_State": patient_state,
        "Procedure_Code": procedure_code,
        "Diagnosis_Code": diagnosis_code,
        "Insurance_Type": insurance_type,
        "Provider_Specialty": provider_specialty,
        "Visit_Type": visit_type,
    }
    # Set the selected category to 1 in the matching dummy variable column
    for name, value in choices.items():
        column = f"{name}_{value}"
        if column in row.columns:
            row[column] = 1

    # Get the model's prediction and estimated fraud probability
    prediction = model.predict(row)[0]
    chance = model.predict_proba(row)[0, 1]

    # Display the prediction
    if prediction == 1:
        st.error(f"Possible fraud ({chance:.0%} probability)")
    else:
        st.success(f"Not flagged as fraud ({chance:.0%} probability)")

    st.caption("For class project demonstration only.")

# Show the most important factors used by the model
st.header("Important Factors in Fraud Prediction")

importance = pd.DataFrame({
    "Feature": model_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
).head(5)

st.bar_chart(
    importance.set_index("Feature")
)

# Create qr code
url = "http://172.31.45.251:8502"

qr = qrcode.make(url)

qr.save("healthcare_fraud_qr.png")