import streamlit as st
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Placement Prediction System")
st.write("Predict student placement status using KNN Machine Learning.")

@st.cache_data
def load_data():
    return pd.read_csv("student_placement_prediction_dataset.csv")


@st.cache_resource
def train_model(df):

    X = df.drop("Placement_Status", axis=1).copy()
    y = df["Placement_Status"].astype(str)

    encoders = {}

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].fillna("Unknown").astype(str)

            enc = LabelEncoder()
            X[col] = enc.fit_transform(X[col])
            encoders[col] = enc

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = KNeighborsClassifier(
        n_neighbors=min(5, len(X_train))
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    return (
        model, encoders, target_encoder,
        imputer, scaler, accuracy, report, cm
    )


try:
    df = load_data()

    if "Placement_Status" not in df.columns:
        st.error("Placement_Status column dataset mein nahi mili.")
        st.stop()

    (
        model, encoders, target_encoder,
        imputer, scaler, accuracy, report, cm
    ) = train_model(df)

except Exception as e:
    st.error(f"Error: {e}")
    st.stop()


st.success("Model successfully trained!")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with st.expander("Model Performance"):
    st.subheader("Classification Report")
    st.text(report)

    st.subheader("Confusion Matrix")
    st.dataframe(cm)


st.markdown("---")
st.header("🔮 Predict Student Placement")

feature_columns = df.drop(
    "Placement_Status", axis=1
).columns

user_input = {}

with st.form("prediction_form"):

    for col in feature_columns:

        if col in encoders:
            choices = sorted(
                df[col].dropna().astype(str).unique()
            )

            user_input[col] = st.selectbox(
                col.replace("_", " "),
                choices
            )

        else:
            values = pd.to_numeric(
                df[col], errors="coerce"
            ).dropna()

            default = float(values.median()) if len(values) else 0.0

            user_input[col] = st.number_input(
                col.replace("_", " "),
                value=default
            )

    submit = st.form_submit_button("Predict Placement")


if submit:

    input_df = pd.DataFrame([user_input])

    for col, encoder in encoders.items():

        value = str(input_df.loc[0, col])

        if value not in encoder.classes_:
            st.error(f"Unknown value in {col}")
            st.stop()

        input_df[col] = encoder.transform(
            input_df[col].astype(str)
        )

    input_data = imputer.transform(input_df)
    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    result = target_encoder.inverse_transform(
        prediction
    )[0]

    st.success(f"Predicted Placement Status: {result}")

    probabilities = model.predict_proba(input_data)[0]

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Placement Status": target_encoder.classes_,
        "Probability (%)": probabilities * 100
    })

    st.dataframe(probability_df)

    st.caption(
        "This prediction is for educational purposes only."
    )
