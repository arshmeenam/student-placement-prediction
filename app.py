import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Placement Prediction System")
st.write("Predict student placement status using KNN Machine Learning.")

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("student_placement_prediction_dataset.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset Error: {e}")
    st.stop()

target = "Placement_Status"

if target not in df.columns:
    st.error("Placement_Status column not found!")
    st.stop()

# Separate Features and Target
X = df.drop(columns=[target])
y = df[target].astype(str)

# Identify Numeric and Text Columns
numeric_columns = X.select_dtypes(include=np.number).columns
categorical_columns = X.select_dtypes(exclude=np.number).columns

# Preprocessing
preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ]), numeric_columns),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_columns)
])

# Split Dataset
stratify_value = y if y.value_counts().min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_value
    )

    # KNN Pipeline
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])

    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

except Exception as e:
    st.error(f"Model Training Error: {e}")
    st.stop()

# Model Performance
accuracy = accuracy_score(y_test, y_pred)

st.success("Model Successfully Trained!")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with st.expander("📊 Model Performance Details"):

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred, zero_division=0))

    st.subheader("Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            confusion_matrix(y_test, y_pred),
            index=model.classes_,
            columns=model.classes_
        )
    )

# Prediction Section
st.markdown("---")
st.header("🔮 Predict Student Placement")

st.write("Enter student information below.")

user_input = {}

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        for field in [
            "CGPA",
            "Projects_Completed",
            "Internships",
            "Certifications",
            "Communication_Skill",
            "Technical_Skill"
        ]:
            values = pd.to_numeric(
                df[field], errors="coerce"
            ).dropna()

            default = float(values.median()) if len(values) else 0.0

            user_input[field] = st.number_input(
                field.replace("_", " "),
                value=default
            )

    with col2:
        for field in [
            "Aptitude_Score",
            "Attendance_Percentage",
            "Weekly_Coding_Hours"
        ]:
            values = pd.to_numeric(
                df[field], errors="coerce"
            ).dropna()

            default = float(values.median()) if len(values) else 0.0

            user_input[field] = st.number_input(
                field.replace("_", " "),
                value=default
            )

        for field in ["Degree", "Specialization"]:
            options = sorted(
                df[field].dropna().astype(str).unique().tolist()
            )

            if options:
                user_input[field] = st.selectbox(
                    field,
                    options
                )
            else:
                user_input[field] = "Unknown"

    submit = st.form_submit_button("Predict Placement")

if submit:

    input_df = pd.DataFrame(
        [user_input],
        columns=X.columns
    )

    try:
        prediction = model.predict(input_df)[0]

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        st.success(f"Placement Status: {prediction}")

        probabilities = model.predict_proba(input_df)[0]

        probability_df = pd.DataFrame({
            "Placement Status": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Probabilities")
        st.dataframe(probability_df, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction Error: {e}")

st.markdown("---")
st.caption("Student Placement Prediction System | KNN Machine Learning")
