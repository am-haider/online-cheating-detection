import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Online Exam Cheating Detection",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = BASE_DIR / "Notebooks"

path_logistic_pipeline = NOTEBOOKS_DIR / "logistic_pipeline.pkl"
path_linear_regression_pipeline = NOTEBOOKS_DIR / "LinearRegression_pipeline.pkl"

if not path_logistic_pipeline.exists() or not path_linear_regression_pipeline.exists():
    st.error("Model files were not found. Make sure the pickle files are present in the Notebooks folder.")
    st.stop()

with path_logistic_pipeline.open("rb") as file:
    logistic_pipeline = pickle.load(file)

with path_linear_regression_pipeline.open("rb") as file:
    linear_regression_pipeline = pickle.load(file)

models = {
    "Logistic Regression": logistic_pipeline,
    "Linear Regression": linear_regression_pipeline
}
st.title("Online Exam Cheating Detection System")
st.write("Enter student information and choose a machine learning model.")


selected_model = st.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    multiple_faces = st.selectbox("Multiple Faces",["No", "Yes"])
    phone_detected = st.selectbox("Phone Detected",["No", "Yes"])
    student_id = st.number_input("Student ID",min_value=1,value=101)
    age = st.number_input("Age",min_value=10,max_value=60,value=22)
    previous_exam_score = st.number_input("Previous Exam Score",min_value=0.0,max_value=100.0,value=80.0)
    tab_switch_count = st.number_input("Tab Switch Count",min_value=0,value=2)
    browser_minimize_count = st.number_input("Browser Minimize Count",min_value=0,value=1)

with col2:
    copy_paste_attempts = st.number_input("Copy Paste Attempts",min_value=0,value=0)
    face_visibility = st.number_input("Face Visibility", min_value=0.0, max_value=100.0,value=95.0)
    eye_away_count = st.number_input("Eye Away Count",min_value=0,value=3)
    head_turn_count = st.number_input("Head Turn Count",min_value=0,value=2)
    internet_disconnections = st.number_input("Internet Disconnections",min_value=0,value=0)
    idle_time = st.number_input("Idle Time",min_value=0.0,value=15.0)
    time_per_question = st.number_input("Time Per Question",min_value=0.0,value=35.0)
    noise_level = st.number_input("Noise Level",min_value=0.0,value=20.0)
    lighting_score = st.number_input("Lighting Score",min_value=0.0,max_value=100.0,value=85.0)


if st.button("Predict"):

    input_data = pd.DataFrame({
        "Gender": [gender],
        "Multiple_Faces": [multiple_faces],
        "Phone_Detected": [phone_detected],
        "Student_ID": [student_id],
        "Age": [age],
        "Previous_Exam_Score": [previous_exam_score],
        "Tab_Switch_Count": [tab_switch_count],
        "Browser_Minimize_Count": [browser_minimize_count],
        "Copy_Paste_Attempts": [copy_paste_attempts],
        "Face_Visibility": [face_visibility],
        "Eye_Away_Count": [eye_away_count],
        "Head_Turn_Count": [head_turn_count],
        "Internet_Disconnections": [internet_disconnections],
        "Idle_Time": [idle_time],
        "Time_Per_Question": [time_per_question],
        "Noise_Level": [noise_level],
        "Lighting_Score": [lighting_score]
    })

    model = models[selected_model]

    prediction = model.predict(input_data)

    st.subheader("Prediction Result")
    st.write("Selected Model:", selected_model)
    st.write("Prediction:", prediction[0])
