"""
app.py
-------
Streamlit web app for the AI-Driven Student Performance Prediction System.

Run with:
    streamlit run app.py

Requires best_regressor.pkl and best_classifier.pkl (run train_model.py first).
"""

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")


@st.cache_resource
def load_models():
    regressor = joblib.load("best_regressor.pkl")
    classifier = joblib.load("best_classifier.pkl")
    return regressor, classifier


@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")


st.title("🎓 AI-Driven Student Performance Prediction System")
st.caption("IBM–Nasscom AI Internship Project | Machine Learning demo built with scikit-learn & Streamlit")

tab1, tab2 = st.tabs(["🔮 Predict", "📊 Dataset Insights"])

with tab1:
    st.subheader("Enter student details")

    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.slider("Study Hours per Day", 0.0, 10.0, 4.0, 0.5)
        attendance = st.slider("Attendance Percentage", 40, 100, 80)
        previous_score = st.slider("Previous Exam Score", 20, 100, 65)
        sleep_hours = st.slider("Sleep Hours per Day", 3.0, 10.0, 6.5, 0.5)
        screen_time = st.slider("Daily Screen Time (hrs)", 0.0, 10.0, 3.5, 0.5)
    with col2:
        tuition = st.radio("Attends Tuition Classes?", ["Yes", "No"], horizontal=True)
        extracurricular = st.radio("Extracurricular Activities?", ["Yes", "No"], horizontal=True)
        internet = st.radio("Internet Access at Home?", ["Yes", "No"], horizontal=True)
        parent_edu = st.selectbox(
            "Parental Education Level", ["High School", "Graduate", "Postgraduate"]
        )

    if st.button("Predict Performance", type="primary", use_container_width=True):
        regressor, classifier = load_models()
        student = pd.DataFrame(
            [
                {
                    "Study_Hours_Per_Day": study_hours,
                    "Attendance_Percentage": attendance,
                    "Previous_Exam_Score": previous_score,
                    "Sleep_Hours": sleep_hours,
                    "Daily_Screen_Time_Hours": screen_time,
                    "Tuition_Classes": 1 if tuition == "Yes" else 0,
                    "Extracurricular_Activities": 1 if extracurricular == "Yes" else 0,
                    "Internet_Access": 1 if internet == "Yes" else 0,
                    "Parental_Education": parent_edu,
                }
            ]
        )

        predicted_score = regressor.predict(student)[0]
        predicted_category = classifier.predict(student)[0]

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Predicted Final Exam Score", f"{predicted_score:.1f} / 100")
        c2.metric("Predicted Performance Band", predicted_category)

        band_colors = {
            "Excellent": "success",
            "Good": "info",
            "Average": "warning",
            "Poor": "error",
        }
        msg = {
            "Excellent": "Outstanding trajectory — keep up the consistency.",
            "Good": "Solid performance — small improvements in study hours or attendance could push this higher.",
            "Average": "On track, but at risk — more consistent study time and attendance are recommended.",
            "Poor": "Needs intervention — consider tuition support, improved attendance, and a structured study routine.",
        }
        getattr(st, band_colors.get(predicted_category, "info"))(msg[predicted_category])

with tab2:
    st.subheader("Training dataset overview")
    df = load_data()
    st.write(f"{len(df)} student records")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Performance category distribution")
    st.bar_chart(df["Performance_Category"].value_counts())

    st.subheader("Study hours vs. final score")
    st.scatter_chart(df, x="Study_Hours_Per_Day", y="Final_Exam_Score", color="Performance_Category")

    st.subheader("Attendance vs. final score")
    st.scatter_chart(df, x="Attendance_Percentage", y="Final_Exam_Score", color="Performance_Category")
