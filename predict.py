"""
predict.py
-----------
Simple CLI to test the trained models on a single hypothetical student.
Run `python train_model.py` first to generate best_regressor.pkl and
best_classifier.pkl.
"""

import joblib
import pandas as pd

FEATURE_ORDER = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "Previous_Exam_Score",
    "Sleep_Hours",
    "Daily_Screen_Time_Hours",
    "Tuition_Classes",
    "Extracurricular_Activities",
    "Internet_Access",
    "Parental_Education",
]


def predict_student(student: dict):
    regressor = joblib.load("best_regressor.pkl")
    classifier = joblib.load("best_classifier.pkl")

    X = pd.DataFrame([student])[FEATURE_ORDER]
    score = regressor.predict(X)[0]
    category = classifier.predict(X)[0]
    return round(float(score), 2), category


if __name__ == "__main__":
    # Example student — edit these values to try your own scenario
    sample_student = {
        "Study_Hours_Per_Day": 5.5,
        "Attendance_Percentage": 88,
        "Previous_Exam_Score": 72,
        "Sleep_Hours": 7,
        "Daily_Screen_Time_Hours": 2.5,
        "Tuition_Classes": 1,
        "Extracurricular_Activities": 1,
        "Internet_Access": 1,
        "Parental_Education": "Graduate",
    }

    predicted_score, predicted_category = predict_student(sample_student)
    print("Input profile:", sample_student)
    print(f"\nPredicted Final Exam Score : {predicted_score}")
    print(f"Predicted Performance Band : {predicted_category}")
