"""
generate_data.py
-----------------
Generates a realistic synthetic dataset of student academic/behavioural
records for the AI-Driven Student Performance Prediction System.

In a real IBM/Nasscom submission you would replace this with an actual
dataset (e.g. UCI Student Performance dataset, or your institution's
data). This script is provided so the whole pipeline is runnable
end-to-end out of the box.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1200  # number of student records


def generate_dataset(n=N):
    study_hours = np.clip(np.random.normal(4, 1.8, n), 0, 10)
    attendance = np.clip(np.random.normal(80, 12, n), 40, 100)
    previous_score = np.clip(np.random.normal(65, 15, n), 20, 100)
    sleep_hours = np.clip(np.random.normal(6.5, 1.2, n), 3, 10)
    tuition = np.random.choice([0, 1], size=n, p=[0.6, 0.4])
    extracurricular = np.random.choice([0, 1], size=n, p=[0.5, 0.5])
    internet_access = np.random.choice([0, 1], size=n, p=[0.15, 0.85])
    parental_education = np.random.choice(
        ["High School", "Graduate", "Postgraduate"], size=n, p=[0.35, 0.45, 0.20]
    )
    parent_edu_score = pd.Series(parental_education).map(
        {"High School": 0, "Graduate": 1, "Postgraduate": 2}
    ).values
    screen_time = np.clip(np.random.normal(3.5, 1.5, n), 0, 10)

    # Underlying "true" relationship used to synthesize the final score.
    # This mimics real-world correlations so the models have real signal
    # to learn instead of pure noise.
    final_score = (
        10  # base intercept so the distribution isn't skewed to "Poor"
        + 0.35 * (study_hours / 10 * 100)
        + 0.25 * attendance
        + 0.20 * previous_score
        + 0.05 * (sleep_hours / 10 * 100)
        + 0.05 * (parent_edu_score / 2 * 100)
        + 5 * tuition
        + 3 * extracurricular
        + 4 * internet_access
        - 1.5 * screen_time
        + np.random.normal(0, 6.5, n)  # noise
    )
    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame(
        {
            "Study_Hours_Per_Day": np.round(study_hours, 2),
            "Attendance_Percentage": np.round(attendance, 2),
            "Previous_Exam_Score": np.round(previous_score, 2),
            "Sleep_Hours": np.round(sleep_hours, 2),
            "Tuition_Classes": tuition,
            "Extracurricular_Activities": extracurricular,
            "Internet_Access": internet_access,
            "Parental_Education": parental_education,
            "Daily_Screen_Time_Hours": np.round(screen_time, 2),
            "Final_Exam_Score": np.round(final_score, 2),
        }
    )

    # Performance category label used for the classification model
    def categorize(score):
        if score >= 80:
            return "Excellent"
        elif score >= 62:
            return "Good"
        elif score >= 42:
            return "Average"
        else:
            return "Poor"

    df["Performance_Category"] = df["Final_Exam_Score"].apply(categorize)
    return df


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("student_data.csv", index=False)
    print(f"Generated {len(data)} student records -> student_data.csv")
    print(data["Performance_Category"].value_counts())
