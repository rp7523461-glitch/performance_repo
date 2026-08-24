"""
train_model.py
----------------
Trains and compares multiple ML models for the Student Performance
Prediction System:

  1. Regression models  -> predict the numeric Final_Exam_Score
  2. Classification models -> predict Performance_Category
                               (Poor / Average / Good / Excellent)

Saves the best-performing model of each kind to disk (joblib) along with
the fitted preprocessing pipeline, so predict.py / app.py can reuse them.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "Previous_Exam_Score",
    "Sleep_Hours",
    "Daily_Screen_Time_Hours",
]
CATEGORICAL_FEATURES = [
    "Tuition_Classes",
    "Extracurricular_Activities",
    "Internet_Access",
    "Parental_Education",
]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_regression(df):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Final_Exam_Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
    }

    print("\n===== REGRESSION: predicting Final_Exam_Score =====")
    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        print(f"{name:18s} | R2: {r2:.3f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    print(f"-> Best regression model: {best_name} (R2 = {best_r2:.3f})")
    joblib.dump(best_pipe, "best_regressor.pkl")
    return best_name, best_r2


def train_classification(df):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Performance_Category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
    }

    print("\n===== CLASSIFICATION: predicting Performance_Category =====")
    best_name, best_pipe, best_acc, best_preds = None, None, -np.inf, None
    for name, model in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name:18s} | Accuracy: {acc:.3f}")
        if acc > best_acc:
            best_name, best_pipe, best_acc, best_preds = name, pipe, acc, preds

    print(f"-> Best classification model: {best_name} (Accuracy = {best_acc:.3f})")
    print("\nClassification report for best model:")
    print(classification_report(y_test, best_preds))

    joblib.dump(best_pipe, "best_classifier.pkl")
    return best_name, best_acc


if __name__ == "__main__":
    df = pd.read_csv("student_data.csv")

    print("Dataset shape:", df.shape)
    print("\nSummary statistics:")
    print(df.describe(include="all").T)

    reg_name, reg_score = train_regression(df)
    clf_name, clf_score = train_classification(df)

    print("\n===== SUMMARY =====")
    print(f"Best regressor:  {reg_name} (R2 = {reg_score:.3f})  -> best_regressor.pkl")
    print(f"Best classifier: {clf_name} (Acc = {clf_score:.3f}) -> best_classifier.pkl")
