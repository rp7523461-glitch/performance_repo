# AI-Driven Student Performance Prediction System

**Project type:** IBM–Nasscom AI Internship / College Mini-Project
**Domain:** Machine Learning, EdTech
**Tech stack:** Python, Pandas, NumPy, scikit-learn, Streamlit, Joblib

## 1. Problem Statement
Educational institutions struggle to identify at-risk students early enough
to intervene. This project builds an AI system that predicts a student's
final academic performance from behavioural and academic indicators
(study habits, attendance, prior scores, lifestyle factors), enabling
teachers to flag students who need support before results are finalized.

## 2. Objectives
- Analyze the relationship between study/lifestyle habits and academic outcomes.
- Build a **regression model** to predict a student's numeric final exam score.
- Build a **classification model** to predict a performance band
  (Poor / Average / Good / Excellent) for quick triage.
- Deliver an interactive web app so non-technical users (teachers) can get predictions.

## 3. Dataset
`generate_data.py` synthesizes 1,200 student records with realistic
correlations between features and outcomes (so the whole pipeline runs
out-of-the-box without needing an external download). Swap this for a real
dataset (e.g. the UCI "Student Performance" dataset or your institution's
own records) by replacing `student_data.csv` — the rest of the pipeline
is dataset-agnostic as long as the column names match.

**Features:**
| Feature | Type | Description |
|---|---|---|
| Study_Hours_Per_Day | numeric | Average daily study time |
| Attendance_Percentage | numeric | Class attendance % |
| Previous_Exam_Score | numeric | Prior exam score |
| Sleep_Hours | numeric | Average sleep per day |
| Daily_Screen_Time_Hours | numeric | Non-academic screen time |
| Tuition_Classes | binary | Attends private tuition |
| Extracurricular_Activities | binary | Participates in activities |
| Internet_Access | binary | Has home internet access |
| Parental_Education | categorical | High School / Graduate / Postgraduate |

**Targets:** `Final_Exam_Score` (regression), `Performance_Category` (classification)

## 4. Methodology
1. **Data generation / ingestion** — `generate_data.py`
2. **EDA & preprocessing** — numeric scaling (`StandardScaler`) + one-hot
   encoding of categoricals, wrapped in a scikit-learn `Pipeline` /
   `ColumnTransformer` so the exact same transform is reused at inference time.
3. **Model training & comparison** — `train_model.py` trains and compares:
   - Regression: Linear Regression, Decision Tree, Random Forest
   - Classification: Logistic Regression, Decision Tree, Random Forest
   The best model of each type (by R² / accuracy on a held-out 20% test split)
   is saved with `joblib`.
4. **Inference** — `predict.py` (CLI) and `app.py` (Streamlit web UI).

## 5. Results (on synthetic data, will vary slightly by run/seed)
- Best regressor: **Linear Regression**, R² ≈ 0.69, MAE ≈ 5.0
- Best classifier: **Logistic Regression**, Accuracy ≈ 73%

## 6. How to Run

```bash
pip install -r requirements.txt

# 1. Generate the dataset
python generate_data.py

# 2. Train & compare models (saves best_regressor.pkl, best_classifier.pkl)
python train_model.py

# 3a. Quick CLI test
python predict.py

# 3b. Interactive web app
streamlit run app.py
```

## 7. Project Structure
```
student_performance_prediction/
├── generate_data.py      # synthetic dataset generator
├── student_data.csv      # generated dataset
├── train_model.py        # EDA + preprocessing + model training/comparison
├── predict.py             # CLI inference on a single student
├── app.py                 # Streamlit interactive demo
├── best_regressor.pkl     # saved best regression pipeline (after training)
├── best_classifier.pkl    # saved best classification pipeline (after training)
├── requirements.txt
└── README.md
```

## 8. Future Improvements
- Replace synthetic data with real institutional data (with consent/anonymization).
- Add SHAP-based explainability so teachers see *why* a student was flagged.
- Add a feedback loop: log actual outcomes to retrain periodically.
- Deploy the Streamlit app (e.g. Streamlit Community Cloud) for live institutional use.

## 9. Author
Rohan Raj Pandey — B.Tech CSE (AI), AKTU
