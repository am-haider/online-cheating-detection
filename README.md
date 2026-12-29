# Online Exam Cheating Detection

Detects cheating risk in online exams from proctoring signals — tab switches,
phone detection, multiple faces, eye movement, idle time and more — and serves
the trained models through a Streamlit app.

## What it does

Two predictions from the same exam-session features:

- **Classification:** cheating risk level — Low, Medium or High.
- **Regression:** a numeric cheating risk score.

## Dataset

`Data/realistic_online_exam_cheating_dataset.csv` — 5,007 exam sessions,
23 columns, including study hours, attendance, previous exam score, tab
switch count, browser minimize count, copy-paste attempts, face visibility,
eye-away count, head-turn count, phone detection, internet disconnections,
idle time, time per question, noise level and lighting score.

Targets: `Cheating_Label` (Low 1,116 / Medium 3,775 / High 116) and
`Cheating_Risk_Score`.

## Data cleaning

- Negative ages (down to −30) treated as missing and filled with the mean.
- About 3% missing values in Attendance, Face_Visibility and Idle_Time,
  filled with the column mean; categorical gaps filled with the mode.
- Typos in Gender fixed (`Mlae` → Male, `Femle` → Female).
- 7 duplicate rows removed.

## Models

All models use the same preprocessing pipeline (mean imputation and
standard scaling for numeric features; most-frequent imputation and
one-hot encoding for categorical features) and an 80/20 train/test split
(`random_state=42`).

| Model | Task | Result (test set) |
| --- | --- | --- |
| Logistic Regression | Cheating label | **Accuracy 80.1%** |
| Linear Regression | Risk score | **R² 0.54**, MSE 69.87 |
| K-Nearest Neighbours (k=5) | Cheating label | Accuracy 74.4% |
| Decision Tree | Cheating label | Accuracy 69.9% |
| Gaussian Naive Bayes | Cheating label | Accuracy 67.1% |

Logistic Regression is the best classifier, but the High-risk class is rare
(116 of 5,007 rows) and hard to catch: recall for High is only 0.20, while
Medium reaches 0.95. K-Means clustering (elbow method, k = 1–10) was also
explored in the notebook.

The two saved pipelines used by the app are in `Notebooks/`:
`logistic_pipeline.pkl` and `LinearRegression_pipeline.pkl`.

See [MODEL_CARD.md](MODEL_CARD.md) for the intended use, limitations
and the reasons a prediction from this app should be treated as a risk
signal to review, not proof of cheating.

## Project layout

```
online-cheating-detection/
├── Data/
│   └── realistic_online_exam_cheating_dataset.csv
├── Notebooks/
│   ├── program.ipynb                  # EDA, cleaning, all models
│   ├── logistic_pipeline.pkl
│   └── LinearRegression_pipeline.pkl
├── frontend.py                        # Streamlit app
├── .streamlit/config.toml             # headless server, usage stats off
├── MODEL_CARD.md                      # model details and limitations
├── requirements.txt
├── runtime.txt                        # python-3.12.0
├── Procfile                           # Streamlit deployment
└── Project Documentation.pdf
```

## How to run

```bash
pip install -r requirements.txt
streamlit run frontend.py
```

Enter the exam-session details, pick Logistic Regression or Linear
Regression, and press Predict. Or open `Notebooks/program.ipynb` to rerun
the analysis and retrain the models.

For deployment, the included `Procfile` runs the same app headless and
binds to all interfaces, using the platform's `$PORT` when one is set and
port 8501 otherwise:

```bash
streamlit run frontend.py --server.headless=true --server.port=${PORT:-8501} --server.address=0.0.0.0
```

## Notes

- The notebook reads the dataset from a local Windows path; point it at
  `Data/realistic_online_exam_cheating_dataset.csv` before running.
- The saved `.pkl` pipelines are only re-created by rerunning the notebook.
