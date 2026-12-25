# Model Card — Online Exam Cheating Detection

## Models

Two scikit-learn pipelines trained on the same exam-session features:

- **Logistic Regression** — classifies cheating risk as Low, Medium or High.
- **Linear Regression** — predicts a numeric cheating risk score.

Both use the same preprocessing (mean imputation and standard scaling for
numeric features; most-frequent imputation and one-hot encoding for
categorical features) and an 80/20 train/test split (`random_state=42`).
The saved pipelines live in `Notebooks/` and are served by the Streamlit
app in `frontend.py`.

## Data

`Data/realistic_online_exam_cheating_dataset.csv` — 5,007 exam sessions
with proctoring signals such as tab switches, phone detection, face
visibility, eye/head movement, idle time and copy-paste attempts.
The label is heavily imbalanced: Low 1,116 / Medium 3,775 / High 116.

## Reported results (test set)

| Model | Task | Result |
| --- | --- | --- |
| Logistic Regression | Cheating label | Accuracy 80.1% |
| Linear Regression | Risk score | R² 0.54, MSE 69.87 |
| K-Nearest Neighbours (k=5) | Cheating label | Accuracy 74.4% |
| Decision Tree | Cheating label | Accuracy 69.9% |
| Gaussian Naive Bayes | Cheating label | Accuracy 67.1% |

## Limitations and responsible use

- **A prediction is not proof of cheating.** These models only flag
  sessions whose signals resemble labelled examples. Any flag needs
  human review of the actual session before action is taken.
- The High-risk class is rare (116 of 5,007 rows), so the best classifier
  catches only a minority of High cases: recall for High is 0.20, while
  Medium reaches 0.95. A Low/Medium prediction does not rule out cheating.
- Signals such as noise level, lighting, face visibility and internet
  disconnections can reflect a student's environment or connection rather
  than behaviour, so predictions can be unfair to students with poor
  equipment, shared rooms or unstable internet.
- Results come from a single 80/20 split of one dataset. Performance on
  a different exam platform, subject or student population is unknown
  until the models are evaluated there.

## How to run

```bash
pip install -r requirements.txt
streamlit run frontend.py
```
