# Covid Prediction (FastAPI + MySQL)

A small ML project that predicts covid from symptoms.

- Dataset: covid_toy.csv (100 rows, toy dataset)
- Database: MySQL (data and saved predictions)
- Model: Logistic Regression (scikit-learn)
- Backend: FastAPI
- Frontend: HTML, CSS, JavaScript

## How to run
1. pip install fastapi uvicorn sqlalchemy pymysql cryptography pandas scikit-learn joblib
2. Create the database covid_db with tables covid_data and predictions in MySQL
3. Put your MySQL password in place of YOUR_PASSWORD in the .py files
4. python load_data.py
5. python train.py
6. uvicorn app:app --reload
7. Open http://127.0.0.1:8000

Note: the dataset is small, so accuracy is around 50%. This project is about the full pipeline.
