from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
from sqlalchemy import create_engine, text

app = FastAPI()

# connect to MySQL
engine = create_engine("mysql+pymysql://root:Sales1234@127.0.0.1:3306/covid_db")

# load the saved model and column order
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")


# the entry the user sends from the form
class Entry(BaseModel):
    age: int
    gender: str
    fever: float
    cough: str
    city: str


# open the frontend page
@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict")
def predict(entry: Entry):
    # convert the entry to numbers, same as train.py
    row = {
        "age": entry.age,
        "gender": 1 if entry.gender == "Male" else 0,
        "fever": entry.fever,
        "cough": 1 if entry.cough == "Strong" else 0,
        "city_Delhi": 1 if entry.city == "Delhi" else 0,
        "city_Kolkata": 1 if entry.city == "Kolkata" else 0,
        "city_Mumbai": 1 if entry.city == "Mumbai" else 0,
    }
    data = pd.DataFrame([row])[columns]

    # predict (1 = covid, 0 = no covid) and get the chance in percent
    answer = int(model.predict(data)[0])
    chance = round(float(model.predict_proba(data)[0][1]) * 100, 1)
    result = "Covid Positive" if answer == 1 else "Covid Negative"

    # save the entry and result in MySQL
    with engine.begin() as conn:
        conn.execute(
            text("""INSERT INTO predictions
                    (age, gender, fever, cough, city, result, probability)
                    VALUES (:age, :gender, :fever, :cough, :city, :result, :prob)"""),
            {"age": entry.age, "gender": entry.gender, "fever": entry.fever,
             "cough": entry.cough, "city": entry.city,
             "result": result, "prob": chance},
        )

    return {"result": result, "probability": chance}