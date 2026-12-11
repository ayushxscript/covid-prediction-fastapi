import pandas as pd
import joblib
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# read the data from MySQL
engine = create_engine("mysql+pymysql://root:Sales1234@127.0.0.1:3306/covid_db")
df = pd.read_sql("SELECT * FROM covid_data", engine)

# fill missing fever values with the average
df['fever'] = df['fever'].fillna(df['fever'].mean())

# change text to numbers
df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
df['cough'] = df['cough'].map({'Mild': 0, 'Strong': 1})
df['has_covid'] = df['has_covid'].map({'No': 0, 'Yes': 1})
df = pd.get_dummies(df, columns=['city'], drop_first=True)
df = df.astype(float)

# X = inputs, y = what we predict
X = df.drop('has_covid', axis=1)
y = df['has_covid']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train Logistic Regression (max_iter=1000 gives it enough rounds to learn)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))

# save the model and column order
joblib.dump(model, "model.pkl")
joblib.dump(list(X.columns), "columns.pkl")