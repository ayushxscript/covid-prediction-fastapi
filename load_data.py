import pandas as pd
from sqlalchemy import create_engine

# read the csv
df = pd.read_csv(r"D:\datasets-for-ml-main\datasets-for-ml-main\covid_toy.csv")

# connect to MySQL
engine = create_engine("mysql+pymysql://root:Sales1234@127.0.0.1:3306/covid_db")

# put the data in the covid_data table
df.to_sql("covid_data", engine, if_exists="append", index=False)

print(len(df), "rows added")