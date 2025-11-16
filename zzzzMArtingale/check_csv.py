import pandas as pd
print("seaice.csv columns:", pd.read_csv("seaice.csv").columns.tolist())
print("seaice2.csv columns:", pd.read_csv("seaice2.csv").columns.tolist())
print("seaice.csv sample:\n", pd.read_csv("seaice.csv").head())
print("seaice2.csv sample:\n", pd.read_csv("seaice2.csv").head())