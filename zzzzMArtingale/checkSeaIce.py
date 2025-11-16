import pandas as pd
print(pd.read_csv("seaice.csv").equals(pd.read_csv("seaice2.csv")))