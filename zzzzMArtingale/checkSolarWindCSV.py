import pandas as pd
df = pd.read_csv('solar_wind.csv')
print("Solar wind columns:", df.columns.tolist())
print("Solar wind head:\n", df.head())
print("Unique periods:", df['period'].unique())
print("Timedelta sample:", df['timedelta'].head())