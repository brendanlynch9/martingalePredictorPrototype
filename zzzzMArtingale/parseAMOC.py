import pandas as pd
for file in ['amoc_rapid_RAPID.csv', 'seaice.csv', 'solar_wind.csv', 'sunspots.csv']:
    df = pd.read_csv(file)
    print(f"{file} columns:", df.columns.tolist())
    print(f"{file} head:\n", df.head())