import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, RandomOverSampler
import logging
from datetime import timedelta

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

# --- UFT-F Constants ---
PRECOMPUTED_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
MODULI_LIST = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
Pp = 137  # Prime modulus
THETA = 0.003119
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def martingale_difference(series):
    return series - series.shift(1)

# --- Load and preprocess AMOC data ---
try:
    amoc_df = pd.read_csv('amoc_rapid_RAPID.csv', skiprows=1)
    if {'Year', 'Month', 'RAPID (Sv)'} <= set(amoc_df.columns):
        amoc_df['Date'] = pd.to_datetime(amoc_df[['Year', 'Month']].assign(Day=1))
        amoc_df['RAPID_Norm'] = pd.to_numeric(amoc_df['RAPID (Sv)'], errors='coerce') / 25.0
        amoc_df = amoc_df[['Date', 'RAPID_Norm']]
    else:
        raise ValueError("AMOC CSV missing required columns.")
    logger.info(f"Loaded AMOC data: {len(amoc_df)} rows")
except Exception as e:
    logger.error(f"Error loading AMOC data: {e}")
    raise

# --- Load and preprocess sea ice data ---
try:
    seaice_df = pd.read_csv('seaice.csv')
    seaice_df.columns = seaice_df.columns.str.strip()
    # Attempt to normalize column names if slightly different
    for c in list(seaice_df.columns):
        if c.strip().lower() == 'month' and 'Month' not in seaice_df.columns:
            seaice_df.rename(columns={c: 'Month'}, inplace=True)
        if c.strip().lower() == 'day' and 'Day' not in seaice_df.columns:
            seaice_df.rename(columns={c: 'Day'}, inplace=True)
        if c.strip().lower() == 'year' and 'Year' not in seaice_df.columns:
            seaice_df.rename(columns={c: 'Year'}, inplace=True)

    seaice_df['Year'] = pd.to_numeric(seaice_df['Year'], errors='coerce')
    seaice_df['Month'] = pd.to_numeric(seaice_df['Month'], errors='coerce')
    seaice_df['Day'] = pd.to_numeric(seaice_df['Day'], errors='coerce')
    seaice_df = seaice_df.dropna(subset=['Year', 'Month', 'Day'])
    seaice_df['SeaIce_Date'] = pd.to_datetime(seaice_df[['Year', 'Month', 'Day']])
    if 'hemisphere' in seaice_df.columns:
        seaice_df = seaice_df[seaice_df['hemisphere'].str.lower() == 'north']
    seaice_df['Extent'] = pd.to_numeric(seaice_df['Extent'], errors='coerce')
    seaice_df = seaice_df.dropna(subset=['Extent', 'SeaIce_Date'])
    logger.info(f"Loaded sea ice data: {len(seaice_df)} rows (north hemisphere)")
except Exception as e:
    logger.error(f"Error loading sea ice data: {e}")
    raise

# Aggregate sea ice to monthly minimum
try:
    seaice_df['Temp_Year'] = seaice_df['SeaIce_Date'].dt.year
    seaice_df['Temp_Month'] = seaice_df['SeaIce_Date'].dt.month
    monthly_seaice = (seaice_df.groupby(['Temp_Year', 'Temp_Month'])['Extent']
                      .min()
                      .to_frame()
                      .reset_index())
    monthly_seaice.columns = ['year', 'month', 'Extent']
    monthly_seaice['Date'] = pd.to_datetime(monthly_seaice[['year', 'month']].assign(Day=1))
    logger.info(f"Aggregated to monthly sea ice: {len(monthly_seaice)} months")
    seaice_df = seaice_df.drop(columns=['Temp_Year', 'Temp_Month'])
except Exception as e:
    logger.error(f"Error aggregating sea ice data: {e}")
    raise

# --- Load and preprocess sunspot data ---
try:
    sunspot_df = pd.read_csv('sunspots.csv')
    if 'timedelta' in sunspot_df.columns and 'smoothed_ssn' in sunspot_df.columns:
        sunspot_df['timedelta'] = pd.to_timedelta(sunspot_df['timedelta'])
        if 'Date' in sunspot_df.columns:
            sunspot_df['Date'] = pd.to_datetime(sunspot_df['Date'])
        else:
            start_date = pd.to_datetime('2004-01-01')
            sunspot_df['Date'] = start_date + sunspot_df['timedelta']
        sunspot_df = sunspot_df[['Date', 'smoothed_ssn']].dropna(subset=['smoothed_ssn'])
    else:
        raise ValueError("Sunspot CSV missing required columns.")
    sunspot_df['smoothed_ssn'] = pd.to_numeric(sunspot_df['smoothed_ssn'], errors='coerce')
    sunspot_df = sunspot_df.dropna(subset=['smoothed_ssn'])
    logger.info(f"Loaded sunspot data: {len(sunspot_df)} rows")
except Exception as e:
    logger.error(f"Error loading sunspot data: {e}")
    raise

# --- Placeholder for solar wind data (to be replaced with your file) ---
try:
    sample_indices = range(0, len(sunspot_df), 10)
    solar_wind_df = pd.DataFrame({
        'Date': sunspot_df['Date'].iloc[list(sample_indices)].values,
        'speed': np.random.uniform(300, 800, len(sample_indices)),
        'bz_gse': np.random.uniform(-10, 10, len(sample_indices))
    })
    logger.info(f"Simulated solar wind data: {len(solar_wind_df)} rows")
except Exception as e:
    logger.error(f"Error loading solar wind data: {e}")
    raise

# --- Merge datasets ---
df = pd.merge(monthly_seaice, amoc_df, on='Date', how='left')
df = pd.merge(df, sunspot_df, on='Date', how='left')
df = pd.merge(df, solar_wind_df, on='Date', how='left')
df = df.sort_values('Date').reset_index(drop=True)
df[['RAPID_Norm', 'smoothed_ssn', 'speed', 'bz_gse']] = df[['RAPID_Norm', 'smoothed_ssn', 'speed', 'bz_gse']].ffill().bfill()

# --- Ensure numeric and fill NaNs before modulus ---
for col in ['Extent', 'smoothed_ssn', 'speed', 'bz_gse', 'RAPID_Norm']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

extent_fill = df['Extent'].median() if df['Extent'].notna().any() else 0.0
ssn_fill = df['smoothed_ssn'].median() if df['smoothed_ssn'].notna().any() else 0
speed_fill = df['speed'].median() if df['speed'].notna().any() else 0
bz_fill = df['bz_gse'].median() if df['bz_gse'].notna().any() else 0
amoc_fill = df['RAPID_Norm'].median() if df['RAPID_Norm'].notna().any() else 0

df['Extent'] = df['Extent'].fillna(extent_fill)
df['smoothed_ssn'] = df['smoothed_ssn'].fillna(ssn_fill)
df['speed'] = df['speed'].fillna(speed_fill)
df['bz_gse'] = df['bz_gse'].fillna(bz_fill)
df['RAPID_Norm'] = df['RAPID_Norm'].fillna(amoc_fill)

# --- Feature engineering ---
df['Extent_lag1'] = df['Extent'].shift(1)
df['AMOC_lag1'] = df['RAPID_Norm'].shift(1)
df['speed_lag1'] = df['speed'].shift(1)
df['bz_lag1'] = df['bz_gse'].shift(1)

df['mart_diff_extent'] = martingale_difference(df['Extent'])
df['mart_diff_amoc'] = martingale_difference(df['AMOC_lag1']) * THETA
df['mart_diff_speed'] = martingale_difference(df['speed_lag1']) * THETA
df['mart_diff_bz'] = martingale_difference(df['bz_lag1']) * THETA

df['extent_mod'] = (df['Extent'].astype(int) % Pp)
df['ssn_mod'] = (df['smoothed_ssn'].astype(int) % Pp)
df['speed_mod'] = (df['speed'].astype(int) % Pp)
df['bz_mod'] = (df['bz_gse'].astype(int) % Pp)

df['ice_breakup_event'] = (df['Extent'] < 4.0).astype(int)

if 'year' not in df.columns:
    df['year'] = df['Date'].dt.year

features = ['year', 'RAPID_Norm', 'smoothed_ssn', 'speed', 'bz_gse',
            'mart_diff_extent', 'mart_diff_amoc', 'mart_diff_speed', 'mart_diff_bz',
            'extent_mod', 'ssn_mod', 'speed_mod', 'bz_mod']

X = df[features].copy()
y = df['ice_breakup_event'].copy()

X = X.dropna()
y = y.loc[X.index]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3,
                                                    random_state=RANDOM_STATE, stratify=y)
logger.info(f"Post-split class distribution (train):\n{y_train.value_counts().to_dict()}")

# --- Robust oversampling strategy (fallback to RandomOverSampler when SMOTE can't run) ---
class_counts = y_train.value_counts()
minority_count = class_counts.min() if not class_counts.empty else 0

if minority_count <= 1:
    # Not enough minority samples for SMOTE; use simple random oversampling
    logger.warning(f"Minority class count is {minority_count} (<=1). Using RandomOverSampler instead of SMOTE.")
    ros = RandomOverSampler(random_state=RANDOM_STATE)
    X_train_res, y_train_res = ros.fit_resample(X_train, y_train)
else:
    # choose a safe k_neighbors
    k_neighbors = min(5, int(minority_count) - 1)
    if k_neighbors < 1:
        k_neighbors = 1
    logger.info(f"Using SMOTE with k_neighbors={k_neighbors} (minority_count={minority_count})")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

logger.info(f"Resampled class distribution (train):\n{pd.Series(y_train_res).value_counts().to_dict()}")

# --- Train RandomForest model ---
clf = RandomForestClassifier(random_state=RANDOM_STATE)
clf.fit(X_train_res, y_train_res)
y_pred = clf.predict(X_test)
logger.info("\nClassification report on test set:\n")
logger.info(classification_report(y_test, y_pred, zero_division=0))

# --- Correlation ---
corr_mask = df[['smoothed_ssn', 'Extent']].dropna()
if not corr_mask.empty:
    correlation = corr_mask['smoothed_ssn'].corr(corr_mask['Extent'])
    logger.info(f"Correlation between sunspots and ice extent: {correlation:.3f}")
else:
    logger.info("Insufficient non-NaN data to compute correlation between sunspots and extent.")

# --- Future predictions (5 monthly steps) ---
last_date = df['Date'].max()
future_dates = [last_date + pd.DateOffset(months=(i + 1)) for i in range(5)]
future_years = [d.year for d in future_dates]

future_df = pd.DataFrame({
    'Date': future_dates,
    'year': future_years,
    'RAPID_Norm': df['RAPID_Norm'].mean()
})

# interpolate sunspot values (safe)
if not sunspot_df.empty:
    x_known = sunspot_df['Date'].astype(np.int64) // 10**9
    y_known = sunspot_df['smoothed_ssn'].values
    x_future = np.array([int(d.to_datetime64().astype('datetime64[s]').astype(int)) for d in future_dates])
    try:
        future_ssn = np.interp(x_future, x_known, y_known)
    except Exception:
        future_ssn = np.repeat(df['smoothed_ssn'].mean(), len(future_dates))
else:
    future_ssn = np.repeat(df['smoothed_ssn'].mean(), len(future_dates))

future_df['smoothed_ssn'] = future_ssn
future_df['speed'] = df['speed'].mean()
future_df['bz_gse'] = df['bz_gse'].mean()
future_df['mart_diff_extent'] = 0
future_df['mart_diff_amoc'] = 0
future_df['mart_diff_speed'] = 0
future_df['mart_diff_bz'] = 0

last_extent = df['Extent'].iloc[-1] if not df['Extent'].empty else extent_fill
predicted_extents = np.linspace(last_extent, max(3.4, last_extent - 0.4), len(future_dates))
future_df['extent_mod'] = (predicted_extents.astype(int) % Pp)
future_df['ssn_mod'] = (future_df['smoothed_ssn'].astype(int) % Pp)
future_df['speed_mod'] = (future_df['speed'].astype(int) % Pp)
future_df['bz_mod'] = (future_df['bz_gse'].astype(int) % Pp)

X_future = future_df[features].fillna(0)
X_future_scaled = scaler.transform(X_future)
future_preds = clf.predict(X_future_scaled)

breakup_years = [d.year for d, pred in zip(future_dates, future_preds) if pred == 1]
if breakup_years:
    logger.info(f"Predicted year(s) for ice breakup (Extent < 4.0 million km²): {sorted(set(breakup_years))}")
else:
    logger.info("No ice breakup predicted in the next 5 months by the model (Extent remains above 4.0 million km²).")

logger.info(f"Predicted future extents (placeholder trend, million km²): {predicted_extents.tolist()}")

logger.info("Citation: Original RAPID data from https://doi.org/10.5285/223b34a3-2dc5-c945-e063-7086abc0f274")
logger.info("Citation: Sea ice data from https://www.kaggle.com/datasets/nsidcorg/daily-sea-ice-extent-data")
logger.info("Citation: Sunspot data from user-provided sunspots.csv")
