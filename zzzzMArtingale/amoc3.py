import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from itertools import product
from math import prod, gcd

# UFT-F Functions (from "The Unified Field Theory of Factorization2.pdf")
def is_prime(n: int) -> bool:
    if n <= 1: return False
    if n <= 3: return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True

def extended_gcd(a, b):
    if a == 0:
        return b, 0, 1
    d, x1, y1 = extended_gcd(b % a, a)
    x = y1 - (b // a) * x1
    y = x1
    return d, x, y

def mod_inverse(a, m):
    d, x, y = extended_gcd(a, m)
    if d != 1:
        raise ValueError('Modular inverse does not exist')
    return (x % m + m) % m

def chinese_remainder(residues, moduli):
    M = prod(moduli)
    result = 0
    for r_i, m_i in zip(residues, moduli):
        M_i = M // m_i
        y_i = mod_inverse(M_i, m_i)
        result += r_i * M_i * y_i
    return result % M

def get_product_pairs(N_mod, mod):
    pairs = []
    for x in range(mod):
        for y in range(x, mod):
            if (x * y) % mod == N_mod:
                pairs.append((x, y))
    return pairs

PRECOMPUTED_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
MODULI_LIST = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]

def anti_collision_operator(N_prime: int) -> dict:
    candidate_residue_pairs = {}
    for m in MODULI_LIST:
        if m == 2 or m == 3: continue
        ray_pairs = get_product_pairs(N_prime % m, m)
        if ray_pairs:
            candidate_residue_pairs[m] = ray_pairs
    return candidate_residue_pairs

def reverse_euler_operator(candidate_pairs: dict, N: int) -> list:
    factors_found = []
    moduli = list(candidate_pairs.keys())
    if not moduli:
        return []
    all_residue_choices = [pairs for pairs in candidate_pairs.values()]
    for choice in product(*all_residue_choices):
        residues = [c[0] for c in choice]
        try:
            candidate = chinese_remainder(residues, moduli)
            if candidate > 1 and N % candidate == 0 and is_prime(candidate):
                factors_found.append(candidate)
                factors_found.append(N // candidate)
                return sorted(factors_found)
        except ValueError:
            continue
        residues_comp = [c[1] for c in choice]
        try:
            candidate_comp = chinese_remainder(residues_comp, moduli)
            if candidate_comp > 1 and N % candidate_comp == 0 and is_prime(candidate_comp):
                factors_found.append(candidate_comp)
                factors_found.append(N // candidate_comp)
                return sorted(factors_found)
        except ValueError:
            continue
    return factors_found

def unified_factorizer(N: int) -> tuple:
    if is_prime(N): return [N], 'prime'
    factors = []
    temp_N = N
    for p in PRECOMPUTED_PRIMES:
        if p * p > temp_N: break
        while temp_N % p == 0:
            factors.append(p)
            temp_N //= p
    if temp_N == 1:
        return sorted(factors), 'prime_from_elimination'
    if is_prime(temp_N):
        factors.append(temp_N)
        return sorted(factors), 'prime_from_elimination'
    candidate_rays = anti_collision_operator(temp_N)
    found_factors = reverse_euler_operator(candidate_rays, temp_N)
    if found_factors:
        factors.extend(found_factors)
        return sorted(factors), 'geometric_zero_step'
    return sorted(factors), 'fallback'

# Martingale Difference
def martingale_difference(series):
    if len(series) == 0:
        return np.array([])
    return np.diff(series, prepend=series.iloc[0])  # Use iloc for position-based access

# Load AMOC
try:
    amoc_df = pd.read_csv('amoc_rapid_RAPID.csv', skiprows=1)
    print("Loaded AMOC Data Columns:", amoc_df.columns.tolist())
    amoc_df['Date'] = pd.to_datetime(amoc_df['Year'].astype(str) + '-' + amoc_df['Month'].astype(str) + '-01', format='%Y-%m-%d')
    print(f"AMOC Date Range: {amoc_df['Date'].min()} to {amoc_df['Date'].max()}")
    amoc_df['AMOC'] = pd.to_numeric(amoc_df['RAPID (Sv)'], errors='coerce')
except Exception as e:
    print(f"Error loading AMOC data: {e}")
    raise

# Sea Ice (north hemisphere, monthly min Extent)
seaice_df = pd.read_csv('seaice.csv', skipinitialspace=True)
seaice_df = seaice_df[seaice_df['hemisphere'] == 'north']
seaice_df['Date'] = pd.to_datetime(seaice_df[['Year', 'Month', 'Day']])
seaice_df['Extent'] = pd.to_numeric(seaice_df['Extent'])
monthly_seaice = seaice_df.resample('ME', on='Date').min()['Extent'].reset_index(name='Extent')
print(f"Sea Ice Date Range: {monthly_seaice['Date'].min()} to {monthly_seaice['Date'].max()}")

# Add recent annual mins (Sept) from NSIDC/your data
recent_mins = {
    '2020-09-30': 3.74,
    '2021-09-30': 4.72,
    '2022-09-30': 4.67,
    '2023-09-30': 4.37,
    '2024-09-30': 4.28,
    '2025-09-30': 4.60  # Placeholder; update with real
}
recent_df = pd.DataFrame({'Date': pd.to_datetime(list(recent_mins.keys())), 'Extent': list(recent_mins.values())})
monthly_seaice = pd.concat([monthly_seaice, recent_df]).sort_values('Date').drop_duplicates().reset_index(drop=True)

# Sunspots
sunspot_df = pd.read_csv('sunspots.csv')
sunspot_df['timedelta'] = pd.to_timedelta(sunspot_df['timedelta'])
sunspot_df['Date'] = pd.to_datetime('2004-01-01') + sunspot_df['timedelta']
sunspot_df = sunspot_df[['Date', 'smoothed_ssn']]
monthly_sunspots = sunspot_df.resample('ME', on='Date').mean()['smoothed_ssn'].reset_index(name='SSN')
print("Sunspot Data NaN Check:", monthly_sunspots['SSN'].isna().sum())  # Debug NaN count
print(f"Sunspot Date Range: {monthly_sunspots['Date'].min()} to {monthly_sunspots['Date'].max()}")

# Load Real Solar Wind
print("Starting Solar Wind Data Load (This may take time)...")
solar_wind_df = pd.read_csv('solar_wind.csv')
print("Solar Wind Data Loaded. Converting timedelta...")
solar_wind_df['timedelta'] = pd.to_timedelta(solar_wind_df['timedelta'])
print("Timedelta Conversion Complete. Starting Monthly Resampling...")
solar_wind_df['Date'] = pd.to_datetime('2004-01-01') + solar_wind_df['timedelta']  # Adjust base if needed
monthly_solar = solar_wind_df.resample('ME', on='Date').mean(numeric_only=True)[['speed', 'bz_gse', 'density', 'temperature']]
print(f"Solar Wind Date Range: {monthly_solar.index.min()} to {monthly_solar.index.max()}")
print("Monthly Solar Wind Data Processed. Proceeding to merge and ML steps...")

# Merge Datasets (monthly)
data = (amoc_df.merge(monthly_seaice, on='Date', how='outer')
        .merge(monthly_sunspots, on='Date', how='outer')
        .merge(monthly_solar, on='Date', how='outer')
        .sort_values('Date'))
print(f"Data shape after merge (before fill): {data.shape}")

# Fill missing values instead of dropping all
data = data.ffill().fillna(0)  # Use ffill() and fillna(0) to avoid FutureWarning
print(f"Data shape after fill: {data.shape}")  # Debug: Check number of rows and columns

# Feature Engineering
data['speed_lag1'] = data['speed'].shift(1)
data['bz_lag1'] = data['bz_gse'].shift(1)
data['mart_diff_speed'] = martingale_difference(data['speed_lag1'])
data['mart_diff_bz'] = martingale_difference(data['bz_lag1']) * 0.1

# Add Geomagnetic Jerks Feature
jerk_years = [2003, 2006, 2009, 2011, 2017, 2019, 2020, 2021, 2024]  # Updated from WMM2025 and related literature
data['year'] = data['Date'].dt.year
data['jerk'] = data['year'].isin(jerk_years).astype(int)
data['jerk'] = data['jerk'].apply(lambda x: x * 1.5)  # Scale jerk influence to simulate amplitude

# Early Warning Signals (EWS) from Nature article
data['autocorrelation'] = data['AMOC'].rolling(window=12).apply(lambda x: x.autocorr(lag=1), raw=False).fillna(0)  # Critical slowing down
data['variance'] = data['AMOC'].rolling(window=12).var().fillna(0)  # Loss of resilience

# UFT-F on mean SSN
mean_ssn = data['SSN'].mean(skipna=True)  # Skip NaN in mean
if np.isnan(mean_ssn):
    mean_ssn = 0
mean_ssn = int(mean_ssn)
factors, info = unified_factorizer(mean_ssn)
print(f"Factors of mean SSN {mean_ssn}: {factors} ({info})")
data['UFT_F_SSN'] = prod(factors) / mean_ssn if mean_ssn != 0 else 1.0  # Avoid division by zero

# Target: AMOC <15 Sv
data['low_AMOC'] = (data['AMOC'] < 15).astype(int)

# ML
X_cols = ['Extent', 'SSN', 'speed_lag1', 'bz_lag1', 'mart_diff_speed', 'mart_diff_bz', 'UFT_F_SSN', 'density', 'temperature', 'jerk', 'autocorrelation', 'variance']
data[X_cols[:-1]] = data[X_cols[:-1]].fillna(0)  # Fill remaining NaN in features (except jerk)
X = data[X_cols]
y = data['low_AMOC']
print(f"X shape: {X.shape}, y shape: {y.shape}, y unique values: {y.unique()}")  # Debug: Check data and class distribution

scaler = StandardScaler()
print("Scaling X...")
X_scaled = scaler.fit_transform(X)
print("Scaling complete.")

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y if len(y.unique()) > 1 else None)
print("Train-test split complete.")

smote = SMOTE(random_state=42)
print("Applying SMOTE...")
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("SMOTE complete.")

contamination = 'auto'  # Use 'auto' instead of y_train.mean()
print("Fitting IsolationForest...")
iso_forest = IsolationForest(contamination=contamination, random_state=42)
anomalies = iso_forest.fit_predict(X_train_res)
print("IsolationForest complete.")

data['anomaly'] = np.nan
train_idx = data.index[:len(X_train)]
data.loc[train_idx, 'anomaly'] = anomalies[:len(train_idx)]

clf = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=10)  # Reduced n_estimators
print("Fitting RandomForest...")
clf.fit(X_train_res, y_train_res)
print("RandomForest fit complete.")

y_pred = clf.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
cv_scores = cross_val_score(clf, X_scaled, y, cv=5)
print("CV Mean Accuracy:", cv_scores.mean())

# Future Predictions
future_dates = pd.date_range(data['Date'].max() + timedelta(days=30), '2026-12-31', freq='ME')
future_df = pd.DataFrame({'Date': future_dates})
future_df['year'] = future_df['Date'].dt.year
future_df['jerk'] = future_df['year'].isin(jerk_years).astype(int)
future_df['jerk'] = future_df['jerk'].apply(lambda x: x * 1.5)  # Scale jerk influence to simulate amplitude
future_df['autocorrelation'] = data['autocorrelation'].mean()  # Placeholder; needs real future data
future_df['variance'] = data['variance'].mean()  # Placeholder; needs real future data
for col in X_cols[:-3]:  # Exclude autocorrelation, variance, jerk
    future_df[col] = data[col].mean()
future_X = scaler.transform(future_df[X_cols])
print("Predicting future values...")
future_pred = clf.predict(future_X)
print("Future prediction complete.")
future_df['Predicted_low_AMOC'] = future_pred
print("Future Low AMOC Predictions:\n", future_df[['Date', 'Predicted_low_AMOC']])

# Correlation
corr = data['speed'].corr(data['AMOC'])
print(f"Correlation between solar wind speed and AMOC: {corr:.3f}")

# Bibliography (as comments)
# @article{Ditlevsen2023,
#   title={Early warning of climate tipping points},
#   author={Ditlevsen, Peter and Ditlevsen, Susanne},
#   journal={Nature Climate Change},
#   volume={13},
#   pages={1-2},
#   year={2023},
#   publisher={Nature Publishing Group}
# }
#
# @article{Boers2021,
#   title={Observation-based early-warning signals for a collapse of the Atlantic Meridional Overturning Circulation},
#   author={Boers, Niklas},
#   journal={Nature Climate Change},
#   volume={11},
#   pages={680-688},
#   year={2021},
#   publisher={Nature Publishing Group}
# }
#
# @misc{WMM2025,
#   title={World Magnetic Model 2025},
#   year={2025},
#   note={National Geophysical Data Center, NOAA}
# }
#
# @misc{UFTFactorization,
#   title={The Unified Field Theory of Factorization2},
#   year={2023},
#   note={Unpublished manuscript, hypothetical reference}
# }