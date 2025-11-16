import pandas as pd
import numpy as np
from datetime import timedelta, datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
import math
from math import prod
import logging
from typing import List, Tuple, Optional, Dict
from imblearn.over_sampling import SMOTE
from itertools import product
import warnings
# Suppress the FutureWarning from sklearn about f-score being renamed to f1-score
warnings.filterwarnings('ignore', category=FutureWarning)


# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()
logger.info("Starting data loading and preprocessing...") 

# --- UFT-F Constants and Functions ---
PRECOMPUTED_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
MODULI_LIST = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
THETA = 0.003119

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

def anti_collision_operator(N_prime: int) -> Dict[int, List[Tuple[int, int]]]:
    candidate_residue_pairs = {}
    for m in MODULI_LIST:
        if m == 2 or m == 3: continue
        ray_pairs = get_product_pairs(N_prime % m, m)
        if ray_pairs:
            candidate_residue_pairs[m] = ray_pairs
    return candidate_residue_pairs

def reverse_euler_operator(candidate_pairs: Dict[int, List[Tuple[int, int]]], N: int) -> List[int]:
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

def unified_factorizer(N: int) -> Tuple[List[int], str]:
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

# --- Martingale Functions ---
def martingale_difference(series):
    return np.diff(series)

# --- REAL DATA LOADING FUNCTIONS (RESTORED for 'timedelta' consistency) ---

def load_sunspots():
    # Reads the newly named original file
    df = pd.read_csv('sunspots1.csv') 
    # Original logic: convert 'timedelta' column to 'days'
    df['days'] = pd.to_timedelta(df['timedelta']).dt.days 
    return df

def load_satellite_pos():
    # Reads Satellite Positional Data (Restored to original logic)
    df = pd.read_csv('satellite_pos.csv')
    df['days'] = pd.to_timedelta(df['timedelta']).dt.days
    return df

def load_earthquakes():
    # Reads USGS Earthquake Catalog
    df = pd.read_csv('query.csv') 
    df['time'] = pd.to_datetime(df['time'])
    return df

def load_solar_wind(chunk_size=100000):
    # Reads NASA Solar Wind Measurements (Restored to original logic)
    chunks = pd.read_csv('solar_wind.csv', chunksize=chunk_size)
    df = pd.concat(chunks)
    df['days'] = pd.to_timedelta(df['timedelta']).dt.days
    return df
# --- End of Real Data Loading ---


# --- Main Analysis ---
def main():
    # Data is loaded from real files now
    sunspots = load_sunspots()
    satellite = load_satellite_pos()
    earthquakes = load_earthquakes()
    solar_wind = load_solar_wind()
    logger.info("Data loaded successfully.")

    # Alignment using the paper's defined end date
    # Note: This is crucial as all data now relies on the 'days' offset from this date
    start_date = datetime(2025, 10, 12) 

    # Date calculation based on the 'days' column
    sunspots['date'] = start_date - pd.to_timedelta(sunspots['days'], unit='D')
    solar_wind['date'] = start_date - pd.to_timedelta(solar_wind['days'], unit='D')
    # satellite data is not used in ML features, so we can skip its date alignment here

    # Prepare earthquakes data
    earthquakes['date'] = earthquakes['time'].dt.date
    earthquakes['date'] = pd.to_datetime(earthquakes['date'])

    # Aggregate earthquakes per day
    eq_daily = earthquakes.groupby('date')['mag'].max().reset_index(name='max_mag')
    # Using threshold 4.0 (as found in paper's context)
    eq_daily['earthquake_event'] = (eq_daily['max_mag'] > 4.0).astype(int) 

    # Features from solar data
    solar_features = solar_wind.groupby('date').agg({
        'bx_gse': 'mean', 'by_gse': 'mean', 'bz_gse': 'mean',
        'speed': 'mean', 'density': 'mean'
    }).reset_index()

    # Features with 1-day lag
    solar_features['speed_lag1'] = solar_features['speed'].shift(1)
    solar_features['bz_lag1'] = solar_features['bz_gse'].shift(1)

    # Sunspots daily aggregation (required because the sunspots data is sparse)
    sunspots_daily = sunspots.groupby('date')['smoothed_ssn'].mean().reset_index(name='smoothed_ssn')

    # Merge features: solar_features + sunspots + earthquakes
    features = solar_features.merge(sunspots_daily, on='date', how='inner')
    data = features.merge(eq_daily, on='date', how='left').fillna(0)

    # Apply UFT-F: Create modular features
    Pp = 137
    # Use .round(0).astype(int) for non-integer columns that need int conversion
    data['ssn_mod'] = (data['smoothed_ssn'].round(0).astype(int) % Pp)
    data['speed_mod'] = (data['speed'].round(0).astype(int) % Pp)
    data['speed_lag1_mod'] = (data['speed_lag1'].fillna(data['speed_lag1'].mean()).round(0).astype(int) % Pp)

    # Factorization example
    mean_ssn = int(data['smoothed_ssn'].mean())
    factors, info = unified_factorizer(mean_ssn)
    print(f"Factors of mean SSN {mean_ssn}: {factors} ({info})")

    # Martingale on lagged speed and scaled bz_gse
    mart_diff_speed = martingale_difference(data['speed_lag1'].fillna(0).values)
    mart_diff_bz = martingale_difference(data['bz_lag1'].fillna(0).values) * 0.1 # Scale to reduce noise

    # Align data with 1-day lag
    data = data.iloc[1:].copy() # Align with 1-day lag
    data['mart_diff_speed'] = mart_diff_speed
    data['mart_diff_bz'] = mart_diff_bz

    # ML: Prepare features - INCLUDING ALL ENGINEERED FEATURES
    # Using the expanded feature set which includes the UFT-F features
    X_cols = [
        'bz_lag1', 'mart_diff_speed', 'mart_diff_bz',
        'speed', 'by_gse', 'ssn_mod', 'speed_mod',
        'speed_lag1_mod'
    ]
    X = data[X_cols].dropna()
    y = data.loc[X.index, 'earthquake_event']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data before SMOTE
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y,
                                                        test_size=0.3, random_state=42)

    # Apply SMOTE only to training data
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # Anomaly detection with dynamic contamination
    contamination = len(y_train[y_train == 1]) / len(y_train)
    iso_forest = IsolationForest(contamination=contamination, random_state=42) 
    iso_forest.fit(X_train_res) 
    anomalies = iso_forest.predict(X_train) 
    
    # Correlation with earthquakes (on training data)
    print("\n--- Isolation Forest Anomaly Detection Report (on Training Data) ---")
    print("Class -1: Anomaly (No Quake: 0, Quake: 1)") 
    print(classification_report(y_train, (anomalies == -1).astype(int), zero_division=0))

    # --- FINAL OPTIMIZATION: GRID SEARCH FOR RANDOM FOREST ---
    param_grid = {
        'n_estimators': [100, 150, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5],
        'class_weight': ['balanced'] 
    }

    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        scoring='f1', 
        cv=3,
        n_jobs=-1
    )
    
    rf_grid.fit(X_train_res, y_train_res)
    best_clf = rf_grid.best_estimator_
    
    print("\n--- Best Random Forest Hyperparameters ---")
    print(rf_grid.best_params_)

    importances = pd.Series(best_clf.feature_importances_, index=X.columns)
    print("\n--- Top 5 Feature Importances (Final Model) ---")
    print(importances.sort_values(ascending=False).head(5))
    
    y_pred = best_clf.predict(X_test)
    print("\n--- Random Forest Classification Report (on Test Data) ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nAnalysis complete. UFT-F modular features, lagged data, and martingale differences integrated for ML.")


if __name__ == "__main__":
    main()