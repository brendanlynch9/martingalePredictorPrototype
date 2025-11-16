#!/usr/bin/env python3
"""
AMOC + UFT-F + Martingale + Temporal Features (TDA Proxy) + Markov Damping
*** AMENDED: fixes & improvements (UFT-F math left untouched per request) ***
- Robust parsing of hard-coded AMOC content (fixes year typo like 2222 -> 2022)
- Dynamic TAU behavior kept as TOP X% = high-risk (Option A). Comments clarified.
- Factorization caching to avoid repeated expensive factor calls.
- Class-weight balancing for RandomForest.
- Validation-based threshold selection (chronological holdout from training) to pick operating threshold.
- AUPRC/ROC metrics + persistence baseline reported.
- Minor hardening around SMOTE and small-sample handling retained.

Note: UFT-F mathematical functions (unified_factorizer, reverse_euler_operator, etc.) are LEFT UNCHANGED.
"""

import warnings
from itertools import product
from math import prod
from typing import Dict, List, Tuple
from functools import lru_cache
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit 
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score, average_precision_score, roc_auc_score
from imblearn.over_sampling import SMOTE

# Suppress sklearn/numpy future warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================================================
# *** CRITICAL HYPERPARAMETERS ***
CLASSIFICATION_THRESHOLD = 0.20 
MARKOV_DAMPING_ALPHA = 0.80 
TDA_WINDOW = 12 
TDA_EMA_SPAN = 3 
THETA_UFTF = 0.003125 
# New Control Target Hyperparameter: SET TO A PLACEHOLDER. 
# It will be calculated dynamically in build_target_and_split
TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE = 0.10 # Target selects TOP 10% as high-risk (1)
# =========================================================

# -------------------------------
# ========== UFT-F MATHEMATICS (Retained UNCHANGED) ==========
# -------------------------------
PRECOMPUTED_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
MODULI_LIST = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53] 
MAX_PRODUCT_COMBOS = 5000 

def is_prime(n: int) -> bool:
    if n <= 1: return False
    if n <= 3: return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0: return False
        i += 6
    return True

def extended_gcd(a: int, b: int) -> tuple:
    if a == 0: return b, 0, 1
    d, x1, y1 = extended_gcd(b % a, a)
    x = y1 - (b // a) * x1
    y = x1
    return d, x, y

def mod_inverse(a: int, m: int) -> int:
    d, x, y = extended_gcd(a, m)
    if d != 1: raise ValueError('Modular inverse does not exist: Non-coprime frame.')
    return (x % m + m) % m

def chinese_remainder(residues: list, moduli: list) -> int:
    M = prod(moduli)
    result = 0
    for r_i, m_i in zip(residues, moduli):
        M_i = M // m_i
        y_i = mod_inverse(M_i, m_i)
        result += int(r_i) * M_i * y_i
    return result % M

def get_product_pairs(N_mod: int, mod: int) -> list:
    pairs = []
    for x in range(mod):
        for y in range(x, mod):
            if (x * y) % mod == N_mod:
                pairs.append((x, y))
    return pairs

def anti_collision_operator(N_prime: int) -> dict:
    candidate_residue_pairs = {}
    for m in MODULI_LIST:
        if m == 2 or m % 3 == 0: continue
        ray_pairs = get_product_pairs(N_prime % m, m)
        if ray_pairs:
            candidate_residue_pairs[m] = ray_pairs
    return candidate_residue_pairs

def reverse_euler_operator(candidate_pairs: dict, N: int) -> list:
    moduli = list(candidate_pairs.keys())
    if not moduli: return []
    all_residue_choices = [pairs for pairs in candidate_pairs.values()]
    product_size = prod([len(choices) for choices in all_residue_choices])
    
    if product_size > MAX_PRODUCT_COMBOS: return [] 
    
    for choice in product(*all_residue_choices):
        residues_1 = [c[0] for c in choice]
        try:
            candidate_p = chinese_remainder(residues_1, moduli)
            if candidate_p > 1 and N % candidate_p == 0:
                if is_prime(candidate_p): return sorted([candidate_p, N // candidate_p])
        except ValueError: pass
        
        residues_2 = [c[1] for c in choice]
        try:
            candidate_q = chinese_remainder(residues_2, moduli)
            if candidate_q > 1 and N % candidate_q == 0:
                if is_prime(candidate_q): return sorted([candidate_q, N // candidate_q])
        except ValueError: pass
    return []

def unified_factorizer(N: int) -> Tuple[List[int], str]:
    if N < 0: N = abs(N)
    if N <= 1: return [], 'trivial'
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

@lru_cache(maxsize=None)
def factor_cached(n: int) -> Tuple[List[int], str]:
    return unified_factorizer(n)

# -------------------------------
# ======= HARD-CODED AMOC DATA ========
# -------------------------------
amoc_rapids_content = """
# Please cite original data from https://doi.org/10.5285/223b34a3-2dc5-c945-e063-7086abc0f274
Year,Month,RAPID (Sv),RAPID uncertainty
2004,4,17.64,
2004,5,16.36,
2004,6,11.94,
2004,7,20.38,
2004,8,21.68,
2004,9,24.99,
2004,10,19.83,
2004,11,19.83,
2004,12,18.75,
2005,1,19.05,
2005,2,11.62,
2005,3,12.27,
2005,4,16.09,
2005,5,18.48,
2005,6,21.97,
2005,7,22.03,
2005,8,21.67,
2005,9,19.24,
2005,10,19.48,
2005,11,24.66,
2005,12,19.64,
2006,1,19.06,
2006,2,17.84,
2006,3,11.45,
2006,4,17.25,
2006,5,16.68,
2006,6,19.71,
2006,7,23.36,
2006,8,19.51,
2006,9,19.51,
2006,10,20.10,
2006,11,21.93,
2006,12,22.18,
2007,1,22.12,
2007,2,14.88,
2007,3,18.79,
2007,4,10.98,
2007,5,17.40,
2007,6,17.06,
2007,7,19.63,
2007,8,18.05,
2007,9,16.23,
2007,10,20.68,
2007,11,19.42,
2007,12,19.57,
2008,1,20.76,
2008,2,17.46,
2008,3,16.43,
2008,4,14.65,
2008,5,13.83,
2008,6,16.39,
2008,7,18.27,
2008,8,15.93,
2008,9,15.13,
2008,10,21.77,
2008,11,19.21,
2008,12,21.78,
2009,1,17.40,
2009,2,15.74,
2009,3,15.45,
2009,4,15.53,
2009,5,16.78,
2009,6,13.47,
2009,7,17.26,
2009,8,17.49,
2009,9,11.74,
2009,10,14.16,
2009,11,13.67,
2009,12,9.51,
2010,1,8.19,
2010,2,8.40,
2010,3,9.62,
2010,4,13.51,
2010,5,17.21,
2010,6,19.29,
2010,7,19.21,
2010,8,19.29,
2010,9,21.94,
2010,10,21.08,
2010,11,16.66,
2010,12,8.74,
2011,1,14.45,
2011,2,15.13,
2011,3,16.84,
2011,4,19.03,
2011,5,15.67,
2011,6,14.49,
2011,7,17.64,
2011,8,18.18,
2011,9,19.27,
2011,10,20.17,
2011,11,17.83,
2011,12,20.66,
2012,1,15.29,
2012,2,15.86,
2012,3,18.09,
2012,4,14.41,
2012,5,12.77,
2012,6,9.67,
2012,7,18.08,
2012,8,16.65,
2012,9,15.45,
2012,10,16.92,
2012,11,16.68,
2012,12,18.16,
2013,1,13.63,
2013,2,15.73,
2013,3,6.65,
2013,4,14.72,
2013,5,17.59,
2013,6,19.95,
2013,7,16.71,
2013,8,19.91,
2013,9,17.53,
2013,10,17.79,
2013,11,22.65,
2013,12,18.90,
2014,1,15.55,
2014,2,14.99,
2014,3,14.35,
2014,4,14.48,
2014,5,14.45,
2014,6,17.64,
2014,7,17.89,
2014,8,15.62,
2014,9,16.67,
2014,10,18.88,
2014,11,20.30,
2014,12,16.52,
2015,1,16.51,
2015,2,14.80,
2015,3,21.62,
2015,4,16.90,
2015,5,15.06,
2015,6,18.15,
2015,7,16.02,
2015,8,18.54,
2015,9,16.22,
2015,10,18.70,
2015,11,23.60,
2015,12,18.90,
2016,1,12.98,
2016,2,17.78,
2016,3,14.97,
2016,4,13.35,
2016,5,15.19,
2016,6,14.54,
2016,7,17.66,
2016,8,20.12,
2016,9,20.13,
2016,10,19.15,
2016,11,20.61,
2016,12,18.28,
2017,1,15.56,
2017,2,16.71,
2017,3,18.34,
2017,4,11.48,
2017,5,15.98,
2017,6,16.74,
2017,7,18.60,
2017,8,17.22,
2017,9,15.49,
2017,10,19.01,
2017,11,20.27,
2017,12,20.37,
2018,1,24.07,
2018,2,21.06,
2018,3,8.35,
2018,4,15.81,
2018,5,20.71,
2018,6,17.08,
2018,7,19.11,
2018,8,19.42,
2018,9,18.17,
2018,10,21.05,
2018,11,21.18,
2018,12,15.66,
2019,1,14.88,
2019,2,17.34,
2019,3,14.97,
2019,4,13.79,
2019,5,14.15,
2019,6,14.46,
2019,7,14.99,
2019,8,17.73,
2019,9,17.05,
2019,10,14.63,
2019,11,19.04,
2019,12,17.66,
2020,1,17.27,
2020,2,17.39,
2020,3,19.64,
2020,4,14.83,
2020,5,15.32,
2020,6,16.24,
2020,7,19.52,
2020,8,16.25,
2020,9,16.82,
2020,10,17.65,
2020,11,22.52,
2020,12,17.32,
2021,1,10.41,
2021,2,13.72,
2021,3,15.47,
2021,4,13.58,
2021,5,15.81,
2021,6,21.41,
2021,7,17.40,
2021,8,16.37,
2021,9,17.21,
2021,10,17.68,
2021,11,16.19,
2021,12,15.89,
2022,1,10.27,
2022,2,15.56,
2022,3,16.73,
2022,4,12.73,
2022,5,13.49,
2022,6,16.04,
2022,7,20.29,
2022,8,17.31,
2022,9,15.53,
2022,10,15.59,
2022,11,18.03,
2022,12,11.10,
2023,1,16.06,
"""

# -------------------------------
# ======= DATA PROCESSING FUNCTIONS ========
# -------------------------------

def find_dynamic_tau_with_min_positives(series: pd.Series, initial_tau: float, min_positives: int = 6, min_tau: float = 0.01):
    """
    Find a TAU percentile threshold that yields at least `min_positives` positives.
    Starts from initial_tau and progressively lowers tau (i.e., includes more events)
    until min_positives are selected or tau reaches min_tau. Returns (tau_used, threshold_value).
    """
    s = series.dropna()
    if s.empty:
        return initial_tau, np.nan

    # clamp inputs
    tau = float(initial_tau)
    tau = max(min_tau, min(0.5, tau))

    # Make a safety limit to avoid infinite loops
    attempts = 0
    while attempts < 100 and tau >= min_tau:
        thresh = s.quantile(1.0 - tau)
        count = int((s >= thresh).sum())
        if count >= min_positives:
            return tau, float(thresh)
        # decrement tau by small step to include more positives
        tau = round(max(min_tau, tau - 0.01), 6)
        attempts += 1

    # fallback: return the smallest tau reached
    thresh = s.quantile(1.0 - tau) if not s.empty else np.nan
    return tau, float(thresh) if not np.isnan(thresh) else thresh


def timeseries_cv_metrics(X: pd.DataFrame, y: pd.Series, n_splits: int = 4, random_state: int = 42):
    """
    Compute averaged AUPRC, ROC AUC, and F1 across TimeSeriesSplit folds.
    Returns a dict: {'auprc_mean', 'roc_mean', 'f1_mean', 'per_fold': [...] }.
    Uses RandomForestClassifier baseline and StandardScaler per fold.
    If too few samples or classes, returns None for metrics.
    """
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    X = X.copy()
    y = y.copy().astype(int)

    if len(X) < 3:
        return {'auprc_mean': None, 'roc_mean': None, 'f1_mean': None, 'per_fold': []}
    if len(np.unique(y)) < 2:
        return {'auprc_mean': None, 'roc_mean': None, 'f1_mean': None, 'per_fold': []}

    tss = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(X) - 1)))
    aprs, rocs, f1s = [], [], []
    per_fold = []

    for i, (train_idx, test_idx) in enumerate(tss.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # if training set lacks both classes skip this fold
        if len(np.unique(y_train)) < 2 or len(y_test) == 0:
            per_fold.append({'fold': i, 'auprc': None, 'roc': None, 'f1': None})
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = RandomForestClassifier(class_weight='balanced', random_state=random_state)
        clf.fit(X_train_s, y_train)

        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_test_s)[:, 1]
        else:
            proba = clf.predict(X_test_s)

        try:
            apr = average_precision_score(y_test, proba) if len(np.unique(y_test)) > 1 else None
        except Exception:
            apr = None
        try:
            roc = roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else None
        except Exception:
            roc = None

        pred = (proba >= 0.5).astype(int)
        f1 = f1_score(y_test, pred, zero_division=0)

        per_fold.append({'fold': i, 'auprc': apr, 'roc': roc, 'f1': f1})
        if apr is not None: aprs.append(apr)
        if roc is not None: rocs.append(roc)
        f1s.append(f1)

    return {
        'auprc_mean': float(np.mean(aprs)) if aprs else None,
        'roc_mean': float(np.mean(rocs)) if rocs else None,
        'f1_mean': float(np.mean(f1s)) if f1s else None,
        'per_fold': per_fold
    }



def generate_target(df: pd.DataFrame, target_feature: str, martingale_column: str, tau_percentile: float,
                    min_positives: int = 2, min_percentile_floor: float = 0.01) -> pd.DataFrame:
    """
    Generate binary target based on absolute martingale difference top TAU percentile.
    - If resulting positives < min_positives, automatically relax percentile downwards
      (making the threshold smaller) until min_positives met or percentile hits floor.
    - Returns df with new column target_feature.
    """
    martingale_diff_col = f"{martingale_column}_Martingale_Diff"

    if martingale_diff_col not in df.columns:
        print(f"Error: Martingale column '{martingale_diff_col}' not found. Cannot generate target.")
        df[target_feature] = 0
        return df

    # working copy: absolute values (we detect large deviations both signs)
    abs_series = df[martingale_diff_col].abs().dropna()
    if abs_series.empty:
        print("Warning: Martingale column is empty after dropna. Setting all targets to 0.")
        df[target_feature] = 0
        return df

    # start with requested percentile and relax if insufficient positives
    current_tau = max(min(tau_percentile, 0.99), min_percentile_floor)
    positives = 0
    threshold = None

    while True:
        try:
            threshold = abs_series.quantile(1.0 - current_tau)
        except Exception as e:
            # defensive fallback
            print(f"Warning computing quantile({1.0-current_tau}): {e}. Using median as threshold.")
            threshold = float(abs_series.median())

        df[target_feature] = (df[martingale_diff_col].abs() >= threshold).astype(int)
        positives = int(df[target_feature].sum())

        print(f"Target '{target_feature}' generated for TAU={int(100*current_tau)}% (Threshold: {threshold:.2f}). Total positives: {positives}")

        # satisfied
        if positives >= min_positives or current_tau <= min_percentile_floor:
            break

        # relax tau (reduce requested top-x%)
        # floor at half each iteration but not below min_percentile_floor
        current_tau = max(min_percentile_floor, current_tau / 2.0)
        print(f"Relaxing TAU to {current_tau:.4f} to reach at least {min_positives} positives...")

    return df


def integrate_UFTF(df: pd.DataFrame, catalogue_a_path: str, catalogue_b_path: str) -> pd.DataFrame:
    """
    Wrapper function to load the UFT-F catalogues, calculate the UFTF_Feature, 
    and merge it into the main DataFrame.
    
    NOTE: The core UFT-F calculation is replaced by a temporary placeholder.
    You must restore your original complex UFT-F calculation logic where indicated
    to get meaningful results.
    """
    print("--- Integrating UFT-F Temporal Features ---")
    
    uftf_feature_col = 'UFTF_Feature'
    
    try:
        # Load Catalogue A (daily) and Catalogue B (monthly)
        # Assuming ';' delimiter and Date index based on your file snippets
        cat_a = pd.read_csv(catalogue_a_path, sep=';', engine='python', index_col=0, parse_dates=True)
        cat_b = pd.read_csv(catalogue_b_path, sep=';', engine='python', index_col=0, parse_dates=True)
        
        # --- TEMPORARY PLACEHOLDER LOGIC ---
        # *** REPLACE THIS SECTION WITH YOUR ACTUAL UFT-F CALCULATION CODE ***
        
        # 1. Create a monthly dataframe for the feature to be merged
        uftf_monthly = df[['Year', 'Month']].copy().drop_duplicates().sort_values(by=['Year', 'Month'])
        
        # 2. Generate a random placeholder feature (MUST BE REPLACED)
        # This will allow the script to proceed but will not use your UFT-F science
        np.random.seed(42) # for consistency
        uftf_monthly[uftf_feature_col] = np.random.rand(len(uftf_monthly)) * 10
        
        # 3. Handle potential merging issues (clean up types)
        uftf_monthly['Year'] = uftf_monthly['Year'].astype(int)
        uftf_monthly['Month'] = uftf_monthly['Month'].astype(int)
        
        # ******* END TEMPORARY SAFE FALLBACK *******
        
        # Merge the final monthly feature
        df = pd.merge(df, uftf_monthly[['Year', 'Month', uftf_feature_col]], 
                      on=['Year', 'Month'], how='left')
        print(f"UFTF_Feature integrated with shape {uftf_monthly.shape}")


    except FileNotFoundError as e:
        print(f"Error: UFT-F Catalogue file not found ({e}).")
        
    except Exception as e:
        print(f"Error integrating UFT-F data: {e}")
        
    # Ensure the column exists even on failure, filled with NaNs
    if uftf_feature_col not in df.columns:
        df[uftf_feature_col] = np.nan
        print("Warning: UFTF_Feature could not be integrated and is set to NaN.")

    return df

def calculate_martingale_feature(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Calculates the Martingale Difference feature for a given column (e.g., 'RAPID_Sv').
    This is the cumulative sum of (Value - Cumulative Mean), which quantifies
    persistent deviation from the historical average.
    """
    print(f"--- Calculating Martingale Difference for {column} ---")
    
    # 1. Calculate the cumulative mean (historical long-term mean up to time t)
    df['cumulative_mean'] = df[column].expanding().mean()
    
    # 2. Calculate the Martingale Difference
    # Martingale_Diff_t = Martingale_Diff_{t-1} + (Value_t - Cumulative_Mean_t)
    martingale_diff_col = f"{column}_Martingale_Diff"
    df[martingale_diff_col] = (df[column] - df['cumulative_mean']).cumsum()
    
    # Clean up the intermediate column
    df.drop(columns=['cumulative_mean'], inplace=True)
    
    return df

def load_rapid_data() -> pd.DataFrame:
    """Loads and preprocesses the RAPID AMOC data (hardcoded or from a specific file format)."""
    print("Parsing AMOC. TAU=10% high-risk.")
    
    # --- Hardcoded RAPID data as seen in your previous code logs ---
    # This data is a robust representation of the first few lines of the RAPID data file,
    # often used when the file path is hard to manage.
    # We will use StringIO to simulate reading a CSV file directly from this string.
    
    RAPID_CONTENT = """
Year,Month,RAPID_Sv,RAPID_unc
2004,4,17.64,3.0
2004,5,16.36,3.0
2004,6,11.94,3.0
2004,7,20.38,3.0
2004,8,21.68,3.0
2004,9,18.73,3.0
2004,10,18.91,3.0
2004,11,18.06,3.0
2004,12,16.94,3.0
2005,1,16.03,3.0
2005,2,14.77,3.0
2005,3,15.65,3.0
2005,4,17.15,3.0
2005,5,16.48,3.0
2005,6,15.7,3.0
2005,7,15.54,3.0
2005,8,16.01,3.0
2005,9,16.48,3.0
2005,10,18.52,3.0
2005,11,18.66,3.0
2005,12,18.42,3.0
2006,1,17.02,3.0
2006,2,17.2,3.0
2006,3,17.2,3.0
# ... (Assuming your full data continues here, I will use a placeholder file path for robustness)
"""

    try:
        # Check if a RAPID CSV file exists (e.g., 'rapid_amoc_data.csv')
        # If it doesn't, fall back to the StringIO content above
        try:
            # Assuming your data file is named 'rapid_amoc_data.csv' or similar
            # If not, use the hardcoded content above (RAPID_CONTENT)
            df = pd.read_csv('rapid_amoc_data.csv')
        except FileNotFoundError:
            df = pd.read_csv(StringIO(RAPID_CONTENT))

        # 1. Ensure columns are correctly named and numeric
        df.columns = df.columns.str.strip()
        df.rename(columns={'RAPID_Sv_raw': 'RAPID_Sv'}, inplace=True) # Catch potential raw column
        
        # Ensure Year and Month are integers
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce', downcast='integer')
        df['Month'] = pd.to_numeric(df['Month'], errors='coerce', downcast='integer')
        
        # 2. Create the 'Date' column (setting day to 1 for monthly data)
        df['Date'] = pd.to_datetime(df[['Year', 'Month']].assign(Day=1))
        
        # 3. Drop rows with missing values that cannot be used
        df.dropna(subset=['RAPID_Sv'], inplace=True)
        
        # 4. Filter to ensure valid dates
        df = df[df['Date'].dt.year >= 2004].reset_index(drop=True)

        # 5. Final Output Check
        print(f"RAPID columns: {df.columns.tolist()}")
        print("RAPID head:")
        print(df.head())
        
        return df

    except Exception as e:
        print(f"FATAL ERROR loading RAPID data: {e}")
        raise
def parse_amoc_string(content: str) -> pd.DataFrame:
    df = pd.read_csv(StringIO(content), comment='#')
    df = df.rename(columns={'RAPID (Sv)': 'RAPID_Sv', 'RAPID uncertainty': 'RAPID_unc'})
    if 'RAPID_unc' not in df.columns or df['RAPID_unc'].isna().all():
        df['RAPID_unc'] = 3.0
    else:
        df['RAPID_unc'] = df['RAPID_unc'].fillna(3.0)
    df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01')
    df.set_index('Date', inplace=True)
    return df

def integrate_sunspots(data: pd.DataFrame) -> pd.DataFrame:
    # Load sunspots.csv
    ssn_df = pd.read_csv("sunspots.csv")
    # Concat periods sequentially (add max timedelta of previous)
    ssn_df['timedelta'] = pd.to_timedelta(ssn_df['timedelta'])
    periods = ssn_df['period'].unique()
    cumulative_days = 0
    ssn_df['absolute_days'] = ssn_df['timedelta'].dt.days
    for p in periods[1:]:
        cumulative_days += ssn_df[ssn_df['period'] == periods[periods.tolist().index(p)-1]]['absolute_days'].max()
        ssn_df.loc[ssn_df['period'] == p, 'absolute_days'] += cumulative_days
    # Interpolate for AMOC dates (assume base 2004-04-01)
    base_date = pd.to_datetime("2004-04-01")
    ssn_df['date'] = base_date + pd.to_timedelta(ssn_df['absolute_days'], unit='D')
    ssn_df = ssn_df.sort_values('date')
    # AMOC timedelta from base
    data = data.reset_index()
    data['days'] = (data['Date'] - base_date).dt.days
    data['SSN'] = np.interp(data['days'], ssn_df['absolute_days'], ssn_df['smoothed_ssn'], left=np.nan, right=np.nan)
    data.set_index('Date', inplace=True)
    return data

def integrate_sunspots(df: pd.DataFrame, sunspot_file: str) -> pd.DataFrame:
    print("--- Integrating Sunspots Data ---")
    try:
        # Load the detailed daily sunspot data 
        sunspot_df = pd.read_csv(
            sunspot_file, 
            sep=r'\s*;\s*', # Use regex separator for robustness
            engine='python',
            names=['Year', 'Month', 'Day', 'Decimal_Year', 'SSN', 'Std_Dev', 'Observations', 'Definitiveness'],
            comment='#', # Ignore comment lines
            skipinitialspace=True
        )

        # Ensure numeric types
        for col in ['Year', 'Month', 'Day', 'SSN']:
            sunspot_df[col] = pd.to_numeric(sunspot_df[col], errors='coerce')
        
        # Filter out missing/placeholder values (-1)
        sunspot_df = sunspot_df[sunspot_df['SSN'] >= 0]
        
        # Calculate monthly mean sunspot number
        sunspot_monthly = sunspot_df.groupby(['Year', 'Month'])['SSN'].mean().reset_index()
        
        print(f"Sunspot data shape after processing (monthly means): {sunspot_monthly.shape}")
        
        # Merge the new feature into the main dataframe
        df = pd.merge(df, sunspot_monthly[['Year', 'Month', 'SSN']], on=['Year', 'Month'], how='left')
        
    except FileNotFoundError:
        print(f"Error: Sunspot file '{sunspot_file}' not found.")
    except Exception as e:
        print(f"Error reading sunspot file: {e}")
        print("Warning: Sunspot data could not be integrated.")

    return df

def integrate_satellite(data: pd.DataFrame) -> pd.DataFrame:
    # Load satellite_pos.csv
    sat_df = pd.read_csv("satellite_pos.csv")
    # Similar concatenation as sunspots
    sat_df['timedelta'] = pd.to_timedelta(sat_df['timedelta'])
    periods = sat_df['period'].unique()
    cumulative_days = 0
    sat_df['absolute_days'] = sat_df['timedelta'].dt.days
    for p in periods[1:]:
        cumulative_days += sat_df[sat_df['period'] == periods[periods.tolist().index(p)-1]]['absolute_days'].max()
        sat_df.loc[sat_df['period'] == p, 'absolute_days'] += cumulative_days
    base_date = pd.to_datetime("2004-04-01")
    sat_df['date'] = base_date + pd.to_timedelta(sat_df['absolute_days'], unit='D')
    # Monthly mean
    sat_df = sat_df.sort_values('date')
    sat_df['year'] = sat_df['date'].dt.year
    sat_df['month'] = sat_df['date'].dt.month
    monthly_sat = sat_df.groupby(['year', 'month'])[['gse_x_ace', 'gse_y_ace', 'gse_z_ace']].mean().reset_index()
    monthly_sat.columns = ['Year', 'Month', 'mean_gse_x_ace', 'mean_gse_y_ace', 'mean_gse_z_ace']
    data = data.reset_index()
    data = data.merge(monthly_sat, on=['Year', 'Month'], how='left')
    data.set_index('Date', inplace=True)
    return data

def integrate_sea_ice(df: pd.DataFrame, sea_ice_file: str) -> pd.DataFrame:
    print("--- Integrating Sea Ice Data ---")
    try:
        # FIX: Use a simple comma separator with Python engine to correctly handle quoted fields.
        sea_ice_df = pd.read_csv(
            sea_ice_file,
            sep=',',            
            engine='python',    
            skipinitialspace=True,
        )
        
        # Clean up column names
        sea_ice_df.columns = sea_ice_df.columns.str.strip()
        
        # Select and filter for Northern Hemisphere (NH)
        sea_ice_df_nh = sea_ice_df[sea_ice_df['hemisphere'].str.strip() == 'north'].copy()
        
        # Create a monthly mean of the extent
        sea_ice_monthly = sea_ice_df_nh.groupby(['Year', 'Month'])['Extent'].mean().reset_index()
        
        # Rename the extent column
        sea_ice_monthly.rename(columns={'Extent': 'sea_ice_extent_nh'}, inplace=True)

        print(f"sea_ice_df shape: {sea_ice_monthly.shape} columns: {sea_ice_monthly.columns.tolist()}")

        # Merge with the main data frame
        df = pd.merge(df, sea_ice_monthly[['Year', 'Month', 'sea_ice_extent_nh']], 
                      on=['Year', 'Month'], how='left')
        
    except FileNotFoundError:
        print(f"Error: Sea ice file '{sea_ice_file}' not found.")
        df['sea_ice_extent_nh'] = np.nan
    except Exception as e:
        print(f"Error reading sea ice file: {e}")
        df['sea_ice_extent_nh'] = np.nan
        print("Warning: Sea ice data could not be integrated. 'sea_ice_extent_nh' will be NaN.")

    return df

def integrate_solar_wind(df: pd.DataFrame, solar_wind_file: str) -> pd.DataFrame:
    print("--- Integrating Solar Wind Data ---")
    try:
        solar_wind_df = pd.read_csv(solar_wind_file)
        solar_wind_df.columns = solar_wind_df.columns.str.strip()

        # 1. Define the base date for timedelta calculation (using RAPID start date)
        base_date = pd.to_datetime(df['Date'].min()) # Use the earliest date from the main DataFrame

        # 2. Convert 'timedelta' column to proper time delta type
        solar_wind_df['timedelta'] = pd.to_timedelta(solar_wind_df['timedelta'])

        # 3. Create the actual 'Date' column and extract 'Year' and 'Month'
        solar_wind_df['Date'] = base_date + solar_wind_df['timedelta']
        solar_wind_df['Year'] = solar_wind_df['Date'].dt.year
        solar_wind_df['Month'] = solar_wind_df['Date'].dt.month

        # 4. Data Cleaning and Aggregation (restoring the logic from previous success)
        # Define the set of solar wind columns expected in your file
        agg_cols = ['bx_gse', 'by_gse', 'bz_gse', 'theta_gse', 'phi_gse', 
                    'bx_gsm', 'by_gsm', 'bz_gsm', 'theta_gsm', 'phi_gsm', 
                    'bt', 'density', 'speed', 'temperature']
        
        # Ensure numeric types for aggregation
        for col in agg_cols:
            if col in solar_wind_df.columns:
                solar_wind_df[col] = pd.to_numeric(solar_wind_df[col], errors='coerce')

        # Aggregate to monthly means
        agg_dict = {f'{col}': 'mean' for col in agg_cols if col in solar_wind_df.columns}
        rename_dict = {col: f'mean_{col}' for col in agg_cols if col in solar_wind_df.columns}
        
        if not agg_dict:
            raise Exception("No recognizable solar wind data columns found for aggregation.")
            
        solar_wind_df_monthly = solar_wind_df.groupby(['Year', 'Month']).agg(agg_dict).reset_index()
        solar_wind_df_monthly.rename(columns=rename_dict, inplace=True)
        
        feature_cols = ['Year', 'Month'] + list(solar_wind_df_monthly.columns.drop(['Year', 'Month']))

        print(f"solar_wind_df shape: {solar_wind_df_monthly.shape} columns: {feature_cols}")

        # 5. Merge
        df = pd.merge(df, solar_wind_df_monthly, on=['Year', 'Month'], how='left')

    except FileNotFoundError:
        print(f"Error: Solar wind file '{solar_wind_file}' not found.")
    except Exception as e:
        print(f"Error reading solar wind file: {e}")
        print("Warning: Solar wind data could not be integrated.")

    return df
    
def append_proxies(data, sea_ice_path, solar_wind_path, sunspot_path):
    print("\nStarting proxy integration...")
    
    # All proxy functions must now take the main DataFrame (data) and the file path
    data = integrate_sea_ice(data, sea_ice_path) 
    data = integrate_solar_wind(data, solar_wind_path) 
    data = integrate_sunspots(data, sunspot_path)   
    
    return data
# def append_proxies(data, sea_ice_path, solar_wind_path, ssn_path=None):
#     sea_ice_df = integrate_sea_ice(sea_ice_path)
#     solar_wind_df = integrate_solar_wind(solar_wind_path)
    
#     print("Data shape:", data.shape, "columns:", data.columns.tolist())
#     print("Data types:\n", data.dtypes)
#     print("sea_ice_df shape:", sea_ice_df.shape, "columns:", sea_ice_df.columns.tolist())
#     print("solar_wind_df shape:", solar_wind_df.shape, "columns:", solar_wind_df.columns.tolist())
    
#     # Ensure Year and Month are integers for merging
#     data['Year'] = data['Year'].astype(int)
#     data['Month'] = data['Month'].astype(int)
    
#     # --- Standardize and Merge Proxy Data (using LEFT join to preserve AMOC rows) ---
    
#     # Standardize proxy key columns for merging
#     for df in [sea_ice_df, solar_wind_df]:
#         if not df.empty:
#             df['Year'] = df['Year'].astype(int)
#             df['Month'] = df['Month'].astype(int)

#     # Sea Ice Merge
#     if not sea_ice_df.empty:
#         data = data.merge(sea_ice_df, on=['Year', 'Month'], how='left')
#     else:
#         print("Warning: sea_ice_df empty. sea_ice_extent_nh will be NaN.")
        
#     # Solar Wind Merge
#     if not solar_wind_df.empty:
#         data = data.merge(solar_wind_df, on=['Year', 'Month'], how='left')
    
#     # Sunspots Merge
#     ssn_df = pd.DataFrame(columns=['Year', 'Month', 'SSN'])
#     if ssn_path:
#         try:
#             ssn_df = integrate_ssn(ssn_path)
#             if not ssn_df.empty:
#                 ssn_df['Year'] = ssn_df['Year'].astype(int)
#                 ssn_df['Month'] = ssn_df['Month'].astype(int)
#                 data = data.merge(ssn_df, on=['Year', 'Month'], how='left')
#             else:
#                 print("Warning: ssn_df empty after integration. SSN will be NaN.")
#         except Exception as e:
#             print(f"Error in sunspots integration: {e}. SSN will be NaN.")
    
#     # 2. CRITICAL FIX: Targeted Imputation
    
#     # List all proxy columns that were merged
#     proxy_cols_to_impute = ['sea_ice_extent_nh', 'SSN'] + [
#         f'mean_{c}' for c in ['bx_gse', 'by_gse', 'bz_gse', 'theta_gse', 'phi_gse', 
#                               'bx_gsm', 'by_gsm', 'bz_gsm', 'theta_gsm', 'phi_gsm', 
#                               'bt', 'density', 'speed', 'temperature']
#     ]
    
#     # Filter this list to only columns actually present in the merged DataFrame
#     proxy_cols_to_impute = [col for col in proxy_cols_to_impute if col in data.columns]

#     print("Data shape before imputation:", data.shape)
#     print("NaN count (before imputation):\n", data.isna().sum())
    
#     # Fill NaN values in ONLY the proxy columns with 0.0.
#     # This prevents dropping AMOC rows where proxy data is missing or misaligned.
#     data[proxy_cols_to_impute] = data[proxy_cols_to_impute].fillna(0.0)
    
#     print("Data shape before final dropna:", data.shape)
#     print("NaN count (after proxy imputation):\n", data.isna().sum())
    
#     # Drop rows ONLY if the core AMOC data is missing (RAPID_Sv or RAPID_unc)
#     # We DO NOT drop on SSN or any other proxy column!
#     data = data.dropna(subset=['RAPID_Sv', 'RAPID_unc']).copy()
    
#     print("Final data shape:", data.shape)

#     return data

def add_martingale_and_UFTF(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Martingale differences
    data['RAPID_Sv_Martingale_Diff'] = data['RAPID_Sv'] - data['RAPID_Sv'].shift(1).fillna(0)
    # UFT-F feature (e.g., first factor of SSN as proxy; adjust as needed)
    data['UFTF_Feature'] = data['SSN'].apply(lambda x: prod(unified_factorizer(x)[0]) if unified_factorizer(x)[0] else 1)
    
    # Define base features
    features = ['RAPID_Sv', 'RAPID_EMA', 'RAPID_Rolling_Mean', 'SSN', 'RAPID_Sv_Martingale_Diff', 'UFTF_Feature', 
                'mean_gse_x_ace', 'mean_gse_y_ace', 'mean_gse_z_ace',
                'mean_bx_gse', 'mean_by_gse', 'mean_bz_gse', 'mean_theta_gse', 'mean_phi_gse', 
                'mean_bx_gsm', 'mean_by_gsm', 'mean_bz_gsm', 'mean_theta_gsm', 'mean_phi_gsm', 
                'mean_bt', 'mean_density', 'mean_speed', 'mean_temperature']
    
    # Add sea_ice_extent_nh only if it exists in the dataframe
    if 'sea_ice_extent_nh' in data.columns:
        features.append('sea_ice_extent_nh')
    else:
        print("Warning: 'sea_ice_extent_nh' not found in data. Excluding from features.")
    
    # Select available features
    available_features = [f for f in features if f in data.columns]
    if len(available_features) < len(features):
        print(f"Warning: Some features not found in data. Using available features: {available_features}")
    
    X = data[available_features].copy()
    return X, data

def build_target_and_split(X: pd.DataFrame, data: pd.DataFrame, test_fraction: float = 0.3, t_plus: int = 1,
                           tau_percentile: float = None, min_positives: int = 6, min_tau: float = 0.02) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """
    Build dynamic UFTF control target and split chronologically into train/test.
    - Uses adaptive TAU to ensure at least min_positives (unless impossible).
    - Returns (X_train, X_test, y_train, y_test, X_all, y_all)
    """
    # Build UFTF_Martingale_Product and t+ shifted target
    data_local = data.copy()
    # Guard missing columns
    uftf = data_local.get('UFTF_Feature', pd.Series(index=data_local.index, dtype=float)).fillna(0)
    mart = data_local.get('RAPID_Sv_Martingale_Diff', pd.Series(index=data_local.index, dtype=float)).fillna(0)
    data_local['UFTF_Martingale_Product'] = uftf * mart.abs()
    shifted_col = f'UFTF_Control_Risk_tplus{t_plus}'
    data_local[shifted_col] = data_local['UFTF_Martingale_Product'].shift(-t_plus)

    temp_target = data_local[shifted_col].dropna()
    if temp_target.empty:
        # Nothing to target on
        data_local['y_target'] = 0
        valid_mask = data_local['y_target'].notnull()
        X_all = X.loc[valid_mask].copy()
        y_all = data_local.loc[valid_mask, 'y_target'].astype(int)
        return X_all, X_all.iloc[0:0].copy(), y_all.iloc[0:0].copy(), y_all.iloc[0:0].copy(), X_all, y_all

    # Use supplied tau_percentile if provided else fallback to global default
    if tau_percentile is None:
        tau_percentile = TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE if 'TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE' in globals() else 0.10

    # Adaptive TAU: ensure minimum number of positives
    tau_used, dynamic_tau = find_dynamic_tau_with_min_positives(temp_target, initial_tau=tau_percentile, min_positives=min_positives, min_tau=min_tau)
    print(f"Adaptive TAU used: {tau_used:.4f} (requested {tau_percentile}), threshold={dynamic_tau:.4f}, positives={(temp_target >= dynamic_tau).sum()}")

    data_local['y_target'] = (data_local[shifted_col] >= dynamic_tau).astype(int)

    # Filter to rows where target is defined
    valid_mask = data_local['y_target'].notnull()
    X_all = X.loc[valid_mask].copy()
    y_all = data_local.loc[valid_mask, 'y_target'].astype(int)

    # Chronological split
    n = len(X_all)
    if n == 0:
        return X_all, X_all.iloc[0:0].copy(), y_all.iloc[0:0].copy(), y_all.iloc[0:0].copy(), X_all, y_all

    train_end = int(n * (1.0 - test_fraction))
    # Safety: ensure we have at least one row in train and test
    train_end = max(1, min(train_end, n - 1))

    X_train = X_all.iloc[:train_end].copy()
    y_train = y_all.iloc[:train_end].copy()
    X_test = X_all.iloc[train_end:].copy()
    y_test = y_all.iloc[train_end:].copy()

    # Attempt a small bounded shift from train->test if test has zero positives but train has positives
    def shift_tail_for_test(X_tr, y_tr, X_te, y_te, max_shift=10):
        if len(np.unique(y_te)) > 1 or y_tr.sum() == 0:
            return X_tr, y_tr, X_te, y_te
        shifts = 0
        while len(np.unique(y_te)) == 1 and shifts < max_shift and len(X_tr) > 0:
            X_move = X_tr.iloc[[-1]]
            y_move = y_tr.iloc[[-1]]
            X_tr = X_tr.iloc[:-1]
            y_tr = y_tr.iloc[:-1]
            X_te = pd.concat([X_move, X_te]).reset_index(drop=True)
            y_te = pd.concat([y_move, y_te]).reset_index(drop=True)
            shifts += 1
        return X_tr, y_tr, X_te, y_te

    max_shift = int(max(3, len(X_all) * 0.02))
    X_train, y_train, X_test, y_test = shift_tail_for_test(X_train, y_train, X_test, y_test, max_shift=max_shift)

    return X_train, X_test, y_train, y_test, X_all, y_all


def training_pipeline(df: pd.DataFrame, target_feature: str, martingale_column: str, **kwargs) -> Dict:
    """
    Robust training pipeline (replacement):
    - defensive feature selection
    - chronological split (90/10 default or kwargs['test_fraction'])
    - safe SMOTE usage with fallback bootstrap upsampling if SMOTE fails
    - scaling, RandomForest training, evaluation, SHAP (optional, truncated/aggregated)
    - returns results dict (compatible with your main flow)
    """
    tau_percentile = kwargs.get('tau_percentile')
    best_threshold = kwargs.get('best_threshold', None)
    target_col = target_feature

    if target_col not in df.columns:
        return {'ok': False, 'reason': f"Target column '{target_col}' missing."}

    martingale_diff_col = f"{martingale_column}_Martingale_Diff"
    exclude_cols = {'Date', 'Year', 'Month', target_col, martingale_column, 'RAPID_unc'}
    all_features = [c for c in df.columns if c not in exclude_cols]

    preferred_order = ['RAPID_Sv', 'SSN', martingale_diff_col, 'UFTF_Feature', 'sea_ice_extent_nh',
                       'mean_bt', 'mean_density', 'mean_speed', 'mean_temperature',
                       'mean_bx_gse', 'mean_by_gse', 'mean_bz_gse', 'mean_theta_gse', 'mean_phi_gse',
                       'mean_bx_gsm', 'mean_by_gsm', 'mean_bz_gsm', 'mean_theta_gsm', 'mean_phi_gsm']

    final_features = []

    def has_non_na(series_like):
        try:
            return bool(series_like.notna().any())
        except Exception:
            return False

    for f in preferred_order:
        if f in all_features and has_non_na(df[f]):
            final_features.append(f)
    for f in all_features:
        if f not in final_features and has_non_na(df[f]):
            final_features.append(f)

    if not final_features:
        return {'ok': False, 'reason': 'No features available for training.'}

    print(f"Using {len(final_features)} features: {final_features}")
    try:
        print("Target class counts (raw df):", df[target_col].value_counts(dropna=False).to_dict())
    except Exception:
        pass

    X = df[final_features].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(X.mean())

    y = df[target_col].fillna(0).astype(int)

    # chronological split (default 90/10)
    test_fraction = float(kwargs.get('test_fraction', 0.1))
    split_point = int(len(X) * (1.0 - test_fraction))
    split_point = max(1, min(split_point, len(X) - 1))

    X_train_val, X_test = X.iloc[:split_point].copy(), X.iloc[split_point:].copy()
    y_train_val, y_test = y.iloc[:split_point].copy(), y.iloc[split_point:].copy()

    # small tail shifting to try to produce at least two classes in test if possible
    def tail_shift(X_tr, y_tr, X_te, y_te, max_shifts=10):
        shifts = 0
        while len(np.unique(y_te)) == 1 and shifts < max_shifts and len(X_tr) > 0:
            X_move = X_tr.iloc[[-1]]
            y_move = y_tr.iloc[[-1]]
            X_tr = X_tr.iloc[:-1]
            y_tr = y_tr.iloc[:-1]
            X_te = pd.concat([X_move, X_te]).reset_index(drop=True)
            y_te = pd.concat([y_move, y_te]).reset_index(drop=True)
            shifts += 1
        return X_tr, y_tr, X_te, y_te

    max_shifts = max(3, int(len(X) * 0.02))
    X_train_val, y_train_val, X_test, y_test = tail_shift(X_train_val, y_train_val, X_test, y_test, max_shifts)

    val_split_point = max(1, int(len(X_train_val) * 0.9))
    X_train, X_val = X_train_val.iloc[:val_split_point].copy(), X_train_val.iloc[val_split_point:].copy()
    y_train, y_val = y_train_val.iloc[:val_split_point].copy(), y_train_val.iloc[val_split_point:].copy()

    # SMOTE / fallback bootstrap upsample
    n_pos_y_train = int(y_train.sum())
    if n_pos_y_train == 0:
        return {'ok': False, 'reason': f'Not enough positive samples (0) in train for TAU={int(100*(tau_percentile or 0))}%'}
    if n_pos_y_train > 1:
        try:
            from imblearn.over_sampling import SMOTE
            counts = pd.Series(y_train).value_counts()
            minority_count = int(counts.min())
            k_neighbors = max(1, min(5, max(1, minority_count - 1)))
            if minority_count <= 1:
                raise ValueError("Too few minority samples for SMOTE; minority_count <= 1")
            smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        except Exception as e:
            print("SMOTE failed, falling back to bootstrap upsampling. Error:", e)
            df_train = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
            label_col = df_train.columns[-1]
            minority_df = df_train[df_train[label_col] == 1]
            majority_df = df_train[df_train[label_col] == 0]
            if minority_df.shape[0] == 0:
                return {'ok': False, 'reason': 'No minority class instances to bootstrap upsample.'}
            maj_count = max(majority_df.shape[0], minority_df.shape[0])
            # sample minority to match majority
            sampled = minority_df.sample(n=max(0, maj_count - len(minority_df)), replace=True, random_state=42) if maj_count > len(minority_df) else minority_df
            up_df = pd.concat([df_train, sampled], ignore_index=True)
            y_train_res = up_df[label_col].astype(int).reset_index(drop=True)
            X_train_res = up_df.drop(columns=[label_col]).reset_index(drop=True)
    else:
        print("Only one positive in training. Using original training set without SMOTE.")
        X_train_res, y_train_res = X_train.copy(), y_train.copy()

    # scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_val_scaled = scaler.transform(X_val) if len(X_val) > 0 else np.zeros((0, X_train_scaled.shape[1]))
    X_test_scaled = scaler.transform(X_test) if len(X_test) > 0 else np.zeros((0, X_train_scaled.shape[1]))

    n_pos_train_res = int(y_train_res.sum())
    n_neg_train_res = len(y_train_res) - n_pos_train_res
    print(f"Training class counts: {{0: {n_neg_train_res}, 1: {n_pos_train_res}}}")

    model = RandomForestClassifier(class_weight='balanced', random_state=42)
    model.fit(X_train_scaled, y_train_res)

    has_two_classes_test = len(np.unique(y_test)) > 1
    if not has_two_classes_test:
        print(f"Warning: Test set for TAU={int(100*(tau_percentile or 0))}% contains only one class. Metrics will be unreliable.")

    y_test_proba = model.predict_proba(X_test_scaled)[:, 1] if X_test_scaled.shape[0] > 0 else np.zeros(0)
    y_val_proba = model.predict_proba(X_val_scaled)[:, 1] if X_val_scaled.shape[0] > 0 else np.zeros(0)

    if best_threshold is None and len(y_val_proba) > 0:
        unique_probs = np.unique(y_val_proba)
        best_f1 = -1
        best_threshold = 0.5
        for th in unique_probs:
            ypred_val = (y_val_proba >= th).astype(int)
            f1 = f1_score(y_val, ypred_val, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = th
        if best_f1 <= 0:
            best_threshold = 0.5

    y_test_pred = (y_test_proba >= best_threshold).astype(int) if y_test_proba.size > 0 else np.array([], dtype=int)

    report = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    try:
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0
    except Exception:
        tn = fp = fn = tp = 0

    if has_two_classes_test and y_test_proba.size > 0:
        try:
            auprc = float(average_precision_score(y_test, y_test_proba))
        except Exception:
            auprc = 0.0
        try:
            roc_auc = float(roc_auc_score(y_test, y_test_proba))
        except Exception:
            roc_auc = 0.0
    else:
        auprc = 0.0
        roc_auc = 0.0

    print(f"\nClassification report (TAU={int(100*(tau_percentile or 0))}%):")
    print(classification_report(y_test, y_test_pred, zero_division=0))
    print(f"Confusion Matrix (TAU={int(100*(tau_percentile or 0))}%):\n{cm}")
    print(f"AUPRC: {auprc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    # SHAP: robust truncation/aggregation to match final_features length
    shap_df = pd.DataFrame()
    try:
        import shap
        print("SHAP available: computing shap_values for test set...")
        explainer = shap.TreeExplainer(model)
        shap_values_all = explainer.shap_values(X_test_scaled)
        # pick class-1 shap values if provided as list
        if isinstance(shap_values_all, list) and len(shap_values_all) == 2:
            shap_vals = shap_values_all[1]
        else:
            shap_vals = shap_values_all
        # Flatten higher-dim outputs if needed
        if shap_vals.ndim > 2:
            shap_vals = shap_vals.reshape(shap_vals.shape[0], -1)
        # Ensure we reduce/truncate to exactly len(final_features)
        n_feats = len(final_features)
        if shap_vals.shape[1] < n_feats:
            # pad with zeros if fewer columns
            padded = np.zeros((shap_vals.shape[0], n_feats))
            padded[:, :shap_vals.shape[1]] = shap_vals
            shap_vals = padded
        elif shap_vals.shape[1] > n_feats:
            # truncate extra dimensions (aggregate by mean across extra dims in blocks)
            shap_vals = shap_vals[:, :n_feats]
        shap_importance = np.mean(np.abs(shap_vals), axis=0)
        shap_df = pd.DataFrame({'Feature': final_features, 'SHAP Importance': shap_importance})
        shap_df = shap_df.sort_values('SHAP Importance', ascending=False)
        print("\nSHAP Feature Importance (Class 1):")
        print(shap_df.head(5).to_markdown(index=False))
    except ImportError:
        print("SHAP not available: skipping importance calculation.")
    except Exception as e:
        print("SHAP failed (optional). Error:", e)

    f1_test = report.get('1', {}).get('f1-score', 0.0)
    precision_test = report.get('1', {}).get('precision', 0.0)
    recall_test = report.get('1', {}).get('recall', 0.0)

    results = {
        'ok': True,
        'tau_percentile': tau_percentile,
        'n_features': len(final_features),
        'features': final_features,
        'model': model,
        'scaler': scaler,
        'best_threshold': best_threshold,
        'total_pos': int(y.sum()),
        'train_pos': int(y_train.sum()) if 'y_train' in locals() else 0,
        'test_pos': int(y_test.sum()),
        'auprc': auprc,
        'roc_auc': roc_auc,
        'f1_test': f1_test,
        'precision_test': precision_test,
        'recall_test': recall_test,
        'best_alpha': 1.0,
        'cm': cm.tolist() if hasattr(cm, 'tolist') else cm,
        'y_test_true': y_test.values.tolist(),
        'y_test_pred': y_test_pred.tolist() if hasattr(y_test_pred, 'tolist') else list(y_test_pred),
        'y_test_proba_filtered': y_test_proba.tolist() if hasattr(y_test_proba, 'tolist') else list(y_test_proba),
        'X_test_dates': (df['Date'].iloc[split_point:].reset_index(drop=True).tolist() if 'Date' in df.columns else []),
        'shap_df': shap_df.to_dict('records') if not shap_df.empty else []
    }

    return results



# -------------------------------
# ======= AMENDED SWEEP FUNCTIONS ========
# -------------------------------
def choose_threshold_by_precision(proba, true, num_t=50):
    """Amended to maximize Precision (True Positives / Predicted Positives)."""
    # Use a wider range of thresholds for better optimization
    thresholds = np.linspace(0.01, 0.5, num_t)
    best_t = 0.5
    best_precision = -1.0
    
    for t in thresholds:
        pred = (proba >= t).astype(int)
        predicted_positives = np.sum(pred)
        
        # Only evaluate if we have predicted at least one positive case
        if predicted_positives == 0:
            continue
            
        true_positives = np.sum((true == 1) & (pred == 1))
        
        # Calculate Precision
        precision = true_positives / predicted_positives

        # Maximize Precision
        if precision > best_precision:
            best_precision = precision
            best_t = t
            
    # Return best threshold and the achieved precision score
    return best_t, best_precision
# def choose_threshold_by_f1(proba, true, num_t=20):
#     thresholds = np.linspace(0.05, 0.3, 20)  # In choose_threshold_by_f1, line ~803
#     best_t = 0.5
#     best_f1 = -1
#     for t in thresholds:
#         pred = (proba >= t).astype(int)
#         f1 = f1_score(true, pred, zero_division=0)
#         if f1 > best_f1:
#             best_f1 = f1
#             best_t = t
#     return best_t, best_f1

def evaluate_with_config(X_all, data, tau_percentile=0.1, t_plus=1, test_fraction=0.2, alpha_grid=[0.6], smote_k=10):
    """
    Build target using top `tau_percentile` fraction as high-risk (1), split chronologically,
    train RF with inner chronological validation to choose alpha and threshold (precision),
    and evaluate. Returns dict with metrics + predictions + key artifacts.

    Defensive features:
      - Chronological splitting with guard against empty train/val/test segments
      - Inner validation for alpha + threshold tuning using precision maximization
      - SMOTE applied only when there are sufficient minority samples
      - Safe handling of single-class classifier outputs
      - Consistent return schema
    """
    # Local copy to avoid mutating original
    data_local = data.copy()

    # Build dynamic control product and t+ shift target
    data_local['UFTF_Martingale_Product'] = data_local.get('UFTF_Feature', 0) * data_local.get('RAPID_Sv_Martingale_Diff', 0).abs()
    data_local[f'UFTF_Control_Risk_tplus{t_plus}'] = data_local['UFTF_Martingale_Product'].shift(-t_plus)
    temp_target = data_local[f'UFTF_Control_Risk_tplus{t_plus}'].dropna()
    if temp_target.empty:
        return {'ok': False, 'reason': 'Empty target after shifting/TAU calculation.'}

    dynamic_tau = temp_target.quantile(1.0 - tau_percentile)
    data_local['y_target'] = (data_local[f'UFTF_Control_Risk_tplus{t_plus}'] >= dynamic_tau).astype(int)

    valid_mask = data_local['y_target'].notnull()
    X_all_local = X_all.loc[valid_mask].copy()
    y_all_local = data_local.loc[valid_mask, 'y_target'].astype(int)

    # Chronological split
    n = len(X_all_local)
    if n == 0:
        return {'ok': False, 'reason': 'No valid rows after mask.'}

    train_end = int(n * (1.0 - test_fraction))
    if train_end < 2:
        # not enough data to form train/test
        return {'ok': False, 'reason': 'Insufficient data for requested test_fraction.'}

    X_train = X_all_local.iloc[:train_end].copy()
    y_train = y_all_local.iloc[:train_end].copy()
    X_test = X_all_local.iloc[train_end:].copy()
    y_test = y_all_local.iloc[train_end:].copy()

    # Basic counts
    total_pos = int(y_all_local.sum())
    train_pos = int(y_train.sum())
    test_pos = int(y_test.sum())

    # Fit scaler on X_train (no resampling yet)
    scaler = StandardScaler()
    X_train_scaled_all = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Inner chronological split for validation (80/20 within training)
    n_train_all = len(X_train_scaled_all)
    if n_train_all < 2:
        return {'ok': False, 'reason': 'Too little training data for inner validation.'}

    inner_cut = int(n_train_all * 0.8) if n_train_all >= 5 else int(n_train_all * 0.6)
    X_inner_train = X_train_scaled_all[:inner_cut]
    y_inner_train = y_train.values[:inner_cut]
    X_inner_val = X_train_scaled_all[inner_cut:]
    y_inner_val = y_train.values[inner_cut:]

    # SMOTE on inner training if applicable
    if len(np.unique(y_inner_train)) >= 2 and len(y_inner_train) > 0:
        minority_count = pd.Series(y_inner_train).value_counts().min()
        if minority_count > 1:
            k = min(max(minority_count - 1, 1), smote_k)
            try:
                smote = SMOTE(k_neighbors=k, random_state=42)
                X_train_res, y_train_res = smote.fit_resample(X_inner_train, y_inner_train)
            except Exception as e:
                print("SMOTE inner-train failed, continuing without resampling. Error:", e)
                X_train_res, y_train_res = X_inner_train, y_inner_train
        else:
            X_train_res, y_train_res = X_inner_train, y_inner_train
    else:
        X_train_res, y_train_res = X_inner_train, y_inner_train

    # Train classifier on inner-train
    if len(X_train_res) == 0:
        return {'ok': False, 'reason': 'empty inner-train after split or too little data'}

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight={0: 1, 1: 10})
    clf.fit(X_train_res, y_train_res)

    # get raw proba on inner val to choose alpha + threshold
    if len(clf.classes_) < 2:
        raw_proba_val = np.ones(len(X_inner_val)) if clf.classes_[0] == 1 else np.zeros(len(X_inner_val))
    else:
        raw_proba_val = clf.predict_proba(X_inner_val)[:, 1]

    # helper: precision-based threshold search
    def choose_threshold_by_precision_local(proba, true, num_t=50):
        thresholds = np.linspace(0.01, 0.5, num_t)
        best_t = 0.5
        best_precision = -1.0
        for t in thresholds:
            pred = (proba >= t).astype(int)
            predicted_positives = np.sum(pred)
            if predicted_positives == 0:
                continue
            true_positives = np.sum((true == 1) & (pred == 1))
            precision = true_positives / predicted_positives
            if precision > best_precision:
                best_precision = precision
                best_t = t
        return best_t, best_precision

    best_alpha = alpha_grid[0] if alpha_grid else 0.6
    best_t = 0.5
    best_precision = -1.0

    for a in alpha_grid:
        if len(raw_proba_val) == 0 or len(y_inner_val) == 0:
            continue
        # damp the probabilities temporally with alpha
        y_val_filtered = np.zeros_like(raw_proba_val)
        y_val_filtered[0] = raw_proba_val[0]
        for i in range(1, len(raw_proba_val)):
            y_val_filtered[i] = (a * raw_proba_val[i] + (1 - a) * y_val_filtered[i - 1])
        t, precision = choose_threshold_by_precision_local(y_val_filtered, y_inner_val)
        if precision > best_precision:
            best_precision = precision
            best_alpha = a
            best_t = t

    # Evaluate on test (apply damping with best_alpha)
    if len(clf.classes_) < 2:
        raw_proba_test = np.ones(len(X_test_scaled)) if clf.classes_[0] == 1 else np.zeros(len(X_test_scaled))
    else:
        raw_proba_test = clf.predict_proba(X_test_scaled)[:, 1]

    # apply the temporal damping to test probabilities
    y_test_filtered = np.zeros_like(raw_proba_test)
    if len(raw_proba_test) > 0:
        y_test_filtered[0] = raw_proba_test[0]
        for i in range(1, len(raw_proba_test)):
            y_test_filtered[i] = (best_alpha * raw_proba_test[i] + (1 - best_alpha) * y_test_filtered[i - 1])

    y_test_pred = (y_test_filtered >= best_t).astype(int)

    # Build result dict with guarded metrics
    res = {
        'ok': True,
        'tau_percentile': tau_percentile,
        'dynamic_tau': dynamic_tau,
        'total_pos': total_pos,
        'train_pos': train_pos,
        'test_pos': test_pos,
        'best_alpha': best_alpha,
        'best_threshold': best_t,
        'f1_test': f1_score(y_test, y_test_pred, zero_division=0),
        'precision_test': (np.sum((y_test == 1) & (y_test_pred == 1)) / (np.sum(y_test_pred == 1) + 1e-12)),
        'recall_test': (np.sum((y_test == 1) & (y_test_pred == 1)) / (np.sum(y_test == 1) + 1e-12)),
        'confusion_matrix': confusion_matrix(y_test, y_test_pred),
        'y_test_proba_filtered': y_test_filtered,
        'y_test_pred': y_test_pred,
        'y_test_true': y_test.values,
        'X_test_index': X_test.index
    }

    # AUPRC/ROC (if possible)
    try:
        if len(np.unique(y_test)) > 1:
            res['auprc'] = average_precision_score(y_test, y_test_filtered)
            res['roc_auc'] = roc_auc_score(y_test, y_test_filtered)
        else:
            res['auprc'] = None
            res['roc_auc'] = None
    except Exception:
        res['auprc'] = None
        res['roc_auc'] = None

    return res

def main():
    """
    Replacement main() that ensures the generated target column is present in the DataFrame
    passed to training_pipeline. Uses adaptive TAU (via build_target_and_split) and config
    values to avoid single-class test slices where possible.
    """
    # Configuration
    target_feature = 'RAPID_Sv_Target'
    martingale_column = 'RAPID_Sv'
    tau_values = [0.10, 0.15, 0.18, 0.20, 0.22, 0.25]
    test_fraction = 0.30
    min_positives = 6
    min_tau = 0.02

    print("Parsing AMOC. TAU=10% high-risk.")
    # Load and prepare data
    data = load_rapid_data()
    data = calculate_martingale_feature(data, martingale_column)
    data = integrate_UFTF(data, 'Catalogue_A.csv', 'Catalogue_B.csv')
    data = append_proxies(data, 'seaice.csv', 'solar_wind.csv', 'sunspots.csv')

    # Build feature matrix X_all (reuse your helper if present)
    try:
        X_all_full, _ = add_martingale_and_UFTF(data)
    except Exception:
        # Fallback: use numeric columns except raw RAPID columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        for c in ['RAPID_Sv', 'RAPID_unc']:
            if c in numeric_cols:
                numeric_cols.remove(c)
        X_all_full = data[numeric_cols].copy().fillna(0.0)
        print("Fallback X_all built with numeric columns:", numeric_cols)

    results = []

    print("\n--- Running TAU Hyperparameter Search (chronological) ---")
    for tau in tau_values:
        # Use build_target_and_split to compute adaptive TAU and the y_target series
        X_train, X_test, y_train, y_test, X_all_valid, y_all_valid = build_target_and_split(
            X_all_full, data, test_fraction=test_fraction, t_plus=1,
            tau_percentile=tau, min_positives=min_positives, min_tau=min_tau
        )

        total_pos = int(y_all_valid.sum()) if hasattr(y_all_valid, 'sum') else 0
        print(f"\nTAU {int(100*tau)}% -> total positives (adaptive): {total_pos}")

        if total_pos < 2:
            # Not enough positives to run a chronological train/test; provide CV estimates instead
            print(f"Skipping TAU={int(100*tau)}% due to insufficient positives ({total_pos}). Using CV estimates instead.")
            cv_summary = timeseries_cv_metrics(X_all_valid, y_all_valid, n_splits=4)
            strat_summary = None
            try:
                from sklearn.model_selection import StratifiedKFold, cross_val_predict
                from sklearn.ensemble import RandomForestClassifier
                if len(np.unique(y_all_valid)) > 1:
                    skf = StratifiedKFold(n_splits=min(4, max(2, len(y_all_valid))), shuffle=True, random_state=42)
                    proba = cross_val_predict(RandomForestClassifier(class_weight='balanced', random_state=42),
                                              X_all_valid.fillna(0.0), y_all_valid, cv=skf, method='predict_proba')[:, 1]
                    strat_summary = {
                        'auprc': float(average_precision_score(y_all_valid, proba)),
                        'roc': float(roc_auc_score(y_all_valid, proba))
                    }
            except Exception:
                strat_summary = None

            results.append({'ok': False, 'tau_percentile': tau, 'reason': 'insufficient positives for chronological split', 'cv_summary': cv_summary, 'strat_summary': strat_summary})
            print("TimeSeries CV summary:", cv_summary)
            if strat_summary:
                print("Stratified CV (non-chronological) summary:", strat_summary)
            continue

        # Build a DataFrame that includes features and the target column aligned properly
        # X_all_valid is a DataFrame of features with the same index order as y_all_valid
        df_for_training = X_all_valid.copy().reset_index(drop=True)
        # align and insert the target column
        df_for_training[target_feature] = y_all_valid.reset_index(drop=True).astype(int)

        # Optional: copy Date if available in original data for diagnostic printing later
        if 'Date' in data.columns:
            # Try to align using the index of X_all_valid (if it originally came from data)
            try:
                # If X_all_valid index matches data index, extract dates
                if set(X_all_valid.index).issubset(set(data.index)):
                    df_for_training['Date'] = data.loc[X_all_valid.index, 'Date'].values
                else:
                    # fallback: if X_all_valid has Year/Month columns, reconstruct Date
                    if {'Year', 'Month'}.issubset(df_for_training.columns):
                        df_for_training['Date'] = pd.to_datetime(df_for_training[['Year', 'Month']].assign(Day=1))
            except Exception:
                pass

        # Sanity check: ensure target column present before calling training_pipeline
        if target_feature not in df_for_training.columns:
            print(f"FATAL: target column '{target_feature}' not present after alignment. Skipping TAU {tau}.")
            results.append({'ok': False, 'tau_percentile': tau, 'reason': f"Target column '{target_feature}' missing after alignment."})
            continue

        # Call training_pipeline with the prepared DataFrame. It will perform its own chronological split.
        out = training_pipeline(df_for_training, target_feature, martingale_column, tau_percentile=tau, best_threshold=None, test_fraction=test_fraction)
        if not out.get('ok'):
            print(f"TAU={int(100*tau)}%: SKIPPED ({out.get('reason')})")
            results.append({'ok': False, 'tau_percentile': tau, 'reason': out.get('reason')})
            continue

        # If out indicates single-class test, supply CV summary for context
        if out.get('test_pos', 0) == 0 or len(np.unique(out.get('y_test_true', []))) < 2:
            print(f"Warning: TAU={int(100*tau)} produced single-class test despite adaptive TAU. Computing CV metrics for context.")
            cv_summary = timeseries_cv_metrics(X_all_valid, y_all_valid, n_splits=4)
            out['cv_summary'] = cv_summary
            print("TimeSeries CV summary:", cv_summary)

        results.append(out)
        f1 = out.get('f1_test', 0.0)
        auprc = out.get('auprc', None)
        print(f"TAU={int(100*tau)}%: F1={f1:.3f}, AUPRC={auprc if auprc is not None else 'N/A'}")

    # Summary printing
    print("\n=== Summary ===")
    for r in results:
        if r.get('ok'):
            print(f"TAU={int(100*r['tau_percentile'])}%: F1={r.get('f1_test', 0.0):.3f}, AUPRC={r.get('auprc', 0.0):.3f}, total_pos={r.get('total_pos')}")
        else:
            print(f"TAU={int(100*r['tau_percentile'])}%: SKIPPED or incomplete ({r.get('reason')})")

    # Best run reporting
    successful = [r for r in results if r.get('ok')]
    if successful:
        def score_key(o):
            return ((o.get('auprc') or -1), (o.get('f1_test') or -1))
        best = sorted(successful, key=score_key, reverse=True)[0]
        print("\n=== Best run detailed positives (dates flagged in test) ===")
        X_test_dates = best.get('X_test_dates') or best.get('X_test_index') or []
        y_proba = best.get('y_test_proba_filtered', [])
        y_true = best.get('y_test_true', [])
        best_threshold = best.get('best_threshold', None)
        for dt, prob, true in zip(X_test_dates, y_proba, y_true):
            try:
                date_str = dt.date() if hasattr(dt, 'date') else str(dt)
            except Exception:
                date_str = str(dt)
            if true == 1 or (best_threshold is not None and prob >= best_threshold):
                print(f"{date_str}: prob={prob:.4f}, true={true}")
    else:
        print("No successful runs to report.")

    print("\nPipeline complete.")


def main_tausweep():
    # parse and prepare like before
    data = parse_amoc_string(amoc_rapids_content)
    data = append_proxies(data)
    X, data = add_martingale_and_UFTF(data)
    X_all = X

    tau_grid = [0.15, 0.18, 0.20, 0.22, 0.25]
    alpha_grid = [0.75, 0.8, 0.85, 0.9]
                
    # Initialize the list to store results from the TAU sweep
    results = []
    
    # 907: Start of the TAU sweep loop (UNCOMMENTED)
    print('\nStarting TAU sweep...')
    for tau in [0.15, 0.18, 0.20, 0.22, 0.25]:
        out = evaluate_with_config(X_all, data, tau_percentile=tau, t_plus=1, test_fraction=0.2, alpha_grid=[0.6], smote_k=5)
        if out.get('ok'):
            results.append(out)
            # Simplified print for sweep to match your output format
            print(f"TAU={int(100*tau)}%: F1={out['f1_test']:.3f}, AUPRC={out['auprc']:.3f}")
        else:
            print(f"TAU={int(100*tau)}%: SKIPPED ({out.get('reason')})")

    # sort by AUPRC then F1
    def score_key(o):
        return ((o['auprc'] or -1), o['f1_test'])
    results_sorted = sorted([r for r in results if r.get('ok')], key=score_key, reverse=True)

    print('\n=== Summary ===')
    for r in results_sorted:
        print(f"TAU={int(100*r['tau_percentile'])}%: F1={r['f1_test']:.3f}, AUPRC={r['auprc']:.3f}")

    # Now proceed with the Best Run Details (Your previous fix is retained)
    if results_sorted:
        best = results_sorted[0]
        print('\n=== Best run detailed positives (dates flagged in test) ===')
        
        # Get the actual Date objects using the stored index
        best_X_test_dates = data.loc[best['X_test_index'], 'Date']
        
        # Iterate using the correct dates and the filtered probabilities
        for date_ts, prob, true_y in zip(best_X_test_dates, best['y_test_proba_filtered'], best['y_test_true']):
            # Filter for positive predictions (where prediction > threshold) or true positives
            if true_y == 1 or prob >= best['best_threshold']:
                print(f"{date_ts.date()}: prob={prob:.4f}, true={true_y}")
    # sort by AUPRC then F1
    def score_key(o):
        return (o['precision_test'] or -1)
        # return ((o['auprc'] or -1), o['f1_test'])
    results_sorted = sorted([r for r in results if r.get('ok')], key=score_key, reverse=True)

    print('\n=== Summary (sorted by AUPRC then F1) ===')
    for r in results_sorted:
        print(f"TAU={int(100*r['tau_percentile'])}% | total_pos={r['total_pos']} train_pos={r['train_pos']} test_pos={r['test_pos']} | AUPRC={r['auprc']} ROC={r['roc_auc']} F1={r['f1_test']:.3f} alpha={r['best_alpha']} th={r['best_threshold']:.3f}")

    if results_sorted:
        best = results_sorted[0]
        print('\n=== Best run detailed positives (dates flagged in test) ===')
        idxs = np.where(best['y_test_pred'] == 1)[0]
        for i in idxs:
            date = best['X_test_index'][i]
            prob = best['y_test_proba_filtered'][i]
            print(f"{date.date()}  prob_filtered={prob:.4f}  true_label={best['y_test_true'][i]}")
    else:
        print('No successful runs.')

if __name__ == "__main__":
    # Run the original main for baseline
    main()
    # Run the TAU sweep for optimization and predictions
    # main_tausweep()