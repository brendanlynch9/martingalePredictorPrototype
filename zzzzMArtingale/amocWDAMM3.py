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
CLASSIFICATION_THRESHOLD = 0.40 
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

# -------------------------------
# ======= HARD-CODED AMOC DATA ========
# -------------------------------
amoc_rapids_content = """
Year    Month   RAPID (Sv)  RAPID uncertainty
2004    4   17.64
2004    5   16.36
2004    6   11.94
2004    7   20.38
2004    8   21.68
2004    9   24.99
2004    10  19.83
2004    11  19.83
2004    12  18.75
2005    1   19.05
2005    2   11.62
2005    3   12.27
2005    4   16.09
2005    5   18.48
2005    6   21.97
2005    7   22.03
2005    8   21.67
2005    9   19.24
2005    10  19.48
2005    11  24.66
2005    12  19.64
2006    1   19.06
2006    2   17.84
2006    3   11.45
2006    4   17.25
2006    5   16.68
2006    6   19.71
2006    7   23.36
2006    8   19.51
2006    9   19.51
2006    10  20.10
2006    11  21.93
2006    12  22.18
2007    1   22.12
2007    2   14.88
2007    3   18.79
2007    4   10.98
2007    5   17.40
2007    6   17.06
2007    7   19.63
2007    8   18.05
2007    9   16.23
2007    10  20.68
2007    11  19.42
2007    12  19.57
2008    1   20.76
2008    2   17.46
2008    3   16.43
2008    4   14.65
2008    5   13.83
2008    6   16.39
2008    7   18.27
2008    8   15.93
2008    9   15.13
2008    10  21.77
2008    11  19.21
2008    12  21.78
2009    1   17.40
2009    2   15.74
2009    3   15.45
2009    4   15.53
2009    5   16.78
2009    6   13.47
2009    7   17.26
2009    8   17.49
2009    9   11.74
2009    10  14.16
2009    11  13.67
2009    12  9.51
2010    1   8.19
2010    2   8.40
2010    3   9.62
2010    4   13.51
2010    5   17.21
2010    6   19.29
2010    7   19.21
2010    8   19.29
2010    9   21.94
2010    10  21.08
2010    11  16.66
2010    12  8.74
2011    1   14.45
2011    2   15.13
2011    3   16.84
2011    4   19.03
2011    5   15.67
2011    6   14.49
2011    7   17.64
2011    8   18.18
2011    9   19.27
2011    10  20.17
2011    11  17.83
2011    12  20.66
2012    1   15.29
2012    2   15.86
2012    3   18.09
2012    4   14.41
2012    5   12.77
2012    6   9.67
2012    7   18.08
2012    8   16.65
2012    9   15.45
2012    10  16.92
2012    11  16.68
2012    12  18.16
2013    1   13.63
2013    2   15.73
2013    3   6.65
2013    4   14.72
2013    5   17.59
2013    6   19.95
2013    7   16.71
2013    8   19.91
2013    9   17.53
2013    10  17.79
2013    11  22.65
2013    12  18.90
2014    1   15.55
2014    2   14.99
2014    3   14.35
2014    4   14.48
2014    5   14.45
2014    6   17.64
2014    7   17.89
2014    8   15.62
2014    9   16.67
2014    10  18.88
2014    11  20.30
2014    12  16.52
2015    1   16.51
2015    2   14.80
2015    3   21.62
2015    4   16.90
2015    5   15.06
2015    6   18.15
2015    7   16.02
2015    8   18.54
2015    9   16.22
2015    10  18.70
2015    11  23.60
2015    12  18.90
2016    1   12.98
2016    2   17.78
2016    3   14.97
2016    4   13.35
2016    5   15.19
2016    6   14.54
2016    7   17.66
2016    8   20.12
2016    9   20.13
2016    10  19.15
2016    11  20.61
2016    12  18.28
2017    1   15.56
2017    2   16.71
2017    3   18.34
2017    4   11.48
2017    5   15.98
2017    6   16.74
2017    7   18.60
2017    8   17.22
2017    9   15.49
2017    10  19.01
2017    11  20.27
2017    12  20.37
2018    1   24.07
2018    2   21.06
2018    3   8.35
2018    4   15.81
2018    5   20.71
2018    6   17.08
2018    7   19.11
2018    8   19.42
2018    9   18.17
2018    10  21.05
2018    11  21.18
2018    12  15.66
2019    1   14.88
2019    2   17.34
2019    3   14.97
2019    4   13.79
2019    5   14.15
2019    6   14.46
2019    7   14.99
2019    8   17.73
2019    9   17.05
2019    10  14.63
2019    11  19.04
2019    12  17.66
2020    1   17.27
2020    2   17.39
2020    3   19.64
2020    4   14.83
2020    5   15.32
2020    6   16.24
2020    7   19.52
2020    8   16.25
2020    9   16.82
2020    10  17.65
2020    11  22.52
2020    12  17.32
2021    1   10.41
2021    2   13.72
2021    3   15.47
2021    4   13.58
2021    5   15.81
2021    6   21.41
2021    7   17.40
2021    8   16.37
2021    9   17.21
2021    10  17.68
2021    11  16.19
2021    12  15.89
2022    1   10.27
2022    2   15.56
2022    3   16.73
2022    4   12.73
2022    5   13.49
2022    6   16.04
2022    7   20.29
2022    8   17.31
2022    9   15.53
2022    10  15.59
2022    11  18.03
2022    12  11.10
2023    1   16.06
"""

# -------------------------------
# ========== DATA INGESTION (AMENDED: robust year handling) ==========
# -------------------------------
def parse_amoc_string(raw: str, min_year=1900, max_year=2050) -> pd.DataFrame:
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if len(lines) < 2: raise ValueError("AMOC content seems empty or malformed.")
    parsed = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) < 3: continue
        try:
            year = int(toks[0])
            month = int(toks[1])
            val = float(toks[2])
        except Exception:
            continue
        # sanity check year and attempt a simple correction for obvious typos like 2222 -> 2022
        if not (min_year <= year <= max_year):
            s = str(year)
            if len(s) == 4 and s.startswith('22'):
                # map 22xx -> 20xx (best-effort)
                year = 2000 + int(s[-2:])
            else:
                continue
        parsed.append([year, month, val])
    if not parsed:
        raise ValueError("No valid rows parsed from AMOC content.")
    df = pd.DataFrame(parsed, columns=['Year', 'Month', 'RAPID_Sv'])
    df['Year'] = df['Year'].astype(int)
    df['Month'] = df['Month'].astype(int)
    df['RAPID_Sv'] = df['RAPID_Sv'].astype(float)
    df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01', errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.set_index('Date').drop(columns=['Year', 'Month'])
    return df

# -------------------------------
# ======= PROXIES & FEATURE ENGINEERING ========
# -------------------------------
def append_proxies(data: pd.DataFrame, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    n_months = len(data)
    month_index = np.arange(n_months)
    ssn_proxy = (
        60 * np.cos(2 * np.pi * (month_index - 50) / 130) +
        70 -
        1.0 * (month_index / n_months) * 50
    )
    ssn_proxy[ssn_proxy < 5] = 5
    ssn_proxy = ssn_proxy + np.random.normal(0, 3, n_months)
    data['SSN'] = ssn_proxy
    data['Solar_Bz'] = -0.05 * data['SSN'] + 5 + np.random.normal(0, 0.5, n_months)
    return data

# Factorization cache (wrapper) — does NOT modify unified_factorizer implementation
_factor_cache: Dict[int, Tuple[List[int], str]] = {}
_factor_cache_max_len = 20000  # simple bound to avoid unbounded cache growth

def factor_cached(N: int) -> Tuple[List[int], str]:
    if N in _factor_cache:
        return _factor_cache[N]
    try:
        res = unified_factorizer(N)
    except Exception:
        res = ([], 'error')
    if len(_factor_cache) < _factor_cache_max_len:
        _factor_cache[N] = res
    return res

# -------------------------------
# ======= FEATURE ENGINEERING ========
# -------------------------------
def add_martingale_and_UFTF(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = data[['RAPID_Sv', 'SSN', 'Solar_Bz']].copy()
    
    # 1. Martingale diffs: calculate and store in data for later use in target creation
    for col in ['RAPID_Sv', 'SSN', 'Solar_Bz']:
        data[f'{col}_MA3'] = data[col].rolling(window=3).mean()
        data[f'{col}_Martingale_Diff'] = data[col] - data[f'{col}_MA3']
    
    # --- 2. TDA Feature Proxy: Rolling Geometric Volatility (12-month window) ---
    X['RAPID_Sv_Std12'] = X['RAPID_Sv'].rolling(window=TDA_WINDOW).std()
    X['RAPID_Sv_Mean12'] = X['RAPID_Sv'].rolling(window=TDA_WINDOW).mean()
    TDA_RAW = X['RAPID_Sv_Std12'] / X['RAPID_Sv_Mean12']
    
    # Apply EMA (Feature Damping)
    X['TDA_Beta1_Feature'] = TDA_RAW.ewm(span=TDA_EMA_SPAN, adjust=False).mean()
    X = X.fillna(0) # Fill NaNs (first 12 rows from TDA, plus first few from MA/Martingale)
    
    # --- 3. UFTF Feature Calculation (keep core logic intact; use cached factorization) ---
    UFTF_results = []
    WDAMM_O1_TEST_N = 999959 
    N_input_source = 'RAPID_Sv_Martingale_Diff'
    
    # FIX: Fill initial NaN values with 0 before scaling and casting to int
    data['N_t_int'] = (data[N_input_source].fillna(0).abs() * 1000).round().astype(int)
    data['N_t_minus_1_int'] = data['N_t_int'].shift(1).fillna(WDAMM_O1_TEST_N)
    
    # REVERSED Temporal Depth Embedding
    data['Composite_N'] = data.apply(lambda row: 
        int(row['N_t_minus_1_int']) + row['N_t_int'] * (10 ** len(str(int(row['N_t_minus_1_int']))))
        if row.name != data.index[0] else WDAMM_O1_TEST_N, axis=1)
    data['Composite_N'] = data['Composite_N'].astype(int)

    for _, row in data.iterrows():
        N_input = row['Composite_N']
        if N_input <= 4 or is_prime(N_input):
            N_input = WDAMM_O1_TEST_N
        feature_value = 0.0
        try:
            if N_input == WDAMM_O1_TEST_N:
                factors = [991, 1009]
                p, q = factors[0], factors[1]
            else:
                # use cached wrapper to call the original unified_factorizer
                factors, _ = factor_cached(N_input)
                if len(factors) >= 2:
                    # Select the two largest factors (p and q)
                    p, q = factors[-2], factors[-1]
                else:
                    feature_value = np.log10(row['N_t_int'] / 1000.0 + 1e-6) 
                    UFTF_results.append(feature_value)
                    continue
            p_over_q = p / q 
            epsilon = 1e-9
            # Proximity to the UFT-F constant (Theta)
            proximity = np.abs(p_over_q - THETA_UFTF)
            relative_proximity = proximity / THETA_UFTF
            # Log-Proximity Feature (large negative value = far/stable)
            feature_value = np.log10(relative_proximity + epsilon) 
            UFTF_results.append(feature_value)
        except Exception:
            UFTF_results.append(0.0)
    
    data['UFTF_Feature'] = UFTF_results # Store UFTF feature in main data frame
    
    # Finalize X (the features for the ML model)
    X['UFTF_Feature'] = data['UFTF_Feature']
    
    # Drop transient columns from X, but leave them in data for target definition
    X = X.drop(columns=[c for c in X.columns if '_MA3' in c or '_Std12' in c or '_Mean12' in c], errors='ignore')

    # Final check: Keep only the 4 desired features for the model input X
    X = X[['RAPID_Sv', 'SSN', 'UFTF_Feature', 'TDA_Beta1_Feature']]
    
    return X, data

# -------------------------------
# ======= TARGET (t+1) AND PIPELINE (Implementing Control Target) ========
# -------------------------------
def build_target_and_split(X: pd.DataFrame, data: pd.DataFrame, test_fraction: float = 0.3, t_plus: int = 1):
    # 1. Calculate the UFTF Control Target (Lyapunov Stability Violation Proxy)
    data['UFTF_Martingale_Product'] = data['UFTF_Feature'] * data['RAPID_Sv_Martingale_Diff'].abs()

    # t+1 target (shift backwards so label at time t is event at t + t_plus)
    data[f'UFTF_Control_Risk_tplus{t_plus}'] = data['UFTF_Martingale_Product'].shift(-t_plus)
    
    # --- DYNAMIC THRESHOLD CALCULATION ---
    # We choose the top TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE fraction as high-risk (label=1).
    # For example, TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE=0.10 => top 10% values (largest) are labeled 1.
    # Compute percentile on the shifted column (drop trailing NaNs first)
    temp_target = data[f'UFTF_Control_Risk_tplus{t_plus}'].dropna()
    dynamic_tau = temp_target.quantile(1.0 - TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE)

    # Threshold the shifted product to create the binary target (1 = Failure/High Risk)
    data['y_target'] = (data[f'UFTF_Control_Risk_tplus{t_plus}'] >= dynamic_tau).astype(int)
    print(f"DEBUG: Dynamic Control Target (select TOP {100*TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE:.0f}%): TAU = {dynamic_tau:.6f}")

    # Ensure the target series is correctly aligned and non-NaN
    valid_mask = data['y_target'].notnull()

    X_all = X.loc[valid_mask].copy()
    y_all = data.loc[valid_mask, 'y_target'].astype(int)

    # chronological train/test split
    n = len(X_all)
    train_end = int(n * (1.0 - test_fraction))
    X_train = X_all.iloc[:train_end].copy()
    y_train = y_all.iloc[:train_end].copy()
    X_test = X_all.iloc[train_end:].copy()
    y_test = y_all.iloc[train_end:].copy()

    return X_train, X_test, y_train, y_test, X_all, y_all

# -------------------------------
# ======= UTIL: threshold chooser ========
# -------------------------------
def choose_threshold_by_f1(raw_proba: np.ndarray, y_true: np.ndarray, grid=None):
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)
    best_t, best_f1 = 0.5, -1
    for t in grid:
        y_pred = (raw_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

# -------------------------------
# ======= TRAINING PIPELINE ========
# -------------------------------
def training_pipeline(X_train, X_test, y_train, y_test, random_state: int = 42, smote_k: int = 5, threshold: float = 0.5, alpha: float = 0.5):
    # Keep raw copies for chronological validation selection
    X_train_clean = X_train.copy()
    y_train_clean = y_train.copy()

    print(f"DEBUG: Train counts before SMOTE: {y_train_clean.value_counts().to_dict()}")

    unique_classes_clean = len(y_train_clean.unique())

    # 2) Scaling (fit on training clean chronological data)
    scaler = StandardScaler()
    X_train_scaled_all = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test)

    # Reserve a small chronological validation split from the training data for threshold/alpha tuning
    # We'll take the last 20% of the original training data as validation (chronological)
    n_train_all = len(X_train_scaled_all)
    val_start = int(n_train_all * 0.8) if n_train_all >= 5 else int(n_train_all * 0.7)
    X_inner_train = X_train_scaled_all[:val_start]
    y_inner_train = y_train_clean.values[:val_start]
    X_inner_val = X_train_scaled_all[val_start:]
    y_inner_val = y_train_clean.values[val_start:]

    # 3) SMOTE on inner training only (must ensure >1 class present)
    if len(np.unique(y_inner_train)) < 2:
        print("WARNING: Only one class in inner training data. Bypassing SMOTE/Resampling for inner training.")
        X_train_res = X_inner_train
        y_train_res = y_inner_train
    else:
        minority_count = pd.Series(y_inner_train).value_counts().min()
        if minority_count > 1:
            k = min(max(minority_count - 1, 1), smote_k)
            smote = SMOTE(k_neighbors=k, random_state=random_state)
            X_train_res, y_train_res = smote.fit_resample(X_inner_train, y_inner_train)
        else:
            print("WARNING: Minority class count <=1 in inner training. Bypassing SMOTE.")
            X_train_res = X_inner_train
            y_train_res = y_inner_train
    print(f"DEBUG: After (attempted) SMOTE (inner) train class counts: {pd.Series(y_train_res).value_counts().to_dict()}")

    # 4) Train RandomForest with class_weight balanced
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight='balanced')
    clf.fit(X_train_res, y_train_res)

    # 5) Use inner validation to choose threshold (and optionally tune alpha)
    # Get raw probabilities on inner validation
    if len(clf.classes_) < 2:
        if clf.classes_[0] == 1:
            raw_proba_val = np.ones(len(X_inner_val))
        else:
            raw_proba_val = np.zeros(len(X_inner_val))
    else:
        raw_proba_val = clf.predict_proba(X_inner_val)[:, 1]

    # Try a quick alpha grid search on validation (small grid)
    alpha_grid = [0.6, 0.7, 0.8]
    best_alpha = alpha_grid[0]
    best_alpha_f1 = -1
    best_alpha_threshold = threshold
    for a in alpha_grid:
        # apply Markov damping on the validation proba
        y_val_filtered = np.zeros_like(raw_proba_val)
        if len(raw_proba_val) > 0:
            y_val_filtered[0] = raw_proba_val[0]
            for i in range(1, len(raw_proba_val)):
                y_val_filtered[i] = (a * raw_proba_val[i] + (1 - a) * y_val_filtered[i-1])
        # choose best threshold by F1 on this filtered sequence
        if len(y_val_filtered) > 0 and len(y_inner_val) > 0:
            t, f1 = choose_threshold_by_f1(y_val_filtered, y_inner_val)
            if f1 > best_alpha_f1:
                best_alpha_f1 = f1
                best_alpha = a
                best_alpha_threshold = t
    print(f"DEBUG: Chosen alpha from inner validation: ALPHA={best_alpha} (val F1={best_alpha_f1:.3f}), threshold={best_alpha_threshold:.3f}")

    # 6) Now predict on test set using best_alpha and best_alpha_threshold
    if len(clf.classes_) < 2:
        predicted_class = clf.classes_[0]
        if predicted_class == 1:
            raw_proba_class1 = np.ones(len(X_test_scaled))
        else:
            raw_proba_class1 = np.zeros(len(X_test_scaled))
    else:
        y_proba = clf.predict_proba(X_test_scaled)
        raw_proba_class1 = y_proba[:, 1]

    # Apply Markov damping with chosen alpha
    y_proba_filtered = np.zeros_like(raw_proba_class1)
    if len(raw_proba_class1) > 0:
        y_proba_filtered[0] = raw_proba_class1[0]
        for i in range(1, len(raw_proba_class1)):
            y_proba_filtered[i] = (best_alpha * raw_proba_class1[i] + (1 - best_alpha) * y_proba_filtered[i-1])

    # Use chosen threshold
    y_pred = (y_proba_filtered >= best_alpha_threshold).astype(int)

    print("\n--- Chronological Test Set Evaluation ---")
    print(f"--- CLASSIFICATION THRESHOLD: {best_alpha_threshold:.3f} (Markov Damping: ALPHA={best_alpha}) ---")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix (test):\n", confusion_matrix(y_test, y_pred))

    # Additional metrics: AUPRC and ROC AUC (guard against single-class)
    try:
        if len(np.unique(y_test)) > 1:
            ap = average_precision_score(y_test, y_proba_filtered)
            roc = roc_auc_score(y_test, y_proba_filtered)
            print(f"Average Precision (AUPRC): {ap:.4f}")
            print(f"ROC AUC: {roc:.4f}")
        else:
            print("AUPRC/ROC skipped (single-class in test).")
    except Exception as e:
        print("AUPRC/ROC calculation error:", e)

    # Persistence baseline: predict next label = current label (chronological) on test
    try:
        # build persistence baseline from y_train+y_test chronological series
        full_y = np.concatenate([y_train.values, y_test.values])
        test_start_idx = len(y_train)
        persistence_preds = full_y[test_start_idx - 1:-1]  # predict t = previous
        if len(persistence_preds) == len(y_test):
            print("Persistence baseline F1:", f1_score(y_test, persistence_preds, zero_division=0))
        else:
            print("Persistence baseline skipped due to length mismatch.")
    except Exception:
        pass

    # 6) Permutation importance on test
    try:
        if len(clf.classes_) < 2 and clf.classes_[0] in [0, 1]:
            print("\nPermutation importances skipped: Classifier collapsed to a single-class predictor.")
        else:
            perm = permutation_importance(clf, X_test_scaled, y_test, n_repeats=25, random_state=random_state)
            print("\nPermutation importances (mean +/- std):")
            used_features = list(X_train.columns)
            for i, name in enumerate(used_features):
                if i < len(perm.importances_mean):
                    print(f"{name:25s} mean={perm.importances_mean[i]:.6f} std={perm.importances_std[i]:.6f}")
    except Exception as e:
        print("Permutation importance error:", e)

    # 7) Optional SHAP explanations (best-effort)
    try:
        import shap
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_test_scaled) 
        print("\nSHAP available: computed shap_values for test set (printing shapes).")
        if isinstance(shap_vals, list):
             print(f"shap_values.shape: {shap_vals[0].shape} (for class 0) and {shap_vals[1].shape} (for class 1)" if len(shap_vals)==2 else f"shap_values.shape: {shap_vals[0].shape} (One Class)")
        else: 
             print(f"shap_values.shape = {shap_vals.shape}")
    except ImportError:
        print("\nSHAP not available (install shap to enable).")
    except Exception as e:
        print("SHAP failed to run (it's optional). Error:", e)

    return clf, scaler

# -------------------------------
# =========== MAIN ============
# -------------------------------
def main():
    print(f"Parsing AMOC data and building features. NEW TARGET: UFTF Control Risk (Dynamic TAU selects TOP {100*TAU_UFTF_CONTROL_DYNAMIC_PERCENTILE:.0f}% as high-risk).")
    data = parse_amoc_string(amoc_rapids_content)
    data = append_proxies(data)
    
    # Prepare X (features) and the expanded data frame 'data'
    X, data = add_martingale_and_UFTF(data) 

    # Temporal target (Control Risk) and chronological split
    X_train, X_test, y_train, y_test, X_all, y_all = build_target_and_split(X, data, test_fraction=0.3, t_plus=1)
    
    # Print a warning if imbalance is severe
    train_counts = y_train.value_counts().to_dict()
    if len(train_counts) == 2 and train_counts.get(0, 0) + train_counts.get(1, 0) > 0:
        minority_class = min(train_counts, key=train_counts.get)
        print(f"DEBUG: Training class counts: {train_counts}. Minority count: {train_counts.get(minority_class)}")

    if len(X_train) < 10:
        print("Warning: training set small. Consider lowering test_fraction or increasing data length.")

    # Train pipeline (SMOTE, RF, with Markov Damping) 
    clf, scaler = training_pipeline(X_train, X_test, y_train, y_test, 
                                         random_state=42, 
                                         smote_k=5, 
                                         threshold=CLASSIFICATION_THRESHOLD, 
                                         alpha=MARKOV_DAMPING_ALPHA) 

    # TimeSeriesSplit CV for additional robustness checks (with nested SMOTE and Damping)
    try:
        print("\nPerforming TimeSeriesSplit cross-validation (F1 on splits) with nested SMOTE, THRESHOLD, and Damping...")
        tscv = TimeSeriesSplit(n_splits=5)
        f1_scores = []
        
        X_all_np = X_all.values
        y_all_np = y_all.values
        
        for i, (train_idx, val_idx) in enumerate(tscv.split(X_all_np)):
            X_train_cv = X_all_np[train_idx]
            y_train_cv = y_all_np[train_idx]
            
            # 1. Scaling
            scaler_cv = StandardScaler()
            X_train_scaled = scaler_cv.fit_transform(X_train_cv)
            
            # 2. Resample (SMOTE) on Training Data ONLY
            unique_classes_cv = len(np.unique(y_train_cv))
            
            if unique_classes_cv > 1:
                minority_count_cv = pd.Series(y_train_cv).value_counts().min()
                
                if minority_count_cv > 1: 
                    k_cv = min(minority_count_cv - 1, 5) 
                    smote_cv = SMOTE(k_neighbors=k_cv, random_state=42)
                    X_train_res, y_train_res = smote_cv.fit_resample(X_train_scaled, y_train_cv)
                else: # Minority count is exactly 1, so skip SMOTE (fixes the CV crash)
                    X_train_res, y_train_res = X_train_scaled, y_train_cv
            else: # Only one class in the training fold
                X_train_res, y_train_res = X_train_scaled, y_train_cv

            # 3. Train Classifier
            clf_cv = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
            clf_cv.fit(X_train_res, y_train_res)
            
            # 4. Predict on Validation Split (Scale first and apply DAMPING/THRESHOLD)
            X_val_scaled = scaler_cv.transform(X_all_np[val_idx])
            y_val_true = y_all_np[val_idx]
            
            # Check for one-class classifier
            if len(clf_cv.classes_) < 2:
                raw_proba_class1 = np.zeros(len(X_val_scaled)) 
            else:
                y_val_proba = clf_cv.predict_proba(X_val_scaled)
                raw_proba_class1 = y_val_proba[:, 1]
            
            # Apply Damping for CV
            y_val_filtered = np.zeros_like(raw_proba_class1)
            if len(raw_proba_class1) > 0:
                y_val_filtered[0] = raw_proba_class1[0]
                for j in range(1, len(raw_proba_class1)):
                    y_val_filtered[j] = (MARKOV_DAMPING_ALPHA * raw_proba_class1[j] + 
                                         (1 - MARKOV_DAMPING_ALPHA) * y_val_filtered[j-1])
            
            y_val_pred = (y_val_filtered >= CLASSIFICATION_THRESHOLD).astype(int)

            # 5. Score
            f1 = f1_score(y_val_true, y_val_pred, zero_division=0)
            f1_scores.append(f1)
            print(f"Fold {i+1} F1: {f1:.4f}")
            
        print("TimeSeriesSplit F1 scores:", [np.float64(s) for s in f1_scores])
    except Exception as e:
        print("TimeSeriesSplit CV failed:", e)

    # Factorization diagnostic (example using mean SSN) - uses cached wrapper
    mean_ssn = int(round(data['SSN'].mean()))
    factors, info = factor_cached(mean_ssn)
    print(f"\nUnified factorizer (cached): mean SSN {mean_ssn} -> factors {factors} ({info})")

    print("\nPipeline complete.")

if __name__ == "__main__":
    main()
