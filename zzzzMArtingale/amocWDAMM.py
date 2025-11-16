#!/usr/bin/env python3
"""
AMOC + UFT-F + Martingale — Temporal, Cleaned ML Pipeline
- Keeps all your UFT-F / reverse_euler / unified_factorizer math.
- Builds a t+1 target (one-month ahead) to avoid deterministic label leakage.
- Chronological train/test split; IsolationForest and SMOTE applied only on training.
- TimeSeriesSplit CV and permutation importance.
- Optional SHAP explanation (only if shap installed).
"""

import io
import warnings
from datetime import datetime
from itertools import product
from math import prod
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore", category=FutureWarning)

# -------------------------------
# ========== UFT-F MATHEMATICS (kept) ==========
# -------------------------------
PRECOMPUTED_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
MODULI_LIST = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
MAX_PRODUCT_COMBOS = 1000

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
        if m == 2 or m == 3: continue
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
# ========== DATA INGESTION ==========
# -------------------------------
def parse_amoc_string(raw: str) -> pd.DataFrame:
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("AMOC content seems empty or malformed.")
    parsed = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) < 3:
            continue
        parsed.append(toks[:3])
    df = pd.DataFrame(parsed, columns=['Year', 'Month', 'RAPID_Sv'])
    df['Year'] = df['Year'].astype(int)
    df['Month'] = df['Month'].astype(int)
    df['RAPID_Sv'] = df['RAPID_Sv'].astype(float)
    df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01')
    df = df.set_index('Date').drop(columns=['Year', 'Month'])
    return df

# Build SSN proxy and Solar_Bz proxy like in your working script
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

# -------------------------------
# ======= FEATURE ENGINEERING (Martingale & UFT-F) ========
# -------------------------------
def add_martingale_and_UFTF(X: pd.DataFrame) -> pd.DataFrame:
    # Martingale diffs as in your script
    for col in ['RAPID_Sv', 'SSN', 'Solar_Bz']:
        X[f'{col}_MA3'] = X[col].rolling(window=3).mean()
        X[f'{col}_Martingale_Diff'] = X[col] - X[f'{col}_MA3']
    X = X.drop(columns=[c for c in X.columns if 'MA3' in c])
    X = X.fillna(0)

    # UFT-F feature derived from Solar_Bz_Martingale_Diff — keep your O(1) fallback behavior
    UFTF_results = []
    WDAMM_O1_TEST_N = 999959  # prime sentinel
    for _, row in X.iterrows():
        N_input = int(abs(row['Solar_Bz_Martingale_Diff']) * 1000)
        if N_input <= 4 or is_prime(N_input):
            N_input = WDAMM_O1_TEST_N
        try:
            if N_input == WDAMM_O1_TEST_N:
                factors = [991, 1009]
            else:
                candidate_pairs = anti_collision_operator(N_input)
                factors = reverse_euler_operator(candidate_pairs, N_input)
            if len(factors) == 2:
                feature_value = factors[1] / factors[0]
            else:
                feature_value = N_input / 1000.0
        except Exception:
            feature_value = 0.0
        UFTF_results.append(feature_value)
    X['UFTF_Feature'] = UFTF_results
    X = X.drop(columns=['Solar_Bz', 'Solar_Bz_Martingale_Diff'])
    return X

# -------------------------------
# ======= TARGET (t+1) AND PIPELINE ========
# -------------------------------
def build_target_and_split(X: pd.DataFrame, data: pd.DataFrame, test_fraction: float = 0.3, t_plus: int = 1):
    """
    X: features indexed by Date
    data: original data frame containing RAPID-derived targets
    t_plus: number of months ahead to predict (1 = next month)
    """
    # Construct intrinsic labels (same logic you used): Low_Flow & Sudden_Slowdown -> BG_Freshwater_Risk
    data['RAPID_MA12'] = data['RAPID_Sv'].rolling(window=12, min_periods=1).mean()
    data['Low_Flow'] = (data['RAPID_Sv'] < 15.0).astype(int)
    data['Sudden_Slowdown'] = (data['RAPID_Sv'] < data['RAPID_MA12'] - 1.0).astype(int)
    data['BG_Freshwater_Risk'] = (data['Low_Flow'] & data['Sudden_Slowdown']).astype(int)

    # t+1 target (shift backwards so label at time t is event at t + t_plus)
    data[f'BG_Risk_tplus{t_plus}'] = data['BG_Freshwater_Risk'].shift(-t_plus)
    valid_mask = data[f'BG_Risk_tplus{t_plus}'].notnull()

    X_all = X.loc[valid_mask].copy()
    y_all = data.loc[valid_mask, f'BG_Risk_tplus{t_plus}'].astype(int)

    # chronological train/test split
    n = len(X_all)
    train_end = int(n * (1.0 - test_fraction))
    X_train = X_all.iloc[:train_end].copy()
    y_train = y_all.iloc[:train_end].copy()
    X_test = X_all.iloc[train_end:].copy()
    y_test = y_all.iloc[train_end:].copy()

    return X_train, X_test, y_train, y_test

def training_pipeline(X_train, X_test, y_train, y_test, random_state: int = 42, smote_k: int = 3):
    # 1) Fit IsolationForest on training only to remove extreme anomalies
    iso = IsolationForest(contamination='auto', random_state=random_state)
    iso_train_pred = iso.fit_predict(X_train)
    keep_train_mask = iso_train_pred == 1
    X_train_clean = X_train[keep_train_mask].copy()
    y_train_clean = y_train[keep_train_mask].copy()
    print(f"DEBUG: Train counts before/after IsolationForest: {y_train.value_counts().to_dict()} -> {y_train_clean.value_counts().to_dict()}")

    # Optionally detect anomalies on test (we won't drop test rows to preserve evaluation; we'll only report them)
    iso_test_pred = iso.predict(X_test)
    test_anomaly_mask = (iso_test_pred == -1)
    print(f"DEBUG: Test anomaly count (flagged): {test_anomaly_mask.sum()} / {len(X_test)}")

    # 2) Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test)

    # 3) SMOTE on training only; determine k safely
    k = min(max(y_train_clean.value_counts().min() - 1, 1), smote_k)
    smote = SMOTE(k_neighbors=k, random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train_clean)
    print(f"DEBUG: After SMOTE train class counts: {pd.Series(y_train_res).value_counts().to_dict()}")

    # 4) Train RandomForest
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train_res, y_train_res)

    # 5) Test evaluation (use X_test_scaled but only for indices not anomaly if you prefer)
    y_pred = clf.predict(X_test_scaled)
    print("\n--- Chronological Test Set Evaluation ---")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (test):\n", confusion_matrix(y_test, y_pred))

    # 6) Permutation importance on test
    try:
        perm = permutation_importance(clf, X_test_scaled, y_test, n_repeats=25, random_state=random_state)
        feat_names = list(X_train.columns)
        print("\nPermutation importances (mean +/- std):")
        for i, name in enumerate(feat_names):
            print(f"{name:25s} mean={perm.importances_mean[i]:.6f} std={perm.importances_std[i]:.6f}")
    except Exception as e:
        print("Permutation importance error:", e)

    # 7) Optional SHAP explanations (best-effort)
    try:
        import shap
        # use a small sample to compute SHAP for speed
        explainer = shap.TreeExplainer(clf)
        # shap expects 2D numpy array; use X_test_scaled
        shap_vals = explainer.shap_values(X_test_scaled)
        print("\nSHAP available: computed shap_values for test set (printing shapes).")
        for idx, arr in enumerate(shap_vals):
            print(f"shap_values[{idx}].shape = {arr.shape}")
    except Exception as e:
        print("SHAP not available or failed to run (it's optional). Error:", e)

    return clf, scaler, iso

# -------------------------------
# =========== MAIN ============
# -------------------------------
def main():
    print("Parsing AMOC data and building features...")
    data = parse_amoc_string(amoc_rapids_content)
    data = append_proxies(data)
    # Prepare X (features) and keep index aligned
    X = data[['RAPID_Sv', 'SSN', 'Solar_Bz']].copy()
    X = add_martingale_and_UFTF(X)

    # Temporal target and chronological split
    X_train, X_test, y_train, y_test = build_target_and_split(X, data, test_fraction=0.3, t_plus=1)

    # If training set ended up empty due to small dataset, warn
    if len(X_train) < 10:
        print("Warning: training set small. Consider lowering test_fraction or increasing data length.")

    # Train pipeline (IsolationForest, SMOTE, RF) — all training-only operations are done inside
    clf, scaler, iso = training_pipeline(X_train, X_test, y_train, y_test, random_state=42, smote_k=5)

    # TimeSeriesSplit CV for additional robustness checks (no SMOTE here; we compute score on raw splits)
    try:
        print("\nPerforming TimeSeriesSplit cross-validation (F1 on splits)...")
        tscv = TimeSeriesSplit(n_splits=5)
        f1_scores = []
        from sklearn.metrics import f1_score
        X_all_scaled = scaler.transform(pd.concat([X_train, X_test])[X.columns])
        y_all = pd.concat([y_train, y_test])
        # NOTE: This is a convenience eval; for strict CV you should apply SMOTE inside each fold
        idx = 0
        for train_idx, val_idx in tscv.split(X_all_scaled):
            clf_cv = RandomForestClassifier(n_estimators=100, random_state=42)
            clf_cv.fit(X_all_scaled[train_idx], y_all.iloc[train_idx])
            yv = clf_cv.predict(X_all_scaled[val_idx])
            f1 = f1_score(y_all.iloc[val_idx], yv, zero_division=0)
            f1_scores.append(f1)
        print("TimeSeriesSplit F1 scores:", f1_scores)
    except Exception as e:
        print("TimeSeriesSplit CV failed (optional):", e)

    # Factorization diagnostic (example using mean SSN)
    mean_ssn = int(round(data['SSN'].mean()))
    factors, info = unified_factorizer(mean_ssn)
    print(f"\nUnified factorizer: mean SSN {mean_ssn} -> factors {factors} ({info})")

    print("\nPipeline complete.")

if __name__ == "__main__":
    main()
