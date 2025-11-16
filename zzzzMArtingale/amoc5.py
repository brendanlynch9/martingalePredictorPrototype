# amoc_with_5yr_hardcoded.py
"""
Single-file pipeline: uses 5-year hardcoded annual samples (2021-2025) for:
 - AMOC (Sv) monthly/annual proxy (here annual)
 - Arctic sea ice extent (million km^2 -> converted to km^2)
 - Sunspot Number (annual mean SSN)
 - Solar-wind proxies (annual mean speed km/s, bz nT, density /cm3, Temperature K)
 - PIOMAS Arctic ice volume (10^3 km^3)

This file:
 - keeps your feature engineering and ML flow
 - uses small 5-year data arrays so the script runs without downloads
 - includes a short bibliography (authoritative data sources + where to get full monthly files)

USAGE:
    python amoc_with_5yr_hardcoded.py

NOTE:
  * The arrays below are 5-year ANNUAL values (2021-2025). They are representative samples so the pipeline runs.
  * For real, high-resolution monthly data, replace the arrays with the official CSVs from the bibliographic links below.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from itertools import product
from math import prod
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------
# UFT-F helper functions (kept minimal)
# -----------------------------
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
        result += int(r_i) * M_i * y_i
    return result % M

def get_product_pairs(N_mod, mod):
    pairs = []
    for x in range(mod):
        for y in range(mod):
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
            pass
        residues_comp = [c[1] for c in choice]
        try:
            candidate_comp = chinese_remainder(residues_comp, moduli)
            if candidate_comp > 1 and N % candidate_comp == 0 and is_prime(candidate_comp):
                factors_found.append(candidate_comp)
                factors_found.append(N // candidate_comp)
                return sorted(factors_found)
        except ValueError:
            pass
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
    if isinstance(series, np.ndarray):
        first = series[0]
    else:
        first = series.iloc[0]
    return np.diff(series, prepend=first)

# -----------------------------
# Hardcoded 5-year sample data (2021 - 2025 annual values)
# -----------------------------
# NOTE: These are annual values (one value per year) for years 2021-2025.
# Units:
#  - AMOC: Sverdrups (Sv)
#  - Sea-ice extent: million km^2 (converted to km^2 below)
#  - SSN: annual mean sunspot number (unitless)
#  - Solar wind speed: km/s, bz (nT), density (/cc), Temperature (K)
#  - PIOMAS volume: 10^3 km^3 (as PIOMAS uses)

YEARS = [2021, 2022, 2023, 2024, 2025]

# AMOC (annual mean at 26.5N) - SOURCE (for exact monthly series replace): Met Office / RAPID.
# Representative annual AMOC values (Sv) for 2021-2025 (hardcoded sample)
# SOURCE: RAPID observations / Met Office Climate Dashboard (download via RAPID/MetOffice pages).
AMOC_ANNUAL_SV = [18.5, 18.0, 17.8, 17.6, 17.2]  # sample annual means

# Arctic sea-ice extent (annual September minimum approximated here as annual proxy) in million km^2
# SOURCE: NSIDC Sea Ice Index (Northern Hemisphere monthly/annual)
SEA_ICE_EXTENT_MKM2 = [4.8, 5.0, 5.15, 4.9, 4.7]  # million km^2 (sample annual values)
# convert to km^2 (keep consistent with pipeline that used *1e6 earlier)
SEA_ICE_EXTENT_KM2 = [v * 1e6 for v in SEA_ICE_EXTENT_MKM2]

# Sunspot number (annual mean SSN) - SOURCE: SILSO / SIDC (monthly -> annual mean)
SUNSPOT_ANNUAL = [65.2, 58.9, 78.1, 98.7, 110.5]  # sample annual means (2021-2025)

# Solar wind proxies (annual means) - SOURCE: OMNI / CDAWeb / SWPC (these are representative)
SOLAR_WIND_SPEED = [430.0, 420.0, 450.0, 470.0, 520.0]   # km/s (annual mean)
SOLAR_WIND_BZ = [-1.2, -0.8, -0.6, -1.5, -2.0]           # nT (annual mean of Bz)
SOLAR_WIND_DENSITY = [6.5, 6.8, 7.0, 6.2, 5.8]          # /cm^3
SOLAR_WIND_TEMP = [1.6e5, 1.55e5, 1.7e5, 1.82e5, 2.0e5] # K (representative annual means)

# PIOMAS volume (Arctic monthly -> here annual means, units: 10^3 km^3)
# SOURCE: PIOMAS (Polar Science Center) monthly volume file
PIOMAS_VOLUME_1e3KM3 = [6.0, 5.8, 5.4, 5.2, 5.15]  # 10^3 km^3 (annual mean sample)

# -----------------------------
# Create DataFrame with one row per year (for compatibility with your pipeline)
# -----------------------------
df = pd.DataFrame({
    'Date': pd.to_datetime([f"{y}-07-01" for y in YEARS]),  # choose mid-year date for a simple monthly proxy
    'AMOC': AMOC_ANNUAL_SV,
    'Extent': SEA_ICE_EXTENT_KM2,
    'SSN': SUNSPOT_ANNUAL,
    'speed': SOLAR_WIND_SPEED,
    'bz_gse': SOLAR_WIND_BZ,
    'density': SOLAR_WIND_DENSITY,
    'Temperature': SOLAR_WIND_TEMP,
    'volume': PIOMAS_VOLUME_1e3KM3
})

# Keep a copy for inspection
print("Sample hardcoded 5-year dataset (annual proxies):")
print(df)

# -----------------------------
# Feature engineering (adapted from your pipeline)
# -----------------------------
df = df.sort_values('Date').reset_index(drop=True)

# Lag features (lag-1)
df['speed_lag1'] = df['speed'].shift(1).fillna(df['speed'].iloc[0])
df['bz_lag1'] = df['bz_gse'].shift(1).fillna(df['bz_gse'].iloc[0])

# Martingale difference
df['mart_diff_speed'] = martingale_difference(df['speed_lag1'].values)
df['mart_diff_bz'] = martingale_difference(df['bz_lag1'].values) * 0.1

# Geomagnetic jerks: use given years from your pipeline (mark 2024 & 2025 as jerks if present)
jerk_years = [2003, 2006, 2009, 2011, 2017, 2019, 2020, 2021, 2024, 2025]
df['year'] = df['Date'].dt.year
df['jerk'] = df['year'].isin(jerk_years).astype(int) * 1.5

# Early warning signals (rolling on the small sample: use expanding stats as proxy)
df['autocorrelation'] = df['AMOC'].rolling(window=3, min_periods=1).apply(lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 1 else 0, raw=False).fillna(0)
df['variance'] = df['AMOC'].rolling(window=3, min_periods=1).var().fillna(0)

# UFT-F on SSN (safe wrapper)
def apply_uft_f(ssn):
    if pd.isna(ssn) or ssn == 0:
        return 1.0
    try:
        factors, _ = unified_factorizer(int(abs(ssn)))
        if len(factors) == 0:
            return 1.0
        return prod(factors) / ssn if ssn != 0 else 1.0
    except Exception:
        return 1.0

df['UFT_F_SSN'] = df['SSN'].apply(apply_uft_f)

# Freshwater risk proxy
df['freshwater_risk'] = 1 / (df['Extent'] * (df['volume'].replace(0, np.nan).fillna(1)) + 1e-9)

# Target: low AMOC less than 15 Sv
df['low_AMOC'] = (df['AMOC'] < 15).astype(int)

# Prepare ML features
X_cols = ['Extent', 'SSN', 'speed_lag1', 'bz_lag1', 'mart_diff_speed', 'mart_diff_bz', 'UFT_F_SSN', 'density', 'Temperature', 'jerk', 'autocorrelation', 'variance', 'freshwater_risk']
for c in X_cols:
    if c not in df.columns:
        df[c] = 0.0
X = df[X_cols].fillna(0)
y = df['low_AMOC']

print("\nFeature matrix X (sample):")
print(X)

# Scale and train (note: tiny dataset -> purely demonstrative)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# If the target class is constant, we skip training to avoid errors
if len(y.unique()) == 1:
    print("\nWARNING: target 'low_AMOC' is constant in the 5-year sample. Skipping ML training.")
else:
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.4, random_state=42, stratify=y)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    clf = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
    clf.fit(X_train_res, y_train_res)
    y_pred = clf.predict(X_test)
    print("\nClassification report (sample):")
    print(classification_report(y_test, y_pred))

# -----------------------------
# Short bibliography / data sources (authoritative)
# -----------------------------
# 1) AMOC (RAPID observations) — Rapid project / Met Office:
#    - RAPID data & downloads: https://rapid.ac.uk/data/data-download  (RAPID project; often requires email for direct download)
#    - Met Office climate dashboard (AMOC page): https://climate.metoffice.cloud/amoc.html
# 2) Arctic sea ice extent (monthly/annual) — NSIDC Sea Ice Index:
#    - NSIDC Sea Ice Index data & CSV downloads: https://nsidc.org/data/seaice_index
#    - NOAA/NSIDC mirrored CSVs (example archive): https://noaadata.apps.nsidc.org/NOAA/G02135/seaice_index/
# 3) Sunspot Numbers (monthly & annual) — SILSO / SIDC:
#    - SILSO datafiles and monthly series: https://www.sidc.be/silso/datafiles  (monthly snm total: snmtotcsv.php)
#    - NOAA PSL time-series mirror: https://psl.noaa.gov/data/timeseries/month/SUNSPOT/
# 4) Solar Wind / OMNI (speed, Bz, density, temperature) — OMNI (NASA/GSFC) / CDAWeb / SWPC:
#    - OMNIWeb data explorer & download: https://omniweb.gsfc.nasa.gov/
#    - CDAWeb REST APIs / OMNI FTP (for scripted access)
# 5) PIOMAS Arctic Sea Ice Volume — Polar Science Center (UW APL):
#    - PIOMAS monthly data: https://psc.apl.uw.edu/research/projects/arctic-sea-ice-volume-anomaly/data/
#
# Replace the sample arrays above with the official monthly CSVs from these pages when you want the exact observed monthly values.

# -----------------------------
# Final note to you
# -----------------------------
print("\nScript finished. This run used representative 5-year annual samples (2021-2025).")
print("If you want me to replace the samples with exact monthly values (real data) from the authoritative CSVs above, say 'Fetch real monthly data' and I will attempt to retrieve and embed them into the script.")
