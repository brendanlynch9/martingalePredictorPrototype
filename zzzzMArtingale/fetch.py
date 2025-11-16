# fetch.py  (updated robust downloader + parsers)
import os, io, sys, requests, traceback
import pandas as pd
import numpy as np
from datetime import datetime

os.makedirs("data_downloads", exist_ok=True)

def download_url(url, outpath, timeout=30):
    try:
        print(f"Trying: {url}")
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        with open(outpath, "wb") as f:
            f.write(r.content)
        print("Saved to:", outpath)
        return True
    except Exception as e:
        print("  -> failed:", repr(e))
        return False

# Candidate URLs (try several mirrors)
SILSO_URLS = [
    "https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv",
    "https://www.sidc.be/silso/DATA/SN_m_tot_V2.0.csv"
]
NSIDC_CANDIDATES = [
    # NSIDC / NOAA archive candidate paths (try a few common variants)
    "https://noaadata.apps.nsidc.org/NOAA/G02135/seaice_index/monthly/extent_nh.csv",
    "https://noaadata.apps.nsidc.org/NOAA/G02135/seaice_index/monthly/extent_nh_v4.0.csv",
    "https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/data/N_seaice_extent_monthly_v4.0.csv",
    "https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/data/extent_nh_v4.0.csv"
]
PIOMAS_CANDIDATES = [
    # A few common PIOMAS locations / naming conventions
    "https://psc.apl.uw.edu/wordpress/wp-content/uploads/schweiger/ice_volume/PIOMAS.monthly.Current.v2.1.csv",
    "https://psc.apl.uw.edu/wordpress/wp-content/uploads/schweiger/ice_volume/PIOMAS.monthly.Current.v2.1.txt",
    "https://psc.apl.uw.edu/research/projects/arctic-sea-ice-volume-anomaly/data/PIOMAS.monthly.Current.v2.1.csv"
]
OMNI_CANDIDATES = [
    # candidate OMNI lists (may not exist exactly; we try a few)
    "https://spdf.gsfc.nasa.gov/pub/data/omni/omni_min/omni_min_monthly.txt",
    "https://spdf.gsfc.nasa.gov/pub/data/omni/omni_min/omni_min_monthly.dat",
    "https://spdf.gsfc.nasa.gov/pub/data/omni/omni_min/omni_min_1hr.txt"
]

def try_download_list(urls, outpath):
    for u in urls:
        ok = download_url(u, outpath)
        if ok:
            return True
    return False

# 1) SILSO
silso_local = "data_downloads/silso_monthly_sn_m_tot_V2.0.csv"
if not os.path.exists(silso_local):
    ok = try_download_list(SILSO_URLS, silso_local)
else:
    ok = True
print("SILSO:", "FOUND" if ok else "MISSING")

# 2) NSIDC
nsidc_local = "data_downloads/nsidc_nh_extent_monthly.csv"
if not os.path.exists(nsidc_local):
    ok_n = try_download_list(NSIDC_CANDIDATES, nsidc_local)
else:
    ok_n = True
print("NSIDC:", "FOUND" if ok_n else "MISSING")

# 3) PIOMAS
piomas_local = "data_downloads/piomas_monthly.csv"
if not os.path.exists(piomas_local):
    ok_p = try_download_list(PIOMAS_CANDIDATES, piomas_local)
else:
    ok_p = True
print("PIOMAS:", "FOUND" if ok_p else "MISSING")

# 4) OMNI (optional)
omni_local = "data_downloads/omni_monthly.txt"
if not os.path.exists(omni_local):
    ok_o = try_download_list(OMNI_CANDIDATES, omni_local)
else:
    ok_o = True
print("OMNI (solar wind):", "FOUND" if ok_o else "MISSING")

print("\nParsing any files we have...\n")

# Parsers (robust)
def parse_silso(path):
    txt = open(path, 'r', errors='ignore').read()
    # try semicolon first
    try:
        df = pd.read_csv(io.StringIO(txt), sep=';', header=None, comment='#', engine='python')
        if df.shape[1] >= 4:
            df = df.iloc[:, :4]
            df.columns = ['year','month','decimal_date','SSN']
        else:
            raise ValueError("not semicolon format")
    except Exception:
        df = pd.read_csv(io.StringIO(txt), header=None, comment='#', engine='python')
        df = df.iloc[:, :4]
        df.columns = ['year','month','decimal_date','SSN']
    df['Date'] = pd.to_datetime(df['year'].astype(int).astype(str) + "-" + df['month'].astype(int).astype(str) + "-01")
    df = df.sort_values('Date').reset_index(drop=True)
    cutoff = df['Date'].max() - pd.DateOffset(years=5)
    return df[df['Date'] > cutoff][['Date','SSN']]

def parse_nsidc(path):
    txt = open(path, 'r', errors='ignore').read()
    # try comma
    df = None
    for sep in [',',';',r'\s+']:
        try:
            df_try = pd.read_csv(io.StringIO(txt), sep=sep, comment='#', engine='python')
            # heuristics: find columns that look like Year/Month and an extent column
            cols = [c.lower() for c in df_try.columns.astype(str)]
            if any('year' in c for c in cols) and any('month' in c for c in cols):
                df = df_try
                break
        except Exception:
            continue
    if df is None:
        raise ValueError("Could not infer NSIDC format; open the file and check header lines.")
    # find year and month cols
    year_col = [c for c in df.columns if 'year' in str(c).lower()][0]
    month_col = [c for c in df.columns if 'month' in str(c).lower()][0]
    # find extent column (north)
    extent_candidates = [c for c in df.columns if 'extent' in str(c).lower() and ('north' in str(c).lower() or 'nh' in str(c).lower())]
    if len(extent_candidates) == 0:
        # fallback: numeric column after year/month
        numeric_cols = df.select_dtypes(include=[float,int]).columns.tolist()
        col = numeric_cols[0] if len(numeric_cols)>0 else None
    else:
        col = extent_candidates[0]
    df['Date'] = pd.to_datetime(df[year_col].astype(int).astype(str) + "-" + df[month_col].astype(int).astype(str) + "-01")
    df = df.sort_values('Date').reset_index(drop=True)
    cutoff = df['Date'].max() - pd.DateOffset(years=5)
    out = df[df['Date'] > cutoff][['Date', col]].copy()
    out.columns = ['Date','Extent']
    return out

def parse_piomas(path):
    txt = open(path, 'r', errors='ignore').read()
    # Many PIOMAS distributions use 1 row per year with 12 monthly columns; try to parse that.
    try:
        # whitespace-delimited table -> headerless rows: year M1 M2 ... M12
        df = pd.read_csv(io.StringIO(txt), delim_whitespace=True, comment='#', header=None, engine='python')
        if df.shape[1] >= 13:
            years = df.iloc[:,0].astype(int)
            months_cols = df.iloc[:,1:13]
            rows = []
            for idx, y in enumerate(years):
                for m in range(12):
                    val = months_cols.iloc[idx, m]
                    try:
                        v = float(str(val).replace(',', '').strip())
                        if np.isclose(v, -1.0):
                            v = np.nan
                    except:
                        v = np.nan
                    rows.append((y, m+1, v))
            long = pd.DataFrame(rows, columns=['year','month','volume'])
            long['Date'] = pd.to_datetime(long['year'].astype(int).astype(str) + "-" + long['month'].astype(int).astype(str) + "-01")
            long = long.sort_values('Date').reset_index(drop=True)
            cutoff = long['Date'].max() - pd.DateOffset(years=5)
            return long[long['Date'] > cutoff][['Date','volume']]
    except Exception:
        pass
    # fallback: try csv with year,month,volume
    try:
        df2 = pd.read_csv(io.StringIO(txt), comment='#', engine='python')
        lowcols = [c.lower() for c in df2.columns.astype(str)]
        if 'year' in lowcols and 'month' in lowcols and ('volume' in lowcols or 'vol' in ''.join(lowcols)):
            # rename heuristics
            col_map = {}
            for c in df2.columns:
                lc = c.lower()
                if 'year' in lc: col_map[c] = 'year'
                if 'month' in lc: col_map[c] = 'month'
                if 'volume' in lc or 'vol' in lc: col_map[c] = 'volume'
            df2 = df2.rename(columns=col_map)
            df2['Date'] = pd.to_datetime(df2['year'].astype(int).astype(str) + "-" + df2['month'].astype(int).astype(str) + "-01")
            cutoff = df2['Date'].max() - pd.DateOffset(years=5)
            return df2[df2['Date'] > cutoff][['Date','volume']]
    except Exception:
        pass
    raise ValueError("PIOMAS parsing failed - file format unexpected. If you have PIOMAS monthly CSV, place it at: " + path)

# Now actually parse what's present
results = {}
if os.path.exists(silso_local):
    try:
        results['silso'] = parse_silso(silso_local)
        print("SILSO rows:", len(results['silso']), "range:", results['silso']['Date'].min().date(), "to", results['silso']['Date'].max().date())
    except Exception as e:
        print("SILSO parse failed:", e)
        traceback.print_exc()

if os.path.exists(nsidc_local):
    try:
        results['nsidc'] = parse_nsidc(nsidc_local)
        print("NSIDC rows:", len(results['nsidc']), "range:", results['nsidc']['Date'].min().date(), "to", results['nsidc']['Date'].max().date())
    except Exception as e:
        print("NSIDC parse failed:", e)
        traceback.print_exc()

if os.path.exists(piomas_local):
    try:
        results['piomas'] = parse_piomas(piomas_local)
        print("PIOMAS rows:", len(results['piomas']), "range:", results['piomas']['Date'].min().date(), "to", results['piomas']['Date'].max().date())
    except Exception as e:
        print("PIOMAS parse failed:", e)
        traceback.print_exc()

# final report & instructions
print("\nSummary of parsed datasets:")
for k in ['silso','nsidc','piomas','omni']:
    print(f"  {k}: {'OK' if k in results else 'MISSING/FAILED'}")

print("\nIf NSIDC or PIOMAS are still MISSING/FAILED:")
print(" - Manually download the monthly CSV from the authoritative pages and save to these filenames:")
print("    NSIDC: data_downloads/nsidc_nh_extent_monthly.csv")
print("    PIOMAS: data_downloads/piomas_monthly.csv")
print(" - Useful pages:")
print("    NSIDC Sea Ice Index: https://nsidc.org/data/seaice_index")
print("    PIOMAS: https://psc.apl.uw.edu/research/projects/arctic-sea-ice-volume-anomaly/data/")
print("\nIf you paste the first ~60 lines of a failing file here, I will tell you exactly how to parse it and update the parser accordingly.")
