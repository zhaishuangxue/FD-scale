
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
import rasterio
from rasterio.warp import reproject, Resampling

# =====================================================================
# Paths  输入为综合差异栅格及解释因子栅格
# =====================================================================
TARGET_TIF = r'E:\flash drought\factor_inputs\entropy_difference_India.tif'
FACTOR_DIR = r'E:\flash drought\factor_inputs\India'
OUT_DIR = r'E:\study\PHD\factor_associations_results'

# =====================================================================
# Parameters
# =====================================================================
MIN_N = 10
RESAMPLING = Resampling.average  # 连续因子；类别因子请改为nearest

def correlate(target, factors, min_n=10):
    target = np.asarray(target, dtype=float)
    rows = []
    for name, values in factors.items():
        a = np.asarray(values, dtype=float)
        if a.shape != target.shape:
            raise ValueError(f'Grid mismatch for {name}')
        v = np.isfinite(a) & np.isfinite(target)
        n = int(v.sum())
        if n < min_n or np.ptp(a[v]) == 0 or np.ptp(target[v]) == 0:
            rho = p = float('nan')
        else:
            rho, p = spearmanr(target[v], a[v])
        rows.append({'factor': name, 'N': n, 'rho': rho, 'p_unadjusted': p})
    return pd.DataFrame(rows)

# =====================================================================
# Raster utilities
# =====================================================================
def read_target(path):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f'Missing CRS: {path}')
        return src.read(1, masked=True).astype('float64').filled(np.nan), src.transform, src.crs

def read_factor(path, shape, transform, crs):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f'Missing CRS: {path}')
        values = src.read(1, masked=True).astype('float64').filled(np.nan)
        aligned = np.full(shape, np.nan)
        reproject(values, aligned, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=np.nan, dst_transform=transform, dst_crs=crs,
                  dst_nodata=np.nan, resampling=RESAMPLING)
        return aligned

# =====================================================================
# Main analysis
# =====================================================================
def analyze_factors():
    target_file = Path(TARGET_TIF)
    if not target_file.is_file():
        raise FileNotFoundError(f'请设置TARGET_TIF为实际综合差异栅格：{target_file}')
    files = sorted(Path(FACTOR_DIR).rglob('*.tif'))
    files = [p for p in files if p.resolve() != target_file.resolve()]
    if not files:
        raise FileNotFoundError(f'FACTOR_DIR中没有因子TIF：{FACTOR_DIR}')
    target, transform, crs = read_target(target_file)
    results = []
    for file in files:
        name = str(file.relative_to(FACTOR_DIR)).replace('\\', '/')
        factor = read_factor(file, target.shape, transform, crs)
        results.append(correlate(target, {name: factor}, MIN_N))
        print(f'完成：{name}')
    result = pd.concat(results, ignore_index=True)
    result['abs_rho'] = result['rho'].abs()
    result = result.sort_values('abs_rho', ascending=False)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / 'factor_spearman_correlations.csv', index=False, encoding='utf-8-sig')
    print(f'结果保存至：{out}')
    return result

# =====================================================================
# Entry point
# =====================================================================
if __name__ == '__main__':
    analyze_factors()
