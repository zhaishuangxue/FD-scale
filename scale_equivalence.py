
import numpy as np
from pathlib import Path
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, bounds

# =====================================================================
# Paths
# =====================================================================
DIR_1K = r'E:\flash drought\1km'
DIR_25 = r'E:\flash drought\cropland_FD_25'
OUT_DIR = r'E:\study\PHD\scale_equivalence_results'

# =====================================================================
# Parameters
# =====================================================================
YEARS = list(range(1992, 2024))
FD_VAR = 'frequency'
QUANTILES = np.arange(10, 100)
MIN_FINE_PIXELS = 1

def scan_quantiles(coarse, fine_subgrid, quantiles=np.arange(10, 100)):
    coarse = np.asarray(coarse, dtype=float)
    fine = np.asarray(fine_subgrid, dtype=float)
    if coarse.ndim != 1 or fine.ndim != 2 or len(coarse) != len(fine):
        raise ValueError('Expected coarse[n] and fine_subgrid[n,pixels]')
    valid = np.isfinite(coarse) & np.isfinite(fine).any(1)
    coarse = coarse[valid]
    fine = fine[valid]
    if not len(coarse):
        raise ValueError('No valid paired grids')
    q = np.nanpercentile(fine, quantiles, axis=1)
    delta = coarse[None, :] - q
    return {'quantiles': np.asarray(quantiles), 'MAE': np.mean(abs(delta), 1), 'RMSE': np.sqrt(np.mean(delta ** 2, 1)), 'bias': np.mean(delta, 1), 'N': len(coarse), 'best_global_quantile': int(np.asarray(quantiles)[np.argmin(np.mean(abs(delta), 1))])}

def cropland_fraction_and_selection(mask, block=25, threshold=0.75):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] % block or mask.shape[1] % block:
        raise ValueError('Shape must be divisible by block')
    f = mask.reshape(mask.shape[0] // block, block, mask.shape[1] // block, block).mean((1, 3))
    return (f, f > threshold)

# =====================================================================
# Raster analysis
# =====================================================================
def analyze_year(year):
    fine_file = Path(DIR_1K) / str(year) / f'{year}_{FD_VAR}.tif'
    coarse_file = Path(DIR_25) / str(year) / f'{year}_{FD_VAR}.tif'
    for file in (fine_file, coarse_file):
        if not file.is_file():
            raise FileNotFoundError(f'输入栅格不存在：{file}')
    errors = []
    with rasterio.open(fine_file) as fine, rasterio.open(coarse_file) as coarse:
        if fine.crs is None or coarse.crs is None:
            raise ValueError('输入必须有明确CRS')
        if fine.transform.b != 0 or fine.transform.d != 0:
            raise ValueError('细网格必须为无旋转的north-up栅格')
        a = coarse.read(1, masked=True)
        valid = ~np.ma.getmaskarray(a) & np.isfinite(a.data) & (a.data > 0)
        for row, col in np.argwhere(valid):
            bb = bounds(Window(int(col), int(row), 1, 1), coarse.transform)
            if fine.crs != coarse.crs:
                raise ValueError('此分位数提取实现要求两个栅格同CRS，请先配准')
            w, s, e, n = bb
            # Pixel centers inside the coarse cell; half-open boundaries.
            c0 = max(0, int(np.ceil((w-fine.transform.c)/fine.transform.a-.5)))
            c1 = min(fine.width, int(np.ceil((e-fine.transform.c)/fine.transform.a-.5)))
            r0 = max(0, int(np.ceil((n-fine.transform.f)/fine.transform.e-.5)))
            r1 = min(fine.height, int(np.ceil((s-fine.transform.f)/fine.transform.e-.5)))
            if c1 <= c0 or r1 <= r0:
                continue
            values = fine.read(1, window=Window(c0,r0,c1-c0,r1-r0), masked=True).compressed()
            values = values[np.isfinite(values)]
            if len(values) < MIN_FINE_PIXELS:
                continue
            errors.append(float(a.data[row,col])-np.percentile(values,QUANTILES))
    if not errors:
        raise ValueError(f'{year}无有效粗细网格配对')
    delta = np.asarray(errors)
    return delta

# =====================================================================
# Main analysis
# =====================================================================
def analyze_scale_equivalence():
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    total_abs = np.zeros(len(QUANTILES))
    total_sq = total_abs.copy()
    total_bias = total_abs.copy()
    total_n = 0
    annual = []
    for year in YEARS:
        delta = analyze_year(year)
        count = len(delta)
        total_abs += abs(delta).sum(0)
        total_sq += (delta**2).sum(0)
        total_bias += delta.sum(0)
        total_n += count
        for j,q in enumerate(QUANTILES):
            annual.append({'year':year,'quantile':int(q),'N':count,'MAE':float(abs(delta[:,j]).mean()),'RMSE':float(np.sqrt((delta[:,j]**2).mean())),'bias':float(delta[:,j].mean())})
        print(f'{year}：{count}个有效粗网格')
    if total_n == 0:
        raise ValueError('无有效配对')
    result = pd.DataFrame({'quantile':QUANTILES,'N':total_n,'MAE':total_abs/total_n,'RMSE':np.sqrt(total_sq/total_n),'bias':total_bias/total_n})
    result.to_csv(out/'global_quantile_scan.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(annual).to_csv(out/'annual_quantile_scan.csv',index=False,encoding='utf-8-sig')
    print('MAE最优分位数：',int(result.loc[result.MAE.idxmin(),'quantile']))
    print(f'结果保存至：{out}')
    return result

# =====================================================================
# Entry point
# =====================================================================
if __name__ == '__main__':
    analyze_scale_equivalence()
