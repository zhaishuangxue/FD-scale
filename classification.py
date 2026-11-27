# -*- coding: utf-8 -*-



from pathlib import Path
import os
import argparse, json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds, bounds
from rasterio.warp import transform_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
import pandas as pd

# =====================================================================
# Paths and Parameters
# =====================================================================

FINE_ROOT = 'E:/flash drought/1km'
COARSE_ROOT = 'E:/flash drought/cropland_FD_25'
OUTPUT = 'E:\\study\\PHD\\results'
HOTSPOT_CACHE = 'E:/study/PHD/WRR_OriginalColors15_20261124_182038/inputs/cache'
ESA_SOURCE = 'E:/study/PHD/WRR_Reanalysis_20261125/data/ESA_CCI_2020_300m.tif'
STATISTICS_DIR = 'E:/study/PHD/WRR_OriginalColors15_20261124_182038/source_statistics'
COUNTRIES = 'E:\\study\\PHD'
YEARS = [1992, 2023]
SAMPLE_PER_YEAR = 20000
VARIABLES = ['frequency', 'severity_0_40', 'duration_pentad', 'intensity_class', 'recovery_pentad']
KEYS = ['frequency', 'severity_0_40', 'duration_pentad', 'intensity_class', 'recovery_pentad']

# =====================================================================
# Utilities and analysis functions
# =====================================================================

def config():
    c = {'fine_root': FINE_ROOT, 'coarse_root': COARSE_ROOT, 'output': OUTPUT, 'hotspot_cache': HOTSPOT_CACHE, 'esa_source': ESA_SOURCE, 'statistics_dir': STATISTICS_DIR, 'countries': COUNTRIES, 'years': YEARS, 'seed': SEED, 'sample_per_year': SAMPLE_PER_YEAR, 'variables': VARIABLES}
    c['out'] = Path(OUTPUT)
    c['out'].mkdir(parents=True, exist_ok=True)
    return c

def tiles_covering_valid(fine, coarse, halo=0):
    from rasterio.warp import reproject
    from rasterio.enums import Resampling
    from scipy.ndimage import binary_dilation
    a = coarse.read(1, masked=True)
    valid = ~np.ma.getmaskarray(a) & np.isfinite(a.data)
    if halo:
        valid = binary_dilation(valid, iterations=halo)
    h = (fine.height + 255) // 256
    w = (fine.width + 255) // 256
    cover = np.zeros((h, w), dtype='uint8')
    reproject(valid.astype('uint8'), cover, src_transform=coarse.transform, src_crs=coarse.crs, dst_transform=fine.transform * rasterio.Affine.scale(256, 256), dst_crs=fine.crs, resampling=Resampling.max)
    cover = binary_dilation(cover > 0, iterations=1)
    for row, col in np.argwhere(cover):
        y = int(row) * 256
        x = int(col) * 256
        yield Window(x, y, min(256, fine.width - x), min(256, fine.height - y))

def entropy_weights(z):

    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2 or (not np.isfinite(z).all()) or np.any(z < 0):
        raise ValueError('Need at least two complete nonnegative observations')
    sums = z.sum(0)
    p = np.divide(z, sums, out=np.zeros_like(z), where=sums > 0)
    terms = np.zeros_like(p)
    positive = p > 0
    terms[positive] = p[positive] * np.log(p[positive])
    e = -terms.sum(0) / np.log(len(z))
    d = np.maximum(0, 1 - e)
    d[(np.ptp(z, axis=0) <= 1e-12) | (sums <= 0)] = 0
    if d.sum() <= 1e-12:
        raise ValueError('All indicators constant; entropy weights undefined')
    return (d / d.sum(), e)

def kappa(cm):
    n = float(cm.sum())
    if n == 0:
        return float('nan')
    pe = np.sum(cm.sum(0).astype(float) * cm.sum(1)) / n ** 2
    return (np.trace(cm) / n - pe) / (1 - pe) if pe < 1 else float('nan')

def main():
    c = config()
    out = c['out'] / 'classification'
    out.mkdir(exist_ok=True)
    total = np.zeros((4, 4), dtype='int64')
    records = []
    for year in range(c['years'][0], c['years'][1] + 1):
        file = out / f'matrix_{year}.csv'
        if file.exists():
            cm = np.loadtxt(file, delimiter=',', dtype='int64')
        else:
            cm = np.zeros((4, 4), dtype='int64')
            with rasterio.open(Path(c['fine_root']) / str(year) / f'{year}_intensity_class.tif') as f, rasterio.open(Path(c['coarse_root']) / str(year) / f'{year}_intensity_class.tif') as co:
                with WarpedVRT(co, crs=f.crs, transform=f.transform, width=f.width, height=f.height, resampling=Resampling.nearest, nodata=np.nan, dtype='float32') as vrt:
                    for win in tiles_covering_valid(f, co):
                        a = f.read(1, window=win, masked=True)
                        b = vrt.read(1, window=win, masked=True)
                        v = ~np.ma.getmaskarray(a) & ~np.ma.getmaskarray(b) & np.isfinite(a.data) & np.isfinite(b.data) & (a.data >= 1) & (a.data <= 4) & (b.data >= 1) & (b.data <= 4)
                        x = np.rint(a.data[v]).astype(int)
                        y = np.rint(b.data[v]).astype(int)
                        cm += np.bincount((x - 1) * 4 + y - 1, minlength=16).reshape(4, 4)
            np.savetxt(file, cm, fmt='%d', delimiter=',')
        total += cm
        records.append({'year': year, 'N': int(cm.sum()), 'kappa': kappa(cm)})
    np.savetxt(out / 'matrix_all_years.csv', total, fmt='%d', delimiter=',')
    pd.DataFrame(records).to_csv(out / 'annual_summary.csv', index=False)
    (out / 'summary.json').write_text(json.dumps({'N_pixel_years': int(total.sum()), 'kappa': kappa(total), 'row_proportions': (total / total.sum(1, keepdims=True)).tolist()}, indent=2))

# =====================================================================
# Main analysis
# =====================================================================

def run_analysis():
    Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    TEMP_DIR = Path(OUTPUT) / 'temp'
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(TEMP_DIR)
    os.environ['MPLCONFIGDIR'] = str(Path(OUTPUT) / 'mpl-cache')
    main()

# =====================================================================
# Entry point
# =====================================================================

if __name__ == "__main__":
    run_analysis()
