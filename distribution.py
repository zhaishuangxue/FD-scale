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
from scipy.stats import ks_2samp
import pandas as pd

# =====================================================================
# Paths and Parameters
# =====================================================================

FINE_ROOT = 'E:/flash drought/1km'
COARSE_ROOT = 'E:/flash drought/cropland_FD_25'
OUTPUT = 'E:\\study\\PHD\\results'
HOTSPOT_CACHE = 'E:/study/PHD/WRR_OriginalColors15_20261124_182038/inputs'
ESA_SOURCE = 'E:/study/PHD'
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

def main():
    c = config()
    out = c['out'] / 'distributions'
    out.mkdir(exist_ok=True)
    records = []
    for key in c['variables']:
        j = KEYS.index(key)
        samples = []
        for year in range(c['years'][0], c['years'][1] + 1):
            dest = out / f'{key}_{year}.npz'
            if not dest.exists():
                rng = np.random.default_rng(np.random.SeedSequence([c['seed'], year, j]))
                sx = np.array([], dtype='float32')
                sy = sx.copy()
                score = np.array([], dtype=float)
                n = 0
                cap = c['sample_per_year']
                with rasterio.open(Path(c['fine_root']) / str(year) / f'{year}_{key}.tif') as f, rasterio.open(Path(c['coarse_root']) / str(year) / f'{year}_{key}.tif') as co:
                    method = Resampling.nearest if key == 'intensity_class' else Resampling.bilinear
                    with WarpedVRT(co, crs=f.crs, transform=f.transform, width=f.width, height=f.height, resampling=method, nodata=np.nan, dtype='float32') as vrt:
                        for w in tiles_covering_valid(f, co, 0 if key == 'intensity_class' else 1):
                            a = f.read(1, window=w, masked=True)
                            fine_valid = ~np.ma.getmaskarray(a) & np.isfinite(a.data)
                            if not fine_valid.any():
                                continue
                            b = vrt.read(1, window=w, masked=True)
                            valid = fine_valid & ~np.ma.getmaskarray(b) & np.isfinite(b.data)
                            if key == 'intensity_class':
                                valid &= (a.data >= 1) & (a.data <= 4) & (b.data >= 1) & (b.data <= 4)
                            if not valid.any():
                                continue
                            x = a.data[valid]
                            y = b.data[valid]
                            n += len(x)
                            sx = np.r_[sx, x]
                            sy = np.r_[sy, y]
                            score = np.r_[score, rng.random(len(x))]
                            if len(score) > cap:
                                ix = np.argpartition(score, -cap)[-cap:]
                                sx = sx[ix]
                                sy = sy[ix]
                                score = score[ix]
                np.savez_compressed(dest, x=sx, y=sy, N_valid=n, year=year)
            a = np.load(dest)
            samples.append((a['x'], a['y']))
            records.append({'variable': key, 'year': year, 'valid_pairs': int(a['N_valid']), 'sample_pairs': len(a['x'])})
            print(key, year, int(a['N_valid']), len(a['x']), flush=True)
        x = np.concatenate([p[0] for p in samples])
        y = np.concatenate([p[1] for p in samples])
        ks = ks_2samp(x, y, method='asymp')
        np.savez_compressed(out / f'pooled_{key}.npz', x=x, y=y, KS=ks.statistic, pvalue=ks.pvalue)
    pd.DataFrame(records).to_csv(out / ('yearly_sample_manifest_' + '_'.join(c['variables']) + '.csv'), index=False)
    (out / 'design.json').write_text(json.dumps({'years': c['years'], 'year_balanced': True, 'pairs_per_year': c['sample_per_year'], 'histogram_and_KS': 'same concatenated year-balanced paired sample', 'KDE': 'visual smoothing only', 'pvalue_caution': 'spatial dependence and repeated locations are not accounted for'}, indent=2))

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
