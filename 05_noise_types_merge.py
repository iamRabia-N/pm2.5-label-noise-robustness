import pandas as pd
import numpy as np
import os
from itertools import combinations
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = '/kaggle/working/'
MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
ALL_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi',
                'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']
HD_NAMES = ['05_noise_types_part1.csv', '05_noise_types_part2.csv',
            '05_noise_types_part3.csv', '05_noise_types_part4.csv']
EXT_NAMES = ['05_noise_types_part5.csv', '05_noise_types_part6.csv',
             '05_noise_types_part7.csv', '05_noise_types_part8.csv']
GAUSS_NAME = '01_main_gb_ensembles_all_results.csv'

found = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f.endswith('.csv'):
            found[f] = os.path.join(dirname, f)
hd_paths = [found[n] for n in HD_NAMES if n in found]
ext_paths = [found[n] for n in EXT_NAMES if n in found]
gauss_path = found.get(GAUSS_NAME)
assert len(hd_paths) == 4, f"Expected 4 hetero/drift files, found {len(hd_paths)}"
assert len(ext_paths) == 4, f"Expected 4 ext files, found {len(ext_paths)}"

df_hd = pd.concat([pd.read_csv(p) for p in hd_paths], ignore_index=True)
df_ext = pd.concat([pd.read_csv(p) for p in ext_paths], ignore_index=True)
assert len(df_hd) == 2160, f"Hetero/drift: expected 2160 rows, got {len(df_hd)}"
assert len(df_ext) == 2520, f"Ext: expected 2520 rows, got {len(df_ext)}"
frames = [df_hd, df_ext]
if gauss_path:
    g = pd.read_csv(gauss_path)
    g = g[g['noise_level'].isin([0.10, 0.30])].copy()
    g['noise_type'] = 'gaussian'
    frames.append(g)
df = pd.concat(frames, ignore_index=True)
assert set(df['station'].unique()) == set(ALL_STATIONS)
assert set(df['model'].unique()) == set(MODELS)
NOISE_TYPES = [t for t in ['gaussian','heteroscedastic','seasonal','missing_bursts',
                           'drift','calibration_bias'] if t in df['noise_type'].unique()]
NOISE_LEVELS = [0.10, 0.30]
df.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_all_results.csv'), index=False)

def station_means(d, metric='RMSE'):
    return d.groupby(['model','station'])[metric].mean().unstack('model')[MODELS]

def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))

def cliffs_magnitude(d):
    d = abs(d)
    if d < 0.147: return 'negligible'
    if d < 0.33:  return 'small'
    if d < 0.474: return 'medium'
    return 'large'

def rank_biserial(x, y):
    diff = np.asarray(x) - np.asarray(y)
    diff = diff[diff != 0]
    if len(diff) == 0: return 0.0
    ranks = pd.Series(np.abs(diff)).rank().values
    w_pos = ranks[diff > 0].sum(); w_neg = ranks[diff < 0].sum()
    return (w_pos - w_neg) / (w_pos + w_neg)

def kendalls_w(piv):
    ranks = piv.rank(axis=1)
    m, k = ranks.shape
    R = ranks.sum(axis=0)
    S = ((R - R.mean()) ** 2).sum()
    return 12 * S / (m**2 * (k**3 - k))

tab_r2 = (df.groupby(['noise_type','noise_level','model'])['R2']
          .mean().unstack('model')[MODELS].round(4))
tab_r2.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_r2_table.csv'))
tab_rmse = (df.groupby(['noise_type','noise_level','model'])['RMSE']
            .mean().unstack('model')[MODELS].round(3))
tab_rmse.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_rmse_table.csv'))

rows, kw_rows = [], []
for ntype in NOISE_TYPES:
    for nl in NOISE_LEVELS:
        d = df[(df['noise_type']==ntype) & (df['noise_level']==nl)]
        if len(d) == 0: continue
        piv = station_means(d).dropna()
        kw_rows.append({'noise_type':ntype, 'noise_level':nl,
                        'kendalls_W': round(kendalls_w(piv), 4)})
        pvals, pairs = [], []
        for m1, m2 in combinations(MODELS, 2):
            x, y = piv[m1].values, piv[m2].values
            try: stat, p = wilcoxon(x, y)
            except ValueError: stat, p = np.nan, 1.0
            cd = cliffs_delta(x, y)
            pvals.append(p)
            pairs.append({'noise_type':ntype,'noise_level':nl,
                'model_1':m1,'model_2':m2,
                'mean_RMSE_1':round(x.mean(),4),'mean_RMSE_2':round(y.mean(),4),
                'p_raw':p,'cliffs_delta':round(cd,4),
                'cliffs_magnitude':cliffs_magnitude(cd),
                'rank_biserial':round(rank_biserial(x,y),4)})
        reject, p_corr, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for k, r in enumerate(pairs):
            r['p_holm'] = p_corr[k]; r['significant_holm'] = bool(reject[k])
            rows.append(r)

df_eff = pd.DataFrame(rows)
df_eff.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_effect_sizes.csv'), index=False)
df_kw = pd.DataFrame(kw_rows)
df_kw.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_kendalls_w.csv'), index=False)

sv = df_eff[(df_eff['model_1']=='Stacking') & (df_eff['model_2']=='Voting')].copy()
win_counts = []
for _, r in sv.iterrows():
    d = df[(df['noise_type']==r['noise_type']) & (df['noise_level']==r['noise_level'])]
    piv = station_means(d)
    win_counts.append(int((piv['Stacking'] < piv['Voting']).sum()))
sv['stacking_wins'] = [f"{w}/12" for w in win_counts]
sv.to_csv(os.path.join(OUTPUT_DIR, '05_noise_types_stacking_vs_voting.csv'), index=False)
