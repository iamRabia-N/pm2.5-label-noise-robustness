import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import warnings
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

OUTPUT_DIR = '/kaggle/working/'
MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
NOISE_LEVELS = [0.0, 0.10, 0.30]

paths = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f == '10_external_seoul_all.csv':
            paths['seoul'] = os.path.join(dirname, f)
        if f == '10_external_beijing_control_all.csv':
            paths['beijing_reduced'] = os.path.join(dirname, f)
assert set(paths) == {'seoul', 'beijing_reduced'}, \
    f"Missing master CSV(s): found {list(paths)} - attach both J-ext outputs."

DATA = {}
for name, p in paths.items():
    d = pd.read_csv(p)
    assert len(d) == 1260, f"{name}: expected 1260 rows, got {len(d)}"
    assert d['station'].nunique() == 12, f"{name}: expected 12 stations"
    assert d['model'].nunique() == 5, f"{name}: expected 5 models"
    assert sorted(d['noise_level'].unique()) == NOISE_LEVELS, \
        f"{name}: unexpected noise levels {sorted(d['noise_level'].unique())}"
    DATA[name] = d

def station_means(d, metric='RMSE'):
    return d.groupby(['model', 'station'])[metric].mean().unstack('model')[MODELS]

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

for name, d in DATA.items():
    for metric in ['R2', 'RMSE']:
        tab = (d.groupby(['noise_level', 'model'])[metric]
                .mean().unstack('model')[MODELS].round(4))
        tab.to_csv(os.path.join(OUTPUT_DIR, f'10_{name}_{metric.lower()}_table.csv'))

nsi_rows = []
for name, d in DATA.items():
    for m in MODELS:
        r0  = d[(d['model'] == m) & (d['noise_level'] == 0)]['R2'].mean()
        r30 = d[(d['model'] == m) & (d['noise_level'] == 0.30)]['R2'].mean()
        nsi = (r0 - r30) / r0 * 100
        nsi_rows.append({'dataset': name, 'model': m,
                         'R2_clean': round(r0, 4), 'R2_30pct': round(r30, 4),
                         'NSI_pct': round(nsi, 4)})
df_nsi = pd.DataFrame(nsi_rows)
df_nsi.to_csv(os.path.join(OUTPUT_DIR, '10_nsi_by_dataset.csv'), index=False)

eff_rows = []
for name, d in DATA.items():
    for nl in NOISE_LEVELS:
        piv = station_means(d[d['noise_level'] == nl]).dropna()
        pvals, pairs = [], []
        for m1, m2 in combinations(piv.columns, 2):
            x, y = piv[m1].values, piv[m2].values
            try: stat, p = wilcoxon(x, y)
            except ValueError: stat, p = np.nan, 1.0
            cd = cliffs_delta(x, y)
            pvals.append(p)
            pairs.append({'dataset': name, 'noise_level': nl,
                'model_1': m1, 'model_2': m2, 'n_stations': len(x),
                'mean_RMSE_1': round(x.mean(), 4), 'mean_RMSE_2': round(y.mean(), 4),
                'p_raw': p, 'cliffs_delta': round(cd, 4),
                'cliffs_magnitude': cliffs_magnitude(cd),
                'rank_biserial': round(rank_biserial(x, y), 4)})
        reject, p_corr, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for k, r in enumerate(pairs):
            r['p_holm'] = round(p_corr[k], 6)
            r['significant_holm'] = bool(reject[k])
            eff_rows.append(r)
df_eff = pd.DataFrame(eff_rows)
df_eff.to_csv(os.path.join(OUTPUT_DIR, '10_effect_sizes.csv'), index=False)

kw_rows = []
for name, d in DATA.items():
    for nl in NOISE_LEVELS:
        piv = station_means(d[d['noise_level'] == nl]).dropna()
        W = kendalls_w(piv)
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
        kw_rows.append({'dataset': name, 'noise_level': nl,
                        'kendalls_W': round(W, 4),
                        'friedman_chi2': round(stat, 2), 'friedman_p': p})
pd.DataFrame(kw_rows).to_csv(os.path.join(OUTPUT_DIR, '10_kendalls_w.csv'),
                             index=False)

win_rows = []
for name, d in DATA.items():
    for nl in NOISE_LEVELS:
        piv = station_means(d[d['noise_level'] == nl])
        wins = int((piv['Stacking'] < piv['Voting']).sum())
        win_rows.append({'dataset': name, 'noise_level': nl, 'stacking_wins': wins})
pd.DataFrame(win_rows).to_csv(os.path.join(OUTPUT_DIR, '10_stacking_wins.csv'),
                              index=False)
