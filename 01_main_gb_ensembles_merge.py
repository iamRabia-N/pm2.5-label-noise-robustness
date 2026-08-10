import pandas as pd
import numpy as np
import os
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = '/kaggle/working/'

paths = []
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f.startswith('01_main_gb_ensembles_part') and f.endswith('.csv'):
            paths.append(os.path.join(dirname, f))
paths = sorted(paths)
assert len(paths) == 4, f"Expected 4 part files, found {len(paths)} — attach all four part outputs."

df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
assert len(df) == 2340, f"Expected 2340 rows (4 x 585), got {len(df)}"
assert df['station'].nunique() == 12, f"Expected 12 stations, got {df['station'].nunique()}"
assert df['model'].nunique() == 5
assert sorted(df['noise_level'].unique()) == [0.0, 0.05, 0.10, 0.20, 0.30]
df.to_csv(os.path.join(OUTPUT_DIR, '01_main_gb_ensembles_all_results.csv'), index=False)

MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]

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

t1 = (df[df['noise_level']==0].groupby('model')[['RMSE','MAE','R2','MAPE','train_time']]
      .mean().loc[MODELS].round(4))
t1.to_csv(os.path.join(OUTPUT_DIR, '01_table1_overall_performance.csv'))

for metric in ['R2', 'RMSE']:
    tab = (df.groupby(['noise_level','model'])[metric].mean()
             .unstack('model')[MODELS].round(4))
    tab.to_csv(os.path.join(OUTPUT_DIR, f'01_table2_{metric}_by_noise.csv'))

nsi_rows = []
for m in MODELS:
    r0  = df[(df['model']==m) & (df['noise_level']==0)]['R2'].mean()
    r30 = df[(df['model']==m) & (df['noise_level']==0.30)]['R2'].mean()
    rm0  = df[(df['model']==m) & (df['noise_level']==0)]['RMSE'].mean()
    rm30 = df[(df['model']==m) & (df['noise_level']==0.30)]['RMSE'].mean()
    nsi_rows.append({'model': m, 'R2_clean': round(r0,4), 'R2_30pct': round(r30,4),
        'NSI_pct': round((r0-r30)/r0*100, 4),
        'RMSE_clean': round(rm0,3), 'RMSE_30pct': round(rm30,3),
        'rel_RMSE_increase_pct': round((rm30-rm0)/rm0*100, 2)})
df_nsi = pd.DataFrame(nsi_rows).sort_values('NSI_pct')
df_nsi.to_csv(os.path.join(OUTPUT_DIR, '01_table_nsi.csv'), index=False)

for nl in [0.0, 0.30]:
    piv = station_means(df[df['noise_level']==nl]).round(3)
    piv['best_model'] = piv[MODELS].idxmin(axis=1)
    piv.to_csv(os.path.join(OUTPUT_DIR, f'01_table3_per_station_noise{int(nl*100)}.csv'))

effect_rows = []
for nl in NOISE_LEVELS:
    piv = station_means(df[df['noise_level']==nl]).dropna()
    fr_stat, fr_p = friedmanchisquare(*[piv[m].values for m in MODELS])
    pvals, pairs = [], []
    for m1, m2 in combinations(piv.columns, 2):
        x, y = piv[m1].values, piv[m2].values
        try: stat, p = wilcoxon(x, y)
        except ValueError: stat, p = np.nan, 1.0
        cd = cliffs_delta(x, y)
        pvals.append(p)
        pairs.append({'noise_level':nl, 'model_1':m1, 'model_2':m2,
            'n_stations':len(x), 'mean_RMSE_1':x.mean(), 'mean_RMSE_2':y.mean(),
            'p_raw':p, 'cliffs_delta':cd, 'cliffs_magnitude':cliffs_magnitude(cd),
            'rank_biserial':rank_biserial(x, y),
            'friedman_chi2':fr_stat, 'friedman_p':fr_p})
    reject, p_corr, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(pairs):
        r['p_holm'] = p_corr[k]; r['significant_holm'] = bool(reject[k])
        effect_rows.append(r)

df_eff = pd.DataFrame(effect_rows).round(6)
df_eff.to_csv(os.path.join(OUTPUT_DIR, '01_effect_sizes.csv'), index=False)

kw_rows = []
for nl in NOISE_LEVELS:
    W = kendalls_w(station_means(df[df['noise_level']==nl]).dropna())
    kw_rows.append({'noise_level':nl, 'kendalls_W':round(W,4)})
pd.DataFrame(kw_rows).to_csv(os.path.join(OUTPUT_DIR, '01_kendalls_w.csv'), index=False)
