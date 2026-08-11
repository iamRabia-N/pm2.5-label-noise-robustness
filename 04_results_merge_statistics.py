import pandas as pd
import numpy as np
import os
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = '/kaggle/working/'
GB_MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
DL_MODELS = ['MLP', '1D-CNN', 'BiLSTM', 'Transformer', 'CNN-BiLSTM']
MODERN_MODELS = ['PatchTST', 'DLinear']
TABULAR_MODELS = ['MLP-Tabular', 'BiLSTM-Tabular', 'CNN1D-Tabular',
                  'Transformer-Tabular']
ALL_MODELS = GB_MODELS + DL_MODELS + MODERN_MODELS + TABULAR_MODELS
FIVE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
COMMON_LEVELS = [0.0, 0.10, 0.30]
FAMILY = {**{m: 'GB' for m in GB_MODELS}, **{m: 'DL-seq' for m in DL_MODELS},
          **{m: 'Modern' for m in MODERN_MODELS},
          **{m: 'DL-tab' for m in TABULAR_MODELS}}

found = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f.endswith('.csv'):
            found[f] = os.path.join(dirname, f)

assert '01_main_gb_ensembles_all_results.csv' in found, \
    "MISSING: attach the GB merge output (01_main_gb_ensembles_all_results.csv)"
o_parts = [v for k, v in sorted(found.items())
           if k.startswith('02_main_dl_part') and k.endswith('.csv')]
assert len(o_parts) == 4, \
    f"MISSING: expected 4 DL part CSVs, found {len(o_parts)} - attach all 4 DL notebooks"
assert '03_modern_dl_all_results.csv' in found, \
    "MISSING: attach the modern DL merge output (03_modern_dl_all_results.csv)"
assert '15_dl_feature_representation.csv' in found, \
    "MISSING: attach the tabular DL output (15_dl_feature_representation.csv)"

df_gb = pd.read_csv(found['01_main_gb_ensembles_all_results.csv'])
df_dl = pd.concat([pd.read_csv(p) for p in o_parts], ignore_index=True)
df_h  = pd.read_csv(found['03_modern_dl_all_results.csv'])
df_q  = pd.read_csv(found['15_dl_feature_representation.csv'])

for name, d, models, n_rows, levels in [
        ('GB',      df_gb, GB_MODELS,      2340, FIVE_LEVELS),
        ('DL-seq',  df_dl, DL_MODELS,      2340, FIVE_LEVELS),
        ('Modern',  df_h,  MODERN_MODELS,   936, FIVE_LEVELS),
        ('DL-tab',  df_q,  TABULAR_MODELS, 1008, COMMON_LEVELS)]:
    assert len(d) == n_rows, f"{name}: expected {n_rows} rows, got {len(d)}"
    assert d['station'].nunique() == 12, f"{name}: expected 12 stations"
    assert set(d['model'].unique()) == set(models), \
        f"{name}: model mismatch: {sorted(d['model'].unique())}"
    assert sorted(d['noise_level'].unique()) == levels, f"{name}: grid mismatch"

common = ['model','station','noise_level','noise_seed','fold',
          'RMSE','MAE','R2','MAPE']
df = pd.concat([d[[c for c in common if c in d.columns]]
                for d in [df_gb, df_dl, df_h, df_q]], ignore_index=True)
dup = df.duplicated(subset=['model','station','noise_level',
                            'noise_seed','fold']).sum()
assert dup == 0, f"MERGE ERROR: {dup} duplicate cells!"
assert len(df) == 6624, f"Master: expected 6624 rows, got {len(df)}"
assert df['model'].nunique() == 16
df['family'] = df['model'].map(FAMILY)
df.to_csv(os.path.join(OUTPUT_DIR, '04_master_all_results.csv'),
          index=False)

def station_means(d, models, metric='RMSE'):
    piv = d.groupby(['model','station'])[metric].mean().unstack('model')
    return piv[[m for m in models if m in piv.columns]]

def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > y).sum() for xi in x); lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))

def cliffs_magnitude(d):
    d = abs(d)
    return ('negligible' if d < 0.147 else 'small' if d < 0.33
            else 'medium' if d < 0.474 else 'large')

def rank_biserial(x, y):
    diff = np.asarray(x) - np.asarray(y); diff = diff[diff != 0]
    if len(diff) == 0: return 0.0
    ranks = pd.Series(np.abs(diff)).rank().values
    wp = ranks[diff > 0].sum(); wn = ranks[diff < 0].sum()
    return (wp - wn) / (wp + wn)

def kendalls_w(piv):
    ranks = piv.rank(axis=1); m, k = ranks.shape
    S = ((ranks.sum(axis=0) - ranks.sum(axis=0).mean()) ** 2).sum()
    return 12 * S / (m**2 * (k**3 - k))

for metric in ['R2', 'RMSE', 'MAE']:
    tab = (df.groupby(['noise_level','model'])[metric].mean()
             .unstack('model')[ALL_MODELS].round(4))
    tab.to_csv(os.path.join(OUTPUT_DIR, f'04_{metric.lower()}_table.csv'))

nsi_rows = []
for m in ALL_MODELS:
    r0  = df[(df['model']==m)&(df['noise_level']==0)]['R2'].mean()
    r30 = df[(df['model']==m)&(df['noise_level']==0.30)]['R2'].mean()
    rm0  = df[(df['model']==m)&(df['noise_level']==0)]['RMSE'].mean()
    rm30 = df[(df['model']==m)&(df['noise_level']==0.30)]['RMSE'].mean()
    nsi_rows.append({'model': m, 'family': FAMILY[m],
        'R2_clean': round(r0,4), 'R2_30pct': round(r30,4),
        'NSI_pct': round((r0-r30)/r0*100, 4),
        'abs_R2_drop': round(r0-r30, 4),
        'abs_RMSE_increase': round(rm30-rm0, 4),
        'rel_RMSE_increase_pct': round((rm30-rm0)/rm0*100, 2)})
df_nsi = pd.DataFrame(nsi_rows).sort_values('NSI_pct')
df_nsi.to_csv(os.path.join(OUTPUT_DIR, '04_nsi_all16.csv'), index=False)

per_st = []
for m in ALL_MODELS:
    for st in df['station'].unique():
        r0 = df[(df['model']==m)&(df['station']==st)&(df['noise_level']==0)]['R2'].mean()
        r3 = df[(df['model']==m)&(df['station']==st)&(df['noise_level']==0.30)]['R2'].mean()
        per_st.append({'model': m, 'station': st,
                       'NSI_pct': round((r0-r3)/r0*100, 4)})
pd.DataFrame(per_st).to_csv(
    os.path.join(OUTPUT_DIR, '04_per_station_nsi.csv'), index=False)

spread = (df[df['noise_level']==0.30].groupby(['model','noise_seed'])['R2']
          .mean().groupby('model').std().round(5))
spread.to_csv(os.path.join(OUTPUT_DIR, '04_seed_spread_pooled.csv'))

SCOPES = [('GB_5models',   GB_MODELS,                           FIVE_LEVELS),
          ('All_12models', GB_MODELS+DL_MODELS+MODERN_MODELS,   FIVE_LEVELS),
          ('All_16models', ALL_MODELS,                          COMMON_LEVELS)]
eff_rows, kw_rows, fried_rows = [], [], []
for scope, models, levels in SCOPES:
    for nl in levels:
        piv = station_means(df[df['noise_level']==nl], models).dropna()
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
        fried_rows.append({'scope':scope,'noise_level':nl,
                           'chi2':round(stat,2),'p_value':p})
        kw_rows.append({'scope':scope,'noise_level':nl,
                        'kendalls_W':round(kendalls_w(piv),4)})
        pvals, pairs = [], []
        for m1, m2 in combinations(piv.columns, 2):
            x, y = piv[m1].values, piv[m2].values
            try: _, pw = wilcoxon(x, y)
            except ValueError: pw = 1.0
            cd = cliffs_delta(x, y)
            pvals.append(pw)
            pairs.append({'scope':scope,'noise_level':nl,'model_1':m1,
                'model_2':m2,'mean_RMSE_1':round(x.mean(),4),
                'mean_RMSE_2':round(y.mean(),4),'p_raw':pw,
                'cliffs_delta':round(cd,4),
                'cliffs_magnitude':cliffs_magnitude(cd),
                'rank_biserial':round(rank_biserial(x,y),4)})
        rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for k, r in enumerate(pairs):
            r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k])
            eff_rows.append(r)
pd.DataFrame(eff_rows).to_csv(
    os.path.join(OUTPUT_DIR, '04_effect_sizes.csv'), index=False)
pd.DataFrame(fried_rows).to_csv(
    os.path.join(OUTPUT_DIR, '04_friedman.csv'), index=False)
pd.DataFrame(kw_rows).to_csv(
    os.path.join(OUTPUT_DIR, '04_kendalls_w.csv'), index=False)

win_rows = []
for nl in FIVE_LEVELS:
    piv = station_means(df[df['noise_level']==nl], GB_MODELS)
    win_rows.append({'noise_level': nl,
                     'stacking_wins': int((piv['Stacking'] < piv['Voting']).sum()),
                     'n_stations': len(piv)})
pd.DataFrame(win_rows).to_csv(
    os.path.join(OUTPUT_DIR, '04_stacking_voting_wins.csv'), index=False)

q_nemenyi = {16: 3.426}
nem_rows = []
for nl in [0.0, 0.30]:
    piv = station_means(df[df['noise_level']==nl], ALL_MODELS).dropna()
    k, n = piv.shape[1], len(piv)
    cd = q_nemenyi[k] * np.sqrt(k*(k+1)/(6*n))
    ranks = piv.rank(axis=1).mean().sort_values().round(2)
    for m, r in ranks.items():
        nem_rows.append({'noise_level': nl, 'model': m, 'mean_rank': r,
                         'critical_difference': round(cd, 3)})
pd.DataFrame(nem_rows).to_csv(
    os.path.join(OUTPUT_DIR, '04_nemenyi_ranks.csv'), index=False)

prop = []
for scope, sub in [('all_16', df_nsi),
                   ('all_12', df_nsi[df_nsi['family'].isin(['GB','DL-seq','Modern'])]),
                   ('all_10', df_nsi[df_nsi['family'].isin(['GB','DL-seq'])]),
                   ('GB_only', df_nsi[df_nsi['family']=='GB'])]:
    for col in ['abs_R2_drop','abs_RMSE_increase','rel_RMSE_increase_pct']:
        rho, p = spearmanr(sub['NSI_pct'], sub[col])
        prop.append({'scope':scope,'measure':col,
                     'spearman_rho':round(rho,4),'p_value':round(p,4)})
pd.DataFrame(prop).to_csv(
    os.path.join(OUTPUT_DIR, '04_nsi_properties.csv'), index=False)
