import pandas as pd
import numpy as np
import os
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = '/kaggle/working/'
TREES = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
DL = ['BiLSTM', 'MLP-Tabular', 'DLinear']
MODELS = TREES + DL
ALL_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi',
                'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']
CONDS = [('heteroscedastic', 0.10), ('heteroscedastic', 0.30),
         ('drift', 0.10), ('drift', 0.30)]
GAUSS = [('gaussian', 0.10), ('gaussian', 0.30)]
DL_FILES = {'BiLSTM': '18_dl_noise_types_bilstm.csv',
            'MLP-Tabular': '18_dl_noise_types_mlp_tabular.csv',
            'DLinear': '18_dl_noise_types_dlinear.csv'}
MASTER_NAMES = ['04_master_all_results.csv']
TAX_NAMES = ['05_noise_types_all_results.csv']
COLS = ['model', 'noise_type', 'noise_level', 'noise_seed', 'station', 'fold',
        'RMSE', 'MAE', 'R2']

found = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        p = os.path.join(dirname, f)
        for m, name in DL_FILES.items():
            if f == name:
                found.setdefault(m, []).append(p)
        if f in MASTER_NAMES:
            found.setdefault('master', []).append(p)
        if f in TAX_NAMES:
            found.setdefault('taxonomy', []).append(p)
for k in DL + ['master', 'taxonomy']:
    assert k in found, f"Missing input: {k}"

dl_frames = []
for m in DL:
    assert len(found[m]) == 1, f"{m}: attach exactly one output file"
    d = pd.read_csv(found[m][0])
    d['noise_level'] = d['noise_level'].round(2)
    assert len(d) == 468, f"{m}: expected 468 rows, got {len(d)}"
    assert not d.duplicated(['station', 'noise_type', 'noise_level', 'noise_seed', 'fold']).any()
    assert set(d['station'].unique()) == set(ALL_STATIONS)
    assert set(d['model'].unique()) == {m}
    dl_frames.append(d[COLS])
dl = pd.concat(dl_frames, ignore_index=True)

master = pd.read_csv(sorted(found['master'])[0])
master['noise_level'] = master['noise_level'].round(2)
master = master[master['model'].isin(MODELS)
                & master['noise_level'].isin([0.0, 0.10, 0.30])].copy()
assert len(master) == 2016, f"Master: expected 2016 rows, got {len(master)}"
master['noise_type'] = np.where(master['noise_level'] == 0.0, 'clean', 'gaussian')
assert abs(master[(master['model'] == 'Stacking')
                  & (master['noise_level'] == 0.0)]['RMSE'].mean() - 17.2979) < 0.002

tax = pd.read_csv(sorted(found['taxonomy'])[0])
tax['noise_level'] = tax['noise_level'].round(2)
tax = tax[tax['model'].isin(TREES) & tax['noise_type'].isin(['heteroscedastic', 'drift'])
          & tax['noise_level'].isin([0.10, 0.30])].copy()
assert len(tax) == 2160, f"Taxonomy: expected 2160 rows, got {len(tax)}"
assert abs(tax[(tax['model'] == 'Stacking') & (tax['noise_type'] == 'drift')
               & (tax['noise_level'] == 0.30)]['RMSE'].mean() - 27.1601) < 0.002

aug_dl_clean = master[master['model'].isin(DL) & (master['noise_level'] == 0.0)]
master_use = master.drop(aug_dl_clean.index)
comb = pd.concat([dl, master_use[COLS], tax[COLS]], ignore_index=True)
comb.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_all_results.csv'), index=False)

def sel(d, model, ntype, nl):
    return d[(d['model'] == model) & (d['noise_type'] == ntype) & (d['noise_level'] == nl)]

def sm(model, ntype, nl, metric='RMSE'):
    v = sel(comb, model, ntype, nl).groupby('station')[metric].mean().reindex(ALL_STATIONS).values
    assert not np.isnan(v).any(), f"Missing stations: {model} {ntype} {nl}"
    return v

def rank_biserial(x, y):
    diff = np.asarray(x) - np.asarray(y); diff = diff[diff != 0]
    if len(diff) == 0: return 0.0
    ranks = pd.Series(np.abs(diff)).rank().values
    wp = ranks[diff > 0].sum(); wn = ranks[diff < 0].sum()
    return (wp - wn) / (wp + wn)

def safe_wilcoxon(x, y):
    try:
        return wilcoxon(x, y)[1]
    except ValueError:
        return 1.0

for metric in ['RMSE', 'R2']:
    tab = (comb.groupby(['noise_type', 'noise_level', 'model'])[metric].mean()
               .unstack('model')[MODELS].round(4))
    tab.to_csv(os.path.join(OUTPUT_DIR, f'18_dl_noise_types_{metric.lower()}_table.csv'))

rep = []
for m in DL:
    new = sel(dl, m, 'clean', 0.0); old = aug_dl_clean[aug_dl_clean['model'] == m]
    rep.append({'model': m, 'RMSE_clean_new': round(new['RMSE'].mean(), 4),
                'RMSE_clean_august': round(old['RMSE'].mean(), 4),
                'R2_clean_new': round(new['R2'].mean(), 4),
                'R2_clean_august': round(old['R2'].mean(), 4)})
df_rep = pd.DataFrame(rep)
df_rep.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_clean_reproduction.csv'), index=False)

deg = []
for m in MODELS:
    for ntype, nl in CONDS + GAUSS:
        if m in DL and ntype == 'gaussian':
            cl = aug_dl_clean[aug_dl_clean['model'] == m]
        else:
            cl = sel(comb, m, 'clean', 0.0)
        d = sel(comb, m, ntype, nl)
        assert len(cl) > 0 and len(d) > 0, f"Empty cell: {m} {ntype} {nl}"
        rm0, rm1 = cl['RMSE'].mean(), d['RMSE'].mean()
        r0, r1 = cl['R2'].mean(), d['R2'].mean()
        deg.append({'model': m, 'noise_type': ntype, 'noise_level': nl,
                    'RMSE_clean': round(rm0, 4), 'RMSE_noisy': round(rm1, 4),
                    'RMSE_increase_abs': round(rm1 - rm0, 4),
                    'RMSE_increase_pct': round((rm1 - rm0) / rm0 * 100, 2),
                    'R2_clean': round(r0, 4), 'R2_noisy': round(r1, 4),
                    'R2_drop': round(r0 - r1, 4)})
df_deg = pd.DataFrame(deg)
df_deg.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_degradation.csv'), index=False)

nc_rows = []
for m in DL:
    cl = sm(m, 'clean', 0.0)
    pvals, rows = [], []
    for ntype, nl in CONDS:
        x = sm(m, ntype, nl)
        pw = safe_wilcoxon(x, cl)
        pvals.append(pw)
        rows.append({'model': m, 'noise_type': ntype, 'noise_level': nl,
                     'RMSE_noisy': round(x.mean(), 4), 'RMSE_clean': round(cl.mean(), 4),
                     'delta': round((x - cl).mean(), 4),
                     'rank_biserial': round(rank_biserial(x, cl), 4), 'p_raw': pw,
                     'stations_higher': f"{int((x > cl).sum())}/12"})
    rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(rows):
        r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k]); nc_rows.append(r)
df_nc = pd.DataFrame(nc_rows)
df_nc.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_noisy_vs_clean.csv'), index=False)

vt_rows = []
for ntype, nl in [('clean', 0.0)] + CONDS:
    pvals, rows = [], []
    for m in DL:
        x = sm(m, ntype, nl)
        for t in TREES:
            y = sm(t, ntype, nl)
            pw = safe_wilcoxon(x, y)
            pvals.append(pw)
            rows.append({'noise_type': ntype, 'noise_level': nl, 'dl_model': m,
                         'tree_model': t, 'RMSE_dl': round(x.mean(), 4),
                         'RMSE_tree': round(y.mean(), 4), 'delta': round((x - y).mean(), 4),
                         'rank_biserial': round(rank_biserial(x, y), 4), 'p_raw': pw,
                         'dl_lower_stations': f"{int((x < y).sum())}/12"})
    rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(rows):
        r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k]); vt_rows.append(r)
df_vt = pd.DataFrame(vt_rows)
df_vt.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_dl_vs_trees.csv'), index=False)

spread = (dl[dl['noise_level'] == 0.30].groupby(['model', 'noise_type', 'noise_seed'])['R2']
          .mean().groupby(['model', 'noise_type']).std().round(5))
spread.to_csv(os.path.join(OUTPUT_DIR, '18_dl_noise_types_seed_spread.csv'))
ts = (tax[tax['noise_level'] == 0.30].groupby(['model', 'noise_type', 'noise_seed'])['R2']
      .mean().groupby(['model', 'noise_type']).std().round(5))
ts.to_csv(os.path.join(OUTPUT_DIR, '18_tree_noise_types_seed_spread.csv'))
ps = (tax[(tax['noise_type'] == 'drift') & (tax['noise_level'] == 0.30)]
      .groupby(['noise_seed', 'model'])['RMSE'].mean().unstack('model')[TREES].round(3))
ps.to_csv(os.path.join(OUTPUT_DIR, '18_tree_drift_rmse_by_seed.csv'))
