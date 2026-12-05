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
TREES = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
DL = ['MLP-Tabular', 'DLinear', 'BiLSTM']
ALL8 = TREES + DL
NOISE_LEVELS = [0.0, 0.10, 0.30]
KEYS = ['station', 'model', 'noise_level', 'noise_seed', 'fold']
NAMES = {'seoul_p1': '10_external_seoul_part1.csv',
         'seoul_p2': '10_external_seoul_part2.csv',
         'seoul_dl': '10_external_seoul_dl.csv',
         'beijing_reduced': '10_external_beijing_control_all.csv'}
BEIJING_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

paths = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        for k, name in NAMES.items():
            if f == name:
                paths.setdefault(k, []).append(os.path.join(dirname, f))
for k in NAMES:
    assert k in paths and len(paths[k]) == 1, f"Attach exactly one file named {NAMES[k]}"

def load(p):
    d = pd.read_csv(p)
    d['noise_level'] = d['noise_level'].round(2)
    return d

def mean_of(d, model, nl, metric='RMSE'):
    return d[(d['model'] == model) & (d['noise_level'] == nl)][metric].mean()

seoul = pd.concat([load(paths['seoul_p1'][0]), load(paths['seoul_p2'][0])], ignore_index=True)
sdl = load(paths['seoul_dl'][0])
bj = load(paths['beijing_reduced'][0])
for name, d, n, models in [('seoul trees', seoul, 1260, TREES),
                           ('seoul deep', sdl, 756, DL),
                           ('beijing control', bj, 1260, TREES)]:
    assert len(d) == n, f"{name}: expected {n} rows, got {len(d)}"
    assert not d.duplicated(KEYS).any(), f"{name}: duplicate cells"
    assert d['station'].nunique() == 12, f"{name}: expected 12 stations"
    assert set(d['model'].unique()) == set(models), f"{name}: unexpected models"
    assert sorted(d['noise_level'].unique()) == NOISE_LEVELS, f"{name}: unexpected levels"
assert set(sdl['station'].unique()) == set(seoul['station'].unique())
assert abs(mean_of(seoul, 'Stacking', 0.0) - 4.816) < 0.002
assert abs(mean_of(bj, 'Stacking', 0.0) - 16.8939) < 0.002
assert abs(mean_of(bj, 'Voting', 0.30) - 17.7972) < 0.002

def station_means(d, metric='RMSE'):
    return d.groupby(['model', 'station'])[metric].mean().unstack('model')[TREES]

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

def safe_wilcoxon(x, y):
    try:
        return wilcoxon(x, y)[1]
    except ValueError:
        return 1.0

DATA = {'seoul': seoul, 'beijing_reduced': bj}
eff_rows, fk_rows, sv_rows, nsi_rows = [], [], [], []
for name, d in DATA.items():
    for metric in ['RMSE', 'R2']:
        tab = (d.groupby(['noise_level', 'model'])[metric].mean()
                .unstack('model')[TREES].round(4))
        tab.to_csv(os.path.join(OUTPUT_DIR, f'10_{name}_{metric.lower()}_table.csv'))
    for mdl in TREES:
        r0, r30 = mean_of(d, mdl, 0.0, 'R2'), mean_of(d, mdl, 0.30, 'R2')
        rm0, rm30 = mean_of(d, mdl, 0.0), mean_of(d, mdl, 0.30)
        nsi_rows.append({'dataset': name, 'model': mdl, 'R2_clean': round(r0, 4),
                         'R2_30pct': round(r30, 4), 'NSI_pct': round((r0 - r30) / r0 * 100, 4),
                         'RMSE_clean': round(rm0, 4), 'RMSE_30pct': round(rm30, 4),
                         'RMSE_increase_pct': round((rm30 - rm0) / rm0 * 100, 2)})
    for nl in NOISE_LEVELS:
        piv = station_means(d[d['noise_level'] == nl]).dropna()
        assert len(piv) == 12
        stat, p = friedmanchisquare(*[piv[c].values for c in TREES])
        fk_rows.append({'dataset': name, 'noise_level': nl, 'kendalls_W': round(kendalls_w(piv), 4),
                        'friedman_chi2': round(stat, 2), 'friedman_p': p})
        pvals, pairs = [], []
        for m1, m2 in combinations(TREES, 2):
            x, y = piv[m1].values, piv[m2].values
            pw = safe_wilcoxon(x, y)
            cd = cliffs_delta(x, y)
            pvals.append(pw)
            pairs.append({'dataset': name, 'noise_level': nl, 'model_1': m1, 'model_2': m2,
                          'mean_RMSE_1': round(x.mean(), 4), 'mean_RMSE_2': round(y.mean(), 4),
                          'p_raw': pw, 'cliffs_delta': round(cd, 4),
                          'cliffs_magnitude': cliffs_magnitude(cd),
                          'rank_biserial': round(rank_biserial(x, y), 4)})
        rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for k, r in enumerate(pairs):
            r['p_holm'] = round(pc[k], 6); r['significant_holm'] = bool(rej[k])
            eff_rows.append(r)
            if r['model_1'] == 'Stacking' and r['model_2'] == 'Voting':
                sv = dict(r)
                sv['delta'] = round(r['mean_RMSE_1'] - r['mean_RMSE_2'], 4)
                sv['stacking_wins'] = f"{int((piv['Stacking'] < piv['Voting']).sum())}/12"
                sv_rows.append(sv)

df_eff = pd.DataFrame(eff_rows)
df_eff.to_csv(os.path.join(OUTPUT_DIR, '10_effect_sizes.csv'), index=False)
df_fk = pd.DataFrame(fk_rows)
df_fk.to_csv(os.path.join(OUTPUT_DIR, '10_kendalls_w.csv'), index=False)
df_nsi = pd.DataFrame(nsi_rows)
df_nsi.to_csv(os.path.join(OUTPUT_DIR, '10_nsi_by_dataset.csv'), index=False)
df_sv = pd.DataFrame(sv_rows)
df_sv.to_csv(os.path.join(OUTPUT_DIR, '10_stacking_vs_voting.csv'), index=False)

comb = pd.concat([seoul, sdl], ignore_index=True)
comb.to_csv(os.path.join(OUTPUT_DIR, '10_external_seoul_all.csv'), index=False)
ST = sorted(seoul['station'].unique())

def sm(model, nl, metric='RMSE'):
    v = (comb[(comb['model'] == model) & (comb['noise_level'] == nl)]
         .groupby('station')[metric].mean().reindex(ST).values)
    assert not np.isnan(v).any(), f"Missing stations: {model} {nl}"
    return v

for metric in ['RMSE', 'R2', 'MAE']:
    tab = (comb.groupby(['noise_level', 'model'])[metric].mean()
               .unstack('model')[ALL8].round(4))
    tab.to_csv(os.path.join(OUTPUT_DIR, f'10_seoul8_{metric.lower()}_table.csv'))

med = sdl.groupby(['noise_level', 'model'])['RMSE'].median().unstack('model')[DL].round(3)
med.to_csv(os.path.join(OUTPUT_DIR, '10_seoul_dl_median_rmse.csv'))

deg = []
for mdl in ALL8:
    r0, r30 = mean_of(comb, mdl, 0.0, 'R2'), mean_of(comb, mdl, 0.30, 'R2')
    rm0, rm10, rm30 = (mean_of(comb, mdl, nl) for nl in NOISE_LEVELS)
    deg.append({'model': mdl, 'RMSE_clean': round(rm0, 4), 'RMSE_10pct': round(rm10, 4),
                'RMSE_30pct': round(rm30, 4),
                'RMSE_increase_pct_30': round((rm30 - rm0) / rm0 * 100, 2),
                'R2_clean': round(r0, 4), 'R2_30pct': round(r30, 4),
                'NSI_pct': round((r0 - r30) / r0 * 100, 4)})
df_deg = pd.DataFrame(deg)
df_deg.to_csv(os.path.join(OUTPUT_DIR, '10_seoul8_degradation.csv'), index=False)

nc_rows = []
for mdl in DL:
    cl = sm(mdl, 0.0)
    pvals, rows = [], []
    for nl in [0.10, 0.30]:
        x = sm(mdl, nl)
        pw = safe_wilcoxon(x, cl)
        pvals.append(pw)
        rows.append({'model': mdl, 'noise_level': nl, 'RMSE_noisy': round(x.mean(), 4),
                     'RMSE_clean': round(cl.mean(), 4), 'delta': round((x - cl).mean(), 4),
                     'rank_biserial': round(rank_biserial(x, cl), 4), 'p_raw': pw,
                     'stations_higher': f"{int((x > cl).sum())}/12"})
    rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(rows):
        r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k]); nc_rows.append(r)
df_nc = pd.DataFrame(nc_rows)
df_nc.to_csv(os.path.join(OUTPUT_DIR, '10_seoul_dl_noisy_vs_clean.csv'), index=False)

vt_rows = []
for nl in NOISE_LEVELS:
    pvals, rows = [], []
    for mdl in DL:
        x = sm(mdl, nl)
        for t in TREES:
            y = sm(t, nl)
            pw = safe_wilcoxon(x, y)
            pvals.append(pw)
            rows.append({'noise_level': nl, 'dl_model': mdl, 'tree_model': t,
                         'RMSE_dl': round(x.mean(), 4), 'RMSE_tree': round(y.mean(), 4),
                         'delta': round((x - y).mean(), 4),
                         'rank_biserial': round(rank_biserial(x, y), 4), 'p_raw': pw,
                         'dl_lower_stations': f"{int((x < y).sum())}/12"})
    rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(rows):
        r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k]); vt_rows.append(r)
df_vt = pd.DataFrame(vt_rows)
df_vt.to_csv(os.path.join(OUTPUT_DIR, '10_seoul_dl_vs_trees.csv'), index=False)

spread = (comb[comb['noise_level'] == 0.30].groupby(['model', 'noise_seed'])['R2']
          .mean().groupby('model').std().reindex(ALL8).round(5))
spread.to_csv(os.path.join(OUTPUT_DIR, '10_seoul8_seed_spread.csv'))

for nl in [0.0, 0.30]:
    piv = (comb[comb['noise_level'] == nl].groupby(['station', 'model'])['RMSE'].mean()
           .unstack('model')[ALL8].round(3))
    piv['best_model'] = piv[ALL8].idxmin(axis=1)
    piv.to_csv(os.path.join(OUTPUT_DIR, f'10_seoul8_per_station_nl{int(round(nl*100))}.csv'))

if os.path.isdir(BEIJING_DIR):
    fr = [pd.read_csv(os.path.join(BEIJING_DIR, f))
          for f in sorted(os.listdir(BEIJING_DIR)) if f.endswith('.csv')]
    b = pd.concat(fr, ignore_index=True).dropna(subset=['PM2.5'])
    chk = pd.DataFrame({'zeros': (b[['NO2', 'O3']] == 0).sum(),
                        'below_0.001': (b[['NO2', 'O3']] < 0.001).sum(),
                        'min': b[['NO2', 'O3']].min()})
    chk.to_csv(os.path.join(OUTPUT_DIR, '10_beijing_gas_check.csv'))
