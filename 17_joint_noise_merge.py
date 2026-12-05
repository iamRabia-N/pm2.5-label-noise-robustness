import pandas as pd
import numpy as np
import os
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = '/kaggle/working/'
MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']
ALL_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi',
                'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']
LEVELS = [0.10, 0.30]
KEYS = ['station', 'model', 'noise_level', 'noise_seed', 'fold']
PART_NAMES = ['17_joint_noise_part1.csv', '17_joint_noise_part2.csv']
REF_NAMES = ['04_master_all_results.csv']

part_paths, ref_paths = [], []
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        p = os.path.join(dirname, f)
        if f in PART_NAMES:
            part_paths.append(p)
        elif f in REF_NAMES:
            ref_paths.append(p)
part_paths, ref_paths = sorted(part_paths), sorted(ref_paths)
assert sorted(os.path.basename(p) for p in part_paths) == PART_NAMES, \
    "Attach the outputs of both joint-noise parts (one file each)."
assert len(ref_paths) >= 1, "Attach the main Gaussian results (04_results_merge_statistics output)."

dj = pd.concat([pd.read_csv(p) for p in part_paths], ignore_index=True)
dj['noise_level'] = dj['noise_level'].round(2)
assert len(dj) == 1080, f"Joint: expected 1080 rows, got {len(dj)}"
assert not dj.duplicated(KEYS).any()
assert set(dj['station'].unique()) == set(ALL_STATIONS)
assert set(dj['model'].unique()) == set(MODELS)
assert sorted(dj['noise_level'].unique()) == LEVELS

ref = pd.read_csv(ref_paths[0])
ref['noise_level'] = ref['noise_level'].round(2)
ref = ref[ref['model'].isin(MODELS) & ref['noise_level'].isin([0.0] + LEVELS)].copy()
assert len(ref) == 1260, f"Reference: expected 1260 rows, got {len(ref)}"
assert not ref.duplicated(KEYS).any()
assert set(ref['station'].unique()) == set(ALL_STATIONS)

def mean_of(d, m, nl, metric='RMSE'):
    return d[(d['model'] == m) & (d['noise_level'] == nl)][metric].mean()

assert abs(mean_of(ref, 'Stacking', 0.0) - 17.2979) < 0.002
assert abs(mean_of(ref, 'Stacking', 0.30) - 17.9199) < 0.002
assert abs(mean_of(ref, 'Voting', 0.30) - 18.1527) < 0.002
cell = dj.merge(ref[KEYS + ['RMSE', 'R2']], on=KEYS, suffixes=('_joint', '_label'))
assert len(cell) == 1080, f"Cell pairing: expected 1080, got {len(cell)}"

def station_means(d, metric='RMSE'):
    return d.groupby(['model', 'station'])[metric].mean().unstack('model')[MODELS]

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

ref['channel'] = np.where(ref['noise_level'] == 0.0, 'clean', 'label_only')
dj['channel'] = 'joint'
cols = KEYS + ['RMSE', 'MAE', 'R2', 'MAPE', 'channel']
allr = pd.concat([ref[cols], dj[cols]], ignore_index=True)
allr.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_all_results.csv'), index=False)

for metric in ['RMSE', 'R2', 'MAE']:
    tab = (allr.groupby(['channel', 'noise_level', 'model'])[metric].mean()
               .unstack('model')[MODELS].round(4))
    tab.to_csv(os.path.join(OUTPUT_DIR, f'17_joint_noise_{metric.lower()}_table.csv'))

eff_rows, fk_rows, sv_rows = [], [], []
for channel, d, levels in [('label_only', ref, [0.0] + LEVELS), ('joint', dj, LEVELS)]:
    for nl in levels:
        ch = 'clean' if nl == 0.0 else channel
        piv = station_means(d[d['noise_level'] == nl]).dropna()
        assert len(piv) == 12
        stat, p = friedmanchisquare(*[piv[m].values for m in MODELS])
        fk_rows.append({'channel': ch, 'noise_level': nl, 'friedman_chi2': round(stat, 2),
                        'friedman_p': p, 'kendalls_W': round(kendalls_w(piv), 4)})
        pvals, pairs = [], []
        for m1, m2 in combinations(MODELS, 2):
            x, y = piv[m1].values, piv[m2].values
            pw = safe_wilcoxon(x, y)
            cd = cliffs_delta(x, y)
            pvals.append(pw)
            pairs.append({'channel': ch, 'noise_level': nl, 'model_1': m1, 'model_2': m2,
                          'mean_RMSE_1': round(x.mean(), 4), 'mean_RMSE_2': round(y.mean(), 4),
                          'p_raw': pw, 'cliffs_delta': round(cd, 4),
                          'cliffs_magnitude': cliffs_magnitude(cd),
                          'rank_biserial': round(rank_biserial(x, y), 4)})
        rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for k, r in enumerate(pairs):
            r['p_holm'] = pc[k]; r['significant_holm'] = bool(rej[k])
            eff_rows.append(r)
            if r['model_1'] == 'Stacking' and r['model_2'] == 'Voting':
                sv = dict(r)
                sv['delta'] = round(r['mean_RMSE_1'] - r['mean_RMSE_2'], 4)
                sv['stacking_wins'] = f"{int((piv['Stacking'] < piv['Voting']).sum())}/12"
                sv_rows.append(sv)

pd.DataFrame(eff_rows).to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_effect_sizes.csv'), index=False)
df_fk = pd.DataFrame(fk_rows)
df_fk.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_friedman_kendall.csv'), index=False)
df_sv = pd.DataFrame(sv_rows)
df_sv.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_stacking_vs_voting.csv'), index=False)

deg_rows = []
for m in MODELS:
    rm0, r20 = mean_of(ref, m, 0.0), mean_of(ref, m, 0.0, 'R2')
    row = {'model': m, 'RMSE_clean': round(rm0, 4), 'R2_clean': round(r20, 4)}
    for tag, d in [('label', ref), ('joint', dj)]:
        for nl in LEVELS:
            lv = int(round(nl * 100))
            rm, r2 = mean_of(d, m, nl), mean_of(d, m, nl, 'R2')
            row[f'RMSE_{tag}_{lv}'] = round(rm, 4)
            row[f'R2_{tag}_{lv}'] = round(r2, 4)
            row[f'RMSE_increase_pct_{tag}_{lv}'] = round((rm - rm0) / rm0 * 100, 2)
        row[f'NSI_pct_{tag}'] = round((r20 - mean_of(d, m, 0.30, 'R2')) / r20 * 100, 4)
    deg_rows.append(row)
df_deg = pd.DataFrame(deg_rows)
df_deg.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_degradation.csv'), index=False)

ch_rows, mg_rows = [], []
for nl in LEVELS:
    pj = station_means(dj[dj['noise_level'] == nl])
    pl = station_means(ref[ref['noise_level'] == nl]).loc[pj.index]
    pvals, rows = [], []
    for m in MODELS:
        x, y = pj[m].values, pl[m].values
        pw = safe_wilcoxon(x, y)
        pvals.append(pw)
        rows.append({'noise_level': nl, 'model': m, 'RMSE_joint': round(x.mean(), 4),
                     'RMSE_label_only': round(y.mean(), 4), 'delta': round((x - y).mean(), 4),
                     'delta_pct': round((x.mean() - y.mean()) / y.mean() * 100, 2),
                     'rank_biserial': round(rank_biserial(x, y), 4), 'p_raw': pw,
                     'stations_joint_higher': f"{int((x > y).sum())}/12"})
    rej, pc, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    for k, r in enumerate(rows):
        r['p_holm'] = pc[k]; ch_rows.append(r)
    mj = (pj['Stacking'] - pj['Voting']).values
    ml = (pl['Stacking'] - pl['Voting']).values
    mg_rows.append({'noise_level': nl, 'margin_joint': round(mj.mean(), 4),
                    'margin_label_only': round(ml.mean(), 4),
                    'margin_change': round((mj - ml).mean(), 4),
                    'rank_biserial': round(rank_biserial(mj, ml), 4),
                    'p_wilcoxon': safe_wilcoxon(mj, ml),
                    'stations_margin_smaller': f"{int((mj > ml).sum())}/12"})
df_ch = pd.DataFrame(ch_rows)
df_ch.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_channel_effect.csv'), index=False)
df_mg = pd.DataFrame(mg_rows)
df_mg.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_margin_change.csv'), index=False)

for nl in LEVELS:
    piv = station_means(dj[dj['noise_level'] == nl]).round(3)
    piv['best_model'] = piv[MODELS].idxmin(axis=1)
    piv.to_csv(os.path.join(OUTPUT_DIR, f'17_joint_noise_per_station_nl{int(round(nl*100))}.csv'))

spread = (dj[dj['noise_level'] == 0.30].groupby(['model', 'noise_seed'])['R2']
          .mean().groupby('model').std().round(5))
spread.to_csv(os.path.join(OUTPUT_DIR, '17_joint_noise_seed_spread.csv'))
