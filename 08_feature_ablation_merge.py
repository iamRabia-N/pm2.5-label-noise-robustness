import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import warnings
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')

OUTPUT_DIR = '/kaggle/working/'
MERGED_FILE = '08_feature_ablation_all.csv'
PART_FILES = ['08_feature_ablation_part1.csv', '08_feature_ablation_part2.csv']
CONFIGS = ['full_100_features', 'drop_lag', 'drop_rolling', 'drop_ema',
           'drop_diff', 'drop_ratios', 'drop_temporal', 'drop_interactions',
           'drop_all_temporal_derivatives']
NOISE_LEVELS = [0.0, 0.10, 0.30]

found = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f in PART_FILES and f not in found:
            found[f] = os.path.join(dirname, f)
missing = [f for f in PART_FILES if f not in found]
assert not missing, f"MISSING PART FILES: {missing} - attach them and rerun."

frames = []
for i, f in enumerate(PART_FILES, 1):
    d = pd.read_csv(found[f])
    d['part'] = i
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

required = {'config', 'station', 'model', 'noise_level', 'noise_seed',
            'fold', 'RMSE', 'R2'}
assert required.issubset(df.columns), f"Missing columns: {required - set(df.columns)}"
assert len(df) == 6804, f"Expected 6804 rows, got {len(df)}"
assert df['station'].nunique() == 12, \
    f"Expected 12 stations, got {df['station'].nunique()}"
assert set(df['config'].unique()) == set(CONFIGS), \
    f"Config mismatch: {set(df['config'].unique()) ^ set(CONFIGS)}"
assert df['model'].nunique() == 3, f"Expected 3 models, got {df['model'].nunique()}"
dup = df.duplicated(subset=['config','station','model','noise_level',
                            'noise_seed','fold']).sum()
assert dup == 0, f"MERGE ERROR: {dup} duplicate cells!"
cell_counts = df.groupby(['config','station']).size()
assert (cell_counts == 63).all(), \
    f"Incomplete cells:\n{cell_counts[cell_counts != 63]}"
df.to_csv(os.path.join(OUTPUT_DIR, MERGED_FILE), index=False)

tab_rmse = (df.groupby(['noise_level','config'])['RMSE']
            .mean().unstack('config')[CONFIGS].round(4))
tab_rmse.to_csv(os.path.join(OUTPUT_DIR, '08_all_rmse_by_config.csv'))

tab_delta = tab_rmse.sub(tab_rmse['full_100_features'], axis=0).round(4)
tab_delta.to_csv(os.path.join(OUTPUT_DIR, '08_all_delta_vs_full.csv'))

tab_r2 = (df.groupby(['noise_level','config'])['R2']
          .mean().unstack('config')[CONFIGS].round(4))
tab_r2.to_csv(os.path.join(OUTPUT_DIR, '08_all_r2_by_config.csv'))

deg_rows = []
for cfg in CONFIGS:
    r0 = df[(df['config']==cfg)&(df['noise_level']==0)]['RMSE'].mean()
    r3 = df[(df['config']==cfg)&(df['noise_level']==0.30)]['RMSE'].mean()
    deg_rows.append({'config':cfg,'RMSE_clean':round(r0,3),'RMSE_30pct':round(r3,3),
                     'increase_abs':round(r3-r0,3),
                     'increase_pct':round((r3-r0)/r0*100,2)})
pd.DataFrame(deg_rows).to_csv(os.path.join(OUTPUT_DIR, '08_all_degradation.csv'),
                              index=False)

def holm(pvals):
    """Holm step-down correction. Returns adjusted p-values (same order)."""
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min((n - rank) * pvals[idx], 1.0)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj

wil_rows = []
for nl in NOISE_LEVELS:
    d = df[df['noise_level']==nl]
    base = d[d['config']=='full_100_features'].set_index(
        ['station','model','noise_seed','fold'])['RMSE']
    level_rows = []
    for cfg in [c for c in CONFIGS if c != 'full_100_features']:
        comp = d[d['config']==cfg].set_index(
            ['station','model','noise_seed','fold'])['RMSE']
        joined = pd.concat([base.rename('base'), comp.rename('cfg')],
                           axis=1).dropna()
        diffs = joined['cfg'] - joined['base']
        if np.allclose(diffs, 0):
            p = 1.0
        else:
            _, p = wilcoxon(joined['cfg'], joined['base'])
        level_rows.append({'noise_level':nl,'config':cfg,'n_pairs':len(joined),
                           'mean_delta':round(diffs.mean(),4),'p_raw':p})
    pr = holm(np.array([r['p_raw'] for r in level_rows]))
    for r, padj in zip(level_rows, pr):
        r['p_holm'] = padj
        r['significant_05'] = bool(padj < 0.05)
        r['direction'] = ('worse than full' if r['mean_delta'] > 0
                          else 'better than full')
        wil_rows.append(r)
wil = pd.DataFrame(wil_rows)
wil.to_csv(os.path.join(OUTPUT_DIR, '08_all_wilcoxon_vs_full.csv'), index=False)

slope_rows = []
def station_deg(cfg):
    r0 = df[(df['config']==cfg)&(df['noise_level']==0)].groupby('station')['RMSE'].mean()
    r3 = df[(df['config']==cfg)&(df['noise_level']==0.30)].groupby('station')['RMSE'].mean()
    return ((r3 - r0) / r0 * 100)
base_deg = station_deg('full_100_features')
tmp, raw_ps = [], []
for cfg in [c for c in CONFIGS if c != 'full_100_features']:
    cd = station_deg(cfg)
    joined = pd.concat([base_deg.rename('base'), cd.rename('cfg')], axis=1).dropna()
    diffs = joined['cfg'] - joined['base']
    p = 1.0 if np.allclose(diffs, 0) else wilcoxon(joined['cfg'], joined['base'])[1]
    tmp.append({'config':cfg,'mean_deg_pct':round(cd.mean(),3),
                'full_deg_pct':round(base_deg.mean(),3),
                'delta_pp':round(diffs.mean(),3),'p_raw':p})
    raw_ps.append(p)
pr = holm(np.array(raw_ps))
for r, padj in zip(tmp, pr):
    r['p_holm'] = padj
    r['significant_05'] = bool(padj < 0.05)
    slope_rows.append(r)
pd.DataFrame(slope_rows).to_csv(
    os.path.join(OUTPUT_DIR, '08_all_degradation_slope_test.csv'), index=False)

tab_model = (df.groupby(['model','noise_level','config'])['RMSE']
             .mean().unstack('config')[CONFIGS].round(3))
tab_model.to_csv(os.path.join(OUTPUT_DIR, '08_all_rmse_by_model.csv'))

tab_seed = (df[df['noise_level']==0.30]
            .groupby(['config','noise_seed'])['RMSE'].mean()
            .groupby('config').std().round(4))
tab_seed.to_csv(os.path.join(OUTPUT_DIR, '08_all_seed_spread.csv'))

w30 = wil[wil['noise_level']==0.30].set_index('config')
w00 = wil[wil['noise_level']==0.0].set_index('config')
ms_rows = []
for cfg in CONFIGS:
    row = {'config':cfg,
           'RMSE_clean':round(df[(df['config']==cfg)&(df['noise_level']==0)]['RMSE'].mean(),3),
           'RMSE_30pct':round(df[(df['config']==cfg)&(df['noise_level']==0.30)]['RMSE'].mean(),3)}
    if cfg == 'full_100_features':
        row['delta_clean'] = 0.0; row['p_holm_clean'] = np.nan
        row['delta_30pct'] = 0.0; row['p_holm_30pct'] = np.nan
    else:
        row['delta_clean'] = round(w00.loc[cfg,'mean_delta'],4)
        row['p_holm_clean'] = w00.loc[cfg,'p_holm']
        row['delta_30pct'] = round(w30.loc[cfg,'mean_delta'],4)
        row['p_holm_30pct'] = w30.loc[cfg,'p_holm']
    ms_rows.append(row)
ms = pd.DataFrame(ms_rows)
ms.to_csv(os.path.join(OUTPUT_DIR, '08_all_manuscript_table.csv'), index=False)
