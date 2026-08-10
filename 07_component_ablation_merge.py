import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import re, warnings
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')

OUTPUT_DIR = '/kaggle/working/'
MERGED_FILE = '07_component_ablation_all.csv'
PATTERN = re.compile(r'07_component_ablation_part(\d)\.csv')
CONFIGS = ['full_ridge', 'drop_xgb', 'drop_lgb', 'drop_cb',
           'meta_ols', 'meta_nonneg', 'meta_lasso', 'meta_rf']
NOISE_LEVELS = [0.0, 0.10, 0.30]

found = {}
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        m = PATTERN.fullmatch(f)
        if m:
            part = int(m.group(1))
            if part not in found:
                found[part] = os.path.join(dirname, f)
missing = [p for p in range(1, 7) if p not in found]
assert not missing, f"MISSING PART FILES: {missing} - attach them and rerun."

frames = []
for p in sorted(found):
    d = pd.read_csv(found[p])
    d['part'] = p
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

required = {'config', 'station', 'noise_level', 'noise_seed', 'fold', 'RMSE', 'R2'}
assert required.issubset(df.columns), f"Missing columns: {required - set(df.columns)}"
assert len(df) == 2016, f"Expected 2016 rows, got {len(df)}"
assert df['station'].nunique() == 12, \
    f"Expected 12 stations, got {df['station'].nunique()}: {sorted(df['station'].unique())}"
assert set(df['config'].unique()) == set(CONFIGS), \
    f"Config mismatch: {set(df['config'].unique()) ^ set(CONFIGS)}"
dup = df.duplicated(subset=['config','station','noise_level','noise_seed','fold']).sum()
assert dup == 0, f"MERGE ERROR: {dup} duplicate cells!"
cell_counts = df.groupby(['config','station']).size()
assert (cell_counts == 21).all(), \
    f"Incomplete cells:\n{cell_counts[cell_counts != 21]}"
df.to_csv(os.path.join(OUTPUT_DIR, MERGED_FILE), index=False)

tab_rmse = df.groupby(['noise_level','config'])['RMSE'].mean().unstack('config')[CONFIGS].round(4)
tab_rmse.to_csv(os.path.join(OUTPUT_DIR, '07_all_rmse_by_config.csv'))

tab_delta = tab_rmse.sub(tab_rmse['full_ridge'], axis=0).round(4)
tab_delta.to_csv(os.path.join(OUTPUT_DIR, '07_all_delta_vs_full.csv'))

tab_r2 = df.groupby(['noise_level','config'])['R2'].mean().unstack('config')[CONFIGS].round(4)
tab_r2.to_csv(os.path.join(OUTPUT_DIR, '07_all_r2_by_config.csv'))

deg_rows = []
for cfg in CONFIGS:
    r0 = df[(df['config']==cfg)&(df['noise_level']==0)]['RMSE'].mean()
    r3 = df[(df['config']==cfg)&(df['noise_level']==0.30)]['RMSE'].mean()
    q0 = df[(df['config']==cfg)&(df['noise_level']==0)]['R2'].mean()
    q3 = df[(df['config']==cfg)&(df['noise_level']==0.30)]['R2'].mean()
    deg_rows.append({'config':cfg,'RMSE_clean':round(r0,3),'RMSE_30pct':round(r3,3),
                     'RMSE_increase_pct':round((r3-r0)/r0*100,2),
                     'R2_clean':round(q0,4),'R2_30pct':round(q3,4),
                     'NSI_pct':round((q0-q3)/q0*100,4)})
pd.DataFrame(deg_rows).to_csv(os.path.join(OUTPUT_DIR, '07_all_degradation.csv'),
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
    base = d[d['config']=='full_ridge'].set_index(
        ['station','noise_seed','fold'])['RMSE']
    level_rows = []
    for cfg in [c for c in CONFIGS if c != 'full_ridge']:
        comp = d[d['config']==cfg].set_index(
            ['station','noise_seed','fold'])['RMSE']
        joined = pd.concat([base.rename('base'), comp.rename('cfg')],
                           axis=1).dropna()
        diffs = joined['cfg'] - joined['base']
        if np.allclose(diffs, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(joined['cfg'], joined['base'])
        level_rows.append({'noise_level':nl,'config':cfg,'n_pairs':len(joined),
                           'mean_delta':round(diffs.mean(),4),
                           'p_raw':p})
    pr = holm(np.array([r['p_raw'] for r in level_rows]))
    for r, padj in zip(level_rows, pr):
        r['p_holm'] = padj
        r['significant_05'] = bool(padj < 0.05)
        r['direction'] = ('worse than full' if r['mean_delta'] > 0
                          else 'better than full')
        wil_rows.append(r)
wil = pd.DataFrame(wil_rows)
wil.to_csv(os.path.join(OUTPUT_DIR, '07_all_wilcoxon_vs_full.csv'), index=False)

slope_rows = []
def station_deg(cfg):
    r0 = df[(df['config']==cfg)&(df['noise_level']==0)].groupby('station')['RMSE'].mean()
    r3 = df[(df['config']==cfg)&(df['noise_level']==0.30)].groupby('station')['RMSE'].mean()
    return ((r3 - r0) / r0 * 100)
base_deg = station_deg('full_ridge')
raw_ps = []
tmp = []
for cfg in [c for c in CONFIGS if c != 'full_ridge']:
    cd = station_deg(cfg)
    joined = pd.concat([base_deg.rename('base'), cd.rename('cfg')], axis=1).dropna()
    diffs = joined['cfg'] - joined['base']
    if np.allclose(diffs, 0):
        p = 1.0
    else:
        _, p = wilcoxon(joined['cfg'], joined['base'])
    tmp.append({'config':cfg,'mean_deg_pct':round(cd.mean(),3),
                'full_ridge_deg_pct':round(base_deg.mean(),3),
                'delta_pp':round(diffs.mean(),3),'p_raw':p})
    raw_ps.append(p)
pr = holm(np.array(raw_ps))
for r, padj in zip(tmp, pr):
    r['p_holm'] = padj
    r['significant_05'] = bool(padj < 0.05)
    slope_rows.append(r)
pd.DataFrame(slope_rows).to_csv(
    os.path.join(OUTPUT_DIR, '07_all_degradation_slope_test.csv'), index=False)

eq_rows = []
base_all = df[df['config']=='full_ridge'].set_index(
    ['station','noise_level','noise_seed','fold'])['RMSE']
for cfg in ['meta_ols', 'meta_nonneg', 'meta_lasso']:
    comp = df[df['config']==cfg].set_index(
        ['station','noise_level','noise_seed','fold'])['RMSE']
    joined = pd.concat([base_all.rename('base'), comp.rename('cfg')], axis=1).dropna()
    mx = (joined['cfg'] - joined['base']).abs().max()
    mn = (joined['cfg'] - joined['base']).mean()
    eq_rows.append({'config':cfg,'max_abs_delta':round(mx,4),
                    'mean_delta':round(mn,4),'n_pairs':len(joined)})
pd.DataFrame(eq_rows).to_csv(
    os.path.join(OUTPUT_DIR, '07_all_linear_meta_equivalence.csv'), index=False)

coef_cols = [c for c in ['coef_xgb','coef_lgb','coef_cb','intercept']
             if c in df.columns]
if coef_cols:
    tab_coef = (df.dropna(subset=coef_cols, how='all')
                .groupby(['config','noise_level'])[coef_cols].mean().round(4))
    tab_coef.to_csv(os.path.join(OUTPUT_DIR, '07_all_meta_coefficients.csv'))

w30 = wil[wil['noise_level']==0.30].set_index('config')
ms_rows = []
for cfg in CONFIGS:
    row = {'config':cfg,
           'RMSE_clean':round(df[(df['config']==cfg)&(df['noise_level']==0)]['RMSE'].mean(),3),
           'RMSE_10pct':round(df[(df['config']==cfg)&(df['noise_level']==0.10)]['RMSE'].mean(),3),
           'RMSE_30pct':round(df[(df['config']==cfg)&(df['noise_level']==0.30)]['RMSE'].mean(),3)}
    row['degradation_pct'] = round(
        (row['RMSE_30pct']-row['RMSE_clean'])/row['RMSE_clean']*100, 2)
    if cfg == 'full_ridge':
        row['delta_vs_full_30pct'] = 0.0; row['p_holm_30pct'] = np.nan
    else:
        row['delta_vs_full_30pct'] = round(w30.loc[cfg,'mean_delta'],4)
        row['p_holm_30pct'] = w30.loc[cfg,'p_holm']
    ms_rows.append(row)
ms = pd.DataFrame(ms_rows)
ms.to_csv(os.path.join(OUTPUT_DIR, '07_all_manuscript_table.csv'), index=False)
