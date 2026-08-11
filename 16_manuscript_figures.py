import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = '/kaggle/working/'
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures_v3')
os.makedirs(FIG_DIR, exist_ok=True)

RAW_DIR = None
for dirname, _, filenames in os.walk('/kaggle/input'):
    if any(f.startswith('PRSA_Data') for f in filenames):
        RAW_DIR = dirname
        break
assert RAW_DIR is not None, 'Beijing dataset not attached'
frames = [pd.read_csv(os.path.join(RAW_DIR, f))
          for f in sorted(os.listdir(RAW_DIR)) if f.endswith('.csv')]
df_final = pd.concat(frames, ignore_index=True).dropna(subset=['PM2.5'])
season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2,
              9: 3, 10: 3, 11: 3}
df_final['season'] = df_final['month'].map(season_map)

MASTER = None
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f == '04_master_all_results.csv':
            MASTER = os.path.join(dirname, f)
assert MASTER is not None, 'Attach 04_results_merge_statistics output'
df_r = pd.read_csv(MASTER)

NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
TARGET_COL = 'PM2.5'
SEED = 42

def inject_noise(y, level, seed=SEED):
    if level == 0.0:
        return y.copy()
    rng = np.random.RandomState(seed)
    return np.maximum(y + rng.normal(0, level * y.std(), len(y)), 0)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.titleweight': 'normal',
    'axes.labelsize': 13,
    'axes.labelcolor': 'black',
    'axes.linewidth': 1.0,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.color': '0.2',
    'ytick.color': '0.2',
    'legend.fontsize': 10,
    'legend.framealpha': 0.95,
    'legend.edgecolor': '0.7',
    'legend.fancybox': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
    'axes.grid': True,
    'grid.alpha': 0.15,
    'grid.linewidth': 0.5,
    'grid.linestyle': '-',
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    'text.color': 'black',
})

COLORS = {
    'XGBoost': '#0072B2', 'LightGBM': '#009E73', 'CatBoost': '#E69F00',
    'MLP': '#CC79A7', '1D-CNN': '#D55E00', 'BiLSTM': '#2166AC',
    'Transformer': '#B8860B', 'PatchTST': '#8B4513', 'DLinear': '#117733',
    'Stacking': '#000000', 'Voting': '#E31A1C', 'CNN-BiLSTM': '#6A3D9A'
}
MARKERS = {
    'XGBoost': 'o', 'LightGBM': 's', 'CatBoost': 'D',
    'MLP': 'v', '1D-CNN': '^', 'BiLSTM': '<', 'Transformer': '>',
    'PatchTST': 'p', 'DLinear': '*',
    'Stacking': 'P', 'Voting': 'H', 'CNN-BiLSTM': 'X'
}
LINESTYLES = {
    'XGBoost': '-', 'LightGBM': '-', 'CatBoost': '-',
    'MLP': '-', '1D-CNN': '-', 'BiLSTM': '-', 'Transformer': '-',
    'PatchTST': '-', 'DLinear': '-',
    'Stacking': '-', 'Voting': '--', 'CNN-BiLSTM': '-.'
}
FAMILIES = {
    'Classical ML': ['XGBoost', 'LightGBM', 'CatBoost'],
    'Deep Learning': ['MLP', '1D-CNN', 'BiLSTM', 'Transformer',
                      'PatchTST', 'DLinear'],
    'Hybrid': ['Stacking', 'Voting', 'CNN-BiLSTM']
}
FAMILY_COLORS = {'Classical ML': '#0072B2', 'Deep Learning': '#D55E00',
                 'Hybrid': '#333333'}
MODEL_ORDER = ['XGBoost', 'LightGBM', 'CatBoost',
               'Stacking', 'Voting', 'CNN-BiLSTM',
               'MLP', '1D-CNN', 'BiLSTM', 'Transformer',
               'PatchTST', 'DLinear']

def savefig(fig, name):
    for fmt in ['pdf', 'png']:
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{fmt}'), format=fmt)
    plt.show()
    plt.close(fig)

def style_axis(ax, xlabel=None, ylabel=None, title=None):
    if xlabel:
        ax.set_xlabel(xlabel, color='black')
    if ylabel:
        ax.set_ylabel(ylabel, color='black')
    if title:
        ax.set_title(title, pad=8, color='black', loc='left')
    ax.tick_params(which='both', direction='in', top=False, right=False)

fig, ax = plt.subplots(figsize=(12, 4.4))
order = df_final.groupby('station')['PM2.5'].median().sort_values().index.tolist()
data = [df_final[df_final['station'] == s]['PM2.5'].dropna().values for s in order]

vp = ax.violinplot(data, positions=range(len(order)), showmeans=True,
                   showmedians=True, showextrema=False, widths=0.75)

station_palette = ['#4477AA', '#66CCEE', '#228833', '#CCBB44', '#EE6677',
                   '#AA3377', '#332288', '#88CCEE', '#44AA99', '#999933',
                   '#CC6677', '#882255']
for i, body in enumerate(vp['bodies']):
    body.set_facecolor(station_palette[i])
    body.set_alpha(0.65)
    body.set_edgecolor('black')
    body.set_linewidth(0.8)
vp['cmeans'].set_color('#D55E00')
vp['cmeans'].set_linewidth(2.0)
vp['cmedians'].set_color('black')
vp['cmedians'].set_linewidth(1.5)

for i, s in enumerate(order):
    vals = df_final[df_final['station'] == s]['PM2.5'].dropna()
    ax.text(i, vals.max() + 12, f'{vals.max():.0f}',
            ha='center', va='bottom', fontsize=8, color='0.2')
    ax.text(i, vals.quantile(0.75) + vals.std() * 0.6,
            f'\u03bc={vals.mean():.0f}\n\u03c3={vals.std():.0f}',
            ha='center', va='bottom', fontsize=8.5, color='0.2',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))

ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, rotation=90, ha='center')
style_axis(ax, ylabel='PM2.5 Concentration (\u03bcg/m\u00b3)')
ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_ylim(-35, df_final['PM2.5'].max() * 1.15)
plt.tight_layout()
savefig(fig, 'fig1_stations')

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))

hourly = df_final.groupby('hour')['PM2.5'].agg(['mean', 'std'])
ax = axes[0]
ax.fill_between(hourly.index, hourly['mean'] - hourly['std'],
                hourly['mean'] + hourly['std'], alpha=0.15, color='#0072B2')
ax.plot(hourly.index, hourly['mean'], '-o', color='#0072B2', markersize=4,
        linewidth=1.8)
style_axis(ax, xlabel='Hour of Day', ylabel='PM2.5 (\u03bcg/m\u00b3)',
           title='(a) Diurnal Pattern')
ax.set_xticks(range(0, 24, 3))

monthly = df_final.groupby('month')['PM2.5'].agg(['mean', 'std'])
ax = axes[1]
ax.fill_between(monthly.index, monthly['mean'] - monthly['std'],
                monthly['mean'] + monthly['std'], alpha=0.15, color='#D55E00')
ax.plot(monthly.index, monthly['mean'], '-s', color='#D55E00', markersize=5,
        linewidth=1.8)
ax.axvspan(0.5, 2.5, alpha=0.06, color='#0072B2')
ax.axvspan(11.5, 12.5, alpha=0.06, color='#0072B2')
style_axis(ax, xlabel='Month', ylabel='PM2.5 (\u03bcg/m\u00b3)',
           title='(b) Monthly Variation')
ax.set_xticks(range(1, 13))

ax = axes[2]
season_labels = ['Winter', 'Spring', 'Summer', 'Autumn']
season_colors = ['#0072B2', '#009E73', '#E69F00', '#D55E00']
seasonal = df_final.groupby('season')['PM2.5'].agg(['mean', 'std'])
bars = ax.bar(range(4), seasonal['mean'], color=season_colors, alpha=0.8,
              edgecolor='black', linewidth=0.7)
for i, bar in enumerate(bars):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1,
            f'{seasonal["mean"].iloc[i]:.0f}', ha='center', va='bottom',
            fontsize=10)
ax.set_ylim(0, seasonal['mean'].max() * 1.12)

ax.set_xticks(range(4))
ax.set_xticklabels(season_labels)
style_axis(ax, ylabel='PM2.5 (\u03bcg/m\u00b3)', title='(c) Seasonal Averages')

plt.tight_layout(w_pad=3)
savefig(fig, 'fig2_temporal')

fig, ax = plt.subplots(figsize=(6.5, 5.5))
top = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP',
       'RAIN', 'WSPM']
corr = df_final[top].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(250, 15, s=75, l=40, n=12, center='light',
                             as_cmap=True)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap=cmap, center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.8,
            cbar_kws={'shrink': 0.75},
            annot_kws={'size': 8}, ax=ax)
ax.grid(False)
ax.tick_params(axis='both', labelsize=9)
ax.tick_params(axis='y', rotation=0)
plt.setp(ax.get_xticklabels(), color='0.2')
plt.setp(ax.get_yticklabels(), color='0.2')
plt.tight_layout()
savefig(fig, 'fig3_correlation')

sy = df_final[TARGET_COL].dropna().values[:500]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, lv in enumerate([0.05, 0.10, 0.20, 0.30]):
    ax = axes[i // 2, i % 2]
    ny = inject_noise(sy, lv)
    ax.scatter(sy, ny, alpha=0.25, s=12, c='#0072B2', edgecolors='none',
               rasterized=True)
    lims = [0, max(sy.max(), ny.max()) * 1.05]
    ax.plot(lims, lims, '--', color='#D55E00', linewidth=1.5, alpha=0.8)
    corr_val = np.corrcoef(sy, ny)[0, 1]
    rmse_val = np.sqrt(np.mean((sy - ny) ** 2))
    ax.text(0.05, 0.88, f'r = {corr_val:.3f}\nRMSE = {rmse_val:.1f}',
            transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='0.7', alpha=0.9))
    ax.set_title(f'({chr(97 + i)}) {lv * 100:.0f}% noise', fontsize=11,
                 loc='left')
    ax.set_xlabel('Original PM2.5 (\u03bcg/m\u00b3)')
    ax.set_ylabel('Noisy PM2.5 (\u03bcg/m\u00b3)')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
plt.tight_layout(h_pad=2.5)
savefig(fig, 'fig4_noise')

import matplotlib.ticker as mticker

fig, axes = plt.subplots(4, 3, figsize=(14, 15))

metrics_info = [
    ('R2', 'R\u00b2 Score'),
    ('RMSE', 'RMSE (\u03bcg/m\u00b3)'),
    ('MAE', 'MAE (\u03bcg/m\u00b3)'),
    ('MAPE', 'MAPE (%)')
]
family_list = list(FAMILIES.items())

for row, (metric, ylabel) in enumerate(metrics_info):
    for col, (fam_name, fam_models) in enumerate(family_list):
        ax = axes[row, col]
        for m in fam_models:
            sub = df_r[df_r['model'] == m]
            means = (sub.groupby('noise_level')[metric].mean()
                     .reindex(NOISE_LEVELS))
            ax.plot(np.array(NOISE_LEVELS) * 100, means.values,
                    color=COLORS[m], linestyle='-', linewidth=2.2,
                    alpha=0.95, label=m, solid_capstyle='round',
                    marker='o', markersize=4, markerfacecolor='white',
                    markeredgecolor='0.35', markeredgewidth=0.7)
        if row == 3:
            ax.set_xlabel('Noise Level (%)', fontsize=11)
        else:
            ax.set_xlabel('')
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=12, color='black')
        else:
            ax.set_ylabel('')
        if row == 0:
            ax.set_title(fam_name, fontsize=13, pad=8, loc='left')
        ax.set_xticks([0, 5, 10, 20, 30])
        ax.margins(y=0.12)
        ax.yaxis.set_major_locator(
            mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(labelsize=10)

for col in range(3):
    handles, labels = axes[0, col].get_legend_handles_labels()
    axes[3, col].legend(handles, labels, loc='upper center',
                        bbox_to_anchor=(0.5, -0.28), ncol=3,
                        fontsize=9.5, frameon=False,
                        handlelength=2.2, columnspacing=1.0)

plt.tight_layout(h_pad=2.0, w_pad=1.5)
fig.subplots_adjust(bottom=0.09)
savefig(fig, 'fig5_degradation')

piv = df_r.groupby(['model', 'noise_level'])['R2'].mean().unstack()
piv = piv.reindex(MODEL_ORDER)[NOISE_LEVELS]

fig, ax = plt.subplots(figsize=(7.5, 6.5))
sns.heatmap(piv, annot=True, fmt='.4f', cmap='RdYlGn', linewidths=0.8,
            linecolor='white',
            xticklabels=[f'{int(c * 100)}%' for c in piv.columns],
            cbar_kws={'shrink': 0.8, 'pad': 0.14},
            annot_kws={'size': 8}, ax=ax)

ax.grid(False)
ax.axhline(y=3, color='white', linewidth=3)
ax.axhline(y=6, color='white', linewidth=3)

ncol = len(piv.columns)
for fam, (start, end) in [('ML', (0, 3)), ('Hybrid', (3, 6)), ('DL', (6, 12))]:
    x0 = ncol + 0.12
    ax.plot([x0, x0 + 0.15, x0 + 0.15, x0],
            [start + 0.15, start + 0.15, end - 0.15, end - 0.15],
            color='0.2', linewidth=1.2, clip_on=False)
    ax.text(x0 + 0.38, (start + end) / 2, fam, rotation=90,
            ha='center', va='center', fontsize=10, color='0.2')

style_axis(ax, xlabel='Label Noise Level', ylabel='')
ax.set_xlabel('Label Noise Level', fontsize=12, labelpad=9, color='black')
ax.set_ylabel('Model', fontsize=12, labelpad=9, color='black')
ax.tick_params(axis='y', rotation=0, labelsize=9)
ax.tick_params(axis='x', labelsize=9)
plt.setp(ax.get_xticklabels(), color='0.2')
plt.setp(ax.get_yticklabels(), color='0.2')
plt.tight_layout()
savefig(fig, 'fig6_heatmap')

fig, ax = plt.subplots(figsize=(10, 5.5))

rd = {}
for nl in NOISE_LEVELS:
    rd[f'{int(nl * 100)}%'] = (df_r[df_r['noise_level'] == nl]
                               .groupby('model')['R2'].mean()
                               .reindex(MODEL_ORDER).rank(ascending=False))
dfr = pd.DataFrame(rd)

rank_order = dfr['0%'].sort_values().index.tolist()

for m in rank_order:
    ax.plot(dfr.columns, dfr.loc[m].values, color=COLORS[m],
            linestyle='-', linewidth=2.4, alpha=0.95, zorder=3,
            label=f'{int(dfr.loc[m, "0%"])}. {m}',
            solid_capstyle='round',
            marker='o', markersize=4.5, markerfacecolor='white',
            markeredgecolor='0.35', markeredgewidth=0.8)

ax.set_ylabel('Rank (1 = Best)', fontsize=12, color='black')
ax.set_xlabel('Label Noise Level', fontsize=12, color='black')
ax.invert_yaxis()
ax.set_yticks(range(1, 13))
ax.set_xlim(-0.2, len(dfr.columns) - 1 + 0.2)

ax.legend(fontsize=9, ncol=1, loc='lower left', bbox_to_anchor=(1.02, 0.0),
          framealpha=0.95, edgecolor='0.7',
          handlelength=2.4, handletextpad=0.6, labelspacing=0.45)

ax.tick_params(which='both', direction='in', top=False, right=False)
plt.tight_layout()
savefig(fig, 'fig7_ranking')

from matplotlib.colors import ListedColormap

EFF = None
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f == '04_effect_sizes.csv':
            EFF = os.path.join(dirname, f)
assert EFF is not None, '04_effect_sizes.csv not found in inputs'
df_eff = pd.read_csv(EFF)
e0 = df_eff[(df_eff['scope'] == 'All_12models')
            & (df_eff['noise_level'] == 0.0)]
assert len(e0) == 66, f'expected 66 pairs, got {len(e0)}'

pmat = pd.DataFrame(np.nan, index=MODEL_ORDER, columns=MODEL_ORDER)
for _, r in e0.iterrows():
    pmat.loc[r['model_1'], r['model_2']] = r['p_holm']
    pmat.loc[r['model_2'], r['model_1']] = r['p_holm']

def p_class(p):
    if pd.isna(p): return np.nan
    if p < 0.001: return 3
    if p < 0.01: return 2
    if p < 0.05: return 1
    return 0

cls = pmat.applymap(p_class)
annot = pmat.copy().astype(str)
labels = {3: '<0.001\n***', 2: '<0.01\n**', 1: '<0.05\n*', 0: 'ns'}
for i in range(12):
    for j in range(12):
        v = cls.iloc[i, j]
        annot.iloc[i, j] = '' if pd.isna(v) else labels[int(v)]

fig, ax = plt.subplots(figsize=(8.5, 7.6))
mask = np.triu(np.ones_like(pmat, dtype=bool))
cmap = ListedColormap(['#d9d9d9', '#a1d99b', '#41ab5d', '#006d2c'])
sns.heatmap(cls.astype(float), mask=mask, annot=annot, fmt='',
            cmap=cmap, vmin=-0.5, vmax=3.5, square=True,
            linewidths=0.8, linecolor='white', cbar=False,
            annot_kws={'size': 7, 'color': 'black'}, ax=ax)
ax.grid(False)
plt.setp(ax.get_xticklabels(), color='0.2', rotation=90)
plt.setp(ax.get_yticklabels(), color='0.2', rotation=0)
ax.tick_params(axis='both', labelsize=9.5)

legend_handles = [
    mpatches.Patch(facecolor='#006d2c', edgecolor='0.6', label='*** p < 0.001'),
    mpatches.Patch(facecolor='#41ab5d', edgecolor='0.6', label='** p < 0.01'),
    mpatches.Patch(facecolor='#a1d99b', edgecolor='0.6', label='* p < 0.05'),
    mpatches.Patch(facecolor='#d9d9d9', edgecolor='0.6', label='ns (not significant)'),
]
ax.legend(handles=legend_handles, fontsize=9, loc='upper right',
          bbox_to_anchor=(0.98, 0.98), framealpha=0.95, edgecolor='0.7')
plt.tight_layout()
savefig(fig, 'fig8_significance')

ALL16 = MODEL_ORDER + ['MLP-Tabular', 'BiLSTM-Tabular', 'CNN1D-Tabular',
                       'Transformer-Tabular']

def cd_panel(ax, avg, cd, tag):
    avg = avg.sort_values()
    k = len(avg)
    vals = avg.values
    ax.set_xlim(-4.2, k + 5.2)
    ax.set_ylim(0.24, 1.14)
    ax.axis('off')
    ya = 0.90
    ax.plot([1, k], [ya, ya], color='black', lw=1.2)
    for t in range(1, k + 1):
        ax.plot([t, t], [ya, ya + 0.013], color='black', lw=0.9)
        ax.text(t, ya + 0.030, str(t), ha='center', fontsize=8, color='0.2')
    ax.plot([1, 1 + cd], [ya + 0.075, ya + 0.075], color='black', lw=1.8)
    ax.text(1 + cd / 2, ya + 0.093, f'CD = {cd:.2f}', ha='center',
            fontsize=9, color='black')
    half = int(np.ceil(k / 2))
    for i, (mdl, r) in enumerate(avg.items()):
        if i < half:
            y = ya - 0.065 * (i + 1)
            sx, ha = -0.2, 'right'
        else:
            y = ya - 0.065 * (k - i)
            sx, ha = k + 1.2, 'left'
        ax.plot([r, r], [ya, y], color='0.45', lw=0.8)
        ax.plot([r, sx], [y, y], color='0.45', lw=0.8)
        ax.text(sx, y, f' {mdl} ({r:.2f}) ', ha=ha, va='center',
                fontsize=8.5, color='black')
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i:
            groups.append((i, j))
    maximal = [g for g in groups if not any(
        o != g and o[0] <= g[0] and g[1] <= o[1] for o in groups)]
    for gi, (a, b) in enumerate(maximal):
        yg = ya - 0.016 - 0.018 * gi
        ax.plot([vals[a] - 0.1, vals[b] + 0.1], [yg, yg], color='0.15',
                lw=3, solid_capstyle='round')
    ax.set_title(tag, fontsize=12, loc='left', color='black')

k16 = 16
cd16 = 3.426 * np.sqrt(k16 * (k16 + 1) / (6 * 12))
fig, axs = plt.subplots(2, 1, figsize=(11, 9.5))
for ax, lv, tag in [(axs[0], 0.0, '(a) Clean data'),
                    (axs[1], 0.30, '(b) 30% noise')]:
    st = (df_r[df_r['noise_level'] == lv]
          .groupby(['model', 'station'])['RMSE'].mean()
          .unstack('model')[ALL16])
    cd_panel(ax, st.rank(axis=1).mean(), cd16, tag)
fig.tight_layout()
savefig(fig, 'fig9_cd')

nsi_agg = []
for m in MODEL_ORDER:
    r0 = df_r[(df_r['model'] == m) & (df_r['noise_level'] == 0)]['R2'].mean()
    r30 = df_r[(df_r['model'] == m) & (df_r['noise_level'] == 0.30)]['R2'].mean()
    nsi_agg.append({'model': m, 'R2_clean': r0,
                    'NSI': (r0 - r30) / r0 * 100})
df_nsi = pd.DataFrame(nsi_agg).set_index('model')

PANEL_A = ['MLP', '1D-CNN', 'BiLSTM', 'Transformer', 'CNN-BiLSTM',
           'PatchTST', 'DLinear']
PANEL_B = ['XGBoost', 'LightGBM', 'CatBoost', 'Stacking', 'Voting']

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.5),
                                 gridspec_kw={'wspace': 0.32})

for ax, models, tag, xlim in [
        (ax_a, PANEL_A, '(a) Deep Learning Models', (0.835, 0.928)),
        (ax_b, PANEL_B, '(b) Gradient Boosting and Ensembles',
         (0.9488, 0.9550))]:
    for m in models:
        row = df_nsi.loc[m]
        ax.scatter(row['R2_clean'], row['NSI'], s=130, color=COLORS[m],
                   edgecolors='black', linewidths=0.7, zorder=5)
        ax.annotate(f"{m}\n({row['R2_clean']:.4f}, {row['NSI']:.2f}%)",
                    (row['R2_clean'], row['NSI']),
                    xytext=(9, 0), textcoords='offset points',
                    fontsize=8.5, color='0.2', va='center', ha='left')
    ax.set_xlim(xlim)
    yl = ax.get_ylim()
    ax.set_ylim(yl)
    for m in models:
        row = df_nsi.loc[m]
        ax.plot([row['R2_clean'], row['R2_clean']], [yl[0], row['NSI']],
                color='0.65', linewidth=0.7, linestyle='--', zorder=1)
    style_axis(ax, xlabel='R\u00b2 Score (Clean Data)', title=tag)
ax_a.set_ylabel('NSI (%)', color='black')
ax_b.set_xticks(np.arange(0.949, 0.9551, 0.002))

plt.tight_layout()
savefig(fig, 'fig10_nsi')

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

TEAL, PALE, LIGHT, GREY = '#0F4C5C', '#F7FBFC', '#E8F0F2', '#5C7480'

fig = plt.figure(figsize=(12.4, 14.2))
fig.set_layout_engine('none')
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1240); ax.set_ylim(1420, 0)
ax.axis('off')

def box(x, y, w, h, fc, ec, lw=1.5, r=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fc, edgecolor=ec,
                 linewidth=lw, boxstyle=f'round,pad=0,rounding_size={r}'))

def chip(x, y, w, h, text, fc='white', ec=TEAL, tc=TEAL, fs=11, bold=False, r=8):
    box(x, y, w, h, fc, ec, 1.5, r)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            color=tc, fontweight='bold' if bold else 'normal')

def stage(num, title, y):
    ax.add_patch(Circle((86, y + 26), 26, facecolor=TEAL, edgecolor=TEAL))
    ax.text(86, y + 26, str(num), ha='center', va='center', fontsize=16,
            color='white', fontweight='bold')
    ax.text(132, y + 26, title, ha='left', va='center', fontsize=15,
            color=TEAL, fontweight='bold')

def arrow(y1, y2):
    ax.annotate('', xy=(1120, y2), xytext=(1120, y1),
                arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=2.5,
                                mutation_scale=20))

stage(1, 'Data Acquisition and Feature Engineering', 30)
box(60, 95, 1180, 200, PALE, TEAL, 2, 6)
chip(78, 115, 172, 82, 'Beijing Multi-Site\nPM2.5 Dataset')
chip(262, 115, 172, 82, '412,029 hourly\nobservations')
chip(446, 115, 186, 82, '12 stations, urban,\nsuburban, rural')
chip(644, 115, 180, 82, '6 pollutants,\n5 meteo. variables')
chip(836, 115, 172, 82, 'KNN imputation,\ntarget excluded')
chip(1020, 115, 203, 82, '100 engineered\nfeatures')
chip(78, 219, 1145, 64, 'Feature engineering: cyclic encoding, temporal features, pollutant ratios, '
     'lags (1, 3, 6, 12, 24 h),\nrolling stats, EWMA, differences; '
     'target-derived features end at t\u22121 (leakage-guarded)', fc=LIGHT, fs=11)
arrow(299, 393)

stage(2, 'Controlled Label Noise Injection, Six Types', 333)
box(60, 400, 1180, 190, PALE, TEAL, 2, 6)
box(78, 420, 290, 88, 'white', TEAL)
ax.text(223, 451, r'$\tilde{y} = \max(\,y + e,\ 0\,)$', ha='center', va='center',
        fontsize=14, color=TEAL)
ax.text(223, 486, r'$e \sim \mathcal{N}(0,\ \alpha \cdot \sigma_y)$', ha='center',
        va='center', fontsize=11.5, color='#4B5563')
chip(388, 420, 92, 88, '0%\nclean', fc='#F3F4F6', ec='#9CA3AF', tc='#374151', r=18)
chip(490, 420, 92, 88, '5%\nlow', fc='#FCE8CC', ec='#E07A1F', tc='#7C3F0D', r=18)
chip(592, 420, 92, 88, '10%\nmoderate', fc='#F9D199', ec='#E07A1F', tc='#7C3F0D', r=18)
chip(694, 420, 92, 88, '20%\nhigh', fc='#F4B266', ec='#E07A1F', tc='#5C2E08', r=18)
chip(796, 420, 92, 88, '30%\nsevere', fc='#E07A1F', ec='#E07A1F', tc='white', r=18)
chip(908, 420, 155, 88, '3 noise seeds\nper level')
chip(1075, 420, 148, 88, 'Test labels\nunperturbed')
chip(78, 525, 1145, 50, '5 sensor fault types at 10% and 30%: heteroscedastic, '
     'calibration drift, calibration bias, seasonal, missing bursts', fc=LIGHT, fs=11)
arrow(594, 688)

stage(3, 'Parallel Model Training: 12 Models, 3 Families', 628)
box(60, 695, 1180, 425, PALE, TEAL, 2, 6)
chip(78, 720, 360, 44, 'Gradient Boosting', fc=TEAL, tc='white', fs=12, bold=True)
ax.text(258, 788, '12 stations, 3 seeds, 100 features', ha='center', va='center',
        fontsize=11, color=GREY, fontstyle='italic')
chip(78, 810, 114, 112, 'XGBoost', fs=11.5)
chip(198, 810, 115, 112, 'LightGBM', fs=11.5)
chip(318, 810, 115, 112, 'CatBoost', fs=11.5)
chip(78, 935, 360, 56, 'Fixed configurations;\ntuning sensitivity checked', fc=LIGHT, fs=11)
chip(459, 720, 520, 44, 'Deep Learning', fc=TEAL, tc='white', fs=12, bold=True)
ax.text(719, 788, '12 stations, 3 seeds, 24-step temporal sequences', ha='center',
        va='center', fontsize=11, color=GREY, fontstyle='italic')
for x, m in [(462, 'MLP'), (634, '1D-CNN'), (806, 'BiLSTM')]:
    chip(x, 810, 165, 52, m, fs=11.5)
for x, m in [(462, 'Transformer'), (634, 'PatchTST'), (806, 'DLinear')]:
    chip(x, 870, 165, 52, m, fs=11.5)
chip(462, 935, 517, 56, 'AdamW + cosine warm restarts,\nHuber loss, early stopping', fc=LIGHT, fs=11)
chip(996, 720, 227, 44, 'Hybrid Ensembles', fc=TEAL, tc='white', fs=12, bold=True)
ax.text(1109, 788, '12 stations, 3 seeds', ha='center', va='center',
        fontsize=11, color=GREY, fontstyle='italic')
chip(996, 810, 108, 52, 'Stacking', fs=11.5)
chip(1112, 810, 111, 52, 'Voting', fs=11.5)
chip(996, 870, 227, 52, 'CNN-BiLSTM', fs=11.5)
chip(996, 935, 227, 56, 'Ridge meta-learner,\ninternal 3-fold CV', fc=LIGHT, fs=11)
chip(78, 1007, 1145, 46, '3-Fold Blocked Time-Series Cross-Validation: expanding window, '
     'chronological order, no temporal leakage', fc=TEAL, tc='white', fs=12, bold=True)
ax.text(650, 1073, 'Main grid: 5,616 training runs; sensor fault types add 4,680',
        ha='center', va='center', fontsize=11.5, color=TEAL, fontweight='bold')
ax.text(650, 1099, 'GB and ensembles 2,340   |   Sequence DL 2,340   |   Modern DL 936',
        ha='center', va='center', fontsize=11, color=GREY)
arrow(1124, 1218)

stage(4, 'Evaluation and Statistical Inference', 1158)
box(60, 1225, 1180, 140, PALE, TEAL, 2, 6)
for x, w, head, val in [
        (78, 278, 'Performance Metrics', 'RMSE, MAE, R\u00b2, MAPE'),
        (370, 278, 'Statistical Significance', 'Friedman, Wilcoxon + Holm,\nNemenyi, effect sizes'),
        (662, 278, 'Robustness Quantification', 'Noise Sensitivity Index (NSI)'),
        (954, 269, 'External and Cross-Site', 'Per-station analysis;\nSeoul network validation')]:
    chip(x, 1245, w, 42, head, fc=TEAL, tc='white', fs=11.5, bold=True)
    chip(x, 1293, w, 60, val, fs=11)

fig.savefig('fig_methodology.pdf', bbox_inches='tight', pad_inches=0.1)
fig.savefig('fig_methodology.png', dpi=600, bbox_inches='tight', pad_inches=0.1)
plt.show()
