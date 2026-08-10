import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, shutil, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import wilcoxon
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
warnings.filterwarnings('ignore')

PART = 'd'
TIME_BUDGET_HOURS = 10.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '11_pipeline_audit_part5.csv'
ORIGINAL_FILE = '11_pipeline_audit_part1.csv'
EXT_FILES = ['11_pipeline_audit_part2.csv', '11_pipeline_audit_part3.csv',
             '11_pipeline_audit_part4.csv']
MERGED_FILE = '11_pipeline_audit_all.csv'
STATION_PARTS = {
    'a': ['Changping', 'Gucheng', 'Nongzhanguan'],
    'b': ['Shunyi', 'Tiantan', 'Wanliu'],
    'c': ['Aotizhongxin', 'Dingling', 'Dongsi'],
    'd': ['Guanyuan', 'Huairou', 'Wanshouxigong'],
}
STATIONS = STATION_PARTS[PART]
CLIP_COLS = ['PM10', 'SO2', 'NO2', 'CO', 'O3']
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
if not os.path.exists(output_path):
    recovered = False
    for dirname, _, filenames in os.walk('/kaggle/input'):
        for f in filenames:
            if f == OUTPUT_FILE:
                shutil.copy(os.path.join(dirname, f), output_path)
                recovered = True
                break
        if recovered: break

def seeds_for(nl):
    """TOP-UP grid: 10% needs all 3 seeds (level absent from original F);
    30% needs only seeds 123/456 (seed 42 exists in original F)."""
    return NOISE_SEEDS if nl == 0.10 else [123, 456]

def inject_gaussian(y, level, seed):
    if level == 0.0: return y.copy()
    rng = np.random.RandomState(seed)
    return np.maximum(y + rng.normal(0, level * y.std(), len(y)), 0)

def calc_metrics(y_true, y_pred):
    mask = y_true > 1e-8
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred), 'MAPE': mape}

frames = []
for f in sorted(os.listdir(DATA_DIR)):
    if f.endswith('.csv'):
        frames.append(pd.read_csv(os.path.join(DATA_DIR, f)))
df_raw = pd.concat(frames, ignore_index=True).dropna(subset=['PM2.5']).copy()
df_raw['datetime'] = pd.to_datetime(df_raw[['year', 'month', 'day', 'hour']])
df_raw = df_raw.drop(columns=['No'], errors='ignore')
df_raw = df_raw.sort_values(['station', 'datetime']).reset_index(drop=True)

def engineer(s):
    """s: one station's raw frame, chronologically sorted. All operations use
    only current or past rows AND no same-row target-derived quantities."""
    s = s.copy()
    wd_map = {'N':0,'NNE':22.5,'NE':45,'ENE':67.5,'E':90,'ESE':112.5,'SE':135,'SSE':157.5,
              'S':180,'SSW':202.5,'SW':225,'WSW':247.5,'W':270,'WNW':292.5,'NW':315,'NNW':337.5}
    s['wd_sin'] = np.sin(np.radians(s['wd'].map(wd_map)))
    s['wd_cos'] = np.cos(np.radians(s['wd'].map(wd_map)))
    s = s.drop(columns=['wd'])
    s['hour'] = s['datetime'].dt.hour; s['month'] = s['datetime'].dt.month
    s['day_of_week'] = s['datetime'].dt.dayofweek
    s['is_weekend'] = (s['day_of_week'] >= 5).astype(int)
    s['hour_sin'] = np.sin(2*np.pi*s['hour']/24); s['hour_cos'] = np.cos(2*np.pi*s['hour']/24)
    s['month_sin'] = np.sin(2*np.pi*s['month']/12); s['month_cos'] = np.cos(2*np.pi*s['month']/12)
    s['season'] = s['month'].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})
    eps = 1e-8
    s['PM_ratio'] = s['PM2.5'].shift(1) / (s['PM10'].shift(1) + eps)
    s['NO2_O3_ratio'] = s['NO2']/(s['O3']+eps)
    s['CO_NO2_ratio'] = s['CO']/(s['NO2']+eps)
    for feat in ['PM2.5','PM10','NO2','CO','O3','TEMP']:
        for lag in [1,3,6,12,24]:
            s[f'{feat}_lag{lag}'] = s[feat].shift(lag)
    for feat in ['PM2.5','PM10','NO2','CO','TEMP']:
        for w in [6,12,24]:
            if feat == 'PM2.5':
                s[f'{feat}_rmean{w}'] = s[feat].shift(1).rolling(w, min_periods=1).mean()
                s[f'{feat}_rstd{w}'] = s[feat].shift(1).rolling(w, min_periods=1).std()
            else:
                s[f'{feat}_rmean{w}'] = s[feat].rolling(w, min_periods=1).mean()
                s[f'{feat}_rstd{w}'] = s[feat].rolling(w, min_periods=1).std()
    for feat in ['PM2.5','TEMP','PRES','WSPM']:
        if feat == 'PM2.5':
            s['PM2.5_diff1'] = s['PM2.5'].shift(1).diff(1)
        else:
            s[f'{feat}_diff1'] = s[feat].diff(1)
    s['TEMP_DEWP_diff'] = s['TEMP'] - s['DEWP']
    s['TEMP_WSPM_int'] = s['TEMP'] * s['WSPM']
    for feat in ['PM2.5','NO2','CO']:
        for span in [6,12,24]:
            if feat == 'PM2.5':
                s[f'{feat}_ema{span}'] = s[feat].shift(1).ewm(span=span, min_periods=1).mean()
            else:
                s[f'{feat}_ema{span}'] = s[feat].ewm(span=span, min_periods=1).mean()
    return s.reset_index(drop=True)

EXCLUDE = ['datetime', 'station', 'PM2.5', 'year']
eps = 1e-8

_f = engineer(df_raw[df_raw['station'] == STATIONS[0]].reset_index(drop=True))
_chk = _f.dropna(subset=['PM2.5_lag1','PM2.5_diff1','PM_ratio','PM10']).head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"
del _f, _chk

BEST_PARAMS = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
def build_xgb(): return xgb.XGBRegressor(**BEST_PARAMS['XGBoost'], random_state=SEED,
                                         n_jobs=-1, verbosity=0, tree_method='hist')
def build_lgb(): return lgb.LGBMRegressor(**BEST_PARAMS['LightGBM'], random_state=SEED,
                                          n_jobs=-1, verbose=-1)
def build_cb():  return cb.CatBoostRegressor(**BEST_PARAMS['CatBoost'], random_seed=SEED,
                                             verbose=0)
def build_stacking():
    return StackingRegressor(estimators=[('xgb',build_xgb()),('lgb',build_lgb()),('cb',build_cb())],
                             final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=-1)
def build_voting():
    return VotingRegressor(estimators=[('xgb',build_xgb()),('lgb',build_lgb()),('cb',build_cb())],
                           n_jobs=-1)
MODEL_BUILDERS = {'XGBoost':build_xgb,'LightGBM':build_lgb,'CatBoost':build_cb,
                  'Stacking':build_stacking,'Voting':build_voting}
MODELS = list(MODEL_BUILDERS.keys())

RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['pipeline'], prev['station'], prev['model'],
                        prev['noise_level'], prev['noise_seed'], prev['fold']))

total = (2 * len(STATIONS) * len(MODEL_BUILDERS) * N_FOLDS
         * sum(len(seeds_for(nl)) for nl in NOISE_LEVELS))
start = time.time(); done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    feats = engineer(df_raw[df_raw['station'] == station].reset_index(drop=True))
    FEATURE_COLS = [c for c in feats.columns if c not in EXCLUDE and
                    feats[c].dtype in ['float64', 'int64', 'int32']]
    assert len(FEATURE_COLS) == 100, f"{station}: expected 100 features, got {len(FEATURE_COLS)}"
    y_all = feats[TARGET_COL].values.copy()
    X_df = feats[FEATURE_COLS].copy()
    n = len(X_df)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(np.arange(n)))

    imp_A = KNNImputer(n_neighbors=5, weights='distance')
    X_A = pd.DataFrame(imp_A.fit_transform(X_df), columns=FEATURE_COLS)
    for col in [c for c in CLIP_COLS if c in FEATURE_COLS]:
        q01, q99 = X_A[col].quantile([0.01, 0.99])
        X_A[col] = X_A[col].clip(q01, q99)
    X_A = X_A.to_numpy()
    y_A_train_source = np.clip(y_all,
                               np.quantile(y_all, 0.01), np.quantile(y_all, 0.99))

    fold_data_B = []
    for fold, (tr_i, te_i) in enumerate(fold_splits):
        imp_B = KNNImputer(n_neighbors=5, weights='distance')
        Xtr = pd.DataFrame(imp_B.fit_transform(X_df.iloc[tr_i]), columns=FEATURE_COLS)
        Xte = pd.DataFrame(imp_B.transform(X_df.iloc[te_i]), columns=FEATURE_COLS)
        for col in [c for c in CLIP_COLS if c in FEATURE_COLS]:
            q01, q99 = Xtr[col].quantile([0.01, 0.99])
            Xtr[col] = Xtr[col].clip(q01, q99)
            Xte[col] = Xte[col].clip(q01, q99)
        yq01, yq99 = np.quantile(y_all[tr_i], [0.01, 0.99])
        ytr_B = np.clip(y_all[tr_i], yq01, yq99)
        fold_data_B.append((Xtr.to_numpy(), Xte.to_numpy(), ytr_B))

    for pipeline in ['full_series', 'fold_internal']:
        if stop_flag: break
        for model_name, builder in MODEL_BUILDERS.items():
            for nl in NOISE_LEVELS:
                for noise_seed in seeds_for(nl):
                    for fold, (tr_i, te_i) in enumerate(fold_splits):
                        if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                            stop_flag = True
                            break
                        key = (pipeline, station, model_name, nl, noise_seed, fold)
                        if key in done_keys: continue
                        if pipeline == 'full_series':
                            Xtr, Xte = X_A[tr_i], X_A[te_i]
                            ytr_clean = y_A_train_source[tr_i]
                        else:
                            Xtr, Xte, ytr_clean = fold_data_B[fold]
                        combined_seed = noise_seed + fold + int(nl * 100)
                        y_tr = inject_gaussian(ytr_clean, nl, seed=combined_seed)
                        t0 = time.time()
                        m = builder(); m.fit(Xtr, y_tr)
                        tt = time.time() - t0
                        pred = np.maximum(m.predict(Xte), 0)
                        met = calc_metrics(y_all[te_i], pred)
                        RESULTS.append({'pipeline':pipeline,'station':station,
                            'model':model_name,'noise_level':nl,'noise_seed':noise_seed,
                            'fold':fold,'cv_type':'temporal',
                            'RMSE':met['RMSE'],'MAE':met['MAE'],
                            'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                        done += 1; del m; gc.collect()
                        pd.DataFrame(RESULTS).to_csv(output_path, index=False)
                    if stop_flag: break
                if stop_flag: break
            if stop_flag: break

pd.DataFrame(RESULTS).to_csv(output_path, index=False)

if not stop_flag:
    def find_file(fname):
        for dirname, _, filenames in os.walk('/kaggle/input'):
            for f in filenames:
                if f == fname:
                    return os.path.join(dirname, f)
        return None

    orig_path = find_file(ORIGINAL_FILE)
    ext_paths = {f: find_file(f) for f in EXT_FILES}
    missing = ([ORIGINAL_FILE] if orig_path is None else []) + \
              [f for f, p in ext_paths.items() if p is None]
    if not missing:
        df_orig = pd.read_csv(orig_path)
        df_orig['noise_seed'] = 42
        parts = [pd.read_csv(p) for p in ext_paths.values()]
        master = pd.concat([df_orig] + parts + [pd.DataFrame(RESULTS)],
                           ignore_index=True)
        dup = master.duplicated(subset=['pipeline','station','model',
                                        'noise_level','noise_seed','fold']).sum()
        assert dup == 0, f"MERGE ERROR: {dup} duplicate cells!"
        assert len(master) == 2520, f"Expected 2520 rows, got {len(master)}"
        assert master['station'].nunique() == 12, \
            f"Expected 12 stations, got {master['station'].nunique()}"
        cell = master.groupby(['pipeline','station','model']).size()
        assert (cell == 21).all(), \
            f"Incomplete cells:\n{cell[cell != 21]}"
        master.to_csv(os.path.join(OUTPUT_DIR, MERGED_FILE), index=False)
        dff = master
        NL_ALL = [0.0, 0.10, 0.30]

        for nl in NL_ALL:
            tab = (dff[dff['noise_level']==nl]
                   .groupby(['model','pipeline'])['RMSE'].mean()
                   .unstack('pipeline').round(4))
            tab['delta'] = (tab['fold_internal'] - tab['full_series']).round(4)
            tab['delta_pct'] = (100*tab['delta']/tab['full_series']).round(2)
            tab.to_csv(os.path.join(OUTPUT_DIR,
                       f'11_all_rmse_nl{int(nl*100)}.csv'))

        tab_r2 = (dff.groupby(['noise_level','pipeline','model'])['R2']
                  .mean().unstack('model').round(4))
        tab_r2.to_csv(os.path.join(OUTPUT_DIR, '11_all_r2.csv'))

        fs = dff[dff['pipeline']=='full_series'].set_index(
            ['station','model','noise_level','noise_seed','fold'])['RMSE']
        fi = dff[dff['pipeline']=='fold_internal'].set_index(
            ['station','model','noise_level','noise_seed','fold'])['RMSE']
        joined = pd.concat([fs.rename('fs'), fi.rename('fi')], axis=1).dropna()
        diffs = joined['fi'] - joined['fs']
        _, p_pipe = wilcoxon(joined['fi'], joined['fs'])
        pd.DataFrame([{'mean_delta':diffs.mean(),
                       'mean_delta_pct':100*diffs.mean()/joined['fs'].mean(),
                       'n_pairs':len(joined),'p_wilcoxon':p_pipe}]).to_csv(
            os.path.join(OUTPUT_DIR, '11_all_pipeline_bias_test.csv'),
            index=False)

        sv_rows = []
        for pl in ['full_series','fold_internal']:
            for nl in NL_ALL:
                d = dff[(dff['pipeline']==pl)&(dff['noise_level']==nl)]
                s_cells = d[d['model']=='Stacking'].set_index(
                    ['station','noise_seed','fold'])['RMSE']
                v_cells = d[d['model']=='Voting'].set_index(
                    ['station','noise_seed','fold'])['RMSE']
                j = pd.concat([s_cells.rename('s'), v_cells.rename('v')],
                              axis=1).dropna()
                _, p_sv = wilcoxon(j['s'], j['v'])
                st_means = d.groupby(['model','station'])['RMSE'].mean().unstack('model')
                wins = int((st_means['Stacking'] < st_means['Voting']).sum())
                sv_rows.append({'pipeline':pl,'noise_level':nl,
                    'Stacking_RMSE':round(j['s'].mean(),4),
                    'Voting_RMSE':round(j['v'].mean(),4),
                    'delta':round(j['s'].mean()-j['v'].mean(),4),
                    'stacking_wins':f"{wins}/12",'n_pairs':len(j),
                    'p_wilcoxon':p_sv})
        pd.DataFrame(sv_rows).to_csv(
            os.path.join(OUTPUT_DIR, '11_all_stack_vs_vote.csv'), index=False)

        deg_rows = []
        for pl in ['full_series','fold_internal']:
            for mname in MODELS:
                r0 = dff[(dff['pipeline']==pl)&(dff['model']==mname)
                         &(dff['noise_level']==0)]['RMSE'].mean()
                r3 = dff[(dff['pipeline']==pl)&(dff['model']==mname)
                         &(dff['noise_level']==0.30)]['RMSE'].mean()
                deg_rows.append({'pipeline':pl,'model':mname,
                                 'RMSE_clean':round(r0,3),'RMSE_30pct':round(r3,3),
                                 'increase_abs':round(r3-r0,3),
                                 'increase_pct':round((r3-r0)/r0*100,2)})
        pd.DataFrame(deg_rows).to_csv(
            os.path.join(OUTPUT_DIR, '11_all_degradation.csv'), index=False)

        tab_seed = (dff[dff['noise_level']==0.30]
                    .groupby(['pipeline','model','noise_seed'])['RMSE'].mean()
                    .groupby(['pipeline','model']).std().round(4))
        tab_seed.to_csv(os.path.join(OUTPUT_DIR, '11_all_seed_spread.csv'))
