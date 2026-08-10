import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, shutil, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
warnings.filterwarnings('ignore')

TIME_BUDGET_HOURS = 10.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
FOLDS_THIS_NOTEBOOK = [0, 1]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '06_meta_learner_coefficients_folds01.csv'
ORIGINAL_B_FILE = '06_meta_learner_coefficients.csv'
ALL_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi',
                'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

CONDITIONS = ([('gaussian', 0.0)] +
              [('gaussian', nl) for nl in [0.10, 0.30]] +
              [('heteroscedastic', nl) for nl in [0.10, 0.30]] +
              [('drift', nl) for nl in [0.10, 0.30]])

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
    """0% noise runs once - extra seeds would produce identical fits."""
    return [42] if nl == 0.0 else NOISE_SEEDS

def inject_gaussian(y, level, seed):
    if level == 0.0: return y.copy()
    rng = np.random.RandomState(seed)
    return np.maximum(y + rng.normal(0, level * y.std(), len(y)), 0)

def inject_hetero(y, level, seed):
    """Noise std proportional to concentration, capped at 3x global-std scale."""
    rng = np.random.RandomState(seed)
    noise_std = np.clip(level * y, 0, level * y.std() * 3)
    return np.maximum(y + rng.normal(0, noise_std), 0)

def inject_drift(y, level, seed):
    """Monotonic linear calibration drift to level*sigma + small random walk."""
    rng = np.random.RandomState(seed)
    n = len(y)
    drift = np.linspace(0, level * y.std(), n)
    walk = np.cumsum(rng.normal(0, level * y.std() * 0.01, n))
    return np.maximum(y + drift + walk, 0)

NOISE_FUNCS = {'gaussian': inject_gaussian,
               'heteroscedastic': inject_hetero,
               'drift': inject_drift}

frames = []
for f in sorted(os.listdir(DATA_DIR)):
    if f.endswith('.csv'):
        frames.append(pd.read_csv(os.path.join(DATA_DIR, f)))
df = pd.concat(frames, ignore_index=True).dropna(subset=['PM2.5']).copy()
df['datetime'] = pd.to_datetime(df[['year','month','day','hour']])
df = df.drop(columns=['No'], errors='ignore')
wd_map = {'N':0,'NNE':22.5,'NE':45,'ENE':67.5,'E':90,'ESE':112.5,'SE':135,'SSE':157.5,
          'S':180,'SSW':202.5,'SW':225,'WSW':247.5,'W':270,'WNW':292.5,'NW':315,'NNW':337.5}
df['wd_sin'] = np.sin(np.radians(df['wd'].map(wd_map)))
df['wd_cos'] = np.cos(np.radians(df['wd'].map(wd_map)))
df = df.drop(columns=['wd']).sort_values(['station','datetime']).reset_index(drop=True)
df['hour'] = df['datetime'].dt.hour; df['month'] = df['datetime'].dt.month
df['day_of_week'] = df['datetime'].dt.dayofweek
df['is_weekend'] = (df['day_of_week']>=5).astype(int)
df['hour_sin'] = np.sin(2*np.pi*df['hour']/24); df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
df['month_sin'] = np.sin(2*np.pi*df['month']/12); df['month_cos'] = np.cos(2*np.pi*df['month']/12)
df['season'] = df['month'].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})
eps = 1e-8
df['PM_ratio'] = df.groupby('station')['PM2.5'].shift(1) / \
                 (df.groupby('station')['PM10'].shift(1) + eps)
df['NO2_O3_ratio'] = df['NO2']/(df['O3']+eps)
df['CO_NO2_ratio'] = df['CO']/(df['NO2']+eps)
for feat in ['PM2.5','PM10','NO2','CO','O3','TEMP']:
    for lag in [1,3,6,12,24]:
        df[f'{feat}_lag{lag}'] = df.groupby('station')[feat].shift(lag)
for feat in ['PM2.5','PM10','NO2','CO','TEMP']:
    for w in [6,12,24]:
        if feat == 'PM2.5':
            df[f'{feat}_rmean{w}'] = df.groupby('station')[feat].transform(
                lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            df[f'{feat}_rstd{w}'] = df.groupby('station')[feat].transform(
                lambda x: x.shift(1).rolling(w, min_periods=1).std())
        else:
            df[f'{feat}_rmean{w}'] = df.groupby('station')[feat].transform(
                lambda x: x.rolling(w, min_periods=1).mean())
            df[f'{feat}_rstd{w}'] = df.groupby('station')[feat].transform(
                lambda x: x.rolling(w, min_periods=1).std())
for feat in ['PM2.5','TEMP','PRES','WSPM']:
    if feat == 'PM2.5':
        df['PM2.5_diff1'] = df.groupby('station')[feat].transform(
            lambda x: x.shift(1).diff(1))
    else:
        df[f'{feat}_diff1'] = df.groupby('station')[feat].diff(1)
df['TEMP_DEWP_diff'] = df['TEMP']-df['DEWP']; df['TEMP_WSPM_int'] = df['TEMP']*df['WSPM']
for feat in ['PM2.5','NO2','CO']:
    for span in [6,12,24]:
        if feat == 'PM2.5':
            df[f'{feat}_ema{span}'] = df.groupby('station')[feat].transform(
                lambda x: x.shift(1).ewm(span=span, min_periods=1).mean())
        else:
            df[f'{feat}_ema{span}'] = df.groupby('station')[feat].transform(
                lambda x: x.ewm(span=span, min_periods=1).mean())
exclude = ['datetime','station']
num_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64','int64','int32']]
impute_cols = [c for c in num_cols if c != 'PM2.5']
imputer = KNNImputer(n_neighbors=5, weights='distance')
for station in df['station'].unique():
    mask = df['station']==station
    df.loc[mask, impute_cols] = imputer.fit_transform(df.loc[mask, impute_cols])
for col in ['PM10','SO2','NO2','CO','O3']:
    q01, q99 = df[col].quantile([0.01,0.99]); df[col] = df[col].clip(q01, q99)
df_final = df.dropna().reset_index(drop=True)
EXCLUDE = ['datetime','station','PM2.5','year']
FEATURE_COLS = [c for c in df_final.columns if c not in EXCLUDE]
assert len(FEATURE_COLS) == 100, f"Expected 100 features, got {len(FEATURE_COLS)}"

_chk = df_final[df_final['station']==ALL_STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

def get_xy(station):
    s = df_final[df_final['station']==station].sort_values('datetime').reset_index(drop=True)
    return s[FEATURE_COLS].values, s[TARGET_COL].values

BEST_PARAMS = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
def build_stacking():
    return StackingRegressor(estimators=[
        ('xgb', xgb.XGBRegressor(**BEST_PARAMS['XGBoost'], random_state=SEED,
                                 n_jobs=-1, verbosity=0, tree_method='hist')),
        ('lgb', lgb.LGBMRegressor(**BEST_PARAMS['LightGBM'], random_state=SEED,
                                  n_jobs=-1, verbose=-1)),
        ('cb',  cb.CatBoostRegressor(**BEST_PARAMS['CatBoost'], random_seed=SEED,
                                     verbose=0)),
    ], final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=-1)

RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['station'], prev['fold'], prev['noise_type'],
                        prev['noise_level'], prev['noise_seed']))

total = (len(ALL_STATIONS) * len(FOLDS_THIS_NOTEBOOK)
         * sum(len(seeds_for(nl)) for _, nl in CONDITIONS))
start = time.time(); done = len(RESULTS); stop_flag = False

for station in ALL_STATIONS:
    if stop_flag: break
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for fold in FOLDS_THIS_NOTEBOOK:
        if stop_flag: break
        tr_i, te_i = fold_splits[fold]
        yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
        y_tr_clean = np.clip(y[tr_i], yq01, yq99)
        for ntype, nl in CONDITIONS:
            if stop_flag: break
            for noise_seed in seeds_for(nl):
                if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                    stop_flag = True
                    break
                key = (station, fold, ntype, nl, noise_seed)
                if key in done_keys: continue
                combined_seed = noise_seed + fold + int(nl * 100)
                y_tr_noisy = (NOISE_FUNCS[ntype](y_tr_clean, nl, seed=combined_seed)
                              if nl > 0 else y_tr_clean.copy())
                t0 = time.time()
                m = build_stacking()
                m.fit(X[tr_i], y_tr_noisy)
                tt = time.time() - t0
                coefs = m.final_estimator_.coef_
                intercept = m.final_estimator_.intercept_
                pred_stack = np.maximum(m.predict(X[te_i]), 0)
                base_rmse = {}
                for name, est in zip(['xgb','lgb','cb'], m.estimators_):
                    bp = np.maximum(est.predict(X[te_i]), 0)
                    base_rmse[name] = np.sqrt(mean_squared_error(y[te_i], bp))
                RESULTS.append({
                    'station': station, 'fold': fold, 'noise_type': ntype,
                    'noise_level': nl, 'noise_seed': noise_seed,
                    'coef_xgb': coefs[0], 'coef_lgb': coefs[1], 'coef_cb': coefs[2],
                    'intercept': intercept, 'coef_sum': coefs.sum(),
                    'coef_l2_norm': np.sqrt((coefs**2).sum()),
                    'stacking_test_RMSE': np.sqrt(mean_squared_error(y[te_i], pred_stack)),
                    'stacking_test_R2': r2_score(y[te_i], pred_stack),
                    'xgb_test_RMSE': base_rmse['xgb'],
                    'lgb_test_RMSE': base_rmse['lgb'],
                    'cb_test_RMSE': base_rmse['cb'],
                    'train_time': tt,
                })
                done += 1
                del m; gc.collect()
                pd.DataFrame(RESULTS).to_csv(output_path, index=False)

pd.DataFrame(RESULTS).to_csv(output_path, index=False)

if not stop_flag:
    orig_path = None
    for dirname, _, filenames in os.walk('/kaggle/input'):
        for f in filenames:
            if f == ORIGINAL_B_FILE:
                orig_path = os.path.join(dirname, f)
                break
        if orig_path: break

    dfe = pd.DataFrame(RESULTS)
    if orig_path is None:
        dfa = dfe.copy()
    else:
        dfo = pd.read_csv(orig_path)
        common = [c for c in dfe.columns if c in dfo.columns]
        dfa = pd.concat([dfo[common], dfe[common]], ignore_index=True)
        dfa = dfa.drop_duplicates(
            subset=['station','fold','noise_type','noise_level','noise_seed'])
        dfa.to_csv(os.path.join(OUTPUT_DIR, '06_meta_learner_all_folds.csv'), index=False)

    tab_coef = (dfa.groupby(['noise_type','noise_level','fold'])
                [['coef_xgb','coef_lgb','coef_cb','coef_sum','coef_l2_norm','intercept']]
                .agg(['mean','std']).round(4))
    tab_coef.to_csv(os.path.join(OUTPUT_DIR, '06_coef_summary_by_fold.csv'))

    shift_rows = []
    for fold in sorted(dfa['fold'].unique()):
        base = (dfa[(dfa['noise_level']==0.0) & (dfa['fold']==fold)]
                .groupby('station')[['coef_xgb','coef_lgb','coef_cb','intercept']].mean())
        for ntype in ['gaussian','heteroscedastic','drift']:
            for nl in sorted(dfa[(dfa['noise_type']==ntype)
                                 & (dfa['noise_level']>0)]['noise_level'].unique()):
                cur = (dfa[(dfa['noise_type']==ntype) & (dfa['noise_level']==nl)
                           & (dfa['fold']==fold)]
                       .groupby('station')[['coef_xgb','coef_lgb','coef_cb','intercept']].mean())
                if len(cur) == 0: continue
                sh = (cur - base).mean()
                shift_rows.append({'fold':fold,'noise_type':ntype,'noise_level':nl,
                    'd_coef_xgb':round(sh['coef_xgb'],4),
                    'd_coef_lgb':round(sh['coef_lgb'],4),
                    'd_coef_cb':round(sh['coef_cb'],4),
                    'd_intercept':round(sh['intercept'],4)})
    pd.DataFrame(shift_rows).to_csv(
        os.path.join(OUTPUT_DIR, '06_coef_shift_vs_clean_by_fold.csv'), index=False)

    tab_int = (dfa[dfa['noise_type']=='drift']
               .groupby(['fold','noise_level'])['intercept']
               .agg(['mean','std']).round(4))
    tab_int.to_csv(os.path.join(OUTPUT_DIR, '06_drift_intercept_by_fold.csv'))

    tab_rmse = (dfa.groupby(['noise_type','noise_level','fold'])
                [['xgb_test_RMSE','lgb_test_RMSE','cb_test_RMSE','stacking_test_RMSE']]
                .mean().round(3))
    tab_rmse.to_csv(os.path.join(OUTPUT_DIR, '06_rmse_by_fold.csv'))

    tab_stab = (dfa.groupby(['noise_type','noise_level','fold'])
                [['coef_xgb','coef_lgb','coef_cb']].std().round(4))
    tab_stab.to_csv(os.path.join(OUTPUT_DIR, '06_coef_stability_by_fold.csv'))
