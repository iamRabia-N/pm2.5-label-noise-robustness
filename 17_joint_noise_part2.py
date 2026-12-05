import pandas as pd
import numpy as np
import os, time, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
warnings.filterwarnings('ignore')
assert xgb.__version__ == '3.2.0', f"Wrong software: xgboost {xgb.__version__}, expected 3.2.0"

SCRIPT_START = time.time()
PART = 2
TIME_BUDGET_HOURS = 11.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = f'17_joint_noise_part{PART}.csv'
STATION_PARTS = {
    1: ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi', 'Guanyuan', 'Gucheng'],
    2: ['Huairou', 'Nongzhanguan', 'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong'],
}
STATIONS = STATION_PARTS[PART]
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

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
pm10_lag1_raw = df.groupby('station')['PM10'].shift(1).copy()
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
kept_index = df.dropna().index
df_final = df.loc[kept_index].reset_index(drop=True)
pm10_l1_all = pm10_lag1_raw.loc[kept_index].reset_index(drop=True)
EXCLUDE = ['datetime','station','PM2.5','year']
FEATURE_COLS = [c for c in df_final.columns if c not in EXCLUDE]
assert len(FEATURE_COLS) == 100, f"Expected 100 features, got {len(FEATURE_COLS)}"

_chk = df_final[df_final['station']==STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

PM_COLS = (['PM_ratio'] + [f'PM2.5_lag{l}' for l in [1,3,6,12,24]]
           + [f'PM2.5_r{k}{w}' for w in [6,12,24] for k in ['mean','std']]
           + ['PM2.5_diff1'] + [f'PM2.5_ema{s}' for s in [6,12,24]])
assert len(PM_COLS) == 16 and all(c in FEATURE_COLS for c in PM_COLS)
PM_IDX = [FEATURE_COLS.index(c) for c in PM_COLS]

def pm25_features(yv, pm10_l1):
    s = pd.Series(np.asarray(yv, dtype=float))
    p = pd.Series(np.asarray(pm10_l1, dtype=float))
    out = {'PM_ratio': s.shift(1) / (p + eps)}
    for lag in [1,3,6,12,24]:
        out[f'PM2.5_lag{lag}'] = s.shift(lag)
    for w in [6,12,24]:
        out[f'PM2.5_rmean{w}'] = s.shift(1).rolling(w, min_periods=1).mean()
        out[f'PM2.5_rstd{w}'] = s.shift(1).rolling(w, min_periods=1).std()
    out['PM2.5_diff1'] = s.shift(1).diff(1)
    for span in [6,12,24]:
        out[f'PM2.5_ema{span}'] = s.shift(1).ewm(span=span, min_periods=1).mean()
    return pd.DataFrame(out)[PM_COLS].values

def get_station(station):
    s = df_final[df_final['station']==station].sort_values('datetime')
    order = s.index.values
    X = s[FEATURE_COLS].values.astype(float)
    y = s[TARGET_COL].values.astype(float)
    return X, y, pm10_l1_all.values[order]

BEST_PARAMS = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
def build_xgb(): return xgb.XGBRegressor(**BEST_PARAMS['XGBoost'], random_state=SEED, n_jobs=-1, verbosity=0, tree_method='hist')
def build_lgb(): return lgb.LGBMRegressor(**BEST_PARAMS['LightGBM'], random_state=SEED, n_jobs=-1, verbose=-1)
def build_cb():  return cb.CatBoostRegressor(**BEST_PARAMS['CatBoost'], random_seed=SEED, verbose=0)
def build_stacking():
    return StackingRegressor(estimators=[('xgb',build_xgb()),('lgb',build_lgb()),('cb',build_cb())],
                             final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=-1)
def build_voting():
    return VotingRegressor(estimators=[('xgb',build_xgb()),('lgb',build_lgb()),('cb',build_cb())], n_jobs=-1)
MODEL_BUILDERS = {'XGBoost':build_xgb,'LightGBM':build_lgb,'CatBoost':build_cb,
                  'Stacking':build_stacking,'Voting':build_voting}

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
cands = [output_path] if os.path.exists(output_path) else []
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f == OUTPUT_FILE:
            cands.append(os.path.join(dirname, f))
RESULTS, done_keys, best = [], set(), None
for p in cands:
    try:
        d = pd.read_csv(p)
    except Exception:
        continue
    if best is None or len(d) > len(best):
        best, best_path = d, p
if best is not None and len(best) > 0:
    RESULTS = best.to_dict('records')
    done_keys = set(zip(best['station'], best['model'], best['noise_level'],
                        best['noise_seed'], best['fold']))
    pd.DataFrame(RESULTS).to_csv(output_path, index=False)

total = len(STATIONS)*len(MODEL_BUILDERS)*N_FOLDS*len(NOISE_LEVELS)*len(NOISE_SEEDS)
done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    X, y, pm10_l1 = get_station(station)
    n = len(y)
    pre = pm25_features(y, pm10_l1)
    M = np.isnan(pre)
    Xc = X[:, PM_IDX]
    assert np.allclose(pre[~M], Xc[~M], rtol=1e-10, atol=1e-8), \
        f"{station}: PM2.5 feature recompute does not match the pipeline"
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for nl in NOISE_LEVELS:
        if stop_flag: break
        for noise_seed in NOISE_SEEDS:
            if stop_flag: break
            for fold, (tr_i, te_i) in enumerate(fold_splits):
                if stop_flag: break
                pending = [mn for mn in MODEL_BUILDERS
                           if (station, mn, nl, noise_seed, fold) not in done_keys]
                if not pending: continue
                yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
                y_tr_clean = np.clip(y[tr_i], yq01, yq99)
                combined_seed = noise_seed + fold + int(nl * 100)
                rng = np.random.RandomState(combined_seed)
                sd = nl * y_tr_clean.std()
                e_tr = rng.normal(0, sd, len(tr_i))
                e_te = rng.normal(0, sd, len(te_i))
                y_tr_noisy = np.maximum(y_tr_clean + e_tr, 0)
                assert np.array_equal(y_tr_noisy,
                                      inject_gaussian(y_tr_clean, nl, combined_seed)), \
                    "Training labels differ from the main experiment"
                e_full = np.zeros(n)
                e_full[tr_i] = e_tr; e_full[te_i] = e_te
                y_sensor = np.maximum(y + e_full, 0)
                Xj = X.copy()
                Xj[:, PM_IDX] = np.where(M, Xc, pm25_features(y_sensor, pm10_l1))
                assert not np.isnan(Xj[tr_i]).any() and not np.isnan(Xj[te_i]).any()
                for model_name in pending:
                    if (time.time() - SCRIPT_START)/3600 > TIME_BUDGET_HOURS:
                        stop_flag = True
                        break
                    t0 = time.time()
                    m = MODEL_BUILDERS[model_name](); m.fit(Xj[tr_i], y_tr_noisy)
                    tt = time.time() - t0
                    pred = np.maximum(m.predict(Xj[te_i]), 0)
                    met = calc_metrics(y[te_i], pred)
                    RESULTS.append({'model':model_name,'noise_level':nl,
                        'noise_seed':noise_seed,'station':station,'fold':fold,
                        'cv_type':'temporal','RMSE':met['RMSE'],'MAE':met['MAE'],
                        'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt,
                        'noise_type':'joint'})
                    done_keys.add((station, model_name, nl, noise_seed, fold))
                    done += 1; del m; gc.collect()
                    pd.DataFrame(RESULTS).to_csv(output_path, index=False)

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
