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

SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.0, 0.30]
NOISE_SEED = 42
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
RESULTS_CSV = os.path.join(OUTPUT_DIR, '11_pipeline_audit_part1.csv')
STATIONS = ['Aotizhongxin', 'Dingling', 'Dongsi', 'Guanyuan', 'Huairou', 'Wanshouxigong']
CLIP_COLS = ['PM10', 'SO2', 'NO2', 'CO', 'O3']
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

check_station = 'Aotizhongxin'
s_full = df_raw[df_raw['station'] == check_station].reset_index(drop=True)
cut = int(0.7 * len(s_full))
f_full = engineer(s_full)
f_trunc = engineer(s_full.iloc[:cut].reset_index(drop=True))
feat_cols_check = [c for c in f_full.columns if c not in EXCLUDE and
                   f_full[c].dtype in ['float64', 'int64', 'int32']]
a = f_full.loc[:cut-1, feat_cols_check].to_numpy(dtype=float)
b = f_trunc.loc[:cut-1, feat_cols_check].to_numpy(dtype=float)
identical = np.allclose(a, b, equal_nan=True)
assert identical, "CAUSALITY VIOLATED - a feature uses future information"

_chk = f_full.dropna(subset=['PM2.5_lag1','PM2.5_diff1','PM_ratio','PM10']).head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
rec1 = np.allclose(_chk['PM2.5'], _r1)
rec2 = np.allclose(_chk['PM2.5'], _r2)
assert not rec1, "LEAK: lag1+diff1 reconstructs target!"
assert not rec2, "LEAK: PM_ratio*PM10 reconstructs target!"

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

RESULTS, done_keys = [], set()
if os.path.exists(RESULTS_CSV):
    prev = pd.read_csv(RESULTS_CSV)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['pipeline'], prev['station'], prev['model'],
                        prev['noise_level'], prev['fold']))

total = 2 * len(STATIONS) * len(MODEL_BUILDERS) * len(NOISE_LEVELS) * N_FOLDS
start = time.time(); done = len(RESULTS)

for station in STATIONS:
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
        for model_name, builder in MODEL_BUILDERS.items():
            for nl in NOISE_LEVELS:
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    key = (pipeline, station, model_name, nl, fold)
                    if key in done_keys: continue
                    if pipeline == 'full_series':
                        Xtr, Xte = X_A[tr_i], X_A[te_i]
                        ytr_clean = y_A_train_source[tr_i]
                    else:
                        Xtr, Xte, ytr_clean = fold_data_B[fold]
                    y_tr = inject_gaussian(ytr_clean, nl, seed=NOISE_SEED + fold + int(nl*100))
                    t0 = time.time()
                    m = builder(); m.fit(Xtr, y_tr)
                    tt = time.time() - t0
                    pred = np.maximum(m.predict(Xte), 0)
                    met = calc_metrics(y_all[te_i], pred)
                    RESULTS.append({'pipeline':pipeline,'station':station,
                        'model':model_name,'noise_level':nl,'fold':fold,
                        'cv_type':'temporal','RMSE':met['RMSE'],'MAE':met['MAE'],
                        'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                    done += 1; del m; gc.collect()
            pd.DataFrame(RESULTS).to_csv(RESULTS_CSV, index=False)
