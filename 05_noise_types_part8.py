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

PART = 4
TIME_BUDGET_HOURS = 10.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
NOISE_TYPES = ['calibration_bias', 'seasonal', 'missing_bursts']
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '05_noise_types_part8.csv'
STATION_PARTS = {
    1: ['Aotizhongxin', 'Changping', 'Dingling'],
    2: ['Dongsi', 'Guanyuan', 'Gucheng'],
    3: ['Huairou', 'Nongzhanguan', 'Shunyi'],
    4: ['Tiantan', 'Wanliu', 'Wanshouxigong'],
}
STATIONS = STATION_PARTS[PART]
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

def seeds_for(ntype):
    """calibration_bias is deterministic — extra seeds would be identical."""
    return [42] if ntype == 'calibration_bias' else NOISE_SEEDS

def inject_bias(y, months, level, seed):
    """Constant additive calibration offset; seed unused (deterministic)."""
    return np.maximum(y + level * y.std(), 0)

def inject_seasonal(y, months, level, seed):
    """Gaussian noise, std annually modulated: winter x2, summer x0.5."""
    rng = np.random.RandomState(seed)
    mult = np.where(np.isin(months, [12, 1, 2]), 2.0,
           np.where(np.isin(months, [6, 7, 8]), 0.5, 1.0))
    return np.maximum(y + rng.normal(0, 1, len(y)) * (level * y.std() * mult), 0)

def burst_keep_mask(n, level, seed):
    """Delete contiguous 24-72 row blocks until `level` fraction removed.
    Returns boolean KEEP mask."""
    rng = np.random.RandomState(seed)
    target = int(level * n)
    removed = np.zeros(n, dtype=bool)
    guard = 0
    while removed.sum() < target and guard < 100000:
        L = int(rng.randint(24, 73))
        s0 = int(rng.randint(0, n - L))
        removed[s0:s0 + L] = True
        guard += 1
    return ~removed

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

_chk = df_final[df_final['station']==STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

def get_xy(station):
    s = df_final[df_final['station']==station].sort_values('datetime').reset_index(drop=True)
    return s[FEATURE_COLS].values, s[TARGET_COL].values, s['month'].values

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
RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['station'], prev['model'], prev['noise_type'],
                        prev['noise_level'], prev['noise_seed'], prev['fold']))

total = (len(STATIONS) * len(MODEL_BUILDERS) * len(NOISE_LEVELS) * N_FOLDS
         * sum(len(seeds_for(t)) for t in NOISE_TYPES))
start = time.time(); done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    X, y, months = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for model_name, builder in MODEL_BUILDERS.items():
        if stop_flag: break
        for ntype in NOISE_TYPES:
            for nl in NOISE_LEVELS:
                for noise_seed in seeds_for(ntype):
                    for fold, (tr_i, te_i) in enumerate(fold_splits):
                        if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                            stop_flag = True
                            break
                        key = (station, model_name, ntype, nl, noise_seed, fold)
                        if key in done_keys: continue
                        yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
                        y_tr_clean = np.clip(y[tr_i], yq01, yq99)
                        combined_seed = noise_seed + fold + int(nl * 100)
                        if ntype == 'missing_bursts':
                            keep = burst_keep_mask(len(tr_i), nl, combined_seed)
                            Xtr_use = X[tr_i][keep]
                            y_tr_use = y_tr_clean[keep]
                            kept_frac = keep.mean()
                        elif ntype == 'calibration_bias':
                            Xtr_use = X[tr_i]
                            y_tr_use = inject_bias(y_tr_clean, months[tr_i],
                                                   nl, combined_seed)
                            kept_frac = 1.0
                        else:
                            Xtr_use = X[tr_i]
                            y_tr_use = inject_seasonal(y_tr_clean, months[tr_i],
                                                       nl, combined_seed)
                            kept_frac = 1.0
                        t0 = time.time()
                        m = builder(); m.fit(Xtr_use, y_tr_use)
                        tt = time.time() - t0
                        pred = np.maximum(m.predict(X[te_i]), 0)
                        met = calc_metrics(y[te_i], pred)
                        RESULTS.append({'model':model_name,'noise_type':ntype,
                            'noise_level':nl,'noise_seed':noise_seed,
                            'station':station,'fold':fold,'cv_type':'temporal',
                            'train_kept_frac':round(kept_frac,4),
                            'RMSE':met['RMSE'],'MAE':met['MAE'],
                            'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                        done += 1; del m; gc.collect()
                    if stop_flag: break
                if stop_flag: break
            if stop_flag: break
        pd.DataFrame(RESULTS).to_csv(output_path, index=False)

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
