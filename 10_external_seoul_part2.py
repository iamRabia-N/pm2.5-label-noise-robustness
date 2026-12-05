import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, warnings, gc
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
NOISE_LEVELS = [0.0, 0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = f'10_external_seoul_part{PART}.csv'
STATION_PARTS = {1: [101, 102, 103, 104, 105, 106],
                 2: [107, 108, 109, 110, 111, 112]}
STATIONS = STATION_PARTS[PART]
EVAL_STATIONS = list(range(101, 113))
POLLUTANTS = ['SO2', 'NO2', 'O3', 'CO', 'PM10', 'PM2.5']
ITEM = {1: 'SO2', 3: 'NO2', 5: 'CO', 6: 'O3', 8: 'PM10', 9: 'PM2.5'}
ROOT = '/kaggle/input/datasets/bappekim/air-pollution-in-seoul/AirPollutionSeoul/'
DATA_PATH = ROOT + 'Measurement_summary.csv'
INFO_PATH = ROOT + 'Original Data/Measurement_info.csv'

def seeds_for(nl):
    return [42] if nl == 0.0 else NOISE_SEEDS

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

df = pd.read_csv(DATA_PATH)
df = df.rename(columns={'Measurement date': 'datetime', 'Station code': 'station'})
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.drop(columns=['Address', 'Latitude', 'Longitude'])
n_rows_raw = len(df)

info = pd.read_csv(INFO_PATH)
info = info.rename(columns={'Measurement date': 'datetime', 'Station code': 'station'})
info['datetime'] = pd.to_datetime(info['datetime'])
assert set(info['Item code'].unique()) == set(ITEM), "Unexpected item codes"
status = (info.pivot_table(index=['datetime', 'station'], columns='Item code',
                           values='Instrument status', aggfunc='max')
              .rename(columns=ITEM))
status.columns = [f'{c}_status' for c in status.columns]
status = status.reset_index()
v9 = (info[info['Item code'] == 9].groupby(['datetime', 'station'])['Average value']
      .first().rename('PM2.5_info').reset_index())
df = df.merge(status, on=['datetime', 'station'], how='left') \
       .merge(v9, on=['datetime', 'station'], how='left')
assert len(df) == n_rows_raw, "Merge changed the row count"
del info; gc.collect()

miss = df['PM2.5_status'].isna().mean()
both = df['PM2.5_info'].notna().values
match = np.isclose(df['PM2.5'].values[both], df['PM2.5_info'].values[both]).mean()
assert miss < 0.001, "Instrument status missing for too many rows"
assert match > 0.999, "Summary values do not match the info file"

ev = df['station'].isin(EVAL_STATIONS)
cnt = []
for c in POLLUTANTS:
    neg = df[c] < 0
    flag = df[f'{c}_status'].isna() | (df[f'{c}_status'] != 0)
    bad = neg | flag
    cnt.append({'pollutant': c,
                'negative_all25': int(neg.sum()),
                'status_not_normal_all25': int(flag.sum()),
                'removed_all25': int(bad.sum()),
                'negative_eval12': int((neg & ev).sum()),
                'status_not_normal_eval12': int((flag & ev).sum()),
                'removed_eval12': int((bad & ev).sum())})
    df.loc[bad, c] = np.nan
df_cnt = pd.DataFrame(cnt)
df_cnt.to_csv(os.path.join(OUTPUT_DIR, f'10_seoul_clean_counts_part{PART}.csv'), index=False)
df = df.drop(columns=[f'{c}_status' for c in POLLUTANTS] + ['PM2.5_info'])

df = df.dropna(subset=['PM2.5']).copy()
df = df.sort_values(['station', 'datetime']).reset_index(drop=True)
assert df[df['station'].isin(EVAL_STATIONS)]['PM2.5'].max() <= 300, \
    "Fault readings remain in PM2.5"

df['hour'] = df['datetime'].dt.hour; df['month'] = df['datetime'].dt.month
df['day_of_week'] = df['datetime'].dt.dayofweek
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['hour_sin'] = np.sin(2*np.pi*df['hour']/24); df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
df['month_sin'] = np.sin(2*np.pi*df['month']/12); df['month_cos'] = np.cos(2*np.pi*df['month']/12)
df['season'] = df['month'].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})
eps = 1e-8
GAS_FLOOR = 0.001
df['PM_ratio'] = df.groupby('station')['PM2.5'].shift(1) / \
                 (df.groupby('station')['PM10'].shift(1) + eps)
df['NO2_O3_ratio'] = df['NO2']/np.maximum(df['O3'], GAS_FLOOR)
df['CO_NO2_ratio'] = df['CO']/np.maximum(df['NO2'], GAS_FLOOR)
for feat in ['PM2.5','PM10','NO2','CO','O3','SO2']:
    for lag in [1,3,6,12,24]:
        df[f'{feat}_lag{lag}'] = df.groupby('station')[feat].shift(lag)
for feat in ['PM2.5','PM10','NO2','CO','SO2']:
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
for feat in ['PM2.5','PM10','CO','O3']:
    if feat == 'PM2.5':
        df['PM2.5_diff1'] = df.groupby('station')[feat].transform(
            lambda x: x.shift(1).diff(1))
    else:
        df[f'{feat}_diff1'] = df.groupby('station')[feat].diff(1)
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
EXCLUDE = ['datetime','station','PM2.5']
FEATURE_COLS = [c for c in df_final.columns if c not in EXCLUDE]
assert len(FEATURE_COLS) == 90, f"Expected 90 features, got {len(FEATURE_COLS)}"

_chk = df_final[df_final['station']==STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

rows_st = (df_final[df_final['station'].isin(EVAL_STATIONS)].groupby('station')['PM2.5']
           .agg(rows='count', mean='mean', max='max').round(1))
rows_st.to_csv(os.path.join(OUTPUT_DIR, f'10_seoul_clean_station_rows_part{PART}.csv'))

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

total = (len(STATIONS) * len(MODEL_BUILDERS) * N_FOLDS
         * sum(len(seeds_for(nl)) for nl in NOISE_LEVELS))
done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for model_name, builder in MODEL_BUILDERS.items():
        if stop_flag: break
        for nl in NOISE_LEVELS:
            if stop_flag: break
            for noise_seed in seeds_for(nl):
                if stop_flag: break
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    if (time.time() - SCRIPT_START)/3600 > TIME_BUDGET_HOURS:
                        stop_flag = True
                        break
                    key = (station, model_name, nl, noise_seed, fold)
                    if key in done_keys: continue
                    yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
                    y_tr_clean = np.clip(y[tr_i], yq01, yq99)
                    combined_seed = noise_seed + fold + int(nl * 100)
                    y_tr = inject_gaussian(y_tr_clean, nl, seed=combined_seed)
                    t0 = time.time()
                    m = builder(); m.fit(X[tr_i], y_tr)
                    tt = time.time() - t0
                    pred = np.maximum(m.predict(X[te_i]), 0)
                    met = calc_metrics(y[te_i], pred)
                    RESULTS.append({'dataset':'Seoul','model':model_name,
                        'noise_level':nl,'noise_seed':noise_seed,
                        'station':station,'fold':fold,'cv_type':'temporal',
                        'RMSE':met['RMSE'],'MAE':met['MAE'],
                        'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                    done_keys.add(key)
                    done += 1; del m; gc.collect()
                    pd.DataFrame(RESULTS).to_csv(output_path, index=False)

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
