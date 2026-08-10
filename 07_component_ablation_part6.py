import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
warnings.filterwarnings('ignore')

PART = 6
TIME_BUDGET_HOURS = 10.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.0, 0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = f'07_component_ablation_part{PART}.csv'
STATION_PARTS = {
    1: ['Aotizhongxin', 'Changping'],
    2: ['Dingling', 'Dongsi'],
    3: ['Guanyuan', 'Gucheng'],
    4: ['Huairou', 'Nongzhanguan'],
    5: ['Shunyi', 'Tiantan'],
    6: ['Wanliu', 'Wanshouxigong'],
}
STATIONS = STATION_PARTS[PART]
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

def seeds_for(nl):
    """0% noise runs once — extra seeds would produce identical fits."""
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
    return s[FEATURE_COLS].values, s[TARGET_COL].values

BEST_PARAMS = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
def base_xgb(): return ('xgb', xgb.XGBRegressor(**BEST_PARAMS['XGBoost'],
    random_state=SEED, n_jobs=-1, verbosity=0, tree_method='hist'))
def base_lgb(): return ('lgb', lgb.LGBMRegressor(**BEST_PARAMS['LightGBM'],
    random_state=SEED, n_jobs=-1, verbose=-1))
def base_cb():  return ('cb', cb.CatBoostRegressor(**BEST_PARAMS['CatBoost'],
    random_seed=SEED, verbose=0))

CONFIGS = {
    'full_ridge':  ([base_xgb, base_lgb, base_cb], lambda: Ridge(alpha=1.0),
                    '3 bases + Ridge (control, = main Stacking)'),
    'drop_xgb':    ([base_lgb, base_cb],           lambda: Ridge(alpha=1.0),
                    'LGB+CB + Ridge'),
    'drop_lgb':    ([base_xgb, base_cb],           lambda: Ridge(alpha=1.0),
                    'XGB+CB + Ridge'),
    'drop_cb':     ([base_xgb, base_lgb],          lambda: Ridge(alpha=1.0),
                    'XGB+LGB + Ridge'),
    'meta_ols':    ([base_xgb, base_lgb, base_cb], lambda: LinearRegression(),
                    '3 bases + unregularized OLS meta'),
    'meta_nonneg': ([base_xgb, base_lgb, base_cb], lambda: LinearRegression(positive=True),
                    '3 bases + non-negative-constrained linear meta'),
    'meta_lasso':  ([base_xgb, base_lgb, base_cb], lambda: Lasso(alpha=1.0),
                    '3 bases + Lasso meta'),
    'meta_rf':     ([base_xgb, base_lgb, base_cb],
                    lambda: RandomForestRegressor(n_estimators=100, max_depth=6,
                                                  random_state=SEED, n_jobs=-1),
                    '3 bases + RandomForest meta (nonlinear)'),
}
def build_config(cfg_name):
    bases, meta_fn, _ = CONFIGS[cfg_name]
    return StackingRegressor(estimators=[b() for b in bases],
                             final_estimator=meta_fn(), cv=3, n_jobs=-1)

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['config'], prev['station'],
                        prev['noise_level'], prev['noise_seed'], prev['fold']))

total = (len(STATIONS) * len(CONFIGS) * N_FOLDS
         * sum(len(seeds_for(nl)) for nl in NOISE_LEVELS))
start = time.time(); done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for cfg_name in CONFIGS:
        if stop_flag: break
        for nl in NOISE_LEVELS:
            for noise_seed in seeds_for(nl):
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                        stop_flag = True
                        break
                    key = (cfg_name, station, nl, noise_seed, fold)
                    if key in done_keys: continue
                    yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
                    y_tr_clean = np.clip(y[tr_i], yq01, yq99)
                    combined_seed = noise_seed + fold + int(nl * 100)
                    y_tr = inject_gaussian(y_tr_clean, nl, seed=combined_seed)
                    t0 = time.time()
                    m = build_config(cfg_name)
                    m.fit(X[tr_i], y_tr)
                    tt = time.time() - t0
                    pred = np.maximum(m.predict(X[te_i]), 0)
                    met = calc_metrics(y[te_i], pred)
                    row = {'config':cfg_name,'n_bases':len(CONFIGS[cfg_name][0]),
                           'noise_level':nl,'noise_seed':noise_seed,
                           'station':station,'fold':fold,'cv_type':'temporal',
                           'RMSE':met['RMSE'],'MAE':met['MAE'],
                           'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt}
                    fe = m.final_estimator_
                    if hasattr(fe, 'coef_') and np.ndim(fe.coef_) == 1:
                        for i, est_name in enumerate([n for n, _ in m.estimators]):
                            row[f'coef_{est_name}'] = float(fe.coef_[i])
                        row['intercept'] = float(fe.intercept_)
                    RESULTS.append(row)
                    done += 1; del m; gc.collect()
                if stop_flag: break
            if stop_flag: break
        pd.DataFrame(RESULTS).to_csv(output_path, index=False)

pd.DataFrame(RESULTS).to_csv(output_path, index=False)

if not stop_flag:
    dfp = pd.DataFrame(RESULTS)

    tab_rmse = dfp.groupby(['noise_level','config'])['RMSE'].mean().unstack('config').round(3)
    tab_rmse.to_csv(os.path.join(OUTPUT_DIR, f'07_part{PART}_rmse_by_config.csv'))

    tab_delta = tab_rmse.sub(tab_rmse['full_ridge'], axis=0).round(3)
    tab_delta.to_csv(os.path.join(OUTPUT_DIR, f'07_part{PART}_delta_vs_full.csv'))

    tab_r2 = dfp.groupby(['noise_level','config'])['R2'].mean().unstack('config').round(4)
    tab_r2.to_csv(os.path.join(OUTPUT_DIR, f'07_part{PART}_r2_by_config.csv'))

    deg_rows = []
    for c in CONFIGS:
        r0 = dfp[(dfp['config']==c)&(dfp['noise_level']==0)]['RMSE'].mean()
        r3 = dfp[(dfp['config']==c)&(dfp['noise_level']==0.30)]['RMSE'].mean()
        pct = (r3-r0)/r0*100
        deg_rows.append({'config':c,'RMSE_clean':round(r0,3),
                         'RMSE_30pct':round(r3,3),'increase_pct':round(pct,2)})
    pd.DataFrame(deg_rows).to_csv(
        os.path.join(OUTPUT_DIR, f'07_part{PART}_degradation.csv'), index=False)

    coef_cols = [c for c in dfp.columns if c.startswith('coef_') or c == 'intercept']
    if coef_cols:
        tab_coef = (dfp.dropna(subset=coef_cols, how='all')
                    .groupby(['config','noise_level'])[coef_cols].mean().round(4))
        tab_coef.to_csv(os.path.join(OUTPUT_DIR, f'07_part{PART}_meta_coefficients.csv'))
