import pandas as pd
import numpy as np
import os, time, json, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
N_TRIALS = 20
NOISE_LEVELS = [0.0, 0.30]
NOISE_SEED = 42
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
TUNE_STATIONS = ['Aotizhongxin', 'Dingling', 'Huairou']
EVAL_STATIONS = ['Aotizhongxin', 'Dingling', 'Dongsi',
                 'Guanyuan', 'Huairou', 'Wanshouxigong']
PARAMS_JSON = os.path.join(OUTPUT_DIR, '12_tuned_params.json')
TRIALS_CSV  = os.path.join(OUTPUT_DIR, '12_optuna_trials.csv')
RESULTS_CSV = os.path.join(OUTPUT_DIR, '12_tuning_sensitivity.csv')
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

def clip_train_target(y_tr):
    """v3: clip a TRAINING target using its own quantiles only."""
    q01, q99 = np.quantile(y_tr, [0.01, 0.99])
    return np.clip(y_tr, q01, q99)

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

_chk = df_final[df_final['station']==TUNE_STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

def get_xy(station):
    s = df_final[df_final['station']==station].sort_values('datetime').reset_index(drop=True)
    return s[FEATURE_COLS].values, s[TARGET_COL].values

def tune_one(model_name, X_tr, y_tr, X_val, y_val):
    y_tr_c = clip_train_target(y_tr)
    def objective(trial):
        if model_name == 'XGBoost':
            p = {'n_estimators': 500,
                 'max_depth': trial.suggest_int('max_depth', 4, 10),
                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                 'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                 'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
                 'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True)}
            m = xgb.XGBRegressor(**p, random_state=SEED, n_jobs=-1, verbosity=0, tree_method='hist')
        elif model_name == 'LightGBM':
            p = {'n_estimators': 500,
                 'num_leaves': trial.suggest_int('num_leaves', 30, 200),
                 'max_depth': trial.suggest_int('max_depth', 4, 10),
                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                 'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                 'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
                 'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True)}
            m = lgb.LGBMRegressor(**p, random_state=SEED, n_jobs=-1, verbose=-1)
        else:
            p = {'iterations': 500,
                 'depth': trial.suggest_int('depth', 4, 9),
                 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                 'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 10.0, log=True),
                 'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0)}
            m = cb.CatBoostRegressor(**p, random_seed=SEED, verbose=0)
        m.fit(X_tr, y_tr_c)
        rmse = np.sqrt(mean_squared_error(y_val, m.predict(X_val)))
        del m; gc.collect()
        return rmse
    study = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study.best_params, study.best_value, study.trials_dataframe()

tuned_params = {}
if os.path.exists(PARAMS_JSON):
    with open(PARAMS_JSON) as fh:
        tuned_params = json.load(fh)

all_trials = []
for station in TUNE_STATIONS:
    tuned_params.setdefault(station, {})
    X, y = get_xy(station)
    n = len(X)
    tr_end, val_end = int(0.6 * n), int(0.8 * n)
    X_tr, y_tr = X[:tr_end], y[:tr_end]
    X_val, y_val = X[tr_end:val_end], y[tr_end:val_end]
    for model_name in ['XGBoost', 'LightGBM', 'CatBoost']:
        if model_name in tuned_params[station]:
            continue
        best, best_rmse, trials_df = tune_one(model_name, X_tr, y_tr, X_val, y_val)
        tuned_params[station][model_name] = best
        trials_df['station'] = station; trials_df['model'] = model_name
        all_trials.append(trials_df)
        with open(PARAMS_JSON, 'w') as fh:
            json.dump(tuned_params, fh, indent=2)

if all_trials:
    pd.concat(all_trials, ignore_index=True).to_csv(TRIALS_CSV, index=False)

PAPER_FIXED = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
def complete(model_name, p):
    p = dict(p)
    if model_name == 'CatBoost': p.setdefault('iterations', 500)
    else: p.setdefault('n_estimators', 500)
    return p

CONFIG_PARAMS = {'paper_fixed': PAPER_FIXED}
for st in TUNE_STATIONS:
    CONFIG_PARAMS[f'tuned_{st}'] = {mn: complete(mn, tuned_params[st][mn])
                                    for mn in ['XGBoost', 'LightGBM', 'CatBoost']}

def make_builders(cfg):
    def bx(): return xgb.XGBRegressor(**cfg['XGBoost'], random_state=SEED, n_jobs=-1,
                                      verbosity=0, tree_method='hist')
    def bl(): return lgb.LGBMRegressor(**cfg['LightGBM'], random_state=SEED, n_jobs=-1, verbose=-1)
    def bc(): return cb.CatBoostRegressor(**cfg['CatBoost'], random_seed=SEED, verbose=0)
    def bs(): return StackingRegressor(estimators=[('xgb',bx()),('lgb',bl()),('cb',bc())],
                                       final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=-1)
    def bv(): return VotingRegressor(estimators=[('xgb',bx()),('lgb',bl()),('cb',bc())], n_jobs=-1)
    return {'XGBoost':bx,'LightGBM':bl,'CatBoost':bc,'Stacking':bs,'Voting':bv}

RESULTS, done_keys = [], set()
if os.path.exists(RESULTS_CSV):
    prev = pd.read_csv(RESULTS_CSV)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['config'], prev['station'], prev['model'],
                        prev['noise_level'], prev['fold']))

total = len(CONFIG_PARAMS)*len(EVAL_STATIONS)*5*len(NOISE_LEVELS)*N_FOLDS
start = time.time(); done = len(RESULTS)

for station in EVAL_STATIONS:
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for cfg_name, cfg in CONFIG_PARAMS.items():
        builders = make_builders(cfg)
        for model_name, builder in builders.items():
            for nl in NOISE_LEVELS:
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    key = (cfg_name, station, model_name, nl, fold)
                    if key in done_keys: continue
                    y_tr_clean = clip_train_target(y[tr_i])
                    y_tr = inject_gaussian(y_tr_clean, nl, seed=NOISE_SEED + fold + int(nl*100))
                    t0 = time.time()
                    m = builder(); m.fit(X[tr_i], y_tr)
                    tt = time.time() - t0
                    pred = np.maximum(m.predict(X[te_i]), 0)
                    met = calc_metrics(y[te_i], pred)
                    RESULTS.append({'config':cfg_name,'station':station,'model':model_name,
                        'noise_level':nl,'fold':fold,'cv_type':'temporal',
                        'RMSE':met['RMSE'],'MAE':met['MAE'],'R2':met['R2'],
                        'MAPE':met['MAPE'],'train_time':tt})
                    done += 1; del m; gc.collect()
        pd.DataFrame(RESULTS).to_csv(RESULTS_CSV, index=False)
