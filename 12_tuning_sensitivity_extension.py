import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, json, shutil, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
warnings.filterwarnings('ignore')

TIME_BUDGET_HOURS = 10.5
SEED = 42
np.random.seed(SEED)
N_FOLDS = 3
NOISE_LEVELS = [0.0, 0.30]
NOISE_SEED = 42
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '12_tuning_sensitivity_extension.csv'
ORIGINAL_FILE = '12_tuning_sensitivity.csv'
PARAMS_FILE = '12_tuned_params.json'
MERGED_FILE = '12_tuning_sensitivity_all.csv'
EXT_STATIONS = ['Changping', 'Gucheng', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu']
TUNE_STATIONS = ['Aotizhongxin', 'Dingling', 'Huairou']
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

TUNED_FALLBACK = {
  "Aotizhongxin": {
    "XGBoost": {"max_depth": 4, "learning_rate": 0.07238824953298653,
      "subsample": 0.756955640653389, "colsample_bytree": 0.6099665884000663,
      "reg_alpha": 1.220833879764511, "reg_lambda": 0.3218404030195047},
    "LightGBM": {"num_leaves": 112, "max_depth": 4,
      "learning_rate": 0.04102570290171192, "subsample": 0.803153151418065,
      "colsample_bytree": 0.8887781922242812, "reg_alpha": 0.0804024001931956,
      "reg_lambda": 1.9898879008542314},
    "CatBoost": {"depth": 4, "learning_rate": 0.19833479694839312,
      "l2_leaf_reg": 9.904746315407957,
      "bagging_temperature": 0.6986241127193165}},
  "Dingling": {
    "XGBoost": {"max_depth": 4, "learning_rate": 0.15242391728466367,
      "subsample": 0.7035119926400067, "colsample_bytree": 0.8650089137415928,
      "reg_alpha": 0.017654048052495083, "reg_lambda": 0.12030178871154672},
    "LightGBM": {"num_leaves": 178, "max_depth": 8,
      "learning_rate": 0.08341106432362087, "subsample": 0.608233797718321,
      "colsample_bytree": 0.9879639408647978, "reg_alpha": 2.1368329072358767,
      "reg_lambda": 0.0070689749506246055},
    "CatBoost": {"depth": 4, "learning_rate": 0.16227612224435553,
      "l2_leaf_reg": 9.703672748462024,
      "bagging_temperature": 0.6779243238325082}},
  "Huairou": {
    "XGBoost": {"max_depth": 4, "learning_rate": 0.047221591187584,
      "subsample": 0.9647666892871749, "colsample_bytree": 0.8758146404482569,
      "reg_alpha": 0.011724600390038682, "reg_lambda": 0.22054818214067096},
    "LightGBM": {"num_leaves": 121, "max_depth": 4,
      "learning_rate": 0.17384858845267387, "subsample": 0.7500704828802731,
      "colsample_bytree": 0.6033320433625883, "reg_alpha": 0.9884866272617194,
      "reg_lambda": 0.0013962100266000197},
    "CatBoost": {"depth": 5, "learning_rate": 0.19864485770391163,
      "l2_leaf_reg": 2.3381118359779567,
      "bagging_temperature": 0.7299070863610019}},
}
tuned_params = None
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f == PARAMS_FILE and tuned_params is None:
            with open(os.path.join(dirname, f)) as fh:
                tuned_params = json.load(fh)
if tuned_params is None:
    tuned_params = TUNED_FALLBACK
for st in TUNE_STATIONS:
    assert st in tuned_params, f"Missing tuned params for {st}"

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

_chk = df_final[df_final['station']==EXT_STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

def get_xy(station):
    s = df_final[df_final['station']==station].sort_values('datetime').reset_index(drop=True)
    return s[FEATURE_COLS].values, s[TARGET_COL].values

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
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['config'], prev['station'], prev['model'],
                        prev['noise_level'], prev['fold']))

total = len(CONFIG_PARAMS)*len(EXT_STATIONS)*5*len(NOISE_LEVELS)*N_FOLDS
start = time.time(); done = len(RESULTS); stop_flag = False

for station in EXT_STATIONS:
    if stop_flag: break
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X))
    for cfg_name, cfg in CONFIG_PARAMS.items():
        if stop_flag: break
        builders = make_builders(cfg)
        for model_name, builder in builders.items():
            for nl in NOISE_LEVELS:
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                        stop_flag = True
                        break
                    key = (cfg_name, station, model_name, nl, fold)
                    if key in done_keys: continue
                    y_tr_clean = clip_train_target(y[tr_i])
                    y_tr = inject_gaussian(y_tr_clean, nl,
                                           seed=NOISE_SEED + fold + int(nl*100))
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
                    pd.DataFrame(RESULTS).to_csv(output_path, index=False)
                if stop_flag: break
            if stop_flag: break

pd.DataFrame(RESULTS).to_csv(output_path, index=False)

if not stop_flag:
    orig_path = None
    for dirname, _, filenames in os.walk('/kaggle/input'):
        for f in filenames:
            if f == ORIGINAL_FILE:
                orig_path = os.path.join(dirname, f)
    if orig_path:
        df_orig = pd.read_csv(orig_path)
        merged = pd.concat([df_orig, pd.DataFrame(RESULTS)], ignore_index=True)
        dup = merged.duplicated(subset=['config','station','model',
                                        'noise_level','fold']).sum()
        assert dup == 0, f"MERGE ERROR: {dup} duplicate cells!"
        assert len(merged) == 1440, f"Expected 1440 rows, got {len(merged)}"
        assert merged['station'].nunique() == 12, \
            f"Expected 12 stations, got {merged['station'].nunique()}"
        merged.to_csv(os.path.join(OUTPUT_DIR, MERGED_FILE), index=False)
        dfe = merged
    else:
        dfe = pd.DataFrame(RESULTS)

    for nl in NOISE_LEVELS:
        tab = (dfe[dfe['noise_level']==nl]
               .groupby(['config','model'])['RMSE'].mean().unstack('model').round(3))
        tab.to_csv(os.path.join(OUTPUT_DIR, f'12_all_rmse_nl{int(nl*100)}.csv'))

    sv_rows = []
    nst = dfe['station'].nunique()
    for cfg in CONFIG_PARAMS:
        for nl in NOISE_LEVELS:
            d = dfe[(dfe['config']==cfg)&(dfe['noise_level']==nl)]
            s = d[d['model']=='Stacking']['RMSE'].mean()
            v = d[d['model']=='Voting']['RMSE'].mean()
            piv = d.groupby(['model','station'])['RMSE'].mean().unstack('model')
            wins = int((piv['Stacking'] < piv['Voting']).sum())
            sv_rows.append({'config':cfg,'noise_level':nl,
                            'Stacking_RMSE':round(s,3),'Voting_RMSE':round(v,3),
                            'delta':round(s-v,3),'stacking_wins':f"{wins}/{nst}"})
    pd.DataFrame(sv_rows).to_csv(
        os.path.join(OUTPUT_DIR, '12_all_stack_vs_vote.csv'), index=False)
