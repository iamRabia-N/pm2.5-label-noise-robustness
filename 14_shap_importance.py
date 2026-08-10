import pandas as pd
import numpy as np
import os, time, warnings, gc
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit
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
NOISE_LEVELS = [0.0, 0.30]
NOISE_SEED = 42
SHAP_SAMPLE = 2000
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '14_shap_importance.csv'
ALL_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi',
                'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan',
                'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

def inject_gaussian(y, level, seed):
    if level == 0.0: return y.copy()
    rng = np.random.RandomState(seed)
    return np.maximum(y + rng.normal(0, level * y.std(), len(y)), 0)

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

def categorize(name):
    if '_lag' in name: return 'lag'
    if '_rmean' in name or '_rstd' in name: return 'rolling'
    if '_ema' in name: return 'ema'
    if '_diff1' in name: return 'diff'
    if name in ['PM_ratio','NO2_O3_ratio','CO_NO2_ratio']: return 'ratios'
    if name in ['hour','month','day_of_week','is_weekend','hour_sin','hour_cos',
                'month_sin','month_cos','season']: return 'temporal'
    if name in ['TEMP_DEWP_diff','TEMP_WSPM_int']: return 'interactions'
    return 'base'

BEST_PARAMS = {
    'XGBoost': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                'colsample_bytree':0.8,'reg_alpha':0.1,'reg_lambda':1.0},
    'LightGBM': {'n_estimators':500,'max_depth':7,'learning_rate':0.05,'subsample':0.8,
                 'colsample_bytree':0.8,'num_leaves':100,'reg_alpha':0.1,'reg_lambda':1.0},
    'CatBoost': {'iterations':500,'depth':7,'learning_rate':0.05,'l2_leaf_reg':1.0}
}
MODEL_BUILDERS = {
    'XGBoost': lambda: xgb.XGBRegressor(**BEST_PARAMS['XGBoost'], random_state=SEED,
                                        n_jobs=-1, verbosity=0, tree_method='hist'),
    'LightGBM': lambda: lgb.LGBMRegressor(**BEST_PARAMS['LightGBM'], random_state=SEED,
                                          n_jobs=-1, verbose=-1),
    'CatBoost': lambda: cb.CatBoostRegressor(**BEST_PARAMS['CatBoost'], random_seed=SEED,
                                             verbose=0),
}

def native_shap(model_name, m, Xs):
    """Exact tree-SHAP via each library's native implementation.
    Returns (n_samples, n_features) after dropping the bias column."""
    if model_name == 'XGBoost':
        contribs = m.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)
    elif model_name == 'LightGBM':
        contribs = m.predict(Xs, pred_contrib=True)
    else:
        contribs = m.get_feature_importance(cb.Pool(Xs), type='ShapValues')
    contribs = np.asarray(contribs)
    assert contribs.shape[1] == len(FEATURE_COLS) + 1, \
        f"{model_name}: unexpected SHAP shape {contribs.shape}"
    return contribs[:, :-1]

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['station'], prev['model'], prev['noise_level']))
    done_keys = {(s, m, nl) for s, m, nl in done_keys}

total = len(ALL_STATIONS) * len(MODEL_BUILDERS) * len(NOISE_LEVELS)
start = time.time(); done_combos = len(done_keys); stop_flag = False

fold = N_FOLDS - 1
for station in ALL_STATIONS:
    if stop_flag: break
    X, y = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    tr_i, te_i = list(tscv.split(X))[-1]
    yq01, yq99 = np.quantile(y[tr_i], [0.01, 0.99])
    y_tr_clean = np.clip(y[tr_i], yq01, yq99)
    rng = np.random.RandomState(SEED)
    shap_idx = rng.choice(len(te_i), size=min(SHAP_SAMPLE, len(te_i)), replace=False)
    X_shap = X[te_i][shap_idx]
    for model_name, builder in MODEL_BUILDERS.items():
        for nl in NOISE_LEVELS:
            if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                stop_flag = True
                break
            if (station, model_name, nl) in done_keys: continue
            combined_seed = NOISE_SEED + fold + int(nl * 100)
            y_tr = inject_gaussian(y_tr_clean, nl, seed=combined_seed)
            m = builder(); m.fit(X[tr_i], y_tr)
            pred = np.maximum(m.predict(X[te_i]), 0)
            rmse = np.sqrt(mean_squared_error(y[te_i], pred))
            r2 = r2_score(y[te_i], pred)

            shap_vals = native_shap(model_name, m, X_shap)
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)
            gain = np.asarray(m.feature_importances_, dtype=float)
            gain = gain / gain.sum() if gain.sum() > 0 else gain

            for fi, fname in enumerate(FEATURE_COLS):
                RESULTS.append({'station': station, 'model': model_name,
                    'noise_level': nl, 'feature': fname,
                    'category': categorize(fname),
                    'mean_abs_shap': mean_abs_shap[fi],
                    'gain_importance': gain[fi],
                    'test_RMSE': round(rmse, 3), 'test_R2': round(r2, 4)})
            done_combos += 1
            del m; gc.collect()
            pd.DataFrame(RESULTS).to_csv(output_path, index=False)
        if stop_flag: break

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
dfl = pd.DataFrame(RESULTS)

if not stop_flag:
    top = (dfl[dfl['noise_level']==0.0].groupby(['feature','category'])
           ['mean_abs_shap'].mean().sort_values(ascending=False).head(20).round(4))
    top.to_csv(os.path.join(OUTPUT_DIR, '14_shap_top20_clean.csv'))

    cat = (dfl.groupby(['noise_level','category'])['mean_abs_shap'].sum()
           .groupby(level=0).apply(lambda s: 100*s/s.sum())
           .unstack('category').round(2))
    cat.to_csv(os.path.join(OUTPUT_DIR, '14_shap_category_share.csv'))
