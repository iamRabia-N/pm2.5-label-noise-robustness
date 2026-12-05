import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import pandas as pd
import numpy as np
import time, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings('ignore')

SCRIPT_START = time.time()
MODEL_ORDER = ['MLP-Tabular', 'DLinear', 'BiLSTM']
SEQ_MODELS = ['BiLSTM', 'DLinear']
TIME_BUDGET_HOURS = 11.5
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_FOLDS = 3
NOISE_LEVELS = [0.0, 0.10, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = '10_external_seoul_dl.csv'
SEQ_LEN = 24
BATCH_SIZE = 512
DL_EPOCHS = 60
PATIENCE = 8
EVAL_STATIONS = list(range(101, 113))
POLLUTANTS = ['SO2', 'NO2', 'O3', 'CO', 'PM10', 'PM2.5']
ITEM = {1: 'SO2', 3: 'NO2', 5: 'CO', 6: 'O3', 8: 'PM10', 9: 'PM2.5'}
ROOT = '/kaggle/input/datasets/bappekim/air-pollution-in-seoul/AirPollutionSeoul/'
DATA_PATH = ROOT + 'Measurement_summary.csv'
INFO_PATH = ROOT + 'Original Data/Measurement_info.csv'

if DEVICE.type != 'cuda':
    raise RuntimeError("GPU required - set Accelerator to GPU T4 x1 and restart")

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

for c in POLLUTANTS:
    bad = (df[c] < 0) | df[f'{c}_status'].isna() | (df[f'{c}_status'] != 0)
    df.loc[bad, c] = np.nan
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

_chk = df_final[df_final['station']==EVAL_STATIONS[0]].head(5000)
_r1 = _chk['PM2.5_lag1'] + _chk['PM2.5_diff1']
_r2 = _chk['PM_ratio'] * (_chk['PM10'] + eps)
assert not np.allclose(_chk['PM2.5'], _r1), "LEAK: lag1+diff1 reconstructs target!"
assert not np.allclose(_chk['PM2.5'], _r2), "LEAK: PM_ratio*PM10 reconstructs target!"

DATA = {}
for st in EVAL_STATIONS:
    s = df_final[df_final['station']==st].sort_values('datetime').reset_index(drop=True)
    DATA[st] = (s[FEATURE_COLS].values, s[TARGET_COL].values)

class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, sl=SEQ_LEN):
        self.X, self.y = [], []
        for i in range(sl, len(X)):
            self.X.append(X[i - sl:i])
            self.y.append(y[i])
        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return torch.tensor(self.X[i]), torch.tensor(self.y[i])

class BiLSTM(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.lstm = nn.LSTM(nf, 128, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.fc = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
                                nn.Linear(64, 1))
    def forward(self, x):
        o, _ = self.lstm(x)
        w = torch.softmax(self.attn(o), dim=1)
        return self.fc(torch.sum(w * o, dim=1)).squeeze(-1)

class DLinear(nn.Module):
    def __init__(self, nf, seq_len=SEQ_LEN, kernel=13):
        super().__init__()
        self.kernel = kernel
        self.lin_trend = nn.Linear(seq_len, 1)
        self.lin_res = nn.Linear(seq_len, 1)
        self.channel_mix = nn.Linear(nf, 1)
    def forward(self, x):
        xt = x.permute(0, 2, 1)
        pad_l = (self.kernel - 1) // 2
        pad_r = self.kernel - 1 - pad_l
        trend = F.avg_pool1d(F.pad(xt, (pad_l, pad_r), mode='replicate'),
                             self.kernel, stride=1)
        res = xt - trend
        out = self.lin_trend(trend).squeeze(-1) + self.lin_res(res).squeeze(-1)
        return self.channel_mix(out).squeeze(-1)

class MLP_Tabular(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

MODEL_CLASSES = {'BiLSTM': BiLSTM, 'DLinear': DLinear, 'MLP-Tabular': MLP_Tabular}

def train_dl(model, tr_dl, val_dl, lr=1e-3):
    model = model.to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
    loss_fn = nn.HuberLoss(delta=1.0)
    best_loss, pat, best_st = float('inf'), 0, None
    for ep in range(DL_EPOCHS):
        model.train()
        for Xb, yb in tr_dl:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for Xb, yb in val_dl:
                vl += loss_fn(model(Xb.to(DEVICE)), yb.to(DEVICE)).item()
        vl /= len(val_dl)
        if vl < best_loss:
            best_loss = vl
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= PATIENCE: break
    model.load_state_dict(best_st)
    return model

def predict_dl(model, dl):
    model.eval(); preds = []
    with torch.no_grad():
        for Xb, _ in dl:
            preds.append(model(Xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(preds)

def loaders(model_name, Xtr_s, ytr, Xte_s, yte):
    if model_name in SEQ_MODELS:
        train_ds = SeqDataset(Xtr_s, ytr)
        test_ds = SeqDataset(Xte_s, yte)
        val_n = int(0.2 * len(train_ds))
        tr_sub = torch.utils.data.Subset(train_ds, list(range(len(train_ds) - val_n)))
        val_sub = torch.utils.data.Subset(
            train_ds, list(range(len(train_ds) - val_n, len(train_ds))))
        y_eval = test_ds.y
    else:
        val_n = int(0.2 * len(Xtr_s))
        tr_sub = TensorDataset(torch.tensor(Xtr_s[:-val_n], dtype=torch.float32),
                               torch.tensor(ytr[:-val_n], dtype=torch.float32))
        val_sub = TensorDataset(torch.tensor(Xtr_s[-val_n:], dtype=torch.float32),
                                torch.tensor(ytr[-val_n:], dtype=torch.float32))
        test_ds = TensorDataset(torch.tensor(Xte_s, dtype=torch.float32),
                                torch.zeros(len(Xte_s), dtype=torch.float32))
        y_eval = yte
    tr_dl = DataLoader(tr_sub, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=2, pin_memory=True,
                       drop_last=(len(tr_sub) % BATCH_SIZE == 1))
    val_dl = DataLoader(val_sub, batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    te_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    return tr_dl, val_dl, te_dl, y_eval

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

total = (len(MODEL_ORDER) * len(EVAL_STATIONS) * N_FOLDS
         * sum(len(seeds_for(nl)) for nl in NOISE_LEVELS))
done = len(RESULTS); stop_flag = False; failed = 0

for model_name in MODEL_ORDER:
    if stop_flag: break
    for station in EVAL_STATIONS:
        if stop_flag: break
        X_raw, y_raw = DATA[station]
        tscv = TimeSeriesSplit(n_splits=N_FOLDS)
        fold_splits = list(tscv.split(X_raw))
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
                    try:
                        scaler = StandardScaler()
                        Xtr_s = scaler.fit_transform(X_raw[tr_i])
                        Xte_s = scaler.transform(X_raw[te_i])
                        yq01, yq99 = np.quantile(y_raw[tr_i], [0.01, 0.99])
                        y_tr_clean = np.clip(y_raw[tr_i], yq01, yq99)
                        combined_seed = noise_seed + fold + int(nl * 100)
                        ytr_noisy = inject_gaussian(y_tr_clean, nl, seed=combined_seed)
                        if model_name == 'DLinear':
                            y_mu, y_sd = ytr_noisy.mean(), ytr_noisy.std() + 1e-8
                            ytr = (ytr_noisy - y_mu) / y_sd
                        else:
                            ytr = ytr_noisy
                        yte = y_raw[te_i]
                        tr_dl, val_dl, te_dl, y_eval = loaders(model_name, Xtr_s, ytr, Xte_s, yte)
                        model = MODEL_CLASSES[model_name](Xtr_s.shape[1])
                        t0 = time.time()
                        model = train_dl(model, tr_dl, val_dl)
                        tt = time.time() - t0
                        raw = predict_dl(model, te_dl)
                        if model_name == 'DLinear':
                            pred = np.maximum(raw * y_sd + y_mu, 0)
                        else:
                            pred = np.maximum(raw, 0)
                        met = calc_metrics(y_eval, pred)
                        RESULTS.append({'dataset':'Seoul','model':model_name,
                            'noise_level':nl,'noise_seed':noise_seed,
                            'station':station,'fold':fold,'cv_type':'temporal',
                            'RMSE':met['RMSE'],'MAE':met['MAE'],
                            'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                        done_keys.add(key)
                        done += 1
                        del model
                        torch.cuda.empty_cache(); gc.collect()
                        pd.DataFrame(RESULTS).to_csv(output_path, index=False)
                    except Exception as e:
                        failed += 1
                        continue

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
