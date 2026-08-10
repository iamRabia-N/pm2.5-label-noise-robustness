import pandas as pd
import numpy as np
import os, time, warnings, gc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
warnings.filterwarnings('ignore')

PART = 2
TIME_BUDGET_HOURS = 8.5
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_FOLDS = 3
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
NOISE_SEEDS = [42, 123, 456]
TARGET_COL = 'PM2.5'
OUTPUT_DIR = '/kaggle/working/'
OUTPUT_FILE = f'02_main_dl_part{PART}.csv'
SEQ_LEN = 24
BATCH_SIZE = 512
DL_EPOCHS = 60
PATIENCE = 8
STATION_PARTS = {
    1: ['Aotizhongxin', 'Changping', 'Dingling'],
    2: ['Dongsi', 'Guanyuan', 'Gucheng'],
    3: ['Huairou', 'Nongzhanguan', 'Shunyi'],
    4: ['Tiantan', 'Wanliu', 'Wanshouxigong'],
}
STATIONS = STATION_PARTS[PART]
DATA_DIR = '/kaggle/input/datasets/sid321axn/beijing-multisite-airquality-data-set/'

if DEVICE.type != 'cuda':
    raise RuntimeError("GPU required - set Accelerator to GPU T4 x1 and restart")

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
df = df[df['station'].isin(STATIONS)].copy()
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

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x.reshape(x.size(0), -1)).squeeze(-1)

class CNN1D(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(nf, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(256, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                                nn.Linear(64, 1))
    def forward(self, x):
        return self.fc(self.conv(x.permute(0, 2, 1)).squeeze(-1)).squeeze(-1)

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

class TransformerReg(nn.Module):
    def __init__(self, nf, d=128, heads=8, layers=3):
        super().__init__()
        self.proj = nn.Linear(nf, d)
        self.pos = nn.Parameter(torch.randn(1, 100, d) * 0.1)
        enc = nn.TransformerEncoderLayer(d, heads, d * 4, 0.2, batch_first=True,
                                         activation='gelu')
        self.tf = nn.TransformerEncoder(enc, layers)
        self.fc = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, x):
        x = self.proj(x) + self.pos[:, :x.size(1), :]
        return self.fc(self.tf(x).mean(dim=1)).squeeze(-1)

class CNNBiLSTM(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(nf, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.lstm = nn.LSTM(64, 64, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1))
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                                nn.Linear(64, 1))
    def forward(self, x):
        c = self.cnn(x.permute(0, 2, 1)).permute(0, 2, 1)
        o, _ = self.lstm(c)
        w = torch.softmax(self.attn(o), dim=1)
        return self.fc(torch.sum(w * o, dim=1)).squeeze(-1)

DL_MODELS = {
    'MLP': lambda nf: MLP(nf * SEQ_LEN),
    '1D-CNN': lambda nf: CNN1D(nf),
    'BiLSTM': lambda nf: BiLSTM(nf),
    'Transformer': lambda nf: TransformerReg(nf),
    'CNN-BiLSTM': lambda nf: CNNBiLSTM(nf),
}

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

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
RESULTS, done_keys = [], set()
if os.path.exists(output_path):
    prev = pd.read_csv(output_path)
    RESULTS = prev.to_dict('records')
    done_keys = set(zip(prev['station'], prev['model'],
                        prev['noise_level'], prev['noise_seed'], prev['fold']))

total = (len(STATIONS) * len(DL_MODELS) * N_FOLDS
         * sum(len(seeds_for(nl)) for nl in NOISE_LEVELS))
start = time.time(); done = len(RESULTS); stop_flag = False

for station in STATIONS:
    if stop_flag: break
    X_raw, y_raw = get_xy(station)
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_splits = list(tscv.split(X_raw))
    for mname, mfn in DL_MODELS.items():
        if stop_flag: break
        for nl in NOISE_LEVELS:
            for noise_seed in seeds_for(nl):
                for fold, (tr_i, te_i) in enumerate(fold_splits):
                    if (time.time() - start)/3600 > TIME_BUDGET_HOURS:
                        stop_flag = True
                        break
                    key = (station, mname, nl, noise_seed, fold)
                    if key in done_keys: continue
                    try:
                        scaler = StandardScaler()
                        Xtr_s = scaler.fit_transform(X_raw[tr_i])
                        Xte_s = scaler.transform(X_raw[te_i])
                        yq01, yq99 = np.quantile(y_raw[tr_i], [0.01, 0.99])
                        y_tr_clean = np.clip(y_raw[tr_i], yq01, yq99)
                        combined_seed = noise_seed + fold + int(nl * 100)
                        ytr = inject_gaussian(y_tr_clean, nl, seed=combined_seed)
                        yte = y_raw[te_i]
                        train_ds = SeqDataset(Xtr_s, ytr)
                        test_ds = SeqDataset(Xte_s, yte)
                        if len(train_ds) < 100 or len(test_ds) < 100:
                            continue
                        val_n = int(0.2 * len(train_ds))
                        tr_sub = torch.utils.data.Subset(
                            train_ds, list(range(len(train_ds) - val_n)))
                        val_sub = torch.utils.data.Subset(
                            train_ds, list(range(len(train_ds) - val_n, len(train_ds))))
                        tr_dl = DataLoader(tr_sub, batch_size=BATCH_SIZE, shuffle=True,
                                           num_workers=2, pin_memory=True)
                        val_dl = DataLoader(val_sub, batch_size=BATCH_SIZE,
                                            num_workers=2, pin_memory=True)
                        te_dl = DataLoader(test_ds, batch_size=BATCH_SIZE,
                                           num_workers=2, pin_memory=True)
                        model = mfn(Xtr_s.shape[1])
                        t0 = time.time()
                        model = train_dl(model, tr_dl, val_dl)
                        tt = time.time() - t0
                        pred = np.maximum(predict_dl(model, te_dl), 0)
                        met = calc_metrics(test_ds.y, pred)
                        RESULTS.append({'model':mname,'noise_level':nl,
                            'noise_seed':noise_seed,'station':station,'fold':fold,
                            'cv_type':'temporal','RMSE':met['RMSE'],'MAE':met['MAE'],
                            'R2':met['R2'],'MAPE':met['MAPE'],'train_time':tt})
                        done += 1
                        del model
                        torch.cuda.empty_cache(); gc.collect()
                        pd.DataFrame(RESULTS).to_csv(output_path, index=False)
                    except Exception as e:
                        continue
                if stop_flag: break
            if stop_flag: break

pd.DataFrame(RESULTS).to_csv(output_path, index=False)
