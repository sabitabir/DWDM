import os
import sys
import glob
import math
import time
import random
import warnings
from itertools import combinations

os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.feature_selection import (
    mutual_info_regression,
    mutual_info_classif,
    RFE,
)
from sklearn.linear_model import Ridge, LassoCV, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier
from imblearn.over_sampling import BorderlineSMOTE, ADASYN, RandomOverSampler
import shap

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. STRICT REPRODUCIBILITY & RTX 3060 / CUDA CONFIGURATION
# ==============================================================================
SEED = 42
OUTPUT_DIR = "ieee_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
if HAS_CUDA:
    print(f"[GPU] CUDA Active: {torch.cuda.get_device_name(0)}")
else:
    print("[CPU] CUDA unavailable; running deterministic CPU fallback.")


# ==============================================================================
# 1. SCHEMA INSPECTION & WINTER-REGIME PREPROCESSING
# ==============================================================================
def locate_dataset() -> str:
    patterns = ["*.csv", "*.xlsx", "*.xls"]
    candidates = []
    for pat in patterns:
        for f in glob.glob(pat):
            if "DWDM Research Paper" not in f and "ieee_outputs" not in f:
                candidates.append(f)
    if not candidates:
        raise FileNotFoundError(
            "No CSV/Excel dataset found in working directory. Upload the Dhaka Air Quality & Weather dataset first."
        )
    # Prefer files mentioning dhaka / air / pm25
    for f in candidates:
        low = f.lower()
        if any(k in low for k in ["dhaka", "air", "pm25", "quality", "weather"]):
            return f
    return candidates[0]


def detect_columns(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    low_map = {c: str(c).strip().lower() for c in cols}

    date_col = None
    for c, lc in low_map.items():
        if any(k in lc for k in ["date", "time", "day", "timestamp"]):
            date_col = c
            break
    if date_col is None:
        date_col = cols[0]

    station_col = None
    for c, lc in low_map.items():
        if any(k in lc for k in ["station", "site", "location", "city", "area", "zone"]):
            station_col = c
            break

    pm25_col = None
    for c, lc in low_map.items():
        clean = lc.replace(".", "").replace("_", "").replace(" ", "")
        if "pm25" in clean:
            pm25_col = c
            break
    if pm25_col is None:
        raise ValueError(f"Could not detect PM2.5 target column among: {cols}")

    return {"date": date_col, "station": station_col, "pm25": pm25_col}


def inspect_and_prepare_winter_data(filepath: str) -> tuple:
    print("\n" + "=" * 80)
    print("STEP 1: SCHEMA INSPECTION & WINTER-REGIME PREPROCESSING")
    print("=" * 80)
    print(f"Loading dataset: {filepath}")

    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        xls = pd.ExcelFile(filepath)
        print("Excel Sheets:", xls.sheet_names)
        df = pd.read_excel(filepath, sheet_name=xls.sheet_names[0])

    print(f"\nDataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns & Data Types:")
    for col in df.columns:
        miss_pct = df[col].isna().mean() * 100.0
        print(f"  - {col:<30} | dtype={str(df[col].dtype):<10} | missing={miss_pct:6.2f}%")

    col_info = detect_columns(df)
    date_col = col_info["date"]
    station_col = col_info["station"]
    pm25_col = col_info["pm25"]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).copy()

    if station_col is None:
        station_col = "station"
        df[station_col] = "Dhaka_Central"
    else:
        df[station_col] = df[station_col].astype(str).str.strip()

    df = df.sort_values([station_col, date_col]).reset_index(drop=True)
    df = df.drop_duplicates(subset=[station_col, date_col], keep="first").reset_index(drop=True)

    print(f"\nDetected Date Column   : {date_col}")
    print(f"Detected Station Column: {station_col} -> Stations: {df[station_col].unique().tolist()}")
    print(f"Detected PM2.5 Column  : {pm25_col}")
    print(f"Full Date Range        : {df[date_col].min().date()} to {df[date_col].max().date()}")

    # Filter to Dhaka dry winter regime: Nov (11), Dec (12), Jan (1), Feb (2)
    df["month"] = df[date_col].dt.month
    df["year"] = df[date_col].dt.year
    winter_df = df[df["month"].isin([11, 12, 1, 2])].copy()

    # Assign contiguous winter season ID (Nov-Dec of year Y + Jan-Feb of year Y+1 -> Winter_Y_(Y+1)%100)
    start_year = np.where(winter_df["month"].isin([11, 12]), winter_df["year"], winter_df["year"] - 1)
    end_year_short = (start_year + 1) % 100
    winter_df["winter_season"] = [
        f"Winter_{sy}_{ey:02d}" for sy, ey in zip(start_year, end_year_short)
    ]

    winter_df = winter_df.sort_values([station_col, "winter_season", date_col]).reset_index(drop=True)

    print("\nContiguous Winter Seasons Summary:")
    season_summary = (
        winter_df.groupby("winter_season")
        .agg(
            n_rows=(pm25_col, "size"),
            pm25_valid=(pm25_col, lambda s: s.notna().sum()),
            pm25_mean=(pm25_col, "mean"),
            pm25_max=(pm25_col, "max"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
        )
        .reset_index()
    )
    print(season_summary.to_string(index=False))

    # Identify numeric meteorological & co-pollutant predictors
    exclude_cols = {date_col, station_col, "winter_season", "month", "year"}
    numeric_cols = [
        c for c in winter_df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(winter_df[c])
    ]

    # Engineer leakage-free domain features strictly within (station, winter_season)
    engineered_frames = []
    for (st, ws), grp in winter_df.groupby([station_col, "winter_season"], sort=False):
        grp = grp.sort_values(date_col).copy()
        # Ensure daily calendar continuity within each winter block
        full_idx = pd.date_range(grp[date_col].min(), grp[date_col].max(), freq="D")
        grp = grp.set_index(date_col).reindex(full_idx)
        grp.index.name = date_col
        grp = grp.reset_index()
        grp[station_col] = st
        grp["winter_season"] = ws

        # Target y_{t+1}: strictly next-day PM2.5 within same station & winter block
        grp["target_pm25_t1"] = grp[pm25_col].shift(-1)

        # PM2.5 lags up to time t
        for lag in [0, 1, 2, 3]:
            col_name = "pm25_t0" if lag == 0 else f"pm25_lag{lag}"
            grp[col_name] = grp[pm25_col].shift(lag)

        # 3-day and 7-day rolling statistics using data <= t
        for win in [3, 7]:
            grp[f"pm25_roll{win}_mean"] = grp[pm25_col].rolling(win, min_periods=1).mean()
            grp[f"pm25_roll{win}_std"] = grp[pm25_col].rolling(win, min_periods=2).std()
            grp[f"pm25_roll{win}_max"] = grp[pm25_col].rolling(win, min_periods=1).max()

        # Meteorological & co-pollutant lags (t, t-1) and 3-day rolling means
        met_cols = [c for c in numeric_cols if c != pm25_col]
        for mc in met_cols:
            grp[f"{mc}_lag1"] = grp[mc].shift(1)
            grp[f"{mc}_roll3_mean"] = grp[mc].rolling(3, min_periods=1).mean()

        # Diurnal temperature range if Tmax & Tmin exist
        low_cols = {c.lower(): c for c in met_cols}
        tmax_candidates = [v for k, v in low_cols.items() if "tmax" in k or "temp_max" in k or "max_temp" in k]
        tmin_candidates = [v for k, v in low_cols.items() if "tmin" in k or "temp_min" in k or "min_temp" in k]
        if tmax_candidates and tmin_candidates:
            grp["diurnal_temp_range"] = grp[tmax_candidates[0]] - grp[tmin_candidates[0]]

        # Wind stagnation / ventilation index if wind speed and boundary layer height exist
        ws_candidates = [v for k, v in low_cols.items() if "wind" in k and ("speed" in k or "ws" in k)]
        blh_candidates = [v for k, v in low_cols.items() if "blh" in k or "boundary" in k or "mixing" in k]
        if ws_candidates:
            ws_val = grp[ws_candidates[0]].clip(lower=0.1)
            grp["wind_stagnation_inv"] = 1.0 / ws_val
            if blh_candidates:
                grp["ventilation_index"] = grp[ws_candidates[0]] * grp[blh_candidates[0]]

        # Day-of-winter cyclical encoding (Nov 1 = day 0, up to ~120 days)
        season_start = grp[date_col].min()
        day_of_winter = (grp[date_col] - season_start).dt.days.astype(float)
        grp["dow_sin"] = np.sin(2.0 * np.pi * day_of_winter / 121.0)
        grp["dow_cos"] = np.cos(2.0 * np.pi * day_of_winter / 121.0)

        engineered_frames.append(grp)

    full_winter = pd.concat(engineered_frames, ignore_index=True)

    # Drop rows where current PM2.5 or next-day target PM2.5 is missing (no synthetic target labels!)
    model_df = full_winter.dropna(subset=[pm25_col, "target_pm25_t1"]).reset_index(drop=True)

    # Keep winters with sufficient valid samples (>= 25 days)
    valid_seasons = (
        model_df.groupby("winter_season")["target_pm25_t1"].count()
    )
    keep_seasons = valid_seasons[valid_seasons >= 25].index.tolist()
    model_df = model_df[model_df["winter_season"].isin(keep_seasons)].reset_index(drop=True)

    # Binary High-Pollution Episode Labels on y_{t+1}
    # Primary threshold: US EPA Very Unhealthy >= 150.5 ug/m3
    # Secondary threshold: US EPA Hazardous >= 250.5 ug/m3
    model_df["episode_150"] = (model_df["target_pm25_t1"] >= 150.5).astype(int)
    model_df["episode_250"] = (model_df["target_pm25_t1"] >= 250.5).astype(int)

    n_total = len(model_df)
    n_150 = int(model_df["episode_150"].sum())
    n_250 = int(model_df["episode_250"].sum())

    print("\nTarget Alignment & US EPA High-Pollution Episode Counts (y_{t+1}):")
    print(f"  - Total Valid Winter Forecast Pairs (t -> t+1): {n_total}")
    print(f"  - Very Unhealthy (>= 150.5 ug/m3): {n_150} ({n_150 / n_total * 100:.2f}%)")
    print(f"  - Hazardous      (>= 250.5 ug/m3): {n_250} ({n_250 / n_total * 100:.2f}%)")

    non_feature_cols = {
        date_col,
        station_col,
        "winter_season",
        "month",
        "year",
        "target_pm25_t1",
        "episode_150",
        "episode_250",
    }
    feature_cols = [
        c for c in model_df.columns
        if c not in non_feature_cols and pd.api.types.is_numeric_dtype(model_df[c])
    ]
    print(f"  - Total Candidate Engineered Features         : {len(feature_cols)}")
    return model_df, feature_cols, col_info


# ==============================================================================
# 2. TRAINING-ONLY DATA AUGMENTATION (NEVER APPLIED TO VALIDATION/TEST)
# ==============================================================================
def augment_regression_train(
    X_tr: np.ndarray, y_tr: np.ndarray, threshold: float = 150.5, seed: int = 42
) -> tuple:
    """
    SMOGN-inspired Tail Oversampling + Gaussian Jittering & Feature Mixup
    strictly on extreme tail episodes (y_{t+1} >= threshold) inside training fold.
    """
    rng = np.random.RandomState(seed)
    tail_idx = np.where(y_tr >= threshold)[0]
    bulk_idx = np.where(y_tr < threshold)[0]

    if len(tail_idx) < 3 or len(tail_idx) >= len(bulk_idx):
        return X_tr, y_tr

    # Target ~40% tail ratio so model learns extreme spikes without distorting bulk baseline
    n_synthetic = max(0, int(0.65 * len(bulk_idx)) - len(tail_idx))
    if n_synthetic == 0:
        return X_tr, y_tr

    feat_std = np.nanstd(X_tr[tail_idx], axis=0) + 1e-6
    synth_X = []
    synth_y = []

    for _ in range(n_synthetic):
        i, j = rng.choice(tail_idx, size=2, replace=True)
        lam = rng.beta(0.4, 0.4)
        x_mix = lam * X_tr[i] + (1.0 - lam) * X_tr[j]
        y_mix = lam * y_tr[i] + (1.0 - lam) * y_tr[j]
        jitter = rng.normal(0.0, 0.05 * feat_std)
        synth_X.append(x_mix + jitter)
        synth_y.append(y_mix)

    X_aug = np.vstack([X_tr, np.asarray(synth_X)])
    y_aug = np.concatenate([y_tr, np.asarray(synth_y)])
    perm = rng.permutation(len(y_aug))
    return X_aug[perm], y_aug[perm]


def augment_classification_train(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42
) -> tuple:
    """
    Borderline-SMOTE -> ADASYN -> RandomOverSampler fallback strictly on training fold.
    """
    n_pos = int(np.sum(y_tr == 1))
    if n_pos < 2:
        return X_tr, y_tr
    k_neighbors = min(5, n_pos - 1)
    try:
        sampler = BorderlineSMOTE(random_state=seed, k_neighbors=k_neighbors)
        return sampler.fit_resample(X_tr, y_tr)
    except Exception:
        try:
            sampler = ADASYN(random_state=seed, n_neighbors=k_neighbors)
            return sampler.fit_resample(X_tr, y_tr)
        except Exception:
            sampler = RandomOverSampler(random_state=seed)
            return sampler.fit_resample(X_tr, y_tr)


# ==============================================================================
# 3. COMPARATIVE FEATURE SELECTION (FITTED STRICTLY INSIDE TRAINING FOLDS)
# ==============================================================================
def mrmr_select(X: np.ndarray, y: np.ndarray, feature_names: list, k: int, task: str = "reg", seed: int = 42) -> list:
    k = min(k, len(feature_names))
    if task == "reg":
        rel = mutual_info_regression(X, y, random_state=seed)
    else:
        rel = mutual_info_classif(X, y, random_state=seed)
    rel = np.nan_to_num(rel, nan=0.0)

    corr_mat = np.abs(np.corrcoef(X, rowvar=False))
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)

    selected_idx = [int(np.argmax(rel))]
    remaining_idx = [i for i in range(len(feature_names)) if i not in selected_idx]

    while len(selected_idx) < k and remaining_idx:
        best_score = -1e18
        best_i = remaining_idx[0]
        for i in remaining_idx:
            redundancy = np.mean(corr_mat[i, selected_idx]) + 1e-6
            score = rel[i] / redundancy
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        remaining_idx.remove(best_i)

    return [feature_names[i] for i in selected_idx]


def select_feature_subsets(
    X_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    feature_names: list,
    top_k: int = 12,
    seed: int = 42,
) -> dict:
    top_k = min(top_k, len(feature_names))

    # 1. All Features (Baseline)
    fs_all = list(feature_names)

    # 2. Filter Method: Mutual Information + mRMR
    fs_filter = mrmr_select(X_tr, y_reg_tr, feature_names, k=top_k, task="reg", seed=seed)

    # 3. Wrapper Method: Deterministic RFE with Random Forest
    rfe_est = RandomForestRegressor(
        n_estimators=120, max_depth=8, random_state=seed, n_jobs=-1
    )
    rfe = RFE(estimator=rfe_est, n_features_to_select=top_k, step=0.2)
    rfe.fit(X_tr, y_reg_tr)
    fs_wrapper = [f for f, keep in zip(feature_names, rfe.support_) if keep]

    # 4. Embedded Method: LASSO (L1) + LightGBM Gain Importance hybrid ranking
    lasso = LassoCV(cv=5, random_state=seed, max_iter=3000)
    lasso.fit(X_tr, y_reg_tr)
    lasso_imp = np.abs(lasso.coef_)
    if lasso_imp.max() > 0:
        lasso_imp = lasso_imp / lasso_imp.max()

    lgbm_est = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        verbose=-1,
    )
    lgbm_est.fit(X_tr, y_reg_tr)
    gain_imp = lgbm_est.booster_.feature_importance(importance_type="gain").astype(float)
    if gain_imp.max() > 0:
        gain_imp = gain_imp / gain_imp.max()

    hybrid_score = 0.4 * lasso_imp + 0.6 * gain_imp
    top_emb_idx = np.argsort(hybrid_score)[::-1][:top_k]
    fs_embedded = [feature_names[i] for i in top_emb_idx]

    return {
        "All_Features": fs_all,
        "Filter_MI_mRMR": fs_filter,
        "Wrapper_RFE": fs_wrapper,
        "Embedded_LASSO_LGBM": fs_embedded,
    }


def compute_jaccard_stability(fold_feature_lists: list) -> float:
    if len(fold_feature_lists) < 2:
        return 1.0
    scores = []
    for s1, s2 in combinations(fold_feature_lists, 2):
        set1, set2 = set(s1), set(s2)
        union = len(set1 | set2)
        scores.append(len(set1 & set2) / union if union > 0 else 1.0)
    return float(np.mean(scores))


# ==============================================================================
# 4. PYTORCH CUDA HYBRID MODEL (RESIDUAL MLP + 1D-CNN-GRU)
# ==============================================================================
class ResMLP1DCNNGRU(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # Residual MLP branch
        self.res_block = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
        )
        # 1D-CNN + GRU branch over feature sequence
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.gru = nn.GRU(input_size=16, hidden_size=32, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(64 + 32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h_res = torch.nn.functional.silu(h + self.res_block(h))

        seq = x.unsqueeze(1)  # (B, 1, F)
        c = torch.nn.functional.silu(self.conv1d(seq)).transpose(1, 2)  # (B, F, 16)
        _, h_gru = self.gru(c)  # (1, B, 32)
        h_gru = h_gru.squeeze(0)

        out = self.head(torch.cat([h_res, h_gru], dim=-1))
        return out.squeeze(-1)


def train_predict_pytorch_hybrid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    seed_everything(seed)
    model = ResMLP1DCNNGRU(X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=25.0)

    ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_va, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    return preds


# ==============================================================================
# 5. MODEL BUILDERS (RTX 3060 GPU + CPU BASELINES)
# ==============================================================================
def get_regressors(seed: int = 42) -> dict:
    xgb_kwargs = (
        {"tree_method": "hist", "device": "cuda"}
        if HAS_CUDA
        else {"tree_method": "hist", "device": "cpu"}
    )
    cb_kwargs = {"task_type": "GPU"} if HAS_CUDA else {"task_type": "CPU"}

    return {
        "Ridge": Ridge(alpha=10.0, random_state=seed),
        "RandomForest": RandomForestRegressor(
            n_estimators=250, max_depth=12, random_state=seed, n_jobs=-1
        ),
        "XGBoost_CUDA": xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            **xgb_kwargs,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        ),
        "CatBoost_GPU": CatBoostRegressor(
            iterations=400,
            learning_rate=0.04,
            depth=6,
            random_seed=seed,
            verbose=0,
            **cb_kwargs,
        ),
    }


def get_classifiers(seed: int = 42) -> dict:
    xgb_kwargs = (
        {"tree_method": "hist", "device": "cuda"}
        if HAS_CUDA
        else {"tree_method": "hist", "device": "cpu"}
    )
    cb_kwargs = {"task_type": "GPU"} if HAS_CUDA else {"task_type": "CPU"}

    return {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=seed
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost_CUDA": xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            **xgb_kwargs,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        ),
        "CatBoost_GPU": CatBoostClassifier(
            iterations=400,
            learning_rate=0.04,
            depth=6,
            random_seed=seed,
            verbose=0,
            **cb_kwargs,
        ),
    }


def tune_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th = 0.5
    best_f2 = -1.0
    for th in np.linspace(0.15, 0.85, 71):
        preds = (y_prob >= th).astype(int)
        score = fbeta_score(y_true, preds, beta=2, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_th = float(th)
    return best_th


# ==============================================================================
# 6. LEAVE-ONE-WINTER-OUT (LOWO) BENCHMARK ENGINE
# ==============================================================================
def run_lowo_experiment(model_df: pd.DataFrame, feature_cols: list, col_info: dict):
    print("\n" + "=" * 80)
    print("STEP 2–4: LEAVE-ONE-WINTER-OUT (LOWO) CV, AUGMENTATION & MODEL BENCHMARK")
    print("=" * 80)

    seasons = sorted(model_df["winter_season"].unique().tolist())
    print(f"Total Contiguous Winters in LOWO CV ({len(seasons)}): {seasons}")

    fs_names = ["All_Features", "Filter_MI_mRMR", "Wrapper_RFE", "Embedded_LASSO_LGBM"]
    selected_history = {fs: [] for fs in fs_names}

    reg_records = []
    cls_records = []

    # Store out-of-fold / held-out artifacts for Figure 1, 2, 3
    oof_store = {
        fs: {"y_true_cls": [], "y_prob_cls": []} for fs in fs_names
    }
    last_winter_plot_data = None
    shap_bundle = None

    for fold_idx, val_season in enumerate(seasons):
        train_df = model_df[model_df["winter_season"] != val_season].copy()
        val_df = model_df[model_df["winter_season"] == val_season].copy()

        # Skip validation fold if it has zero positive episodes for classification metrics
        has_pos_val = val_df["episode_150"].sum() > 0

        X_tr_raw = train_df[feature_cols].values
        X_va_raw = val_df[feature_cols].values
        y_reg_tr = train_df["target_pm25_t1"].values
        y_reg_va = val_df["target_pm25_t1"].values
        y_cls_tr = train_df["episode_150"].values
        y_cls_va = val_df["episode_150"].values

        # Fit Imputer & Scaler STRICTLY on Training Fold
        imputer = KNNImputer(n_neighbors=5)
        X_tr_imp = imputer.fit_transform(X_tr_raw)
        X_va_imp = imputer.transform(X_va_raw)

        scaler = RobustScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_imp)
        X_va_scaled = scaler.transform(X_va_imp)

        # Feature Selection STRICTLY inside Training Fold
        subsets = select_feature_subsets(
            X_tr_scaled, y_reg_tr, y_cls_tr, feature_cols, top_k=12, seed=SEED + fold_idx
        )
        for fs_name in fs_names:
            selected_history[fs_name].append(subsets[fs_name])

        # Evaluate across all 4 Feature Selection regimes
        for fs_name in fs_names:
            sel_cols = subsets[fs_name]
            col_indices = [feature_cols.index(c) for c in sel_cols]

            X_tr_sub = X_tr_scaled[:, col_indices]
            X_va_sub = X_va_scaled[:, col_indices]

            # --- A. REGRESSION (No-Aug vs. Tail-Aug) ---
            for aug_mode in ["No_Aug", "Tail_Aug"]:
                if aug_mode == "No_Aug":
                    X_fit, y_fit = X_tr_sub, y_reg_tr
                else:
                    X_fit, y_fit = augment_regression_train(
                        X_tr_sub, y_reg_tr, threshold=150.5, seed=SEED + fold_idx
                    )

                regressors = get_regressors(seed=SEED + fold_idx)
                reg_preds_val = {}

                for m_name, reg_model in regressors.items():
                    reg_model.fit(X_fit, y_fit)
                    pred_va = reg_model.predict(X_va_sub)
                    reg_preds_val[m_name] = pred_va

                    rmse = math.sqrt(mean_squared_error(y_reg_va, pred_va))
                    mae = mean_absolute_error(y_reg_va, pred_va)
                    r2 = r2_score(y_reg_va, pred_va)

                    peak_mask = y_reg_va >= 150.5
                    peak_rmse = (
                        math.sqrt(mean_squared_error(y_reg_va[peak_mask], pred_va[peak_mask]))
                        if np.sum(peak_mask) > 0
                        else np.nan
                    )

                    reg_records.append(
                        {
                            "Season": val_season,
                            "FS_Method": fs_name,
                            "Augmentation": aug_mode,
                            "Model": m_name,
                            "RMSE": rmse,
                            "MAE": mae,
                            "R2": r2,
                            "Peak_RMSE": peak_rmse,
                        }
                    )

                # PyTorch CUDA Residual-MLP + 1D-CNN-GRU Hybrid
                pred_dl = train_predict_pytorch_hybrid(
                    X_fit, y_fit, X_va_sub, epochs=50, seed=SEED + fold_idx
                )
                reg_preds_val["ResMLP_1DCNN_GRU_CUDA"] = pred_dl
                rmse_dl = math.sqrt(mean_squared_error(y_reg_va, pred_dl))
                mae_dl = mean_absolute_error(y_reg_va, pred_dl)
                r2_dl = r2_score(y_reg_va, pred_dl)
                peak_mask = y_reg_va >= 150.5
                peak_rmse_dl = (
                    math.sqrt(mean_squared_error(y_reg_va[peak_mask], pred_dl[peak_mask]))
                    if np.sum(peak_mask) > 0
                    else np.nan
                )
                reg_records.append(
                    {
                        "Season": val_season,
                        "FS_Method": fs_name,
                        "Augmentation": aug_mode,
                        "Model": "ResMLP_1DCNN_GRU_CUDA",
                        "RMSE": rmse_dl,
                        "MAE": mae_dl,
                        "R2": r2_dl,
                        "Peak_RMSE": peak_rmse_dl,
                    }
                )

                # Save held-out last winter predictions for Fig. 1
                if (
                    val_season == seasons[-1]
                    and fs_name == "Embedded_LASSO_LGBM"
                    and aug_mode == "Tail_Aug"
                ):
                    last_winter_plot_data = {
                        "season": val_season,
                        "dates": val_df[col_info["date"]].values,
                        "stations": val_df[col_info["station"]].values,
                        "y_true": y_reg_va,
                        "y_pred": reg_preds_val["XGBoost_CUDA"],
                    }

            # --- B. CLASSIFICATION (No-Aug vs. SMOTE/ADASYN-Aug + Two-Stage Hybrid) ---
            if not has_pos_val or np.sum(y_cls_tr == 1) < 2:
                continue

            # Fit reference regressor on training fold for Two-Stage Hybrid Detector
            ref_reg = xgb.XGBRegressor(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=5,
                random_state=SEED + fold_idx,
                tree_method="hist",
                device="cuda" if HAS_CUDA else "cpu",
            )
            X_reg_aug, y_reg_aug = augment_regression_train(
                X_tr_sub, y_reg_tr, threshold=150.5, seed=SEED + fold_idx
            )
            ref_reg.fit(X_reg_aug, y_reg_aug)
            yhat_tr = ref_reg.predict(X_tr_sub)
            yhat_va = ref_reg.predict(X_va_sub)

            for aug_mode in ["No_Aug", "SMOTE_ADASYN_Aug"]:
                if aug_mode == "No_Aug":
                    X_c_fit, y_c_fit = X_tr_sub, y_cls_tr
                else:
                    X_c_fit, y_c_fit = augment_classification_train(
                        X_tr_sub, y_cls_tr, seed=SEED + fold_idx
                    )

                classifiers = get_classifiers(seed=SEED + fold_idx)
                for c_name, clf_model in classifiers.items():
                    clf_model.fit(X_c_fit, y_c_fit)
                    prob_tr = clf_model.predict_proba(X_tr_sub)[:, 1]
                    prob_va = clf_model.predict_proba(X_va_sub)[:, 1]

                    opt_th = tune_f2_threshold(y_cls_tr, prob_tr)
                    pred_va = (prob_va >= opt_th).astype(int)

                    prec = precision_score(y_cls_va, pred_va, zero_division=0)
                    rec = recall_score(y_cls_va, pred_va, zero_division=0)
                    f1 = f1_score(y_cls_va, pred_va, zero_division=0)
                    f2 = fbeta_score(y_cls_va, pred_va, beta=2, zero_division=0)
                    pr_auc = average_precision_score(y_cls_va, prob_va)
                    roc_auc = roc_auc_score(y_cls_va, prob_va)

                    cls_records.append(
                        {
                            "Season": val_season,
                            "FS_Method": fs_name,
                            "Augmentation": aug_mode,
                            "Model": c_name,
                            "Precision": prec,
                            "Recall": rec,
                            "F1": f1,
                            "F2": f2,
                            "PR_AUC": pr_auc,
                            "ROC_AUC": roc_auc,
                        }
                    )

                    if c_name == "XGBoost_CUDA" and aug_mode == "SMOTE_ADASYN_Aug":
                        oof_store[fs_name]["y_true_cls"].extend(y_cls_va.tolist())
                        oof_store[fs_name]["y_prob_cls"].extend(prob_va.tolist())

                        # Capture SHAP bundle on last fold for Embedded_LASSO_LGBM
                        if val_season == seasons[-1] and fs_name == "Embedded_LASSO_LGBM":
                            shap_bundle = {
                                "model": clf_model,
                                "X_val": pd.DataFrame(X_va_sub, columns=sel_cols),
                            }

                # Two-Stage Hybrid Detector: Calibrated Classifier Probability + Continuous Regression Output
                base_cb = CatBoostClassifier(
                    iterations=300,
                    learning_rate=0.04,
                    depth=5,
                    random_seed=SEED + fold_idx,
                    verbose=0,
                    task_type="GPU" if HAS_CUDA else "CPU",
                )
                base_cb.fit(X_c_fit, y_c_fit)
                p_cb_tr = base_cb.predict_proba(X_tr_sub)[:, 1]
                p_cb_va = base_cb.predict_proba(X_va_sub)[:, 1]

                # Convert continuous y_hat into smooth exceedance score centered at 150.5 ug/m3
                reg_score_tr = 1.0 / (1.0 + np.exp(-(yhat_tr - 150.5) / 20.0))
                reg_score_va = 1.0 / (1.0 + np.exp(-(yhat_va - 150.5) / 20.0))

                hybrid_prob_tr = 0.65 * p_cb_tr + 0.35 * reg_score_tr
                hybrid_prob_va = 0.65 * p_cb_va + 0.35 * reg_score_va

                opt_th_hyb = tune_f2_threshold(y_cls_tr, hybrid_prob_tr)
                pred_hyb_va = (hybrid_prob_va >= opt_th_hyb).astype(int)

                cls_records.append(
                    {
                        "Season": val_season,
                        "FS_Method": fs_name,
                        "Augmentation": aug_mode,
                        "Model": "TwoStage_Hybrid_Detector",
                        "Precision": precision_score(y_cls_va, pred_hyb_va, zero_division=0),
                        "Recall": recall_score(y_cls_va, pred_hyb_va, zero_division=0),
                        "F1": f1_score(y_cls_va, pred_hyb_va, zero_division=0),
                        "F2": fbeta_score(y_cls_va, pred_hyb_va, beta=2, zero_division=0),
                        "PR_AUC": average_precision_score(y_cls_va, hybrid_prob_va),
                        "ROC_AUC": roc_auc_score(y_cls_va, hybrid_prob_va),
                    }
                )

    return (
        selected_history,
        pd.DataFrame(reg_records),
        pd.DataFrame(cls_records),
        oof_store,
        last_winter_plot_data,
        shap_bundle,
    )


# ==============================================================================
# 7. IEEE BOOKTABS LATEX TABLES & 300-DPI PUBLICATION FIGURES
# ==============================================================================
def export_ieee_tables_and_figures(
    selected_history: dict,
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    oof_store: dict,
    last_winter_plot_data: dict,
    shap_bundle: dict,
):
    print("\n" + "=" * 80)
    print("STEP 5: GENERATING IEEE BOOKTABS LATEX TABLES & 300-DPI FIGURES")
    print("=" * 80)

    # --- TABLE I: Feature Selection Subsets & Jaccard Stability ---
    t1_rows = []
    for fs_name, fold_lists in selected_history.items():
        jaccard = compute_jaccard_stability(fold_lists)
        freq = pd.Series([feat for fl in fold_lists for feat in fl]).value_counts()
        consensus_top10 = freq.head(10).index.tolist()
        t1_rows.append(
            {
                "Feature Selection Paradigm": fs_name.replace("_", " "),
                "Subset Size (k)": int(np.mean([len(fl) for fl in fold_lists])),
                "Jaccard Stability": f"{jaccard:.3f}",
                "Consensus Top-10 Predictors": ", ".join(consensus_top10),
            }
        )
    t1_df = pd.DataFrame(t1_rows)
    t1_latex = t1_df.to_latex(
        index=False,
        escape=True,
        caption="Comparative Feature Selection Subsets, Cross-Winter Jaccard Stability, and Consensus Top-10 Predictors.",
        label="tab:feature_selection",
    )
    with open(os.path.join(OUTPUT_DIR, "table1_feature_selection.tex"), "w") as f:
        f.write(t1_latex)
    print("\n--- TABLE I: FEATURE SELECTION & JACCARD STABILITY ---")
    print(t1_df[["Feature Selection Paradigm", "Subset Size (k)", "Jaccard Stability"]].to_string(index=False))
    print("Consensus Top-10 (Embedded LASSO+LightGBM):", t1_rows[-1]["Consensus Top-10 Predictors"])

    # --- TABLE II: Next-Day (t+1) PM2.5 Regression Performance ---
    reg_best_fs = reg_df[reg_df["FS_Method"] == "Embedded_LASSO_LGBM"]
    t2_summary = (
        reg_best_fs.groupby(["Augmentation", "Model"])
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            Peak_RMSE_mean=("Peak_RMSE", "mean"),
            Peak_RMSE_std=("Peak_RMSE", "std"),
        )
        .reset_index()
    )
    t2_formatted = pd.DataFrame(
        {
            "Augmentation": t2_summary["Augmentation"],
            "Model": t2_summary["Model"],
            "RMSE": [f"{m:.2f} ± {s:.2f}" for m, s in zip(t2_summary["RMSE_mean"], t2_summary["RMSE_std"])],
            "MAE": [f"{m:.2f} ± {s:.2f}" for m, s in zip(t2_summary["MAE_mean"], t2_summary["MAE_std"])],
            "R2": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t2_summary["R2_mean"], t2_summary["R2_std"])],
            "Peak-Episode RMSE": [
                f"{m:.2f} ± {s:.2f}" for m, s in zip(t2_summary["Peak_RMSE_mean"], t2_summary["Peak_RMSE_std"])
            ],
        }
    )
    t2_latex = t2_formatted.to_latex(
        index=False,
        escape=True,
        caption="Next-Day (t+1) PM2.5 Regression Performance (Mean ± SD across LOWO Winters, Embedded Feature Subset).",
        label="tab:regression_perf",
    )
    with open(os.path.join(OUTPUT_DIR, "table2_regression.tex"), "w") as f:
        f.write(t2_latex)
    print("\n--- TABLE II: NEXT-DAY (t+1) REGRESSION PERFORMANCE ---")
    print(t2_formatted.to_string(index=False))

    # --- TABLE III: High-Pollution Episode Classification Performance ---
    if not cls_df.empty:
        cls_best_fs = cls_df[cls_df["FS_Method"] == "Embedded_LASSO_LGBM"]
        t3_summary = (
            cls_best_fs.groupby(["Augmentation", "Model"])
            .agg(
                P_m=("Precision", "mean"),
                P_s=("Precision", "std"),
                R_m=("Recall", "mean"),
                R_s=("Recall", "std"),
                F1_m=("F1", "mean"),
                F1_s=("F1", "std"),
                F2_m=("F2", "mean"),
                F2_s=("F2", "std"),
                PR_m=("PR_AUC", "mean"),
                PR_s=("PR_AUC", "std"),
                ROC_m=("ROC_AUC", "mean"),
                ROC_s=("ROC_AUC", "std"),
            )
            .reset_index()
        )
        t3_formatted = pd.DataFrame(
            {
                "Augmentation": t3_summary["Augmentation"],
                "Model": t3_summary["Model"],
                "Precision": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["P_m"], t3_summary["P_s"])],
                "Recall": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["R_m"], t3_summary["R_s"])],
                "F1": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["F1_m"], t3_summary["F1_s"])],
                "F2": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["F2_m"], t3_summary["F2_s"])],
                "PR-AUC": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["PR_m"], t3_summary["PR_s"])],
                "ROC-AUC": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t3_summary["ROC_m"], t3_summary["ROC_s"])],
            }
        )
        t3_latex = t3_formatted.to_latex(
            index=False,
            escape=True,
            caption="Next-Day High-Pollution Episode Detection (>=150.5 ug/m3) With vs. Without Training-Fold Augmentation.",
            label="tab:classification_perf",
        )
        with open(os.path.join(OUTPUT_DIR, "table3_classification.tex"), "w") as f:
            f.write(t3_latex)
        print("\n--- TABLE III: HIGH-POLLUTION EPISODE DETECTION PERFORMANCE ---")
        print(t3_formatted.to_string(index=False))

    # --- FIG 1: Observed vs. Predicted t+1 Winter PM2.5 Time Series ---
    if last_winter_plot_data is not None:
        df_p = pd.DataFrame(
            {
                "date": pd.to_datetime(last_winter_plot_data["dates"]),
                "y_true": last_winter_plot_data["y_true"],
                "y_pred": last_winter_plot_data["y_pred"],
            }
        )
        df_p = df_p.groupby("date", as_index=False).mean().sort_values("date")

        fig, ax = plt.subplots(figsize=(10, 4.2), dpi=300)
        ax.plot(df_p["date"], df_p["y_true"], color="#1f77b4", lw=1.8, label="Observed $PM_{2.5}(t+1)$")
        ax.plot(df_p["date"], df_p["y_pred"], color="#ff7f0e", lw=1.6, ls="--", label="Predicted $PM_{2.5}(t+1)$ (XGBoost-CUDA)")
        ax.axhline(150.5, color="#d62728", ls=":", lw=1.3, label="US EPA Very Unhealthy ($150.5\\ \\mu g/m^3$)")

        detected = df_p[(df_p["y_true"] >= 150.5) & (df_p["y_pred"] >= 150.5)]
        missed = df_p[(df_p["y_true"] >= 150.5) & (df_p["y_pred"] < 150.5)]
        ax.scatter(detected["date"], detected["y_true"], color="#2ca02c", s=45, zorder=5, label="Detected Episode")
        ax.scatter(missed["date"], missed["y_true"], color="#d62728", marker="x", s=55, zorder=6, label="Missed Episode")

        ax.set_title(f"Next-Day Winter $PM_{{2.5}}$ Forecast & Episode Detection ({last_winter_plot_data['season']})", fontsize=11)
        ax.set_ylabel("Concentration ($\\mu g/m^3$)", fontsize=10)
        ax.set_xlabel("Date", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5, loc="upper right")
        plt.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "fig1_timeseries_episodes.png"), dpi=300)
        fig.savefig(os.path.join(OUTPUT_DIR, "fig1_timeseries_episodes.pdf"), dpi=300)
        plt.close(fig)

    # --- FIG 2: Precision-Recall Curves across Feature Selection Methods ---
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=300)
    has_pr_data = False
    for fs_name, d in oof_store.items():
        if len(d["y_true_cls"]) > 0 and sum(d["y_true_cls"]) > 0:
            has_pr_data = True
            y_t = np.array(d["y_true_cls"])
            y_p = np.array(d["y_prob_cls"])
            prec, rec, _ = precision_recall_curve(y_t, y_p)
            ap = average_precision_score(y_t, y_p)
            ax.plot(rec, prec, lw=1.8, label=f"{fs_name.replace('_', ' ')} (PR-AUC = {ap:.3f})")

    if has_pr_data:
        ax.set_title("Precision-Recall Curves Across Feature Selection Regimes (Out-of-Fold)", fontsize=11)
        ax.set_xlabel("Recall (Sensitivity)", fontsize=10)
        ax.set_ylabel("Precision (PPV)", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5, loc="lower left")
        plt.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "fig2_pr_curves.png"), dpi=300)
        fig.savefig(os.path.join(OUTPUT_DIR, "fig2_pr_curves.pdf"), dpi=300)
    plt.close(fig)

    # --- FIG 3: SHAP Beeswarm Summary Plot ---
    if shap_bundle is not None:
        try:
            explainer = shap.TreeExplainer(shap_bundle["model"])
            shap_values = explainer.shap_values(shap_bundle["X_val"])
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            plt.figure(figsize=(8.0, 5.2), dpi=300)
            shap.summary_plot(shap_values, shap_bundle["X_val"], show=False)
            plt.title("SHAP Feature Impact on Next-Day Winter High-Pollution Episodes", fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "fig3_shap_beeswarm.png"), dpi=300, bbox_inches="tight")
            plt.savefig(os.path.join(OUTPUT_DIR, "fig3_shap_beeswarm.pdf"), dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[Warn] SHAP summary plot skipped due to: {e}")

    print(f"\nAll IEEE LaTeX tables and 300-DPI figures saved to ./{OUTPUT_DIR}/")


def main():
    t0 = time.time()
    dataset_path = locate_dataset()
    model_df, feature_cols, col_info = inspect_and_prepare_winter_data(dataset_path)
    (
        selected_history,
        reg_df,
        cls_df,
        oof_store,
        last_winter_plot_data,
        shap_bundle,
    ) = run_lowo_experiment(model_df, feature_cols, col_info)

    reg_df.to_csv(os.path.join(OUTPUT_DIR, "raw_lowo_regression_metrics.csv"), index=False)
    cls_df.to_csv(os.path.join(OUTPUT_DIR, "raw_lowo_classification_metrics.csv"), index=False)

    export_ieee_tables_and_figures(
        selected_history,
        reg_df,
        cls_df,
        oof_store,
        last_winter_plot_data,
        shap_bundle,
    )
    print(f"\nPipeline completed cleanly in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
