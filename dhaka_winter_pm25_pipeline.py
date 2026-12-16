"""
Winter-Specific PM2.5 Prediction in Dhaka (2016-2026)
====================================================
Deterministic (seed=42), Leakage-Free, CUDA-Accelerated Multi-Station Pipeline:
1. Multi-Station Ingestion (dhaka_reference_station_daily.csv + dhaka_hyperlocal_stations_daily.csv)
2. Winter-Regime Partitioning (Nov-Feb) & Dataset Summary Diagnostics
3. Causal Domain Feature Engineering (excluding deterministic aliases/IDs)
4. Leave-One-Winter-Out (LOWO) Cross-Validation
5. Comparative Feature Selection (All, Filter MI+mRMR, Wrapper RFE, Embedded LASSO+LGBM)
   with Pairwise Jaccard Stability
6. Next-Day (t+1) Continuous Regression (including Naive Persistence Baseline + SMOGN-Inspired Tail Mixup)
7. High-Pollution Episode Detection at both US EPA thresholds:
   - Primary: Very Unhealthy (>= 150.5 ug/m^3)
   - Secondary: Hazardous (>= 250.5 ug/m^3)
   with F2-Calibrated Two-Stage Hybrid Detector & Borderline-SMOTE/ADASYN
8. Physical Attribution via SHAP + Publication-Ready IEEE Tables & Figures (Tight Bounding Boxes)
"""

import os
import random
import warnings
from itertools import combinations

# Suppress subprocess/joblib warnings cleanly before importing sklearn/xgboost
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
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
from imblearn.over_sampling import BorderlineSMOTE, ADASYN

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import shap


# ==============================================================================
# 0. GLOBAL DETERMINISM & HARDWARE CONFIGURATION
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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAS_GPU = torch.cuda.is_available()
print(f"[INFO] Running deterministically (seed={SEED}) on device: {DEVICE}")


# ==============================================================================
# 1. MULTI-STATION DATA LOADING & WINTER-REGIME PARTITIONING
# ==============================================================================
def locate_and_load_dataset() -> pd.DataFrame:
    ref_path = os.path.join("data", "dhaka_reference_station_daily.csv")
    hyp_path = os.path.join("data", "dhaka_hyperlocal_stations_daily.csv")

    dfs = []
    if os.path.exists(ref_path):
        df_ref = pd.read_csv(ref_path)
        df_ref["network_type"] = "reference"
        print(f"[INFO] Loaded reference station data: {ref_path} ({len(df_ref)} rows)")
        dfs.append(df_ref)

    if os.path.exists(hyp_path):
        df_hyp = pd.read_csv(hyp_path)
        df_hyp["network_type"] = "hyperlocal"
        print(f"[INFO] Loaded hyperlocal stations data: {hyp_path} ({len(df_hyp)} rows)")
        dfs.append(df_hyp)

    if dfs:
        combined = pd.concat(dfs, ignore_index=True, sort=False)
        print(f"[INFO] Combined multi-station dataset: {len(combined)} total rows")
        return combined

    raise FileNotFoundError(
        "Expected data/dhaka_reference_station_daily.csv and/or "
        "data/dhaka_hyperlocal_stations_daily.csv in ./data/."
    )


def prepare_winter_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = next(
        (c for c in df.columns if c in ["date", "datetime", "timestamp", "day"]),
        None,
    )
    if date_col is None:
        raise ValueError(f"Could not automatically detect date column in {list(df.columns)}.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    df["date"] = df[date_col]

    station_col = next(
        (c for c in df.columns if c in ["station", "station_name", "location", "site", "location_id"]),
        None,
    )
    if station_col is None:
        df["station"] = df.get("network_type", "Dhaka_Reference")
    else:
        df["station"] = df[station_col].fillna(df.get("network_type", "Dhaka_Reference")).astype(str)

    pm25_col = next(
        (c for c in df.columns if c in ["pm25", "pm2.5", "pm2_5", "pm25_mean"]),
        None,
    )
    if pm25_col is None:
        raise ValueError(f"Could not automatically detect PM2.5 column in {list(df.columns)}.")
    df["pm25"] = pd.to_numeric(df[pm25_col], errors="coerce")
    df = df.dropna(subset=["pm25"])

    # Filter strictly to dry winter months: Nov (11), Dec (12), Jan (1), Feb (2)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df = df[df["month"].isin([11, 12, 1, 2])].copy()

    # Assign contiguous winter season identifier
    start_year = np.where(df["month"].isin([11, 12]), df["year"], df["year"] - 1)
    end_year_short = (start_year + 1) % 100
    df["winter_season"] = [
        f"Winter_{sy}_{ey:02d}" for sy, ey in zip(start_year, end_year_short)
    ]

    df = df.sort_values(["station", "winter_season", "date"]).reset_index(drop=True)
    return df


# ==============================================================================
# 2. CAUSAL DOMAIN FEATURE ENGINEERING (NO ALIAS / ID LEAKAGE)
# ==============================================================================
EXCLUDE_COLS = {
    "date",
    "datetime",
    "timestamp",
    "station",
    "station_name",
    "location",
    "site",
    "location_id",
    "network_type",
    "latitude",
    "longitude",
    "year",
    "month",
    "winter_season",
    "target_pm25_t1",
    "target_cls_150",
    "target_cls_250",
    "pm25_t0",
    "aqi_pm25",
}


def engineer_winter_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    grp = df.groupby(["station", "winter_season"], group_keys=False)

    for lag in [1, 2, 3]:
        df[f"pm25_lag{lag}"] = grp["pm25"].shift(lag)

    for w in [3, 7]:
        df[f"pm25_roll{w}_mean"] = grp["pm25"].transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        df[f"pm25_roll{w}_std"] = grp["pm25"].transform(
            lambda s: s.rolling(w, min_periods=1).std().fillna(0.0)
        )
        df[f"pm25_roll{w}_max"] = grp["pm25"].transform(
            lambda s: s.rolling(w, min_periods=1).max()
        )

    df["pm25_diff1"] = df["pm25"] - df["pm25_lag1"]

    met_candidates = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in EXCLUDE_COLS and not c.startswith("pm25_") and c != "pm25"
    ]
    for col in met_candidates:
        df[f"{col}_lag1"] = grp[col].shift(1)
        df[f"{col}_roll3_mean"] = grp[col].transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )

    if "temp_max" in df.columns and "temp_min" in df.columns:
        df["diurnal_temp_range"] = df["temp_max"] - df["temp_min"]

    wind_col = next((c for c in ["wind_speed_mean", "wind_speed", "wind_speed_max"] if c in df.columns), None)
    blh_col = next((c for c in ["blh_mean", "blh_min", "blh_max"] if c in df.columns), None)

    if wind_col is not None:
        df["wind_stagnation_inv"] = 1.0 / np.maximum(df[wind_col], 0.1)
        if blh_col is not None:
            df["ventilation_index"] = df[wind_col] * df[blh_col]

    md = df["date"].dt.month * 100 + df["date"].dt.day
    df["is_brick_kiln_season"] = ((md >= 1115) | (md <= 228)).astype(float)

    season_start = pd.to_datetime(
        np.where(df["month"].isin([11, 12]), df["year"], df["year"] - 1).astype(str) + "-11-01"
    )
    day_of_winter = (df["date"] - season_start).dt.days.clip(0, 120)
    df["winter_day_sin"] = np.sin(2.0 * np.pi * day_of_winter / 121.0)
    df["winter_day_cos"] = np.cos(2.0 * np.pi * day_of_winter / 121.0)

    df["target_pm25_t1"] = grp["pm25"].shift(-1)
    df = df.dropna(subset=["target_pm25_t1"]).reset_index(drop=True)

    df["target_cls_150"] = (df["target_pm25_t1"] >= 150.5).astype(int)
    df["target_cls_250"] = (df["target_pm25_t1"] >= 250.5).astype(int)

    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in EXCLUDE_COLS
    ]
    feature_cols = [c for c in feature_cols if df[c].notna().any()]
    return df, feature_cols


def print_dataset_summary(df: pd.DataFrame, feature_cols: list[str]) -> None:
    print("\n" + "=" * 72)
    print("DATASET & EPISODE SUMMARY DIAGNOSTICS (FOR SECTION III-A)")
    print("=" * 72)
    print(f"Total Valid Winter Observations (N): {len(df)}")
    print(f"Number of Monitoring Stations:       {df['station'].nunique()} -> {sorted(df['station'].unique())}")
    print(f"Number of Winter Seasons (LOWO):     {df['winter_season'].nunique()}")
    print(f"Total Engineered Predictors:         {len(feature_cols)}")
    n_150 = int(df["target_cls_150"].sum())
    n_250 = int(df["target_cls_250"].sum())
    print(f"Very Unhealthy (>= 150.5 ug/m^3):    {n_150} / {len(df)} ({100.0 * n_150 / len(df):.1f}%)")
    print(f"Hazardous (>= 250.5 ug/m^3):         {n_250} / {len(df)} ({100.0 * n_250 / len(df):.1f}%)")
    print("\nPer-Winter Sample & Episode Counts:")
    summary = df.groupby("winter_season").agg(
        N=("target_pm25_t1", "count"),
        Mean_PM25=("target_pm25_t1", "mean"),
        SD_PM25=("target_pm25_t1", "std"),
        Episodes_150=("target_cls_150", "sum"),
        Episodes_250=("target_cls_250", "sum"),
    )
    print(summary.to_string())
    print("=" * 72 + "\n")


# ==============================================================================
# 3. COMPARATIVE FEATURE SELECTION & JACCARD STABILITY
# ==============================================================================
def select_features_in_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    feature_names: list[str],
    top_k: int = 12,
) -> dict[str, list[int]]:
    n_features = X_tr.shape[1]
    k = min(top_k, n_features)

    all_idx = list(range(n_features))

    mi = mutual_info_regression(X_tr, y_tr, random_state=SEED)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(np.corrcoef(X_tr, rowvar=False))
    np.fill_diagonal(corr, 0.0)
    corr = np.nan_to_num(corr, nan=0.0)

    selected_mrmr = [int(np.argmax(mi))]
    remaining = set(range(n_features)) - set(selected_mrmr)
    while len(selected_mrmr) < k and remaining:
        best_score = -1e18
        best_feat = None
        for idx in remaining:
            redundancy = np.mean(corr[idx, selected_mrmr])
            score = mi[idx] / (redundancy + 1e-6)
            if score > best_score:
                best_score = score
                best_feat = idx
        selected_mrmr.append(int(best_feat))
        remaining.remove(best_feat)

    rf_base = RandomForestRegressor(
        n_estimators=100, max_depth=8, random_state=SEED, n_jobs=1
    )
    rfe = RFE(estimator=rf_base, n_features_to_select=k, step=0.1)
    rfe.fit(X_tr, y_tr)
    selected_rfe = [int(i) for i in np.where(rfe.support_)[0]]

    lasso = Lasso(alpha=0.5, random_state=SEED, max_iter=5000)
    lasso.fit(X_tr, y_tr)
    lasso_imp = np.abs(lasso.coef_)
    if lasso_imp.max() > 0:
        lasso_imp = lasso_imp / lasso_imp.max()

    lgbm = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.05, random_state=SEED, verbose=-1
    )
    lgbm.fit(X_tr, y_tr)
    lgbm_imp = lgbm.booster_.feature_importance(importance_type="gain").astype(float)
    if lgbm_imp.max() > 0:
        lgbm_imp = lgbm_imp / lgbm_imp.max()

    hybrid_imp = 0.4 * lasso_imp + 0.6 * lgbm_imp
    selected_emb = [int(i) for i in np.argsort(hybrid_imp)[::-1][:k]]

    return {
        "All Features": all_idx,
        "Filter (MI + mRMR)": selected_mrmr,
        "Wrapper (RFE)": selected_rfe,
        "Embedded (LASSO + LGBM)": selected_emb,
    }


def compute_jaccard_stability(fold_subsets: list[list[int]]) -> float:
    if len(fold_subsets) < 2:
        return 1.0
    sims = []
    for a, b in combinations(fold_subsets, 2):
        sa, sb = set(a), set(b)
        union_len = len(sa | sb)
        sims.append(len(sa & sb) / union_len if union_len > 0 else 1.0)
    return float(np.mean(sims))


# ==============================================================================
# 4. TRAINING-FOLD-ONLY AUGMENTATION
# ==============================================================================
def augment_regression_tail(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tail_threshold: float = 250.5,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    tail_idx = np.where(y_tr >= tail_threshold)[0]
    bulk_idx = np.where(y_tr < tail_threshold)[0]

    if len(tail_idx) < 2 or len(tail_idx) >= len(bulk_idx):
        return X_tr, y_tr

    n_synth = len(bulk_idx) - len(tail_idx)
    sigma_tail = np.std(X_tr[tail_idx], axis=0) + 1e-6

    idx1 = rng.choice(tail_idx, size=n_synth, replace=True)
    idx2 = rng.choice(tail_idx, size=n_synth, replace=True)
    lam = rng.beta(0.4, 0.4, size=(n_synth, 1))
    noise = rng.normal(0.0, 0.05 * sigma_tail, size=(n_synth, X_tr.shape[1]))

    X_synth = lam * X_tr[idx1] + (1.0 - lam) * X_tr[idx2] + noise
    y_synth = lam.ravel() * y_tr[idx1] + (1.0 - lam.ravel()) * y_tr[idx2]

    return np.vstack([X_tr, X_synth]), np.concatenate([y_tr, y_synth])


def augment_classification_smote(
    X_tr: np.ndarray, y_tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    unique, counts = np.unique(y_tr, return_counts=True)
    if len(unique) < 2 or counts.min() < 6:
        return X_tr, y_tr
    try:
        sampler = BorderlineSMOTE(random_state=SEED, k_neighbors=min(5, counts.min() - 1))
        return sampler.fit_resample(X_tr, y_tr)
    except Exception:
        try:
            sampler = ADASYN(random_state=SEED, n_neighbors=min(5, counts.min() - 1))
            return sampler.fit_resample(X_tr, y_tr)
        except Exception:
            return X_tr, y_tr


# ==============================================================================
# 5. DEEP HYBRID NETWORK (ResMLP-1D-CNN-GRU)
# ==============================================================================
class ResMLP1DCNNGRU(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.fc_in = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(0.30)
        self.fc_res = nn.Linear(64, 64)

        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.gru = nn.GRU(input_size=16, hidden_size=32, batch_first=True)
        self.head = nn.Linear(64 + 32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.bn1(self.fc_in(x))))
        h_res = h + self.drop(self.act(self.fc_res(h)))

        seq = x.unsqueeze(1)
        c = self.act(self.conv1(seq)).transpose(1, 2)
        _, g_h = self.gru(c)
        g_out = g_h.squeeze(0)

        out = self.head(torch.cat([h_res, g_out], dim=1))
        return out.squeeze(-1)


def train_predict_deep_hybrid(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, epochs: int = 35
) -> np.ndarray:
    seed_everything(SEED)
    model = ResMLP1DCNNGRU(X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.HuberLoss(delta=25.0)

    ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_te, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    return preds


# ==============================================================================
# 6. MODEL FACTORIES & F2 THRESHOLD TUNING
# ==============================================================================
def get_regressors() -> dict:
    return {
        "Ridge": Ridge(alpha=10.0, random_state=SEED),
        "RandomForest": RandomForestRegressor(
            n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=1
        ),
        "XGBoost_CUDA": xgb.XGBRegressor(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda" if HAS_GPU else "cpu",
            random_state=SEED,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=SEED, verbose=-1
        ),
        "CatBoost_GPU": CatBoostRegressor(
            iterations=350,
            learning_rate=0.04,
            depth=6,
            task_type="GPU" if HAS_GPU else "CPU",
            random_seed=SEED,
            verbose=0,
        ),
    }


def get_classifiers() -> dict:
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=1
        ),
        "XGBoost_CUDA": xgb.XGBClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda" if HAS_GPU else "cpu",
            eval_metric="logloss",
            random_state=SEED,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=SEED, verbose=-1
        ),
        "CatBoost_GPU": CatBoostClassifier(
            iterations=350,
            learning_rate=0.04,
            depth=6,
            task_type="GPU" if HAS_GPU else "CPU",
            random_seed=SEED,
            verbose=0,
        ),
    }


def safe_predict(model, X: np.ndarray) -> np.ndarray:
    if isinstance(model, xgb.XGBModel) and HAS_GPU:
        model.set_params(device="cpu")
    return model.predict(X)


def safe_predict_proba(clf, X: np.ndarray) -> np.ndarray:
    if isinstance(clf, xgb.XGBModel) and HAS_GPU:
        clf.set_params(device="cpu")
    return clf.predict_proba(X)[:, 1]


def tune_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_f2 = 0.50, -1.0
    for th in np.linspace(0.15, 0.85, 71):
        pred = (y_prob >= th).astype(int)
        score = fbeta_score(y_true, pred, beta=2, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_th = float(th)
    return best_th


# ==============================================================================
# 7. MAIN LOWO EXECUTION, TABLES & FIGURES
# ==============================================================================
def run_pipeline() -> None:
    raw_df = locate_and_load_dataset()
    winter_df = prepare_winter_data(raw_df)
    df, feature_cols = engineer_winter_features(winter_df)
    print_dataset_summary(df, feature_cols)

    seasons = sorted(df["winter_season"].unique())
    X_all = df[feature_cols].values
    y_reg_all = df["target_pm25_t1"].values
    y_persist_all = df["pm25"].values
    y_cls150_all = df["target_cls_150"].values
    y_cls250_all = df["target_cls_250"].values

    fs_selections = {
        "All Features": [],
        "Filter (MI + mRMR)": [],
        "Wrapper (RFE)": [],
        "Embedded (LASSO + LGBM)": [],
    }
    oof_fs_probs = {k: [] for k in fs_selections}
    oof_fs_targets = []

    reg_records = []
    cls_records = []

    last_fold_ts_df = None
    last_shap_model = None
    last_shap_X = None

    for fold_idx, test_season in enumerate(seasons):
        te_mask = (df["winter_season"] == test_season).values
        tr_mask = ~te_mask

        X_tr_raw, X_te_raw = X_all[tr_mask], X_all[te_mask]
        y_tr_reg, y_te_reg = y_reg_all[tr_mask], y_reg_all[te_mask]
        y_te_persist = y_persist_all[te_mask]
        y_tr_150, y_te_150 = y_cls150_all[tr_mask], y_cls150_all[te_mask]
        y_tr_250, y_te_250 = y_cls250_all[tr_mask], y_cls250_all[te_mask]

        imputer = KNNImputer(n_neighbors=5)
        scaler = RobustScaler()
        X_tr = scaler.fit_transform(imputer.fit_transform(X_tr_raw))
        X_te = scaler.transform(imputer.transform(X_te_raw))

        fold_fs = select_features_in_fold(X_tr, y_tr_reg, feature_cols, top_k=12)
        for fs_name, idx_list in fold_fs.items():
            fs_selections[fs_name].append(idx_list)

            clf_fs = CatBoostClassifier(
                iterations=300,
                learning_rate=0.04,
                depth=6,
                task_type="GPU" if HAS_GPU else "CPU",
                random_seed=SEED,
                verbose=0,
            )
            clf_fs.fit(X_tr[:, idx_list], y_tr_150)
            oof_fs_probs[fs_name].extend(clf_fs.predict_proba(X_te[:, idx_list])[:, 1])

        oof_fs_targets.extend(y_te_150)

        win_idx = fold_fs["Filter (MI + mRMR)"]
        win_names = [feature_cols[i] for i in win_idx]
        X_tr_sel = X_tr[:, win_idx]
        X_te_sel = X_te[:, win_idx]

        # --- A. Naive Persistence Baseline ---
        peak_mask = y_te_reg >= 150.5
        reg_records.append({
            "Season": test_season,
            "Augmentation": "Baseline",
            "Model": "Naive_Persistence",
            "RMSE": np.sqrt(mean_squared_error(y_te_reg, y_te_persist)),
            "MAE": mean_absolute_error(y_te_reg, y_te_persist),
            "R2": r2_score(y_te_reg, y_te_persist),
            "Peak_RMSE": np.sqrt(mean_squared_error(y_te_reg[peak_mask], y_te_persist[peak_mask]))
            if peak_mask.sum() > 0 else np.nan,
        })

        # --- B. Continuous Regression ---
        reg_predictions_no_aug = {}
        for aug_name, (Xa, ya) in [
            ("No_Aug", (X_tr_sel, y_tr_reg)),
            ("Tail_Aug_250", augment_regression_tail(X_tr_sel, y_tr_reg, tail_threshold=250.5)),
        ]:
            for m_name, model in get_regressors().items():
                model.fit(Xa, ya)
                preds = safe_predict(model, X_te_sel)
                if aug_name == "No_Aug":
                    reg_predictions_no_aug[m_name] = preds
                reg_records.append({
                    "Season": test_season,
                    "Augmentation": aug_name,
                    "Model": m_name,
                    "RMSE": np.sqrt(mean_squared_error(y_te_reg, preds)),
                    "MAE": mean_absolute_error(y_te_reg, preds),
                    "R2": r2_score(y_te_reg, preds),
                    "Peak_RMSE": np.sqrt(mean_squared_error(y_te_reg[peak_mask], preds[peak_mask]))
                    if peak_mask.sum() > 0 else np.nan,
                })

            deep_preds = train_predict_deep_hybrid(Xa, ya, X_te_sel, epochs=35)
            reg_records.append({
                "Season": test_season,
                "Augmentation": aug_name,
                "Model": "ResMLP_1DCNN_GRU",
                "RMSE": np.sqrt(mean_squared_error(y_te_reg, deep_preds)),
                "MAE": mean_absolute_error(y_te_reg, deep_preds),
                "R2": r2_score(y_te_reg, deep_preds),
                "Peak_RMSE": np.sqrt(mean_squared_error(y_te_reg[peak_mask], deep_preds[peak_mask]))
                if peak_mask.sum() > 0 else np.nan,
            })

        # --- C. Episode Classification ---
        for thresh, y_tr_c, y_te_c in [
            (150.5, y_tr_150, y_te_150),
            (250.5, y_tr_250, y_te_250),
        ]:
            if len(np.unique(y_te_c)) < 2:
                continue

            for aug_name, (Xc, yc) in [
                ("No_Aug", (X_tr_sel, y_tr_c)),
                ("SMOTE_ADASYN_Aug", augment_classification_smote(X_tr_sel, y_tr_c)),
            ]:
                cb_probs_te = None
                cb_probs_tr = None

                for c_name, clf in get_classifiers().items():
                    clf.fit(Xc, yc)
                    probs_tr = safe_predict_proba(clf, X_tr_sel)
                    probs_te = safe_predict_proba(clf, X_te_sel)

                    if c_name == "CatBoost_GPU":
                        cb_probs_tr = probs_tr
                        cb_probs_te = probs_te
                        if thresh == 150.5 and aug_name == "No_Aug" and fold_idx == len(seasons) - 1:
                            last_shap_model = clf
                            last_shap_X = pd.DataFrame(X_te_sel, columns=win_names)

                    th_opt = tune_f2_threshold(y_tr_c, probs_tr)
                    preds_te = (probs_te >= th_opt).astype(int)

                    cls_records.append({
                        "Season": test_season,
                        "Threshold": thresh,
                        "Augmentation": aug_name,
                        "Model": c_name,
                        "Precision": precision_score(y_te_c, preds_te, zero_division=0),
                        "Recall": recall_score(y_te_c, preds_te, zero_division=0),
                        "F1": f1_score(y_te_c, preds_te, zero_division=0),
                        "F2": fbeta_score(y_te_c, preds_te, beta=2, zero_division=0),
                        "PR_AUC": average_precision_score(y_te_c, probs_te),
                        "ROC_AUC": roc_auc_score(y_te_c, probs_te),
                    })

                rf_reg = RandomForestRegressor(
                    n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=1
                )
                rf_reg.fit(X_tr_sel, y_tr_reg)
                reg_tr_hat = rf_reg.predict(X_tr_sel)
                reg_te_hat = rf_reg.predict(X_te_sel)

                sig_tr = 1.0 / (1.0 + np.exp(-(reg_tr_hat - thresh) / 20.0))
                sig_te = 1.0 / (1.0 + np.exp(-(reg_te_hat - thresh) / 20.0))

                hyb_tr = 0.65 * cb_probs_tr + 0.35 * sig_tr
                hyb_te = 0.65 * cb_probs_te + 0.35 * sig_te
                th_hyb = tune_f2_threshold(y_tr_c, hyb_tr)
                hyb_pred = (hyb_te >= th_hyb).astype(int)

                cls_records.append({
                    "Season": test_season,
                    "Threshold": thresh,
                    "Augmentation": aug_name,
                    "Model": "TwoStage_Hybrid_Detector",
                    "Precision": precision_score(y_te_c, hyb_pred, zero_division=0),
                    "Recall": recall_score(y_te_c, hyb_pred, zero_division=0),
                    "F1": f1_score(y_te_c, hyb_pred, zero_division=0),
                    "F2": fbeta_score(y_te_c, hyb_pred, beta=2, zero_division=0),
                    "PR_AUC": average_precision_score(y_te_c, hyb_te),
                    "ROC_AUC": roc_auc_score(y_te_c, hyb_te),
                })

                if thresh == 150.5 and aug_name == "No_Aug" and fold_idx == len(seasons) - 1:
                    ts_raw = pd.DataFrame({
                        "date": df.loc[te_mask, "date"].values,
                        "obs": y_te_reg,
                        "pred": reg_predictions_no_aug["RandomForest"],
                        "detected": hyb_pred,
                    })
                    last_fold_ts_df = (
                        ts_raw.groupby("date", as_index=False)
                        .agg({"obs": "mean", "pred": "mean", "detected": "max"})
                        .sort_values("date")
                    )

    reg_df = pd.DataFrame(reg_records)
    cls_df = pd.DataFrame(cls_records)
    reg_df.to_csv(os.path.join(OUTPUT_DIR, "raw_lowo_regression_metrics.csv"), index=False)
    cls_df.to_csv(os.path.join(OUTPUT_DIR, "raw_lowo_classification_metrics.csv"), index=False)

    export_latex_tables(fs_selections, feature_cols, reg_df, cls_df)
    export_figures(last_fold_ts_df, oof_fs_targets, oof_fs_probs, last_shap_model, last_shap_X)
    print(f"[SUCCESS] All updated tables and figures (with tight margins) saved to ./{OUTPUT_DIR}/")


def export_latex_tables(
    fs_selections: dict,
    feature_cols: list[str],
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
) -> None:
    t1_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comparative Feature Selection Subsets, Cross-Winter Jaccard Stability, and Consensus Top-10 Predictors.}",
        r"\label{tab:feature_selection}",
        r"\begin{tabularx}{\textwidth}{l c c >{\raggedright\arraybackslash}X}",
        r"\toprule",
        r"\textbf{Feature Selection Paradigm} & \textbf{Subset Size ($k$)} & \textbf{Jaccard Stability} & \textbf{Consensus Top-10 Predictors} \\",
        r"\midrule",
    ]
    for fs_name, fold_lists in fs_selections.items():
        stab = compute_jaccard_stability(fold_lists)
        counts = pd.Series([i for sub in fold_lists for i in sub]).value_counts()
        top10 = [feature_cols[i].replace("_", r"\_") for i in counts.index[:10]]
        top10_str = ", ".join([f"\\texttt{{{f}}}" for f in top10])
        k_val = len(fold_lists[0]) if fold_lists else 0
        t1_lines.append(f"{fs_name} & {k_val} & {stab:.3f} & {top10_str} \\\\")
    t1_lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    with open(os.path.join(OUTPUT_DIR, "table1_feature_selection.tex"), "w") as f:
        f.write("\n".join(t1_lines))

    reg_sum = (
        reg_df.groupby(["Augmentation", "Model"])[["RMSE", "MAE", "R2", "Peak_RMSE"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Next-Day ($t+1$) $\text{PM}_{2.5}$ Regression Performance (Mean $\pm$ SD across LOWO Winters, Filter MI+mRMR Subset).}",
        r"\label{tab:regression_perf}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Regime} & \textbf{Model} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{Peak-Episode RMSE} \\",
        r"\midrule",
    ]
    for _, r in reg_sum.iterrows():
        aug = str(r[("Augmentation", "")]).replace("_", r"\_")
        mod = str(r[("Model", "")]).replace("_", r"\_")
        rmse = f"${r[('RMSE', 'mean')]:.2f} \\pm {r[('RMSE', 'std')]:.2f}$"
        mae = f"${r[('MAE', 'mean')]:.2f} \\pm {r[('MAE', 'std')]:.2f}$"
        r2 = f"${r[('R2', 'mean')]:.3f} \\pm {r[('R2', 'std')]:.3f}$"
        prmse = f"${r[('Peak_RMSE', 'mean')]:.2f} \\pm {r[('Peak_RMSE', 'std')]:.2f}$"
        t2_lines.append(f"{aug} & {mod} & {rmse} & {mae} & {r2} & {prmse} \\\\")
    t2_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    with open(os.path.join(OUTPUT_DIR, "table2_regression.tex"), "w") as f:
        f.write("\n".join(t2_lines))

    cls_sum = (
        cls_df.groupby(["Threshold", "Augmentation", "Model"])[
            ["Precision", "Recall", "F1", "F2", "PR_AUC", "ROC_AUC"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    t3_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Next-Day High-Pollution Episode Detection Across US EPA Very Unhealthy ($\ge 150.5~\mu\text{g/m}^3$) and Hazardous ($\ge 250.5~\mu\text{g/m}^3$) Thresholds.}",
        r"\label{tab:classification_perf}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccccc}",
        r"\toprule",
        r"\textbf{Threshold} & \textbf{Augmentation} & \textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{$F_1$} & \textbf{$F_2$} & \textbf{PR-AUC} & \textbf{ROC-AUC} \\",
        r"\midrule",
    ]
    for _, r in cls_sum.iterrows():
        th = f"$\\ge {r[('Threshold', '')]:.1f}$"
        aug = str(r[("Augmentation", "")]).replace("_", r"\_")
        mod = str(r[("Model", "")]).replace("_", r"\_")
        p = f"${r[('Precision', 'mean')]:.3f} \\pm {r[('Precision', 'std')]:.3f}$"
        rec = f"${r[('Recall', 'mean')]:.3f} \\pm {r[('Recall', 'std')]:.3f}$"
        f1 = f"${r[('F1', 'mean')]:.3f} \\pm {r[('F1', 'std')]:.3f}$"
        f2 = f"${r[('F2', 'mean')]:.3f} \\pm {r[('F2', 'std')]:.3f}$"
        pr = f"${r[('PR_AUC', 'mean')]:.3f} \\pm {r[('PR_AUC', 'std')]:.3f}$"
        roc = f"${r[('ROC_AUC', 'mean')]:.3f} \\pm {r[('ROC_AUC', 'std')]:.3f}$"
        t3_lines.append(f"{th} & {aug} & {mod} & {p} & {rec} & {f1} & {f2} & {pr} & {roc} \\\\")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    with open(os.path.join(OUTPUT_DIR, "table3_classification.tex"), "w") as f:
        f.write("\n".join(t3_lines))


def export_figures(
    ts_df: pd.DataFrame,
    oof_targets: list,
    oof_probs: dict,
    shap_model,
    shap_X: pd.DataFrame,
) -> None:
    # Figure 1: Time Series & Episode Detection
    if ts_df is not None and not ts_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(ts_df["date"], ts_df["obs"], label="Observed PM2.5(t+1)", linewidth=1.6)
        ax.plot(ts_df["date"], ts_df["pred"], "--", label="Predicted PM2.5(t+1) (Random Forest)", linewidth=1.4)
        ax.axhline(150.5, color="firebrick", linestyle=":", label="US EPA Very Unhealthy (150.5 µg/m³)")

        actual_ep = ts_df["obs"] >= 150.5
        det_ep = actual_ep & (ts_df["detected"] == 1)
        miss_ep = actual_ep & (ts_df["detected"] == 0)

        ax.scatter(ts_df.loc[det_ep, "date"], ts_df.loc[det_ep, "obs"], color="green", zorder=5, label="Detected Episode")
        ax.scatter(ts_df.loc[miss_ep, "date"], ts_df.loc[miss_ep, "obs"], color="crimson", marker="x", s=55, zorder=6, label="Missed Episode")

        ax.set_title("Next-Day Winter PM2.5 Forecast & Episode Detection (Held-Out Test Winter)", pad=10)
        ax.set_xlabel("Date", labelpad=6)
        ax.set_ylabel("Concentration (µg/m³)", labelpad=6)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.savefig(os.path.join(OUTPUT_DIR, "fig1_timeseries_episodes.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(os.path.join(OUTPUT_DIR, "fig1_timeseries_episodes.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)

    # Figure 2: Precision-Recall Curves Across Feature Selection Regimes
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    y_true_oof = np.array(oof_targets)
    for fs_name, probs in oof_probs.items():
        y_prob_oof = np.array(probs)
        prec, rec, _ = precision_recall_curve(y_true_oof, y_prob_oof)
        ap = average_precision_score(y_true_oof, y_prob_oof)
        ax.plot(rec, prec, linewidth=1.6, label=f"{fs_name} (PR-AUC = {ap:.3f})")

    ax.set_title("Precision-Recall Curves Across Feature Selection Regimes (Out-of-Fold)", pad=10)
    ax.set_xlabel("Recall (Sensitivity)", labelpad=6)
    ax.set_ylabel("Precision (PPV)", labelpad=6)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_pr_curves.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_pr_curves.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Figure 3: SHAP Beeswarm Summary
    if shap_model is not None and shap_X is not None:
        explainer = shap.TreeExplainer(shap_model)
        shap_vals = explainer.shap_values(shap_X)
        plt.figure(figsize=(7.8, 5.4))
        shap.summary_plot(shap_vals, shap_X, show=False)
        plt.title("SHAP Feature Impact on Next-Day Winter High-Pollution Episodes", pad=10)
        plt.savefig(os.path.join(OUTPUT_DIR, "fig3_shap_beeswarm.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.15)
        plt.savefig(os.path.join(OUTPUT_DIR, "fig3_shap_beeswarm.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
        plt.close()


if __name__ == "__main__":
    run_pipeline()
