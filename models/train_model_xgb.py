"""
train_model_xgb.py
XGBoost model for fatigue detection with tail labeling
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.base import clone
import joblib

# config
data_file = "data/features.csv"
save_path = "models/fatigue_video_xgb.pkl"
random_seed = 42
num_folds = 5


def add_temporal_feats(dataframe):
    df = dataframe.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    for col in ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen"]:
        if col in df.columns:
            df[col] = df[col].astype("float32").ffill().bfill().fillna(0.0)
    
    for f in ["EAR", "MAR", "PERCLOS"]:
        df["d" + f] = df.groupby("Video", sort=False)[f].diff().fillna(0.0).astype("float32")
        rolling = df.groupby("Video", sort=False)[f].rolling(5, min_periods=1).mean()
        df[f + "_trend"] = rolling.reset_index(level=0, drop=True).astype("float32")
    
    return df


def ewma_transform(s, alpha=0.2):
    return s.ewm(alpha=alpha, adjust=False).mean()

def med5_transform(s):
    return s.rolling(5, min_periods=1).median()

def calc_iqr(s):
    return float(s.quantile(0.75) - s.quantile(0.25))

def safe_std(s):
    return float(s.std(ddof=0)) if len(s) > 1 else 0.0

def get_last_portion(df, frac=0.25):
    n = len(df)
    start = int(max(0, np.floor((1.0 - frac) * n)))
    return df.iloc[start:]

def get_longest_run(cond):
    best = current = 0
    for v in cond:
        if v:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def find_best_threshold_f1(y_true, scores, lo=0.30, hi=0.70, steps=161):
    """find threshold that maximizes F1 for fatigued class"""
    grid = np.linspace(lo, hi, steps)
    best_f1 = -1.0
    best_t = 0.5
    best_stats = (0.0, 0.0, 0.0)
    
    for t in grid:
        y_hat = (scores >= t).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_hat, average=None, labels=[0, 1], zero_division=0
        )
        f1_pos = f1[1]
        if f1_pos > best_f1:
            best_f1 = f1_pos
            best_t = float(t)
            best_stats = (prec[1], rec[1], f1[1])
    
    return best_t, best_stats


# load data
df = pd.read_csv(data_file).sort_values(["Video", "t_video"]).reset_index(drop=True)
df = add_temporal_feats(df)

feature_cols = [
    "EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen",
    "dEAR", "dMAR", "dPERCLOS", "EAR_trend", "MAR_trend", "PERCLOS_trend"
]

X = df[feature_cols].values
label_enc = LabelEncoder()
y = label_enc.fit_transform(df["Label"])
video_ids = df["Video"].values

print(f"Loaded {len(df)} windows from {df['Video'].nunique()} videos")
print(f"Features: {feature_cols}")


# window level cv with class weighting
gkf = GroupKFold(n_splits=num_folds)
oof_preds = np.zeros(len(df), dtype=np.float32)
trained_models = []

for fold_num, (train_idx, val_idx) in enumerate(gkf.split(X, y, video_ids), 1):
    y_train = y[train_idx]
    pos_count = (y_train == 1).sum()
    neg_count = (y_train == 0).sum()
    scale_pos_weight = float(neg_count / max(pos_count, 1))
    
    xgb = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=random_seed + fold_num, n_jobs=-1,
        tree_method="hist", scale_pos_weight=scale_pos_weight
    )
    
    xgb.fit(X[train_idx], y_train)
    oof_preds[val_idx] = xgb.predict_proba(X[val_idx])[:, 1]
    trained_models.append((None, xgb))
    print(f"[Fold {fold_num}/{num_folds}] window done, spw={scale_pos_weight:.3f}")


# window eval
y_pred_window = (oof_preds >= 0.5).astype(int)
print("\n" + "="*50)
print("WINDOW-LEVEL RESULTS (XGB)")
print("="*50)
print(classification_report(y, y_pred_window, target_names=label_enc.classes_, digits=2))
print("Confusion matrix:")
print(confusion_matrix(y, y_pred_window))


# attach probs
df["p_xgb"] = oof_preds
df["p_xgb_ewma"] = df.groupby("Video")["p_xgb"].transform(lambda s: ewma_transform(s, 0.2))
df["p_xgb_med5"] = df.groupby("Video")["p_xgb"].transform(med5_transform)
df["p_mean"] = df["p_xgb"]
df["p_mean_ewma"] = df["p_xgb_ewma"]
df["p_mean_med5"] = df["p_xgb_med5"]


# build video level with tail labeling
thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

def build_video_features(window_df):
    rows = []
    prob_cols = ["p_xgb", "p_mean", "p_xgb_ewma", "p_xgb_med5", "p_mean_ewma", "p_mean_med5"]
    raw_cols = ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq"]
    
    for vid, g in window_df.groupby("Video", sort=False):
        # use tail labeling - check if last 25% has fatigue
        tail = get_last_portion(g, frac=0.25)
        fatigue_ratio = (tail["Label"] == label_enc.classes_[1]).mean()
        yv = int(fatigue_ratio >= 0.30)  # fatigued if 30%+ of tail is fatigued
        
        r = {"Video": vid, "y": yv, "n_rows": int(len(g))}
        gl = tail
        
        # raw feature stats
        for nm in raw_cols:
            s = g[nm]
            r[nm + "_mean"] = float(s.mean())
            r[nm + "_std"] = safe_std(s)
            r[nm + "_p90"] = float(s.quantile(0.90))
            r[nm + "_min"] = float(s.min())
            r[nm + "_max"] = float(s.max())
            sl = gl[nm]
            r[nm + "_last_mean"] = float(sl.mean())
            r[nm + "_last_p90"] = float(sl.quantile(0.90))
        
        # extra PERCLOS features
        if "PERCLOS" in g.columns:
            per_s = g["PERCLOS"]
            r["PERCLOS_frac_high"] = float((per_s > 0.6).mean()) if len(per_s) else 0.0
            r["PERCLOS_run_high"] = float(get_longest_run(per_s > 0.6))
            
            dper = per_s.diff().fillna(0.0)
            r["PERCLOS_trend_mean"] = float(dper.mean()) if len(dper) else 0.0
            r["PERCLOS_trend_std"] = float(dper.std(ddof=0)) if len(dper) > 1 else 0.0
            
            per_tail = gl["PERCLOS"]
            if len(per_tail):
                r["PERCLOS_last_frac_high"] = float((per_tail > 0.6).mean())
                r["PERCLOS_last_run_high"] = float(get_longest_run(per_tail > 0.6))
            else:
                r["PERCLOS_last_frac_high"] = 0.0
                r["PERCLOS_last_run_high"] = 0.0
        else:
            r["PERCLOS_frac_high"] = 0.0
            r["PERCLOS_run_high"] = 0.0
            r["PERCLOS_trend_mean"] = 0.0
            r["PERCLOS_trend_std"] = 0.0
            r["PERCLOS_last_frac_high"] = 0.0
            r["PERCLOS_last_run_high"] = 0.0
        
        # prob stats
        for col in prob_cols:
            s = g[col]
            r[col + "_mean"] = float(s.mean())
            r[col + "_median"] = float(s.median())
            r[col + "_p90"] = float(s.quantile(0.90))
            r[col + "_std"] = safe_std(s)
            r[col + "_iqr"] = calc_iqr(s)
            
            weights = np.linspace(0.5, 1.5, len(s)) if len(s) else np.array([1.0])
            r[col + "_wlate"] = float(np.average(s.values, weights=weights))
            
            sl = gl[col]
            r[col + "_last_mean"] = float(sl.mean())
            r[col + "_last_p90"] = float(sl.quantile(0.90))
            
            for t in thresholds:
                cond = s.values >= t
                r[f"{col}_frac_ge_{t:.2f}"] = float(cond.mean()) if len(s) else 0.0
                r[f"{col}_run_ge_{t:.2f}"] = float(get_longest_run(cond))
        
        rows.append(r)
    
    return pd.DataFrame(rows)


video_df = build_video_features(df)
y_video = video_df["y"].values
video_feature_cols = [c for c in video_df.columns if c not in ["Video", "y"]]
X_video = video_df[video_feature_cols].values


# video level model
base_model = HistGradientBoostingClassifier(
    learning_rate=0.06, max_iter=800, min_samples_leaf=16,
    l2_regularization=0.0, random_state=random_seed
)

n_outer = min(5, max(3, video_df.shape[0] // 40))
outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=random_seed)
oof_calibrated = np.zeros(len(video_df), dtype=np.float32)

for fold_num, (train_idx, val_idx) in enumerate(outer_cv.split(X_video, y_video), 1):
    b = clone(base_model).fit(X_video[train_idx], y_video[train_idx])
    raw_va = b.predict_proba(X_video[val_idx])[:, 1]
    
    # nested calibration
    n_inner = min(4, max(3, len(train_idx) // 40))
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_seed + fold_num)
    
    inner_raw, inner_y = [], []
    for tr2, va2 in inner_cv.split(X_video[train_idx], y_video[train_idx]):
        b2 = clone(base_model).fit(X_video[train_idx][tr2], y_video[train_idx][tr2])
        inner_raw.append(b2.predict_proba(X_video[train_idx][va2])[:, 1])
        inner_y.append(y_video[train_idx][va2])
    
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.concatenate(inner_raw), np.concatenate(inner_y))
    oof_calibrated[val_idx] = iso.predict(raw_va)
    print(f"[Video fold {fold_num}/{n_outer}] nested calibration done")


best_threshold, (prec, rec, f1) = find_best_threshold_f1(y_video, oof_calibrated)
y_pred_video = (oof_calibrated >= best_threshold).astype(int)

print("\n" + "="*50)
print("VIDEO-LEVEL RESULTS (XGB tail-label)")
print("="*50)
print(classification_report(y_video, y_pred_video, target_names=["Alert", "Fatigued"], digits=2))
print("Confusion matrix:")
print(confusion_matrix(y_video, y_pred_video))

acc_video = (y_pred_video == y_video).mean()
print(f"\nVideo OOF Accuracy: {100*acc_video:.2f}% | threshold={best_threshold:.3f} | Videos={len(video_df)}")


# save
final_video_model = clone(base_model).fit(X_video, y_video)

n_cal = min(5, max(3, video_df.shape[0] // 40))
cal_cv = StratifiedKFold(n_splits=n_cal, shuffle=True, random_state=random_seed + 777)
raw_all = np.zeros(len(video_df), dtype=np.float32)

for tr, va in cal_cv.split(X_video, y_video):
    m = clone(base_model).fit(X_video[tr], y_video[tr])
    raw_all[va] = m.predict_proba(X_video[va])[:, 1]

final_calibrator = IsotonicRegression(out_of_bounds="clip")
final_calibrator.fit(raw_all, y_video)

os.makedirs(os.path.dirname(save_path), exist_ok=True)
artifact = {
    "kind": "xgb",
    "window_model": {"folds": trained_models},
    "window_features": feature_cols,
    "video_features": video_feature_cols,
    "video_model_raw": final_video_model,
    "video_iso": final_calibrator,
    "video_tau": float(best_threshold),
    "label_encoder": label_enc,
}
joblib.dump(artifact, save_path)
print(f"\nSaved model to: {save_path}")