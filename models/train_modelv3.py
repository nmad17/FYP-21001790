"""
train_modelv3.py
Ensemble model (LightGBM + Logistic Regression) for fatigue detection
"""

import os
import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib

# config
data_file = "data/features.csv"
save_path = "models/fatigue_video_ensemble_v3.pkl"
random_seed = 42
num_folds = 5


def add_temporal_feats(dataframe):
    df = dataframe.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    for col in ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen"]:
        if col in df.columns:
            df[col] = df[col].astype("float32").ffill().bfill().fillna(0.0)
    
    for f in ["EAR", "MAR", "PERCLOS"]:
        d = df.groupby("Video", sort=False)[f].diff().fillna(0.0).astype("float32")
        t = df.groupby("Video", sort=False)[f].rolling(5, min_periods=1).mean()
        t = t.reset_index(level=0, drop=True).astype("float32")
        df["d" + f] = d
        df[f + "_trend"] = t
    
    return df


def ewma_transform(x, alpha=0.2):
    return x.ewm(alpha=alpha, adjust=False).mean()

def rolling_median(x, window=5):
    return x.rolling(window=window, min_periods=1, center=False).median()

def get_longest_run(cond):
    best = current = 0
    for v in cond:
        if v:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)

def frac_true(cond):
    n = len(cond)
    return float(cond.sum() / n) if n else 0.0

def calc_iqr(s):
    return float(s.quantile(0.75) - s.quantile(0.25))

def safe_std(s):
    return float(s.std(ddof=0)) if len(s) > 1 else 0.0


# load data
df = pd.read_csv(data_file).sort_values(["Video", "t_video"]).reset_index(drop=True)
df = add_temporal_feats(df)

feature_cols = [
    "EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen",
    "dEAR", "dMAR", "dPERCLOS", "EAR_trend", "MAR_trend", "PERCLOS_trend"
]

X_all = df[feature_cols].values
label_enc = LabelEncoder()
y_all = label_enc.fit_transform(df["Label"].values)
video_ids = df["Video"].values

print(f"Loaded {len(df)} windows from {df['Video'].nunique()} videos")
print(f"Features: {feature_cols}")


# window level oof with lgbm + logreg
gkf = GroupKFold(n_splits=num_folds)
oof_lgb = np.zeros(len(df), dtype=np.float32)
oof_log = np.zeros(len(df), dtype=np.float32)

models_lgb: List[Tuple[StandardScaler, LGBMClassifier]] = []
models_log: List[Tuple[StandardScaler, LogisticRegression]] = []

for fold_num, (train_idx, val_idx) in enumerate(gkf.split(X_all, y_all, video_ids), 1):
    # lgbm
    sc1 = StandardScaler()
    X_train_s = sc1.fit_transform(X_all[train_idx])
    X_val_s = sc1.transform(X_all[val_idx])
    
    lgb = LGBMClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=-1,
        num_leaves=48, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=random_seed + fold_num, n_jobs=-1
    )
    lgb.fit(X_train_s, y_all[train_idx])
    oof_lgb[val_idx] = lgb.predict_proba(X_val_s)[:, 1]
    models_lgb.append((sc1, lgb))
    
    # logreg
    sc2 = StandardScaler()
    X_train_s2 = sc2.fit_transform(X_all[train_idx])
    X_val_s2 = sc2.transform(X_all[val_idx])
    
    logreg = LogisticRegression(max_iter=400, class_weight="balanced", random_state=random_seed + fold_num)
    logreg.fit(X_train_s2, y_all[train_idx])
    oof_log[val_idx] = logreg.predict_proba(X_val_s2)[:, 1]
    models_log.append((sc2, logreg))
    
    print(f"[Fold {fold_num}/{num_folds}] window models done")

print("\n" + "="*50)
print("WINDOW-LEVEL RESULTS (Ensemble)")
print("="*50)
y_oof_pred = (0.5 * (oof_lgb + oof_log) >= 0.5).astype(int)
print(classification_report(y_all, y_oof_pred, target_names=label_enc.classes_))


# smooth probs by video
df["p_lgb"] = oof_lgb
df["p_log"] = oof_log
df["p_mean"] = 0.5 * (df["p_lgb"] + df["p_log"])

for col in ["p_lgb", "p_log", "p_mean"]:
    df[col + "_ewma"] = df.groupby("Video", sort=False)[col].transform(lambda s: ewma_transform(s, 0.2))
    df[col + "_med5"] = df.groupby("Video", sort=False)[col].transform(lambda s: rolling_median(s, 5))


# build video level features
def get_last_portion(dfw, frac=0.25):
    n = len(dfw)
    start = int(max(0, np.floor((1.0 - frac) * n)))
    return dfw.iloc[start:]


def build_video_table(window_df):
    rows = []
    threshold_grid = [0.40, 0.45, 0.50, 0.55, 0.60]
    
    for vid, g in window_df.groupby("Video", sort=False):
        yv = int(g["Label"].mode()[0] == label_enc.classes_[1])
        glast = get_last_portion(g)
        
        feat = {"Video": vid, "y": yv, "n_rows": int(len(g))}
        
        # raw stats
        for nm in ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq"]:
            s = g[nm]
            feat[nm + "_mean"] = float(s.mean())
            feat[nm + "_std"] = safe_std(s)
            feat[nm + "_p90"] = float(s.quantile(0.90))
            feat[nm + "_min"] = float(s.min())
            feat[nm + "_max"] = float(s.max())
            sl = glast[nm]
            feat[nm + "_last_mean"] = float(sl.mean())
            feat[nm + "_last_p90"] = float(sl.quantile(0.90))
        
        # prob streams
        prob_cols = [
            "p_lgb", "p_log", "p_mean",
            "p_lgb_ewma", "p_log_ewma", "p_mean_ewma",
            "p_lgb_med5", "p_log_med5", "p_mean_med5"
        ]
        
        for col in prob_cols:
            s = g[col]
            feat[col + "_mean"] = float(s.mean())
            feat[col + "_median"] = float(s.median())
            feat[col + "_p90"] = float(s.quantile(0.90))
            feat[col + "_std"] = safe_std(s)
            feat[col + "_iqr"] = calc_iqr(s)
            
            sl = glast[col]
            feat[col + "_last_mean"] = float(sl.mean())
            feat[col + "_last_p90"] = float(sl.quantile(0.90))
            
            for t in threshold_grid:
                cond = s.values >= t
                feat[f"{col}_frac_ge_{t:.2f}"] = frac_true(cond)
                feat[f"{col}_run_ge_{t:.2f}"] = float(get_longest_run(cond))
        
        rows.append(feat)
    
    return pd.DataFrame(rows)


video_df = build_video_table(df)
y_video = video_df["y"].values
video_feature_cols = [c for c in video_df.columns if c not in ["Video", "y"]]
X_video = video_df[video_feature_cols].values


# video head with nested oof
n_splits = min(5, max(3, video_df.shape[0] // 40))
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
video_clfs = []
oof_video = np.zeros(len(video_df), dtype=np.float32)

for fold_num, (train_idx, val_idx) in enumerate(skf.split(X_video, y_video), 1):
    clf = HistGradientBoostingClassifier(
        max_depth=None, learning_rate=0.06, max_iter=700,
        l2_regularization=0.0, min_samples_leaf=20,
        random_state=random_seed + fold_num
    )
    clf.fit(X_video[train_idx], y_video[train_idx])
    oof_video[val_idx] = clf.predict_proba(X_video[val_idx])[:, 1]
    video_clfs.append(clf)
    print(f"[Video fold {fold_num}/{n_splits}] done")


# find best threshold
grid = np.linspace(0.35, 0.70, 141)
accs = [((oof_video >= t).astype(int) == y_video).mean() for t in grid]
best_idx = int(np.argmax(accs))
best_threshold = float(grid[best_idx])
best_acc = float(accs[best_idx])

print("\n" + "="*50)
print("VIDEO-LEVEL RESULTS (Ensemble v3)")
print("="*50)
print(classification_report(y_video, (oof_video >= best_threshold).astype(int), target_names=label_enc.classes_))
print(f"\nVideo OOF Accuracy: {100*best_acc:.2f}% | threshold={best_threshold:.3f} | Videos={len(video_df)}")


# final video model
final_video_model = HistGradientBoostingClassifier(
    max_depth=None, learning_rate=0.06, max_iter=700,
    l2_regularization=0.0, min_samples_leaf=20,
    random_state=random_seed
).fit(X_video, y_video)


# save
os.makedirs(os.path.dirname(save_path), exist_ok=True)
artifact = {
    "kind": "v3",
    "window_model": {"lgb": models_lgb, "log": models_log},
    "window_scaler": None,
    "window_features": feature_cols,
    "video_features": video_feature_cols,
    "video_model_raw": final_video_model,
    "video_iso": None,
    "video_tau": best_threshold,
    "label_encoder": label_enc,
}
joblib.dump(artifact, save_path)
print(f"\nSaved model to: {save_path}")