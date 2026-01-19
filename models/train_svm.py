"""
train_svm.py
SVM model for fatigue detection
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.base import clone
import joblib

# config
data_file = "data/features.csv"
save_path = "models/fatigue_video_svm.pkl"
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


# window level cv
gkf = GroupKFold(n_splits=num_folds)
oof_preds = np.zeros(len(df), dtype=np.float32)
trained_models = []

for fold_num, (train_idx, val_idx) in enumerate(gkf.split(X, y, video_ids), 1):
    sc = StandardScaler()
    X_train = sc.fit_transform(X[train_idx])
    X_val = sc.transform(X[val_idx])
    
    svm = SVC(
        C=2.0, kernel="rbf", gamma="scale",
        probability=True, class_weight="balanced",
        random_state=random_seed + fold_num
    )
    svm.fit(X_train, y[train_idx])
    oof_preds[val_idx] = svm.predict_proba(X_val)[:, 1]
    trained_models.append((sc, svm))
    print(f"[Fold {fold_num}/{num_folds}] window done")


# window eval
y_pred_window = (oof_preds >= 0.5).astype(int)
print("\n" + "="*50)
print("WINDOW-LEVEL RESULTS (SVM)")
print("="*50)
print(classification_report(y, y_pred_window, target_names=label_enc.classes_, digits=2))
print("Confusion matrix:")
print(confusion_matrix(y, y_pred_window))


# attach probs
df["p_svm"] = oof_preds
df["p_svm_ewma"] = df.groupby("Video")["p_svm"].transform(lambda s: s.ewm(alpha=0.2, adjust=False).mean())
df["p_svm_med5"] = df.groupby("Video")["p_svm"].transform(lambda s: s.rolling(5, min_periods=1).median())
df["p_mean"] = df["p_svm"]
df["p_mean_ewma"] = df["p_svm_ewma"]
df["p_mean_med5"] = df["p_svm_med5"]


# helpers
def get_last_portion(df, frac=0.25):
    n = len(df)
    start = int(max(0, np.floor((1.0 - frac) * n)))
    return df.iloc[start:]

def safe_std(s):
    return float(s.std(ddof=0)) if len(s) > 1 else 0.0

def calc_iqr(s):
    return float(s.quantile(0.75) - s.quantile(0.25))

def get_longest_run(cond):
    best = current = 0
    for v in cond:
        if v:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


# build video level
thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

def build_video_features(window_df):
    rows = []
    prob_cols = ["p_svm", "p_mean", "p_svm_ewma", "p_svm_med5", "p_mean_ewma", "p_mean_med5"]
    raw_cols = ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq"]
    
    for vid, g in window_df.groupby("Video", sort=False):
        yv = int(g["Label"].mode()[0] == label_enc.classes_[1])
        gl = get_last_portion(g)
        
        r = {"Video": vid, "y": yv, "n_rows": int(len(g))}
        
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


# find best threshold
grid = np.linspace(0.30, 0.70, 161)
accs = [((oof_calibrated >= t).astype(int) == y_video).mean() for t in grid]
best_idx = int(np.argmax(accs))
best_threshold = float(grid[best_idx])
best_acc = float(accs[best_idx])


# video eval
y_pred_video = (oof_calibrated >= best_threshold).astype(int)
print("\n" + "="*50)
print("VIDEO-LEVEL RESULTS (SVM)")
print("="*50)
print(classification_report(y_video, y_pred_video, target_names=label_enc.classes_, digits=2))
print("Confusion matrix:")
print(confusion_matrix(y_video, y_pred_video))
print(f"\nVideo OOF Accuracy: {100*best_acc:.2f}% | threshold={best_threshold:.3f} | Videos={len(video_df)}")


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
    "kind": "svm",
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