"""
train_model_dl.py
Deep learning model for fatigue detection
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.base import clone
import joblib

# config
data_file = "data/features.csv"
save_path = "models/fatigue_video_dl.pkl"
random_seed = 42
num_folds = 5

tf.random.set_seed(random_seed)


def add_temporal_feats(dataframe):
    """add delta and trend features per video"""
    df = dataframe.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    cols_to_fill = ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen"]
    for col in cols_to_fill:
        if col in df.columns:
            df[col] = df[col].astype("float32").ffill().bfill().fillna(0.0)
    
    for f in ["EAR", "MAR", "PERCLOS"]:
        df["d" + f] = df.groupby("Video", sort=False)[f].diff().fillna(0.0).astype("float32")
        rolling = df.groupby("Video", sort=False)[f].rolling(5, min_periods=1).mean()
        df[f + "_trend"] = rolling.reset_index(level=0, drop=True).astype("float32")
    
    return df


def create_mlp(input_dim):
    """build the neural network"""
    from tensorflow.keras import layers, models, regularizers
    
    inp = layers.Input(shape=(input_dim,))
    x = layers.BatchNormalization()(inp)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation="sigmoid")(x)
    
    model = models.Model(inp, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


# load data
print("Loading data...")
df = pd.read_csv(data_file)
df = df.sort_values(["Video", "t_video"]).reset_index(drop=True)
df = add_temporal_feats(df)

feature_cols = [
    "EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen",
    "dEAR", "dMAR", "dPERCLOS", "EAR_trend", "MAR_trend", "PERCLOS_trend"
]

X = df[feature_cols].values.astype("float32")
label_enc = LabelEncoder()
y = label_enc.fit_transform(df["Label"]).astype("float32")
video_ids = df["Video"].values

print(f"Loaded {len(df)} windows from {df['Video'].nunique()} videos")
print(f"Features: {feature_cols}")


# window level training
gkf = GroupKFold(n_splits=num_folds)
oof_preds = np.zeros(len(df), dtype=np.float32)
trained_models = []

print("\nTraining window-level model...")
for fold_num, (train_idx, val_idx) in enumerate(gkf.split(X, y, video_ids), 1):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    
    mlp = create_mlp(X_train.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
    
    mlp.fit(
        X_train, y[train_idx],
        validation_data=(X_val, y[val_idx]),
        epochs=80, batch_size=256, verbose=0,
        callbacks=[early_stop]
    )
    
    preds = mlp.predict(X_val, verbose=0).ravel()
    oof_preds[val_idx] = preds.astype(np.float32)
    trained_models.append((scaler, mlp))
    print(f"  Fold {fold_num}/{num_folds} done")


# window level eval
threshold = 0.5
y_true = y.astype(int)
y_pred = (oof_preds >= threshold).astype(int)

print("\n" + "="*50)
print("WINDOW-LEVEL RESULTS")
print("="*50)
print(classification_report(y_true, y_pred, target_names=label_enc.classes_, digits=2))
print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred))


# probability smoothing
df["p_dl"] = oof_preds
df["p_dl_ewma"] = df.groupby("Video")["p_dl"].transform(lambda s: s.ewm(alpha=0.2, adjust=False).mean())
df["p_dl_med5"] = df.groupby("Video")["p_dl"].transform(lambda s: s.rolling(5, min_periods=1).median())
df["p_mean"] = df["p_dl"]
df["p_mean_ewma"] = df["p_dl_ewma"]
df["p_mean_med5"] = df["p_dl_med5"]


# helper funcs
def get_last_portion(data, fraction=0.25):
    n = len(data)
    start_idx = int(max(0, np.floor((1.0 - fraction) * n)))
    return data.iloc[start_idx:]

def safe_std(series):
    return float(series.std(ddof=0)) if len(series) > 1 else 0.0

def calc_iqr(series):
    return float(series.quantile(0.75) - series.quantile(0.25))

def get_longest_run(condition_array):
    max_run = current = 0
    for val in condition_array:
        if val:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return int(max_run)


thresholds_list = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

def aggregate_video_features(window_df):
    """aggregate window features to video level"""
    rows = []
    prob_cols = ["p_dl", "p_mean", "p_dl_ewma", "p_dl_med5", "p_mean_ewma", "p_mean_med5"]
    raw_cols = ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq"]
    
    for video_name, group in window_df.groupby("Video", sort=False):
        video_label = int(group["Label"].mode()[0] == label_enc.classes_[1])
        last_part = get_last_portion(group)
        
        row = {"Video": video_name, "y": video_label, "n_rows": int(len(group))}
        
        for feat in raw_cols:
            s = group[feat]
            row[feat + "_mean"] = float(s.mean())
            row[feat + "_std"] = safe_std(s)
            row[feat + "_p90"] = float(s.quantile(0.90))
            row[feat + "_min"] = float(s.min())
            row[feat + "_max"] = float(s.max())
            sl = last_part[feat]
            row[feat + "_last_mean"] = float(sl.mean())
            row[feat + "_last_p90"] = float(sl.quantile(0.90))
        
        for col in prob_cols:
            s = group[col]
            row[col + "_mean"] = float(s.mean())
            row[col + "_median"] = float(s.median())
            row[col + "_p90"] = float(s.quantile(0.90))
            row[col + "_std"] = safe_std(s)
            row[col + "_iqr"] = calc_iqr(s)
            
            if len(s) > 0:
                weights = np.linspace(0.5, 1.5, len(s))
                row[col + "_wlate"] = float(np.average(s.values, weights=weights))
            else:
                row[col + "_wlate"] = 0.0
            
            sl = last_part[col]
            row[col + "_last_mean"] = float(sl.mean())
            row[col + "_last_p90"] = float(sl.quantile(0.90))
            
            for t in thresholds_list:
                above = s.values >= t
                row[f"{col}_frac_ge_{t:.2f}"] = float(above.mean()) if len(s) else 0.0
                row[f"{col}_run_ge_{t:.2f}"] = float(get_longest_run(above))
        
        rows.append(row)
    
    return pd.DataFrame(rows)


# build video level df
print("\nBuilding video-level features...")
video_df = aggregate_video_features(df)
y_video = video_df["y"].values
video_feature_cols = [c for c in video_df.columns if c not in ["Video", "y"]]
X_video = video_df[video_feature_cols].values

print(f"Video dataset: {len(video_df)} videos, {len(video_feature_cols)} features")


# video level model
base_model = HistGradientBoostingClassifier(
    learning_rate=0.06, max_iter=800, min_samples_leaf=16,
    l2_regularization=0.0, random_state=random_seed
)

n_outer = min(5, max(3, video_df.shape[0] // 40))
outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=random_seed)
oof_calibrated = np.zeros(len(video_df), dtype=np.float32)

print("\nTraining video-level model...")
for fold_num, (train_idx, val_idx) in enumerate(outer_cv.split(X_video, y_video), 1):
    model = clone(base_model)
    model.fit(X_video[train_idx], y_video[train_idx])
    raw_probs = model.predict_proba(X_video[val_idx])[:, 1]
    
    # nested calibration
    n_inner = min(4, max(3, len(train_idx) // 40))
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_seed + fold_num)
    
    inner_probs = []
    inner_labels = []
    for tr2, va2 in inner_cv.split(X_video[train_idx], y_video[train_idx]):
        inner_model = clone(base_model)
        inner_model.fit(X_video[train_idx][tr2], y_video[train_idx][tr2])
        inner_probs.append(inner_model.predict_proba(X_video[train_idx][va2])[:, 1])
        inner_labels.append(y_video[train_idx][va2])
    
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.concatenate(inner_probs), np.concatenate(inner_labels))
    oof_calibrated[val_idx] = iso.predict(raw_probs)
    print(f"  Video fold {fold_num}/{n_outer} done")


# find best threshold
threshold_grid = np.linspace(0.30, 0.70, 161)
accuracies = [((oof_calibrated >= t).astype(int) == y_video).mean() for t in threshold_grid]
best_idx = int(np.argmax(accuracies))
best_threshold = float(threshold_grid[best_idx])
best_acc = float(accuracies[best_idx])

print("\n" + "="*50)
print("VIDEO-LEVEL RESULTS")
print("="*50)
video_preds = (oof_calibrated >= best_threshold).astype(int)
print(classification_report(y_video, video_preds, target_names=label_enc.classes_, digits=2))
print("Confusion matrix:")
print(confusion_matrix(y_video, video_preds))
print(f"\nBest accuracy: {100*best_acc:.2f}% at threshold={best_threshold:.3f}")
print(f"Total videos: {len(video_df)}")


# final model training
print("\nTraining final models...")
final_video_model = clone(base_model)
final_video_model.fit(X_video, y_video)

n_cal = min(5, max(3, video_df.shape[0] // 40))
cal_cv = StratifiedKFold(n_splits=n_cal, shuffle=True, random_state=random_seed + 777)
all_raw = np.zeros(len(video_df), dtype=np.float32)

for tr, va in cal_cv.split(X_video, y_video):
    m = clone(base_model)
    m.fit(X_video[tr], y_video[tr])
    all_raw[va] = m.predict_proba(X_video[va])[:, 1]

final_calibrator = IsotonicRegression(out_of_bounds="clip")
final_calibrator.fit(all_raw, y_video)


# save
os.makedirs(os.path.dirname(save_path), exist_ok=True)
artifact = {
    "kind": "dl",
    "window_model": {"folds": trained_models},
    "window_features": feature_cols,
    "video_features": video_feature_cols,
    "video_model_raw": final_video_model,
    "video_iso": final_calibrator,
    "video_tau": best_threshold,
    "label_encoder": label_enc,
}
joblib.dump(artifact, save_path)
print(f"\nModel saved to: {save_path}")
print("Done!")