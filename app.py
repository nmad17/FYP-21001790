"""
app.py
Streamlit app for real-time fatigue detection
"""

import time
import collections
import numpy as np
import pandas as pd
import cv2
import joblib
import streamlit as st
import os
import csv
from datetime import datetime

from utils.utils_enhanced import extract_features, FeatureExtractor

# model paths
model_files = {
    "rf":  "models/fatigue_video_rf.pkl",
    "xgb": "models/fatigue_video_xgb.pkl",
    "svm": "models/fatigue_video_svm.pkl",
    "dl":  "models/fatigue_video_dnn.pkl",
    "v3":  "models/fatigue_video_ensemble_v3.pkl",
}

log_file = "logsfatigue_log.csv"
log_columns = [
    "wall_time", "video_time_s", "model", "prev_status", "new_status",
    "prob", "tau", "EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq",
    "MouthOpen", "talking"
]


def write_log(path, header, row_data):
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)


def load_model(model_type):
    path = model_files[model_type]
    art = joblib.load(path)
    required_keys = [
        "window_model", "window_features", "video_features",
        "video_model_raw", "video_tau", "label_encoder"
    ]
    for k in required_keys:
        if k not in art:
            raise RuntimeError(f"Model file {path} missing key '{k}'")
    return art


def get_window_prob(model_type, artifact, x_row):
    """get probability from window-level model with caching"""
    cache_key = f"prob_cache_{model_type}"
    if not hasattr(get_window_prob, cache_key):
        setattr(get_window_prob, cache_key, {"x": None, "p": None})
    cache = getattr(get_window_prob, cache_key)
    
    if cache["x"] is not None:
        if np.allclose(cache["x"], x_row, rtol=0.005, atol=1e-4):
            return cache["p"]
    
    if model_type == "v3":
        p_lgb = []
        for sc, mdl in artifact["window_model"]["lgb"]:
            xr = sc.transform(x_row.reshape(1, -1))
            p_lgb.append(mdl.predict_proba(xr)[:, 1][0])
        
        p_log = []
        for sc, mdl in artifact["window_model"]["log"]:
            xr = sc.transform(x_row.reshape(1, -1))
            p_log.append(mdl.predict_proba(xr)[:, 1][0])
        
        prob = 0.5 * (np.mean(p_lgb) + np.mean(p_log))
    
    elif model_type == "rf":
        probs = []
        for idx in [0, 2]:
            sc, mdl = artifact["window_model"]["folds"][idx]
            xr = x_row.reshape(1, -1)
            if sc is not None:
                xr = sc.transform(xr)
            try:
                p = mdl.predict_proba(xr, n_jobs=1)[:, 1][0]
            except TypeError:
                p = mdl.predict_proba(xr)[:, 1][0]
            probs.append(p)
        prob = float(np.mean(probs))
    
    elif model_type == "dl":
        probs = []
        for idx in [0, 2, 4]:
            sc, mdl = artifact["window_model"]["folds"][idx]
            xr = x_row.reshape(1, -1)
            if sc is not None:
                xr = sc.transform(xr)
            if not hasattr(mdl, '_predict_compiled'):
                try:
                    mdl.make_predict_function()
                    mdl._predict_compiled = True
                except:
                    pass
            p = mdl.predict(xr, verbose=0, batch_size=1).ravel()[0]
            probs.append(float(p))
        prob = float(np.mean(probs))
    
    elif model_type == "xgb":
        probs = []
        for sc, mdl in artifact["window_model"]["folds"]:
            xr = x_row.reshape(1, -1)
            if sc is not None:
                xr = sc.transform(xr)
            probs.append(mdl.predict_proba(xr)[:, 1][0])
        prob = float(np.mean(probs))
    
    elif model_type == "svm":
        probs = []
        for sc, mdl in artifact["window_model"]["folds"]:
            xr = x_row.reshape(1, -1)
            if sc is not None:
                xr = sc.transform(xr)
            probs.append(mdl.predict_proba(xr)[:, 1][0])
        prob = float(np.mean(probs))
    
    else:
        probs = []
        for sc, mdl in artifact["window_model"]["folds"]:
            xr = x_row.reshape(1, -1)
            if sc is not None:
                xr = sc.transform(xr)
            if hasattr(mdl, "predict_proba"):
                probs.append(mdl.predict_proba(xr)[:, 1][0])
            else:
                p = mdl.predict(xr, verbose=0).ravel()[0]
                probs.append(float(p))
        prob = float(np.mean(probs)) if probs else 0.5
    
    cache["x"] = x_row.copy()
    cache["p"] = prob
    return prob


def build_video_features(session_df, artifact):
    """aggregate session data to video-level features"""
    if len(session_df) == 0:
        return pd.DataFrame(columns=artifact.get("video_features", []))
    
    g = session_df.copy()
    
    # smooth probability columns
    if len(g) >= 5:
        for col in [c for c in g.columns if c.startswith("p_")]:
            g[col + "_ewma"] = g[col].ewm(alpha=0.2, adjust=False).mean()
            g[col + "_med5"] = g[col].rolling(5, min_periods=1).median()
    else:
        for col in [c for c in g.columns if c.startswith("p_")]:
            g[col + "_ewma"] = g[col]
            g[col + "_med5"] = g[col]
    
    n = len(g)
    gl = g.iloc[int(0.75 * n):] if n > 4 else g
    
    row = {"n_rows": int(n)}
    
    def safe_std(vals):
        return float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0
    
    def calc_iqr(vals):
        return float(np.percentile(vals, 75) - np.percentile(vals, 25))
    
    def longest_run(cond):
        if len(cond) == 0:
            return 0.0
        bounded = np.concatenate(([0], cond.astype(int), [0]))
        diff = np.diff(bounded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        if len(starts) == 0:
            return 0.0
        return float(np.max(ends - starts))
    
    # raw feature stats
    for nm in ["EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq"]:
        vals = g[nm].values
        row[nm + "_mean"] = float(np.mean(vals))
        row[nm + "_std"] = safe_std(vals)
        row[nm + "_p90"] = float(np.percentile(vals, 90))
        row[nm + "_min"] = float(np.min(vals))
        row[nm + "_max"] = float(np.max(vals))
        sl = gl[nm].values
        row[nm + "_last_mean"] = float(np.mean(sl)) if len(sl) else 0.0
        row[nm + "_last_p90"] = float(np.percentile(sl, 90)) if len(sl) else 0.0
    
    # prob stream stats
    thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    prob_cols = []
    for base in [c for c in g.columns if c.startswith("p_")]:
        prob_cols.extend([base, base + "_ewma", base + "_med5"])
    
    for col in prob_cols:
        if col not in g:
            continue
        s = g[col].dropna()
        if len(s) == 0:
            continue
        
        vals = s.values
        row[col + "_mean"] = float(np.mean(vals))
        row[col + "_median"] = float(np.median(vals))
        row[col + "_p90"] = float(np.percentile(vals, 90))
        row[col + "_std"] = safe_std(vals)
        row[col + "_iqr"] = calc_iqr(vals)
        
        sl = gl[col] if col in gl else pd.Series([], dtype=float)
        sl_vals = sl.values
        row[col + "_last_mean"] = float(np.mean(sl_vals)) if len(sl_vals) else 0.0
        row[col + "_last_p90"] = float(np.percentile(sl_vals, 90)) if len(sl_vals) else 0.0
        
        for t in thresholds:
            cond = vals >= t
            row[f"{col}_frac_ge_{t:.2f}"] = float(np.mean(cond)) if len(vals) else 0.0
            row[f"{col}_run_ge_{t:.2f}"] = longest_run(cond)
    
    vfeats = artifact.get("video_features", [])
    if vfeats:
        row_full = {k: (row[k] if k in row else 0.0) for k in vfeats}
        return pd.DataFrame([row_full], columns=vfeats)
    return pd.DataFrame([row])


def make_window_row(ear, mar, perclos, blink_rate, yawn_freq, mouth_open, hist):
    """create feature row with temporal features"""
    ear_hist = hist["ear"]
    mar_hist = hist["mar"]
    per_hist = hist["perclos"]
    
    prev_ear = ear_hist[-1] if len(ear_hist) else ear
    prev_mar = mar_hist[-1] if len(mar_hist) else mar
    prev_per = per_hist[-1] if len(per_hist) else perclos
    
    d_ear = float(ear - prev_ear)
    d_mar = float(mar - prev_mar)
    d_perclos = float(perclos - prev_per)
    
    ear_hist.append(ear)
    mar_hist.append(mar)
    per_hist.append(perclos)
    
    if len(ear_hist) > 5:
        ear_hist.popleft()
    if len(mar_hist) > 5:
        mar_hist.popleft()
    if len(per_hist) > 5:
        per_hist.popleft()
    
    ear_trend = float(np.mean(ear_hist))
    mar_trend = float(np.mean(mar_hist))
    perclos_trend = float(np.mean(per_hist))
    
    return np.array([
        float(ear), float(mar), float(perclos),
        float(blink_rate), float(yawn_freq), float(mouth_open),
        d_ear, d_mar, d_perclos,
        ear_trend, mar_trend, perclos_trend
    ], dtype=np.float32)


def run_detection(model_type, smooth_window, max_fps):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open camera.")
        return
    
    artifact = load_model(model_type)
    
    hist = {
        "ear": collections.deque(maxlen=5),
        "mar": collections.deque(maxlen=5),
        "perclos": collections.deque(maxlen=5),
    }
    
    session_df = pd.DataFrame(columns=[
        "EAR", "MAR", "PERCLOS", "BlinkRate", "YawnFreq", "MouthOpen", "p_mean"
    ])
    
    vote_history = collections.deque(maxlen=smooth_window)
    current_status = "Alert"
    
    cam_fps = cap.get(cv2.CAP_PROP_FPS) or max_fps
    fe = FeatureExtractor(fps=cam_fps, smooth_k=7)
    
    # ui layout
    video_col, info_col = st.columns([2, 1])
    frame_holder = video_col.empty()
    info_holder = info_col.empty()
    
    last_time = time.time()
    frame_counter = 0
    last_features = None
    
    process_interval = {"rf": 1, "dl": 1, "xgb": 1, "svm": 1, "v3": 1}
    video_compute_interval = {"rf": 1, "dl": 1, "xgb": 1, "svm": 1, "v3": 1}
    
    while True:
        if st.session_state.get("stop_flag", False):
            break
        
        ok, frame = cap.read()
        if not ok:
            st.warning("Camera read failed.")
            break
        
        now = time.time()
        dt = now - last_time
        target_dt = 1.0 / max_fps
        if dt < target_dt:
            time.sleep(target_dt - dt)
        last_time = time.time()
        
        t_video = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        
        # frame skipping
        frame_counter += 1
        skip = process_interval.get(model_type, 1)
        
        if frame_counter % skip != 0:
            if last_features is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_holder.image(rgb, channels="RGB", use_container_width=True, caption="Live Camera Feed")
                info_holder.markdown(
                    f"""
                    <div style="font-size:1.1rem; font-weight:600;">
                        Model: <span style="background-color:#064420; color:#dfffd6; padding:2px 6px; border-radius:4px;">{model_type}</span><br/>
                        Threshold: <span style="background-color:#002b1f; color:#a6ffb4; padding:2px 6px; border-radius:4px;">{artifact['video_tau']:.3f}</span><br/>
                        Status: <span style="font-weight:700; color:{('#0f0' if last_features['status']=='Alert' else '#f33')}">
                            {'🟢' if last_features['status']=='Alert' else '🔴'} {last_features['status']}
                        </span>
                    </div>
                    <br/>
                    <div style="font-family: monospace; font-size:0.9rem; line-height:1.4;">
                        EAR: {last_features['EAR']:.3f}<br/>
                        MAR: {last_features['MAR']:.3f}<br/>
                        PERCLOS: {last_features['PERCLOS']:.2f}<br/>
                        Blink/min: {last_features['BlinkRate']:.1f}<br/>
                        Yawn/min: {last_features['YawnFreq']:.1f}<br/>
                        MouthOpen: {last_features['MouthOpen']}<br/>
                        Prob: {last_features['prob']:.3f}<br/>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            time.sleep(0.001)
            continue
        
        # extract features
        windows = extract_features(frame, fe, dataset_mode=False, t_video=t_video)
        
        if len(windows) == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_holder.image(rgb, channels="RGB", use_container_width=True, caption="Live Camera Feed")
            info_holder.markdown(
                f"""
                <div style="font-size:1.1rem; font-weight:600;">
                    Model: <span style="background-color:#064420; color:#dfffd6; padding:2px 6px; border-radius:4px;">{model_type}</span><br/>
                    Threshold: <span style="background-color:#002b1f; color:#a6ffb4; padding:2px 6px; border-radius:4px;">{artifact['video_tau']:.3f}</span><br/>
                    Status: <span style="font-weight:700; color:#999;">No Face Detected</span>
                </div>
                <br/>
                <div style="font-family: monospace; font-size:0.9rem; line-height:1.4;">
                    EAR: 0.000<br/>MAR: 0.000<br/>PERCLOS: 0.00<br/>
                    Blink/min: 0.0<br/>Yawn/min: 0.0<br/>MouthOpen: 0<br/>Prob: 0.000<br/>
                </div>
                """,
                unsafe_allow_html=True
            )
            time.sleep(0.001)
            continue
        
        display = {"status": current_status, "prob": 0.0, "EAR": 0.0, "MAR": 0.0, 
                   "PERCLOS": 0.0, "BlinkRate": 0.0, "YawnFreq": 0.0, "MouthOpen": 0}
        
        for ear, mar, perclos, blink_rate, yawn_freq, mouth_open in windows:
            x_row = make_window_row(ear, mar, perclos, blink_rate, yawn_freq, mouth_open, hist)
            p_mean = get_window_prob(model_type, artifact, x_row)
            
            new_row = {
                "EAR": float(ear), "MAR": float(mar), "PERCLOS": float(perclos),
                "BlinkRate": float(blink_rate), "YawnFreq": float(yawn_freq),
                "MouthOpen": float(mouth_open), "p_mean": float(p_mean),
            }
            
            if session_df.empty:
                session_df = pd.DataFrame([new_row])
            else:
                session_df = pd.concat([session_df, pd.DataFrame([new_row])], ignore_index=True)
            
            status = current_status
            prob_display = 0.0
            
            compute_int = video_compute_interval.get(model_type, 1)
            should_compute = len(session_df) >= 10 and len(session_df) % compute_int == 0
            
            if should_compute:
                xv = build_video_features(session_df, artifact)
                if not xv.empty:
                    raw = artifact["video_model_raw"].predict_proba(xv)[:, 1][0]
                    iso = artifact.get("video_iso", None)
                    if iso is not None:
                        raw = float(iso.predict([raw])[0])
                    
                    prob_display = float(raw)
                    raw_label = "Fatigued" if prob_display >= artifact["video_tau"] else "Alert"
                    
                    # talking awareness
                    talking_now = fe.talking_detected if hasattr(fe, 'talking_detected') else False
                    
                    frame_vote = None
                    if talking_now:
                        if raw_label == "Alert":
                            frame_vote = "Alert"
                    else:
                        frame_vote = raw_label
                    
                    if frame_vote is not None:
                        vote_history.append(frame_vote)
                    
                    # stable majority decision
                    required_dominance = 0.7
                    votes = list(vote_history)
                    total = len(votes)
                    
                    if total > 0:
                        alert_count = votes.count("Alert")
                        fatigue_count = votes.count("Fatigued")
                        alert_frac = alert_count / total
                        fatigue_frac = fatigue_count / total
                        
                        prev_status = current_status
                        new_status = current_status
                        
                        if fatigue_frac >= required_dominance and current_status != "Fatigued":
                            new_status = "Fatigued"
                        elif alert_frac >= required_dominance and current_status != "Alert":
                            new_status = "Alert"
                        
                        if new_status != prev_status:
                            write_log(log_file, log_columns, {
                                "wall_time": datetime.now().isoformat(timespec="seconds"),
                                "video_time_s": float(t_video),
                                "model": model_type,
                                "prev_status": prev_status,
                                "new_status": new_status,
                                "prob": float(prob_display),
                                "tau": float(artifact["video_tau"]),
                                "EAR": float(ear),
                                "MAR": float(mar),
                                "PERCLOS": float(perclos),
                                "BlinkRate": float(blink_rate),
                                "YawnFreq": float(yawn_freq),
                                "MouthOpen": int(mouth_open),
                                "talking": bool(fe.talking_detected) if hasattr(fe, "talking_detected") else False,
                            })
                        
                        current_status = new_status
                        status = current_status
            
            display = {
                "status": status, "prob": prob_display,
                "EAR": float(ear), "MAR": float(mar), "PERCLOS": float(perclos),
                "BlinkRate": float(blink_rate), "YawnFreq": float(yawn_freq),
                "MouthOpen": int(mouth_open),
            }
            last_features = display.copy()
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_holder.image(rgb, channels="RGB", use_container_width=True, caption="Live Camera Feed")
        
        talking_indicator = ""
        if hasattr(fe, 'talking_detected') and fe.talking_detected:
            talking_indicator = '<br/><span style="color:#ff9; font-size:0.85rem;">Talking detected</span>'
        
        info_holder.markdown(
            f"""
            <div style="font-size:1.1rem; font-weight:600;">
                Model: <span style="background-color:#064420; color:#dfffd6; padding:2px 6px; border-radius:4px;">{model_type}</span><br/>
                Threshold: <span style="background-color:#002b1f; color:#a6ffb4; padding:2px 6px; border-radius:4px;">{artifact['video_tau']:.3f}</span><br/>
                Status: <span style="font-weight:700; color:{('#0f0' if display['status']=='Alert' else '#f33')}">
                    {'🟢' if display['status']=='Alert' else '🔴'} {display['status']}
                </span>
                {talking_indicator}
            </div>
            <br/>
            <div style="font-family: monospace; font-size:0.9rem; line-height:1.4;">
                EAR: {display['EAR']:.3f}<br/>
                MAR: {display['MAR']:.3f}<br/>
                PERCLOS: {display['PERCLOS']:.2f}<br/>
                Blink/min: {display['BlinkRate']:.1f}<br/>
                Yawn/min: {display['YawnFreq']:.1f}<br/>
                MouthOpen: {display['MouthOpen']}<br/>
                Prob: {display['prob']:.3f}<br/>
            </div>
            """,
            unsafe_allow_html=True
        )
        time.sleep(0.001)
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    st.set_page_config(page_title="Real-Time Fatigue Detection", layout="wide")
    
    st.sidebar.header("Settings")
    
    model_choice = st.sidebar.selectbox(
        "Model",
        options=list(model_files.keys()),
        index=list(model_files.keys()).index("v3") if "v3" in model_files else 0,
        help="Select which trained model to use",
        key="model_select"
    )
    
    smooth_window = st.sidebar.slider(
        "Decision smoothing window (frames)",
        min_value=1, max_value=60, value=15, step=1,
        key="smooth_slider"
    )
    
    max_fps = st.sidebar.slider(
        "Max processing FPS",
        min_value=5.0, max_value=60.0, value=30.0, step=1.0,
        key="fps_slider"
    )
    
    col1, col2 = st.sidebar.columns(2)
    start_btn = col1.button("Start", type="primary")
    stop_btn = col2.button("Stop")
    
    if stop_btn:
        st.session_state["stop_flag"] = True
        st.write("Stopped.")
        return
    
    if start_btn:
        st.session_state["stop_flag"] = False
        run_detection(model_choice, smooth_window, max_fps)
    else:
        st.write("Click Start to open camera and begin detection.")


if __name__ == "__main__":
    main()