"""
data_preparation.py
Extracts features from video files for fatigue detection training
"""

import os
import cv2
import pandas as pd
from tqdm import tqdm
from utils.utils_enhanced import extract_features, FeatureExtractor, BACKEND

# config
video_dir = "data/video"  # expects /Alert and /Fatigued subfolders
cache_dir = "data/features_temp"
output_file = "data/features.csv"

window_size = 15  # emit every ~15 processed frames
base_skip = 3  # normal frame skip
dense_skip = 1  # dense sampling during events
event_boost_duration = 3.0  # seconds of dense sampling after trigger
no_face_jump = 15  # frames to skip when no face found

# triggers for dense sampling
trigger_ear = 0.24  # eyes closing
trigger_mar = 0.18  # mouth opening

valid_extensions = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v"}

os.makedirs(os.path.dirname(output_file), exist_ok=True)
if cache_dir:
    os.makedirs(cache_dir, exist_ok=True)


def get_video_files():
    """iterate through video files in Alert and Fatigued folders"""
    for label in ["Alert", "Fatigued"]:
        folder = os.path.join(video_dir, label)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            ext = os.path.splitext(fname)[1].lower()
            if ext in valid_extensions:
                yield os.path.join(folder, fname), label


def process_single_video(video_path, label):
    """extract features from one video file"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: cant open {video_path}")
        return pd.DataFrame()
    
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    
    fe = FeatureExtractor(fps=fps, smooth_k=7)
    
    rows = []
    video_time = 0.0
    frame_idx = 0
    current_skip = base_skip
    boost_until = -1.0
    no_face_counter = 0
    frames_since_emit = 0
    below_ear_count = 0
    
    pbar = tqdm(total=total_frames, desc=os.path.basename(video_path), unit="f")
    
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        
        should_process = (frame_idx % current_skip == 0)
        
        if should_process:
            feats = extract_features(frame, fe, dataset_mode=False, t_video=video_time)
            
            if feats:
                no_face_counter = 0
                ear, mar, perclos, blink_rate, yawn_freq, mouth_open = feats[0]
                
                # check if we should switch to dense sampling
                if ear < trigger_ear:
                    below_ear_count += 1
                else:
                    below_ear_count = 0
                
                if below_ear_count >= 2 or mar > trigger_mar:
                    boost_until = max(boost_until, video_time + event_boost_duration)
                
                current_skip = dense_skip if video_time < boost_until else base_skip
                
                frames_since_emit += 1
                if frames_since_emit >= window_size:
                    eff_win = fe._effective_window_sec(video_time, fe.perclos_win_sec)
                    
                    rows.append({
                        "EAR": ear,
                        "MAR": mar,
                        "PERCLOS": perclos,
                        "BlinkRate": blink_rate,
                        "YawnFreq": yawn_freq,
                        "MouthOpen": mouth_open,
                        "Label": label,
                        "Video": os.path.basename(video_path),
                        "t_video": video_time,
                        "backend": BACKEND,
                        "eff_win_sec": eff_win,
                        "cold_start": 1 if eff_win < 30.0 else 0,
                    })
                    frames_since_emit = 0
            
            else:
                # no face detected
                no_face_counter += 1
                if no_face_counter >= 10:
                    current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos + no_face_jump)
                    video_time += no_face_jump / fps
                    no_face_counter = 0
                    pbar.update(min(no_face_jump, total_frames - frame_idx - 1))
                    frame_idx += no_face_jump
                    continue
        
        video_time += 1.0 / fps
        frame_idx += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    return pd.DataFrame(rows)


def main():
    all_data = []
    
    for video_path, label in get_video_files():
        # check cache first
        cache_file = None
        if cache_dir:
            cache_file = os.path.join(cache_dir, os.path.basename(video_path) + ".csv")
            if os.path.exists(cache_file):
                df = pd.read_csv(cache_file)
                all_data.append(df)
                continue
        
        # process video
        df = process_single_video(video_path, label)
        
        # save to cache
        if cache_file and len(df) > 0:
            df.to_csv(cache_file, index=False)
        
        if len(df) > 0:
            all_data.append(df)
    
    if not all_data:
        print("No features extracted")
        return
    
    combined = pd.concat(all_data, ignore_index=True)
    combined.to_csv(output_file, index=False)
    print(f"Saved {len(combined)} rows to {output_file}")


if __name__ == "__main__":
    main()