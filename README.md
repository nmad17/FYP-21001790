# Real-Time Facial Fatigue Detection

**Author:** Nik Muhammad Arief Danial (21001790)  
**Degree:** Bachelor of Information Technology (Hons) – Universiti Teknologi PETRONAS  

---

## Overview
A **non-intrusive, real-time facial fatigue detection system** using **computer vision and machine learning**.  
Monitors **alert vs fatigued states** in real-time using webcam input, providing actionable insights for **offshore HSE monitoring**.  

---

## Features
- Detects fatigue using **EAR, MAR, PERCLOS, BlinkRate, YawnFreq**  
- **Video-level accuracy:** ≥85% (XGBoost: 90.84%, Ensemble v3: 90.36%)  
- CPU-efficient, **runs on standard laptops**  
- Real-time **Streamlit dashboard** with live monitoring and event logging  

---

## Datasets
- **Yawning Detection Dataset (YawDD)**  
- **UTA Real-Life Drowsiness Dataset (UTA-RLDD)**  
- Combined: 415 videos (~82,000 temporal windows)  

---

## Setup (Conda)
```bash
# Create environment from environment.yml
conda env create -f environment.yml
conda activate facial-fatigue
