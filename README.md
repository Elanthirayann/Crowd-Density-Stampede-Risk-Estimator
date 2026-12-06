# Crowd Density and Stampede Risk Estimator

A computer-vision prototype for crowd counting, movement analysis, and early stampede-risk warning built with **Python**, **PyTorch (CSRNet)**, **OpenCV (Farneback Optical Flow)**, **Plotly**, and **Streamlit**.

## Project Modules
1. **Video Input & Preprocessing (`src/video_processor.py`)**: Decodes uploaded crowd videos and includes a built-in synthetic CCTV crowd scenario generator (`Normal Commute`, `Festival Bottleneck`, `Stampede Convergence`).
2. **Crowd Counting & Density Estimation (`src/crowd_counter.py`)**: Full PyTorch `CSRNet` architecture (VGG-16 frontend + dilated CNN backend) with `.pth` checkpoint loading and a calibrated spatial-density demo mode out of the box.
3. **Crowd Movement Analysis (`src/flow_analyzer.py`)**: Dense Farneback optical flow estimating apparent speed (`px/frame`), dominant direction, flow convergence, and opposing counter-flow ratio.
4. **Risk Estimation (`src/risk_estimator.py`)**: Configurable multi-signal scoring (`Low` / `Medium` / `High`) with explainable signal breakdowns.
5. **Interactive Dashboard & Evaluation (`app.py`, `src/evaluator.py`)**: Next-gen dark-mode animated Streamlit dashboard with live playback simulation, heatmaps, optical-flow vector overlays, trend charts, and `MAE` / `RMSE` / `F1` evaluation.

## Quick Start
```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Responsible Use & Limitations
- Intended strictly as an **early-warning decision-support prototype**, not a replacement for trained crowd-safety staff or certified safety systems.
- Image-plane speed (`px/frame`) and pixel density require camera calibration for physical units (`m/s`, `people/m²`).
- Risk thresholds are illustrative and must be tuned per camera and venue.
