"""Crowd Density and Stampede Risk Estimator — Advanced Interactive Command Center."""

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import base64
import json
from pathlib import Path
import tempfile
import time
from typing import Dict, List
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.config import GRID_COLS, GRID_ROWS, RISK_COLORS, RiskThresholds
from src.crowd_counter import CrowdCounter
from src.evaluator import (
    evaluate_counting,
    evaluate_risk_classification,
    generate_benchmark_samples,
)
from src.flow_analyzer import FlowAnalyzer
from src.risk_estimator import RiskEstimator, rescore_sequence
from src.video_processor import extract_frames, generate_synthetic_crowd_video
from src.visualizer import (
    build_quad_frame,
    export_annotated_video,
    render_density_heatmap,
    render_hotspot_hud,
    render_optical_flow_overlay,
)


st.set_page_config(
    page_title="Crowd Density & Stampede Risk Estimator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_path = Path(__file__).parent / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_header(mode_label: str, incident_count: int, latency_ms: float) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <h1 class="hero-title">Crowd Density &amp; Stampede Risk Estimator</h1>
                <div class="hero-subtitle">
                    CSRNet Spatial Density + Farneback Optical Flow + 6-Signal Explainable Risk Engine
                    &nbsp;|&nbsp; <span style="color:#0284c7;font-weight:600;">{mode_label}</span>
                </div>
            </div>
            <div style="display:flex;gap:0.55rem;align-items:center;flex-wrap:wrap;">
                <div class="live-pill" style="background:rgba(79,70,229,0.09);border-color:rgba(79,70,229,0.28);color:#4338ca;">
                    ⚡ {latency_ms:.0f} ms/frame
                </div>
                <div class="live-pill" style="background:rgba(217,119,6,0.10);border-color:rgba(217,119,6,0.32);color:#b45309;">
                    🚨 {incident_count} Alerts Logged
                </div>
                <div class="live-pill">
                    <span class="live-dot"></span>
                    COMMAND CENTER ACTIVE
                </div>
            </div>
        </div>
        <div class="pipeline-strip">
            <div class="pipe-node"><div class="pipe-step">Stage 01</div><div class="pipe-label">Video Input (OpenCV)</div></div>
            <div class="pipe-node"><div class="pipe-step">Stage 02</div><div class="pipe-label">CSRNet Crowd Count</div></div>
            <div class="pipe-node"><div class="pipe-step">Stage 03</div><div class="pipe-label">3D Density &amp; Hotspots</div></div>
            <div class="pipe-node"><div class="pipe-step">Stage 04</div><div class="pipe-label">Flow &amp; Turbulence</div></div>
            <div class="pipe-node"><div class="pipe-step">Stage 05</div><div class="pipe-label">Zone Risk &amp; Alerts</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _encode_b64_jpeg(rgb_img: np.ndarray, quality: int = 75) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(buf).decode("ascii") if ok else ""


def render_smooth_player(frames_data: List[dict], show_grid: bool, fps: float) -> None:
    """Render an interactive HTML5 Canvas Quad-View stream player (zero Streamlit rerun stutter)."""
    b64_frames = [_encode_b64_jpeg(build_quad_frame(d, show_grid=show_grid), quality=72) for d in frames_data]
    meta_list = [
        {
            "idx": d["frame_idx"],
            "count": round(d["count"]),
            "speed": round(d["speed"], 2),
            "risk": round(d["risk_score"] * 100, 1),
            "level": d["risk_level"],
            "zone": d.get("hotspot_zone", "Z1"),
        }
        for d in frames_data
    ]

    html_code = f"""
    <div style="background:#ffffff;border:1px solid rgba(15,23,42,0.12);border-radius:16px;padding:12px;font-family:Inter,sans-serif;color:#0f172a;box-shadow:0 8px 24px rgba(15,23,42,0.06);">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:8px;">
        <div style="font-size:13px;font-weight:700;color:#0284c7;">
          🎥 SYNCHRONIZED 2×2 QUAD-VIEW TELEMETRY PLAYER
          <span style="color:#64748b;font-weight:500;">(Top-L: Hotspots | Top-R: Density | Bot-L: Optical Flow | Bot-R: Combined Risk)</span>
        </div>
        <div id="hud-stat" style="font-family:monospace;font-size:12px;padding:4px 10px;border-radius:999px;background:#f1f5f9;border:1px solid rgba(15,23,42,0.12);color:#0f172a;"></div>
      </div>
      <img id="quad-img" style="width:100%;height:auto;border-radius:10px;display:block;border:1px solid rgba(15,23,42,0.10);" />
      <div style="display:flex;align-items:center;gap:10px;margin-top:10px;flex-wrap:wrap;">
        <button id="play-btn" style="background:#0284c7;color:#ffffff;border:none;border-radius:8px;padding:6px 14px;font-weight:700;cursor:pointer;">⏸ Pause</button>
        <input id="scrubber" type="range" min="0" max="{len(b64_frames)-1}" value="0" style="flex:1;min-width:160px;accent-color:#0284c7;cursor:pointer;" />
        <select id="speed-sel" style="background:#f8fafc;color:#0f172a;border:1px solid rgba(15,23,42,0.2);border-radius:6px;padding:5px 8px;">
          <option value="0.5">0.5×</option>
          <option value="1" selected>1.0×</option>
          <option value="1.5">1.5×</option>
          <option value="2">2.0×</option>
        </select>
      </div>
    </div>
    <script>
      const frames = {json.dumps(b64_frames)};
      const metas = {json.dumps(meta_list)};
      const baseFps = {max(4.0, min(20.0, fps / 2.0))};
      let idx = 0, playing = true, speed = 1.0;
      const img = document.getElementById('quad-img');
      const scrub = document.getElementById('scrubber');
      const stat = document.getElementById('hud-stat');
      const btn = document.getElementById('play-btn');
      const sel = document.getElementById('speed-sel');

      function show(i) {{
        idx = i;
        img.src = "data:image/jpeg;base64," + frames[idx];
        scrub.value = idx;
        const m = metas[idx];
        const col = m.level === 'High' ? '#dc2626' : (m.level === 'Medium' ? '#d97706' : '#059669');
        stat.innerHTML = `Frame ${{m.idx}} | Count: <b>${{m.count}}</b> | Speed: <b>${{m.speed}} px/f</b> | <span style="color:${{col}}"><b>${{m.level.toUpperCase()}} (${{m.risk}}%)</b></span> | ${{m.zone}}`;
      }}
      btn.onclick = () => {{
        playing = !playing;
        btn.textContent = playing ? "⏸ Pause" : "▶ Play";
      }};
      scrub.oninput = (e) => {{
        playing = false;
        btn.textContent = "▶ Play";
        show(parseInt(e.target.value));
      }};
      sel.onchange = (e) => {{ speed = parseFloat(e.target.value); }};

      show(0);
      let last = performance.now();
      function loop(now) {{
        const interval = 1000 / (baseFps * speed);
        if (playing && now - last >= interval) {{
          last = now;
          show((idx + 1) % frames.length);
        }}
        requestAnimationFrame(loop);
      }}
      requestAnimationFrame(loop);
    </script>
    """
    components.html(html_code, height=495)


def make_risk_gauge(score: float, level: str) -> go.Figure:
    color = RISK_COLORS[level][0]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score * 100, 1),
            number={"suffix": "%", "font": {"size": 32, "color": "#0f172a", "family": "JetBrains Mono"}},
            title={"text": f"Indicative Risk ({level})", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": color, "thickness": 0.32},
                "bgcolor": "#f1f5f9",
                "borderwidth": 1,
                "bordercolor": "rgba(15, 23, 42, 0.12)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.20)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
            },
        )
    )
    fig.update_layout(paper_bgcolor="#ffffff", height=245, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def make_signal_radar(signals: Dict[str, float]) -> go.Figure:
    labels = ["Local Density", "Density Growth", "Flow Speed", "Convergence", "Opposing Flow", "Turbulence"]
    keys = ["local_density", "density_growth", "flow_speed", "convergence", "opposing_flow", "turbulence"]
    vals = [round(signals.get(k, 0.0) * 100, 1) for k in keys]
    fig = go.Figure(
        go.Scatterpolar(
            r=vals + [vals[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(2, 132, 199, 0.16)",
            line=dict(color="#0284c7", width=2.5),
            marker=dict(size=6, color="#4f46e5"),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#f8fafc",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(15,23,42,0.10)", tickfont=dict(color="#64748b", size=9)),
            angularaxis=dict(gridcolor="rgba(15,23,42,0.10)", tickfont=dict(color="#334155", size=10)),
        ),
        paper_bgcolor="#ffffff",
        height=245,
        margin=dict(l=42, r=42, t=28, b=20),
        showlegend=False,
    )
    return fig


def make_3d_density_surface(density_map: np.ndarray) -> go.Figure:
    """Downsample density map into an interactive 3D surface terrain."""
    small = cv2.resize(density_map, (64, 36), interpolation=cv2.INTER_AREA)
    fig = go.Figure(
        data=[
            go.Surface(
                z=small,
                colorscale="Turbo",
                showscale=False,
                contours={"z": {"show": True, "usecolormap": True, "highlightcolor": "#0284c7", "project": {"z": True}}},
            )
        ]
    )
    fig.update_layout(
        title=dict(text="3D Spatial Crowd Density Terrain (Interactive)", font=dict(size=14, color="#0f172a")),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        height=310,
        margin=dict(l=0, r=0, t=38, b=0),
        scene=dict(
            xaxis=dict(title="Width", showgrid=True, gridcolor="rgba(15,23,42,0.10)"),
            yaxis=dict(title="Height", showgrid=True, gridcolor="rgba(15,23,42,0.10)"),
            zaxis=dict(title="Density", showgrid=True, gridcolor="rgba(15,23,42,0.10)"),
            bgcolor="#f8fafc",
        ),
    )
    return fig


def make_zone_risk_heatmap(zone_risks: np.ndarray, grid_densities: np.ndarray) -> go.Figure:
    """Render 3x4 Zone Risk & Count matrix."""
    text_labels = [
        [f"Z{r*GRID_COLS + c + 1}<br>{grid_densities[r, c]:.0f} ppl<br>{zone_risks[r, c]*100:.0f}%" for c in range(GRID_COLS)]
        for r in range(GRID_ROWS)
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=zone_risks * 100.0,
            text=text_labels,
            texttemplate="%{text}",
            colorscale=[[0.0, "#d1fae5"], [0.35, "#34d399"], [0.65, "#fbbf24"], [1.0, "#f87171"]],
            zmin=0,
            zmax=100,
            showscale=False,
        )
    )
    fig.update_layout(
        title=dict(text="3×4 Regional Zone Risk & Density Matrix", font=dict(size=14, color="#0f172a")),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        height=310,
        margin=dict(l=16, r=16, t=42, b=16),
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False, autorange="reversed"),
    )
    return fig


def make_trend_chart(df: pd.DataFrame, low_max: float, med_max: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["frame"], y=df["count"], name="Est. People Count", mode="lines+markers", line=dict(color="#0284c7", width=2.5), marker=dict(size=4), yaxis="y1")
    )
    fig.add_trace(
        go.Scatter(x=df["frame"], y=df["risk_pct"], name="Risk Score (%)", mode="lines", line=dict(color="#dc2626", width=2.5), fill="tozeroy", fillcolor="rgba(220, 38, 38, 0.08)", yaxis="y2")
    )
    fig.add_hline(y=med_max * 100, line_dash="dot", line_color="#dc2626", yref="y2", annotation_text="High Risk")
    fig.add_hline(y=low_max * 100, line_dash="dot", line_color="#d97706", yref="y2", annotation_text="Medium Risk")
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        height=280,
        margin=dict(l=16, r=16, t=28, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="Analyzed Frame", gridcolor="rgba(15,23,42,0.08)"),
        yaxis=dict(title="People Count", gridcolor="rgba(15,23,42,0.08)"),
        yaxis2=dict(title="Risk (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
    )
    return fig


def run_cv_pipeline(
    video_path: str,
    max_frames: int,
    frame_stride: int,
    weights_path: str,
    sensitivity: float,
    thresholds: RiskThresholds,
) -> dict:
    t0 = time.perf_counter()
    frames, meta = extract_frames(video_path, max_frames=max_frames, frame_stride=frame_stride)
    counter = CrowdCounter(weights_path=weights_path or None, sensitivity=sensitivity)
    flow_analyzer = FlowAnalyzer()
    risk_estimator = RiskEstimator(thresholds=thresholds)

    results = []
    count_history: List[float] = []
    prev_frame = None

    progress_bar = st.progress(0, text="Running CSRNet Density & Optical Flow Pipeline...")
    for idx, frame in enumerate(frames):
        density_res = counter.predict(frame)
        count_history.append(density_res.estimated_count)

        flow_res = flow_analyzer.analyze(prev_frame, frame)
        risk_res = risk_estimator.evaluate(
            peak_density=density_res.peak_density,
            count_history=count_history,
            mean_speed=flow_res.mean_speed,
            convergence_score=flow_res.convergence_score,
            opposing_flow_ratio=flow_res.opposing_flow_ratio,
            turbulence_score=flow_res.turbulence_score,
            grid_densities=density_res.grid_densities,
            grid_speeds=flow_res.grid_speeds,
        )

        results.append({
            "frame_idx": idx,
            "frame": frame,
            "density_map": density_res.density_map,
            "count": density_res.estimated_count,
            "peak_density": density_res.peak_density,
            "grid_densities": density_res.grid_densities,
            "flow_field": flow_res.flow_field,
            "grid_speeds": flow_res.grid_speeds,
            "speed": flow_res.mean_speed,
            "direction": flow_res.dominant_direction,
            "convergence": flow_res.convergence_score,
            "opposing": flow_res.opposing_flow_ratio,
            "turbulence": flow_res.turbulence_score,
            "risk_score": risk_res.score,
            "risk_level": risk_res.level,
            "signals": risk_res.signals,
            "zone_risks": risk_res.zone_risks,
            "hotspot_zone": risk_res.hotspot_zone,
            "explanation": risk_res.explanation,
            "alerts": risk_res.triggered_alerts,
        })
        prev_frame = frame
        progress_bar.progress((idx + 1) / len(frames), text=f"Analyzing frame {idx + 1}/{len(frames)}...")

    progress_bar.empty()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(frames))
    return {
        "meta": meta,
        "mode_label": counter.mode_label,
        "latency_ms": elapsed_ms,
        "frames_data": results,
    }


def extract_incidents(frames_data: List[dict], fps: float) -> pd.DataFrame:
    rows = []
    for d in frames_data:
        if d["risk_level"] in ("Medium", "High"):
            rows.append({
                "Frame": d["frame_idx"],
                "Timestamp (s)": round(d["frame_idx"] / max(1.0, fps), 2),
                "Risk Level": d["risk_level"],
                "Risk (%)": round(d["risk_score"] * 100, 1),
                "Est. Count": round(d["count"]),
                "Speed (px/f)": round(d["speed"], 2),
                "Hotspot": d.get("hotspot_zone", "Z1"),
                "Reason": d["explanation"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    load_css()

    with st.sidebar:
        st.markdown("### 🎛️ Video & Model Input")
        source_mode = st.radio("Video Source", ["Built-in Demo Scenario", "Upload Video File"], index=0)

        scenario_map = {
            "Normal Commute (Low Risk)": "normal_commute",
            "Festival Bottleneck (Medium Risk)": "festival_bottleneck",
            "Stampede Convergence (High Risk)": "stampede_convergence",
        }

        selected_video_path = None
        if source_mode == "Built-in Demo Scenario":
            scenario_label = st.selectbox("Select Demo Scenario", list(scenario_map.keys()), index=2)
            scenario_key = scenario_map[scenario_label]
            demo_path = Path("sample_videos") / f"{scenario_key}.mp4"
            if not demo_path.exists():
                with st.spinner("Generating synthetic CCTV crowd scenario..."):
                    generate_synthetic_crowd_video(scenario_key, str(demo_path), num_frames=60, fps=15)
            selected_video_path = str(demo_path)
        else:
            uploaded_vid = st.file_uploader("Upload Crowd Video", type=["mp4", "avi", "mov"])
            if uploaded_vid is not None:
                tmp_dir = Path(tempfile.gettempdir()) / "crowd_uploads"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = tmp_dir / uploaded_vid.name
                tmp_path.write_bytes(uploaded_vid.read())
                selected_video_path = str(tmp_path)

        weights_file = st.file_uploader("Optional CSRNet Weights (.pth / .pt)", type=["pth", "pt"])
        weights_path = ""
        if weights_file is not None:
            w_dir = Path(tempfile.gettempdir()) / "crowd_weights"
            w_dir.mkdir(parents=True, exist_ok=True)
            w_path = w_dir / weights_file.name
            w_path.write_bytes(weights_file.read())
            weights_path = str(w_path)

        max_frames = st.slider("Max Frames", 15, 90, 45, step=5)
        frame_stride = st.slider("Frame Stride", 1, 5, 2)
        sensitivity = st.slider("Density Calibration", 0.5, 2.0, 1.0, step=0.1)
        show_grid = st.checkbox("Show 3×4 Zone HUD & Reticles", value=True)
        analyze_btn = st.button("🚀 Run CV Analysis", type="primary", use_container_width=True)

        st.divider()
        st.markdown("### ⚡ Live Risk Tuner (Instant)")
        low_max = st.slider("Low → Medium Cutoff", 0.15, 0.55, 0.35, step=0.02)
        med_max = st.slider("Medium → High Cutoff", 0.45, 0.90, 0.65, step=0.02)
        if med_max <= low_max:
            med_max = min(0.95, low_max + 0.15)

        with st.expander("Tune 6 Signal Weights"):
            w_dens = st.slider("Local Density", 0.0, 1.0, 0.26, 0.02)
            w_grow = st.slider("Density Growth", 0.0, 1.0, 0.14, 0.02)
            w_spd = st.slider("Flow Speed", 0.0, 1.0, 0.18, 0.02)
            w_conv = st.slider("Convergence", 0.0, 1.0, 0.18, 0.02)
            w_opp = st.slider("Opposing Flow", 0.0, 1.0, 0.14, 0.02)
            w_turb = st.slider("Turbulence", 0.0, 1.0, 0.10, 0.02)

        thresholds = RiskThresholds(
            low_max_score=low_max,
            medium_max_score=med_max,
            weights={
                "local_density": w_dens,
                "density_growth": w_grow,
                "flow_speed": w_spd,
                "convergence": w_conv,
                "opposing_flow": w_opp,
                "turbulence": w_turb,
            },
        )

    if ("analysis" not in st.session_state or analyze_btn) and selected_video_path is not None:
        st.session_state["analysis"] = run_cv_pipeline(
            selected_video_path, max_frames, frame_stride, weights_path, sensitivity, thresholds
        )

    if "analysis" in st.session_state:
        base_data = st.session_state["analysis"]
        frames_data = rescore_sequence(base_data["frames_data"], thresholds)
        meta = base_data["meta"]
        incidents_df = extract_incidents(frames_data, meta.fps)
        render_header(base_data["mode_label"], len(incidents_df), base_data["latency_ms"])
    else:
        frames_data = []
        incidents_df = pd.DataFrame()
        render_header("Awaiting Video Input", 0, 0.0)

    tab_monitor, tab_3d, tab_incidents, tab_eval, tab_about = st.tabs([
        "📡 Command Center & Live Player",
        "🌐 3D Density & Zone Matrix",
        "🚨 Incident Log & Exports",
        "📊 Model Evaluation (MAE / RMSE)",
        "📘 Architecture & Responsible Use",
    ])

    with tab_monitor:
        if not frames_data:
            st.info("Select a demo scenario or upload a video in the sidebar, then click **Run CV Analysis**.")
        else:
            render_smooth_player(frames_data, show_grid=show_grid, fps=meta.fps)

            selected_idx = st.slider(
                f"Deep-Dive Frame Inspector ({meta.source_name})",
                0,
                len(frames_data) - 1,
                len(frames_data) - 1,
            )
            item = frames_data[selected_idx]
            prev_c = frames_data[selected_idx - 1]["count"] if selected_idx > 0 else item["count"]
            delta_c = item["count"] - prev_c

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                f'<div class="kpi-card"><div class="kpi-title">People Count</div><div class="kpi-value">{item["count"]:.0f}</div><div class="kpi-sub">{"+" if delta_c>=0 else ""}{delta_c:.1f} vs prior frame</div></div>',
                unsafe_allow_html=True,
            )
            k2.markdown(
                f'<div class="kpi-card"><div class="kpi-title">Peak Density &amp; Hotspot</div><div class="kpi-value">{item["peak_density"]:.4f}</div><div class="kpi-sub">Primary: {item["hotspot_zone"]}</div></div>',
                unsafe_allow_html=True,
            )
            k3.markdown(
                f'<div class="kpi-card"><div class="kpi-title">Flow Speed &amp; Turbulence</div><div class="kpi-value">{item["speed"]:.2f} <span style="font-size:0.85rem;color:#64748b;">px/f</span></div><div class="kpi-sub">Conv: {item["convergence"]*100:.0f}% · Opp: {item["opposing"]*100:.0f}%</div></div>',
                unsafe_allow_html=True,
            )
            k4.markdown(
                f'<div class="kpi-card"><div class="kpi-title">Dominant Direction</div><div class="kpi-value" style="font-size:1.35rem;">{item["direction"]}</div><div class="kpi-sub">Turbulence: {item["turbulence"]:.2f}</div></div>',
                unsafe_allow_html=True,
            )

            lvl = item["risk_level"]
            badge_bg = RISK_COLORS[lvl][0]
            alerts_str = " · ".join(item["alerts"]) if item["alerts"] else "No threshold breach"
            st.markdown(
                f"""
                <div class="risk-banner risk-{lvl.lower()}">
                    <span class="risk-badge" style="background:{badge_bg};color:#ffffff;">{lvl} RISK · {item['risk_score']*100:.0f}%</span>
                    <strong style="color:#0f172a;">{item['explanation']}</strong>
                    <div style="font-size:0.8rem;color:#475569;margin-top:0.35rem;">Triggered Signals: {alerts_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            v1, v2, v3 = st.columns(3)
            with v1:
                st.caption("1. CCTV Frame + Hotspot Reticles")
                st.image(render_hotspot_hud(item["frame"], item["density_map"], item["grid_densities"], item["zone_risks"], show_grid), use_container_width=True)
            with v2:
                st.caption("2. CSRNet Density + Isolines")
                st.image(render_density_heatmap(item["frame"], item["density_map"]), use_container_width=True)
            with v3:
                st.caption("3. Optical Flow Vectors")
                st.image(render_optical_flow_overlay(item["frame"], item["flow_field"]), use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(make_risk_gauge(item["risk_score"], lvl), use_container_width=True)
            with c2:
                st.plotly_chart(make_signal_radar(item["signals"]), use_container_width=True)

            trend_df = pd.DataFrame([
                {"frame": d["frame_idx"], "count": d["count"], "risk_pct": d["risk_score"] * 100.0}
                for d in frames_data
            ])
            st.plotly_chart(make_trend_chart(trend_df, low_max, med_max), use_container_width=True)

    with tab_3d:
        if not frames_data:
            st.info("Run CV Analysis first to inspect 3D spatial density and regional zone risks.")
        else:
            idx_3d = st.slider("Select Frame for 3D Inspection", 0, len(frames_data) - 1, len(frames_data) - 1, key="slider_3d")
            item_3d = frames_data[idx_3d]
            col_a, col_b = st.columns([1.3, 1])
            with col_a:
                st.plotly_chart(make_3d_density_surface(item_3d["density_map"]), use_container_width=True)
            with col_b:
                st.plotly_chart(make_zone_risk_heatmap(item_3d["zone_risks"], item_3d["grid_densities"]), use_container_width=True)

    with tab_incidents:
        if not frames_data:
            st.info("Run CV Analysis first to generate the incident log and exports.")
        else:
            st.markdown("### 🚨 Automated Risk Incident Timeline")
            if incidents_df.empty:
                st.success("No Medium or High risk incidents were triggered under the current thresholds.")
            else:
                st.dataframe(incidents_df, use_container_width=True)
                st.download_button(
                    "📥 Download Incident Report (CSV)",
                    data=incidents_df.to_csv(index=False).encode("utf-8"),
                    file_name="stampede_risk_incidents.csv",
                    mime="text/csv",
                )

            st.divider()
            st.markdown("### 🎬 Export Annotated Quad-View Analysis Video")
            if st.button("Build Annotated MP4 for Download"):
                out_mp4 = Path(tempfile.gettempdir()) / "crowd_annotated_quad.mp4"
                with st.spinner("Encoding 2×2 Quad-View MP4..."):
                    export_annotated_video(frames_data, str(out_mp4), fps=max(8.0, meta.fps / 2.0), show_grid=show_grid)
                st.download_button(
                    "📥 Download Quad-View MP4",
                    data=out_mp4.read_bytes(),
                    file_name="crowd_risk_quad_analysis.mp4",
                    mime="video/mp4",
                )

    with tab_eval:
        st.markdown("### 📏 Crowd-Counting & Risk Alert Evaluation")
        eval_mode = st.radio("Evaluation Source", ["Illustrative Dataset Benchmark", "Upload Ground-Truth CSV"], horizontal=True)
        eval_res = None
        if eval_mode == "Illustrative Dataset Benchmark":
            ds_choice = st.selectbox("Select Reference Dataset", ["ShanghaiTech Part B", "ShanghaiTech Part A", "UCF-QNRF"])
            eval_res = generate_benchmark_samples(ds_choice, n=35)
        else:
            csv_file = st.file_uploader("Upload CSV with columns: Ground Truth, Predicted", type=["csv"])
            if csv_file is not None:
                df_in = pd.read_csv(csv_file)
                if {"Ground Truth", "Predicted"}.issubset(df_in.columns):
                    names = df_in["Sample"].astype(str).tolist() if "Sample" in df_in.columns else None
                    eval_res = evaluate_counting(df_in["Predicted"].tolist(), df_in["Ground Truth"].tolist(), names)
                else:
                    st.error("CSV must contain 'Ground Truth' and 'Predicted' columns.")

        if eval_res is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", f"{eval_res.mae:.2f}")
            m2.metric("RMSE", f"{eval_res.rmse:.2f}")
            m3.metric("MAPE", f"{eval_res.mape:.1f}%")
            m4.metric("Samples", f"{eval_res.num_samples}")

            ec1, ec2 = st.columns(2)
            with ec1:
                fig_s = px.scatter(eval_res.dataframe, x="Ground Truth", y="Predicted", hover_name="Sample", title="Predicted vs Ground Truth", template="plotly_white")
                mv = float(max(eval_res.dataframe["Ground Truth"].max(), eval_res.dataframe["Predicted"].max()))
                fig_s.add_shape(type="line", x0=0, y0=0, x1=mv, y1=mv, line=dict(color="#059669", dash="dash"))
                fig_s.update_layout(paper_bgcolor="#ffffff")
                st.plotly_chart(fig_s, use_container_width=True)
            with ec2:
                fig_h = px.histogram(eval_res.dataframe, x="Absolute Error", nbins=15, title="Absolute Error Distribution", template="plotly_white", color_discrete_sequence=["#0284c7"])
                fig_h.update_layout(paper_bgcolor="#ffffff")
                st.plotly_chart(fig_h, use_container_width=True)

        st.divider()
        st.markdown("#### 🚨 Separate Risk Alert Classification Benchmark")
        y_true_demo = ["Low"]*14 + ["Medium"]*10 + ["High"]*8
        y_pred_demo = ["Low"]*13 + ["Medium"] + ["Medium"]*8 + ["Low", "High"] + ["High"]*7 + ["Medium"]
        risk_metrics, cm_df = evaluate_risk_classification(y_true_demo, y_pred_demo)
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("Accuracy", f"{risk_metrics['Accuracy']*100:.1f}%")
        rm2.metric("Macro Precision", f"{risk_metrics['Macro Precision']*100:.1f}%")
        rm3.metric("Macro Recall", f"{risk_metrics['Macro Recall']*100:.1f}%")
        rm4.metric("Macro F1-Score", f"{risk_metrics['Macro F1-Score']*100:.1f}%")
        st.plotly_chart(px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues", title="Risk Confusion Matrix", template="plotly_white"), use_container_width=True)

    with tab_about:
        st.markdown("### System Architecture & Responsible Use")
        st.markdown(
            """
            - **Module 1 (`src/video_processor.py`)**: OpenCV frame decoding & synthetic CCTV crowd generator.
            - **Module 2 (`src/crowd_counter.py`)**: PyTorch `CSRNet` (VGG-16 frontend + dilated CNN backend) with `.pth` checkpoint support and calibrated DoG spatial density mode.
            - **Module 3 (`src/flow_analyzer.py`)**: Dense Farneback optical flow computing speed (`px/frame`), direction, convergence, opposing flow, and spatial turbulence.
            - **Module 4 (`src/risk_estimator.py`)**: 6-signal EMA-smoothed risk engine with `3×4` zone attribution and instant re-scoring.
            - **Module 5 (`app.py`)**: Synchronized 2×2 Quad-View HTML5 player, 3D density terrain, incident log, and MP4/CSV export.
            """
        )
        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Responsible Use &amp; Limitations:</strong> Intended as an early-warning decision-support prototype.
                Image-plane speed (<code>px/frame</code>) and pixel density require camera calibration for physical units.
                Risk thresholds are illustrative and must be validated per camera and venue.
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
