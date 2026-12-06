"""Advanced visualization helpers: density isolines, hotspot bounding reticles, optical flow, and quad-view export."""

from pathlib import Path
from typing import List
import cv2
import numpy as np

from src.config import GRID_COLS, GRID_ROWS


def render_density_heatmap(frame_rgb: np.ndarray, density_map: np.ndarray, alpha: float = 0.54) -> np.ndarray:
    """Overlay a colorized crowd density heatmap with high-density contour isolines."""
    norm = density_map.copy()
    max_val = float(np.percentile(norm, 99.5)) if np.max(norm) > 0 else 1.0
    if max_val > 1e-6:
        norm = np.clip(norm / max_val, 0.0, 1.0)
    else:
        norm = np.zeros_like(norm)

    heat_u8 = (norm * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    mask = np.clip(norm * 1.45, 0.14, 1.0)[:, :, None] * alpha
    blended = frame_rgb.astype(np.float32) * (1.0 - mask) + heatmap_rgb.astype(np.float32) * mask
    out = np.clip(blended, 0, 255).astype(np.uint8)

    # Draw subtle contour isolines at 65% and 85% density levels
    for level, col in [(165, (250, 204, 21)), (215, (239, 68, 68))]:
        binary = (heat_u8 >= level).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, col, 1, cv2.LINE_AA)

    return out


def render_optical_flow_overlay(
    frame_rgb: np.ndarray,
    flow_field: np.ndarray,
    step: int = 20,
    min_mag: float = 0.35,
) -> np.ndarray:
    """Draw speed-coded optical flow velocity arrows onto the RGB frame."""
    canvas = frame_rgb.copy()
    h, w = canvas.shape[:2]

    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            dx, dy = flow_field[y, x]
            mag = float(np.hypot(dx, dy))
            if mag < min_mag:
                continue

            if mag >= 3.5:
                color = (239, 68, 68)     # High speed: Red
            elif mag >= 2.2:
                color = (249, 115, 22)    # Elevated: Orange
            elif mag >= 1.0:
                color = (250, 204, 21)    # Moderate: Yellow
            else:
                color = (34, 211, 238)    # Calm: Cyan

            scale = min(4.8, max(2.0, 18.0 / (mag + 1e-5)))
            end_x = int(np.clip(x + dx * scale, 0, w - 1))
            end_y = int(np.clip(y + dy * scale, 0, h - 1))
            cv2.arrowedLine(canvas, (x, y), (end_x, end_y), color, 1, cv2.LINE_AA, tipLength=0.35)

    return canvas


def render_hotspot_hud(
    frame_rgb: np.ndarray,
    density_map: np.ndarray,
    grid_densities: np.ndarray,
    zone_risks: np.ndarray = None,
    show_grid: bool = True,
) -> np.ndarray:
    """Draw 3x4 zone HUD and automatic AI bounding reticles around peak crowd hotspots."""
    canvas = frame_rgb.copy()
    h, w = canvas.shape[:2]

    if show_grid:
        row_h, col_w = h // GRID_ROWS, w // GRID_COLS
        max_cell = float(np.max(grid_densities)) if np.max(grid_densities) > 0 else 1.0
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                x0, y0 = c * col_w, r * row_h
                x1 = w if c == GRID_COLS - 1 else (c + 1) * col_w
                y1 = h if r == GRID_ROWS - 1 else (r + 1) * row_h
                val = float(grid_densities[r, c])
                ratio = float(zone_risks[r, c]) if zone_risks is not None else (val / max_cell)

                color = (239, 68, 68) if ratio >= 0.65 else ((245, 158, 11) if ratio >= 0.35 else (16, 185, 129))
                cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), color, 1)
                cv2.putText(canvas, f"Z{r*GRID_COLS + c + 1}:{val:.0f}", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Detect top crowd bottleneck clusters from density_map
    max_d = float(np.max(density_map))
    if max_d > 1e-5:
        thresh = max_d * 0.58
        mask = (density_map >= thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        for idx, cnt in enumerate(contours):
            if cv2.contourArea(cnt) < 120:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            col = (239, 68, 68) if idx == 0 else (245, 158, 11)
            # Corner-bracket reticle style
            c_len = max(8, min(bw, bh) // 4)
            cv2.line(canvas, (x, y), (x + c_len, y), col, 2)
            cv2.line(canvas, (x, y), (x, y + c_len), col, 2)
            cv2.line(canvas, (x + bw, y), (x + bw - c_len, y), col, 2)
            cv2.line(canvas, (x + bw, y), (x + bw, y + c_len), col, 2)
            cv2.line(canvas, (x, y + bh), (x + c_len, y + bh), col, 2)
            cv2.line(canvas, (x, y + bh), (x, y + bh - c_len), col, 2)
            cv2.line(canvas, (x + bw, y + bh), (x + bw - c_len, y + bh), col, 2)
            cv2.line(canvas, (x + bw, y + bh), (x + bw, y + bh - c_len), col, 2)
            cv2.putText(canvas, f"HOTSPOT #{idx+1}", (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    return canvas


def build_quad_frame(item: dict, show_grid: bool = True) -> np.ndarray:
    """Compose a 2x2 synchronized HUD frame (Input+Hotspots | Heatmap | Optical Flow | Risk HUD)."""
    f_hud = render_hotspot_hud(item["frame"], item["density_map"], item["grid_densities"], item.get("zone_risks"), show_grid)
    f_heat = render_density_heatmap(item["frame"], item["density_map"])
    f_flow = render_optical_flow_overlay(item["frame"], item["flow_field"])

    # 4th panel: Combined Heatmap + Flow + Risk Badge
    f_comb = render_optical_flow_overlay(f_heat, item["flow_field"], step=24)
    lvl = item["risk_level"]
    badge_col = (239, 68, 68) if lvl == "High" else ((245, 158, 11) if lvl == "Medium" else (16, 185, 129))
    cv2.rectangle(f_comb, (8, 8), (295, 42), (10, 15, 30), -1)
    cv2.rectangle(f_comb, (8, 8), (295, 42), badge_col, 1)
    cv2.putText(
        f_comb,
        f"RISK: {lvl.upper()} ({item['risk_score']*100:.0f}%) | {item['count']:.0f} ppl",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        badge_col,
        1,
        cv2.LINE_AA,
    )

    h, w = f_hud.shape[:2]
    half_w, half_h = w // 2, h // 2
    p1 = cv2.resize(f_hud, (half_w, half_h))
    p2 = cv2.resize(f_heat, (half_w, half_h))
    p3 = cv2.resize(f_flow, (half_w, half_h))
    p4 = cv2.resize(f_comb, (half_w, half_h))

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    return np.vstack([top, bot])


def export_annotated_video(frames_data: List[dict], output_path: str, fps: float = 12.0, show_grid: bool = True) -> str:
    """Export the synchronized 2x2 Quad-View analysis to an MP4 file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    first = build_quad_frame(frames_data[0], show_grid=show_grid)
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    try:
        for item in frames_data:
            quad = build_quad_frame(item, show_grid=show_grid)
            writer.write(cv2.cvtColor(quad, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return output_path
