"""Module 3: Crowd movement analysis using OpenCV Farneback dense optical flow."""

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from src.config import GRID_COLS, GRID_ROWS


@dataclass
class FlowResult:
    """Optical flow metrics, turbulence, and regional vector statistics."""
    flow_field: np.ndarray            # (H, W, 2) float32 dx, dy in px/frame
    mean_speed: float                 # Average active motion magnitude (px/frame)
    max_speed: float                  # 95th percentile speed (px/frame)
    dominant_angle_deg: float         # 0-360 degrees
    dominant_direction: str           # Compass label e.g. 'East ->'
    convergence_score: float          # 0..1 inward flow compression indicator
    opposing_flow_ratio: float        # 0..1 fraction of vectors opposing dominant direction
    turbulence_score: float           # Spatial velocity variance / curl indicator
    active_motion_ratio: float        # 0..1 fraction of pixels with significant motion
    grid_speeds: np.ndarray           # (GRID_ROWS, GRID_COLS) regional mean speed


def _angle_to_compass(angle_deg: float) -> str:
    dirs = [
        ("East →", 0),
        ("South-East ↘", 45),
        ("South ↓", 90),
        ("South-West ↙", 135),
        ("West ←", 180),
        ("North-West ↖", 225),
        ("North ↑", 270),
        ("North-East ↗", 315),
    ]
    best = min(dirs, key=lambda d: min(abs(angle_deg - d[1]), 360 - abs(angle_deg - d[1])))
    return best[0]


class FlowAnalyzer:
    """Estimates apparent crowd movement, convergence, opposing flow, and turbulence."""

    def __init__(self, motion_threshold: float = 0.35) -> None:
        self.motion_threshold = motion_threshold

    def analyze(self, prev_rgb: Optional[np.ndarray], curr_rgb: np.ndarray) -> FlowResult:
        h, w = curr_rgb.shape[:2]
        zero_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

        if prev_rgb is None:
            return FlowResult(
                flow_field=np.zeros((h, w, 2), dtype=np.float32),
                mean_speed=0.0,
                max_speed=0.0,
                dominant_angle_deg=0.0,
                dominant_direction="Stationary •",
                convergence_score=0.0,
                opposing_flow_ratio=0.0,
                turbulence_score=0.0,
                active_motion_ratio=0.0,
                grid_speeds=zero_grid,
            )

        prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        dx = flow[:, :, 0]
        dy = flow[:, :, 1]
        mag = np.sqrt(dx * dx + dy * dy)

        # Regional speed breakdown
        grid_speeds = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        row_h, col_w = h // GRID_ROWS, w // GRID_COLS
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                r_end = h if r == GRID_ROWS - 1 else (r + 1) * row_h
                c_end = w if c == GRID_COLS - 1 else (c + 1) * col_w
                patch = mag[r * row_h:r_end, c * col_w:c_end]
                active_patch = patch[patch > self.motion_threshold]
                grid_speeds[r, c] = float(np.mean(active_patch)) if active_patch.size > 0 else 0.0

        active_mask = mag > self.motion_threshold
        active_count = int(np.sum(active_mask))
        active_ratio = active_count / float(h * w)

        if active_count < 25:
            return FlowResult(
                flow_field=flow,
                mean_speed=float(np.mean(mag)),
                max_speed=float(np.percentile(mag, 95)),
                dominant_angle_deg=0.0,
                dominant_direction="Low Motion •",
                convergence_score=0.0,
                opposing_flow_ratio=0.0,
                turbulence_score=0.0,
                active_motion_ratio=active_ratio,
                grid_speeds=grid_speeds,
            )

        active_dx = dx[active_mask]
        active_dy = dy[active_mask]
        active_mag = mag[active_mask]

        mean_speed = float(np.mean(active_mag))
        max_speed = float(np.percentile(active_mag, 95))

        sum_dx = float(np.sum(active_dx))
        sum_dy = float(np.sum(active_dy))
        dom_angle = float(np.degrees(np.arctan2(sum_dy, sum_dx)) % 360.0)
        dom_dir = _angle_to_compass(dom_angle)

        dom_norm = np.hypot(sum_dx, sum_dy) + 1e-6
        ux, uy = sum_dx / dom_norm, sum_dy / dom_norm
        cos_sim = (active_dx * ux + active_dy * uy) / (active_mag + 1e-6)
        opposing_ratio = float(np.mean(cos_sim < -0.20))

        # Convergence: negative divergence (-div(F)) in active regions
        du_dx = np.gradient(dx, axis=1)
        dv_dy = np.gradient(dy, axis=0)
        divergence = du_dx + dv_dy
        neg_div = np.maximum(-divergence[active_mask], 0.0)
        convergence = float(np.clip(np.mean(neg_div) * 3.2, 0.0, 1.0))

        # Turbulence: spatial velocity dispersion (std of dx, dy) + vorticity (curl)
        dv_dx = np.gradient(dy, axis=1)
        du_dy = np.gradient(dx, axis=0)
        curl = np.abs(dv_dx - du_dy)[active_mask]
        vel_disp = float(np.std(active_dx) + np.std(active_dy))
        turbulence = float(0.65 * vel_disp + 0.35 * np.mean(curl) * 4.0)

        return FlowResult(
            flow_field=flow,
            mean_speed=mean_speed,
            max_speed=max_speed,
            dominant_angle_deg=dom_angle,
            dominant_direction=dom_dir,
            convergence_score=convergence,
            opposing_flow_ratio=opposing_ratio,
            turbulence_score=turbulence,
            active_motion_ratio=active_ratio,
            grid_speeds=grid_speeds,
        )
