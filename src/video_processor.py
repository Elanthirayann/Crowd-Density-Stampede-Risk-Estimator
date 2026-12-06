"""Module 1: Video input, preprocessing, and synthetic crowd scenario generator."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.config import DEFAULT_INPUT_SIZE


@dataclass
class VideoMetadata:
    """Metadata describing the loaded or generated video source."""
    source_name: str
    fps: float
    total_frames: int
    analyzed_frames: int
    width: int
    height: int


def preprocess_frame(
    frame_bgr: np.ndarray,
    target_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> np.ndarray:
    """Resize a BGR frame to target_size and convert to RGB."""
    resized = cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def extract_frames(
    video_path: str,
    max_frames: int = 100,
    frame_stride: int = 2,
    target_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> Tuple[List[np.ndarray], VideoMetadata]:
    """Decode video frames with OpenCV and preprocess them for inference."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frames: List[np.ndarray] = []
    frame_idx = 0

    try:
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % max(1, frame_stride) == 0:
                frames.append(preprocess_frame(frame, target_size=target_size))
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError("No readable frames were found in the uploaded video.")

    meta = VideoMetadata(
        source_name=Path(video_path).name,
        fps=float(fps),
        total_frames=total_frames if total_frames > 0 else frame_idx,
        analyzed_frames=len(frames),
        width=target_size[0],
        height=target_size[1],
    )
    return frames, meta


def _draw_cctv_background(width: int, height: int) -> np.ndarray:
    """Create a realistic dark-pavement CCTV concourse background."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    # Subtle gradient floor
    y_grad = np.linspace(38, 56, height, dtype=np.uint8)[:, None]
    bg[:, :, 0] = y_grad
    bg[:, :, 1] = y_grad + 2
    bg[:, :, 2] = y_grad + 6

    # Perspective concourse tiles / guide lines
    for x in range(40, width, 80):
        cv2.line(bg, (x, 0), (x, height), (58, 62, 68), 1, cv2.LINE_AA)
    for y in range(36, height, 60):
        cv2.line(bg, (0, y), (width, y), (58, 62, 68), 1, cv2.LINE_AA)

    # Subtle barrier/corridor markings
    cv2.rectangle(bg, (12, 12), (width - 12, height - 12), (72, 82, 96), 1)
    return bg


def generate_synthetic_crowd_video(
    scenario: str,
    output_path: str,
    num_frames: int = 75,
    size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
    fps: int = 15,
) -> str:
    """Generate an annotated-free synthetic CCTV crowd video for testing & demos.

    Scenarios:
        - 'normal_commute': Steady directional flow, moderate crowd, low risk.
        - 'festival_bottleneck': Growing density near center choke point, medium risk.
        - 'stampede_convergence': Dense crowd with fast converging & opposing flows, high risk.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    rng = np.random.default_rng(seed=42 if scenario == "normal_commute" else (77 if scenario == "festival_bottleneck" else 99))

    if scenario == "normal_commute":
        n_agents = 70
        pos = np.column_stack([
            rng.uniform(20, width - 20, n_agents),
            rng.uniform(30, height - 30, n_agents),
        ])
        vel = np.column_stack([
            rng.uniform(1.4, 2.3, n_agents),
            rng.uniform(-0.3, 0.3, n_agents),
        ])
    elif scenario == "festival_bottleneck":
        n_agents = 165
        pos = np.column_stack([
            rng.uniform(20, width - 20, n_agents),
            rng.uniform(25, height - 25, n_agents),
        ])
        vel = np.column_stack([
            rng.uniform(0.8, 1.8, n_agents),
            rng.uniform(-0.6, 0.6, n_agents),
        ])
    else:  # stampede_convergence
        n_agents = 260
        pos = np.column_stack([
            rng.uniform(15, width - 15, n_agents),
            rng.uniform(20, height - 20, n_agents),
        ])
        vel = np.zeros((n_agents, 2), dtype=np.float64)

    # Distinct clothing / head tones for realistic visual contrast
    palette = [
        (210, 215, 225),
        (170, 195, 220),
        (225, 195, 165),
        (185, 175, 210),
        (165, 210, 195),
        (235, 225, 200),
    ]
    agent_colors = [palette[i % len(palette)] for i in range(n_agents)]
    agent_radii = rng.integers(4, 7, size=n_agents)

    base_bg = _draw_cctv_background(width, height)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter for {output_path}")

    center = np.array([width * 0.52, height * 0.50])

    try:
        for t in range(num_frames):
            frame = base_bg.copy()
            progress = t / max(1, num_frames - 1)

            if scenario == "normal_commute":
                active_count = n_agents
                pos[:, 0] = (pos[:, 0] + vel[:, 0]) % width
                pos[:, 1] = np.clip(pos[:, 1] + vel[:, 1] + rng.normal(0, 0.15, n_agents), 20, height - 20)

            elif scenario == "festival_bottleneck":
                active_count = int(95 + 70 * progress)
                to_center = center - pos[:active_count]
                dist = np.linalg.norm(to_center, axis=1, keepdims=True) + 1e-5
                pull = (to_center / dist) * (0.45 + 0.9 * progress)
                swirl = np.column_stack([-to_center[:, 1], to_center[:, 0]]) / dist * 0.65
                pos[:active_count] += vel[:active_count] * 0.45 + pull + swirl
                pos[:active_count, 0] = np.clip(pos[:active_count, 0], 18, width - 18)
                pos[:active_count, 1] = np.clip(pos[:active_count, 1], 18, height - 18)

            else:  # stampede_convergence
                active_count = int(145 + 115 * min(1.0, progress * 1.15))
                half = active_count // 2
                # Group A surges inward from left/top toward center; Group B opposes from right/bottom
                to_center = center - pos[:active_count]
                dist = np.linalg.norm(to_center, axis=1, keepdims=True) + 1e-5
                speed_boost = 1.6 + 2.8 * progress
                converge_vec = (to_center / dist) * speed_boost

                oppose_vec = np.zeros_like(converge_vec)
                oppose_vec[:half, 0] = 1.8 * (0.5 + progress)
                oppose_vec[half:, 0] = -1.8 * (0.5 + progress)

                jitter = rng.normal(0, 0.75, size=(active_count, 2))
                pos[:active_count] += converge_vec * 0.72 + oppose_vec * 0.55 + jitter

                # Respawn agents that bunch too tightly at the exact pixel so motion remains visible
                too_close = (dist[:, 0] < 14) & (rng.random(active_count) < 0.12)
                if np.any(too_close):
                    side = rng.choice([-1, 1], size=np.sum(too_close))
                    pos[:active_count][too_close, 0] = np.where(side > 0, width - 25, 25)
                    pos[:active_count][too_close, 1] = rng.uniform(25, height - 25, size=np.sum(too_close))

                pos[:active_count, 0] = np.clip(pos[:active_count, 0], 14, width - 14)
                pos[:active_count, 1] = np.clip(pos[:active_count, 1], 14, height - 14)

            # Render people (shadow + shoulders + head)
            for i in range(active_count):
                x, y = int(pos[i, 0]), int(pos[i, 1])
                r = int(agent_radii[i])
                col = agent_colors[i]
                cv2.ellipse(frame, (x + 2, y + 3), (r + 2, r), 0, 0, 360, (25, 28, 34), -1)
                cv2.ellipse(frame, (x, y + 1), (r + 1, max(3, r - 1)), 0, 0, 360, col, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y - 1), max(2, r - 2), (42, 46, 54), -1, cv2.LINE_AA)

            # Subtle sensor noise for realistic CCTV texture
            noise = rng.integers(-4, 5, size=frame.shape, dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    return output_path
