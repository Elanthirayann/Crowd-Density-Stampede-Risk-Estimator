"""Configuration defaults, thresholds, and visual constants."""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class RiskThresholds:
    """Configurable thresholds for the multi-signal risk estimator.

    Note: Illustrative prototype thresholds for relative indicators;
    must be tuned per camera & scene.
    """
    low_max_score: float = 0.35
    medium_max_score: float = 0.65

    # Normalization reference ceilings (illustrative defaults)
    density_peak_ceil: float = 0.030       # peak local density value
    density_growth_ceil: float = 0.14      # +14% count increase over window
    flow_speed_ceil: float = 3.0           # px/frame apparent speed
    convergence_ceil: float = 0.28         # inward divergence ratio
    opposing_flow_ceil: float = 0.38       # opposing vector ratio
    turbulence_ceil: float = 1.65          # spatial velocity std/turbulence

    # Signal weights (normalized automatically if user adjusts sliders)
    weights: Dict[str, float] = field(default_factory=lambda: {
        "local_density": 0.26,
        "density_growth": 0.14,
        "flow_speed": 0.18,
        "convergence": 0.18,
        "opposing_flow": 0.14,
        "turbulence": 0.10,
    })


RISK_COLORS: Dict[str, Tuple[str, str]] = {
    "Low": ("#10b981", "rgba(16, 185, 129, 0.16)"),
    "Medium": ("#f59e0b", "rgba(245, 158, 11, 0.18)"),
    "High": ("#ef4444", "rgba(239, 68, 68, 0.22)"),
}

DEFAULT_INPUT_SIZE: Tuple[int, int] = (640, 360)  # (width, height)
GRID_ROWS: int = 3
GRID_COLS: int = 4
