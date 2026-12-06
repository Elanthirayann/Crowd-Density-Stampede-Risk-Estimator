"""Module 4: Configurable multi-signal stampede risk estimation, zone attribution, and incident logging."""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.config import GRID_COLS, GRID_ROWS, RiskThresholds


@dataclass
class RiskAssessment:
    """Explainable risk score, zone breakdown, and status for a single frame."""
    score: float                         # Smoothed 0.0 to 1.0
    raw_score: float                     # Unsmoothed 0.0 to 1.0
    level: str                           # 'Low' | 'Medium' | 'High'
    signals: Dict[str, float]            # Normalized 0..1 signal contributions
    zone_risks: np.ndarray               # (GRID_ROWS, GRID_COLS) 0..1 regional risk
    hotspot_zone: str                    # Primary bottleneck zone e.g. 'Z6'
    explanation: str                     # Human-readable summary of contributing factors
    triggered_alerts: List[str]          # Specific warning badges


class RiskEstimator:
    """Combines 6 normalized crowd signals with EMA smoothing and zone-level attribution."""

    def __init__(self, thresholds: RiskThresholds = RiskThresholds(), ema_alpha: float = 0.45) -> None:
        self.thresholds = thresholds
        self.ema_alpha = ema_alpha
        self._prev_score: float = 0.0

    def reset(self) -> None:
        self._prev_score = 0.0

    def evaluate(
        self,
        peak_density: float,
        count_history: List[float],
        mean_speed: float,
        convergence_score: float,
        opposing_flow_ratio: float,
        turbulence_score: float = 0.0,
        grid_densities: np.ndarray = None,
        grid_speeds: np.ndarray = None,
    ) -> RiskAssessment:
        t = self.thresholds

        if len(count_history) >= 6:
            recent = count_history[-12:]
            mid = max(1, len(recent) // 2)
            prev_avg = float(np.mean(recent[:mid])) + 1e-5
            curr_avg = float(np.mean(recent[mid:]))
            growth_rate = max(0.0, (curr_avg - prev_avg) / prev_avg)
        else:
            growth_rate = 0.0

        signals = {
            "local_density": float(np.clip(peak_density / max(1e-5, t.density_peak_ceil), 0.0, 1.0)),
            "density_growth": float(np.clip(growth_rate / max(1e-5, t.density_growth_ceil), 0.0, 1.0)),
            "flow_speed": float(np.clip(mean_speed / max(1e-5, t.flow_speed_ceil), 0.0, 1.0)),
            "convergence": float(np.clip(convergence_score / max(1e-5, t.convergence_ceil), 0.0, 1.0)),
            "opposing_flow": float(np.clip(opposing_flow_ratio / max(1e-5, t.opposing_flow_ceil), 0.0, 1.0)),
            "turbulence": float(np.clip(turbulence_score / max(1e-5, t.turbulence_ceil), 0.0, 1.0)),
        }

        raw_weights = t.weights
        w_sum = sum(raw_weights.get(k, 0.0) for k in signals)
        norm_weights = {k: (raw_weights.get(k, 0.0) / w_sum if w_sum > 1e-6 else 1.0 / len(signals)) for k in signals}

        raw_score = float(np.clip(sum(signals[k] * norm_weights[k] for k in signals), 0.0, 1.0))
        if len(count_history) <= 1:
            score = raw_score
        else:
            score = float(self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * self._prev_score)
        self._prev_score = score

        if score < t.low_max_score:
            level = "Low"
        elif score < t.medium_max_score:
            level = "Medium"
        else:
            level = "High"

        # Compute 3x4 Zone Risk Matrix
        if grid_densities is not None and grid_speeds is not None:
            gd_norm = grid_densities / max(1.0, float(np.max(grid_densities)))
            gs_norm = np.clip(grid_speeds / max(1e-5, t.flow_speed_ceil), 0.0, 1.0)
            zone_risks = np.clip(0.60 * gd_norm + 0.40 * gs_norm, 0.0, 1.0) * (0.5 + 0.5 * score)
        else:
            zone_risks = np.full((GRID_ROWS, GRID_COLS), score, dtype=np.float32)

        flat_idx = int(np.argmax(zone_risks))
        hotspot_zone = f"Zone Z{flat_idx + 1}"

        label_map = {
            "local_density": "high local crowd density",
            "density_growth": "rapid crowd buildup",
            "flow_speed": "elevated movement speed",
            "convergence": "strong flow convergence",
            "opposing_flow": "opposing counter-flows",
            "turbulence": "chaotic flow turbulence",
        }
        sorted_sigs = sorted(signals.items(), key=lambda kv: kv[1], reverse=True)
        active_reasons = [label_map[k] for k, v in sorted_sigs if v >= 0.45]
        triggered = [label_map[k].title() for k, v in sorted_sigs if v >= 0.60]

        if level == "Low":
            explanation = f"Normal crowd conditions. Peak activity in {hotspot_zone}."
        elif not active_reasons:
            explanation = f"{level} indicative risk concentrated in {hotspot_zone}."
        else:
            explanation = f"{level} indicative risk in {hotspot_zone} driven by " + ", ".join(active_reasons[:3]) + "."

        return RiskAssessment(
            score=score,
            raw_score=raw_score,
            level=level,
            signals=signals,
            zone_risks=zone_risks,
            hotspot_zone=hotspot_zone,
            explanation=explanation,
            triggered_alerts=triggered,
        )


def rescore_sequence(frames_data: List[dict], thresholds: RiskThresholds) -> List[dict]:
    """Re-evaluate risk scores, zone risks, and explanations instantaneously without re-running CV."""
    estimator = RiskEstimator(thresholds=thresholds)
    count_history: List[float] = []
    updated: List[dict] = []

    for item in frames_data:
        count_history.append(item["count"])
        res = estimator.evaluate(
            peak_density=item["peak_density"],
            count_history=count_history,
            mean_speed=item["speed"],
            convergence_score=item["convergence"],
            opposing_flow_ratio=item["opposing"],
            turbulence_score=item.get("turbulence", 0.0),
            grid_densities=item["grid_densities"],
            grid_speeds=item.get("grid_speeds"),
        )
        new_item = dict(item)
        new_item.update({
            "risk_score": res.score,
            "risk_level": res.level,
            "signals": res.signals,
            "zone_risks": res.zone_risks,
            "hotspot_zone": res.hotspot_zone,
            "explanation": res.explanation,
            "alerts": res.triggered_alerts,
        })
        updated.append(new_item)

    return updated
