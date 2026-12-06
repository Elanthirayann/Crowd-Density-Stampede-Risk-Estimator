"""Module 2: Crowd counting and density estimation using CSRNet (PyTorch) + calibrated DoG head-cluster mode."""

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import torch
import torch.nn as nn

from src.config import GRID_COLS, GRID_ROWS


class CSRNet(nn.Module):
    """CSRNet: Dilated Convolutional Neural Network for Crowd Counting (Li et al., CVPR 2018).

    Frontend: First 10 convolutional layers of VGG-16 (3 max-pooling layers -> 1/8th scale).
    Backend: 6 dilated convolutional layers preserving spatial resolution.
    Output: 1-channel spatial density map whose sum estimates the crowd count.
    """

    def __init__(self) -> None:
        super().__init__()
        self.frontend_feat = [
            64, 64, "M",
            128, 128, "M",
            256, 256, 256, "M",
            512, 512, 512,
        ]
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.frontend = self._make_layers(self.frontend_feat, in_channels=3, dilation=False)
        self.backend = self._make_layers(self.backend_feat, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    @staticmethod
    def _make_layers(cfg: list, in_channels: int = 3, dilation: bool = False) -> nn.Sequential:
        layers = []
        d_rate = 2 if dilation else 1
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                conv2d = nn.Conv2d(
                    in_channels,
                    v,
                    kernel_size=3,
                    padding=d_rate,
                    dilation=d_rate,
                )
                layers.extend([conv2d, nn.ReLU(inplace=True)])
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return torch.relu(x)


@dataclass
class DensityResult:
    """Output from crowd counting and density map estimation for a single frame."""
    density_map: np.ndarray       # 2D float32 array (H, W)
    estimated_count: float        # Integral of density map
    peak_density: float           # 99th percentile local density indicator
    mean_density: float           # Mean density across frame
    grid_densities: np.ndarray    # (GRID_ROWS, GRID_COLS) regional counts
    mode_label: str               # Active inference mode


class CrowdCounter:
    """Wrapper around CSRNet with optional trained checkpoint loading and calibrated DoG density fallback."""

    def __init__(self, weights_path: Optional[str] = None, sensitivity: float = 1.0) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sensitivity = float(sensitivity)
        self.model = CSRNet().to(self.device)
        self.model.eval()
        self.has_trained_weights = False
        self.mode_label = "CSRNet Architecture + Calibrated DoG Density (Demo Mode)"

        if weights_path:
            self.load_weights(weights_path)

    def load_weights(self, weights_path: str) -> None:
        """Load a pretrained CSRNet .pth/.pt checkpoint."""
        checkpoint = torch.load(weights_path, map_location=self.device)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.model.load_state_dict(cleaned, strict=False)
        self.model.eval()
        self.has_trained_weights = True
        self.mode_label = "CSRNet (Loaded Trained Weights)"

    def _preprocess_tensor(self, frame_rgb: np.ndarray) -> torch.Tensor:
        img = frame_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    def _compute_calibrated_demo_density(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Estimate spatial crowd density without external weights using Difference-of-Gaussians head-cluster detection.

        Suppresses background grid/pavement texture and produces ~1 Gaussian kernel per person cluster
        so counts and spatial hotspots remain realistic out of the box.
        """
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # Multi-scale Difference-of-Gaussians (DoG) tuned to head/person scale
        g_fine = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.8)
        g_coarse = cv2.GaussianBlur(gray, (0, 0), sigmaX=4.8)
        dog = np.abs(g_fine - g_coarse)

        # Suppress faint background lines via morphological opening on thresholded response
        thresh = max(0.048, float(np.mean(dog) + 1.45 * np.std(dog)))
        local_max = maximum_filter(dog, size=11)
        peaks = ((dog == local_max) & (dog > thresh)).astype(np.float32)

        # Smooth peaks into a continuous CSRNet-style Gaussian density map
        density = gaussian_filter(peaks, sigma=11.0)

        raw_sum = float(np.sum(density))
        peak_count = float(np.sum(peaks))
        if raw_sum > 1e-6:
            density = density * ((peak_count * self.sensitivity) / raw_sum)

        return density.astype(np.float32)

    def predict(self, frame_rgb: np.ndarray) -> DensityResult:
        """Predict crowd density map and regional statistics for a single RGB frame."""
        h, w = frame_rgb.shape[:2]

        if self.has_trained_weights:
            tensor = self._preprocess_tensor(frame_rgb)
            with torch.no_grad():
                out = self.model(tensor).squeeze().cpu().numpy()
            density_map = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
            density_map = np.maximum(density_map, 0.0)
            orig_sum = float(np.sum(out))
            resized_sum = float(np.sum(density_map))
            if resized_sum > 1e-6:
                density_map = density_map * (orig_sum / resized_sum)
        else:
            density_map = self._compute_calibrated_demo_density(frame_rgb)

        estimated_count = float(np.sum(density_map))
        peak_density = float(np.percentile(density_map, 99))
        mean_density = float(np.mean(density_map))

        # Region-wise density breakdown (GRID_ROWS x GRID_COLS)
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        row_h = h // GRID_ROWS
        col_w = w // GRID_COLS
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                r_end = h if r == GRID_ROWS - 1 else (r + 1) * row_h
                c_end = w if c == GRID_COLS - 1 else (c + 1) * col_w
                grid[r, c] = float(np.sum(density_map[r * row_h:r_end, c * col_w:c_end]))

        return DensityResult(
            density_map=density_map,
            estimated_count=estimated_count,
            peak_density=peak_density,
            mean_density=mean_density,
            grid_densities=grid,
            mode_label=self.mode_label,
        )
