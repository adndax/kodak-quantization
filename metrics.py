"""Quality and rate metrics: MSE, PSNR, SSIM, bits per pixel, compression ratio."""

import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

BITS_PER_PIXEL_RAW = 24  # 8-bit RGB


def mse(ref: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error over all RGB values."""
    return float(mean_squared_error(ref, test))


def psnr(ref: np.ndarray, test: np.ndarray, data_range: int = 255) -> float:
    """Peak signal-to-noise ratio in dB (inf if identical)."""
    if np.array_equal(ref, test):
        return float("inf")
    return float(peak_signal_noise_ratio(ref, test, data_range=data_range))


def ssim(ref: np.ndarray, test: np.ndarray, cfg: dict) -> float:
    """Mean SSIM over RGB channels, Wang et al. (2004) settings from config."""
    return float(structural_similarity(ref, test, channel_axis=-1, **cfg))


def bpp(bits: int, shape: tuple[int, ...]) -> float:
    """Bits per pixel of the original image size."""
    return bits / (shape[0] * shape[1])


def compression_ratio(bpp_value: float) -> float:
    """Compression ratio against raw 24-bit RGB."""
    return BITS_PER_PIXEL_RAW / bpp_value


def evaluate(ref: np.ndarray, test: np.ndarray, bits: int, ssim_cfg: dict) -> dict[str, float]:
    """All metrics of one decoded image as a dict."""
    rate = bpp(bits, ref.shape)
    return {
        "bits": bits,
        "bpp": rate,
        "cr": compression_ratio(rate),
        "mse": mse(ref, test),
        "psnr": psnr(ref, test),
        "ssim": ssim(ref, test, ssim_cfg),
    }
