"""Student 6: periodic image-noise removal and restoration evaluation.

The functions in this module implement the Student 6 workflow from the
combined Student 5/6 notebook without notebook state, so the image UI can call
the processing steps directly.
"""

from __future__ import annotations

import numpy as np


def _as_grayscale_array(image: np.ndarray) -> np.ndarray:
    """Validate and return an image as a two-dimensional NumPy array."""
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("A non-empty 2D grayscale image is required.")
    return array


def add_periodic_noise(
    gray_image: np.ndarray,
    amplitude: float = 30.0,
    noise_fx: int = 45,
    noise_fy: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Add a known sinusoidal pattern and clip the result to the 8-bit range.

    ``noise_fx`` and ``noise_fy`` are whole cycles across the image width and
    height. The returned pair is ``(noisy_image, noise_pattern)``.
    """
    image = _as_grayscale_array(gray_image).astype(np.float64, copy=False)
    rows, cols = image.shape
    if abs(noise_fx) >= cols // 2 or abs(noise_fy) >= rows // 2:
        raise ValueError("Noise frequencies must be below the image Nyquist limits.")

    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    noise_pattern = amplitude * np.sin(
        2.0 * np.pi * (noise_fx * x / cols + noise_fy * y / rows)
    )
    noisy_image = np.clip(np.round(image + noise_pattern), 0, 255)
    return noisy_image, noise_pattern


def mean_squared_error(reference: np.ndarray, test: np.ndarray) -> float:
    """Return the mean squared error between equally sized images."""
    reference = _as_grayscale_array(reference).astype(np.float64, copy=False)
    test = _as_grayscale_array(test).astype(np.float64, copy=False)
    if reference.shape != test.shape:
        raise ValueError("Images must have the same dimensions.")
    return float(np.mean((reference - test) ** 2))


def peak_signal_to_noise_ratio(
    reference: np.ndarray,
    test: np.ndarray,
    max_value: float = 255.0,
) -> float:
    """Return PSNR in decibels (infinity for a perfect reconstruction)."""
    error = mean_squared_error(reference, test)
    if error == 0:
        return float("inf")
    return float(10.0 * np.log10(max_value**2 / error))


def apply_notch_filter(
    noisy_image: np.ndarray,
    noise_fx: int = 45,
    noise_fy: int = 30,
    notch_radius: float = 5.0,
) -> dict[str, np.ndarray | tuple[int, int]]:
    """Remove the two known symmetric noise peaks in the shifted 2D spectrum."""
    image = _as_grayscale_array(noisy_image).astype(np.float64, copy=False)
    rows, cols = image.shape
    if abs(noise_fx) >= cols // 2 or abs(noise_fy) >= rows // 2:
        raise ValueError("Noise frequencies must be below the image Nyquist limits.")
    if notch_radius < 0:
        raise ValueError("Notch radius must be non-negative.")

    spectrum_shifted = np.fft.fftshift(np.fft.fft2(image))
    center_row, center_col = rows // 2, cols // 2
    peak1 = (center_row + noise_fy, center_col + noise_fx)
    peak2 = (center_row - noise_fy, center_col - noise_fx)

    y, x = np.ogrid[:rows, :cols]
    distance1 = np.sqrt((x - peak1[1]) ** 2 + (y - peak1[0]) ** 2)
    distance2 = np.sqrt((x - peak2[1]) ** 2 + (y - peak2[0]) ** 2)
    notch_mask = np.ones((rows, cols), dtype=np.float64)
    notch_mask[(distance1 <= notch_radius) | (distance2 <= notch_radius)] = 0.0

    filtered_spectrum = spectrum_shifted * notch_mask
    restored = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    restored_image = np.clip(np.real(restored), 0, 255)
    return {
        "noisy_spectrum": np.log1p(np.abs(spectrum_shifted)),
        "notch_mask": notch_mask,
        "filtered_spectrum": np.log1p(np.abs(filtered_spectrum)),
        "restored_image": restored_image,
        "peak1": peak1,
        "peak2": peak2,
    }


def process_image_noise_removal(
    gray_image: np.ndarray,
    amplitude: float = 30.0,
    noise_fx: int = 45,
    noise_fy: int = 30,
    notch_radius: float = 5.0,
) -> dict[str, object]:
    """Run Student 6 noise addition, notch restoration, and quality evaluation."""
    original = _as_grayscale_array(gray_image)
    noisy_image, noise_pattern = add_periodic_noise(
        original, amplitude, noise_fx, noise_fy
    )
    notch_results = apply_notch_filter(
        noisy_image, noise_fx, noise_fy, notch_radius
    )
    restored_image = notch_results["restored_image"]
    return {
        "original_image": original.copy(),
        "noise_pattern": noise_pattern,
        "noisy_image": noisy_image,
        **notch_results,
        "mse_noisy": mean_squared_error(original, noisy_image),
        "psnr_noisy": peak_signal_to_noise_ratio(original, noisy_image),
        "mse_restored": mean_squared_error(original, restored_image),
        "psnr_restored": peak_signal_to_noise_ratio(original, restored_image),
    }


def apply_low_pass_filter(
    image: np.ndarray,
    cutoff: float = 30.0,
) -> np.ndarray:
    """Apply the ideal circular low-pass filter used by Student 5."""
    gray = _as_grayscale_array(image).astype(np.float64, copy=False)
    rows, cols = gray.shape
    center_row, center_col = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = ((x - center_col) ** 2 + (y - center_row) ** 2 <= cutoff**2)
    filtered = np.fft.ifft2(
        np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(gray)) * mask)
    )
    return np.clip(np.real(filtered), 0, 255)


def compare_restoration_methods(
    original: np.ndarray,
    noisy_image: np.ndarray,
    notch_restored: np.ndarray,
    low_pass_cutoff: float = 30.0,
    noise_fx: int = 45,
    noise_fy: int = 30,
    notch_radius: float = 5.0,
) -> dict[str, dict[str, float | np.ndarray]]:
    """Compare noisy, Student 5 low-pass variants, and Student 6 notch results."""
    original = _as_grayscale_array(original)
    noisy_image = _as_grayscale_array(noisy_image)
    notch_restored = _as_grayscale_array(notch_restored)
    if original.shape != noisy_image.shape or original.shape != notch_restored.shape:
        raise ValueError("All images must have the same dimensions.")

    rows, cols = original.shape
    center_row, center_col = rows // 2, cols // 2
    noise_radius = float(np.hypot(noise_fx, noise_fy))
    best_cutoff = max(0, int(noise_radius - notch_radius - 1))
    y, x = np.ogrid[:rows, :cols]
    best_mask = (
        (x - center_col) ** 2 + (y - center_row) ** 2 <= best_cutoff**2
    )
    best_result = np.fft.ifft2(
        np.fft.ifftshift(
            np.fft.fftshift(np.fft.fft2(noisy_image)) * best_mask
        )
    )

    images = {
        "Noisy image": noisy_image,
        "Low-pass (Student 5)": apply_low_pass_filter(noisy_image, low_pass_cutoff),
        f"Low-pass (best cutoff = {best_cutoff})": np.clip(
            np.real(best_result), 0, 255
        ),
        "Notch filter (Student 6)": notch_restored,
    }
    return {
        name: {
            "image": image,
            "mse": mean_squared_error(original, image),
            "psnr": peak_signal_to_noise_ratio(original, image),
        }
        for name, image in images.items()
    }


def evaluate_notch_radii(
    original: np.ndarray,
    noisy_image: np.ndarray,
    noise_fx: int = 45,
    noise_fy: int = 30,
    radii: range | tuple[int, ...] = range(1, 16),
) -> dict[str, object]:
    """Measure restoration MSE and PSNR across a range of notch radii."""
    original = _as_grayscale_array(original)
    noisy_image = _as_grayscale_array(noisy_image)
    if original.shape != noisy_image.shape:
        raise ValueError("Images must have the same dimensions.")
    radii = tuple(radii)
    if not radii or any(radius < 0 for radius in radii):
        raise ValueError("Provide at least one non-negative notch radius.")

    rows, cols = original.shape
    center_row, center_col = rows // 2, cols // 2
    peak1 = (center_row + noise_fy, center_col + noise_fx)
    peak2 = (center_row - noise_fy, center_col - noise_fx)
    y, x = np.ogrid[:rows, :cols]
    distance1 = np.sqrt((x - peak1[1]) ** 2 + (y - peak1[0]) ** 2)
    distance2 = np.sqrt((x - peak2[1]) ** 2 + (y - peak2[0]) ** 2)
    noisy_spectrum = np.fft.fftshift(np.fft.fft2(noisy_image))

    measurements = []
    for radius in radii:
        mask = np.ones((rows, cols), dtype=np.float64)
        mask[(distance1 <= radius) | (distance2 <= radius)] = 0.0
        restored = np.fft.ifft2(np.fft.ifftshift(noisy_spectrum * mask))
        restored_image = np.clip(np.real(restored), 0, 255)
        measurements.append(
            {
                "radius": radius,
                "mse": mean_squared_error(original, restored_image),
                "psnr": peak_signal_to_noise_ratio(original, restored_image),
            }
        )

    best = max(measurements, key=lambda result: result["psnr"])
    return {"measurements": measurements, "best_radius": best["radius"]}
