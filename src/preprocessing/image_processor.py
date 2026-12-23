from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

_CROSS = ndi.generate_binary_structure(2, 1)


def _to_uint8_array(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == bool:
        return np.where(arr, 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size > 0 and arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = arr * 255.0
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return _to_uint8_array(arr)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return _to_uint8_array(arr[:, :, 0])
        u8 = _to_uint8_array(arr)
        if u8.shape[2] == 4:
            alpha = u8[:, :, 3:4].astype(np.float32) / 255.0
            rgb = u8[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
            u8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8[:, :, :3], cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")


def load_image(path_or_array: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(path_or_array, (str, Path)):
        path = Path(path_or_array)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                return np.asarray(bg.convert("RGB"), dtype=np.uint8)
            if img.mode in ("L", "1"):
                return np.asarray(img.convert("L"), dtype=np.uint8)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(path_or_array, Image.Image):
        img = path_or_array
        if img.mode in ("L", "1"):
            return np.asarray(img.convert("L"), dtype=np.uint8)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(path_or_array, np.ndarray):
        return path_or_array.copy()
    raise TypeError(f"Unsupported image input type: {type(path_or_array)!r}")


def _detect_inverted_polarity(gray: np.ndarray) -> bool:
    if gray.size == 0:
        return False
    med = float(np.median(gray))
    if med >= 128.0:
        return False

    h, w = gray.shape
    k = int(max(15, min(31, (min(h, w) // 5) | 1)))
    if k % 2 == 0:
        k += 1
    local_bg = cv2.medianBlur(gray, k).astype(np.float32)
    gray_f = gray.astype(np.float32)
    bright_spikes = int(np.sum((gray_f - local_bg) > 20.0))
    dark_dips = int(np.sum((local_bg - gray_f) > 20.0))

    p75 = float(np.percentile(gray, 75))
    if p75 < 110.0 and bright_spikes >= dark_dips:
        return True
    if bright_spikes > dark_dips * 1.25 and med < 115.0:
        return True
    return False


def _estimate_background_variation(gray: np.ndarray) -> tuple[float, float]:
    h, w = gray.shape
    k = int(max(15, min(35, (min(h, w) // 6) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(closed.astype(np.float32), (0, 0), sigmaX=max(5.0, k / 3.0))
    bg_std = float(np.std(bg))
    bg_range = float(np.percentile(bg, 95) - np.percentile(bg, 5))
    return bg_std, bg_range


def preprocess_expression_image(
    image: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config or {}
    original = np.asarray(image).copy()
    gray_raw = _to_grayscale_uint8(original)

    auto_invert = bool(cfg.get("auto_invert", True))
    inverted = _detect_inverted_polarity(gray_raw) if auto_invert else False
    gray = (255 - gray_raw) if inverted else gray_raw

    denoise_sigma = float(cfg.get("denoise_sigma", 0.5))
    if denoise_sigma > 0:
        denoised = cv2.GaussianBlur(gray, (3, 3), sigmaX=denoise_sigma)
    else:
        denoised = gray.copy()

    if denoised.size == 0 or float(np.std(denoised)) < 2.0:
        fg_mask = np.zeros(denoised.shape, dtype=bool)
        method_used = "empty_uniform"
    else:
        mode = str(cfg.get("threshold_method", "auto")).lower()
        bg_std, bg_range = _estimate_background_variation(denoised)
        high_illumination_var = (
            bg_std > float(cfg.get("bg_std_threshold", 15.0))
            or bg_range > float(cfg.get("bg_range_threshold", 30.0))
        )

        if mode == "otsu" or (mode == "auto" and not high_illumination_var):
            otsu_thr = float(threshold_otsu(denoised))
            med_offset = float(cfg.get("median_offset", 25.0))
            med_thr = float(np.median(denoised)) - med_offset
            thr = min(otsu_thr, med_thr) if med_thr > 0 else otsu_thr
            fg_mask = denoised < thr
            method_used = "otsu_median"
        else:
            h, w = denoised.shape
            default_block = int(max(21, min(61, (min(h, w) // 5) | 1)))
            block_size = int(cfg.get("adaptive_block_size", default_block))
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, block_size)
            c_val = int(cfg.get("adaptive_c", 14))
            bin_inv = cv2.adaptiveThreshold(
                denoised,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block_size,
                c_val,
            )
            fg_mask = bin_inv > 0
            min_speck = int(cfg.get("adaptive_min_speck", 4))
            if min_speck > 1 and fg_mask.any():
                lab, n_comp = ndi.label(fg_mask, structure=np.ones((3, 3), dtype=bool))
                if n_comp > 0:
                    areas = ndi.sum_labels(fg_mask, lab, np.arange(1, n_comp + 1))
                    keep = np.zeros(n_comp + 1, dtype=bool)
                    keep[1:] = areas >= min_speck
                    fg_mask = keep[lab]
            method_used = "adaptive_gaussian"

    if inverted:
        method_used = f"{method_used}_inverted"

    binary_uint8 = np.where(fg_mask, 0, 255).astype(np.uint8)
    skeleton = skeletonize(fg_mask).astype(bool) if fg_mask.any() else np.zeros_like(fg_mask, dtype=bool)

    return {
        "original": original,
        "grayscale": gray,
        "denoised": denoised,
        "fg_mask": fg_mask,
        "binary_uint8": binary_uint8,
        "skeleton": skeleton,
        "method_used": method_used,
    }


def _crop_to_fg_mask(fg_or_gray_crop: np.ndarray) -> np.ndarray:
    arr = np.asarray(fg_or_gray_crop)
    if arr.ndim == 3:
        arr = _to_grayscale_uint8(arr)
    if arr.dtype == bool:
        return arr
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
        return arr >= 0.5
    if arr.max() <= 1:
        return arr > 0

    u8 = _to_uint8_array(arr)
    if float(np.std(u8)) < 3.0:
        return u8 < 128
    if float(np.median(u8)) >= 128.0:
        thr = min(float(threshold_otsu(u8)), float(np.median(u8)) - 25.0)
        thr = max(1.0, thr)
        return u8 < thr
    return u8 < 128


def normalize_symbol_to_32x32(fg_or_gray_crop: np.ndarray) -> np.ndarray:
    mask = _crop_to_fg_mask(fg_or_gray_crop)
    if mask.ndim != 2 or not mask.any():
        return np.full((32, 32), 255, dtype=np.uint8)

    ys, xs = np.nonzero(mask)
    m = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = m.shape
    s = 32.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    s2 = 64.0 / max(h, w)
    size64 = (max(1, round(w * s2)), max(1, round(h * s2)))

    if max(h, w) >= 64:
        sk = skeletonize(m)
        b = np.asarray(Image.fromarray(sk.astype(np.uint8) * 255).resize(size64, Image.BOX)) > 0
    else:
        up = Image.fromarray(m.astype(np.uint8) * 255).resize(size64, Image.BILINEAR)
        b = skeletonize(np.asarray(up) >= 128)

    b = ndi.binary_dilation(b, structure=_CROSS)
    im = Image.fromarray(b.astype(np.uint8) * 255).resize((nw, nh), Image.BOX)
    a = (np.asarray(im, np.float32) / 255.0) >= 0.25
    if not a.any():
        a = np.asarray(im) > 0

    out = np.zeros((32, 32), dtype=bool)
    y0, x0 = (32 - nh) // 2, (32 - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = a
    return np.where(out, 0, 255).astype(np.uint8)


def ensure_symbol_32x32(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = _to_grayscale_uint8(arr)
    if arr.shape != (32, 32):
        return normalize_symbol_to_32x32(arr)
    if arr.dtype == bool:
        return np.where(arr, 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
        arr_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        if float(np.median(arr_u8)) < 128.0:
            arr_u8 = 255 - arr_u8
        return arr_u8
    if arr.max() <= 1:
        return np.where(arr > 0, 0, 255).astype(np.uint8)

    u8 = _to_uint8_array(arr)
    if float(np.median(u8)) < 128.0:
        u8 = 255 - u8
    return u8
