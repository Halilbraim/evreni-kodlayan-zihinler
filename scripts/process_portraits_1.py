"""
V3 Ultra-HD Polychrome Portrait Post-Processing Pipeline for scientists 01-10 (portraits-1):
  pythagoras, euclid, archimedes, khwarizmi, haytham,
  galileo, kepler, pascal, newton, euler

For each scientist <id>, produces 3 museum-grade WebGL maps in public/portraits/:
  1. <id>.png        - 1024x1280 RGBA lifelike colorized polychrome 3D bust portrait
                       (edge-preserving CLAHE + multi-scale unsharp micro-clarity,
                        multi-zone CIELAB polychrome colorization with fast Guided Filter
                        edge-snapping, directional gallery rim-light kiss, clean keyed alpha,
                        9px feathered silhouette, graceful arched bottom chest fade)
  2. <id>_depth.png  - 768x960 8-bit grayscale volumetric depth map (68% EDT convex volume
                       with cranial prominence + 32% softly blurred facial luminance, alpha-masked)
  3. <id>_normal.png - 768x960 RGB tangent-space normal map (OpenGL/Three.js convention:
                       R=+X right, G=+Y up, B=+Z out; neutral 128,128,255 outside bust)

Usage:
  python scripts/process_portraits_1.py --manifest manifest_1.json --output-dir public/portraits
  python scripts/process_portraits_1.py --input-dir <raw_dir> --output-dir public/portraits
  python scripts/process_portraits_1.py --single <id> <raw_image_path> --output-dir public/portraits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


SCIENTIST_IDS_1 = [
    "pythagoras",
    "euclid",
    "archimedes",
    "khwarizmi",
    "haytham",
    "galileo",
    "kepler",
    "pascal",
    "newton",
    "euler",
]

TARGET_COLOR_SIZE = (1024, 1280)  # (W, H)
TARGET_MAP_SIZE = (768, 960)      # (W, H)


def smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ellipse_mask(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    softness: float = 0.25,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Smooth elliptical mask in [0, 1] using normalized canvas coordinates (0..1)."""
    dx = xx - cx
    dy = yy - cy
    if angle_deg != 0.0:
        rad = np.deg2rad(angle_deg)
        ca, sa = np.cos(rad), np.sin(rad)
        dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca
    r = np.sqrt((dx / max(rx, 1e-4)) ** 2 + (dy / max(ry, 1e-4)) ** 2)
    return 1.0 - smoothstep(1.0 - softness, 1.0 + softness, r)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 18, eps: float = 0.004) -> np.ndarray:
    """Fast edge-preserving Guided Filter (He, Sun, Tang) so anatomical masks snap cleanly to sculptural edges."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_I = cv2.boxFilter(I * I, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0)


def estimate_corner_bg(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate background color and noise floor from 4 corner patches."""
    h, w, _ = rgb.shape
    p = max(8, min(h, w) // 32)
    corners = np.concatenate([
        rgb[:p, :p].reshape(-1, 3),
        rgb[:p, -p:].reshape(-1, 3),
        rgb[-p:, :p].reshape(-1, 3),
        rgb[-p:, -p:].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(corners, axis=0)
    dists = np.linalg.norm(corners - bg_color, axis=1)
    noise = float(np.percentile(dists, 95))
    return bg_color, noise


def compute_foreground_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Flood-fill background removal starting from outer borders (top, left, right, corners),
    preserving deep chiaroscuro obsidian/bronze shadows, hair, beards, and robes via:
      - Lightly pre-filtered max-channel metric (suppresses JPEG corner noise while preserving
        dark shadow folds down to RGB ~7)
      - Border-seeded connected-component flood-fill
      - Disk closing + interior hole fill + single largest component selection
    Returns (fg_bool_mask, bg_metric_float).
    """
    h, w, _ = rgb.shape
    rgb_sm = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=0.9) for c in range(3)], axis=-1)
    bg_color, corner_noise = estimate_corner_bg(rgb_sm)

    diff = rgb_sm - bg_color[None, None, :]
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))
    max_ch = np.max(rgb_sm, axis=2)

    p = max(12, min(h, w) // 28)
    corner_max_ch = np.concatenate([
        max_ch[:p, :p].ravel(),
        max_ch[:p, -p:].ravel(),
        max_ch[-p:, :p].ravel(),
        max_ch[-p:, -p:].ravel(),
    ])
    corner_p99 = float(np.percentile(corner_max_ch, 99))

    is_dark_bg = float(np.max(bg_color)) < 20.0
    if is_dark_bg:
        bg_metric = max_ch
        base_thresh = max(5.8, min(11.5, corner_p99 * 1.55 + 3.4))
    else:
        bg_metric = color_dist
        base_thresh = max(18.0, min(42.0, corner_noise * 2.0 + 12.0))

    border_seeds = np.zeros((h, w), dtype=bool)
    border_seeds[0, :] = True
    border_seeds[:, 0] = True
    border_seeds[:, -1] = True
    corner_w = max(8, w // 10)
    border_seeds[-1, :corner_w] = True
    border_seeds[-1, -corner_w:] = True

    yy, xx = np.ogrid[-5:6, -5:6]
    disk5 = (xx * xx + yy * yy) <= 25

    def extract_fg(thresh: float) -> np.ndarray:
        bg_cand = bg_metric < thresh
        labeled, num = ndimage.label(bg_cand)
        if num == 0:
            return np.ones((h, w), dtype=bool)
        seed_labels = np.unique(labeled[border_seeds & bg_cand])
        seed_labels = seed_labels[seed_labels > 0]
        if len(seed_labels) == 0:
            return np.ones((h, w), dtype=bool)
        ext_bg = np.isin(labeled, seed_labels)
        fg = ~ext_bg
        fg = ndimage.binary_closing(fg, structure=disk5)
        fg = ndimage.binary_fill_holes(fg)
        fg_lbl, fg_num = ndimage.label(fg)
        if fg_num > 1:
            sizes = ndimage.sum(fg, fg_lbl, range(1, fg_num + 1))
            largest_id = int(np.argmax(sizes)) + 1
            fg = fg_lbl == largest_id
        return fg

    fg = extract_fg(base_thresh)
    fg_ratio = float(fg.mean())

    if fg_ratio > 0.90:
        for mult in (1.4, 1.9, 2.5):
            cand = extract_fg(base_thresh * mult)
            if 0.15 <= float(cand.mean()) <= 0.85:
                fg = cand
                break
    elif fg_ratio < 0.12:
        for mult in (0.7, 0.5, 0.35):
            cand = extract_fg(base_thresh * mult)
            if 0.15 <= float(cand.mean()) <= 0.85:
                fg = cand
                break

    struct_sm = ndimage.generate_binary_structure(2, 1)
    fg = ndimage.binary_opening(fg, structure=struct_sm, iterations=1)
    fg = ndimage.binary_fill_holes(fg)

    return fg, bg_metric


def frame_and_composite_bust(
    raw_rgb: np.ndarray,
    fg_mask: np.ndarray,
    target_w: int = 1024,
    target_h: int = 1280,
    feather_px: float = 9.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Centers and scales the bust cleanly into target_w x target_h with museum margins,
    feathers the outer silhouette smoothly, decontaminates dark edge halos,
    and applies a graceful arched fade-out along the bottom ~12.5% chest edge.

    Returns (rgba_uint8, rgb_float_0_255, alpha_float_0_1, dist_in_float).
    """
    h, w, _ = raw_rgb.shape
    ys, xs = np.where(fg_mask)
    if len(ys) == 0:
        raise ValueError("Empty foreground mask detected!")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw = x1 - x0
    bh = y1 - y0

    pad = max(16, int(max(bw, bh) * 0.04))
    cy0 = max(0, y0 - pad)
    cy1 = min(h, y1 + pad)
    cx0 = max(0, x0 - pad)
    cx1 = min(w, x1 + pad)

    crop_rgb = raw_rgb[cy0:cy1, cx0:cx1]
    crop_fg = fg_mask[cy0:cy1, cx0:cx1]

    cys, cxs = np.where(crop_fg)
    by0, by1 = int(cys.min()), int(cys.max()) + 1
    bx0, bx1 = int(cxs.min()), int(cxs.max()) + 1
    bust_w = bx1 - bx0
    bust_h = by1 - by0

    max_w = target_w * 0.84
    max_h = target_h * 0.89
    scale = min(max_w / max(bust_w, 1), max_h / max(bust_h, 1))

    new_cw = max(1, int(round(crop_rgb.shape[1] * scale)))
    new_ch = max(1, int(round(crop_rgb.shape[0] * scale)))

    rgb_pil = Image.fromarray(np.clip(crop_rgb, 0, 255).astype(np.uint8), mode="RGB")
    rgb_res = np.asarray(rgb_pil.resize((new_cw, new_ch), Image.Resampling.LANCZOS), dtype=np.float32)

    fg_pil = Image.fromarray((crop_fg.astype(np.uint8) * 255), mode="L")
    fg_res = np.asarray(fg_pil.resize((new_cw, new_ch), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    bust_cx_scaled = ((bx0 + bx1) * 0.5) * scale
    bust_top_scaled = by0 * scale
    bust_bot_scaled = by1 * scale
    bust_h_scaled = bust_bot_scaled - bust_top_scaled

    paste_x = int(round(target_w * 0.5 - bust_cx_scaled))
    desired_top = max(target_h * 0.06, (target_h * 0.96 - bust_h_scaled) * 0.55)
    paste_y = int(round(desired_top - bust_top_scaled))

    canvas_rgb = np.zeros((target_h, target_w, 3), dtype=np.float32)
    canvas_fg = np.zeros((target_h, target_w), dtype=np.float32)

    src_x0 = max(0, -paste_x)
    src_y0 = max(0, -paste_y)
    dst_x0 = max(0, paste_x)
    dst_y0 = max(0, paste_y)
    copy_w = min(new_cw - src_x0, target_w - dst_x0)
    copy_h = min(new_ch - src_y0, target_h - dst_y0)

    if copy_w > 0 and copy_h > 0:
        canvas_rgb[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = rgb_res[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
        canvas_fg[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = fg_res[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]

    fg_bin = canvas_fg >= 0.5
    dist_in = ndimage.distance_transform_edt(fg_bin).astype(np.float32)
    dist_out = ndimage.distance_transform_edt(~fg_bin).astype(np.float32)
    signed_dist = dist_in - dist_out

    alpha = smoothstep(0.8, 0.8 + feather_px, signed_dist)

    # Color decontamination near silhouette edges so there is zero dark fringe
    core_mask = dist_in >= (feather_px * 0.65)
    if np.any(core_mask):
        _, nearest_idx = ndimage.distance_transform_edt(~core_mask, return_indices=True)
        decontam_rgb = canvas_rgb[nearest_idx[0], nearest_idx[1]]
        rim_blend = np.clip((1.0 - smoothstep(1.5, feather_px + 2.5, dist_in)), 0.0, 1.0)
        lum_orig = 0.2126 * canvas_rgb[..., 0] + 0.7152 * canvas_rgb[..., 1] + 0.0722 * canvas_rgb[..., 2]
        lum_decon = 0.2126 * decontam_rgb[..., 0] + 0.7152 * decontam_rgb[..., 1] + 0.0722 * decontam_rgb[..., 2]
        should_lift = np.clip((lum_decon - lum_orig) / 38.0, 0.0, 1.0) * rim_blend
        canvas_rgb = canvas_rgb * (1.0 - should_lift[..., None]) + decontam_rgb * should_lift[..., None]

    # Graceful bottom ~12.5% arched chest fade-out
    fg_ys = np.where(alpha > 0.05)[0]
    y_bot = float(fg_ys.max()) if len(fg_ys) else float(target_h - 1)
    y_top = float(fg_ys.min()) if len(fg_ys) else 0.0
    bust_span = max(y_bot - y_top, target_h * 0.5)

    yy, xx = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
    x_centered = (xx - target_w * 0.5) / (target_w * 0.5)
    arch_offset = (x_centered * x_centered) * (bust_span * 0.042)
    fade_end = min(y_bot + 1.0, float(target_h - 4)) - arch_offset
    fade_start = fade_end - (bust_span * 0.125)

    bottom_fade = 1.0 - smoothstep(0.0, 1.0, (yy - fade_start) / np.maximum(fade_end - fade_start, 1.0))
    alpha = np.clip(alpha * bottom_fade, 0.0, 1.0)

    alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    rgb_u8 = np.clip(np.round(canvas_rgb), 0, 255).astype(np.uint8)
    rgb_u8[alpha_u8 == 0] = 0

    rgba_u8 = np.dstack([rgb_u8, alpha_u8])
    return rgba_u8, canvas_rgb, alpha, dist_in


# ---------------------------------------------------------------------------
# V3 ULTRA-HD MICRO-CLARITY & BESPOKE MULTI-ZONE CIELAB POLYCHROME COLORIZER
# ---------------------------------------------------------------------------

# CIELAB material target palette: (a_target, b_target, L_gain, L_gamma, chroma_strength)
# Note: standard CIELAB ranges: L in [0, 100], a in [-128, +127] (+red/-green), b in [-128, +127] (+yellow/-blue)
MATERIALS = {
    # Lifelike skin tones (warm museum oil-portrait realism, never waxy/gray or neon)
    "skin_med":       (12.2, 20.0, 0.96, 1.00, 0.92),  # Warm Mediterranean olive-gold (Greeks, Galileo)
    "skin_me":        (12.6, 22.2, 0.94, 1.02, 0.93),  # Warm Middle Eastern olive-amber (Khwarizmi, Haytham)
    "skin_euro":      (11.4, 15.2, 0.96, 1.00, 0.92),  # Natural European ivory-peach (Pascal, Newton, Euler)
    "skin_kepler":    (11.6, 16.0, 1.09, 0.64, 0.94),  # Lifted warm European ivory-peach for bronze-carved Kepler

    # Hair, beards & headwear
    "hair_silver":    ( 1.2,  5.5, 1.02, 0.98, 0.85),  # Luminous warm silver-white / ash
    "hair_ash_salt":  ( 2.6,  8.2, 0.88, 1.03, 0.88),  # Dignified salted silver-ash / walnut beard (Khwarizmi, Haytham)
    "hair_auburn":    (12.2, 19.0, 1.04, 0.96, 0.90),  # Rich warm auburn-chestnut (Kepler)
    "hair_chestnut":  ( 9.5, 16.5, 1.00, 0.98, 0.90),  # Deep warm chestnut-brown (Pascal, Newton)
    "headband_gold":  ( 6.5, 27.5, 1.04, 0.96, 0.92),  # Antique gold Greek philosopher fillet (Pythagoras)
    "cap_burgundy":   (22.5, 10.5, 0.56, 1.14, 0.95),  # Deep royal wine-burgundy velvet house cap (Euler)
    "turban_teal":    (-11.0, 8.5, 1.10, 0.92, 0.90),  # Woven Persian turquoise-teal & ivory-gold turban (Khwarizmi)
    "turban_saph":    (-6.0, -3.5, 1.10, 0.92, 0.88),  # Woven Arab sapphire-teal & warm ivory-gold turban (Haytham)

    # Crisp period collars & cravats
    "linen_ivory":    ( 1.5,  6.5, 1.03, 0.97, 0.85),  # Starched warm ivory-cream linen collar/cravat
    "ruff_kepler":    ( 2.5,  8.5, 1.14, 0.78, 0.86),  # Lifted warm parchment-ivory Renaissance ruff for Kepler

    # Rich period museum garments
    "drape_terra":    (20.5, 15.5, 1.08, 0.94, 0.94),  # Antique Greek terracotta-crimson himation (Pythagoras)
    "drape_ochre":    (14.5, 23.0, 1.08, 0.94, 0.93),  # Antique Alexandrian saffron-terracotta tunic (Euclid)
    "drape_bronze":   (15.0, 18.5, 1.06, 0.95, 0.92),  # Antique terracotta-bronze mantle (Archimedes)
    "robe_emerald":   (-17.5, -4.5, 1.12, 0.92, 0.94), # Royal Persian emerald-teal silk robe (Khwarizmi)
    "robe_sapphire":  (-8.0, -17.5, 1.12, 0.92, 0.94), # Royal Arab sapphire-indigo cloak (Haytham)
    "velvet_crimson": (22.5,  9.5, 1.12, 0.92, 0.94),  # Venetian deep crimson-burgundy velvet (Galileo)
    "velvet_crim_ch": (17.5,  8.0, 1.06, 0.95, 0.92),  # Deep Venetian crimson-charcoal velvet (Kepler)
    "velvet_navy":    (-2.0, -19.5, 1.12, 0.92, 0.94), # Deep midnight-sapphire French velvet (Pascal)
    "coat_georgian":  (-13.5, -4.0, 1.12, 0.92, 0.94), # Dark Georgian emerald-slate velvet coat (Newton)
    "coat_prussian":  (-6.5, -20.0, 1.12, 0.92, 0.94), # 18th-century Prussian-blue scholar coat (Euler)

    # Museum stone plinths
    "plinth_marble":  ( 2.5,  8.5, 0.96, 1.00, 0.85),  # Warm veined travertine marble pedestal
    "plinth_obsidian":( 3.0,  6.5, 0.96, 1.02, 0.82),  # Dark patinated bronze-obsidian plinth
}

# Gallery directional rim-light tint (RGB in 0..1) and rim side (+1 right, -1 left, 0 both)
RIM_ACCENTS = {
    "pythagoras": ((1.00, 0.82, 0.42),  0.65),
    "euclid":     ((1.00, 0.92, 0.68), -0.60),
    "archimedes": ((0.98, 0.72, 0.36),  0.55),
    "khwarizmi":  ((0.35, 0.92, 0.86), -0.55),
    "haytham":    ((0.96, 0.76, 0.40),  0.55),
    "galileo":    ((0.98, 0.78, 0.38),  0.60),
    "kepler":     ((0.96, 0.62, 0.34),  0.60),
    "pascal":     ((0.68, 0.84, 1.00),  0.55),
    "newton":     ((0.76, 0.92, 1.00), -0.55),
    "euler":      ((0.42, 0.92, 0.72),  0.55),
}


def build_anatomical_zones(
    sid: str,
    L_01: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Construct smooth, edge-snapped (Guided Filter) multi-zone material weight maps
    for each of the 10 scientists using verified normalized canvas coordinates
    from the 1024x1280 bust layout + raw luminance material separation.

    Returns:
      zones: dict[material_key -> weight_map] (weights normalized to sum to 1.0)
      details: dict of facial micro-feature masks ('blush', 'lips', 'eyes', 'gold_trim')
    """
    # Luminance soft discriminators (raw marble vs bronze)
    is_bright = smoothstep(0.36, 0.52, L_01)
    is_dark = 1.0 - is_bright
    is_very_bright = smoothstep(0.46, 0.62, L_01)

    zones: dict[str, np.ndarray] = {}
    blush = np.zeros_like(L_01)
    lips = np.zeros_like(L_01)
    eyes = np.zeros_like(L_01)
    gold_trim = np.zeros_like(L_01)

    if sid == "pythagoras":
        face = ellipse_mask(xx, yy, 0.54, 0.27, 0.19, 0.14, 0.25)
        neck = ellipse_mask(xx, yy, 0.49, 0.56, 0.17, 0.14, 0.28) * smoothstep(0.38, 0.52, L_01)
        headband = (
            ellipse_mask(xx, yy, 0.50, 0.165, 0.22, 0.032, 0.35, angle_deg=-5.0)
            * is_bright
        )
        hair_top = (
            (1.0 - smoothstep(0.14, 0.23, yy + 0.08 * (xx - 0.50)))
            + ellipse_mask(xx, yy, 0.34, 0.24, 0.08, 0.11, 0.35)
        )
        hair = np.clip(hair_top * (1.0 - headband), 0.0, 1.0) * (1.0 - smoothstep(0.34, 0.42, yy))
        beard = ellipse_mask(xx, yy, 0.55, 0.435, 0.165, 0.115, 0.28) * (1.0 - ellipse_mask(xx, yy, 0.56, 0.35, 0.08, 0.04, 0.4))
        skin = np.clip((face + neck) * (1.0 - 0.88 * hair) * (1.0 - 0.85 * headband) * (1.0 - 0.88 * beard), 0.0, 1.0)
        drape = smoothstep(0.44, 0.56, yy) * (1.0 - 0.92 * neck) * (1.0 - 0.85 * beard)

        zones["skin_med"] = guided_filter(L_01, skin, 16, 0.003)
        zones["hair_silver"] = guided_filter(L_01, np.clip(hair + beard, 0.0, 1.0), 14, 0.004)
        zones["headband_gold"] = guided_filter(L_01, headband, 10, 0.003)
        zones["drape_terra"] = guided_filter(L_01, drape, 18, 0.003)

        blush = ellipse_mask(xx, yy, 0.45, 0.33, 0.06, 0.045, 0.55) + ellipse_mask(xx, yy, 0.63, 0.32, 0.055, 0.045, 0.55) + 0.6 * ellipse_mask(xx, yy, 0.56, 0.33, 0.04, 0.035, 0.55)
        lips = ellipse_mask(xx, yy, 0.56, 0.39, 0.045, 0.016, 0.45)
        eyes = ellipse_mask(xx, yy, 0.495, 0.275, 0.030, 0.016, 0.45) + ellipse_mask(xx, yy, 0.615, 0.270, 0.028, 0.016, 0.45)
        gold_trim = drape * smoothstep(0.32, 0.55, L_01)

    elif sid == "euclid":
        face = ellipse_mask(xx, yy, 0.43, 0.275, 0.19, 0.14, 0.25)
        neck = ellipse_mask(xx, yy, 0.49, 0.55, 0.19, 0.14, 0.28) * smoothstep(0.36, 0.50, L_01)
        hair = np.clip(
            (1.0 - smoothstep(0.14, 0.21, yy)) + ellipse_mask(xx, yy, 0.62, 0.24, 0.09, 0.11, 0.35),
            0.0, 1.0,
        ) * (1.0 - smoothstep(0.35, 0.43, yy))
        beard = ellipse_mask(xx, yy, 0.43, 0.455, 0.185, 0.125, 0.28) * (1.0 - ellipse_mask(xx, yy, 0.41, 0.35, 0.07, 0.04, 0.4))
        skin = np.clip((face + neck) * (1.0 - 0.88 * hair) * (1.0 - 0.88 * beard), 0.0, 1.0)
        drape = smoothstep(0.45, 0.58, yy) * (1.0 - 0.92 * neck) * (1.0 - 0.85 * beard)

        zones["skin_med"] = guided_filter(L_01, skin, 16, 0.003)
        zones["hair_silver"] = guided_filter(L_01, np.clip(hair + beard, 0.0, 1.0), 14, 0.004)
        zones["drape_ochre"] = guided_filter(L_01, drape, 18, 0.003)

        blush = ellipse_mask(xx, yy, 0.34, 0.34, 0.055, 0.045, 0.55) + ellipse_mask(xx, yy, 0.52, 0.34, 0.06, 0.045, 0.55) + 0.6 * ellipse_mask(xx, yy, 0.41, 0.34, 0.04, 0.035, 0.55)
        lips = ellipse_mask(xx, yy, 0.415, 0.40, 0.045, 0.016, 0.45)
        eyes = ellipse_mask(xx, yy, 0.365, 0.278, 0.028, 0.015, 0.45) + ellipse_mask(xx, yy, 0.490, 0.280, 0.030, 0.015, 0.45)
        gold_trim = drape * smoothstep(0.32, 0.54, L_01)

    elif sid == "archimedes":
        plinth = smoothstep(0.75, 0.80, yy)
        face = ellipse_mask(xx, yy, 0.47, 0.265, 0.175, 0.125, 0.25)
        chest = ellipse_mask(xx, yy, 0.47, 0.62, 0.27, 0.17, 0.25) * smoothstep(0.38, 0.52, L_01) * (1.0 - plinth)
        hair = np.clip(
            (1.0 - smoothstep(0.14, 0.20, yy))
            + ellipse_mask(xx, yy, 0.31, 0.23, 0.07, 0.10, 0.35)
            + ellipse_mask(xx, yy, 0.64, 0.23, 0.08, 0.11, 0.35),
            0.0, 1.0,
        ) * (1.0 - smoothstep(0.36, 0.44, yy))
        beard = ellipse_mask(xx, yy, 0.47, 0.44, 0.165, 0.12, 0.28) * (1.0 - ellipse_mask(xx, yy, 0.45, 0.34, 0.07, 0.035, 0.4))
        skin = np.clip((face + chest) * (1.0 - 0.88 * hair) * (1.0 - 0.88 * beard) * (1.0 - plinth), 0.0, 1.0)
        drape = smoothstep(0.45, 0.54, yy) * (1.0 - plinth) * (1.0 - smoothstep(0.38, 0.52, L_01))

        zones["skin_med"] = guided_filter(L_01, skin, 16, 0.003)
        zones["hair_silver"] = guided_filter(L_01, np.clip(hair + beard, 0.0, 1.0), 14, 0.004)
        zones["drape_bronze"] = guided_filter(L_01, drape, 16, 0.003)
        zones["plinth_marble"] = guided_filter(L_01, plinth, 14, 0.003)

        blush = ellipse_mask(xx, yy, 0.39, 0.33, 0.055, 0.04, 0.55) + ellipse_mask(xx, yy, 0.54, 0.33, 0.055, 0.04, 0.55) + 0.6 * ellipse_mask(xx, yy, 0.45, 0.33, 0.038, 0.032, 0.55)
        lips = ellipse_mask(xx, yy, 0.455, 0.385, 0.042, 0.015, 0.45)
        eyes = ellipse_mask(xx, yy, 0.405, 0.270, 0.026, 0.014, 0.45) + ellipse_mask(xx, yy, 0.518, 0.270, 0.026, 0.014, 0.45)
        gold_trim = drape * smoothstep(0.28, 0.50, L_01)

    elif sid == "khwarizmi":
        plinth = smoothstep(0.81, 0.85, yy)
        # Turban is dark textured wrap on upper head + trailing fold behind right ear
        turban = (
            (1.0 - smoothstep(0.35, 0.44, yy)) * is_dark
            + ellipse_mask(xx, yy, 0.62, 0.44, 0.07, 0.09, 0.35) * is_dark
        )
        turban = np.clip(turban, 0.0, 1.0)
        # Face & beard are bright marble center
        face = ellipse_mask(xx, yy, 0.465, 0.32, 0.18, 0.128, 0.22) * smoothstep(0.30, 0.46, L_01)
        beard = ellipse_mask(xx, yy, 0.46, 0.47, 0.155, 0.11, 0.24) * smoothstep(0.24, 0.40, L_01) * (1.0 - ellipse_mask(xx, yy, 0.45, 0.36, 0.07, 0.035, 0.4))
        skin = np.clip(face * (1.0 - 0.88 * beard) * (1.0 - 0.90 * turban), 0.0, 1.0)
        robe = smoothstep(0.49, 0.57, yy) * (1.0 - plinth) * (1.0 - 0.94 * beard) * (1.0 - 0.92 * skin)

        zones["skin_me"] = guided_filter(L_01, skin, 15, 0.002)
        zones["hair_ash_salt"] = guided_filter(L_01, beard, 13, 0.0025)
        zones["turban_teal"] = guided_filter(L_01, turban, 15, 0.002)
        zones["robe_emerald"] = guided_filter(L_01, robe, 16, 0.002)
        zones["plinth_obsidian"] = guided_filter(L_01, plinth, 14, 0.003)

        blush = ellipse_mask(xx, yy, 0.39, 0.36, 0.05, 0.038, 0.55) + ellipse_mask(xx, yy, 0.53, 0.36, 0.05, 0.038, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.45, 0.355, 0.035, 0.03, 0.55)
        lips = ellipse_mask(xx, yy, 0.455, 0.415, 0.04, 0.014, 0.45)
        eyes = ellipse_mask(xx, yy, 0.405, 0.302, 0.025, 0.013, 0.45) + ellipse_mask(xx, yy, 0.508, 0.302, 0.025, 0.013, 0.45)
        gold_trim = (robe * 0.9 + turban * 1.0) * smoothstep(0.28, 0.48, L_01)

    elif sid == "haytham":
        turban = (
            (1.0 - smoothstep(0.35, 0.44, yy)) * is_dark
            + ellipse_mask(xx, yy, 0.65, 0.48, 0.075, 0.11, 0.32) * is_dark
        )
        turban = np.clip(turban, 0.0, 1.0)
        face = ellipse_mask(xx, yy, 0.465, 0.335, 0.195, 0.14, 0.22) * smoothstep(0.28, 0.44, L_01)
        neck_shadow = ellipse_mask(xx, yy, 0.47, 0.545, 0.115, 0.06, 0.32) * smoothstep(0.22, 0.40, L_01)
        beard = ellipse_mask(xx, yy, 0.455, 0.49, 0.165, 0.115, 0.24) * smoothstep(0.22, 0.38, L_01) * (1.0 - ellipse_mask(xx, yy, 0.43, 0.38, 0.07, 0.035, 0.4))
        skin = np.clip((face + neck_shadow) * (1.0 - 0.88 * beard) * (1.0 - 0.90 * turban), 0.0, 1.0)
        robe = smoothstep(0.54, 0.62, yy) * (1.0 - 0.95 * beard) * (1.0 - 0.94 * skin)

        zones["skin_me"] = guided_filter(L_01, skin, 15, 0.002)
        zones["hair_ash_salt"] = guided_filter(L_01, beard, 13, 0.0025)
        zones["turban_saph"] = guided_filter(L_01, turban, 15, 0.002)
        zones["robe_sapphire"] = guided_filter(L_01, robe, 16, 0.002)

        blush = ellipse_mask(xx, yy, 0.37, 0.37, 0.055, 0.04, 0.55) + ellipse_mask(xx, yy, 0.53, 0.37, 0.055, 0.04, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.43, 0.37, 0.036, 0.03, 0.55)
        lips = ellipse_mask(xx, yy, 0.435, 0.43, 0.042, 0.015, 0.45)
        eyes = ellipse_mask(xx, yy, 0.382, 0.312, 0.026, 0.014, 0.45) + ellipse_mask(xx, yy, 0.498, 0.312, 0.026, 0.014, 0.45)
        gold_trim = (robe * 0.9 + turban * 1.0) * smoothstep(0.28, 0.48, L_01)

    elif sid == "galileo":
        plinth = smoothstep(0.83, 0.87, yy)
        face = ellipse_mask(xx, yy, 0.53, 0.25, 0.165, 0.125, 0.24) * is_bright
        hair = np.clip(
            (1.0 - smoothstep(0.11, 0.16, yy)) + ellipse_mask(xx, yy, 0.38, 0.22, 0.065, 0.095, 0.35),
            0.0, 1.0,
        ) * (1.0 - smoothstep(0.28, 0.34, yy))
        beard = ellipse_mask(xx, yy, 0.54, 0.375, 0.145, 0.085, 0.26) * is_bright
        ruff = ellipse_mask(xx, yy, 0.50, 0.45, 0.225, 0.085, 0.22) * smoothstep(0.38, 0.52, L_01) * (1.0 - 0.85 * beard)
        skin = np.clip(face * (1.0 - 0.88 * hair) * (1.0 - 0.88 * beard) * (1.0 - 0.90 * ruff), 0.0, 1.0)
        robe = smoothstep(0.44, 0.52, yy) * (1.0 - plinth) * (1.0 - 0.92 * ruff) * (1.0 - 0.90 * beard)

        zones["skin_med"] = guided_filter(L_01, skin, 16, 0.0025)
        zones["hair_silver"] = guided_filter(L_01, np.clip(hair + beard, 0.0, 1.0), 14, 0.003)
        zones["linen_ivory"] = guided_filter(L_01, ruff, 14, 0.0025)
        zones["velvet_crimson"] = guided_filter(L_01, robe, 18, 0.0025)
        zones["plinth_obsidian"] = guided_filter(L_01, plinth, 14, 0.003)

        blush = ellipse_mask(xx, yy, 0.46, 0.295, 0.05, 0.036, 0.55) + ellipse_mask(xx, yy, 0.61, 0.295, 0.05, 0.036, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.55, 0.29, 0.034, 0.028, 0.55)
        lips = ellipse_mask(xx, yy, 0.55, 0.342, 0.038, 0.014, 0.45)
        eyes = ellipse_mask(xx, yy, 0.482, 0.242, 0.025, 0.013, 0.45) + ellipse_mask(xx, yy, 0.588, 0.242, 0.025, 0.013, 0.45)
        gold_trim = robe * smoothstep(0.32, 0.52, L_01)

    elif sid == "kepler":
        # Raw Kepler is full patinated bronze -> spatial anatomical masks + guided filter edge-snapping
        hair = np.clip(
            (1.0 - smoothstep(0.125, 0.185, yy))
            + ellipse_mask(xx, yy, 0.635, 0.24, 0.09, 0.12, 0.30)
            + ellipse_mask(xx, yy, 0.285, 0.23, 0.05, 0.08, 0.35),
            0.0, 1.0,
        ) * (1.0 - smoothstep(0.36, 0.42, yy))
        beard = np.clip(
            ellipse_mask(xx, yy, 0.42, 0.445, 0.115, 0.09, 0.28)
            + ellipse_mask(xx, yy, 0.415, 0.382, 0.12, 0.032, 0.35),
            0.0, 1.0,
        )
        face = ellipse_mask(xx, yy, 0.44, 0.29, 0.175, 0.145, 0.22) * (1.0 - 0.88 * hair) * (1.0 - 0.88 * beard)
        # Wide pleated Renaissance ruff below jawline
        ruff = (
            ellipse_mask(xx, yy, 0.48, 0.515, 0.275, 0.125, 0.22, angle_deg=-4.0)
            * smoothstep(0.39, 0.44, yy)
            * (1.0 - 0.90 * face)
            * (1.0 - 0.92 * beard)
        )
        robe = smoothstep(0.55, 0.63, yy) * (1.0 - 0.90 * ruff) * (1.0 - 0.85 * beard)

        zones["skin_kepler"] = guided_filter(L_01, face, 14, 0.0025)
        zones["hair_auburn"] = guided_filter(L_01, np.clip(hair + beard, 0.0, 1.0), 12, 0.003)
        zones["ruff_kepler"] = guided_filter(L_01, ruff, 14, 0.0025)
        zones["velvet_crim_ch"] = guided_filter(L_01, robe, 16, 0.0025)

        blush = ellipse_mask(xx, yy, 0.35, 0.325, 0.055, 0.038, 0.55) + ellipse_mask(xx, yy, 0.52, 0.325, 0.055, 0.038, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.41, 0.325, 0.035, 0.03, 0.55)
        lips = ellipse_mask(xx, yy, 0.415, 0.395, 0.04, 0.014, 0.45)
        eyes = ellipse_mask(xx, yy, 0.362, 0.278, 0.026, 0.014, 0.45) + ellipse_mask(xx, yy, 0.492, 0.278, 0.028, 0.014, 0.45)
        gold_trim = robe * smoothstep(0.32, 0.52, L_01)

    elif sid == "pascal":
        face = ellipse_mask(xx, yy, 0.52, 0.295, 0.16, 0.155, 0.22) * is_bright
        collar = ellipse_mask(xx, yy, 0.51, 0.515, 0.205, 0.105, 0.22) * is_very_bright
        hair = (
            ellipse_mask(xx, yy, 0.50, 0.30, 0.28, 0.22, 0.25)
            * (1.0 - smoothstep(0.47, 0.54, yy))
            * is_dark
            * (1.0 - 0.90 * face)
            * (1.0 - 0.90 * collar)
        )
        robe = smoothstep(0.47, 0.56, yy) * (1.0 - 0.94 * collar) * (1.0 - 0.85 * hair)

        zones["skin_euro"] = guided_filter(L_01, face, 16, 0.0025)
        zones["hair_chestnut"] = guided_filter(L_01, hair, 14, 0.0025)
        zones["linen_ivory"] = guided_filter(L_01, collar, 14, 0.002)
        zones["velvet_navy"] = guided_filter(L_01, robe, 18, 0.0025)

        blush = ellipse_mask(xx, yy, 0.46, 0.335, 0.05, 0.04, 0.55) + ellipse_mask(xx, yy, 0.60, 0.335, 0.045, 0.04, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.55, 0.335, 0.035, 0.03, 0.55)
        lips = ellipse_mask(xx, yy, 0.55, 0.39, 0.042, 0.015, 0.45)
        eyes = ellipse_mask(xx, yy, 0.478, 0.282, 0.026, 0.014, 0.45) + ellipse_mask(xx, yy, 0.592, 0.280, 0.025, 0.014, 0.45)

    elif sid == "newton":
        face = ellipse_mask(xx, yy, 0.465, 0.285, 0.155, 0.15, 0.22) * is_bright
        cravat = ellipse_mask(xx, yy, 0.465, 0.60, 0.14, 0.175, 0.22) * smoothstep(0.38, 0.52, L_01) * smoothstep(0.40, 0.46, yy)
        hair = (
            ellipse_mask(xx, yy, 0.49, 0.33, 0.31, 0.26, 0.24)
            * (1.0 - smoothstep(0.51, 0.60, yy))
            * (1.0 - 0.92 * face)
            * (1.0 - 0.92 * cravat)
        )
        coat = smoothstep(0.50, 0.60, yy) * (1.0 - 0.94 * cravat) * (1.0 - 0.85 * hair)

        zones["skin_euro"] = guided_filter(L_01, face, 16, 0.0025)
        zones["hair_chestnut"] = guided_filter(L_01, hair, 14, 0.0025)
        zones["linen_ivory"] = guided_filter(L_01, cravat, 14, 0.002)
        zones["coat_georgian"] = guided_filter(L_01, coat, 18, 0.0025)

        blush = ellipse_mask(xx, yy, 0.39, 0.32, 0.05, 0.038, 0.55) + ellipse_mask(xx, yy, 0.535, 0.32, 0.05, 0.038, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.45, 0.32, 0.034, 0.028, 0.55)
        lips = ellipse_mask(xx, yy, 0.46, 0.375, 0.042, 0.014, 0.45)
        eyes = ellipse_mask(xx, yy, 0.410, 0.270, 0.025, 0.013, 0.45) + ellipse_mask(xx, yy, 0.518, 0.270, 0.025, 0.013, 0.45)

    elif sid == "euler":
        plinth = smoothstep(0.80, 0.835, yy)
        # Iconic folded scholar house cap sits cleanly above Euler's forehead crease
        brow_curve = 0.205 + 0.052 * ((xx - 0.455) / 0.18) ** 2 + 0.018 * (xx - 0.455)
        cap_main = 1.0 - smoothstep(brow_curve - 0.012, brow_curve + 0.012, yy)
        cap_tail = ellipse_mask(xx, yy, 0.675, 0.27, 0.09, 0.105, 0.25) * (1.0 - ellipse_mask(xx, yy, 0.54, 0.33, 0.11, 0.11, 0.32))
        cap = np.clip(cap_main + cap_tail, 0.0, 1.0)

        face = ellipse_mask(xx, yy, 0.48, 0.34, 0.165, 0.15, 0.22) * (1.0 - 0.96 * cap)
        neck_v = ellipse_mask(xx, yy, 0.495, 0.54, 0.105, 0.115, 0.26) * is_bright
        collar = (
            ellipse_mask(xx, yy, 0.495, 0.525, 0.195, 0.09, 0.22)
            * smoothstep(0.45, 0.56, L_01)
            * (1.0 - 0.82 * neck_v)
            * (1.0 - 0.90 * face)
        )
        skin = np.clip((face + neck_v) * (1.0 - 0.96 * cap) * (1.0 - 0.85 * collar), 0.0, 1.0)
        coat = smoothstep(0.47, 0.55, yy) * (1.0 - plinth) * (1.0 - 0.92 * collar) * (1.0 - 0.92 * neck_v)

        zones["cap_burgundy"] = guided_filter(L_01, cap, 9, 0.0018)
        zones["skin_euro"] = guided_filter(L_01, skin, 12, 0.002)
        zones["linen_ivory"] = guided_filter(L_01, collar, 12, 0.002)
        zones["coat_prussian"] = guided_filter(L_01, coat, 16, 0.002)
        zones["plinth_marble"] = guided_filter(L_01, plinth, 10, 0.002)

        blush = ellipse_mask(xx, yy, 0.415, 0.375, 0.048, 0.036, 0.55) + ellipse_mask(xx, yy, 0.545, 0.375, 0.048, 0.036, 0.55) + 0.55 * ellipse_mask(xx, yy, 0.46, 0.375, 0.032, 0.026, 0.55)
        lips = ellipse_mask(xx, yy, 0.465, 0.428, 0.04, 0.014, 0.45)
        eyes = ellipse_mask(xx, yy, 0.422, 0.330, 0.024, 0.012, 0.45) + ellipse_mask(xx, yy, 0.520, 0.330, 0.025, 0.013, 0.45)

    # Normalize material weights cleanly everywhere
    w_sum = np.zeros_like(L_01, dtype=np.float32)
    for w in zones.values():
        w_sum += np.maximum(w, 0.0)

    # Fallback default weight where anatomical masks have residual gap -> nearest dominant garment/stone
    fallback_key = next(iter(zones.keys()))
    for k in ("drape_terra", "drape_ochre", "drape_bronze", "robe_emerald", "robe_sapphire", "velvet_crimson", "velvet_crim_ch", "velvet_navy", "coat_georgian", "coat_prussian"):
        if k in zones:
            fallback_key = k
            break

    residual = np.clip(1.0 - w_sum, 0.0, 1.0)
    zones[fallback_key] = zones[fallback_key] + residual
    w_sum = np.maximum(w_sum + residual, 1e-6)
    for k in zones:
        zones[k] = np.clip(zones[k] / w_sum, 0.0, 1.0)

    return zones, {
        "blush": np.clip(blush, 0.0, 1.0),
        "lips": np.clip(lips, 0.0, 1.0),
        "eyes": np.clip(eyes, 0.0, 1.0),
        "gold_trim": np.clip(gold_trim, 0.0, 1.0),
    }


def enhance_and_colorize_bust(
    sid: str,
    rgb_u8: np.ndarray,
    alpha: np.ndarray,
    dist_in: np.ndarray,
) -> np.ndarray:
    """
    Applies V3 Ultra-HD clarity + lifelike multi-zone CIELAB polychrome museum colorization:
      1. Edge-padded L-channel CLAHE (clipLimit=1.5) + multi-scale unsharp mask (sigma=1.1, amt=1.25)
         with zero edge-halo ringing.
      2. Guided-filter snapped multi-zone CIELAB polychrome colorization with physically realistic
         highlight/shadow chroma falloff, subtle subsurface cheek/lip warmth, crisp eye depth,
         antique gold garment embroidery sheen, and tasteful gallery rim-light kiss.
    Returns colorized uint8 RGB (H, W, 3).
    """
    h, w, _ = rgb_u8.shape
    fg_mask = alpha > 0.05

    # Pad exterior with nearest interior RGB BEFORE CLAHE & unsharp so dark outside NEVER causes edge halos!
    _, near_idx = ndimage.distance_transform_edt(~fg_mask, return_indices=True)
    rgb_padded = rgb_u8[near_idx[0], near_idx[1]]

    # Convert padded RGB -> OpenCV LAB (uint8) and float CIELAB (L in 0..100, a/b in -128..127)
    lab_u8 = cv2.cvtColor(rgb_padded, cv2.COLOR_RGB2LAB)
    L_u8 = lab_u8[..., 0]

    # 1. Edge-preserving L-channel CLAHE (clipLimit=1.5, 8x8 tiles) blended smoothly
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L_u8).astype(np.float32) * (100.0 / 255.0)
    L_orig = L_u8.astype(np.float32) * (100.0 / 255.0)
    L_work = 0.52 * L_orig + 0.48 * L_clahe

    # Multi-scale unsharp mask on L: fine micro-detail (sigma=1.1, amount=1.22) + subtle structure (sigma=3.2, amount=0.22)
    L_blur_fine = cv2.GaussianBlur(L_work, (0, 0), sigmaX=1.1)
    L_blur_mid = cv2.GaussianBlur(L_work, (0, 0), sigmaX=3.2)
    detail_fine = L_work - L_blur_fine
    detail_mid = L_work - L_blur_mid

    # Soft-knee limiter on fine detail prevents harsh ringing halos while keeping eyes/hair razor-sharp
    detail_fine = 14.0 * np.tanh((detail_fine * 1.25) / 14.0)
    detail_mid = 8.0 * np.tanh((detail_mid * 0.24) / 8.0)
    L_sharp = np.clip(L_work + detail_fine + detail_mid, 0.0, 100.0)

    a_orig = lab_u8[..., 1].astype(np.float32) - 128.0
    b_orig = lab_u8[..., 2].astype(np.float32) - 128.0

    # 2. Multi-zone anatomical masks (guided by original smooth luminance so color boundaries snap cleanly)
    L_guide_01 = np.clip(L_orig / 100.0, 0.0, 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= float(w)
    yy /= float(h)

    zones, details = build_anatomical_zones(sid, L_guide_01, xx, yy)

    # Blend per-pixel target CIELAB material parameters smoothly across zones
    a_tgt = np.zeros((h, w), dtype=np.float32)
    b_tgt = np.zeros((h, w), dtype=np.float32)
    L_gain = np.zeros((h, w), dtype=np.float32)
    L_gamma = np.zeros((h, w), dtype=np.float32)
    chroma_str = np.zeros((h, w), dtype=np.float32)

    for mat_key, weight in zones.items():
        ma, mb, mgain, mgamma, mstr = MATERIALS[mat_key]
        a_tgt += weight * ma
        b_tgt += weight * mb
        L_gain += weight * mgain
        L_gamma += weight * mgamma
        chroma_str += weight * mstr

    # Apply smooth material-specific tonal curve (e.g., lifts Kepler's bronze face/ruff, deepens Euler's burgundy cap)
    L_norm = np.clip(L_sharp / 100.0, 1e-5, 1.0)
    L_colored = np.clip(100.0 * np.power(L_norm, L_gamma) * L_gain, 0.0, 99.0)

    # Subtle subsurface living warmth inside skin zones (cheeks, nose tip, lips) & piercing eye clarity
    skin_weight = sum(zones[k] for k in zones if k.startswith("skin_"))
    blush_m = details["blush"] * skin_weight
    lips_m = details["lips"] * skin_weight
    eyes_m = details["eyes"] * skin_weight

    # Gentle cheek/nose subsurface flush
    a_tgt += blush_m * 4.2
    b_tgt += blush_m * 1.2
    L_colored *= (1.0 - 0.025 * blush_m)

    # Natural muted rose-terracotta lips (never painted lipstick)
    a_tgt += lips_m * 8.2
    b_tgt += lips_m * 0.9
    L_colored *= (1.0 - 0.08 * lips_m)

    # Crisp dark-iris eye depth (deepens dark pupil/iris recesses inside eye ellipse while keeping sclera natural)
    iris_recess = eyes_m * (1.0 - smoothstep(42.0, 72.0, L_colored))
    L_colored *= (1.0 - 0.22 * iris_recess)
    a_tgt *= (1.0 - 0.55 * eyes_m)
    b_tgt *= (1.0 - 0.55 * eyes_m)

    # Antique gold embroidered/highlight sheen on patterned robes & turbans
    gold_m = details["gold_trim"]
    if np.any(gold_m > 0.01):
        a_tgt = a_tgt * (1.0 - 0.52 * gold_m) + (5.5) * (0.52 * gold_m)
        b_tgt = b_tgt * (1.0 - 0.52 * gold_m) + (26.0) * (0.52 * gold_m)

    # Physically grounded chroma-luminance envelope:
    # - Deep shadow crevices (L < 14) desaturate naturally toward dark umber/charcoal
    # - Specular highlights (L > 82) gently brighten toward warm light source
    chroma_env = smoothstep(5.0, 24.0, L_colored) * (1.0 - 0.45 * smoothstep(80.0, 99.0, L_colored))
    mix = np.clip(chroma_str * chroma_env, 0.0, 0.96)

    a_final = a_orig * (1.0 - mix) + a_tgt * mix
    b_final = b_orig * (1.0 - mix) + b_tgt * mix

    # Convert back to sRGB via OpenCV LAB -> RGB
    lab_out = np.dstack([
        np.clip(np.round(L_colored * (255.0 / 100.0)), 0, 255),
        np.clip(np.round(a_final + 128.0), 0, 255),
        np.clip(np.round(b_final + 128.0), 0, 255),
    ]).astype(np.uint8)
    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB).astype(np.float32)

    # 3. Tasteful directional gallery rim-light kiss along outer silhouette edge
    rim_color, rim_dir = RIM_ACCENTS[sid]
    rim_rgb = np.array(rim_color, dtype=np.float32) * 255.0
    # Compute smooth silhouette rim proximity (peaking within 4..26px of outer edge)
    rim_band = (1.0 - smoothstep(5.0, 28.0, dist_in)) * smoothstep(0.0, 4.0, dist_in)
    # Modulate by directional side (subtle glow on rim side + gentle opposite key edge)
    x_dir = (xx - 0.5) * 2.0  # -1 left .. +1 right
    side_bias = np.clip(0.55 + rim_dir * x_dir * 0.75, 0.15, 1.0)
    # Only illuminate raised sculpted rim pixels (never light up empty/black crevice)
    lum_gate = smoothstep(14.0, 52.0, L_colored)
    # Taper rim off cleanly at bottom fade zone
    bot_gate = 1.0 - smoothstep(0.80, 0.94, yy)
    rim_strength = (rim_band * side_bias * lum_gate * bot_gate * 0.24)[..., None]

    # Screen-like additive rim highlight so it feels like real gallery spotlight grazing stone/silk
    rgb_out = rgb_out + (255.0 - rgb_out) * rim_strength * (rim_rgb[None, None, :] / 255.0)
    rgb_out = np.clip(np.round(rgb_out), 0, 255).astype(np.uint8)
    return rgb_out


def generate_depth_and_normal(
    rgba_u8: np.ndarray,
    map_w: int = 768,
    map_h: int = 960,
    normal_strength: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate V3 High-Res Maps:
      - 768x960 smooth 8-bit volumetric depth map:
          68% Euclidean Distance Transform silhouette volume (power 0.55 + gentle cranial convexity)
        + 32% softly blurred facial luminance relief
        masked cleanly by alpha so there are zero flat edges and dark hair/beards never cave inward.
      - 768x960 tangent-space RGB normal map computed from Sobel gradients:
          (-dx * strength, +dy * strength, 1.0) normalized to 0..255 RGB (Three.js/OpenGL standard).
    """
    pil_rgba = Image.fromarray(rgba_u8, mode="RGBA").resize((map_w, map_h), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_rgba, dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3] / 255.0

    # 1. Silhouette Euclidean Distance Transform volume (68%)
    sil_mask = alpha > 0.04
    if not np.any(sil_mask):
        raise ValueError("Silhouette mask empty at map resolution!")

    edt = ndimage.distance_transform_edt(sil_mask).astype(np.float32)
    edt_max = float(edt.max())
    edt_norm = edt / max(edt_max, 1e-6)

    volume = np.power(np.clip(edt_norm, 0.0, 1.0), 0.55)

    # Gentle cranial prominence boost (~14% around head/face region)
    ys, xs = np.where(sil_mask)
    y_min, y_max = float(ys.min()), float(ys.max())
    y_span = max(y_max - y_min, 1.0)
    yy = np.arange(map_h, dtype=np.float32)[:, None]
    y_rel = (yy - y_min) / y_span
    cranial_boost = 1.0 + 0.14 * np.exp(-np.square((y_rel - 0.34) / 0.22))
    volume = volume * cranial_boost
    vol_max = float(volume.max())
    if vol_max > 1e-6:
        volume /= vol_max

    # 2. Softly blurred facial luminance relief (32%)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    interior = alpha > 0.5
    if np.any(interior):
        p_lo = float(np.percentile(lum[interior], 4))
        p_hi = float(np.percentile(lum[interior], 98))
        lum_norm = np.clip((lum - p_lo) / max(p_hi - p_lo, 0.12), 0.0, 1.0)
    else:
        lum_norm = lum

    _, near_idx = ndimage.distance_transform_edt(~sil_mask, return_indices=True)
    lum_filled = lum_norm[near_idx[0], near_idx[1]]
    # Scale blur proportionally to 768x960 resolution (1.5x of 512x640)
    lum_soft = ndimage.gaussian_filter(lum_filled, sigma=3.6)

    # 3. Blend 68% volume + 32% facial luminance relief
    depth_raw = 0.68 * volume + 0.32 * lum_soft
    depth_smooth = ndimage.gaussian_filter(depth_raw, sigma=5.2)

    alpha_env = smoothstep(0.02, 0.85, alpha)
    depth_final = depth_smooth * alpha_env

    d_max = float(depth_final.max())
    if d_max > 1e-6:
        depth_final = np.clip(depth_final / d_max * 0.98, 0.0, 1.0)

    depth_u8 = np.clip(np.round(depth_final * 255.0), 0, 255).astype(np.uint8)

    # 4. Crisp 768x960 Tangent-Space Normal Map (RGB) from Sobel gradients
    lum_crisp = ndimage.gaussian_filter(lum_filled, sigma=1.35)
    height_for_normal = (0.72 * depth_final) + (0.28 * lum_crisp * alpha_env)
    height_for_normal = ndimage.gaussian_filter(height_for_normal, sigma=0.85)

    dx = ndimage.sobel(height_for_normal, axis=1).astype(np.float32) / 8.0
    dy = ndimage.sobel(height_for_normal, axis=0).astype(np.float32) / 8.0

    nx = -dx * normal_strength
    ny = dy * normal_strength
    nz = np.ones_like(nx, dtype=np.float32)

    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= norm_len
    ny /= norm_len
    nz /= norm_len

    n_mask = smoothstep(0.05, 0.45, alpha)
    nx *= n_mask
    ny *= n_mask
    nz = nz * n_mask + (1.0 - n_mask)

    normal_rgb = np.dstack([
        np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255),
    ]).astype(np.uint8)

    return depth_u8, normal_rgb


def process_one(
    scientist_id: str,
    raw_path: Path,
    output_dir: Path,
    feather_px: float = 9.0,
    normal_strength: float = 68.0,
) -> dict:
    if scientist_id not in SCIENTIST_IDS_1:
        raise ValueError(f"Unauthorized ID '{scientist_id}'! portraits-1 owns only {SCIENTIST_IDS_1}")

    img = Image.open(raw_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    raw_rgb = np.asarray(img, dtype=np.float32)

    fg_mask, _ = compute_foreground_mask(raw_rgb)
    rgba_base, _, alpha, dist_in = frame_and_composite_bust(
        raw_rgb,
        fg_mask,
        target_w=TARGET_COLOR_SIZE[0],
        target_h=TARGET_COLOR_SIZE[1],
        feather_px=feather_px,
    )

    # Apply V3 Ultra-HD micro-clarity & lifelike polychrome colorization
    colorized_rgb = enhance_and_colorize_bust(scientist_id, rgba_base[..., :3], alpha, dist_in)
    alpha_u8 = rgba_base[..., 3]
    colorized_rgb[alpha_u8 == 0] = 0
    rgba_u8 = np.dstack([colorized_rgb, alpha_u8])

    # Compute high-res 768x960 volumetric depth & normal maps from crisp colorized bust
    depth_u8, normal_rgb = generate_depth_and_normal(
        rgba_u8,
        map_w=TARGET_MAP_SIZE[0],
        map_h=TARGET_MAP_SIZE[1],
        normal_strength=normal_strength,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    color_out = output_dir / f"{scientist_id}.png"
    depth_out = output_dir / f"{scientist_id}_depth.png"
    normal_out = output_dir / f"{scientist_id}_normal.png"

    Image.fromarray(rgba_u8, mode="RGBA").save(color_out, optimize=True)
    Image.fromarray(depth_u8, mode="L").save(depth_out, optimize=True)
    Image.fromarray(normal_rgb, mode="RGB").save(normal_out, optimize=True)

    # Measure mean chroma saturation inside foreground to confirm rich non-grayscale colorization
    hsv = cv2.cvtColor(colorized_rgb, cv2.COLOR_RGB2HSV)
    fg_sat = float(hsv[..., 1][alpha > 0.5].mean())

    return {
        "id": scientist_id,
        "alpha_coverage": round(float((alpha > 0.5).mean()), 3),
        "mean_sat": round(fg_sat, 1),
        "color_bytes": color_out.stat().st_size,
        "depth_bytes": depth_out.stat().st_size,
        "normal_bytes": normal_out.stat().st_size,
    }


def find_raw_file(input_dir: Path, scientist_id: str) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = input_dir / f"{scientist_id}{ext}"
        if p.exists():
            return p
    matches = sorted(input_dir.glob(f"{scientist_id}*.*"))
    for m in matches:
        if m.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            return m
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="V3 Polychrome & HD pipeline for portraits 01-10")
    parser.add_argument("--input-dir", type=Path, help="Directory containing raw <id>.png/.jpg portraits")
    parser.add_argument("--manifest", type=Path, help="JSON file mapping scientist_id -> raw image path")
    parser.add_argument("--single", nargs=2, metavar=("ID", "RAW_PATH"), help="Process a single portrait")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"C:\Projeler\evreni-kodlayan-zihinler\public\portraits"),
        help="Output directory for processed maps",
    )
    parser.add_argument("--feather", type=float, default=9.0, help="Silhouette feather radius in px")
    parser.add_argument("--normal-strength", type=float, default=68.0, help="Normal map Sobel strength")
    args = parser.parse_args()

    if args.single:
        sid, raw_p = args.single
        stats = process_one(sid, Path(raw_p), args.output_dir, args.feather, args.normal_strength)
        print(f"[OK] {stats}")
        return 0

    if args.manifest:
        mapping = json.loads(args.manifest.read_text(encoding="utf-8"))
        results = []
        missing = []
        for sid in SCIENTIST_IDS_1:
            raw_str = mapping.get(sid)
            if not raw_str or not Path(raw_str).exists():
                missing.append(sid)
                continue
            stats = process_one(sid, Path(raw_str), args.output_dir, args.feather, args.normal_strength)
            results.append(stats)
            print(
                f"[OK] {sid:12s} | fg={stats['alpha_coverage']:.2f} | sat={stats['mean_sat']:4.1f} | "
                f"color={stats['color_bytes']//1024}KB depth={stats['depth_bytes']//1024}KB normal={stats['normal_bytes']//1024}KB"
            )
        if missing:
            print(f"[MISSING] {missing}", file=sys.stderr)
            return 1
        print(f"Processed all {len(results)} V3 polychrome HD scientists (30 files) successfully.")
        return 0

    if not args.input_dir:
        parser.error("Provide --input-dir, --manifest, or --single")

    results = []
    missing = []
    for sid in SCIENTIST_IDS_1:
        raw_p = find_raw_file(args.input_dir, sid)
        if not raw_p:
            missing.append(sid)
            continue
        stats = process_one(sid, raw_p, args.output_dir, args.feather, args.normal_strength)
        results.append(stats)
        print(
            f"[OK] {sid:12s} | fg={stats['alpha_coverage']:.2f} | sat={stats['mean_sat']:4.1f} | "
            f"color={stats['color_bytes']//1024}KB depth={stats['depth_bytes']//1024}KB normal={stats['normal_bytes']//1024}KB"
        )

    if missing:
        print(f"[MISSING] {missing}", file=sys.stderr)
        return 1
    print(f"Processed all {len(results)} V3 polychrome HD scientists (30 files) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
