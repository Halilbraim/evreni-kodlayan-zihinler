"""V3 Ultra-Sharp 1024x1280 Polychrome Lifelike Museum 3D Bust Pipeline (Scientists 11-20).

Produces 30 high-resolution WebGL-ready files in `C:/Projeler/evreni-kodlayan-zihinler/public/portraits/`:
  - `<id>.png`        : 1024x1280 richly colorized ultra-sharp RGBA bust (borderA=0, feathered + bottom fade)
  - `<id>_depth.png`  : 768x960 8-bit grayscale volumetric depth map (68% EDT volume + 32% lum relief)
  - `<id>_normal.png` : 768x960 RGB tangent-space normal map from crisp Sobel gradients
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy import ndimage

AI_DIR = Path(r"C:\Users\VICTUS\.gemini\antigravity\brain\1caefd1a-fe03-44b7-8ec0-1d0108deb205")
WIKI_V3_DIR = Path(r"C:\Users\VICTUS\.gemini\antigravity\brain\b741f986-e5cd-419a-b52b-8237a031b355\scratch\wiki_v3")
OUT_DIR = Path(r"C:\Projeler\evreni-kodlayan-zihinler\public\portraits")
U2NET_PATH = Path(r"C:\Users\VICTUS\.rembg\models\u2net\u2net.onnx")

RGBA_SIZE = (1024, 1280)
MAP_SIZE = (768, 960)


def smoothstep(e0: float | np.ndarray, e1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float, feather: float = 0.28) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx / w - cx) / max(rx, 1e-4)) ** 2 + ((yy / h - cy) / max(ry, 1e-4)) ** 2)
    return (1.0 - smoothstep(1.0 - feather, 1.0 + feather, d)).astype(np.float32)


def make_poly_mask(h: int, w: int, polys: list[list[tuple[float, float]]], blur_px: float = 14.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in polys:
        pts = np.array([[int(round(px * w)), int(round(py * h))] for px, py in poly], dtype=np.int32)
        cv2.fillPoly(m, [pts], 255)
    f = m.astype(np.float32) / 255.0
    if blur_px > 0:
        f = ndimage.gaussian_filter(f, sigma=blur_px)
    return np.clip(f, 0.0, 1.0)


def rgb_to_lab_f(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB [0..255] to float32 OpenCV LAB (L in 0..255, a/b centered at 128)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_f_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab_u8 = np.clip(np.round(lab), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)


def apply_lab_zone_color(
    lab: np.ndarray,
    mask: np.ndarray,
    target_a: float,
    target_b: float,
    chroma_strength: float = 1.0,
    l_scale: float = 1.0,
    l_gamma: float = 1.0,
    l_bias: float = 0.0,
    preserve_existing_chroma: float = 0.0,
) -> None:
    """Paint lifelike CIELAB color into `lab` in-place with luminance-aware natural chroma rolloff."""
    m = np.clip(mask, 0.0, 1.0)
    if float(m.max()) < 1e-4:
        return

    L = lab[..., 0]
    if l_gamma != 1.0 or l_scale != 1.0 or l_bias != 0.0:
        Ln = np.clip(L / 255.0, 0.0, 1.0)
        L_new = np.clip(np.power(Ln, l_gamma) * 255.0 * l_scale + l_bias, 0.0, 255.0)
        L = L * (1.0 - m) + L_new * m
        lab[..., 0] = L

    # Natural optical chroma envelope: peak color richness in midtones (L=38..210), gentle rolloff in speculars & blacks
    Ln = np.clip(L / 255.0, 0.0, 1.0)
    chroma_env = smoothstep(0.04, 0.22, Ln) * (1.0 - 0.58 * smoothstep(0.76, 0.99, Ln))
    w = m * chroma_strength * chroma_env

    # Subtle cooler/muted shift in deep shadows (makes polychrome faces look 3D lifelike, never flat orange!)
    shadow_cool = 1.0 - smoothstep(0.14, 0.42, Ln)
    eff_a = 128.0 + target_a * (1.0 - 0.22 * shadow_cool)
    eff_b = 128.0 + target_b * (1.0 - 0.25 * shadow_cool)

    if preserve_existing_chroma > 0:
        keep = preserve_existing_chroma
        new_a = lab[..., 1] * keep + eff_a * (1.0 - keep)
        new_b = lab[..., 2] * keep + eff_b * (1.0 - keep)
    else:
        new_a = eff_a
        new_b = eff_b

    lab[..., 1] = lab[..., 1] * (1.0 - w) + new_a * w
    lab[..., 2] = lab[..., 2] * (1.0 - w) + new_b * w


def sharpen_museum_hd(
    rgb: np.ndarray,
    alpha: np.ndarray,
    eye_centers: list[tuple[float, float]] | None = None,
    denoise_h: float = 0.0,
    clahe_clip: float = 1.5,
    unsharp_amount: float = 1.15,
) -> np.ndarray:
    """Ultra-HD L-channel-only clarity + multi-scale unsharp mask (zero color fringing, zero white halos)."""
    h, w, _ = rgb.shape
    lab = rgb_to_lab_f(rgb)
    L = lab[..., 0]

    if denoise_h > 0:
        L_u8 = np.clip(L, 0, 255).astype(np.uint8)
        L = cv2.fastNlMeansDenoising(L_u8, None, h=denoise_h, templateWindowSize=7, searchWindowSize=21).astype(np.float32)

    # Gentle local micro-clarity (CLAHE on L only)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    L_clahe = clahe.apply(np.clip(L, 0, 255).astype(np.uint8)).astype(np.float32)
    L = 0.68 * L + 0.32 * L_clahe

    # Multi-scale unsharp mask (fine razor detail + medium sculptural planes) with halo clamp!
    blur_fine = ndimage.gaussian_filter(L, sigma=1.05)
    blur_med = ndimage.gaussian_filter(L, sigma=2.6)
    detail_fine = np.clip((L - blur_fine) * unsharp_amount, -22.0, 22.0)
    detail_med = np.clip((L - blur_med) * 0.26, -14.0, 14.0)

    # Suppress sharpening right on outer transparent silhouette border to prevent bright outline ringing
    inner_safe = smoothstep(0.65, 0.96, alpha)
    L_sharp = L + (detail_fine + detail_med) * inner_safe

    # Subtle extra eye crispness so gazes feel luminous and razor-sharp in 3D!
    if eye_centers:
        eye_boost = np.zeros((h, w), dtype=np.float32)
        for ex, ey in eye_centers:
            eye_boost = np.maximum(eye_boost, make_ellipse_mask(h, w, ex, ey, 0.055, 0.032, feather=0.45))
        blur_eye = ndimage.gaussian_filter(L, sigma=0.85)
        L_sharp += np.clip((L - blur_eye) * 0.65, -18.0, 18.0) * eye_boost * inner_safe

    lab[..., 0] = np.clip(L_sharp, 0.0, 255.0)
    return lab_f_to_rgb(lab)


def apply_gallery_rim_light(
    rgb: np.ndarray,
    alpha: np.ndarray,
    rim_left: tuple[int, int, int],
    rim_right: tuple[int, int, int],
    rim_gain: float = 0.52,
) -> np.ndarray:
    """Add tasteful subtle colored gallery rim-light kiss along outer 3D silhouette edges."""
    sil = alpha > 0.15
    if not np.any(sil):
        return rgb
    edt = ndimage.distance_transform_edt(sil).astype(np.float32)
    vol = np.power(edt / max(float(edt.max()), 1.0), 0.55)
    vol = ndimage.gaussian_filter(vol, sigma=7.0)
    vol /= max(float(vol[sil].max()), 1e-5)

    gx = ndimage.sobel(vol, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(vol, axis=0, mode="nearest") / 8.0
    nx = -gx * 24.0
    ny = gy * 24.0
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_l
    nz *= inv_l

    fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 1.55)
    edge_band = np.exp(-((edt - 7.0) / 24.0) ** 2) * (alpha > 0.08)
    rim = np.clip(0.50 * fresnel + 0.65 * edge_band * (0.30 + 0.70 * fresnel), 0.0, 1.0)

    l_rim = rim * np.clip(-nx * 1.6, 0.0, 1.0)
    r_rim = rim * np.clip(nx * 1.6, 0.0, 1.0)

    out = rgb.astype(np.float32)
    out += (
        l_rim[..., None] * np.array(rim_left, dtype=np.float32)
        + r_rim[..., None] * np.array(rim_right, dtype=np.float32)
    ) * rim_gain
    return np.clip(out, 0, 255).astype(np.uint8)


def extract_ai_alpha(rgb: np.ndarray) -> np.ndarray:
    """Tight border-seeded pitch-black #000000 cutout with torso disk closing (zero lapel slits)."""
    h, w, _ = rgb.shape
    rf = rgb.astype(np.float32)
    max_ch = rf.max(axis=2)
    lum = 0.2126 * rf[..., 0] + 0.7152 * rf[..., 1] + 0.0722 * rf[..., 2]

    corner_w = max(w // 6, 20)
    border_samples = np.concatenate(
        [
            max_ch[:8, :].ravel(),
            max_ch[:, :8].ravel(),
            max_ch[:, -8:].ravel(),
            max_ch[-8:, :corner_w].ravel(),
            max_ch[-8:, -corner_w:].ravel(),
        ]
    )
    bg_floor = float(np.percentile(border_samples, 85))
    bg_thresh = float(np.clip(bg_floor + 4.5, 6.0, 12.0))
    bg_cand = (max_ch <= bg_thresh) & (lum <= bg_thresh * 0.90)

    labeled, num_features = ndimage.label(bg_cand)
    if num_features > 0:
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        seed_w = max(w // 5, 24)
        border_mask[-1, :seed_w] = True
        border_mask[-1, -seed_w:] = True
        border_labels = np.unique(labeled[border_mask])
        border_labels = border_labels[border_labels > 0]
        bg_mask = np.isin(labeled, border_labels)
    else:
        bg_mask = np.zeros((h, w), dtype=bool)

    fg_mask = ndimage.binary_fill_holes(~bg_mask)
    fg_labels, fg_num = ndimage.label(fg_mask)
    if fg_num > 1:
        sizes = ndimage.sum(fg_mask, fg_labels, range(1, fg_num + 1))
        main_idx = int(np.argmax(sizes)) + 1
        main_size = float(sizes[main_idx - 1])
        keep = [idx for idx, sz in enumerate(sizes, start=1) if idx == main_idx or sz >= main_size * 0.015]
        fg_mask = ndimage.binary_fill_holes(np.isin(fg_labels, keep))

    yy, xx = np.ogrid[-22:23, -22:23]
    disk_torso = (xx * xx + yy * yy) <= 22 * 22
    torso_y = int(h * 0.45)
    torso_closed = ndimage.binary_fill_holes(ndimage.binary_closing(fg_mask[torso_y:, :], structure=disk_torso))
    fg_mask[torso_y:, :] |= torso_closed

    fg_mask = ndimage.binary_opening(fg_mask, iterations=1)
    fg_mask = ndimage.binary_closing(fg_mask, iterations=2)
    fg_mask = ndimage.binary_fill_holes(fg_mask)

    dist_in = ndimage.distance_transform_edt(fg_mask)
    dist_out = ndimage.distance_transform_edt(~fg_mask)
    signed_dist = dist_in - dist_out

    alpha = smoothstep(-1.5, 4.5, signed_dist)
    alpha = ndimage.gaussian_filter(alpha, sigma=1.15)
    fringe = (signed_dist > -2.5) & (signed_dist < 2.5)
    lum_soft = smoothstep(bg_floor * 0.5, bg_thresh + 6.0, max_ch)
    alpha = np.where(fringe, alpha * (0.55 + 0.45 * lum_soft), alpha)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def frame_to_canvas_hd(rgb: np.ndarray, alpha: np.ndarray, size: tuple[int, int] = RGBA_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Center and frame bust cleanly into 1024x1280 with smooth arched ~12% bottom fade & alpha bleed."""
    tw, th = size
    ys, xs = np.where(alpha > 0.12)
    if len(ys) == 0:
        return (
            np.array(Image.fromarray(rgb, "RGB").resize(size, Image.Resampling.LANCZOS)),
            np.array(Image.fromarray((alpha * 255).astype(np.uint8), "L").resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0,
        )

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0

    max_w = tw * 0.835
    max_h = th * 0.845
    scale = min(max_w / max(bw, 1), max_h / max(bh, 1))
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))

    crop_rgb = Image.fromarray(rgb[y0:y1, x0:x1], "RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    crop_a = Image.fromarray(np.clip(alpha[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8), "L").resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )

    canvas_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    canvas_a = np.zeros((th, tw), dtype=np.float32)

    paste_x = (tw - new_w) // 2
    top_margin = max(int(th * 0.072), int((th - new_h) * 0.46))
    paste_y = max(int(th * 0.055), min(top_margin, th - new_h - int(th * 0.03)))

    end_y = min(th, paste_y + new_h)
    end_x = min(tw, paste_x + new_w)
    canvas_rgb[paste_y:end_y, paste_x:end_x] = np.array(crop_rgb)[: end_y - paste_y, : end_x - paste_x]
    canvas_a[paste_y:end_y, paste_x:end_x] = np.array(crop_a, dtype=np.float32)[: end_y - paste_y, : end_x - paste_x] / 255.0

    # Graceful arched bottom ~12.5% chest fade
    fade_bottom_y = end_y
    fade_span = max(int(th * 0.12), int(new_h * 0.13))
    fade_start_y = max(paste_y, fade_bottom_y - fade_span)
    y_coords = np.arange(th, dtype=np.float32)[:, None]
    x_coords = np.arange(tw, dtype=np.float32)[None, :]
    bottom_fade = 1.0 - smoothstep(float(fade_start_y), float(fade_bottom_y - 4), y_coords)
    canvas_a *= bottom_fade

    # Clean zero-alpha border on all 4 sides
    edge_mask = (
        smoothstep(6.0, 18.0, x_coords)
        * smoothstep(6.0, 18.0, (tw - 1) - x_coords)
        * smoothstep(6.0, 18.0, y_coords)
        * smoothstep(6.0, 18.0, (th - 1) - y_coords)
    )
    canvas_a = np.clip(canvas_a * edge_mask, 0.0, 1.0)

    # Alpha-bleed RGB decontamination so WebGL mipmaps & linear filtering never pull black outlines!
    opaque = canvas_a > 0.45
    if np.any(opaque):
        _, nearest_idx = ndimage.distance_transform_edt(~opaque, return_indices=True)
        nearest_rgb = canvas_rgb[nearest_idx[0], nearest_idx[1]]
        blend_w = smoothstep(0.0, 0.55, canvas_a)[..., None]
        clean_rgb = canvas_rgb.astype(np.float32) * blend_w + nearest_rgb.astype(np.float32) * (1.0 - blend_w)
        canvas_rgb = np.clip(clean_rgb, 0, 255).astype(np.uint8)

    return canvas_rgb, canvas_a


def compute_depth_and_normal_hd(
    rgba_rgb: np.ndarray,
    rgba_alpha: np.ndarray,
    map_size: tuple[int, int] = MAP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 768x960 volumetric depth map (L) and crisp tangent-space normal map (RGB)."""
    mw, mh = map_size
    rgb_small = (
        np.array(Image.fromarray(rgba_rgb, "RGB").resize(map_size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    )
    alpha_small = (
        np.array(
            Image.fromarray(np.clip(rgba_alpha * 255.0, 0, 255).astype(np.uint8), "L").resize(
                map_size, Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        / 255.0
    )

    sil_mask = alpha_small > 0.12
    if not np.any(sil_mask):
        return np.zeros((mh, mw), dtype=np.uint8), np.full((mh, mw, 3), (128, 128, 255), dtype=np.uint8)

    # 1. Euclidean Distance Transform silhouette volume (sigma scaled cleanly for 768x960)
    edt = ndimage.distance_transform_edt(sil_mask).astype(np.float32)
    edt_norm = edt / max(float(edt.max()), 1.0)
    volume = np.power(edt_norm, 0.55)
    volume = ndimage.gaussian_filter(volume, sigma=5.8)
    volume = np.clip(volume / max(float(volume[sil_mask].max()), 1e-5), 0.0, 1.0)

    # 2. Softly blurred facial luminance relief (lifted floor so dark hair/beards never cave inward)
    lum = 0.2126 * rgb_small[..., 0] + 0.7152 * rgb_small[..., 1] + 0.0722 * rgb_small[..., 2]
    fg_vals = lum[alpha_small > 0.35]
    if len(fg_vals) > 0:
        lo, hi = np.percentile(fg_vals, [3, 98])
        lum_norm = np.clip((lum - float(lo)) / max(float(hi - lo), 0.05), 0.0, 1.0)
    else:
        lum_norm = lum

    lum_lifted = 0.24 + 0.76 * lum_norm
    blurred_lum = ndimage.gaussian_filter(lum_lifted, sigma=3.4)

    # 3. Blend 68% silhouette volume + 32% blurred facial luminance relief
    depth_raw = 0.68 * volume + 0.32 * blurred_lum
    depth_smooth = ndimage.gaussian_filter(depth_raw, sigma=4.8)

    alpha_depth_mask = np.power(np.clip(alpha_small, 0.0, 1.0), 0.85)
    depth_final = depth_smooth * alpha_depth_mask
    depth_final = np.clip(depth_final / max(float(depth_final.max()), 1e-5) * 0.96, 0.0, 1.0)
    depth_u8 = np.clip(np.round(depth_final * 255.0), 0, 255).astype(np.uint8)

    # 4. Crisp 768x960 tangent-space RGB normal map (macro volume + fine sculpted facial/fabric Sobel relief)
    micro_lum = ndimage.gaussian_filter(lum_norm, sigma=1.35) * alpha_depth_mask
    normal_field = 0.75 * depth_final + 0.25 * micro_lum
    normal_field = ndimage.gaussian_filter(normal_field, sigma=1.4)

    dx = ndimage.sobel(normal_field, axis=1, mode="nearest") / 8.0
    dy = ndimage.sobel(normal_field, axis=0, mode="nearest") / 8.0

    # Strength scaled proportionally for 768px width (1.5x 512px) so Three.js lighting stays equally sculptural!
    strength = 22.0
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(nx, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    n_mask = smoothstep(0.02, 0.20, alpha_small)
    nx *= n_mask
    ny *= n_mask
    nz = nz * n_mask + 1.0 * (1.0 - n_mask)

    inv_len2 = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len2
    ny *= inv_len2
    nz *= inv_len2

    normal_rgb = np.stack([(nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0], axis=-1)
    normal_u8 = np.clip(np.round(normal_rgb), 0, 255).astype(np.uint8)
    return depth_u8, normal_u8


# ======================================================================================
# PART A: 4-ZONE LIFELIKE CIELAB POLYCHROME COLORIZATION FOR THE 6 AI SCULPTED BUSTS
# ======================================================================================

def colorize_ai_bust(sid: str, rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Apply realistic 4-zone museum polychrome colorization in CIELAB space to an AI bust."""
    h, w, _ = rgb.shape
    lab = rgb_to_lab_f(rgb)
    # Start from a clean neutral stone base (preserve 20% of original warm/cool accent hints)
    lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * 0.18
    lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * 0.18

    L_orig = lab[..., 0].copy()
    fg_mask = smoothstep(0.05, 0.35, alpha)
    eyes: list[tuple[float, float]] = []

    if sid == "laplace":
        # 11. Pierre-Simon Laplace: warm ivory skin, silver-powdered wavy hair, royal French cobalt-navy
        #     velvet coat with gleaming antique gold laurel embroidery & crisp cream cravat!
        eyes = [(0.47, 0.285), (0.61, 0.285)]
        coat_zone = make_poly_mask(h, w, [[(0.05, 0.455), (0.95, 0.455), (0.95, 0.96), (0.05, 0.96)]], blur_px=10) * fg_mask
        cravat_zone = make_poly_mask(
            h, w, [[(0.37, 0.46), (0.59, 0.465), (0.56, 0.62), (0.50, 0.74), (0.40, 0.66), (0.37, 0.53)]], blur_px=8
        ) * smoothstep(75.0, 145.0, L_orig)
        coat_only = np.clip(coat_zone * (1.0 - cravat_zone * 0.95), 0.0, 1.0)

        face_zone = make_ellipse_mask(h, w, 0.535, 0.335, 0.155, 0.155, feather=0.18) * (1.0 - cravat_zone * 0.85)
        ear_zone = make_ellipse_mask(h, w, 0.355, 0.34, 0.045, 0.055, feather=0.35)
        skin_mask = np.clip(np.maximum(face_zone, ear_zone), 0.0, 1.0) * fg_mask

        # Exclude silver-powdered hair above forehead & side curls
        hair_zone = make_poly_mask(
            h, w,
            [
                [(0.26, 0.08), (0.72, 0.08), (0.74, 0.23), (0.64, 0.21), (0.54, 0.17), (0.40, 0.21), (0.36, 0.34), (0.26, 0.34)],
                [(0.64, 0.21), (0.74, 0.21), (0.73, 0.34), (0.65, 0.33)],
            ],
            blur_px=12,
        ) * fg_mask
        skin_mask *= 1.0 - hair_zone * 0.92

        # Paint Royal French Cobalt-Navy Velvet Coat
        apply_lab_zone_color(lab, coat_only, target_a=3.5, target_b=-26.0, chroma_strength=0.95, l_scale=0.98)

        # Paint gleaming Antique Gold Laurel Embroidery along coat lapels (local high-pass bright ridges inside lapels!)
        lapel_zone = make_poly_mask(
            h, w,
            [
                [(0.22, 0.49), (0.43, 0.56), (0.46, 0.85), (0.24, 0.72)],
                [(0.57, 0.55), (0.73, 0.62), (0.55, 0.86), (0.49, 0.78)],
                [(0.55, 0.42), (0.68, 0.42), (0.68, 0.56), (0.56, 0.56)],
            ],
            blur_px=8,
        ) * coat_only
        L_blur = ndimage.gaussian_filter(L_orig, sigma=4.5)
        embroidery = smoothstep(4.0, 18.0, L_orig - L_blur) * smoothstep(55.0, 120.0, L_orig) * lapel_zone
        apply_lab_zone_color(lab, embroidery, target_a=6.0, target_b=30.0, chroma_strength=0.95, l_scale=1.18)

        # Crisp Cream Cravat
        apply_lab_zone_color(lab, cravat_zone, target_a=1.5, target_b=8.0, chroma_strength=0.85, l_scale=1.03)
        # Silver-powdered wavy hair
        apply_lab_zone_color(lab, hair_zone, target_a=0.5, target_b=3.5, chroma_strength=0.80, l_scale=1.02)
        # Natural Warm Ivory Skin + rosy cheek subsurface & natural rose lip
        apply_lab_zone_color(lab, skin_mask, target_a=9.5, target_b=15.0, chroma_strength=0.92, l_scale=0.97)
        cheeks = (
            make_ellipse_mask(h, w, 0.45, 0.34, 0.065, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.62, 0.34, 0.055, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.565, 0.335, 0.035, 0.045, 0.55) * 0.5
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=15.0, target_b=15.5, chroma_strength=0.45)
        lips = make_ellipse_mask(h, w, 0.565, 0.398, 0.052, 0.018, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=19.0, target_b=11.0, chroma_strength=0.58, l_scale=0.93)

        # Clean sclera + hazel-slate irises
        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.030, 0.015, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=1.0, target_b=3.0, chroma_strength=0.75)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.012, 0.012, 0.35) * (1.0 - smoothstep(130.0, 180.0, L_orig))
            apply_lab_zone_color(lab, iris_m, target_a=-2.0, target_b=-8.0, chroma_strength=0.80, l_scale=0.88)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (65, 128, 250), (225, 185, 115), rim_gain=0.48)
        return out, eyes

    elif sid == "faraday":
        # 13. Michael Faraday: warm rosy Victorian complexion, silver-streaked wavy hair,
        #     rich dark charcoal-burgundy coat & warm ivory cravat!
        eyes = [(0.39, 0.295), (0.54, 0.295)]
        coat_zone = make_poly_mask(h, w, [[(0.05, 0.44), (0.95, 0.44), (0.95, 0.96), (0.05, 0.96)]], blur_px=12) * fg_mask
        cravat_zone = make_poly_mask(
            h, w, [[(0.35, 0.43), (0.61, 0.42), (0.57, 0.62), (0.45, 0.78), (0.35, 0.66)]], blur_px=9
        ) * smoothstep(75.0, 145.0, L_orig)
        coat_only = np.clip(coat_zone * (1.0 - cravat_zone * 0.95), 0.0, 1.0)

        face_zone = make_ellipse_mask(h, w, 0.47, 0.33, 0.16, 0.145, feather=0.22) * (1.0 - coat_zone * 0.88)
        hair_zone = make_poly_mask(
            h, w,
            [
                [(0.24, 0.06), (0.74, 0.06), (0.76, 0.32), (0.63, 0.29), (0.56, 0.19), (0.40, 0.19), (0.34, 0.30), (0.24, 0.30)],
                [(0.31, 0.30), (0.37, 0.30), (0.38, 0.42), (0.31, 0.40)],
                [(0.58, 0.28), (0.68, 0.28), (0.66, 0.41), (0.57, 0.40)],
            ],
            blur_px=11,
        ) * fg_mask
        skin_mask = np.clip(face_zone * (1.0 - hair_zone * 0.88), 0.0, 1.0) * fg_mask

        # Charcoal-Burgundy Victorian Coat
        apply_lab_zone_color(lab, coat_only, target_a=14.0, target_b=5.0, chroma_strength=0.92, l_scale=0.98)
        # Warm Ivory Cravat
        apply_lab_zone_color(lab, cravat_zone, target_a=2.0, target_b=9.5, chroma_strength=0.85, l_scale=1.03)
        # Silver-streaked warm ash wavy hair
        apply_lab_zone_color(lab, hair_zone, target_a=2.5, target_b=7.0, chroma_strength=0.78, l_scale=1.00)
        # Warm rosy Victorian complexion + cheeks + lips
        apply_lab_zone_color(lab, skin_mask, target_a=11.0, target_b=16.5, chroma_strength=0.94, l_scale=0.98)
        cheeks = (
            make_ellipse_mask(h, w, 0.39, 0.355, 0.06, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.55, 0.355, 0.06, 0.045, 0.55)
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=17.0, target_b=16.0, chroma_strength=0.48)
        lips = make_ellipse_mask(h, w, 0.465, 0.415, 0.056, 0.018, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=20.0, target_b=12.0, chroma_strength=0.58, l_scale=0.93)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.030, 0.015, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=1.0, target_b=3.0, chroma_strength=0.75)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.012, 0.012, 0.35) * (1.0 - smoothstep(130.0, 180.0, L_orig))
            apply_lab_zone_color(lab, iris_m, target_a=-2.0, target_b=-6.0, chroma_strength=0.75, l_scale=0.86)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (238, 152, 68), (242, 198, 118), rim_gain=0.48)
        return out, eyes

    elif sid == "tesla":
        # 15. Nikola Tesla: lift obsidian-bronze face into crisp pale-warm Central European skin,
        #     sleek jet-black combed hair & dark mustache, midnight-indigo suit, crisp white collar & dark silk bow tie!
        eyes = [(0.365, 0.295), (0.505, 0.298)]
        suit_zone = make_poly_mask(h, w, [[(0.10, 0.50), (0.90, 0.50), (0.90, 0.96), (0.10, 0.96)]], blur_px=10) * fg_mask

        # Crisp white collar & pleated shirt front behind bow tie (strictly below chin/neck!)
        collar_zone = make_poly_mask(
            h, w,
            [
                [(0.35, 0.505), (0.61, 0.485), (0.59, 0.57), (0.54, 0.58), (0.48, 0.63), (0.44, 0.78), (0.37, 0.74), (0.35, 0.58)],
            ],
            blur_px=6,
        ) * fg_mask
        bowtie_zone = make_ellipse_mask(h, w, 0.455, 0.575, 0.115, 0.042, feather=0.25)
        white_shirt = np.clip(collar_zone * (1.0 - bowtie_zone * 0.95), 0.0, 1.0)
        suit_only = np.clip(suit_zone * (1.0 - white_shirt * 0.92) * (1.0 - bowtie_zone * 0.90), 0.0, 1.0)

        # Face + chin + neck + ear (excluding sleek jet-black hair & sculpted dark mustache!)
        face_zone = make_ellipse_mask(h, w, 0.46, 0.355, 0.165, 0.178, feather=0.18) * (1.0 - white_shirt * 0.85) * (1.0 - suit_only * 0.85)
        ear_zone = make_ellipse_mask(h, w, 0.645, 0.315, 0.052, 0.062, feather=0.28)
        hair_zone = make_poly_mask(
            h, w,
            [
                [(0.26, 0.06), (0.69, 0.06), (0.71, 0.31), (0.61, 0.28), (0.58, 0.21), (0.48, 0.17), (0.35, 0.18), (0.28, 0.25)],
            ],
            blur_px=10,
        ) * fg_mask
        mustache_zone = make_ellipse_mask(h, w, 0.435, 0.388, 0.085, 0.022, feather=0.35)
        brows_zone = np.clip(
            make_ellipse_mask(h, w, 0.365, 0.270, 0.055, 0.015, 0.40)
            + make_ellipse_mask(h, w, 0.515, 0.275, 0.062, 0.015, 0.40),
            0.0, 1.0,
        )
        skin_mask = np.clip(
            np.maximum(face_zone, ear_zone) * (1.0 - hair_zone * 0.92) * (1.0 - mustache_zone * 0.88) * (1.0 - brows_zone * 0.65),
            0.0, 1.0,
        ) * fg_mask

        # Paint Midnight-Indigo Tailored Suit
        apply_lab_zone_color(lab, suit_only, target_a=5.0, target_b=-22.0, chroma_strength=0.92, l_scale=1.08)
        # Dark Silk Bow Tie
        apply_lab_zone_color(lab, bowtie_zone, target_a=6.0, target_b=-16.0, chroma_strength=0.90, l_scale=0.88)
        # Lift White Shirt & Wing Collar crisply
        apply_lab_zone_color(lab, white_shirt, target_a=0.5, target_b=3.0, chroma_strength=0.85, l_gamma=0.62, l_scale=1.18, l_bias=18.0)
        # Glossy Jet-Black Combed Hair & Dark Mustache
        apply_lab_zone_color(lab, np.clip(hair_zone + mustache_zone + brows_zone * 0.7, 0, 1), target_a=0.5, target_b=-5.0, chroma_strength=0.85, l_scale=0.82)
        # Lift dark bronze face into Crisp Pale-Warm Central European Skin!
        apply_lab_zone_color(lab, skin_mask, target_a=10.0, target_b=15.0, chroma_strength=0.95, l_gamma=0.58, l_scale=1.18, l_bias=16.0)
        # Subtle cheek & lip warmth
        cheeks = (
            make_ellipse_mask(h, w, 0.36, 0.35, 0.05, 0.04, 0.55)
            + make_ellipse_mask(h, w, 0.53, 0.355, 0.055, 0.04, 0.55)
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=16.0, target_b=15.0, chroma_strength=0.42)
        lips = make_ellipse_mask(h, w, 0.435, 0.422, 0.055, 0.017, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=19.0, target_b=10.5, chroma_strength=0.55, l_scale=0.90)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.028, 0.014, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=0.5, target_b=1.0, chroma_strength=0.70, l_scale=1.05)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.011, 0.011, 0.35)
            apply_lab_zone_color(lab, iris_m, target_a=-2.0, target_b=-12.0, chroma_strength=0.85, l_scale=0.82)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (158, 102, 255), (72, 215, 245), rim_gain=0.58)
        return out, eyes

    elif sid == "einstein":
        # 17. Albert Einstein: warm weathered complexion with cheek warmth, luminous silver-white wild hair
        #     & mustache, rich warm espresso-brown tweed jacket & deep slate-blue shirt!
        eyes = [(0.50, 0.312), (0.642, 0.315)]
        # Keep jacket & slate-blue shirt STRICTLY below chin & throat (throat meets open collar around y=0.56!)
        jacket_zone = make_poly_mask(
            h, w,
            [[(0.05, 0.50), (0.36, 0.50), (0.45, 0.585), (0.62, 0.585), (0.68, 0.51), (0.95, 0.51), (0.95, 0.96), (0.05, 0.96)]],
            blur_px=10,
        ) * fg_mask
        shirt_zone = make_poly_mask(
            h, w, [[(0.41, 0.585), (0.64, 0.585), (0.67, 0.92), (0.48, 0.92), (0.42, 0.68)]], blur_px=9
        ) * jacket_zone
        tweed_only = np.clip(jacket_zone * (1.0 - shirt_zone * 0.90), 0.0, 1.0)

        # Face + full chin + throat skin (excluding wild silver hair cloud & thick silver-white mustache!)
        face_zone = make_ellipse_mask(h, w, 0.545, 0.385, 0.175, 0.205, feather=0.18) * (1.0 - jacket_zone * 0.88)
        mustache_zone = make_ellipse_mask(h, w, 0.578, 0.438, 0.095, 0.032, feather=0.32)
        hair_zone = make_poly_mask(
            h, w,
            [
                [(0.20, 0.07), (0.82, 0.07), (0.82, 0.44), (0.69, 0.43), (0.69, 0.23), (0.42, 0.21), (0.37, 0.43), (0.22, 0.44)],
            ],
            blur_px=12,
        ) * fg_mask
        skin_mask = np.clip(face_zone * (1.0 - hair_zone * 0.92) * (1.0 - mustache_zone * 0.92), 0.0, 1.0) * fg_mask

        # Rich warm espresso-brown tweed jacket
        apply_lab_zone_color(lab, tweed_only, target_a=10.5, target_b=20.0, chroma_strength=0.95, l_scale=0.98)
        # Deep slate-blue shirt & vest
        apply_lab_zone_color(lab, shirt_zone, target_a=-2.0, target_b=-18.0, chroma_strength=0.92, l_scale=1.02)
        # Luminous silver-white wild hair & mustache
        apply_lab_zone_color(lab, np.clip(hair_zone + mustache_zone, 0, 1), target_a=0.5, target_b=3.0, chroma_strength=0.85, l_scale=1.02)
        # Expressive warm weathered complexion + rosy cheek/nose warmth
        apply_lab_zone_color(lab, skin_mask, target_a=11.0, target_b=17.0, chroma_strength=0.94, l_scale=0.97)
        cheeks = (
            make_ellipse_mask(h, w, 0.46, 0.375, 0.06, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.65, 0.375, 0.05, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.585, 0.37, 0.035, 0.042, 0.55) * 0.6
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=17.0, target_b=16.5, chroma_strength=0.45)
        lips = make_ellipse_mask(h, w, 0.578, 0.468, 0.055, 0.016, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=19.0, target_b=11.5, chroma_strength=0.55, l_scale=0.94)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.030, 0.015, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=1.0, target_b=3.0, chroma_strength=0.75)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.012, 0.012, 0.35)
            apply_lab_zone_color(lab, iris_m, target_a=5.0, target_b=10.0, chroma_strength=0.85, l_scale=0.82)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (186, 118, 250), (242, 195, 102), rim_gain=0.48)
        return out, eyes

    elif sid == "ramanujan":
        # 18. Srinivasa Ramanujan: authentic warm deep South Asian amber-bronze skin tone,
        #     deep luminous dark eyes, sleek jet-black hair, tailored charcoal-indigo coat & crisp ivory collar!
        eyes = [(0.415, 0.315), (0.585, 0.315)]
        # Keep coat & ivory collar cleanly below chin & lower neck (neck meets collar around y=0.525!)
        coat_zone = make_poly_mask(
            h, w,
            [[(0.08, 0.51), (0.37, 0.51), (0.43, 0.555), (0.57, 0.555), (0.63, 0.51), (0.92, 0.51), (0.92, 0.96), (0.08, 0.96)]],
            blur_px=9,
        ) * fg_mask
        collar_zone = make_poly_mask(
            h, w, [[(0.37, 0.525), (0.63, 0.525), (0.60, 0.61), (0.50, 0.74), (0.40, 0.61)]], blur_px=7
        ) * smoothstep(85.0, 145.0, L_orig)
        coat_only = np.clip(coat_zone * (1.0 - collar_zone * 0.95), 0.0, 1.0)

        face_zone = make_ellipse_mask(h, w, 0.50, 0.375, 0.185, 0.195, feather=0.18) * (1.0 - coat_zone * 0.90)
        hair_zone = make_poly_mask(
            h, w,
            [[(0.28, 0.07), (0.72, 0.07), (0.72, 0.30), (0.64, 0.28), (0.61, 0.20), (0.39, 0.20), (0.35, 0.29), (0.28, 0.30)]],
            blur_px=10,
        ) * fg_mask
        brows_zone = np.clip(
            make_ellipse_mask(h, w, 0.415, 0.282, 0.06, 0.016, 0.4)
            + make_ellipse_mask(h, w, 0.585, 0.282, 0.06, 0.016, 0.4),
            0.0, 1.0,
        )
        skin_mask = np.clip(face_zone * (1.0 - hair_zone * 0.92) * (1.0 - brows_zone * 0.72), 0.0, 1.0) * fg_mask

        # Tailored Charcoal-Indigo Coat
        apply_lab_zone_color(lab, coat_only, target_a=3.5, target_b=-18.0, chroma_strength=0.92, l_scale=0.98)
        # Crisp Ivory Collar & Shirt
        apply_lab_zone_color(lab, collar_zone, target_a=1.5, target_b=7.5, chroma_strength=0.85, l_scale=1.05)
        # Sleek Jet-Black Hair & Dark Brows
        apply_lab_zone_color(lab, np.clip(hair_zone + brows_zone * 0.8, 0, 1), target_a=0.5, target_b=-4.0, chroma_strength=0.85, l_scale=0.72)
        # Authentic Warm Deep South Asian Amber-Bronze Skin Tone!
        apply_lab_zone_color(lab, skin_mask, target_a=14.0, target_b=24.5, chroma_strength=0.96, l_gamma=1.18, l_scale=0.84)
        # Warm terracotta cheek & lip richness
        cheeks = (
            make_ellipse_mask(h, w, 0.405, 0.375, 0.055, 0.045, 0.55)
            + make_ellipse_mask(h, w, 0.595, 0.375, 0.055, 0.045, 0.55)
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=18.5, target_b=23.0, chroma_strength=0.40)
        lips = make_ellipse_mask(h, w, 0.50, 0.435, 0.058, 0.020, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=21.0, target_b=15.0, chroma_strength=0.62, l_scale=0.88)

        # Clean luminous sclera + deep espresso dark eyes
        for ex, ey in eyes:
            sclera_m = make_ellipse_mask(h, w, ex, ey, 0.032, 0.015, 0.38) * smoothstep(130.0, 185.0, L_orig)
            apply_lab_zone_color(lab, sclera_m, target_a=0.5, target_b=2.5, chroma_strength=0.85, l_scale=1.12)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.014, 0.014, 0.35) * (1.0 - smoothstep(135.0, 185.0, L_orig))
            apply_lab_zone_color(lab, iris_m, target_a=3.0, target_b=6.0, chroma_strength=0.85, l_scale=0.68)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (248, 188, 72), (242, 162, 62), rim_gain=0.48)
        return out, eyes

    else:  # turing
        # 19. Alan Turing: natural youthful British complexion, warm medium-brown wavy 1940s hair,
        #     rich olive-brown tweed jacket, cream shirt & deep navy-teal tie!
        eyes = [(0.355, 0.308), (0.495, 0.310)]
        # Keep tweed coat, cream collar & teal tie STRICTLY below Turing's chin & throat (y >= 0.525!)
        coat_zone = make_poly_mask(
            h, w,
            [[(0.10, 0.515), (0.33, 0.515), (0.41, 0.555), (0.56, 0.545), (0.63, 0.505), (0.90, 0.505), (0.90, 0.96), (0.10, 0.96)]],
            blur_px=9,
        ) * fg_mask
        # Subtle warm cream shirt collar strictly below throat (gentle lift so no bright white stripe!)
        shirt_zone = make_poly_mask(
            h, w, [[(0.33, 0.535), (0.58, 0.525), (0.54, 0.62), (0.45, 0.67), (0.36, 0.63)]], blur_px=6
        ) * fg_mask
        # Deep navy-teal tie knot & blade (starts cleanly at collar knot y=0.585!)
        tie_zone = make_poly_mask(
            h, w, [[(0.395, 0.585), (0.475, 0.585), (0.485, 0.67), (0.455, 0.85), (0.38, 0.85), (0.38, 0.67)]], blur_px=5
        ) * fg_mask
        shirt_only = np.clip(shirt_zone * (1.0 - tie_zone * 0.95), 0.0, 1.0)
        tweed_only = np.clip(coat_zone * (1.0 - shirt_only * 0.92) * (1.0 - tie_zone * 0.92), 0.0, 1.0)

        face_zone = make_ellipse_mask(h, w, 0.46, 0.37, 0.175, 0.195, feather=0.18) * (1.0 - coat_zone * 0.90)
        ear_zone = make_ellipse_mask(h, w, 0.635, 0.34, 0.052, 0.062, feather=0.28)
        # Warm medium-brown 1940s wavy hair (distinct from marble face!)
        hair_zone = make_poly_mask(
            h, w,
            [[(0.26, 0.07), (0.68, 0.07), (0.69, 0.32), (0.59, 0.31), (0.56, 0.21), (0.44, 0.17), (0.33, 0.20), (0.28, 0.25)]],
            blur_px=10,
        ) * fg_mask
        brows_zone = np.clip(
            make_ellipse_mask(h, w, 0.355, 0.278, 0.055, 0.015, 0.4)
            + make_ellipse_mask(h, w, 0.495, 0.280, 0.06, 0.015, 0.4),
            0.0, 1.0,
        )
        skin_mask = np.clip(
            np.maximum(face_zone, ear_zone) * (1.0 - hair_zone * 0.92) * (1.0 - brows_zone * 0.65),
            0.0, 1.0,
        ) * fg_mask

        # Rich Olive-Brown Tweed Jacket
        apply_lab_zone_color(lab, tweed_only, target_a=3.5, target_b=19.0, chroma_strength=0.92, l_scale=1.00)
        # Cream Shirt Collar (gentle tasteful cream tone — never neon/blown white!)
        apply_lab_zone_color(lab, shirt_only, target_a=2.5, target_b=11.0, chroma_strength=0.85, l_gamma=0.80, l_scale=1.12, l_bias=10.0)
        # Deep Navy-Teal Tie
        apply_lab_zone_color(lab, tie_zone, target_a=-8.0, target_b=-17.0, chroma_strength=0.95, l_scale=0.95)
        # Warm Medium-Brown Wavy 1940s Hair (deepen marble-white hair naturally into rich chestnut-brown!)
        apply_lab_zone_color(lab, np.clip(hair_zone + brows_zone * 0.75, 0, 1), target_a=10.0, target_b=20.0, chroma_strength=0.95, l_gamma=1.35, l_scale=0.62)
        # Youthful British Complexion + cheeks + lips
        apply_lab_zone_color(lab, skin_mask, target_a=10.5, target_b=15.5, chroma_strength=0.94, l_scale=0.95)
        cheeks = (
            make_ellipse_mask(h, w, 0.355, 0.365, 0.05, 0.04, 0.55)
            + make_ellipse_mask(h, w, 0.515, 0.365, 0.055, 0.04, 0.55)
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=16.5, target_b=15.5, chroma_strength=0.44)
        lips = make_ellipse_mask(h, w, 0.422, 0.428, 0.056, 0.017, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=19.5, target_b=11.0, chroma_strength=0.56, l_scale=0.92)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.028, 0.014, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=0.5, target_b=2.0, chroma_strength=0.75)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.011, 0.011, 0.35)
            apply_lab_zone_color(lab, iris_m, target_a=-4.0, target_b=-11.0, chroma_strength=0.85, l_scale=0.84)

        out = apply_gallery_rim_light(lab_f_to_rgb(lab), alpha, (112, 224, 218), (195, 228, 232), rim_gain=0.48)
        return out, eyes


# ======================================================================================
# PART B: ULTRA-SHARP FULL-COLOR WIKIMEDIA PIPELINE (gauss, maxwell, curie, feynman)
# ======================================================================================

def run_u2net(rgb: np.ndarray, sess: ort.InferenceSession) -> np.ndarray:
    h, w, _ = rgb.shape
    inp = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose((inp - mean) / std, (2, 0, 1))[None, ...]
    pred = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0, 0]
    norm = (pred - float(pred.min())) / max(float(pred.max() - pred.min()), 1e-6)
    return cv2.resize(norm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def fast_grabcut(rgb: np.ndarray, bg_polys: list, pr_fg_polys: list, fg_polys: list) -> np.ndarray:
    h, w, _ = rgb.shape
    scale = min(1.0, 520.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[: max(3, int(sh * 0.02)), :] = cv2.GC_BGD
    gc_mask[: int(sh * 0.45), : max(3, int(sw * 0.03))] = cv2.GC_BGD
    gc_mask[: int(sh * 0.45), -max(3, int(sw * 0.03)) :] = cv2.GC_BGD

    def _fill(polys: list, val: int) -> None:
        for poly in polys:
            pts = np.array([[int(round(px * sw)), int(round(py * sh))] for px, py in poly], dtype=np.int32)
            cv2.fillPoly(gc_mask, [pts], val)

    _fill(bg_polys, cv2.GC_BGD)
    _fill(pr_fg_polys, cv2.GC_PR_FGD)
    _fill(fg_polys, cv2.GC_FGD)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc_mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg_small = ndimage.gaussian_filter(((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32), sigma=1.2)
    return cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def sculpt_classical_bust_mask(alpha: np.ndarray, cfg: dict) -> np.ndarray:
    h, w = alpha.shape
    ys, xs = np.where(alpha > 0.30)
    if len(ys) == 0:
        return alpha
    y_top, y_bot = int(ys.min()), int(ys.max())
    fg_h = max(y_bot - y_top, 1)
    cx = cfg.get("cx_norm", 0.5) * w

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy - y_top) / float(fg_h)
    bust_half_w = cfg.get("bust_half_w_ratio", 0.40) * fg_h
    shoulder_y = cfg.get("shoulder_y", 0.56)
    bottom_y = cfg.get("bottom_y", 0.97)
    bottom_half_w = cfg.get("bottom_half_w_ratio", 0.17) * fg_h

    t = np.clip((yn - shoulder_y) / max(bottom_y - shoulder_y, 0.05), 0.0, 1.0)
    allowed_hw = bust_half_w * (1.0 - np.power(t, 1.28)) + bottom_half_w * np.power(t, 1.28)
    if cfg.get("round_shoulder_cap"):
        cap_drop = np.clip(((shoulder_y + 0.05) - yn) / 0.14, 0.0, 1.0)
        allowed_hw = allowed_hw * (1.0 - 0.24 * cap_drop * cap_drop)

    dx = np.abs(xx - cx)
    edge_soft = max(w * 0.020, 11.0)
    horiz_keep = 1.0 - smoothstep(allowed_hw - edge_soft, allowed_hw + edge_soft * 0.35, dx)
    taper_active = smoothstep(cfg.get("taper_start", shoulder_y - 0.12), cfg.get("taper_end", shoulder_y + 0.01), yn)
    bust_env = (1.0 - taper_active) + taper_active * horiz_keep

    dx_n = np.clip(dx / max(bust_half_w, 1.0), 0.0, 1.4)
    curved_bot = bottom_y - 0.16 * np.power(dx_n, 1.75)
    vert_keep = 1.0 - smoothstep(curved_bot - 0.045, curved_bot + 0.012, yn)
    return np.clip(alpha * bust_env * vert_keep, 0.0, 1.0).astype(np.float32)


def add_3d_gallery_wrap(rgb: np.ndarray, alpha: np.ndarray, key_dir: tuple[float, float, float], cx_norm: float) -> np.ndarray:
    """Gentle 3D cylindrical studio wrap so 2D oil/studio portraits sit naturally in 3D WebGL space."""
    h, w, _ = rgb.shape
    sil = alpha > 0.15
    edt = ndimage.distance_transform_edt(sil).astype(np.float32)
    vol = np.power(edt / max(float(edt.max()), 1.0), 0.55)
    vol = ndimage.gaussian_filter(vol, sigma=7.5)
    vol /= max(float(vol[sil].max()), 1e-5)

    gx = ndimage.sobel(vol, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(vol, axis=0, mode="nearest") / 8.0
    nx, ny, nz = -gx * 24.0, gy * 24.0, np.ones_like(gx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx, ny, nz = nx * inv_l, ny * inv_l, nz * inv_l

    lx, ly, lz = key_dir
    ll = float(np.sqrt(lx * lx + ly * ly + lz * lz))
    ndotl = np.clip((nx * lx + ny * ly + nz * lz) / ll, 0.0, 1.0)

    # Gentle cylindrical edge darkening + subtle studio light modeling (preserves rich natural colors!)
    cyl_ao = 0.72 + 0.28 * np.power(np.clip(nz, 0.0, 1.0), 0.72)
    shade = cyl_ao * (0.82 + 0.22 * ndotl)

    lab = rgb_to_lab_f(rgb)
    lab[..., 0] = np.clip(lab[..., 0] * shade, 0.0, 242.0)
    return lab_f_to_rgb(lab)


def process_wiki_v3(sid: str, sess: ort.InferenceSession) -> tuple[np.ndarray, np.ndarray]:
    """Process one of the 4 Wikimedia Commons portraits into ultra-sharp full-color 1024x1280 bust."""
    if sid == "gauss":
        # Full-res 1639x2088 authentic FULL-COLOR 1840 Jensen oil painting!
        im = Image.open(WIKI_V3_DIR / "gauss_jensen_full.jpg").convert("RGB")
        w0, h0 = im.size
        im = im.crop((int(w0 * 0.02), int(h0 * 0.00), int(w0 * 0.98), int(h0 * 0.80)))
        im.thumbnail((1350, 1350), Image.Resampling.LANCZOS)
        rgb = np.array(im, dtype=np.uint8)
        h, w, _ = rgb.shape

        # Hybrid u2net + localized velvet cap & coat GrabCut
        alpha = run_u2net(rgb, sess)
        lab_e = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab_e[..., 0] = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(lab_e[..., 0])
        gc_fg = fast_grabcut(
            cv2.cvtColor(lab_e, cv2.COLOR_LAB2RGB),
            [[(0.0, 0.0), (0.24, 0.0), (0.20, 0.46), (0.0, 0.48)], [(0.64, 0.0), (1.0, 0.0), (1.0, 0.54), (0.66, 0.46)]],
            [[(0.22, 0.04), (0.62, 0.04), (0.66, 0.46), (0.96, 0.66), (0.98, 1.0), (0.02, 1.0), (0.04, 0.62), (0.24, 0.44)]],
            [[(0.30, 0.08), (0.58, 0.08), (0.61, 0.22), (0.60, 0.46), (0.82, 0.72), (0.86, 0.98), (0.14, 0.98), (0.20, 0.64), (0.31, 0.42), (0.27, 0.22)]],
        )
        zone = make_poly_mask(
            h, w,
            [[(0.20, 0.03), (0.64, 0.03), (0.64, 0.25), (0.20, 0.28)], [(0.02, 0.50), (0.98, 0.50), (0.98, 1.0), (0.02, 1.0)]],
            blur_px=6.0,
        )
        alpha = np.maximum(alpha, gc_fg * zone)
        fg_bin = ndimage.binary_fill_holes(alpha > 0.38)
        lbl, nl = ndimage.label(fg_bin)
        if nl > 1:
            fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(ndimage.sum(fg_bin, lbl, range(1, nl + 1)))) + 1))
        alpha = ndimage.gaussian_filter(np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0), sigma=1.15)
        alpha = sculpt_classical_bust_mask(alpha, {"cx_norm": 0.49, "shoulder_y": 0.52, "bottom_y": 0.97, "bust_half_w_ratio": 0.37, "bottom_half_w_ratio": 0.17})

        # Preserve authentic Jensen oil-painting full color, polish white balance + museum saturation + rich dark velvet coat!
        lab = rgb_to_lab_f(rgb)
        # Neutralize faint yellow-green oil varnish cast while keeping rich rosy skin & deep coat tones!
        lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * 1.15 + 1.5
        lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * 0.96 - 1.5
        # Slightly enrich deep navy-velvet scholar cap & deep coat folds
        cap_m = make_poly_mask(h, w, [[(0.24, 0.04), (0.62, 0.04), (0.61, 0.22), (0.25, 0.24)]], blur_px=8) * smoothstep(0.3, 0.7, alpha)
        apply_lab_zone_color(lab, cap_m, target_a=2.0, target_b=-12.0, chroma_strength=0.45, l_scale=0.92, preserve_existing_chroma=0.4)
        styled = lab_f_to_rgb(lab)
        styled = add_3d_gallery_wrap(styled, alpha, (-0.32, 0.34, 0.88), 0.49)
        styled = sharpen_museum_hd(styled, alpha, eye_centers=[(0.435, 0.285), (0.565, 0.280)], denoise_h=3.5, clahe_clip=1.45, unsharp_amount=1.25)
        styled = apply_gallery_rim_light(styled, alpha, (72, 136, 250), (240, 178, 76), rim_gain=0.52)
        return styled, alpha

    elif sid == "maxwell":
        # Ultra-sharp 819x1024 studio portrait upscaled cleanly + rich lifelike colorization matching Dickinson's oil painting!
        im = Image.open(WIKI_V3_DIR / "maxwell_studio.jpg").convert("RGB")
        # Clean LANCZOS upscale to 1120px height BEFORE sharpening/colorizing so beard & eye strands are ultra-crisp!
        im = im.resize((int(round(im.width * 1.35)), int(round(im.height * 1.35))), Image.Resampling.LANCZOS)
        rgb = np.array(im, dtype=np.uint8)
        h, w, _ = rgb.shape

        alpha = run_u2net(rgb, sess)
        body = make_poly_mask(h, w, [[(0.02, 0.74), (0.26, 0.66), (0.76, 0.66), (0.98, 0.76), (0.98, 1.0), (0.02, 1.0)]], blur_px=6)
        alpha = np.maximum(alpha, body)
        fg_bin = ndimage.binary_fill_holes(alpha > 0.38)
        lbl, nl = ndimage.label(fg_bin)
        if nl > 1:
            fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(ndimage.sum(fg_bin, lbl, range(1, nl + 1)))) + 1))
        alpha = ndimage.gaussian_filter(np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0), sigma=1.15)
        alpha = sculpt_classical_bust_mask(alpha, {"cx_norm": 0.49, "shoulder_y": 0.67, "bottom_y": 0.98, "bust_half_w_ratio": 0.45, "bottom_half_w_ratio": 0.19})

        # Full-color lifelike Scottish Victorian palette (inspired by Dickinson's Trinity College oil portrait!)
        lab = rgb_to_lab_f(rgb)
        L0 = lab[..., 0].copy()
        # Gently calibrate exposure so bright forehead never blows out while shadows stay velvety
        fg_b = alpha > 0.4
        p05, p97 = np.percentile(L0[fg_b], [4, 97])
        Ln = np.clip((L0 - float(p05)) / max(float(p97 - p05), 30.0), 0.0, 1.0)
        lab[..., 0] = np.clip(np.power(Ln, 0.94) * 214.0 + 10.0, 0.0, 232.0)
        lab[..., 1] = 128.0
        lab[..., 2] = 128.0

        eyes = [(0.425, 0.345), (0.615, 0.335)]
        fg_m = smoothstep(0.05, 0.35, alpha)

        # Coat & Victorian waistcoat (rich dark charcoal-teal/indigo Victorian wool)
        coat_zone = make_poly_mask(h, w, [[(0.0, 0.64), (1.0, 0.64), (1.0, 1.0), (0.0, 1.0)]], blur_px=12) * fg_m
        # Crisp white collar/shirt peeking under beard
        collar_zone = make_ellipse_mask(h, w, 0.37, 0.84, 0.10, 0.10, 0.35) * smoothstep(125.0, 185.0, lab[..., 0])
        # Full sculpted beard & wavy hair (warm chestnut-auburn brown with luminous silver streaks!)
        beard_zone = make_poly_mask(
            h, w,
            [
                [(0.22, 0.45), (0.42, 0.46), (0.56, 0.45), (0.74, 0.43), (0.88, 0.72), (0.76, 0.85), (0.48, 0.86), (0.28, 0.76)],
                [(0.12, 0.16), (0.34, 0.14), (0.34, 0.48), (0.14, 0.44)],
                [(0.64, 0.16), (0.80, 0.18), (0.78, 0.44), (0.66, 0.44)],
            ],
            blur_px=14,
        ) * fg_m
        # Face & noble forehead skin
        face_zone = make_ellipse_mask(h, w, 0.50, 0.31, 0.23, 0.21, feather=0.22) * (1.0 - beard_zone * 0.75) * fg_m

        coat_only = np.clip(coat_zone * (1.0 - beard_zone * 0.90) * (1.0 - collar_zone * 0.95), 0.0, 1.0)
        apply_lab_zone_color(lab, coat_only, target_a=-2.0, target_b=-14.0, chroma_strength=0.92, l_scale=0.88)
        apply_lab_zone_color(lab, collar_zone, target_a=1.0, target_b=5.0, chroma_strength=0.85, l_scale=1.02)

        # Warm chestnut-brown beard/hair in darker/mid strands, soft silver-ash on brightest strands!
        dark_beard = beard_zone * (1.0 - smoothstep(135.0, 195.0, lab[..., 0]))
        silver_beard = beard_zone * smoothstep(125.0, 190.0, lab[..., 0])
        apply_lab_zone_color(lab, dark_beard, target_a=10.5, target_b=19.5, chroma_strength=0.92, l_scale=0.94)
        apply_lab_zone_color(lab, silver_beard, target_a=3.5, target_b=9.0, chroma_strength=0.75)

        # Lifelike warm rosy Scottish skin + cheek/nose warmth
        apply_lab_zone_color(lab, face_zone, target_a=11.5, target_b=16.5, chroma_strength=0.95, l_scale=0.95)
        cheeks = (
            make_ellipse_mask(h, w, 0.39, 0.41, 0.075, 0.05, 0.55)
            + make_ellipse_mask(h, w, 0.63, 0.40, 0.065, 0.05, 0.55)
            + make_ellipse_mask(h, w, 0.54, 0.41, 0.04, 0.045, 0.55) * 0.5
        ) * face_zone
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=18.0, target_b=16.0, chroma_strength=0.45)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.036, 0.018, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=1.0, target_b=2.5, chroma_strength=0.75)
            iris_m = make_ellipse_mask(h, w, ex, ey, 0.015, 0.015, 0.35)
            apply_lab_zone_color(lab, iris_m, target_a=4.0, target_b=8.0, chroma_strength=0.80, l_scale=0.82)

        styled = add_3d_gallery_wrap(lab_f_to_rgb(lab), alpha, (0.34, 0.34, 0.88), 0.49)
        styled = sharpen_museum_hd(styled, alpha, eye_centers=eyes, denoise_h=3.0, clahe_clip=1.55, unsharp_amount=1.35)
        styled = apply_gallery_rim_light(styled, alpha, (58, 212, 238), (238, 190, 92), rim_gain=0.52)
        return styled, alpha

    elif sid == "curie":
        # ULTRA-SHARP FULL-COLOR MARIE CURIE:
        # Fuse the 1600x2201 high-res original's restored L* luminance with the authentic professional
        # hand-colorization of `curie_1920_color` (tuned to deep emerald-navy museum laboratory dress + natural rosy complexion)!
        im_hi = Image.open(WIKI_V3_DIR / "curie_1920_orig.jpg").convert("RGB")
        im_col = Image.open(WIKI_V3_DIR / "curie_1920_color.jpg").convert("RGB")

        # Crop both identically (note: orig has a thin dark frame border ~2-3%, check exact alignment via ECC / crop!)
        w0, h0 = im_hi.size
        im_hi = im_hi.crop((int(w0 * 0.045), int(h0 * 0.045), int(w0 * 0.955), int(h0 * 0.86)))
        wc, hc = im_col.size
        im_col = im_col.crop((int(wc * 0.02), int(hc * 0.02), int(wc * 0.98), int(hc * 0.86)))

        im_hi.thumbnail((1280, 1380), Image.Resampling.LANCZOS)
        rgb_hi = np.array(im_hi, dtype=np.uint8)
        h, w, _ = rgb_hi.shape
        rgb_col = np.array(im_col.resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)

        # Fine affine alignment of colorized photo onto high-res original using ECC on grayscale (0.2s) so lips/eyes align pixel-perfect!
        g_hi = cv2.cvtColor(rgb_hi, cv2.COLOR_RGB2GRAY)
        g_col = cv2.cvtColor(rgb_col, cv2.COLOR_RGB2GRAY)
        scale_ecc = 0.25
        sh, sw = int(h * scale_ecc), int(w * scale_ecc)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(
                cv2.resize(g_hi, (sw, sh)),
                cv2.resize(g_col, (sw, sh)),
                warp,
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4),
            )
            warp[0, 2] /= scale_ecc
            warp[1, 2] /= scale_ecc
            rgb_col_aligned = cv2.warpAffine(rgb_col, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            rgb_col_aligned = rgb_col

        # Segment clean head/wispy hair via u2net + recover full graceful laboratory dress shoulders
        alpha = run_u2net(rgb_hi, sess)
        body = make_poly_mask(h, w, [[(0.33, 0.63), (0.64, 0.61), (0.87, 0.74), (0.95, 1.0), (0.07, 1.0), (0.14, 0.74)]], blur_px=6)
        alpha = np.maximum(alpha, body)
        fg_bin = ndimage.binary_fill_holes(alpha > 0.38)
        lbl, nl = ndimage.label(fg_bin)
        if nl > 1:
            fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(ndimage.sum(fg_bin, lbl, range(1, nl + 1)))) + 1))
        alpha = ndimage.gaussian_filter(np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0), sigma=1.15)
        alpha = sculpt_classical_bust_mask(alpha, {"cx_norm": 0.48, "shoulder_y": 0.66, "bottom_y": 0.98, "bust_half_w_ratio": 0.41, "bottom_half_w_ratio": 0.17})

        # Fuse high-res restored luminance with aligned natural colorization!
        lab_hi = rgb_to_lab_f(rgb_hi)
        lab_col = rgb_to_lab_f(rgb_col_aligned)

        # Calibrate high-res L* gently so forehead isn't washed out & eyes/hair have dramatic crisp micro-contrast!
        L0 = lab_hi[..., 0]
        fg_b = alpha > 0.4
        p04, p98 = np.percentile(L0[fg_b], [4, 98])
        Ln = np.clip((L0 - float(p04)) / max(float(p98 - p04), 30.0), 0.0, 1.0)
        # Soft highlight rolloff on bright forehead + rich tonal body
        Ln_cal = np.power(Ln, 0.96)
        Ln_cal = Ln_cal / (1.0 + 0.15 * np.power(Ln_cal, 3.0)) * 1.14
        lab_fused = np.empty_like(lab_hi)
        lab_fused[..., 0] = np.clip(Ln_cal * 212.0 + 8.0, 0.0, 226.0)
        # Smooth chrominance slightly so zero low-res JPEG color blotches transfer over
        lab_fused[..., 1] = ndimage.gaussian_filter(lab_col[..., 1], sigma=2.2)
        lab_fused[..., 2] = ndimage.gaussian_filter(lab_col[..., 2], sigma=2.2)

        # Refine palette to pure luxury museum harmony:
        #   - Soften any garish orange-red tint on face into delicate warm luminous ivory-rose complexion
        #   - Shift her navy coat gently toward deep emerald-navy laboratory dress
        #   - Tone down bright red checkerboard collar slightly into refined antique burgundy-cream silk!
        fg_m = smoothstep(0.05, 0.35, alpha)
        dress_zone = make_poly_mask(h, w, [[(0.05, 0.62), (0.95, 0.62), (0.95, 1.0), (0.05, 1.0)]], blur_px=12) * fg_m
        collar_zone = make_poly_mask(h, w, [[(0.34, 0.63), (0.64, 0.61), (0.58, 0.94), (0.39, 0.94)]], blur_px=9) * dress_zone
        dress_only = np.clip(dress_zone * (1.0 - collar_zone * 0.85), 0.0, 1.0)
        face_zone = make_ellipse_mask(h, w, 0.47, 0.41, 0.22, 0.22, feather=0.22) * (1.0 - dress_zone * 0.90) * fg_m
        hair_zone = make_poly_mask(
            h, w, [[(0.18, 0.05), (0.78, 0.05), (0.80, 0.46), (0.66, 0.45), (0.64, 0.25), (0.32, 0.26), (0.28, 0.45), (0.18, 0.44)]], blur_px=12
        ) * fg_m

        # Deep emerald-navy laboratory dress
        apply_lab_zone_color(lab_fused, dress_only, target_a=-7.5, target_b=-14.0, chroma_strength=0.72, l_scale=0.95, preserve_existing_chroma=0.35)
        # Refined subtle antique silk collar (less neon red, richer museum harmony)
        apply_lab_zone_color(lab_fused, collar_zone, target_a=9.0, target_b=8.0, chroma_strength=0.55, preserve_existing_chroma=0.45)
        # Warm ash-brown & silver-streaked upswept wavy hair
        apply_lab_zone_color(lab_fused, hair_zone, target_a=2.5, target_b=7.5, chroma_strength=0.65, preserve_existing_chroma=0.40)
        # Balanced warm luminous fair complexion (tames excess yellow/orange from web colorizer!)
        apply_lab_zone_color(lab_fused, face_zone, target_a=10.0, target_b=13.5, chroma_strength=0.42, preserve_existing_chroma=0.55)

        eyes = [(0.355, 0.405), (0.525, 0.395)]
        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.032, 0.016, 0.4)
            apply_lab_zone_color(lab_fused, eye_m, target_a=1.0, target_b=2.0, chroma_strength=0.70)

        styled = add_3d_gallery_wrap(lab_f_to_rgb(lab_fused), alpha, (-0.36, 0.34, 0.86), 0.48)
        # Aggressive clean detail restoration for Curie's eyes, eyelashes & wispy hair waves (NO blurry smoothing!)
        styled = sharpen_museum_hd(styled, alpha, eye_centers=eyes, denoise_h=3.2, clahe_clip=1.65, unsharp_amount=1.45)
        styled = apply_gallery_rim_light(styled, alpha, (56, 226, 178), (112, 224, 240), rim_gain=0.52)
        return styled, alpha

    else:  # feynman
        # Full-res 1364x1366 lossless PNG — crisp eyes, joyful smile, rich full-color restoration + smooth rounded bust shoulders!
        im = Image.open(WIKI_V3_DIR / "feynman_1959_full.png").convert("RGB")
        w0, h0 = im.size
        im = im.crop((int(w0 * 0.26), int(h0 * 0.01), int(w0 * 0.99), int(h0 * 0.81)))
        im = im.resize((int(round(im.width * 1.15)), int(round(im.height * 1.15))), Image.Resampling.LANCZOS)
        rgb = np.array(im, dtype=np.uint8)
        h, w, _ = rgb.shape

        alpha = run_u2net(rgb, sess)
        # Restore dark combed hair crown cleanly against dark blackboard
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist_e = np.sqrt(((xx / w - 0.465) / 0.145) ** 2 + ((yy / h - 0.135) / 0.085) ** 2)
        crown_soft = 1.0 - smoothstep(0.86, 1.04, dist_e)
        lum_raw = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        alpha = np.maximum(alpha, crown_soft * (0.25 + 0.75 * (1.0 - smoothstep(135.0, 185.0, lum_raw))))

        fg_bin = ndimage.binary_fill_holes(alpha > 0.38)
        lbl, nl = ndimage.label(fg_bin)
        if nl > 1:
            fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(ndimage.sum(fg_bin, lbl, range(1, nl + 1)))) + 1))
        alpha = ndimage.gaussian_filter(np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0), sigma=1.15)
        alpha = sculpt_classical_bust_mask(
            alpha,
            {
                "cx_norm": 0.455,
                "shoulder_y": 0.45,
                "taper_start": 0.32,
                "taper_end": 0.41,
                "bottom_y": 0.96,
                "bust_half_w_ratio": 0.33,
                "bottom_half_w_ratio": 0.16,
                "round_shoulder_cap": True,
            },
        )

        # Full-color lifelike mid-century studio portrait grading (warm American skin, dark brown wavy hair,
        # crisp white shirt collar, deep burgundy-navy silk tie, rich warm slate-amber wool jacket!)
        lab = rgb_to_lab_f(rgb)
        L0 = lab[..., 0].copy()
        fg_b = alpha > 0.4
        # Smooth flash highlight recovery on bright forehead/cheeks so skin looks naturally modeled!
        p04, p98 = np.percentile(L0[fg_b], [4, 98])
        Ln = np.clip((L0 - float(p04)) / max(float(p98 - p04), 30.0), 0.0, 1.0)
        Ln = np.power(Ln, 1.04)
        Ln = Ln / (1.0 + 0.22 * np.power(Ln, 2.8)) * 1.19
        lab[..., 0] = np.clip(Ln * 212.0 + 10.0, 0.0, 224.0)
        lab[..., 1] = 128.0
        lab[..., 2] = 128.0

        eyes = [(0.39, 0.268), (0.51, 0.260)]
        fg_m = smoothstep(0.05, 0.35, alpha)

        # Jacket vs Shirt vs Tie vs Face vs Hair
        jacket_zone = make_poly_mask(h, w, [[(0.05, 0.42), (0.95, 0.42), (0.95, 1.0), (0.05, 1.0)]], blur_px=10) * fg_m
        shirt_zone = make_poly_mask(
            h, w, [[(0.36, 0.42), (0.61, 0.40), (0.56, 0.60), (0.48, 0.88), (0.37, 0.84), (0.36, 0.56)]], blur_px=7
        ) * smoothstep(95.0, 165.0, L0)
        tie_zone = make_poly_mask(
            h, w, [[(0.42, 0.49), (0.51, 0.49), (0.50, 0.62), (0.46, 0.96), (0.37, 0.96), (0.40, 0.62)]], blur_px=5
        ) * (1.0 - smoothstep(80.0, 145.0, L0))
        jacket_only = np.clip(jacket_zone * (1.0 - shirt_zone * 0.95) * (1.0 - tie_zone * 0.95), 0.0, 1.0)

        # Gently soften high-frequency houndstooth dot pattern ONLY inside jacket while keeping lapels razor-sharp!
        L_j_smooth = cv2.bilateralFilter(np.clip(lab[..., 0], 0, 255).astype(np.uint8), d=9, sigmaColor=30, sigmaSpace=18).astype(np.float32)
        lab[..., 0] = lab[..., 0] * (1.0 - jacket_only * 0.55) + L_j_smooth * (jacket_only * 0.55)

        face_zone = make_ellipse_mask(h, w, 0.465, 0.298, 0.148, 0.175, feather=0.18) * (1.0 - shirt_zone * 0.90) * (1.0 - jacket_only * 0.88) * fg_m
        hair_zone = make_poly_mask(
            h, w,
            [[(0.29, 0.05), (0.62, 0.05), (0.63, 0.27), (0.56, 0.24), (0.53, 0.14), (0.38, 0.14), (0.34, 0.22), (0.29, 0.22)]],
            blur_px=8,
        ) * fg_m
        skin_mask = np.clip(face_zone * (1.0 - hair_zone * 0.90), 0.0, 1.0)

        # Rich Slate-Amber Mid-Century Wool Jacket (deepened slightly so it looks sculptural & grounded!)
        apply_lab_zone_color(lab, jacket_only, target_a=7.0, target_b=17.5, chroma_strength=0.92, l_gamma=1.18, l_scale=0.78)
        # Crisp White Shirt Collar
        apply_lab_zone_color(lab, shirt_zone, target_a=0.5, target_b=3.5, chroma_strength=0.85, l_scale=1.02)
        # Rich Deep Burgundy-Navy Silk Tie
        apply_lab_zone_color(lab, tie_zone, target_a=12.0, target_b=-10.0, chroma_strength=0.90, l_scale=0.92)
        # Rich Dark Chestnut-Brown Wavy Hair
        apply_lab_zone_color(lab, hair_zone, target_a=7.5, target_b=13.5, chroma_strength=0.90, l_scale=0.88)
        # Warm Lively American Complexion + rosy cheeks + warm charismatic smile!
        apply_lab_zone_color(lab, skin_mask, target_a=12.0, target_b=17.5, chroma_strength=0.95, l_scale=0.92)
        cheeks = (
            make_ellipse_mask(h, w, 0.39, 0.32, 0.05, 0.038, 0.55)
            + make_ellipse_mask(h, w, 0.525, 0.315, 0.05, 0.038, 0.55)
        ) * skin_mask
        apply_lab_zone_color(lab, np.clip(cheeks, 0, 1), target_a=18.5, target_b=16.5, chroma_strength=0.45)
        lips = make_ellipse_mask(h, w, 0.455, 0.362, 0.055, 0.018, 0.45) * skin_mask
        apply_lab_zone_color(lab, lips, target_a=20.0, target_b=11.0, chroma_strength=0.55, l_scale=0.94)

        for ex, ey in eyes:
            eye_m = make_ellipse_mask(h, w, ex, ey, 0.028, 0.013, 0.4)
            apply_lab_zone_color(lab, eye_m, target_a=1.0, target_b=2.0, chroma_strength=0.75)

        styled = add_3d_gallery_wrap(lab_f_to_rgb(lab), alpha, (-0.36, 0.34, 0.86), 0.455)
        styled = sharpen_museum_hd(styled, alpha, eye_centers=eyes, denoise_h=4.6, clahe_clip=1.45, unsharp_amount=1.25)
        styled = apply_gallery_rim_light(styled, alpha, (245, 136, 82), (242, 198, 112), rim_gain=0.52)
        return styled, alpha


def save_outputs(sid: str, rgb: np.ndarray, alpha: np.ndarray) -> None:
    framed_rgb, framed_alpha = frame_to_canvas_hd(rgb, alpha, RGBA_SIZE)
    rgba = np.dstack([framed_rgb, np.clip(np.round(framed_alpha * 255.0), 0, 255).astype(np.uint8)])
    depth_u8, normal_u8 = compute_depth_and_normal_hd(framed_rgb, framed_alpha, MAP_SIZE)

    p_c = OUT_DIR / f"{sid}.png"
    p_d = OUT_DIR / f"{sid}_depth.png"
    p_n = OUT_DIR / f"{sid}_normal.png"
    Image.fromarray(rgba, "RGBA").save(p_c, format="PNG", optimize=True)
    Image.fromarray(depth_u8, "L").save(p_d, format="PNG", optimize=True)
    Image.fromarray(normal_u8, "RGB").save(p_n, format="PNG", optimize=True)

    # Check saturation & exposure metrics
    a_b = framed_alpha > 0.78
    hsv = cv2.cvtColor(framed_rgb, cv2.COLOR_RGB2HSV)
    sat_med = float(np.median(hsv[..., 1][a_b]))
    cov = float((framed_alpha > 0.5).mean() * 100.0)
    b_max = float(max(framed_alpha[0, :].max(), framed_alpha[-1, :].max(), framed_alpha[:, 0].max(), framed_alpha[:, -1].max()))
    print(
        f"[OK-V3] {sid:10s} | RGBA {p_c.stat().st_size:>9,}B ({RGBA_SIZE[0]}x{RGBA_SIZE[1]}) "
        f"D/N {MAP_SIZE[0]}x{MAP_SIZE[1]} | cov={cov:4.1f}% borderA={b_max:.3f} satMed={sat_med:4.1f}"
    )


def main() -> None:
    ai_files = {
        "laplace": AI_DIR / "pierre_simon_laplace_bust_1796753013903.jpg",
        "faraday": AI_DIR / "faraday_bust_sculpture_1796753012562.jpg",
        "tesla": AI_DIR / "nikola_tesla_sculptural_bust_1796753015497.jpg",
        "einstein": AI_DIR / "einstein_bust_sculpture_1796753013025.jpg",
        "ramanujan": AI_DIR / "srinivasa_ramanujan_bust_1796753015947.jpg",
        "turing": AI_DIR / "alan_turing_bust_1796753022852.jpg",
    }

    print("=== Processing 6 High-Res AI Sculpted Busts (V3 1024x1280 Colorized HD) ===")
    for sid, path in ai_files.items():
        im = Image.open(path).convert("RGB")
        # Clean Lanczos oversample to ~1150x1536 before sharpening/colorizing for ultra-crisp 1024x1280 output!
        im = im.resize((int(round(im.width * 1.25)), int(round(im.height * 1.25))), Image.Resampling.LANCZOS)
        rgb = np.array(im, dtype=np.uint8)
        alpha = extract_ai_alpha(rgb)
        colored, eyes = colorize_ai_bust(sid, rgb, alpha)
        sharp = sharpen_museum_hd(colored, alpha, eye_centers=eyes, denoise_h=0.0, clahe_clip=1.45, unsharp_amount=1.22)
        save_outputs(sid, sharp, alpha)

    print("=== Processing 4 Wikimedia Commons Full-Color HD Busts (V3 1024x1280) ===")
    sess = ort.InferenceSession(str(U2NET_PATH), providers=["CPUExecutionProvider"])
    for sid in ("gauss", "maxwell", "curie", "feynman"):
        styled, alpha = process_wiki_v3(sid, sess)
        save_outputs(sid, styled, alpha)


if __name__ == "__main__":
    main()
