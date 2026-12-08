"""Fix distinctness of ancient & golden-age scholar portraits: euclid, archimedes, haytham.

Replaces ONLY the 9 files for `euclid`, `archimedes`, and `haytham` in
`C:/Projeler/evreni-kodlayan-zihinler/public/portraits/`:
  - `<id>.png`        : 1024x1280 ultra-sharp full-color RGBA bust (borderA=0, feathered + arched bottom fade)
  - `<id>_depth.png`  : 768x960 8-bit grayscale volumetric depth map (68% EDT volume + 32% luminance relief)
  - `<id>_normal.png` : 768x960 RGB OpenGL/Three.js tangent-space Sobel normal map

Sources (Wikimedia Commons public-domain historical artworks):
  - euclid     : Justus van Gent (1474), *Euclid* (`File:Euklid.jpg`)
  - archimedes : Giuseppe Nogari (18th c.), *Archimedes* (`File:Giuseppe Nogari (attrib.) - Archimedes.jpg`)
  - haytham    : Historical portrait of Ibn al-Haytham (`File:Ibn Al-Haytham portrait.jpg`),
                 restored from crisp line engraving to continuous-tone full-color museum chiaroscuro.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from scipy import ndimage

OUT_DIR = Path(r"C:\Projeler\evreni-kodlayan-zihinler\public\portraits")
U2NET_PATH = Path(r"C:\Users\VICTUS\.rembg\models\u2net\u2net.onnx")

RGBA_SIZE = (1024, 1280)
MAP_SIZE = (768, 960)

ALLOWED_IDS = ("euclid", "archimedes", "haytham")

WIKI_SOURCES = {
    "euclid": (
        "euclid_gent_euklid1.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/9/9e/Euklid.jpg",
    ),
    "archimedes": (
        "archimedes_nogari_2938.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/2/25/Giuseppe_Nogari_%28attrib.%29_-_Archimedes.jpg",
    ),
    "haytham": (
        "haytham_portrait_990.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/a/a3/Ibn_Al-Haytham_portrait.jpg",
    ),
}

UA_HEADERS = {
    "User-Agent": "EvreniKodlayanZihinler/1.0 (https://github.com/evreni-kodlayan-zihinler; educational)"
}


def smoothstep(e0: float | np.ndarray, e1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_ellipse_mask(
    h: int,
    w: int,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    feather: float = 0.28,
    angle_deg: float = 0.0,
) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx / float(w) - cx
    dy = yy / float(h) - cy
    if angle_deg != 0.0:
        rad = np.deg2rad(angle_deg)
        ca, sa = np.cos(rad), np.sin(rad)
        dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca
    d = np.sqrt((dx / max(rx, 1e-4)) ** 2 + (dy / max(ry, 1e-4)) ** 2)
    return (1.0 - smoothstep(1.0 - feather, 1.0 + feather, d)).astype(np.float32)


def make_poly_mask(
    h: int, w: int, polys: list[list[tuple[float, float]]], blur_px: float = 12.0
) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in polys:
        pts = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in poly], dtype=np.int32
        )
        cv2.fillPoly(m, [pts], 255)
    f = m.astype(np.float32) / 255.0
    if blur_px > 0:
        f = ndimage.gaussian_filter(f, sigma=blur_px)
    return np.clip(f, 0.0, 1.0)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16, eps: float = 0.004) -> np.ndarray:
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


def rgb_to_lab_f(rgb: np.ndarray) -> np.ndarray:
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
    m = np.clip(mask, 0.0, 1.0)
    if float(m.max()) < 1e-4:
        return

    L = lab[..., 0]
    if l_gamma != 1.0 or l_scale != 1.0 or l_bias != 0.0:
        Ln = np.clip(L / 255.0, 0.0, 1.0)
        L_new = np.clip(np.power(Ln, l_gamma) * 255.0 * l_scale + l_bias, 0.0, 255.0)
        L = L * (1.0 - m) + L_new * m
        lab[..., 0] = L

    Ln = np.clip(L / 255.0, 0.0, 1.0)
    chroma_env = smoothstep(0.03, 0.20, Ln) * (1.0 - 0.50 * smoothstep(0.78, 0.99, Ln))
    w = m * chroma_strength * chroma_env

    shadow_cool = 1.0 - smoothstep(0.14, 0.42, Ln)
    eff_a = 128.0 + target_a * (1.0 - 0.20 * shadow_cool)
    eff_b = 128.0 + target_b * (1.0 - 0.22 * shadow_cool)

    if preserve_existing_chroma > 0:
        keep = preserve_existing_chroma
        new_a = lab[..., 1] * keep + eff_a * (1.0 - keep)
        new_b = lab[..., 2] * keep + eff_b * (1.0 - keep)
    else:
        new_a = eff_a
        new_b = eff_b

    lab[..., 1] = lab[..., 1] * (1.0 - w) + new_a * w
    lab[..., 2] = lab[..., 2] * (1.0 - w) + new_b * w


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
    scale = min(1.0, 560.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[: max(3, int(sh * 0.015)), :] = cv2.GC_BGD

    def _fill(polys: list, val: int) -> None:
        for poly in polys:
            pts = np.array(
                [[int(round(px * sw)), int(round(py * sh))] for px, py in poly], dtype=np.int32
            )
            cv2.fillPoly(gc_mask, [pts], val)

    _fill(bg_polys, cv2.GC_BGD)
    _fill(pr_fg_polys, cv2.GC_PR_FGD)
    _fill(fg_polys, cv2.GC_FGD)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc_mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    fg_small = ndimage.gaussian_filter(
        ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32), sigma=1.1
    )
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
    bust_half_w = cfg.get("bust_half_w_ratio", 0.42) * fg_h
    shoulder_y = cfg.get("shoulder_y", 0.56)
    bottom_y = cfg.get("bottom_y", 0.97)
    bottom_half_w = cfg.get("bottom_half_w_ratio", 0.18) * fg_h

    t = np.clip((yn - shoulder_y) / max(bottom_y - shoulder_y, 0.05), 0.0, 1.0)
    allowed_hw = bust_half_w * (1.0 - np.power(t, 1.28)) + bottom_half_w * np.power(t, 1.28)
    if cfg.get("round_shoulder_cap"):
        cap_drop = np.clip(((shoulder_y + 0.06) - yn) / 0.16, 0.0, 1.0)
        allowed_hw = allowed_hw * (1.0 - 0.22 * cap_drop * cap_drop)

    dx = np.abs(xx - cx)
    edge_soft = max(w * 0.022, 12.0)
    horiz_keep = 1.0 - smoothstep(allowed_hw - edge_soft, allowed_hw + edge_soft * 0.35, dx)
    taper_active = smoothstep(
        cfg.get("taper_start", shoulder_y - 0.12), cfg.get("taper_end", shoulder_y + 0.01), yn
    )
    bust_env = (1.0 - taper_active) + taper_active * horiz_keep

    dx_n = np.clip(dx / max(bust_half_w, 1.0), 0.0, 1.4)
    curved_bot = bottom_y - cfg.get("arch_depth", 0.16) * np.power(dx_n, 1.75)
    vert_keep = 1.0 - smoothstep(curved_bot - 0.048, curved_bot + 0.014, yn)
    return np.clip(alpha * bust_env * vert_keep, 0.0, 1.0).astype(np.float32)


def add_3d_gallery_wrap(
    rgb: np.ndarray, alpha: np.ndarray, key_dir: tuple[float, float, float], strength: float = 1.0
) -> np.ndarray:
    sil = alpha > 0.15
    if not np.any(sil):
        return rgb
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

    cyl_ao = (1.0 - 0.24 * strength) + (0.24 * strength) * np.power(np.clip(nz, 0.0, 1.0), 0.72)
    shade = cyl_ao * ((1.0 - 0.14 * strength) + (0.18 * strength) * ndotl)

    lab = rgb_to_lab_f(rgb)
    lab[..., 0] = np.clip(lab[..., 0] * shade, 0.0, 236.0)
    return lab_f_to_rgb(lab)


def sharpen_museum_hd(
    rgb: np.ndarray,
    alpha: np.ndarray,
    eye_centers: list[tuple[float, float]] | None = None,
    denoise_h: float = 0.0,
    clahe_clip: float = 1.4,
    unsharp_amount: float = 1.10,
) -> np.ndarray:
    h, w, _ = rgb.shape
    lab = rgb_to_lab_f(rgb)
    L = lab[..., 0]

    if denoise_h > 0:
        L_u8 = np.clip(L, 0, 255).astype(np.uint8)
        L = cv2.fastNlMeansDenoising(
            L_u8, None, h=denoise_h, templateWindowSize=7, searchWindowSize=21
        ).astype(np.float32)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    L_clahe = clahe.apply(np.clip(L, 0, 255).astype(np.uint8)).astype(np.float32)
    L = 0.72 * L + 0.28 * L_clahe

    blur_fine = ndimage.gaussian_filter(L, sigma=1.05)
    blur_med = ndimage.gaussian_filter(L, sigma=2.6)
    detail_fine = np.clip((L - blur_fine) * unsharp_amount, -20.0, 20.0)
    detail_med = np.clip((L - blur_med) * 0.24, -12.0, 12.0)

    inner_safe = smoothstep(0.68, 0.96, alpha)
    L_sharp = L + (detail_fine + detail_med) * inner_safe

    if eye_centers:
        eye_boost = np.zeros((h, w), dtype=np.float32)
        for ex, ey in eye_centers:
            eye_boost = np.maximum(
                eye_boost, make_ellipse_mask(h, w, ex, ey, 0.055, 0.032, feather=0.45)
            )
        blur_eye = ndimage.gaussian_filter(L, sigma=0.85)
        L_sharp += np.clip((L - blur_eye) * 0.65, -18.0, 18.0) * eye_boost * inner_safe

    lab[..., 0] = np.clip(L_sharp, 0.0, 240.0)
    return lab_f_to_rgb(lab)


def apply_gallery_rim_light(
    rgb: np.ndarray,
    alpha: np.ndarray,
    rim_left: tuple[int, int, int],
    rim_right: tuple[int, int, int],
    rim_gain: float = 0.45,
) -> np.ndarray:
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
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + (gy * 24.0) ** 2 + nz * nz + 1e-8)
    nx *= inv_l
    nz *= inv_l

    fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 1.55)
    edge_band = np.exp(-((edt - 7.0) / 22.0) ** 2) * (alpha > 0.08)
    rim = np.clip(0.45 * fresnel + 0.60 * edge_band * (0.30 + 0.70 * fresnel), 0.0, 1.0)

    l_rim = rim * np.clip(-nx * 1.6, 0.0, 1.0)
    r_rim = rim * np.clip(nx * 1.6, 0.0, 1.0)

    out = rgb.astype(np.float32)
    out += (
        l_rim[..., None] * np.array(rim_left, dtype=np.float32)
        + r_rim[..., None] * np.array(rim_right, dtype=np.float32)
    ) * rim_gain
    return np.clip(out, 0, 255).astype(np.uint8)


def frame_to_canvas_hd(
    rgb: np.ndarray, alpha: np.ndarray, size: tuple[int, int] = RGBA_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    tw, th = size
    ys, xs = np.where(alpha > 0.12)
    if len(ys) == 0:
        raise ValueError("Empty foreground alpha mask!")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0

    max_w = tw * 0.835
    max_h = th * 0.855
    scale = min(max_w / max(bw, 1), max_h / max(bh, 1))
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))

    crop_rgb = Image.fromarray(rgb[y0:y1, x0:x1], "RGB").resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    crop_a = Image.fromarray(
        np.clip(alpha[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8), "L"
    ).resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    canvas_a = np.zeros((th, tw), dtype=np.float32)

    paste_x = (tw - new_w) // 2
    top_margin = max(int(th * 0.068), int((th - new_h) * 0.46))
    paste_y = max(int(th * 0.055), min(top_margin, th - new_h - int(th * 0.03)))

    end_y = min(th, paste_y + new_h)
    end_x = min(tw, paste_x + new_w)
    canvas_rgb[paste_y:end_y, paste_x:end_x] = np.array(crop_rgb)[: end_y - paste_y, : end_x - paste_x]
    canvas_a[paste_y:end_y, paste_x:end_x] = (
        np.array(crop_a, dtype=np.float32)[: end_y - paste_y, : end_x - paste_x] / 255.0
    )

    # Graceful arched bottom ~12.5% chest fade
    y_coords = np.arange(th, dtype=np.float32)[:, None]
    x_coords = np.arange(tw, dtype=np.float32)[None, :]
    x_centered = (x_coords - tw * 0.5) / (tw * 0.5)
    bust_span = float(max(end_y - paste_y, int(th * 0.5)))
    arch_offset = (x_centered * x_centered) * (bust_span * 0.042)
    fade_end = float(min(end_y, th - 6)) - arch_offset
    fade_start = fade_end - (bust_span * 0.125)
    bottom_fade = 1.0 - smoothstep(0.0, 1.0, (y_coords - fade_start) / np.maximum(fade_end - fade_start, 1.0))
    canvas_a *= bottom_fade

    # Strict zero-alpha border on all 4 edges (borderA == 0 guaranteed)
    edge_mask = (
        smoothstep(8.0, 20.0, x_coords)
        * smoothstep(8.0, 20.0, (tw - 1) - x_coords)
        * smoothstep(8.0, 20.0, y_coords)
        * smoothstep(8.0, 20.0, (th - 1) - y_coords)
    )
    canvas_a = np.clip(canvas_a * edge_mask, 0.0, 1.0)
    canvas_a[0, :] = 0.0
    canvas_a[-1, :] = 0.0
    canvas_a[:, 0] = 0.0
    canvas_a[:, -1] = 0.0

    # Alpha-bleed RGB decontamination (prevents dark/bright halo during WebGL linear filtering)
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
    mw, mh = map_size
    rgb_small = (
        np.array(Image.fromarray(rgba_rgb, "RGB").resize(map_size, Image.Resampling.LANCZOS), dtype=np.float32)
        / 255.0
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

    # 1. 68% EDT convex silhouette volume
    edt = ndimage.distance_transform_edt(sil_mask).astype(np.float32)
    edt_norm = edt / max(float(edt.max()), 1.0)
    volume = np.power(edt_norm, 0.55)
    volume = ndimage.gaussian_filter(volume, sigma=5.8)
    volume = np.clip(volume / max(float(volume[sil_mask].max()), 1e-5), 0.0, 1.0)

    # 2. 32% softly blurred interior luminance relief
    lum = 0.2126 * rgb_small[..., 0] + 0.7152 * rgb_small[..., 1] + 0.0722 * rgb_small[..., 2]
    fg_vals = lum[alpha_small > 0.35]
    if len(fg_vals) > 0:
        lo, hi = np.percentile(fg_vals, [3, 98])
        lum_norm = np.clip((lum - float(lo)) / max(float(hi - lo), 0.05), 0.0, 1.0)
    else:
        lum_norm = lum

    lum_lifted = 0.24 + 0.76 * lum_norm
    blurred_lum = ndimage.gaussian_filter(lum_lifted, sigma=3.4)

    depth_raw = 0.68 * volume + 0.32 * blurred_lum
    depth_smooth = ndimage.gaussian_filter(depth_raw, sigma=4.8)

    alpha_depth_mask = np.power(np.clip(alpha_small, 0.0, 1.0), 0.85)
    depth_final = depth_smooth * alpha_depth_mask
    depth_final = np.clip(depth_final / max(float(depth_final.max()), 1e-5) * 0.96, 0.0, 1.0)
    depth_u8 = np.clip(np.round(depth_final * 255.0), 0, 255).astype(np.uint8)

    # 3. OpenGL/Three.js tangent-space Sobel normal map (flat 128,128,255 outside bust alpha)
    micro_lum = ndimage.gaussian_filter(lum_norm, sigma=1.35) * alpha_depth_mask
    normal_field = 0.75 * depth_final + 0.25 * micro_lum
    normal_field = ndimage.gaussian_filter(normal_field, sigma=1.4)

    dx = ndimage.sobel(normal_field, axis=1, mode="nearest") / 8.0
    dy = ndimage.sobel(normal_field, axis=0, mode="nearest") / 8.0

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

    normal_rgb = np.stack(
        [(nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0], axis=-1
    )
    normal_u8 = np.clip(np.round(normal_rgb), 0, 255).astype(np.uint8)
    return depth_u8, normal_u8


# ======================================================================================
# BESPOKE PROCESSORS FOR EUCLID, ARCHIMEDES, AND HAYTHAM
# ======================================================================================


def process_euclid(raw_path: Path, sess: ort.InferenceSession) -> tuple[np.ndarray, np.ndarray]:
    """Justus van Gent (1474) full-color Euclid: crimson Renaissance mantle, ivory-gold tunic,
    white scholar headband, dark brown hair & beard, downward contemplative gaze."""
    im = Image.open(raw_path).convert("RGB")
    w0, h0 = im.size
    # Clean bust crop from crown down to upper chest (below ruby brooch, above hand/compass)
    im = im.crop((0, int(h0 * 0.005), w0, int(h0 * 0.59)))
    # Crisp Lanczos upscale to ~1160px height before segmentation & enhancement
    scale = 1160.0 / im.height
    im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.uint8)
    h, w, _ = rgb.shape

    # Hybrid U2Net + GrabCut to cleanly separate his head/hair/cloak from wooden ceiling beams & wall
    alpha_u2 = run_u2net(rgb, sess)
    lab_e = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab_e[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab_e[..., 0])
    gc_fg = fast_grabcut(
        cv2.cvtColor(lab_e, cv2.COLOR_LAB2RGB),
        bg_polys=[
            # Wooden ceiling beams top-left & top-right
            [(0.0, 0.0), (0.45, 0.0), (0.34, 0.16), (0.20, 0.24), (0.14, 0.34), (0.0, 0.38)],
            [(0.74, 0.0), (1.0, 0.0), (1.0, 0.85), (0.94, 0.85), (0.85, 0.62), (0.78, 0.50), (0.79, 0.25)],
        ],
        pr_fg_polys=[
            [(0.0, 0.38), (0.18, 0.34), (0.26, 0.16), (0.42, 0.03), (0.75, 0.04), (0.82, 0.26), (0.79, 0.52), (0.95, 0.82), (0.98, 1.0), (0.0, 1.0)],
        ],
        fg_polys=[
            # Headband, face, dark hair, crimson mantle, ivory tunic + ruby brooch
            [(0.43, 0.07), (0.74, 0.09), (0.79, 0.22), (0.72, 0.44), (0.84, 0.66), (0.90, 0.96), (0.08, 0.96), (0.08, 0.48), (0.25, 0.36), (0.33, 0.17)],
        ],
    )

    # Combine U2Net + GrabCut; suppress upper-left/right ceiling wood strictly
    bg_veto = make_poly_mask(
        h,
        w,
        [
            [(0.0, 0.0), (0.40, 0.0), (0.30, 0.14), (0.15, 0.28), (0.0, 0.35)],
            [(0.78, 0.0), (1.0, 0.0), (1.0, 0.60), (0.82, 0.52), (0.82, 0.18)],
        ],
        blur_px=6.0,
    )
    alpha = np.maximum(alpha_u2 * 0.85, gc_fg * 0.95) * (1.0 - bg_veto * 0.96)

    fg_bin = ndimage.binary_fill_holes(alpha > 0.42)
    lbl, nl = ndimage.label(fg_bin)
    if nl > 1:
        sizes = ndimage.sum(fg_bin, lbl, range(1, nl + 1))
        fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(sizes)) + 1))
    alpha = ndimage.gaussian_filter(
        np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0),
        sigma=1.35,
    )

    # Sculpt smooth classical bust shoulders (eliminates straight vertical left-border crop cleanly!)
    alpha = sculpt_classical_bust_mask(
        alpha,
        {
            "cx_norm": 0.535,
            "shoulder_y": 0.46,
            "taper_start": 0.24,
            "taper_end": 0.42,
            "bottom_y": 0.965,
            "bust_half_w_ratio": 0.405,
            "bottom_half_w_ratio": 0.20,
            "arch_depth": 0.14,
            "round_shoulder_cap": True,
        },
    )
    # Also softly round off the far-left edge x < 0.08 so zero vertical frame edge survives
    yy_e, xx_e = np.mgrid[0:h, 0:w].astype(np.float32)
    left_soft = smoothstep(0.055, 0.145, xx_e / float(w))
    alpha *= left_soft

    # Rich museum color polish: keep Justus van Gent's vivid crimson cloak & gold-ivory tunic,
    # deepen gallery contrast slightly and refine natural Flemish flesh tones (zero washed-out haze!)
    lab = rgb_to_lab_f(rgb)
    fg_b = alpha > 0.4
    L0 = lab[..., 0]
    p03, p98 = np.percentile(L0[fg_b], [3, 98])
    Ln = np.clip((L0 - float(p03)) / max(float(p98 - p03), 30.0), 0.0, 1.0)
    # Soft S-curve with highlight protection (forehead/headband stay luminous, never clipped)
    Ln_cal = np.power(Ln, 1.06)
    Ln_cal = Ln_cal / (1.0 + 0.13 * np.power(Ln_cal, 3.0)) * 1.11
    lab[..., 0] = np.clip(Ln_cal * 214.0 + 6.0, 0.0, 228.0)

    # Subtle museum saturation lift (crimson cloak pops vibrantly, skin stays lifelike!)
    lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * 1.15 + 1.8
    lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * 1.08 + 1.8

    # Warm white scholar headband slightly from cool lilac-white into antique ivory linen
    headband_m = make_poly_mask(
        h, w, [[(0.39, 0.02), (0.82, 0.04), (0.82, 0.20), (0.39, 0.14)]], blur_px=8.0
    ) * smoothstep(130.0, 185.0, lab[..., 0])
    apply_lab_zone_color(
        lab, headband_m, target_a=3.0, target_b=10.5, chroma_strength=0.65, l_scale=0.97, preserve_existing_chroma=0.35
    )

    # Slightly enrich crimson-red mantle zone & warm gold tunic sheen
    crimson_cloak = make_poly_mask(
        h,
        w,
        [[(0.0, 0.34), (0.44, 0.34), (0.64, 0.98), (0.0, 0.98)]],
        blur_px=14.0,
    ) * smoothstep(136.0, 152.0, lab[..., 1])
    apply_lab_zone_color(
        lab, crimson_cloak, target_a=36.0, target_b=16.0, chroma_strength=0.40, l_scale=0.94, preserve_existing_chroma=0.60
    )

    styled = lab_f_to_rgb(lab)
    styled = add_3d_gallery_wrap(styled, alpha, (0.34, 0.32, 0.88), strength=0.88)
    styled = sharpen_museum_hd(
        styled,
        alpha,
        eye_centers=[(0.585, 0.255), (0.690, 0.275)],
        denoise_h=3.2,
        clahe_clip=1.45,
        unsharp_amount=1.22,
    )
    styled = apply_gallery_rim_light(styled, alpha, (238, 120, 88), (245, 208, 128), rim_gain=0.40)
    return styled, alpha


def process_archimedes(raw_path: Path, sess: ort.InferenceSession) -> tuple[np.ndarray, np.ndarray]:
    """Giuseppe Nogari (18th c.) Ultra-HD full-color Archimedes: weathered balding elderly sage,
    wispy white hair, piercing soulful eyes, soft white beard, rich Rembrandt brown robe & blue-gold sash."""
    im = Image.open(raw_path).convert("RGB")
    w0, h0 = im.size
    # Clean bust crop showing full noble shoulders & chestnut/blue-gold cloak, excluding lower hand/compass
    im = im.crop((int(w0 * 0.00), int(h0 * 0.08), int(w0 * 0.91), int(h0 * 0.71)))
    im.thumbnail((1260, 1260), Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.uint8)
    h, w, _ = rgb.shape

    # Hybrid U2Net + GrabCut (CLAHE boosted so dark Rembrandt shoulders separate crisply from dark wall!)
    alpha_u2 = run_u2net(rgb, sess)
    lab_e = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab_e[..., 0] = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(lab_e[..., 0])
    gc_fg = fast_grabcut(
        cv2.cvtColor(lab_e, cv2.COLOR_LAB2RGB),
        bg_polys=[
            [(0.0, 0.0), (0.31, 0.0), (0.27, 0.35), (0.26, 0.50), (0.14, 0.54), (0.0, 0.58)],
            [(0.65, 0.0), (1.0, 0.0), (1.0, 0.60), (0.82, 0.56), (0.69, 0.45), (0.68, 0.25)],
            [(0.28, 0.0), (0.70, 0.0), (0.70, 0.05), (0.28, 0.05)],
        ],
        pr_fg_polys=[
            [(0.25, 0.06), (0.70, 0.06), (0.72, 0.48), (0.98, 0.68), (0.98, 1.0), (0.02, 1.0), (0.02, 0.66), (0.24, 0.50)],
        ],
        fg_polys=[
            [(0.32, 0.14), (0.62, 0.14), (0.65, 0.48), (0.86, 0.72), (0.88, 0.98), (0.10, 0.98), (0.12, 0.72), (0.29, 0.50)],
        ],
    )

    # Combine U2Net head/hair detail with GrabCut's strong dark-shoulder recovery
    shoulder_zone = make_poly_mask(
        h, w, [[(0.0, 0.55), (1.0, 0.55), (1.0, 1.0), (0.0, 1.0)]], blur_px=10.0
    )
    # In the head/ear region (above shoulders), trust U2Net tightly so dark background lumps beside ears vanish!
    alpha = alpha_u2 * (1.0 - shoulder_zone) + np.maximum(alpha_u2, gc_fg) * shoulder_zone
    # Suppress upper/side background strictly
    corner_veto = make_poly_mask(
        h,
        w,
        [
            [(0.0, 0.0), (0.28, 0.0), (0.25, 0.46), (0.12, 0.53), (0.0, 0.55)],
            [(0.68, 0.0), (1.0, 0.0), (1.0, 0.58), (0.84, 0.54), (0.71, 0.44), (0.69, 0.24)],
        ],
        blur_px=8.0,
    )
    alpha *= 1.0 - corner_veto * 0.96

    fg_bin = ndimage.binary_fill_holes(alpha > 0.40)
    lbl, nl = ndimage.label(fg_bin)
    if nl > 1:
        sizes = ndimage.sum(fg_bin, lbl, range(1, nl + 1))
        fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(sizes)) + 1))
    alpha = ndimage.gaussian_filter(
        np.where(ndimage.binary_dilation(fg_bin, iterations=5), np.where(fg_bin, np.maximum(alpha, 0.94), alpha), 0.0),
        sigma=1.4,
    )

    alpha = sculpt_classical_bust_mask(
        alpha,
        {
            "cx_norm": 0.475,
            "shoulder_y": 0.63,
            "taper_start": 0.52,
            "taper_end": 0.64,
            "bottom_y": 0.97,
            "bust_half_w_ratio": 0.50,
            "bottom_half_w_ratio": 0.22,
            "arch_depth": 0.16,
            "round_shoulder_cap": True,
        },
    )

    # Museum oil-painting calibration: preserve Nogari's authentic warm Venetian palette,
    # prevent any bright forehead specular blowout, gently enrich Rembrandt gold/brown robe & Prussian sash!
    lab = rgb_to_lab_f(rgb)
    fg_b = alpha > 0.4
    L0 = lab[..., 0]
    p04, p98 = np.percentile(L0[fg_b], [4, 98])
    Ln = np.clip((L0 - float(p04)) / max(float(p98 - p04), 30.0), 0.0, 1.0)
    Ln_cal = np.power(Ln, 0.87)
    Ln_cal = Ln_cal / (1.0 + 0.22 * np.power(Ln_cal, 3.0)) * 1.16
    lab[..., 0] = np.clip(Ln_cal * 208.0 + 10.0, 0.0, 222.0)

    # Subtle rich color clarity (clean aged olive-varnish tint slightly)
    lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * 1.10 + 1.4
    lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * 1.07 - 0.5

    # Gentle extra highlight control specifically on forehead crest (warm gallery chiaroscuro, zero blowout!)
    forehead = make_ellipse_mask(h, w, 0.455, 0.285, 0.145, 0.095, feather=0.58)
    lab[..., 0] -= forehead * smoothstep(168.0, 220.0, lab[..., 0]) * 18.0
    lab[..., 1] += forehead * smoothstep(168.0, 220.0, lab[..., 0]) * 2.5
    lab[..., 2] += forehead * smoothstep(168.0, 220.0, lab[..., 0]) * 3.5

    styled = lab_f_to_rgb(lab)
    styled = add_3d_gallery_wrap(styled, alpha, (-0.28, 0.34, 0.90), strength=0.82)
    styled = sharpen_museum_hd(
        styled,
        alpha,
        eye_centers=[(0.398, 0.432), (0.548, 0.430)],
        denoise_h=2.5,
        clahe_clip=1.40,
        unsharp_amount=1.25,
    )
    styled = apply_gallery_rim_light(styled, alpha, (244, 186, 98), (112, 178, 232), rim_gain=0.44)
    return styled, alpha


def process_haytham(raw_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Ibn al-Haytham (Alhazen): restored from iconic crisp historical portrait (`Ibn_Al-Haytham_portrait.jpg`)
    facing 3/4 RIGHT (opposite to Khwarizmi!) into a lush continuous-tone full-color museum portrait:
    tall warm ivory-cream & antique gold turban, royal burgundy inner peak cap, wide piercing eyes,
    warm olive-amber skin, dark espresso-auburn beard, burnished amber-crimson scholar cloak."""
    im = Image.open(raw_path).convert("RGB")
    # Pad cleanly with pure white so silhouette never touches canvas edges
    pad = 48
    padded = Image.new("RGB", (im.width + 2 * pad, im.height + 2 * pad), (255, 255, 255))
    padded.paste(im, (pad, pad))
    # Upscale cleanly to ~1320px height for ultra-fine painterly shading & crisp eyes
    scale = 1320.0 / padded.height
    padded = padded.resize(
        (int(round(padded.width * scale)), int(round(padded.height * scale))), Image.Resampling.LANCZOS
    )
    rgb_raw = np.array(padded, dtype=np.uint8)
    gray = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    # 1. Exact outer silhouette extraction from white background
    ink = gray < 0.92
    # Close tiny gaps along outer ink border of turban/shoulders without leaking outward
    yy_k, xx_k = np.ogrid[-14:15, -14:15]
    disk14 = (xx_k * xx_k + yy_k * yy_k) <= 14 * 14
    closed = ndimage.binary_closing(ink, structure=disk14)
    filled = ndimage.binary_fill_holes(closed)
    # Erode back ~6px to tighten onto exact outer contour, then refine with ink union
    yy_e, xx_e = np.ogrid[-6:7, -6:7]
    disk6 = (xx_e * xx_e + yy_e * yy_e) <= 6 * 6
    fg_bin = ndimage.binary_erosion(filled, structure=disk6) | ink
    fg_bin = ndimage.binary_fill_holes(fg_bin)
    # Keep single largest component (removes stray border dust)
    lbl, nl = ndimage.label(fg_bin)
    if nl > 1:
        sizes = ndimage.sum(fg_bin, lbl, range(1, nl + 1))
        fg_bin = ndimage.binary_fill_holes(lbl == (int(np.argmax(sizes)) + 1))

    dist_in = ndimage.distance_transform_edt(fg_bin).astype(np.float32)
    dist_out = ndimage.distance_transform_edt(~fg_bin).astype(np.float32)
    alpha = smoothstep(-1.0, 5.0, dist_in - dist_out)
    alpha = ndimage.gaussian_filter(alpha, sigma=1.1)

    # Smooth graceful arched bottom taper on his lower cloak/beard base
    alpha = sculpt_classical_bust_mask(
        alpha,
        {
            "cx_norm": 0.49,
            "shoulder_y": 0.72,
            "taper_start": 0.65,
            "taper_end": 0.76,
            "bottom_y": 0.985,
            "bust_half_w_ratio": 0.48,
            "bottom_half_w_ratio": 0.26,
            "arch_depth": 0.11,
        },
    )

    # 2. Define anatomical zones in normalized padded coordinates (verified against Ibn_Al-Haytham_portrait.jpg)
    #    Remember padded added 48px on 990x1294 => total 1086x1390 (pad ~4.4% x, ~3.5% y)
    fg_m = smoothstep(0.05, 0.35, alpha)

    # Tall voluminous wrapped turban (top dome + left & right sweeping folds)
    turban_outer = make_poly_mask(
        h,
        w,
        [
            [
                (0.10, 0.38), (0.14, 0.19), (0.28, 0.05), (0.56, 0.03),
                (0.84, 0.08), (0.96, 0.25), (0.91, 0.44), (0.80, 0.54),
                (0.77, 0.38), (0.61, 0.20), (0.42, 0.33), (0.31, 0.56),
                (0.19, 0.55),
            ]
        ],
        blur_px=10.0,
    ) * fg_m

    # Distinctive triangular dark inner peak cap (qalansuwa) centered under turban folds
    inner_cap = make_poly_mask(
        h,
        w,
        [[(0.36, 0.37), (0.52, 0.24), (0.61, 0.18), (0.71, 0.27), (0.76, 0.36), (0.64, 0.32), (0.48, 0.33)]],
        blur_px=7.0,
    ) * fg_m
    # Snap inner_cap tightly to the dark cross-hatched triangle using local tone
    local_dark = 1.0 - smoothstep(0.30, 0.58, ndimage.gaussian_filter(gray, sigma=4.0))
    inner_cap = guided_filter(1.0 - gray, inner_cap * (0.35 + 0.65 * local_dark), radius=10, eps=0.005)
    turban_only = np.clip(turban_outer * (1.0 - inner_cap * 0.95), 0.0, 1.0)

    # Scholar cloak/robe on left & right shoulders (below neck/turban)
    cloak_raw = make_poly_mask(
        h,
        w,
        [
            [(0.02, 0.72), (0.32, 0.62), (0.42, 0.88), (0.38, 0.98), (0.02, 0.98)],
            [(0.72, 0.72), (0.96, 0.74), (0.96, 0.98), (0.64, 0.98), (0.68, 0.82)],
        ],
        blur_px=10.0,
    ) * fg_m

    # Flowing medium-length beard & mustache (lower cheeks, jaw, chin, mustache — excluding mouth lips!)
    beard_poly = make_poly_mask(
        h,
        w,
        [
            [
                (0.30, 0.52), (0.38, 0.58), (0.48, 0.62), (0.61, 0.61), (0.73, 0.60),
                (0.78, 0.53), (0.80, 0.64), (0.76, 0.82), (0.67, 0.94), (0.54, 0.97),
                (0.38, 0.90), (0.31, 0.78), (0.29, 0.64),
            ]
        ],
        blur_px=11.0,
    ) * fg_m
    mouth_clear = make_ellipse_mask(h, w, 0.615, 0.682, 0.068, 0.024, feather=0.45)
    nose_clear = make_ellipse_mask(h, w, 0.625, 0.565, 0.072, 0.068, feather=0.40)
    beard_only = np.clip(beard_poly * (1.0 - mouth_clear * 0.92) * (1.0 - nose_clear * 0.85), 0.0, 1.0)
    cloak_only = np.clip(cloak_raw * (1.0 - beard_only * 0.88), 0.0, 1.0)

    # Face skin (forehead, cheekbones, nose, upper lip, chin crease — excluding turban, cap, beard)
    face_base = make_poly_mask(
        h,
        w,
        [
            [
                (0.35, 0.36), (0.50, 0.31), (0.71, 0.32), (0.79, 0.40),
                (0.79, 0.57), (0.72, 0.66), (0.60, 0.71), (0.44, 0.67),
                (0.34, 0.56),
            ]
        ],
        blur_px=11.0,
    ) * fg_m
    skin_mask = np.clip(
        face_base * (1.0 - inner_cap * 0.94) * (1.0 - turban_only * 0.94) * (1.0 - beard_only * 0.82),
        0.0,
        1.0,
    )

    # Iconic wide piercing eyes & arched eyebrows
    eye_left = (0.520, 0.464)
    eye_right = (0.716, 0.462)
    eyes_mask = np.clip(
        make_ellipse_mask(h, w, eye_left[0], eye_left[1], 0.060, 0.030, feather=0.35)
        + make_ellipse_mask(h, w, eye_right[0], eye_right[1], 0.056, 0.030, feather=0.35),
        0.0,
        1.0,
    )
    brows_mask = make_poly_mask(
        h,
        w,
        [
            [(0.40, 0.44), (0.48, 0.39), (0.59, 0.40), (0.59, 0.43), (0.48, 0.42), (0.42, 0.46)],
            [(0.66, 0.40), (0.76, 0.39), (0.80, 0.43), (0.76, 0.42), (0.66, 0.42)],
        ],
        blur_px=6.0,
    ) * fg_m

    # 3. ENGRAVING-TO-OIL CONTINUOUS-TONE LUMINANCE RECONSTRUCTION
    # Convert black-and-white hatching density into silky continuous museum oil shading!
    tone_broad = ndimage.gaussian_filter(gray, sigma=7.5)
    tone_mid = ndimage.gaussian_filter(gray, sigma=3.2)
    # Bilateral keeps strong anatomical edges (nose, eyelids, turban rims) while melting hatching lines
    g_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    tone_bilat = cv2.bilateralFilter(g_u8, d=13, sigmaColor=55, sigmaSpace=14).astype(np.float32) / 255.0
    L_cont = 0.45 * tone_broad + 0.35 * tone_mid + 0.20 * tone_bilat

    # High-frequency crisp ink detail (selectively preserved ONLY where fine hair/eye crispness belongs!)
    hf_detail = gray - tone_mid

    # Zone-adaptive detail retention weights:
    #   - Eyes & brows: 86% crisp detail (razor-sharp piercing gaze!)
    #   - Beard strands: 50% crisp detail (rich sculpted hair strands!)
    #   - Turban folds: 24% fold crease definition (silky woven silk!)
    #   - Skin: 5% subtle micro-texture (smooth lifelike painted skin, NO raw stipple dots!)
    #   - Cloak & cap: 8% subtle velvet weave (eliminates harsh black checkerboard!)
    detail_w = (
        0.05 * skin_mask
        + 0.24 * turban_only
        + 0.50 * beard_only
        + 0.08 * cloak_only
        + 0.10 * inner_cap
    )
    detail_w = np.maximum(detail_w, 0.86 * eyes_mask)
    detail_w = np.maximum(detail_w, 0.62 * brows_mask)
    # Preserve nose bridge / nostril / lip contour gently
    nose_mouth_contours = (
        make_ellipse_mask(h, w, 0.625, 0.590, 0.065, 0.032, feather=0.45)
        + make_ellipse_mask(h, w, 0.615, 0.682, 0.068, 0.022, feather=0.45)
    )
    detail_w = np.maximum(detail_w, 0.45 * np.clip(nose_mouth_contours, 0.0, 1.0))

    L_oil = np.clip(L_cont + hf_detail * detail_w, 0.0, 1.0)

    # Sculpt realistic gallery exposure per material so white paper never looks washed out!
    # Skin: warm sculptural mid-highlights (0.28..0.76), adding subtle 3D cheek/forehead roundness
    skin_3d = 0.82 + 0.19 * make_ellipse_mask(h, w, 0.59, 0.49, 0.22, 0.22, feather=0.65)
    L_skin = np.clip((0.16 + 0.61 * np.power(L_oil, 1.18)) * skin_3d, 0.08, 0.78)
    # Turban: luminous warm ivory-gold silk balanced with museum chiaroscuro (never glaring!)
    L_turban = np.clip(0.19 + 0.63 * np.power(L_oil, 1.14), 0.13, 0.83)
    # Inner velvet cap: deep royal burgundy (0.13..0.38)
    L_cap = np.clip(0.13 + 0.36 * L_oil, 0.09, 0.42)
    # Beard: rich dark espresso-auburn with warm lit strands (0.09..0.48)
    L_beard = np.clip(0.08 + 0.44 * np.power(L_oil, 1.16), 0.06, 0.54)
    # Scholar cloak: deep velvety burnished crimson-ochre (0.14..0.46)
    L_cloak = np.clip(0.15 + 0.40 * np.power(L_oil, 0.92), 0.11, 0.50)

    # Blend zone luminances smoothly
    w_sum = np.maximum(skin_mask + turban_only + inner_cap + beard_only + cloak_only, 1e-4)
    L_final = (
        L_skin * skin_mask
        + L_turban * turban_only
        + L_cap * inner_cap
        + L_beard * beard_only
        + L_cloak * cloak_only
    ) / w_sum
    # Keep sclera bright and irises deep inside eye masks
    L_eyes = np.clip(0.08 + 0.80 * L_oil, 0.05, 0.88)
    L_final = L_final * (1.0 - eyes_mask * 0.75) + L_eyes * (eyes_mask * 0.75)

    # 4. MULTI-ZONE MUSEUM CIELAB POLYCHROME PAINTING
    lab = np.zeros((h, w, 3), dtype=np.float32)
    lab[..., 0] = np.clip(L_final * 255.0, 0.0, 228.0)
    lab[..., 1] = 128.0
    lab[..., 2] = 128.0

    # A. Tall Warm Ivory-Cream & Antique Gold Silk Turban (striking contrast to Khwarizmi's dark emerald!)
    turban_shadow = turban_only * (1.0 - smoothstep(0.45, 0.74, L_final))
    turban_lit = turban_only * smoothstep(0.42, 0.72, L_final)
    apply_lab_zone_color(lab, turban_lit, target_a=3.8, target_b=17.5, chroma_strength=0.94)
    apply_lab_zone_color(lab, turban_shadow, target_a=8.5, target_b=25.5, chroma_strength=0.96)

    # B. Royal Deep Crimson-Burgundy Inner Peak Cap + subtle antique gold lower brim (strictly masked to inner_cap!)
    apply_lab_zone_color(lab, inner_cap, target_a=25.0, target_b=11.0, chroma_strength=0.96)
    cap_brim = (
        make_poly_mask(
            h,
            w,
            [[(0.40, 0.352), (0.50, 0.316), (0.65, 0.316), (0.73, 0.346), (0.73, 0.360), (0.65, 0.332), (0.50, 0.332), (0.40, 0.366)]],
            blur_px=3.5,
        )
        * inner_cap
        * (1.0 - turban_only * 0.95)
    )
    apply_lab_zone_color(lab, cap_brim, target_a=7.5, target_b=28.0, chroma_strength=0.90, l_scale=1.18)

    # C. Rich Warm Amber-Crimson & Burnished Ochre Scholar Cloak (deep velvety finish!)
    apply_lab_zone_color(lab, cloak_only, target_a=24.5, target_b=20.5, chroma_strength=0.96)
    # Subtle burnished antique-gold brocade sheen along upper cloak lapel folds
    collar_gold = (
        make_poly_mask(
            h,
            w,
            [[(0.26, 0.69), (0.35, 0.65), (0.37, 0.75), (0.28, 0.77)], [(0.74, 0.74), (0.83, 0.76), (0.81, 0.81), (0.73, 0.79)]],
            blur_px=7.0,
        )
        * cloak_only
        * smoothstep(0.18, 0.38, L_final)
    )
    apply_lab_zone_color(lab, collar_gold, target_a=12.0, target_b=26.0, chroma_strength=0.65, l_scale=1.08)

    # D. Dark Espresso-Auburn Beard & Eyebrows (warm chestnut highlights, totally distinct from Khwarizmi's white beard!)
    beard_lit = beard_only * smoothstep(0.24, 0.46, L_final)
    beard_deep = beard_only * (1.0 - smoothstep(0.22, 0.44, L_final))
    apply_lab_zone_color(lab, beard_deep, target_a=7.0, target_b=13.0, chroma_strength=0.92)
    apply_lab_zone_color(lab, beard_lit, target_a=10.5, target_b=18.5, chroma_strength=0.90)
    apply_lab_zone_color(lab, brows_mask, target_a=5.5, target_b=11.0, chroma_strength=0.90, l_scale=0.82)

    # E. Lifelike Warm Middle Eastern Olive-Amber Skin + rosy cheek subsurface + natural warm lips
    apply_lab_zone_color(lab, skin_mask, target_a=12.5, target_b=21.5, chroma_strength=0.96)
    cheeks = (
        make_ellipse_mask(h, w, 0.49, 0.56, 0.085, 0.055, feather=0.58)
        + make_ellipse_mask(h, w, 0.71, 0.55, 0.065, 0.050, feather=0.58)
        + make_ellipse_mask(h, w, 0.635, 0.565, 0.042, 0.045, feather=0.55) * 0.55
    ) * skin_mask
    apply_lab_zone_color(lab, np.clip(cheeks, 0.0, 1.0), target_a=19.0, target_b=20.0, chroma_strength=0.45)

    lips = make_ellipse_mask(h, w, 0.618, 0.684, 0.062, 0.019, feather=0.45) * fg_m
    apply_lab_zone_color(lab, lips, target_a=21.0, target_b=14.0, chroma_strength=0.65, l_scale=0.92)

    # F. Clean luminous sclera + deep warm dark-brown/amber piercing irises!
    for ex, ey in (eye_left, eye_right):
        sclera_m = make_ellipse_mask(h, w, ex, ey, 0.042, 0.019, feather=0.38) * smoothstep(0.45, 0.72, L_oil)
        apply_lab_zone_color(lab, sclera_m, target_a=1.5, target_b=4.5, chroma_strength=0.85, l_scale=1.06)
        iris_m = make_ellipse_mask(h, w, ex, ey, 0.022, 0.019, feather=0.35) * (1.0 - smoothstep(0.42, 0.68, L_oil))
        apply_lab_zone_color(lab, iris_m, target_a=6.0, target_b=11.0, chroma_strength=0.85, l_scale=0.78)

    styled = lab_f_to_rgb(lab)
    # 3D cylindrical gallery wrap (key light from upper-right matching his 3/4 right pose!)
    styled = add_3d_gallery_wrap(styled, alpha, (0.36, 0.34, 0.86), strength=0.95)
    styled = sharpen_museum_hd(
        styled,
        alpha,
        eye_centers=[eye_left, eye_right],
        denoise_h=0.0,
        clahe_clip=1.30,
        unsharp_amount=0.95,
    )
    styled = apply_gallery_rim_light(styled, alpha, (238, 172, 82), (250, 212, 134), rim_gain=0.46)
    return styled, alpha


def ensure_raw_files(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for sid, (fname, url) in WIKI_SOURCES.items():
        p = raw_dir / fname
        if not p.exists():
            print(f"[DL] Fetching {sid} from Wikimedia Commons...")
            req = urllib.request.Request(url, headers=UA_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                p.write_bytes(r.read())
        paths[sid] = p
    return paths


def save_portrait_triplet(sid: str, rgb: np.ndarray, alpha: np.ndarray, out_dir: Path) -> dict:
    if sid not in ALLOWED_IDS:
        raise ValueError(f"Unauthorized portrait ID '{sid}'! Allowed: {ALLOWED_IDS}")

    framed_rgb, framed_a = frame_to_canvas_hd(rgb, alpha, RGBA_SIZE)
    alpha_u8 = np.clip(np.round(framed_a * 255.0), 0, 255).astype(np.uint8)
    rgba_u8 = np.dstack([framed_rgb, alpha_u8])

    depth_u8, normal_u8 = compute_depth_and_normal_hd(framed_rgb, framed_a, MAP_SIZE)

    out_dir.mkdir(parents=True, exist_ok=True)
    color_path = out_dir / f"{sid}.png"
    depth_path = out_dir / f"{sid}_depth.png"
    normal_path = out_dir / f"{sid}_normal.png"

    Image.fromarray(rgba_u8, mode="RGBA").save(color_path, optimize=True)
    Image.fromarray(depth_u8, mode="L").save(depth_path, optimize=True)
    Image.fromarray(normal_u8, mode="RGB").save(normal_path, optimize=True)

    border_a = max(
        int(alpha_u8[0, :].max()),
        int(alpha_u8[-1, :].max()),
        int(alpha_u8[:, 0].max()),
        int(alpha_u8[:, -1].max()),
    )
    fg = alpha_u8 > 128
    hsv = cv2.cvtColor(framed_rgb, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[..., 1][fg].mean()) if np.any(fg) else 0.0
    mean_rgb = framed_rgb[fg].mean(axis=0).round(1).tolist() if np.any(fg) else [0, 0, 0]

    # Verify flat normal outside bust alpha
    out_mask = (np.array(Image.fromarray(alpha_u8, "L").resize(MAP_SIZE, Image.Resampling.LANCZOS)) < 5)
    bg_normal = normal_u8[out_mask].mean(axis=0).round(1).tolist() if np.any(out_mask) else [128, 128, 255]

    return {
        "id": sid,
        "borderA": border_a,
        "fg_cov": round(float(fg.mean()), 3),
        "mean_sat": round(mean_sat, 1),
        "mean_rgb": mean_rgb,
        "bg_normal": bg_normal,
        "color_kb": color_path.stat().st_size // 1024,
        "depth_kb": depth_path.stat().st_size // 1024,
        "normal_kb": normal_path.stat().st_size // 1024,
    }


def build_distinct_5_contact_sheet(out_dir: Path, sheet_path: Path) -> None:
    """Create dark-background 5-portrait side-by-side QA contact sheet:
    [pythagoras | euclid | archimedes | khwarizmi | haytham]."""
    ids = ["pythagoras", "euclid", "archimedes", "khwarizmi", "haytham"]
    labels = [
        "1. PYTHAGORAS (kept)",
        "2. EUCLID (Justus van Gent 1474)",
        "3. ARCHIMEDES (G. Nogari oil)",
        "4. AL-KHWARIZMI (kept)",
        "5. IBN AL-HAYTHAM (restored)",
    ]
    cell_w, cell_h = 384, 530
    pad_x = 18
    total_w = len(ids) * cell_w + (len(ids) + 1) * pad_x
    total_h = cell_h + 24

    # Rich museum gallery dark slate-obsidian backdrop matching WebGL stage
    sheet = Image.new("RGB", (total_w, total_h), (14, 17, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, (sid, label) in enumerate(zip(ids, labels)):
        im = Image.open(out_dir / f"{sid}.png").convert("RGBA")
        im_res = im.resize((cell_w, int(round(cell_w * 1280 / 1024))), Image.Resampling.LANCZOS)
        x = pad_x + idx * (cell_w + pad_x)
        y = 42
        # Subtle gallery frame box
        draw.rectangle([x - 2, y - 2, x + cell_w + 2, y + im_res.height + 2], outline=(42, 48, 64), width=1)
        sheet.paste(im_res, (x, y), im_res)
        draw.text((x + 8, 14), label, fill=(235, 228, 210))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, optimize=True)
    print(f"[QA] Saved 5-portrait lineup contact sheet -> {sheet_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate distinct high-res portraits for euclid, archimedes, haytham.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory holding raw Wikimedia downloads")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output public/portraits directory")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional path for 5-portrait QA contact sheet")
    args = parser.parse_args()

    raw_paths = ensure_raw_files(args.raw_dir)
    sess = ort.InferenceSession(str(U2NET_PATH), providers=["CPUExecutionProvider"])

    processors = {
        "euclid": lambda: process_euclid(raw_paths["euclid"], sess),
        "archimedes": lambda: process_archimedes(raw_paths["archimedes"], sess),
        "haytham": lambda: process_haytham(raw_paths["haytham"]),
    }

    for sid in ALLOWED_IDS:
        rgb, alpha = processors[sid]()
        stats = save_portrait_triplet(sid, rgb, alpha, args.out_dir)
        print(f"[OK] {stats}")

    if args.contact_sheet:
        build_distinct_5_contact_sheet(args.out_dir, args.contact_sheet)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
