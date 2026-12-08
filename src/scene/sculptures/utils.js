import * as THREE from 'three';

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function damp(current, target, lambda, dt) {
  return lerp(current, target, 1 - Math.exp(-lambda * dt));
}

export function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function easeOutCubic(t) {
  const c = clamp(t, 0, 1);
  return 1 - Math.pow(1 - c, 3);
}

/**
 * Generates a smooth radial soft-glow texture on an offscreen canvas.
 */
export function createGlowSpriteTexture(innerHex = '#ffffff', midHex = '#d4a853') {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, innerHex);
  grad.addColorStop(0.22, innerHex);
  grad.addColorStop(0.48, midHex);
  grad.addColorStop(0.78, 'rgba(0, 0, 0, 0.08)');
  grad.addColorStop(1.0, 'rgba(0, 0, 0, 0)');

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Generates a high-resolution procedural Jupiter-like banded gas giant texture.
 */
export function createJupiterTexture() {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  // Base warm planetary gradient from north pole to south pole
  const baseGrad = ctx.createLinearGradient(0, 0, 0, height);
  baseGrad.addColorStop(0.0, '#4d4136');
  baseGrad.addColorStop(0.11, '#7a634c');
  baseGrad.addColorStop(0.21, '#c8ae8d');
  baseGrad.addColorStop(0.30, '#9e6b48');
  baseGrad.addColorStop(0.39, '#dfd0b8');
  baseGrad.addColorStop(0.47, '#b57b52');
  baseGrad.addColorStop(0.54, '#e4d5be');
  baseGrad.addColorStop(0.64, '#9d623e');
  baseGrad.addColorStop(0.74, '#cfb694');
  baseGrad.addColorStop(0.84, '#7e6349');
  baseGrad.addColorStop(1.0, '#463b32');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, width, height);

  // Subtle zonal turbulent cloud streaks (seamless horizontally via 2*PI harmonics)
  const bandConfigs = [
    { y: 0.18, h: 16, color: 'rgba(232, 216, 189, 0.35)', amp: 4, freq: 3 },
    { y: 0.27, h: 24, color: 'rgba(138, 79, 44, 0.42)', amp: 6, freq: 4 },
    { y: 0.35, h: 14, color: 'rgba(244, 232, 212, 0.45)', amp: 3.5, freq: 5 },
    { y: 0.43, h: 22, color: 'rgba(176, 114, 71, 0.40)', amp: 5, freq: 3 },
    { y: 0.51, h: 18, color: 'rgba(245, 236, 220, 0.48)', amp: 4, freq: 6 },
    { y: 0.59, h: 28, color: 'rgba(148, 78, 43, 0.45)', amp: 7, freq: 4 },
    { y: 0.69, h: 16, color: 'rgba(229, 212, 185, 0.40)', amp: 4.5, freq: 5 },
    { y: 0.78, h: 20, color: 'rgba(122, 86, 58, 0.35)', amp: 5, freq: 3 },
  ];

  for (let b = 0; b < bandConfigs.length; b++) {
    const cfg = bandConfigs[b];
    ctx.beginPath();
    const baseY = cfg.y * height;
    ctx.moveTo(0, baseY);
    for (let x = 0; x <= width; x += 8) {
      const angle = (x / width) * Math.PI * 2;
      const wave =
        Math.sin(angle * cfg.freq + b * 1.4) * cfg.amp +
        Math.cos(angle * (cfg.freq * 2) - b * 0.8) * (cfg.amp * 0.45);
      ctx.lineTo(x, baseY + wave);
    }
    ctx.lineWidth = cfg.h;
    ctx.strokeStyle = cfg.color;
    ctx.lineCap = 'round';
    ctx.stroke();
  }

  // Fine horizontal atmospheric striations
  for (let i = 0; i < 90; i++) {
    const y = (i / 90) * height;
    const alpha = 0.04 + (i % 5) * 0.015;
    ctx.fillStyle = i % 2 === 0 ? `rgba(255, 245, 225, ${alpha})` : `rgba(70, 42, 24, ${alpha})`;
    ctx.fillRect(0, y, width, 1.5 + (i % 3));
  }

  // Muted Great Red Spot oval in southern tropical belt
  const spotX = width * 0.62;
  const spotY = height * 0.635;
  ctx.save();
  ctx.translate(spotX, spotY);
  ctx.scale(1.65, 1.0);
  const spotGrad = ctx.createRadialGradient(0, 0, 3, 0, 0, 34);
  spotGrad.addColorStop(0.0, 'rgba(196, 102, 58, 0.85)');
  spotGrad.addColorStop(0.45, 'rgba(168, 78, 42, 0.72)');
  spotGrad.addColorStop(0.75, 'rgba(224, 186, 152, 0.35)');
  spotGrad.addColorStop(1.0, 'rgba(168, 78, 42, 0)');
  ctx.fillStyle = spotGrad;
  ctx.beginPath();
  ctx.arc(0, 0, 34, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.anisotropy = 4;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Generates a swirling relativistic accretion disk texture (radial + spiral shear).
 */
export function createAccretionDiskTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cx = size / 2;
  const cy = size / 2;

  ctx.clearRect(0, 0, size, size);

  // Base concentric plasma ring gradient
  const radGrad = ctx.createRadialGradient(cx, cy, size * 0.16, cx, cy, size * 0.49);
  radGrad.addColorStop(0.0, 'rgba(255, 248, 225, 0)');
  radGrad.addColorStop(0.09, 'rgba(255, 245, 215, 0.96)');
  radGrad.addColorStop(0.20, 'rgba(251, 191, 36, 0.82)');
  radGrad.addColorStop(0.42, 'rgba(192, 132, 252, 0.56)');
  radGrad.addColorStop(0.68, 'rgba(126, 58, 242, 0.25)');
  radGrad.addColorStop(0.88, 'rgba(88, 28, 135, 0.08)');
  radGrad.addColorStop(1.0, 'rgba(0, 0, 0, 0)');

  ctx.fillStyle = radGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, size * 0.49, 0, Math.PI * 2);
  ctx.fill();

  // Shear spiral filaments for relativistic gas motion
  ctx.save();
  ctx.translate(cx, cy);
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 42; i++) {
    const startAngle = (i / 42) * Math.PI * 2;
    const rStart = size * (0.19 + (i % 7) * 0.032);
    const rEnd = rStart + size * 0.075;
    ctx.beginPath();
    const steps = 28;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const r = lerp(rStart, rEnd, t);
      const theta = startAngle + t * 1.45;
      const x = Math.cos(theta) * r;
      const y = Math.sin(theta) * r;
      if (s === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    const isInner = i % 3 === 0;
    ctx.strokeStyle = isInner
      ? 'rgba(255, 220, 145, 0.22)'
      : 'rgba(196, 140, 255, 0.16)';
    ctx.lineWidth = isInner ? 2.2 : 1.5;
    ctx.stroke();
  }
  ctx.restore();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Builds a clean thin circular line loop in the XZ plane.
 */
export function createOrbitLine(radius, segments = 128, color = 0xd4a853, opacity = 0.32) {
  const pts = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(pts);
  const material = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  material.userData.baseOpacity = opacity;
  return new THREE.LineLoop(geometry, material);
}

/**
 * Registers all transparent materials in a group so presence crossfading modulates opacity cleanly.
 */
export function collectFadableMaterials(root) {
  const transparentMats = [];
  const emissiveMats = [];
  const seen = new Set();

  root.traverse((obj) => {
    if (!obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (seen.has(mat)) continue;
      seen.add(mat);
      if (mat.transparent) {
        if (mat.userData.baseOpacity === undefined) {
          mat.userData.baseOpacity = mat.opacity;
        }
        transparentMats.push(mat);
      }
      if ('emissiveIntensity' in mat && mat.emissiveIntensity > 0) {
        if (mat.userData.baseEmissiveIntensity === undefined) {
          mat.userData.baseEmissiveIntensity = mat.emissiveIntensity;
        }
        emissiveMats.push(mat);
      }
    }
  });

  return { transparentMats, emissiveMats };
}

/**
 * Applies smooth presence (0..1) without popping or sorting glitches.
 */
export function applyPresence(root, fadables, weight, baseScale = 1.0) {
  const w = clamp(weight, 0, 1);
  if (w <= 0.002) {
    root.visible = false;
    return;
  }
  root.visible = true;

  const eased = easeOutCubic(w);
  const scale = baseScale * (0.01 + 0.99 * Math.pow(w, 0.65));
  root.scale.setScalar(scale);

  for (let i = 0; i < fadables.transparentMats.length; i++) {
    const mat = fadables.transparentMats[i];
    mat.opacity = mat.userData.baseOpacity * eased;
  }
  for (let i = 0; i < fadables.emissiveMats.length; i++) {
    const mat = fadables.emissiveMats[i];
    mat.emissiveIntensity = mat.userData.baseEmissiveIntensity * (0.15 + 0.85 * eased);
  }
}

/**
 * Disposes all geometries, materials, and textures under an Object3D.
 */
export function disposeHierarchy(root) {
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();

  root.traverse((obj) => {
    if (obj.geometry) geometries.add(obj.geometry);
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        materials.add(mat);
        for (const key of Object.keys(mat)) {
          const val = mat[key];
          if (val && val.isTexture) textures.add(val);
        }
      }
    }
  });

  geometries.forEach((g) => g.dispose());
  textures.forEach((t) => t.dispose());
  materials.forEach((m) => m.dispose());
}
