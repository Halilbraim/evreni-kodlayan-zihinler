import * as THREE from 'three';
import {
  clamp,
  createGlowSpriteTexture,
  createOrbitLine,
  easeOutCubic,
} from './sculptures/utils.js';

/**
 * Builds a high-subdivision sculpted relief geometry (160×200) with subtle
 * organic cranial/shoulder curvature so every colorized 1024×1280 bust feels
 * deeply 3D and razor-sharp without side-profile folding.
 */
function createCurvedBustGeometry(width = 3.60, height = 4.50, segX = 160, segY = 200) {
  const geo = new THREE.PlaneGeometry(width, height, segX, segY);
  const pos = geo.attributes.position;
  const halfW = width * 0.5;
  const halfH = height * 0.5;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const nx = x / halfW; // -1 .. +1
    const ny = y / halfH; // -1 .. +1

    const zCurve = -0.22 * nx * nx - 0.075 * ny * ny;
    pos.setZ(i, zCurve);
  }

  pos.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds an open arc line (constellation arc behind the bust halo).
 */
function createArcLine(radius, startAngle, arcLength, segments, color, opacity) {
  const pts = [];
  for (let i = 0; i <= segments; i++) {
    const a = startAngle + (i / segments) * arcLength;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, 0));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  mat.userData.baseOpacity = opacity;
  return new THREE.Line(geo, mat);
}

/**
 * Manages all 20 volumetric 3D colorized Scientist Busts with:
 *  - Single shared 160×200 curved relief geometry (3.60×4.50, exact 4:5 aspect)
 *  - Max 16x anisotropic filtering + LinearMipmapLinearFilter + generateMipmaps on all maps
 *  - Color-faithful lifelike PBR tuning (roughness 0.56, metalness 0.05, envMapIntensity 0.48)
 *  - Safe LRU GPU Texture Cache (max 9 scientists, never evicts visible or jump-pinned busts)
 *  - Zero black/untextured frame races (waits for color+depth+normal before reveal)
 *  - Accent celestial halo ring, holographic constellation arcs & orbiting micro-particles
 */
export class BustShowcaseManager {
  /**
   * @param {Array<{id: string, portraitUrl?: string, depthUrl?: string, normalUrl?: string, accentHex?: string, align?: string}>} scientists
   * @param {THREE.WebGLRenderer} renderer
   */
  constructor(scientists = [], renderer = null) {
    this.scientists = scientists;
    this.root = new THREE.Group();
    this.root.name = 'bust-showcase-root';

    this._maxAnisotropy = renderer
      ? Math.min(16, renderer.capabilities.getMaxAnisotropy())
      : 8;
    this._loader = new THREE.TextureLoader();

    // Shared ultra-fine curved relief geometry + shared glow sprite
    this._sharedBustGeo = createCurvedBustGeometry(3.60, 4.50, 160, 200);
    this._sharedBackingGeo = createCurvedBustGeometry(3.54, 4.42, 72, 90);
    this._glowTex = createGlowSpriteTexture('#ffffff', '#d4a853');

    // LRU texture cache: id -> { id, map, depth, normal, loadedCount, ready, lastUsed, aborted }
    this._textureCache = new Map();
    this._maxCacheSize = 9;
    this._useCounter = 0;
    this._currentActiveIndex = 0;
    this._pinnedId = null;

    // Lightweight per-scientist scene node
    this._nodes = new Map();
    for (let i = 0; i < scientists.length; i++) {
      const s = scientists[i];
      const node = this._createBustNode(s, i);
      node.group.visible = false;
      this.root.add(node.group);
      this._nodes.set(s.id, node);
    }

    // Preload initial opening scientists right away
    this.preloadAround(0);
  }

  _createBustNode(scientist, index) {
    const group = new THREE.Group();
    group.name = `bust-${scientist.id}`;

    const accentColor = new THREE.Color(scientist.accentHex || '#d4a853');
    const alignSign = scientist.align === 'right' ? -1 : 1; // bust sits opposite panel

    // Interactive inspect pivot (drag-to-rotate applies cleanly here)
    const inspectPivot = new THREE.Group();
    group.add(inspectPivot);

    // 1. Front Color-Faithful Sculpted Relief Bust Mesh
    const frontMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.56,
      metalness: 0.05,
      displacementScale: 0.46,
      displacementBias: -0.18,
      normalScale: new THREE.Vector2(1.22, 1.22),
      transparent: true,
      opacity: 0,
      alphaTest: 0.03,
      depthWrite: true,
      side: THREE.FrontSide,
      envMapIntensity: 0.48,
    });

    const frontMesh = new THREE.Mesh(this._sharedBustGeo, frontMat);
    frontMesh.visible = false;
    frontMesh.renderOrder = 3;
    inspectPivot.add(frontMesh);

    // 2. Dark Patinated Obsidian Sculptural Backing Shell (solid depth when rotated ±26°)
    const backingMat = new THREE.MeshStandardMaterial({
      color: 0x090b12,
      emissive: accentColor.clone().multiplyScalar(0.06),
      roughness: 0.66,
      metalness: 0.32,
      displacementScale: 0.24,
      displacementBias: -0.23,
      transparent: true,
      opacity: 0,
      alphaTest: 0.65,
      depthWrite: false,
      side: THREE.DoubleSide,
      envMapIntensity: 0.4,
    });

    const backingMesh = new THREE.Mesh(this._sharedBackingGeo, backingMat);
    backingMesh.position.z = -0.075;
    backingMesh.visible = false;
    backingMesh.renderOrder = 2;
    inspectPivot.add(backingMesh);

    // 3. Celestial Halo & Constellation Framing strictly behind shoulders (z = -0.82 .. -1.16)
    const haloGroup = new THREE.Group();
    haloGroup.position.set(0, 0.14, -0.82);
    inspectPivot.add(haloGroup);

    // Subtle museum gallery backlight rim sprite behind bust silhouette
    const backAuraMat = new THREE.SpriteMaterial({
      map: this._glowTex,
      color: accentColor,
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    backAuraMat.userData.baseOpacity = 0.24;
    const backAura = new THREE.Sprite(backAuraMat);
    backAura.position.z = -0.34;
    backAura.scale.set(4.4, 4.9, 1);
    backAura.renderOrder = 0;
    haloGroup.add(backAura);

    // Primary delicate accent halo ring
    const haloRingMat = new THREE.MeshBasicMaterial({
      color: accentColor,
      transparent: true,
      opacity: 0.32,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    haloRingMat.userData.baseOpacity = 0.32;
    const haloRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.80, 0.011, 14, 128),
      haloRingMat
    );
    haloRing.renderOrder = 1;
    haloGroup.add(haloRing);

    // Fine inner hairline circle
    const innerCircle = createOrbitLine(1.64, 112, accentColor.getHex(), 0.19);
    innerCircle.rotation.x = Math.PI / 2;
    innerCircle.renderOrder = 1;
    haloGroup.add(innerCircle);

    // Holographic broken constellation arcs + endpoint star beads
    const arcGroup = new THREE.Group();
    haloGroup.add(arcGroup);

    const arcA = createArcLine(2.04, 0.25, Math.PI * 0.62, 48, accentColor.getHex(), 0.34);
    const arcB = createArcLine(2.04, Math.PI + 0.35, Math.PI * 0.52, 48, 0xf8fafc, 0.20);
    const arcC = createArcLine(2.22, -0.65, Math.PI * 0.42, 40, accentColor.getHex(), 0.20);
    arcA.renderOrder = 1;
    arcB.renderOrder = 1;
    arcC.renderOrder = 1;
    arcGroup.add(arcA, arcB, arcC);

    const beadGeo = new THREE.SphereGeometry(0.026, 10, 10);
    const beadMat = new THREE.MeshBasicMaterial({
      color: 0xf8fafc,
      transparent: true,
      opacity: 0.68,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    beadMat.userData.baseOpacity = 0.68;
    const beadAngles = [
      { r: 2.04, a: 0.25 },
      { r: 2.04, a: 0.25 + Math.PI * 0.62 },
      { r: 2.04, a: Math.PI + 0.35 },
      { r: 2.22, a: -0.65 + Math.PI * 0.42 },
    ];
    for (const b of beadAngles) {
      const m = new THREE.Mesh(beadGeo, beadMat);
      m.position.set(Math.cos(b.a) * b.r, Math.sin(b.a) * b.r, 0);
      m.renderOrder = 1;
      arcGroup.add(m);
    }

    // 4. Orbiting glowing micro-particles around the bust silhouette
    const pCount = 58;
    const pPos = new Float32Array(pCount * 3);
    const pSeeds = new Float32Array(pCount * 4);
    let seed = (index + 1) * 9137 + 41;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };

    for (let i = 0; i < pCount; i++) {
      const r = 1.62 + rand() * 0.96;
      const a = rand() * Math.PI * 2;
      const yBase = (rand() - 0.5) * 3.35;
      const spd = (rand() > 0.5 ? 1 : -1) * (0.14 + rand() * 0.22);

      pSeeds[i * 4] = r;
      pSeeds[i * 4 + 1] = a;
      pSeeds[i * 4 + 2] = yBase;
      pSeeds[i * 4 + 3] = spd;

      pPos[i * 3] = Math.cos(a) * r;
      pPos[i * 3 + 1] = yBase;
      pPos[i * 3 + 2] = Math.sin(a) * r * 0.45 - 0.42;
    }

    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      size: 0.066,
      map: this._glowTex,
      color: accentColor.clone().lerp(new THREE.Color(0xffffff), 0.35),
      transparent: true,
      opacity: 0.48,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    pMat.userData.baseOpacity = 0.48;
    const microParticles = new THREE.Points(pGeo, pMat);
    microParticles.renderOrder = 1;
    inspectPivot.add(microParticles);

    const haloFadables = [
      backAuraMat,
      haloRingMat,
      innerCircle.material,
      arcA.material,
      arcB.material,
      arcC.material,
      beadMat,
      pMat,
    ];

    return {
      scientist,
      index,
      alignSign,
      group,
      inspectPivot,
      frontMesh,
      frontMat,
      backingMesh,
      backingMat,
      haloGroup,
      haloRing,
      arcGroup,
      backAura,
      microParticles,
      pGeo,
      pSeeds,
      haloFadables,
      textureFade: 0,
      boundEntry: null,
    };
  }

  /**
   * Ensures a scientist's 3 portrait maps are loading or cached in GPU memory
   * with maximum 16x anisotropic filtering and trilinear mipmapping.
   */
  _ensureTextures(scientist) {
    const id = scientist.id;
    let entry = this._textureCache.get(id);
    if (entry) {
      entry.lastUsed = ++this._useCounter;
      return entry;
    }

    const portraitUrl = scientist.portraitUrl || `/portraits/${id}.png`;
    const depthUrl = scientist.depthUrl || `/portraits/${id}_depth.png`;
    const normalUrl = scientist.normalUrl || `/portraits/${id}_normal.png`;

    entry = {
      id,
      map: null,
      depth: null,
      normal: null,
      loadedCount: 0,
      ready: false,
      aborted: false,
      lastUsed: ++this._useCounter,
    };
    this._textureCache.set(id, entry);

    const onPartLoaded = () => {
      if (entry.aborted) return;
      entry.loadedCount += 1;
      // Reveal cleanly once all 3 maps (or fallback on error) have resolved so bust never pops flat->3D
      if (entry.map && entry.loadedCount >= 3) {
        entry.ready = true;
      }
      const node = this._nodes.get(id);
      if (node && entry.ready) {
        this._bindEntryToNode(node, entry);
      }
    };

    const loadTex = (url, isColor, slot) => {
      this._loader.load(
        url,
        (tex) => {
          if (entry.aborted) {
            tex.dispose();
            return;
          }
          tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
          tex.anisotropy = this._maxAnisotropy;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.generateMipmaps = true;
          tex.wrapS = THREE.ClampToEdgeWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.needsUpdate = true;
          entry[slot] = tex;
          onPartLoaded();
        },
        undefined,
        () => {
          onPartLoaded();
        }
      );
    };

    loadTex(portraitUrl, true, 'map');
    loadTex(depthUrl, false, 'depth');
    loadTex(normalUrl, false, 'normal');

    this._evictIfNeeded();
    return entry;
  }

  _bindEntryToNode(node, entry) {
    let dirty = false;
    if (entry.map && node.frontMat.map !== entry.map) {
      node.frontMat.map = entry.map;
      node.backingMat.map = entry.map;
      dirty = true;
    }
    if (entry.depth && node.frontMat.displacementMap !== entry.depth) {
      node.frontMat.displacementMap = entry.depth;
      node.backingMat.displacementMap = entry.depth;
      dirty = true;
    }
    if (entry.normal && node.frontMat.normalMap !== entry.normal) {
      node.frontMat.normalMap = entry.normal;
      dirty = true;
    }
    if (dirty) {
      node.frontMat.needsUpdate = true;
      node.backingMat.needsUpdate = true;
    }
    node.boundEntry = entry;
  }

  _unbindNode(node) {
    if (!node.boundEntry) return;
    node.frontMesh.visible = false;
    node.backingMesh.visible = false;
    node.frontMat.map = null;
    node.frontMat.displacementMap = null;
    node.frontMat.normalMap = null;
    node.backingMat.map = null;
    node.backingMat.displacementMap = null;
    node.frontMat.needsUpdate = true;
    node.backingMat.needsUpdate = true;
    node.boundEntry = null;
    node.textureFade = 0;
  }

  _evictIfNeeded() {
    if (this._textureCache.size <= this._maxCacheSize) return;

    // Protect active window (-2 .. +3), jump-pinned destination, and any currently visible node!
    const protectedIds = new Set();
    if (this._pinnedId) protectedIds.add(this._pinnedId);
    for (
      let i = Math.max(0, this._currentActiveIndex - 2);
      i <= Math.min(this.scientists.length - 1, this._currentActiveIndex + 3);
      i++
    ) {
      protectedIds.add(this.scientists[i].id);
    }

    const candidates = Array.from(this._textureCache.values())
      .filter((e) => {
        if (protectedIds.has(e.id)) return false;
        const node = this._nodes.get(e.id);
        return !(node && node.group.visible);
      })
      .sort((a, b) => a.lastUsed - b.lastUsed);

    while (this._textureCache.size > this._maxCacheSize && candidates.length > 0) {
      const oldest = candidates.shift();
      oldest.aborted = true;
      const node = this._nodes.get(oldest.id);
      if (node) this._unbindNode(node);
      if (oldest.map) oldest.map.dispose();
      if (oldest.depth) oldest.depth.dispose();
      if (oldest.normal) oldest.normal.dispose();
      this._textureCache.delete(oldest.id);
    }
  }

  /**
   * Pins a jump destination scientist so drawer/rail jumps keep its textures hot
   * and zero-latency while scrolling across intermediate chapters.
   */
  setPinnedId(id) {
    this._pinnedId = id || null;
  }

  /**
   * Preloads textures for scientists around `centerIndex` (window -2 .. +3).
   */
  preloadAround(centerIndex) {
    if (!this.scientists.length) return;
    const clamped = clamp(centerIndex, 0, this.scientists.length - 1);
    this._currentActiveIndex = clamped;

    const offsets = [0, 1, -1, 2, -2, 3];
    for (const off of offsets) {
      const idx = clamped + off;
      if (idx >= 0 && idx < this.scientists.length) {
        this._ensureTextures(this.scientists[idx]);
      }
    }
    this._evictIfNeeded();
  }

  /**
   * Updates every scientist bust's visibility, entrance/exit motion,
   * drag-to-inspect orientation, voice reactivity, and halo choreography.
   */
  update({
    elapsed,
    dt,
    weights,
    progresses,
    getStageTargetPosition,
    dragRotX = 0,
    dragRotY = 0,
    audioAmp = 0,
    skipTransientLoads = false,
  }) {
    for (let i = 0; i < this.scientists.length; i++) {
      const s = this.scientists[i];
      const node = this._nodes.get(s.id);
      const w = clamp(weights[s.id] || 0, 0, 1);

      if (w <= 0.002) {
        node.group.visible = false;
        continue;
      }

      // During rapid programmatic jumps, only fetch textures for pinned target or already-cached busts
      let entry = this._textureCache.get(s.id);
      if (!entry && (!skipTransientLoads || s.id === this._pinnedId)) {
        entry = this._ensureTextures(s);
      } else if (entry) {
        entry.lastUsed = ++this._useCounter;
      }

      if (entry && entry.ready && node.boundEntry !== entry) {
        this._bindEntryToNode(node, entry);
      }

      node.group.visible = true;
      const eased = easeOutCubic(w);
      const scrollProg = clamp(progresses[s.id] || 0, 0, 1);
      const target = getStageTargetPosition(s.id);

      const hasValidTexture = Boolean(entry && entry.ready && node.frontMat.map);
      if (hasValidTexture) {
        node.textureFade = Math.min(1, node.textureFade + dt * 6.0);
      } else {
        node.textureFade = 0;
      }

      const bustAlpha = eased * node.textureFade;

      // Cinematic 3D sweep-in from depth + graceful lateral glide
      const exitDepth = (1 - eased) * 2.5;
      const exitDriftX = (1 - eased) * 0.52 * node.alignSign;
      const exitDriftY = (1 - eased) * -0.24;
      const floatY = Math.sin(elapsed * 0.85 + i * 1.1) * 0.05;

      node.group.position.set(
        target.x + exitDriftX,
        target.y + exitDriftY + floatY,
        target.z - exitDepth
      );

      // Smooth scale ramp without popping
      const scale = target.scale * (0.28 + 0.72 * eased);
      node.group.scale.setScalar(scale);

      // Dignified museum 3/4 presentation + scroll sweep + interactive drag-to-inspect
      const transitionSpin = (1 - eased) * 0.32 * node.alignSign;
      const idleYaw = -node.alignSign * 0.075 + (scrollProg - 0.5) * 0.15 + Math.sin(elapsed * 0.45 + i) * 0.03;
      const idlePitch = 0.015 + Math.cos(elapsed * 0.38 + i) * 0.018 + (scrollProg - 0.5) * -0.035;

      node.inspectPivot.rotation.y = idleYaw + transitionSpin + dragRotY;
      node.inspectPivot.rotation.x = idlePitch + dragRotX;

      // Guard mesh visibility strictly on texture readiness so untextured flashes are impossible
      const showBust = hasValidTexture && bustAlpha > 0.01;
      node.frontMesh.visible = showBust;
      node.backingMesh.visible = showBust;
      node.frontMat.opacity = bustAlpha;
      node.backingMat.opacity = bustAlpha * 0.92;
      node.frontMat.displacementScale = 0.46 + audioAmp * 0.025;

      // Modulate behind-shoulders celestial halo & voice pulse
      const haloIntensity = 1 + audioAmp * 0.48;
      for (let m = 0; m < node.haloFadables.length; m++) {
        const mat = node.haloFadables[m];
        mat.opacity = Math.min(1, mat.userData.baseOpacity * eased * haloIntensity);
      }

      const haloPulse = 1 + Math.sin(elapsed * 1.4 + i) * 0.018 + audioAmp * 0.1;
      node.haloRing.scale.setScalar(haloPulse);
      node.haloRing.rotation.z = elapsed * 0.08 + scrollProg * 0.48;
      node.arcGroup.rotation.z = -elapsed * 0.12 - scrollProg * 0.65;

      const auraScale = 1 + audioAmp * 0.22;
      node.backAura.scale.set(4.4 * auraScale, 4.9 * auraScale, 1);

      // Orbiting micro-particles swirl gently faster during transitions & speech
      const swirlBoost = 1 + (1 - eased) * 2.2 + audioAmp * 1.05;
      const pAttr = node.pGeo.attributes.position;
      const seeds = node.pSeeds;
      for (let p = 0; p < pAttr.count; p++) {
        const r = seeds[p * 4] * (0.94 + (1 - eased) * 0.22 + audioAmp * 0.045);
        const a = seeds[p * 4 + 1] + elapsed * seeds[p * 4 + 3] * swirlBoost + scrollProg * 0.75;
        const y0 = seeds[p * 4 + 2] + Math.sin(elapsed * 0.75 + p) * 0.075;
        pAttr.setXYZ(p, Math.cos(a) * r, y0, Math.sin(a) * r * 0.42 - 0.38);
      }
      pAttr.needsUpdate = true;
    }
  }

  dispose() {
    for (const entry of this._textureCache.values()) {
      entry.aborted = true;
      if (entry.map) entry.map.dispose();
      if (entry.depth) entry.depth.dispose();
      if (entry.normal) entry.normal.dispose();
    }
    this._textureCache.clear();

    for (const node of this._nodes.values()) {
      node.frontMat.dispose();
      node.backingMat.dispose();
      node.haloGroup.traverse((obj) => {
        if (
          obj.geometry &&
          obj.geometry !== this._sharedBustGeo &&
          obj.geometry !== this._sharedBackingGeo
        ) {
          obj.geometry.dispose();
        }
        if (obj.material) obj.material.dispose();
      });
      node.pGeo.dispose();
      node.microParticles.material.dispose();
    }

    this._sharedBustGeo.dispose();
    this._sharedBackingGeo.dispose();
    this._glowTex.dispose();
  }
}
