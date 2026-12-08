import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { createHeroAstrolabe } from './sculptures/heroAstrolabe.js';
import { BustShowcaseManager } from './ScientistBust.js';
import { InteractiveCosmos } from './InteractiveCosmos.js';
import {
  clamp,
  createGlowSpriteTexture,
  damp,
  easeOutCubic,
  lerp,
} from './sculptures/utils.js';

const DEFAULT_BG = '#050609';
const DEFAULT_ACCENT = '#d4a853';

export class SceneManager {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {Array<{id: string, accentHex?: string, bgTintHex?: string, align?: string, portraitUrl?: string, depthUrl?: string, normalUrl?: string}>} scientists
   * @param {{ onCanvasClick?: (xRatio: number) => void, onFirstInteract?: () => void }} [callbacks]
   */
  constructor(canvas, scientists = [], callbacks = {}) {
    if (!canvas) {
      throw new Error('SceneManager: #webgl-canvas element not found.');
    }

    this.canvas = canvas;
    this.scientists = scientists;
    this._scientistIndexById = new Map(scientists.map((s, idx) => [s.id, idx]));
    this._tickCallback = null;
    this._rafId = null;
    this._isDisposed = false;
    this._reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Build stage visual palette & framing lookup dynamically for Hero + all 20 scientists + Outro
    this._stageMeta = new Map();
    this._stageMeta.set('hero', {
      bg: new THREE.Color('#05060a'),
      accent: new THREE.Color('#d4a853'),
      align: 'center',
      xRatio: 0.0,
      y: 0.04,
      z: -0.55,
      scale: 1.15,
    });
    this._stageMeta.set('outro', {
      bg: new THREE.Color('#05060b'),
      accent: new THREE.Color('#d4a853'),
      align: 'center',
      xRatio: 0.0,
      y: 0.12,
      z: -0.95,
      scale: 1.04,
    });

    for (const s of scientists) {
      const align = s.align || 'left';
      // Place larger 3.60×4.50 3D bust cleanly opposite the editorial panel with generous HUD/rail breathing room
      const xRatio = align === 'right' ? -0.43 : 0.42;
      this._stageMeta.set(s.id, {
        bg: new THREE.Color(s.bgTintHex || DEFAULT_BG),
        accent: new THREE.Color(s.accentHex || DEFAULT_ACCENT),
        align,
        xRatio,
        y: -0.02,
        z: 0.0,
        scale: 1.03,
      });
    }

    // Core WebGL renderer (60fps museum quality)
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    // Scene & Cosmic Fog
    this.scene = new THREE.Scene();
    this._currentBg = new THREE.Color('#05060a');
    this._targetBg = new THREE.Color('#05060a');
    this._currentAccent = new THREE.Color('#d4a853');
    this._targetAccent = new THREE.Color('#d4a853');

    this.scene.background = this._currentBg;
    this.scene.fog = new THREE.FogExp2(this._currentBg.getHex(), 0.042);

    // Camera
    this.camera = new THREE.PerspectiveCamera(
      42,
      window.innerWidth / Math.max(1, window.innerHeight),
      0.1,
      80
    );
    this._baseCamZ = 7.4;
    this.camera.position.set(0, 0, this._baseCamZ);

    // Procedural Studio PMREM Environment for museum reflections on marble, bronze & gold
    this._pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this._pmremGenerator.compileEquirectangularShader();
    const roomEnv = new RoomEnvironment();
    this._envRenderTarget = this._pmremGenerator.fromScene(roomEnv, 0.04);
    this.scene.environment = this._envRenderTarget.texture;
    roomEnv.dispose();

    // Museum Gallery Lighting Rig
    this._setupLights();

    // Multi-depth cosmic starfield backdrop
    this._setupStarfield();

    // Stage Root (Hero/Outro Astrolabe + 20 Volumetric 3D Scientist Busts)
    this._stageRoot = new THREE.Group();
    this.scene.add(this._stageRoot);

    this._heroAstrolabe = createHeroAstrolabe();
    this._heroAstrolabe.group.visible = true;
    this._stageRoot.add(this._heroAstrolabe.group);

    this._bustShowcase = new BustShowcaseManager(scientists, this.renderer);
    this._stageRoot.add(this._bustShowcase.root);

    // Interactive Cosmos (drag-to-inspect, museum cursor spotlight, stardust wake, click ripples)
    this._interactiveCosmos = new InteractiveCosmos({
      canvas: this.canvas,
      scene: this.scene,
      camera: this.camera,
      onCanvasClick: callbacks.onCanvasClick,
      onFirstInteract: callbacks.onFirstInteract,
    });

    // Dynamic stage weights & scroll progress maps across all stages
    this._activeStage = 'hero';
    this._jumpTargetStage = null;
    this._weights = { hero: 1, outro: 0 };
    this._progresses = { hero: 0, outro: 0 };
    for (const s of scientists) {
      this._weights[s.id] = 0;
      this._progresses[s.id] = 0;
    }
    this._smoothedWeights = { ...this._weights };
    this._smoothedProgresses = { ...this._progresses };

    // Mouse parallax & voice reactivity state
    this._pointerTarget = { x: 0, y: 0 };
    this._pointerCurrent = { x: 0, y: 0 };
    this._targetAudio = 0;
    this._smoothedAudio = 0;
    this._accentLightPos = new THREE.Vector3(0, 0.4, 2.3);
    this._rimLightX = -4.6;

    // Responsive viewport metrics
    this._viewportWidth = window.innerWidth;
    this._viewportHeight = window.innerHeight;
    this._isMobile = this._viewportWidth <= 900;
    this._frustumHalfWidth = 4.5;
    this._updateViewportMetrics();

    // Clock & Bound Listeners
    this._lastTime = performance.now();
    this._elapsed = 0;

    this._onResize = this._handleResize.bind(this);
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerLeave = this._handlePointerLeave.bind(this);
    this._animate = this._animate.bind(this);
    this._getStageTargetPositionBound = this._getStageTargetPosition.bind(this);

    window.addEventListener('resize', this._onResize, { passive: true });
    window.addEventListener('pointermove', this._onPointerMove, { passive: true });
    window.addEventListener('pointerleave', this._onPointerLeave, { passive: true });

    // Initial Hero pose
    this._applyStageTransforms(0, 0.016);
  }

  _setupLights() {
    // Soft cool museum gallery fill preserving lifelike skin warmth & rich dark drapery detail
    this._hemiLight = new THREE.HemisphereLight(0xe4eeff, 0x161b29, 0.78);
    this.scene.add(this._hemiLight);

    // Balanced neutral-warm museum key light (crisp contrast, zero white forehead blowout)
    this._keyLight = new THREE.DirectionalLight(0xfff8f0, 1.32);
    this._keyLight.position.set(3.4, 4.8, 5.8);
    this.scene.add(this._keyLight);

    // Subtle scientist accent gallery rim light flanking the outer silhouette
    this._rimLight = new THREE.DirectionalLight(0xd4a853, 1.18);
    this._rimLight.position.set(-4.6, 2.4, -2.6);
    this.scene.add(this._rimLight);

    // Subtle local accent point light (pulses softly when scientist speaks without tinting frontal skin)
    this._accentLight = new THREE.PointLight(0xd4a853, 1.45, 11.5, 1.6);
    this._accentLight.position.set(0, 0.45, 1.65);
    this.scene.add(this._accentLight);
  }

  _setupStarfield() {
    this._starGroup = new THREE.Group();
    this.scene.add(this._starGroup);

    const starTex = createGlowSpriteTexture('#ffffff', '#94a3b8');

    // Deep distant crisp starfield
    this._deepStars = this._createStarLayer({
      count: 680,
      spreadX: 28,
      spreadY: 20,
      minZ: -26,
      maxZ: -8,
      size: 0.09,
      opacity: 0.42,
      texture: starTex,
    });
    this._starGroup.add(this._deepStars);

    // Mid-depth warm/cool parallax stars
    this._midStars = this._createStarLayer({
      count: 250,
      spreadX: 18,
      spreadY: 13,
      minZ: -12,
      maxZ: -3.2,
      size: 0.11,
      opacity: 0.27,
      texture: starTex,
    });
    this._starGroup.add(this._midStars);
  }

  _createStarLayer({ count, spreadX, spreadY, minZ, maxZ, size, opacity, texture }) {
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const palette = [
      new THREE.Color(0xf8fafc),
      new THREE.Color(0xe2e8f0),
      new THREE.Color(0xfef3c7),
      new THREE.Color(0xbfdbfe),
    ];

    let seed = count * 7919 + 131;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };

    for (let i = 0; i < count; i++) {
      positions[i * 3] = (rand() - 0.5) * spreadX;
      positions[i * 3 + 1] = (rand() - 0.5) * spreadY;
      positions[i * 3 + 2] = lerp(minZ, maxZ, rand());

      const col = palette[Math.floor(rand() * palette.length)];
      const dim = 0.55 + rand() * 0.45;
      colors[i * 3] = col.r * dim;
      colors[i * 3 + 1] = col.g * dim;
      colors[i * 3 + 2] = col.b * dim;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size,
      map: texture,
      vertexColors: true,
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });

    return new THREE.Points(geo, mat);
  }

  _updateViewportMetrics() {
    this._viewportWidth = window.innerWidth;
    this._viewportHeight = Math.max(1, window.innerHeight);
    this._isMobile = this._viewportWidth <= 900;

    const aspect = this._viewportWidth / this._viewportHeight;
    this.camera.fov = this._isMobile ? 48 : aspect < 1.35 ? 45 : 42;
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();

    const halfHeight = this._baseCamZ * Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5));
    this._frustumHalfWidth = halfHeight * aspect;
  }

  _handleResize() {
    this._updateViewportMetrics();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(this._viewportWidth, this._viewportHeight, false);
  }

  _handlePointerMove(e) {
    if (this._reducedMotion) return;
    const nx = (e.clientX / Math.max(1, this._viewportWidth)) * 2 - 1;
    const ny = (e.clientY / Math.max(1, this._viewportHeight)) * 2 - 1;
    this._pointerTarget.x = clamp(nx, -1, 1);
    this._pointerTarget.y = clamp(ny, -1, 1);
  }

  _handlePointerLeave() {
    this._pointerTarget.x = 0;
    this._pointerTarget.y = 0;
  }

  /**
   * Registers an optional per-frame callback executed inside the single rAF loop.
   */
  setTickCallback(cb) {
    this._tickCallback = typeof cb === 'function' ? cb : null;
  }

  /**
   * Receives voice amplitude [0..1] for subtle active-bust glow & halo pulse.
   */
  setAudioLevel(amp) {
    this._targetAudio = Number.isFinite(amp) ? clamp(amp, 0, 1) : 0;
  }

  /**
   * Prioritizes LRU texture preloading around a scientist stage id or index,
   * optionally pinning a jump destination so intermediate scrolling never evicts it.
   */
  preloadForStage(stageId, { pin = false } = {}) {
    if (pin) {
      this._bustShowcase.setPinnedId(this._scientistIndexById.has(stageId) ? stageId : null);
    }
    const idx = this._scientistIndexById.get(stageId);
    if (idx !== undefined) {
      this._bustShowcase.preloadAround(idx);
    } else if (stageId === 'hero') {
      this._bustShowcase.preloadAround(0);
    } else if (stageId === 'outro' && this.scientists.length > 0) {
      this._bustShowcase.preloadAround(this.scientists.length - 1);
    }
  }

  /**
   * Informs SceneManager when a rapid programmatic jump (drawer/rail) is underway
   * so transient skipped chapters don't thrash GPU textures.
   */
  setProgrammaticJump(targetStageId) {
    this._jumpTargetStage = targetStageId || null;
    this._bustShowcase.setPinnedId(
      targetStageId && this._scientistIndexById.has(targetStageId) ? targetStageId : null
    );
    if (targetStageId) {
      this.preloadForStage(targetStageId, { pin: true });
    }
  }

  /**
   * Updates target stage weights, internal scroll progresses, and active stage palette.
   */
  setStageState({ weights, progresses, activeStage } = {}) {
    if (weights) {
      for (const key of Object.keys(this._weights)) {
        if (typeof weights[key] === 'number') {
          this._weights[key] = clamp(weights[key], 0, 1);
        }
      }
    }
    if (progresses) {
      for (const key of Object.keys(this._progresses)) {
        if (typeof progresses[key] === 'number') {
          this._progresses[key] = clamp(progresses[key], 0, 1);
        }
      }
    }
    if (activeStage && this._stageMeta.has(activeStage)) {
      if (activeStage !== this._activeStage) {
        this._activeStage = activeStage;
        if (!this._jumpTargetStage || activeStage === this._jumpTargetStage) {
          this.preloadForStage(activeStage);
        }
      }
      const meta = this._stageMeta.get(activeStage);
      this._targetBg.copy(meta.bg);
      this._targetAccent.copy(meta.accent);
    }
  }

  _getStageTargetPosition(stageId) {
    const meta = this._stageMeta.get(stageId) || this._stageMeta.get('hero');

    if (this._isMobile) {
      const isCenterStage = stageId === 'hero' || stageId === 'outro';
      const narrowFit = clamp(this._frustumHalfWidth / 2.25, 0.58, 0.84);
      return {
        x: 0,
        y: isCenterStage ? 0.14 : 0.70,
        z: meta.z - 0.9,
        scale: meta.scale * (isCenterStage ? narrowFit : Math.min(0.66, narrowFit * 0.94)),
      };
    }

    const maxOffset = Math.min(2.35, Math.max(1.45, this._frustumHalfWidth * 0.46));
    const x = clamp(this._frustumHalfWidth * meta.xRatio, -maxOffset, maxOffset);
    const widthScale = this._viewportWidth < 1200 ? 0.85 : this._viewportWidth < 1360 ? 0.94 : 1.0;

    return {
      x,
      y: meta.y,
      z: meta.z,
      scale: meta.scale * widthScale,
    };
  }

  _applyStageTransforms(elapsed, dt) {
    const smoothLambda = this._reducedMotion ? 16 : 9.8;
    for (const key of Object.keys(this._weights)) {
      this._smoothedWeights[key] = damp(this._smoothedWeights[key], this._weights[key], smoothLambda, dt);
      this._smoothedProgresses[key] = damp(
        this._smoothedProgresses[key],
        this._progresses[key],
        smoothLambda,
        dt
      );
    }

    const drag = this._interactiveCosmos.getDragRotation();

    // 1. Hero & Outro share the golden Celestial Astrolabe
    const heroW = this._smoothedWeights.hero || 0;
    const outroW = this._smoothedWeights.outro || 0;
    const astrolabeW = Math.max(heroW, outroW);
    const isOutroDominant = outroW > heroW;
    const astrolabeTarget = this._getStageTargetPosition(isOutroDominant ? 'outro' : 'hero');
    const astrolabeEase = easeOutCubic(astrolabeW);

    this._heroAstrolabe.setPresence(astrolabeW, astrolabeTarget.scale);
    if (this._heroAstrolabe.group.visible) {
      this._heroAstrolabe.group.position.set(
        astrolabeTarget.x,
        astrolabeTarget.y - (1 - astrolabeEase) * 0.25,
        astrolabeTarget.z - (1 - astrolabeEase) * 2.2
      );
      this._heroAstrolabe.group.rotation.y = drag.yaw * 0.9;
      this._heroAstrolabe.group.rotation.x = drag.pitch * 0.8;
      const astroProg = isOutroDominant
        ? 0.25 + (this._smoothedProgresses.outro || 0) * 0.35
        : (this._smoothedProgresses.hero || 0);
      this._heroAstrolabe.update(elapsed, dt, astroProg, this._smoothedAudio);
    }

    // 2. All 20 Volumetric 3D Scientist Busts
    this._bustShowcase.update({
      elapsed,
      dt,
      weights: this._smoothedWeights,
      progresses: this._smoothedProgresses,
      getStageTargetPosition: this._getStageTargetPositionBound,
      dragRotX: drag.pitch,
      dragRotY: drag.yaw,
      audioAmp: this._smoothedAudio,
      skipTransientLoads: Boolean(this._jumpTargetStage),
    });
  }

  _animate(now) {
    if (this._isDisposed) return;
    this._rafId = requestAnimationFrame(this._animate);

    const rawDt = (now - this._lastTime) * 0.001;
    this._lastTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), 0.05);
    this._elapsed += this._reducedMotion ? dt * 0.25 : dt;

    // External per-frame sync (audio amplitude -> SceneManager & HUD visualizer)
    if (this._tickCallback) {
      this._tickCallback(this._elapsed, dt);
    }

    // Smooth voice reactivity envelope
    const audioLambda = this._targetAudio > this._smoothedAudio ? 15 : 5.5;
    this._smoothedAudio = damp(this._smoothedAudio, this._targetAudio, audioLambda, dt);

    // Smoothly interpolate cosmic background, fog, rim light & interactive accent color
    const colorLerp = 1 - Math.exp(-3.6 * dt);
    this._currentBg.lerp(this._targetBg, colorLerp);
    this._currentAccent.lerp(this._targetAccent, colorLerp);
    this.scene.fog.color.copy(this._currentBg);
    this._rimLight.color.copy(this._currentAccent);
    this._accentLight.color.copy(this._currentAccent);
    this._interactiveCosmos.setAccentColor(this._currentAccent);

    // Track subtle local accent point light toward outer shoulder side of active bust
    const activeTarget = this._getStageTargetPosition(this._activeStage);
    const rimSideOffset = activeTarget.x >= 0 ? 0.85 : -0.85;
    this._accentLightPos.x = damp(this._accentLightPos.x, activeTarget.x + rimSideOffset, 4.8, dt);
    this._accentLightPos.y = damp(this._accentLightPos.y, activeTarget.y + 0.55, 4.8, dt);
    this._accentLightPos.z = damp(this._accentLightPos.z, activeTarget.z + 1.55, 4.8, dt);
    this._accentLight.position.copy(this._accentLightPos);
    this._accentLight.intensity = 1.45 + this._smoothedAudio * 1.25;

    // Rim light subtly flanks the outer side of the active bust for gallery chiaroscuro
    const targetRimX = activeTarget.x >= 0 ? 4.8 : -4.8;
    this._rimLightX = damp(this._rimLightX, targetRimX, 3.2, dt);
    this._rimLight.position.set(this._rimLightX, 2.4, -2.4);

    // Subtle smooth mouse parallax
    this._pointerCurrent.x = damp(this._pointerCurrent.x, this._pointerTarget.x, 4.4, dt);
    this._pointerCurrent.y = damp(this._pointerCurrent.y, this._pointerTarget.y, 4.4, dt);

    const maxParallaxX = this._isMobile ? 0.12 : 0.36;
    const maxParallaxY = this._isMobile ? 0.08 : 0.22;
    this.camera.position.x = this._pointerCurrent.x * maxParallaxX;
    this.camera.position.y = -this._pointerCurrent.y * maxParallaxY;
    this.camera.position.z = this._baseCamZ;
    this.camera.lookAt(
      this._pointerCurrent.x * 0.1,
      -this._pointerCurrent.y * 0.06,
      0
    );

    // Subtle gentle stage parallax rotation (combined cleanly with drag-to-inspect on each bust)
    this._stageRoot.rotation.y = this._pointerCurrent.x * 0.12;
    this._stageRoot.rotation.x = this._pointerCurrent.y * 0.08;

    // Serene deep starfield drift
    this._deepStars.rotation.y = this._elapsed * 0.007;
    this._deepStars.rotation.x = this._elapsed * 0.0025;
    this._midStars.rotation.y = -this._elapsed * 0.013;

    // Update interactive playground (spotlight, drag spring, stardust wake, click ripples)
    this._interactiveCosmos.update(this._elapsed, dt, activeTarget, this._smoothedAudio);

    // Update Hero Astrolabe & 20 Volumetric Scientist Busts
    this._applyStageTransforms(this._elapsed, dt);

    this.renderer.render(this.scene, this.camera);
  }

  start() {
    if (this._rafId !== null || this._isDisposed) return;
    this._lastTime = performance.now();
    this._rafId = requestAnimationFrame(this._animate);
  }

  dispose() {
    this._isDisposed = true;
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }

    window.removeEventListener('resize', this._onResize);
    window.removeEventListener('pointermove', this._onPointerMove);
    window.removeEventListener('pointerleave', this._onPointerLeave);

    this._interactiveCosmos.dispose();
    this._bustShowcase.dispose();
    this._heroAstrolabe.dispose();

    this._deepStars.geometry.dispose();
    this._deepStars.material.dispose();
    this._midStars.geometry.dispose();
    this._midStars.material.dispose();

    if (this._envRenderTarget) this._envRenderTarget.dispose();
    if (this._pmremGenerator) this._pmremGenerator.dispose();
    this.renderer.dispose();
  }
}

export default SceneManager;
