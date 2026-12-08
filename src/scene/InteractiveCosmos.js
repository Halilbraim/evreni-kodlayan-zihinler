import * as THREE from 'three';
import { clamp, createGlowSpriteTexture, damp, easeOutCubic } from './sculptures/utils.js';

const MAX_DRAG_YAW = THREE.MathUtils.degToRad(26);   // ±26° solid sculptural inspection without relief folding
const MAX_DRAG_PITCH = THREE.MathUtils.degToRad(15); // ±15° vertical bust inspection
const SPRING_RETURN_DELAY_SEC = 1.4;
const BURST_PARTICLES_PER_CLICK = 36;
const MAX_CONCURRENT_BURSTS = 6;
const TRAIL_COUNT = 28;

/**
 * Interactive 3D Playground Engine:
 *  1. Drag-to-inspect 3D bust / astrolabe (±42° yaw, ±22° pitch) with 1.4s hold & spring physics return
 *  2. Real-time museum cursor spotlight gliding over the sculpted normal-mapped surface
 *  3. Magnetic interactive cosmic stardust wake + subtle cursor sparkle trail
 *  4. Click-anywhere celestial shockwave ring + 36-particle radial burst
 */
export class InteractiveCosmos {
  constructor({ canvas, scene, camera, onCanvasClick, onFirstInteract }) {
    this.canvas = canvas;
    this.scene = scene;
    this.camera = camera;
    this._onCanvasClick = onCanvasClick;
    this._onFirstInteract = onFirstInteract;
    this._hasInteracted = false;

    this._accentColor = new THREE.Color('#d4a853');
    this._glowTex = createGlowSpriteTexture('#ffffff', '#d4a853');

    // Raycast projection plane (at z = 0.45 in front of active sculpture center)
    this._raycaster = new THREE.Raycaster();
    this._ndc = new THREE.Vector2();
    this._interactPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -0.45);
    this._cursorWorld = new THREE.Vector3(0, 0, 0.45);
    this._cursorTargetWorld = new THREE.Vector3(0, 0, 0.45);
    this._prevCursorWorld = new THREE.Vector3(0, 0, 0.45);
    this._cursorVelocity = new THREE.Vector3();
    this._pointerActive = false;

    // Drag-to-inspect spring state
    this._pointerDown = false;
    this._isDragging = false;
    this._activePointerId = null;
    this._downX = 0;
    this._downY = 0;
    this._lastX = 0;
    this._lastY = 0;
    this._dragTargetYaw = 0;
    this._dragTargetPitch = 0;
    this._dragYaw = 0;
    this._dragPitch = 0;
    this._springVelYaw = 0;
    this._springVelPitch = 0;
    this._releaseIdleTimer = 0;

    // Group holding all interactive effects
    this.group = new THREE.Group();
    this.group.name = 'interactive-cosmos';
    this.scene.add(this.group);

    // 1. Dynamic Museum Cursor Spotlight (neutral-warm gallery beam preserving lifelike skin & fabric colors)
    this.cursorSpotlight = new THREE.PointLight(0xfff9f0, 1.9, 9.5, 1.55);
    this.cursorSpotlight.position.set(0.6, 0.5, 2.35);
    this.scene.add(this.cursorSpotlight);

    // 2. Magnetic Reactive Stardust Field (210 drifting motes reacting smoothly to cursor wake)
    this._setupReactiveDust();

    // 3. Delicate Cursor Sparkle Trail (ring buffer of 28 soft fading motes)
    this._setupCursorTrail();

    // 4. Pooled Click Shockwave Rings + 36-Particle Bursts (zero runtime GC allocation!)
    this._setupBurstPool();

    // Bind canvas & window pointer events
    this.canvas.style.cursor = 'grab';
    this._onPointerDown = this._handlePointerDown.bind(this);
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerUp = this._handlePointerUp.bind(this);
    this._onPointerLeave = this._handlePointerLeave.bind(this);

    this.canvas.addEventListener('pointerdown', this._onPointerDown);
    window.addEventListener('pointermove', this._onPointerMove, { passive: true });
    window.addEventListener('pointerup', this._onPointerUp, { passive: true });
    window.addEventListener('pointercancel', this._onPointerUp, { passive: true });
    window.addEventListener('pointerleave', this._onPointerLeave, { passive: true });
  }

  _setupReactiveDust() {
    const count = 210;
    this._dustCount = count;
    this._dustBase = new Float32Array(count * 3);
    this._dustPos = new Float32Array(count * 3);
    this._dustVel = new Float32Array(count * 3);
    this._dustPhase = new Float32Array(count);

    let seed = 77319;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };

    for (let i = 0; i < count; i++) {
      const x = (rand() - 0.5) * 13.5;
      const y = (rand() - 0.5) * 8.2;
      const z = -3.4 + rand() * 5.2;

      this._dustBase[i * 3] = x;
      this._dustBase[i * 3 + 1] = y;
      this._dustBase[i * 3 + 2] = z;

      this._dustPos[i * 3] = x;
      this._dustPos[i * 3 + 1] = y;
      this._dustPos[i * 3 + 2] = z;

      this._dustPhase[i] = rand() * Math.PI * 2;
    }

    this._dustGeo = new THREE.BufferGeometry();
    this._dustGeo.setAttribute('position', new THREE.BufferAttribute(this._dustPos, 3));

    this._dustMat = new THREE.PointsMaterial({
      size: 0.072,
      map: this._glowTex,
      color: 0xd4a853,
      transparent: true,
      opacity: 0.28,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });

    this._dustMesh = new THREE.Points(this._dustGeo, this._dustMat);
    this.group.add(this._dustMesh);
  }

  _setupCursorTrail() {
    this._trailPos = new Float32Array(TRAIL_COUNT * 3);
    this._trailCol = new Float32Array(TRAIL_COUNT * 3);
    this._trailLife = new Float32Array(TRAIL_COUNT); // 0 = dead, 1 = fresh
    this._trailVel = new Float32Array(TRAIL_COUNT * 3);
    this._trailHead = 0;
    this._trailEmitAccum = 0;

    for (let i = 0; i < TRAIL_COUNT; i++) {
      this._trailPos[i * 3 + 2] = -999;
      this._trailLife[i] = 0;
    }

    this._trailGeo = new THREE.BufferGeometry();
    this._trailGeo.setAttribute('position', new THREE.BufferAttribute(this._trailPos, 3));
    this._trailGeo.setAttribute('color', new THREE.BufferAttribute(this._trailCol, 3));

    this._trailMat = new THREE.PointsMaterial({
      size: 0.11,
      map: this._glowTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });

    this._trailPoints = new THREE.Points(this._trailGeo, this._trailMat);
    this._trailPoints.renderOrder = 15;
    this.group.add(this._trailPoints);
  }

  _setupBurstPool() {
    this._bursts = [];
    const ringGeo = new THREE.RingGeometry(0.86, 1.0, 64);

    for (let b = 0; b < MAX_CONCURRENT_BURSTS; b++) {
      const holder = new THREE.Group();
      holder.visible = false;
      this.group.add(holder);

      // Outer expanding celestial shockwave ring
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0xd4a853,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const ringMesh = new THREE.Mesh(ringGeo, ringMat);
      ringMesh.renderOrder = 14;
      holder.add(ringMesh);

      // Inner delicate crisp white flash ring
      const innerMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const innerRing = new THREE.Mesh(ringGeo, innerMat);
      innerRing.renderOrder = 14;
      holder.add(innerRing);

      // 36 radial accent-tinted burst particles
      const pPos = new Float32Array(BURST_PARTICLES_PER_CLICK * 3);
      const pVel = new Float32Array(BURST_PARTICLES_PER_CLICK * 3);
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
      const pMat = new THREE.PointsMaterial({
        size: 0.125,
        map: this._glowTex,
        color: 0xd4a853,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        sizeAttenuation: true,
      });
      const pPoints = new THREE.Points(pGeo, pMat);
      pPoints.renderOrder = 15;
      holder.add(pPoints);

      this._bursts.push({
        active: false,
        age: 0,
        duration: 1.05,
        holder,
        ringMesh,
        ringMat,
        innerRing,
        innerMat,
        pPoints,
        pGeo,
        pMat,
        pPos,
        pVel,
      });
    }
    this._sharedRingGeo = ringGeo;
  }

  _markInteracted() {
    if (this._hasInteracted) return;
    this._hasInteracted = true;
    if (typeof this._onFirstInteract === 'function') {
      this._onFirstInteract();
    }
  }

  _projectClientToWorld(clientX, clientY, outVec) {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    this._ndc.set((clientX / w) * 2 - 1, -(clientY / h) * 2 + 1);
    this._raycaster.setFromCamera(this._ndc, this.camera);
    this._raycaster.ray.intersectPlane(this._interactPlane, outVec);
    return outVec;
  }

  _handlePointerDown(e) {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    this._pointerDown = true;
    this._isDragging = false;
    this._activePointerId = e.pointerId;
    this._downX = e.clientX;
    this._downY = e.clientY;
    this._lastX = e.clientX;
    this._lastY = e.clientY;
    this._releaseIdleTimer = 0;

    this._pointerActive = true;
    this._projectClientToWorld(e.clientX, e.clientY, this._cursorTargetWorld);
  }

  _handlePointerMove(e) {
    this._pointerActive = true;
    this._projectClientToWorld(e.clientX, e.clientY, this._cursorTargetWorld);

    if (!this._pointerDown || e.pointerId !== this._activePointerId) {
      return;
    }

    const totalDx = e.clientX - this._downX;
    const totalDy = e.clientY - this._downY;
    if (!this._isDragging && e.pointerType === 'touch') {
      if (Math.abs(totalDy) > 8 && Math.abs(totalDy) >= Math.abs(totalDx) * 1.1) {
        // Yield vertical touch gestures cleanly to mobile page scrolling
        this._pointerDown = false;
        this._activePointerId = null;
        return;
      }
      if (Math.abs(totalDx) < 10) {
        return;
      }
    }
    if (!this._isDragging && Math.hypot(totalDx, totalDy) > 5) {
      this._isDragging = true;
      this.canvas.style.cursor = 'grabbing';
      this.canvas.classList.add('is-dragging');
      document.body.classList.add('is-dragging-canvas');
      this._markInteracted();
    }

    if (this._isDragging) {
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._dragTargetYaw = clamp(this._dragTargetYaw + dx * 0.0042, -MAX_DRAG_YAW, MAX_DRAG_YAW);
      this._dragTargetPitch = clamp(
        this._dragTargetPitch + dy * 0.0032,
        -MAX_DRAG_PITCH,
        MAX_DRAG_PITCH
      );
      this._springVelYaw = 0;
      this._springVelPitch = 0;
    }

    this._lastX = e.clientX;
    this._lastY = e.clientY;
  }

  _handlePointerUp(e) {
    if (!this._pointerDown || e.pointerId !== this._activePointerId) return;

    const wasDragging = this._isDragging;
    this._pointerDown = false;
    this._isDragging = false;
    this._activePointerId = null;
    this.canvas.style.cursor = 'grab';
    this.canvas.classList.remove('is-dragging');
    document.body.classList.remove('is-dragging-canvas');

    if (wasDragging) {
      // Hold user's inspected angle for 1.4s before spring-returning to idle
      this._releaseIdleTimer = SPRING_RETURN_DELAY_SEC;
    } else {
      // Click on open 3D stage -> celestial shockwave ring + 36-particle burst!
      const clickPos = this._projectClientToWorld(e.clientX, e.clientY, new THREE.Vector3());
      this.spawnClickBurst(clickPos);
      this._markInteracted();

      if (typeof this._onCanvasClick === 'function') {
        const xRatio = clamp(e.clientX / Math.max(1, window.innerWidth), 0, 1);
        this._onCanvasClick(xRatio);
      }
    }
  }

  _handlePointerLeave() {
    this._pointerActive = false;
  }

  /**
   * Spawns a celestial expanding shockwave ring + 36 accent particles at `worldPos`.
   */
  spawnClickBurst(worldPos) {
    // Pick first inactive slot, or recycle the oldest slot
    let slot = this._bursts.find((b) => !b.active);
    if (!slot) {
      slot = this._bursts.reduce((a, b) => (a.age > b.age ? a : b));
    }

    slot.active = true;
    slot.age = 0;
    slot.holder.visible = true;
    slot.holder.position.copy(worldPos);
    slot.ringMat.color.copy(this._accentColor).lerp(new THREE.Color(0xffffff), 0.25);
    slot.pMat.color.copy(this._accentColor).lerp(new THREE.Color(0xffffff), 0.35);

    for (let i = 0; i < BURST_PARTICLES_PER_CLICK; i++) {
      const angle = (i / BURST_PARTICLES_PER_CLICK) * Math.PI * 2 + (Math.random() - 0.5) * 0.28;
      const speed = 1.05 + Math.random() * 2.15;
      const zSpd = (Math.random() - 0.5) * 1.1;

      slot.pPos[i * 3] = (Math.random() - 0.5) * 0.06;
      slot.pPos[i * 3 + 1] = (Math.random() - 0.5) * 0.06;
      slot.pPos[i * 3 + 2] = 0;

      slot.pVel[i * 3] = Math.cos(angle) * speed;
      slot.pVel[i * 3 + 1] = Math.sin(angle) * speed;
      slot.pVel[i * 3 + 2] = zSpd;
    }
    slot.pGeo.attributes.position.needsUpdate = true;
  }

  setAccentColor(color) {
    this._accentColor.copy(color);
  }

  getDragRotation() {
    return {
      yaw: this._dragYaw,
      pitch: this._dragPitch,
      isDragging: this._isDragging,
    };
  }

  update(elapsed, dt, activeTargetPos, audioAmp = 0) {
    // 1. Smoothly track cursor in 3D space & compute cursor wake velocity
    this._prevCursorWorld.copy(this._cursorWorld);
    if (this._pointerActive) {
      this._cursorWorld.x = damp(this._cursorWorld.x, this._cursorTargetWorld.x, 14, dt);
      this._cursorWorld.y = damp(this._cursorWorld.y, this._cursorTargetWorld.y, 14, dt);
      this._cursorWorld.z = damp(this._cursorWorld.z, this._cursorTargetWorld.z, 14, dt);
    } else {
      // Gentle museum gallery idle sweep across the active bust when cursor is off-screen
      const idleX = (activeTargetPos ? activeTargetPos.x : 0) + Math.sin(elapsed * 0.45) * 1.15;
      const idleY = (activeTargetPos ? activeTargetPos.y : 0) + 0.4 + Math.cos(elapsed * 0.35) * 0.55;
      this._cursorWorld.x = damp(this._cursorWorld.x, idleX, 2.5, dt);
      this._cursorWorld.y = damp(this._cursorWorld.y, idleY, 2.5, dt);
    }
    this._cursorVelocity.subVectors(this._cursorWorld, this._prevCursorWorld).divideScalar(Math.max(0.004, dt));

    // 2. Dynamic museum cursor spotlight sweeping across bust relief normals (color-faithful)
    const lightX = this._cursorWorld.x;
    const lightY = this._cursorWorld.y;
    this.cursorSpotlight.position.set(lightX, lightY, 2.4);
    this.cursorSpotlight.color.copy(this._accentColor).lerp(new THREE.Color(0xfff9f0), 0.78);
    this.cursorSpotlight.intensity = (this._pointerActive ? 2.1 : 1.4) + audioAmp * 0.6;

    // 3. Drag-to-inspect silky follow & 1.4s spring return physics
    if (this._isDragging) {
      this._dragYaw = damp(this._dragYaw, this._dragTargetYaw, 18, dt);
      this._dragPitch = damp(this._dragPitch, this._dragTargetPitch, 18, dt);
    } else if (this._releaseIdleTimer > 0) {
      this._releaseIdleTimer = Math.max(0, this._releaseIdleTimer - dt);
      this._dragYaw = damp(this._dragYaw, this._dragTargetYaw, 10, dt);
      this._dragPitch = damp(this._dragPitch, this._dragTargetPitch, 10, dt);
    } else {
      // Underdamped museum spring returning gracefully to 0
      const stiffness = 14.0;
      const damping = 5.8;
      this._dragTargetYaw = 0;
      this._dragTargetPitch = 0;

      const forceY = -stiffness * this._dragYaw - damping * this._springVelYaw;
      const forceP = -stiffness * this._dragPitch - damping * this._springVelPitch;
      this._springVelYaw += forceY * dt;
      this._springVelPitch += forceP * dt;
      this._dragYaw += this._springVelYaw * dt;
      this._dragPitch += this._springVelPitch * dt;

      if (Math.abs(this._dragYaw) < 0.0004 && Math.abs(this._springVelYaw) < 0.0004) {
        this._dragYaw = 0;
        this._springVelYaw = 0;
      }
      if (Math.abs(this._dragPitch) < 0.0004 && Math.abs(this._springVelPitch) < 0.0004) {
        this._dragPitch = 0;
        this._springVelPitch = 0;
      }
    }

    // 4. Reactive magnetic stardust wake around cursor
    this._dustMat.color.copy(this._accentColor).lerp(new THREE.Color(0xffffff), 0.36);
    const cx = this._cursorWorld.x;
    const cy = this._cursorWorld.y;
    const vxCur = clamp(this._cursorVelocity.x, -12, 12);
    const vyCur = clamp(this._cursorVelocity.y, -12, 12);
    const curSpeed = Math.hypot(vxCur, vyCur);

    const influenceR2 = 2.35 * 2.35;
    const dragFactor = Math.exp(-3.4 * dt);

    for (let i = 0; i < this._dustCount; i++) {
      const idx = i * 3;
      const ph = this._dustPhase[i];
      const bx = this._dustBase[idx] + Math.sin(elapsed * 0.24 + ph) * 0.24;
      const by = this._dustBase[idx + 1] + Math.cos(elapsed * 0.19 + ph * 1.3) * 0.18;
      const bz = this._dustBase[idx + 2];

      let px = this._dustPos[idx];
      let py = this._dustPos[idx + 1];
      let pz = this._dustPos[idx + 2];

      let vx = this._dustVel[idx];
      let vy = this._dustVel[idx + 1];
      let vz = this._dustVel[idx + 2];

      // Spring restoration toward tranquil cosmic home
      vx += (bx - px) * 1.8 * dt;
      vy += (by - py) * 1.8 * dt;
      vz += (bz - pz) * 1.8 * dt;

      // Soft magnetic swirl & wake when cursor passes nearby
      if (this._pointerActive) {
        const dx = px - cx;
        const dy = py - cy;
        const dist2 = dx * dx + dy * dy;
        if (dist2 < influenceR2 && dist2 > 0.0004) {
          const dist = Math.sqrt(dist2);
          const falloff = 1 - dist / 2.35;
          const swirl = falloff * falloff * (1.25 + Math.min(curSpeed, 6) * 0.28);
          // Tangential swirl + gentle cursor wake push
          vx += (-dy / dist * swirl * 1.4 + vxCur * falloff * 0.35 + (dx / dist) * swirl * 0.45) * dt;
          vy += (dx / dist * swirl * 1.4 + vyCur * falloff * 0.35 + (dy / dist) * swirl * 0.45) * dt;
        }
      }

      vx *= dragFactor;
      vy *= dragFactor;
      vz *= dragFactor;

      px += vx * dt;
      py += vy * dt;
      pz += vz * dt;

      this._dustVel[idx] = vx;
      this._dustVel[idx + 1] = vy;
      this._dustVel[idx + 2] = vz;

      this._dustPos[idx] = px;
      this._dustPos[idx + 1] = py;
      this._dustPos[idx + 2] = pz;
    }
    this._dustGeo.attributes.position.needsUpdate = true;

    // 5. Subtle cursor stardust trail when gliding across cosmos
    if (this._pointerActive && curSpeed > 0.55) {
      this._trailEmitAccum += dt * Math.min(curSpeed * 5.5, 36);
      while (this._trailEmitAccum >= 1) {
        this._trailEmitAccum -= 1;
        const slot = this._trailHead;
        this._trailHead = (this._trailHead + 1) % TRAIL_COUNT;
        this._trailPos[slot * 3] = cx + (Math.random() - 0.5) * 0.09;
        this._trailPos[slot * 3 + 1] = cy + (Math.random() - 0.5) * 0.09;
        this._trailPos[slot * 3 + 2] = 0.48 + (Math.random() - 0.5) * 0.12;
        this._trailVel[slot * 3] = vxCur * 0.06 + (Math.random() - 0.5) * 0.24;
        this._trailVel[slot * 3 + 1] = vyCur * 0.06 + (Math.random() - 0.5) * 0.24;
        this._trailVel[slot * 3 + 2] = (Math.random() - 0.5) * 0.12;
        this._trailLife[slot] = 1.0;
      }
    }

    const trailTint = this._accentColor.clone().lerp(new THREE.Color(0xffffff), 0.4);
    for (let i = 0; i < TRAIL_COUNT; i++) {
      if (this._trailLife[i] <= 0) {
        this._trailPos[i * 3 + 2] = -999;
        this._trailCol[i * 3] = 0;
        this._trailCol[i * 3 + 1] = 0;
        this._trailCol[i * 3 + 2] = 0;
        continue;
      }
      this._trailLife[i] = Math.max(0, this._trailLife[i] - dt * 1.55);
      const l = this._trailLife[i];
      this._trailPos[i * 3] += this._trailVel[i * 3] * dt;
      this._trailPos[i * 3 + 1] += this._trailVel[i * 3 + 1] * dt;
      this._trailPos[i * 3 + 2] += this._trailVel[i * 3 + 2] * dt;

      const fade = l * l;
      this._trailCol[i * 3] = trailTint.r * fade;
      this._trailCol[i * 3 + 1] = trailTint.g * fade;
      this._trailCol[i * 3 + 2] = trailTint.b * fade;
    }
    this._trailGeo.attributes.position.needsUpdate = true;
    this._trailGeo.attributes.color.needsUpdate = true;

    // 6. Animate active click shockwave rings & 36-particle bursts
    for (let b = 0; b < this._bursts.length; b++) {
      const burst = this._bursts[b];
      if (!burst.active) continue;

      burst.age += dt;
      const t = burst.age / burst.duration;
      if (t >= 1) {
        burst.active = false;
        burst.holder.visible = false;
        continue;
      }

      const ringT = clamp(t / 0.78, 0, 1);
      const easedRing = easeOutCubic(ringT);
      burst.ringMesh.scale.setScalar(0.06 + easedRing * 1.95);
      burst.ringMat.opacity = Math.pow(1 - ringT, 1.8) * 0.75;

      const innerT = clamp(t / 0.55, 0, 1);
      burst.innerRing.scale.setScalar(0.04 + easeOutCubic(innerT) * 1.25);
      burst.innerMat.opacity = Math.pow(1 - innerT, 2.2) * 0.85;

      const drag = Math.exp(-2.8 * dt);
      for (let i = 0; i < BURST_PARTICLES_PER_CLICK; i++) {
        const idx = i * 3;
        // Subtle elegant spiral curl
        const vx = burst.pVel[idx];
        const vy = burst.pVel[idx + 1];
        burst.pVel[idx] = (vx - vy * 0.45 * dt) * drag;
        burst.pVel[idx + 1] = (vy + vx * 0.45 * dt) * drag;
        burst.pVel[idx + 2] *= drag;

        burst.pPos[idx] += burst.pVel[idx] * dt;
        burst.pPos[idx + 1] += burst.pVel[idx + 1] * dt;
        burst.pPos[idx + 2] += burst.pVel[idx + 2] * dt;
      }
      burst.pGeo.attributes.position.needsUpdate = true;
      burst.pMat.opacity = Math.pow(1 - t, 1.35) * 0.92;
    }
  }

  dispose() {
    this.canvas.classList.remove('is-dragging');
    document.body.classList.remove('is-dragging-canvas');
    this.canvas.removeEventListener('pointerdown', this._onPointerDown);
    window.removeEventListener('pointermove', this._onPointerMove);
    window.removeEventListener('pointerup', this._onPointerUp);
    window.removeEventListener('pointercancel', this._onPointerUp);
    window.removeEventListener('pointerleave', this._onPointerLeave);

    this.scene.remove(this.cursorSpotlight);
    this.scene.remove(this.group);

    this._dustGeo.dispose();
    this._dustMat.dispose();
    this._trailGeo.dispose();
    this._trailMat.dispose();
    this._sharedRingGeo.dispose();
    for (const b of this._bursts) {
      b.ringMat.dispose();
      b.innerMat.dispose();
      b.pGeo.dispose();
      b.pMat.dispose();
    }
    this._glowTex.dispose();
  }
}
