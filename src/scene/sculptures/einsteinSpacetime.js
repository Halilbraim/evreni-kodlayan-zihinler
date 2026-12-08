import * as THREE from 'three';
import {
  applyPresence,
  collectFadableMaterials,
  createAccretionDiskTexture,
  createGlowSpriteTexture,
  disposeHierarchy,
  lerp,
} from './utils.js';

/**
 * Albert Einstein Sculpture:
 * Bending 64x64 3D Spacetime Curvature Grid dynamically funneling via
 * smooth gravitational potential -M / sqrt(r^2 + eps^2) with luminous
 * violet/amber isolines, pitch-black Event Horizon sphere, angled
 * relativistic accretion ring, and bent golden photon geodesic trails.
 */
export function createEinsteinSpacetime() {
  const group = new THREE.Group();
  group.name = 'sculpture-einstein';

  const rig = new THREE.Group();
  rig.rotation.set(0.58, -0.35, -0.06);
  group.add(rig);

  // 1. Custom 64x64 3D Spacetime Mesh Surface + Crisp Orthogonal Geodesic Grid
  const gridSegs = 64;
  const gridVertsPerSide = gridSegs + 1; // 65
  const gridSpan = 4.6;
  const halfSpan = gridSpan / 2;

  const surfaceGeo = new THREE.PlaneGeometry(gridSpan, gridSpan, gridSegs, gridSegs);
  surfaceGeo.rotateX(-Math.PI / 2);

  const surfPos = surfaceGeo.attributes.position;
  const surfCount = surfPos.count;
  const baseXZ = new Float32Array(surfCount * 2);
  const surfColors = new Float32Array(surfCount * 3);

  for (let i = 0; i < surfCount; i++) {
    baseXZ[i * 2] = surfPos.getX(i);
    baseXZ[i * 2 + 1] = surfPos.getZ(i);
  }
  surfaceGeo.setAttribute('color', new THREE.BufferAttribute(surfColors, 3));

  const surfaceMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.35,
    transparent: true,
    opacity: 0.24,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const surfaceMesh = new THREE.Mesh(surfaceGeo, surfaceMat);
  rig.add(surfaceMesh);

  // Orthogonal spacetime coordinate lines (every 2nd index -> 33x33 crisp grid curves, 64 segments each)
  const lineStep = 2;
  const lineIndices = [];
  for (let row = 0; row <= gridSegs; row += lineStep) {
    for (let col = 0; col < gridSegs; col++) {
      const a = row * gridVertsPerSide + col;
      const b = a + 1;
      lineIndices.push(a, b);
    }
  }
  for (let col = 0; col <= gridSegs; col += lineStep) {
    for (let row = 0; row < gridSegs; row++) {
      const a = row * gridVertsPerSide + col;
      const b = (row + 1) * gridVertsPerSide + col;
      lineIndices.push(a, b);
    }
  }

  // Share the exact position & color buffer attributes with the 64x64 surface mesh!
  const gridLinesGeo = new THREE.BufferGeometry();
  gridLinesGeo.setAttribute('position', surfaceGeo.attributes.position);
  gridLinesGeo.setAttribute('color', surfaceGeo.attributes.color);
  gridLinesGeo.setIndex(lineIndices);

  const gridLinesMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.66,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const gridLines = new THREE.LineSegments(gridLinesGeo, gridLinesMat);
  rig.add(gridLines);

  // 2. Luminous Violet / Amber Concentric Potential Isolines descending the funnel
  const isolineRadii = [0.48, 0.68, 0.92, 1.22, 1.56, 1.94];
  const isolines = [];
  const cAmber = new THREE.Color(0xfbbf24);
  const cViolet = new THREE.Color(0xc084fc);
  const cIndigo = new THREE.Color(0x4c1d95);

  for (let i = 0; i < isolineRadii.length; i++) {
    const r = isolineRadii[i];
    const segs = 96;
    const pts = [];
    for (let s = 0; s < segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
    }
    const t = i / (isolineRadii.length - 1);
    const col = cAmber.clone().lerp(cViolet, Math.min(1, t * 1.25));
    const loop = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: lerp(0.75, 0.24, t),
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    rig.add(loop);
    isolines.push({ loop, r });
  }

  // 3. Pitch-Black Event Horizon Sphere + Relativistic Accretion Ring + Lensing Halo
  const blackHoleGroup = new THREE.Group();
  rig.add(blackHoleGroup);

  const eventHorizon = new THREE.Mesh(
    new THREE.SphereGeometry(0.35, 48, 36),
    new THREE.MeshBasicMaterial({ color: 0x010103 })
  );
  blackHoleGroup.add(eventHorizon);

  // Crisp glowing Photon Ring tightly hugging the Event Horizon
  const photonRingMat = new THREE.MeshBasicMaterial({
    color: 0xfef3c7,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const photonRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.375, 0.014, 16, 96),
    photonRingMat
  );
  photonRing.rotation.x = Math.PI * 0.48;
  blackHoleGroup.add(photonRing);

  // Soft amber-violet halo glow behind the Event Horizon
  const bhGlowTex = createGlowSpriteTexture('#fde68a', '#9333ea');
  const bhHalo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: bhGlowTex,
      color: 0xd8b4fe,
      transparent: true,
      opacity: 0.56,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  bhHalo.scale.set(1.55, 1.55, 1);
  blackHoleGroup.add(bhHalo);

  // Angled Relativistic Accretion Disk (custom swirling plasma canvas texture)
  const diskTex = createAccretionDiskTexture();
  const diskMat = new THREE.MeshBasicMaterial({
    map: diskTex,
    transparent: true,
    opacity: 0.9,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const accretionDisk = new THREE.Mesh(
    new THREE.RingGeometry(0.39, 1.24, 96, 2),
    diskMat
  );
  accretionDisk.rotation.x = -Math.PI * 0.44;
  accretionDisk.rotation.y = 0.14;
  blackHoleGroup.add(accretionDisk);

  // Subtle gravitational-lensing perpendicular upper/lower light arch
  const lensingMat = new THREE.MeshBasicMaterial({
    map: diskTex,
    color: 0xfde68a,
    transparent: true,
    opacity: 0.34,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const lensingHalo = new THREE.Mesh(
    new THREE.RingGeometry(0.37, 0.68, 96, 1),
    lensingMat
  );
  lensingHalo.rotation.y = 0.32;
  blackHoleGroup.add(lensingHalo);

  // 4. Bent Golden Photon Geodesic Trails (gravitational lensing deflection)
  const geodesicGroup = new THREE.Group();
  rig.add(geodesicGroup);

  const photonGlowTex = createGlowSpriteTexture('#fffbeb', '#f59e0b');
  const geodesics = [];
  const geodesicConfigs = [
    { impact: 0.92, zOffset: -0.05, angle: 0.18, speed: 0.38, phase: 0.1 },
    { impact: -1.16, zOffset: 0.08, angle: -0.35, speed: 0.31, phase: 0.55 },
    { impact: 1.42, zOffset: 0.14, angle: 0.92, speed: 0.26, phase: 0.82 },
  ];

  for (let i = 0; i < geodesicConfigs.length; i++) {
    const cfg = geodesicConfigs[i];
    const pts = [];
    const steps = 64;
    const sign = Math.sign(cfg.impact);
    const b = Math.abs(cfg.impact);

    for (let s = 0; s <= steps; s++) {
      const u = (s / steps) * 2 - 1; // -1 .. +1
      const xRaw = u * 2.25;
      // Smooth gravitational deflection pulling rays inward toward the center well
      const deflect = -sign * (0.48 / (b * b + xRaw * xRaw * 0.42 + 0.38));
      const zRaw = cfg.impact + deflect * 0.65;
      const r = Math.sqrt(xRaw * xRaw + zRaw * zRaw);
      const yDip = -0.68 / Math.sqrt(r * r + 0.35) + 0.38 + cfg.zOffset;

      const cosA = Math.cos(cfg.angle);
      const sinA = Math.sin(cfg.angle);
      pts.push(
        new THREE.Vector3(
          xRaw * cosA - zRaw * sinA,
          yDip,
          xRaw * sinA + zRaw * cosA
        )
      );
    }

    const curve = new THREE.CatmullRomCurve3(pts);
    const trailGeo = new THREE.TubeGeometry(curve, 96, 0.0085, 8, false);
    const trailMat = new THREE.MeshBasicMaterial({
      color: i === 0 ? 0xfde68a : 0xfbbf24,
      transparent: true,
      opacity: i === 0 ? 0.68 : 0.46,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const trailMesh = new THREE.Mesh(trailGeo, trailMat);
    geodesicGroup.add(trailMesh);

    const photonOrb = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: photonGlowTex,
        color: 0xfef3c7,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    photonOrb.scale.set(0.24, 0.24, 1);
    geodesicGroup.add(photonOrb);

    geodesics.push({ curve, photonOrb, cfg });
  }

  // Dynamic spacetime gravity well evaluator: y(r) = -M / sqrt(r^2 + eps^2) + offset
  const tmpColor = new THREE.Color();
  const photonPoint = new THREE.Vector3();

  function updateSpacetimeMetric(time, scrollProgress, audioAmp) {
    const M = 0.86 + scrollProgress * 0.56 + audioAmp * 0.14;
    const eps2 = 0.24;
    const yOffset = 0.46 + M * 0.46;
    const rippleAmp = 0.018 + audioAmp * 0.032;

    const posArr = surfaceGeo.attributes.position.array;
    const colArr = surfaceGeo.attributes.color.array;

    for (let i = 0; i < surfCount; i++) {
      const x = baseXZ[i * 2];
      const z = baseXZ[i * 2 + 1];
      const r2 = x * x + z * z;
      const r = Math.sqrt(r2);

      const potential = -M / Math.sqrt(r2 + eps2);
      // Subtle gravitational wave ripple outward
      const wave = Math.sin(r * 4.5 - time * 2.1) * rippleAmp * Math.exp(-r * 0.55);
      // Soft edge rolloff so outer plane remains dignified & calm
      const edgeFade = Math.max(0, 1 - Math.max(Math.abs(x), Math.abs(z)) / halfSpan);
      const y = potential + yOffset + wave * edgeFade;

      const idx = i * 3;
      posArr[idx + 1] = y;

      // Color gradient by well depth: outer indigo -> mid luminous violet -> inner amber-gold
      const depthNorm = Math.max(0, Math.min(1, (-potential - 0.32) / (M / Math.sqrt(eps2) - 0.32)));
      if (depthNorm < 0.62) {
        tmpColor.copy(cIndigo).lerp(cViolet, depthNorm / 0.62);
      } else {
        tmpColor.copy(cViolet).lerp(cAmber, (depthNorm - 0.62) / 0.38);
      }
      // Gently dim outer corners so the grid melts seamlessly into the cosmic background
      const radialFade = Math.max(0.18, 1 - Math.pow(r / 3.1, 2.2));
      colArr[idx] = tmpColor.r * radialFade;
      colArr[idx + 1] = tmpColor.g * radialFade;
      colArr[idx + 2] = tmpColor.b * radialFade;
    }

    surfaceGeo.attributes.position.needsUpdate = true;
    surfaceGeo.attributes.color.needsUpdate = true;
    surfaceGeo.computeVertexNormals();

    // Synchronize concentric isoline heights with the exact gravity well potential
    for (let i = 0; i < isolines.length; i++) {
      const { loop, r } = isolines[i];
      loop.position.y = -M / Math.sqrt(r * r + eps2) + yOffset + 0.012;
    }

    // Seat Event Horizon cleanly inside the funnel throat & track geodesic layer
    const throatY = -M / Math.sqrt(0.35 * 0.35 + eps2) + yOffset + 0.52;
    blackHoleGroup.position.y = throatY;
    geodesicGroup.position.y = yOffset - 0.42;
  }

  updateSpacetimeMetric(0, 0.3, 0);

  const fadables = collectFadableMaterials(group);

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    updateSpacetimeMetric(time, scrollProgress, audioAmp);

    // Scroll tilts smoothly from high oblique view down toward the accretion horizon
    rig.rotation.x = lerp(0.68, 0.28, scrollProgress) + Math.sin(time * 0.26) * 0.03;
    rig.rotation.y = -0.35 + scrollProgress * 0.85 + time * 0.065;
    rig.rotation.z = -0.06 + (scrollProgress - 0.5) * 0.1;

    // Swirl relativistic accretion disk smoothly
    accretionDisk.rotation.z = -time * 0.58;
    lensingHalo.rotation.z = time * 0.34;

    // Voice reactivity subtly intensifies photon ring & accretion glow
    const haloScale = 1.52 + audioAmp * 0.38 + Math.sin(time * 2.3) * 0.04;
    bhHalo.scale.set(haloScale, haloScale, 1);

    // Advance bent golden photons continuously along their curved geodesics
    for (let i = 0; i < geodesics.length; i++) {
      const { curve, photonOrb, cfg } = geodesics[i];
      const u = (time * cfg.speed + cfg.phase + scrollProgress * 0.35) % 1;
      curve.getPointAt(u, photonPoint);
      photonOrb.position.copy(photonPoint);
      // Fade cleanly near entry/exit endpoints of the geodesic curve
      const edgeEnv = Math.sin(u * Math.PI);
      const s = (0.20 + audioAmp * 0.10) * Math.max(0.25, edgeEnv);
      photonOrb.scale.set(s, s, 1);
    }
  }

  return {
    id: 'einstein',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
