import * as THREE from 'three';
import {
  applyPresence,
  collectFadableMaterials,
  createGlowSpriteTexture,
  createOrbitLine,
  disposeHierarchy,
  lerp,
} from './utils.js';

/**
 * Pierre-Simon Laplace Sculpture:
 * 3D Spherical Harmonic Potential Surface (∇²φ = 0, Y_l^m(θ, φ))
 * computed mathematically on sphere vertices with iridescent cobalt-silver
 * physical shading, nested translucent equipotential field rings, and
 * orbiting celestial probability particles.
 */
export function createLaplaceHarmonic() {
  const group = new THREE.Group();
  group.name = 'sculpture-laplace';

  const rig = new THREE.Group();
  group.add(rig);

  // 1. High-resolution SphereGeometry for Y_l^m(theta, phi) displacement
  const widthSegs = 76;
  const heightSegs = 56;
  const harmonicGeo = new THREE.SphereGeometry(1.0, widthSegs, heightSegs);
  const posAttr = harmonicGeo.attributes.position;
  const vertCount = posAttr.count;

  // Precompute unit spherical basis directions and 3 exact real spherical harmonic modes
  const unitDirs = new Float32Array(vertCount * 3);
  const modeA = new Float32Array(vertCount); // Y_3^2 ~ sin^2(t) cos(t) cos(2p)
  const modeB = new Float32Array(vertCount); // Y_4^2 ~ sin^2(t) (7cos^2(t)-1) cos(2p)
  const modeC = new Float32Array(vertCount); // Y_4^3 ~ sin^3(t) cos(t) sin(3p)
  const colors = new Float32Array(vertCount * 3);

  let maxA = 0.0001;
  let maxB = 0.0001;
  let maxC = 0.0001;

  for (let i = 0; i < vertCount; i++) {
    const vx = posAttr.getX(i);
    const vy = posAttr.getY(i);
    const vz = posAttr.getZ(i);
    const len = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1;
    const ux = vx / len;
    const uy = vy / len;
    const uz = vz / len;

    unitDirs[i * 3] = ux;
    unitDirs[i * 3 + 1] = uy;
    unitDirs[i * 3 + 2] = uz;

    const cosT = uy;
    const sin2T = Math.max(0, 1 - cosT * cosT);
    const sinT = Math.sqrt(sin2T);
    const phi = Math.atan2(uz, ux);

    const a = sin2T * cosT * Math.cos(2 * phi);
    const b = sin2T * (7 * cosT * cosT - 1) * Math.cos(2 * phi);
    const c = sin2T * sinT * cosT * Math.sin(3 * phi);

    modeA[i] = a;
    modeB[i] = b;
    modeC[i] = c;

    if (Math.abs(a) > maxA) maxA = Math.abs(a);
    if (Math.abs(b) > maxB) maxB = Math.abs(b);
    if (Math.abs(c) > maxC) maxC = Math.abs(c);
  }

  // Normalize all modes cleanly to [-1, 1]
  for (let i = 0; i < vertCount; i++) {
    modeA[i] /= maxA;
    modeB[i] /= maxB;
    modeC[i] /= maxC;
  }

  harmonicGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const harmonicMat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    metalness: 0.42,
    roughness: 0.2,
    clearcoat: 1.0,
    clearcoatRoughness: 0.1,
    iridescence: 0.72,
    iridescenceIOR: 1.38,
    envMapIntensity: 1.65,
  });

  const harmonicMesh = new THREE.Mesh(harmonicGeo, harmonicMat);
  rig.add(harmonicMesh);

  // Subtle exterior mathematical wireframe cage
  const cageMat = new THREE.MeshBasicMaterial({
    color: 0x93c5fd,
    wireframe: true,
    transparent: true,
    opacity: 0.085,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const cageMesh = new THREE.Mesh(harmonicGeo, cageMat);
  cageMesh.scale.setScalar(1.03);
  rig.add(cageMesh);

  // 2. Nested Translucent Equipotential Field Rings
  const ringConfigs = [
    { r: 1.56, tube: 0.011, rx: 0.55, ry: 0.2, rz: 0.12, color: 0x60a5fa, opacity: 0.48 },
    { r: 1.78, tube: 0.009, rx: -0.78, ry: 0.65, rz: -0.45, color: 0xbfdbfe, opacity: 0.34 },
    { r: 2.02, tube: 0.008, rx: 1.18, ry: -0.35, rz: 0.72, color: 0x3b82f6, opacity: 0.28 },
  ];

  const fieldRings = [];
  for (let i = 0; i < ringConfigs.length; i++) {
    const cfg = ringConfigs[i];
    const holder = new THREE.Group();
    holder.rotation.set(cfg.rx, cfg.ry, cfg.rz);

    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(cfg.r, cfg.tube, 14, 128),
      new THREE.MeshPhysicalMaterial({
        color: cfg.color,
        emissive: cfg.color,
        emissiveIntensity: 0.35,
        metalness: 0.2,
        roughness: 0.15,
        transparent: true,
        opacity: cfg.opacity,
        depthWrite: false,
      })
    );
    holder.add(torus);

    const hairline = createOrbitLine(cfg.r + 0.06, 128, cfg.color, cfg.opacity * 0.6);
    hairline.rotation.x = Math.PI / 2;
    holder.add(hairline);

    rig.add(holder);
    fieldRings.push({ holder, cfg });
  }

  // 3. Orbiting Probability / Potential Field Particles
  const pCount = 180;
  const pPos = new Float32Array(pCount * 3);
  const pCol = new Float32Array(pCount * 3);
  const pOrbit = new Float32Array(pCount * 4); // radius, theta, phi, speed
  const cDeep = new THREE.Color(0x3b82f6);
  const cIce = new THREE.Color(0xe0f2fe);

  for (let i = 0; i < pCount; i++) {
    const r = 1.48 + ((i * 29) % 100) / 100 * 0.72;
    const theta = Math.acos(1 - 2 * ((i + 0.5) / pCount));
    const phi = i * 2.3999632;
    const speed = (i % 2 === 0 ? 1 : -1) * (0.14 + (i % 5) * 0.04);

    pOrbit[i * 4] = r;
    pOrbit[i * 4 + 1] = theta;
    pOrbit[i * 4 + 2] = phi;
    pOrbit[i * 4 + 3] = speed;

    pPos[i * 3] = r * Math.sin(theta) * Math.cos(phi);
    pPos[i * 3 + 1] = r * Math.cos(theta);
    pPos[i * 3 + 2] = r * Math.sin(theta) * Math.sin(phi);

    const mix = cDeep.clone().lerp(cIce, (i % 7) / 6);
    pCol[i * 3] = mix.r;
    pCol[i * 3 + 1] = mix.g;
    pCol[i * 3 + 2] = mix.b;
  }

  const glowTex = createGlowSpriteTexture('#e0f2fe', '#3b82f6');
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));

  const pMat = new THREE.PointsMaterial({
    size: 0.056,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.62,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const probCloud = new THREE.Points(pGeo, pMat);
  rig.add(probCloud);

  // Color palette for harmonic surface potential gradient
  const colNeg = new THREE.Color(0x0f1f4d);   // deep midnight cobalt trough
  const colMid = new THREE.Color(0x2d66c8);   // luminous sapphire equipotential
  const colPos = new THREE.Color(0xdbeafe);   // silver-ice positive crest
  const tmpColor = new THREE.Color();

  // Initialize surface geometry once before first frame
  function evaluateHarmonic(time, scrollProgress, audioAmp) {
    // Scroll seamlessly shifts harmonic eigenmodes: A -> B -> C
    const s = Math.max(0, Math.min(1, scrollProgress));
    const wA = Math.max(0, 1 - s * 1.65) + 0.25 * Math.cos(time * 0.45);
    const wB = Math.sin(s * Math.PI) * 0.95 + 0.25 * Math.sin(time * 0.45);
    const wC = Math.max(0, (s - 0.35) * 1.45);

    const norm = Math.sqrt(wA * wA + wB * wB + wC * wC) || 1;
    const nA = wA / norm;
    const nB = wB / norm;
    const nC = wC / norm;

    const breathe = 0.34 + Math.sin(time * 1.15) * 0.05 + audioAmp * 0.14;
    const posArr = harmonicGeo.attributes.position.array;
    const colArr = harmonicGeo.attributes.color.array;

    for (let i = 0; i < vertCount; i++) {
      const val = nA * modeA[i] + nB * modeB[i] + nC * modeC[i];
      const r = 0.96 + breathe * val;

      const idx = i * 3;
      posArr[idx] = unitDirs[idx] * r;
      posArr[idx + 1] = unitDirs[idx + 1] * r;
      posArr[idx + 2] = unitDirs[idx + 2] * r;

      // Map harmonic potential [-1, 1] -> deep cobalt -> sapphire -> silver-ice
      const u = Math.max(0, Math.min(1, val * 0.5 + 0.5));
      if (u < 0.5) {
        tmpColor.copy(colNeg).lerp(colMid, u * 2);
      } else {
        tmpColor.copy(colMid).lerp(colPos, (u - 0.5) * 2);
      }
      colArr[idx] = tmpColor.r;
      colArr[idx + 1] = tmpColor.g;
      colArr[idx + 2] = tmpColor.b;
    }

    harmonicGeo.attributes.position.needsUpdate = true;
    harmonicGeo.attributes.color.needsUpdate = true;
    harmonicGeo.computeVertexNormals();
  }

  evaluateHarmonic(0, 0.25, 0);

  const fadables = collectFadableMaterials(group);

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    evaluateHarmonic(time, scrollProgress, audioAmp);

    // Smooth museum rotation
    rig.rotation.y = time * 0.18 + scrollProgress * 1.25;
    rig.rotation.x = 0.18 + Math.sin(time * 0.28) * 0.08 + (scrollProgress - 0.5) * 0.35;

    // Equipotential field rings precess cleanly
    for (let i = 0; i < fieldRings.length; i++) {
      const { holder, cfg } = fieldRings[i];
      holder.rotation.z = cfg.rz + time * (0.14 - i * 0.03) * (i % 2 === 0 ? 1 : -1);
      holder.rotation.y = cfg.ry + scrollProgress * (0.75 + i * 0.2);
      holder.scale.setScalar(1 + audioAmp * (0.04 + i * 0.02));
    }

    // Advance probability particles along spherical equipotential shells
    const pAttr = pGeo.attributes.position;
    for (let i = 0; i < pCount; i++) {
      const r = pOrbit[i * 4];
      const theta = pOrbit[i * 4 + 1] + Math.sin(time * 0.5 + i) * 0.06;
      const phi = pOrbit[i * 4 + 2] + time * pOrbit[i * 4 + 3];
      const sinT = Math.sin(theta);
      pAttr.setXYZ(
        i,
        r * sinT * Math.cos(phi),
        r * Math.cos(theta),
        r * sinT * Math.sin(phi)
      );
    }
    pAttr.needsUpdate = true;
  }

  return {
    id: 'laplace',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
