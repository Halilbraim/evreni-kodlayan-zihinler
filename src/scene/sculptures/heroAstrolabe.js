import * as THREE from 'three';
import {
  applyPresence,
  collectFadableMaterials,
  createGlowSpriteTexture,
  createOrbitLine,
  disposeHierarchy,
} from './utils.js';

/**
 * Hero & Outro Sculpture: Celestial Astrolabe & Golden Ratio Rings
 * Precision brushed-gold and dark-obsidian orbital rings rotating smoothly
 * around a crystalline core + golden-angle spherical spiral star cloud.
 */
export function createHeroAstrolabe() {
  const group = new THREE.Group();
  group.name = 'sculpture-hero';

  const coreGroup = new THREE.Group();
  group.add(coreGroup);

  // Materials
  const brushedGoldMat = new THREE.MeshStandardMaterial({
    color: 0xd6ae60,
    metalness: 0.92,
    roughness: 0.22,
    envMapIntensity: 1.45,
  });

  const warmGoldAccentMat = new THREE.MeshStandardMaterial({
    color: 0xf1cf87,
    emissive: 0x9c6e22,
    emissiveIntensity: 0.35,
    metalness: 0.88,
    roughness: 0.18,
    envMapIntensity: 1.5,
  });

  const obsidianMetalMat = new THREE.MeshStandardMaterial({
    color: 0x161a24,
    metalness: 0.86,
    roughness: 0.26,
    envMapIntensity: 1.3,
  });

  const crystalCoreMat = new THREE.MeshPhysicalMaterial({
    color: 0xf6e6c2,
    emissive: 0x8f6623,
    emissiveIntensity: 0.45,
    metalness: 0.1,
    roughness: 0.08,
    transmission: 0.72,
    ior: 1.55,
    thickness: 0.9,
    clearcoat: 1.0,
    envMapIntensity: 1.7,
  });

  // Central crystalline octahedron core + inner warm core
  const outerCoreGeo = new THREE.OctahedronGeometry(0.42, 0);
  const outerCore = new THREE.Mesh(outerCoreGeo, crystalCoreMat);
  coreGroup.add(outerCore);

  const coreEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(outerCoreGeo),
    new THREE.LineBasicMaterial({
      color: 0xf5d489,
      transparent: true,
      opacity: 0.6,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  coreGroup.add(coreEdges);

  const innerSpark = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.16, 1),
    new THREE.MeshBasicMaterial({
      color: 0xffe9b5,
      transparent: true,
      opacity: 0.92,
    })
  );
  coreGroup.add(innerSpark);

  const glowTex = createGlowSpriteTexture('#fff4d4', '#c9973b');
  const coreHalo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowTex,
      color: 0xe6b963,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  coreHalo.scale.set(2.1, 2.1, 1);
  coreGroup.add(coreHalo);

  // Golden Ratio concentric orbital rings (phi ≈ 1.618)
  const phi = (1 + Math.sqrt(5)) / 2;
  const ringConfigs = [
    { radius: 0.88, tube: 0.016, mat: warmGoldAccentMat, tiltX: 0.42, tiltZ: 0.28, speed: 0.24 },
    { radius: 0.88 * Math.pow(phi, 0.55), tube: 0.022, mat: obsidianMetalMat, tiltX: -0.78, tiltZ: 0.52, speed: -0.17 },
    { radius: 0.88 * phi, tube: 0.018, mat: brushedGoldMat, tiltX: 1.12, tiltZ: -0.36, speed: 0.12 },
    { radius: 0.88 * Math.pow(phi, 1.48), tube: 0.014, mat: brushedGoldMat, tiltX: 0.25, tiltZ: 1.08, speed: -0.085 },
  ];

  const rings = [];
  for (let i = 0; i < ringConfigs.length; i++) {
    const cfg = ringConfigs[i];
    const holder = new THREE.Group();
    holder.rotation.set(cfg.tiltX, i * 0.7, cfg.tiltZ);

    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(cfg.radius, cfg.tube, 20, 128),
      cfg.mat
    );
    holder.add(torus);

    // Thin inner bezel hairline on obsidian ring
    if (i === 1) {
      const bezel = new THREE.Mesh(
        new THREE.TorusGeometry(cfg.radius - 0.036, 0.006, 12, 128),
        brushedGoldMat
      );
      holder.add(bezel);
    }

    // Degree tick engravings on main golden astrolabe ring (i === 2)
    if (i === 2) {
      const tickCount = 72;
      const tickGeo = new THREE.BoxGeometry(0.008, 0.055, 0.008);
      const tickInst = new THREE.InstancedMesh(tickGeo, warmGoldAccentMat, tickCount);
      const dummy = new THREE.Object3D();
      for (let t = 0; t < tickCount; t++) {
        const angle = (t / tickCount) * Math.PI * 2;
        const isMajor = t % 6 === 0;
        const r = cfg.radius + (isMajor ? 0.045 : 0.032);
        dummy.position.set(Math.cos(angle) * r, Math.sin(angle) * r, 0);
        dummy.rotation.set(0, 0, angle - Math.PI / 2);
        dummy.scale.set(isMajor ? 1.5 : 0.9, isMajor ? 1.6 : 0.75, 1);
        dummy.updateMatrix();
        tickInst.setMatrixAt(t, dummy.matrix);
      }
      tickInst.instanceMatrix.needsUpdate = true;
      holder.add(tickInst);
    }

    // Small orbital pointer jewel on each ring
    const jewel = new THREE.Mesh(
      new THREE.SphereGeometry(0.038, 16, 16),
      warmGoldAccentMat
    );
    jewel.position.set(cfg.radius, 0, 0);
    holder.add(jewel);

    group.add(holder);
    rings.push({ holder, cfg });
  }

  // Delicate outer astronomical hairline circles
  const outerHairlineA = createOrbitLine(2.15, 160, 0xd4a853, 0.16);
  outerHairlineA.rotation.x = Math.PI * 0.34;
  group.add(outerHairlineA);

  const outerHairlineB = createOrbitLine(2.38, 160, 0x94a3b8, 0.11);
  outerHairlineB.rotation.z = Math.PI * 0.24;
  outerHairlineB.rotation.x = -Math.PI * 0.22;
  group.add(outerHairlineB);

  // Golden-angle Fibonacci spiral particle cloud
  const particleCount = 220;
  const positions = new Float32Array(particleCount * 3);
  const colors = new Float32Array(particleCount * 3);
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const colorGold = new THREE.Color(0xe6be6b);
  const colorIvory = new THREE.Color(0xf8fafc);

  for (let i = 0; i < particleCount; i++) {
    const t = i / (particleCount - 1);
    const y = 1 - 2 * t;
    const rSlice = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    const radius = 1.65 + 0.85 * Math.sin(t * Math.PI) + (i % 7) * 0.04;

    positions[i * 3] = Math.cos(theta) * rSlice * radius;
    positions[i * 3 + 1] = y * radius * 0.82;
    positions[i * 3 + 2] = Math.sin(theta) * rSlice * radius;

    const c = i % 3 === 0 ? colorIvory : colorGold;
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }

  const spiralGeo = new THREE.BufferGeometry();
  spiralGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  spiralGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const spiralMat = new THREE.PointsMaterial({
    size: 0.055,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.55,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  });

  const spiralCloud = new THREE.Points(spiralGeo, spiralMat);
  group.add(spiralCloud);

  const fadables = collectFadableMaterials(group);

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    // Gentle precision rotation across 3 axes
    coreGroup.rotation.y = time * 0.35;
    coreGroup.rotation.x = Math.sin(time * 0.45) * 0.25;

    const pulse = 1 + Math.sin(time * 1.9) * 0.05 + audioAmp * 0.24;
    coreHalo.scale.setScalar(2.05 * pulse);

    // Expand rings slightly as user begins scrolling out of hero
    const expand = 1 + scrollProgress * 0.18;

    for (let i = 0; i < rings.length; i++) {
      const { holder, cfg } = rings[i];
      holder.rotation.z = cfg.tiltZ + time * cfg.speed + scrollProgress * (i % 2 === 0 ? 0.85 : -0.65);
      holder.rotation.y = i * 0.7 + time * (cfg.speed * 0.45);
      holder.scale.setScalar(1 + (expand - 1) * (0.4 + i * 0.25));
    }

    outerHairlineA.rotation.y = time * 0.06;
    outerHairlineB.rotation.y = -time * 0.045;
    spiralCloud.rotation.y = time * 0.075 + scrollProgress * 0.5;
    spiralCloud.rotation.x = Math.sin(time * 0.22) * 0.14;
  }

  return {
    id: 'hero',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
