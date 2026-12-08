import * as THREE from 'three';
import {
  applyPresence,
  collectFadableMaterials,
  createGlowSpriteTexture,
  createJupiterTexture,
  disposeHierarchy,
} from './utils.js';

/**
 * Helper to create a glowing elliptical orbit path in the XZ plane.
 */
function createEllipticalOrbit(rx, rz, segments, color, opacity) {
  const pts = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * rx, 0, Math.sin(a) * rz));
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
  return new THREE.LineLoop(geo, mat);
}

/**
 * Galileo Galilei Sculpture:
 * Ornate Renaissance Brass Armillary Sphere surrounding a procedural
 * banded Jupiter gas giant with Io, Europa, Ganymede, and Callisto
 * orbiting along luminous thin elliptical paths.
 */
export function createGalileoArmillary() {
  const group = new THREE.Group();
  group.name = 'sculpture-galileo';

  // Gimbal rig tilted dynamically by scroll
  const gimbal = new THREE.Group();
  gimbal.rotation.set(0.26, -0.35, 0.14);
  group.add(gimbal);

  // Materials — antique brass, burnished bronze, warm gold
  const antiqueBrassMat = new THREE.MeshStandardMaterial({
    color: 0xd4a853,
    metalness: 0.91,
    roughness: 0.24,
    envMapIntensity: 1.5,
  });

  const burnishedBronzeMat = new THREE.MeshStandardMaterial({
    color: 0x8d6738,
    metalness: 0.88,
    roughness: 0.32,
    envMapIntensity: 1.35,
  });

  const brightGoldMat = new THREE.MeshStandardMaterial({
    color: 0xf4d48c,
    emissive: 0x9b6d1e,
    emissiveIntensity: 0.32,
    metalness: 0.92,
    roughness: 0.18,
    envMapIntensity: 1.6,
  });

  // 1. Central Procedural Banded Jupiter
  const jupiterTex = createJupiterTexture();
  const jupiterMat = new THREE.MeshStandardMaterial({
    map: jupiterTex,
    roughness: 0.72,
    metalness: 0.04,
    envMapIntensity: 0.55,
  });

  const jupiterGroup = new THREE.Group();
  jupiterGroup.rotation.z = THREE.MathUtils.degToRad(3.13);
  gimbal.add(jupiterGroup);

  const jupiterMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.66, 64, 48),
    jupiterMat
  );
  jupiterGroup.add(jupiterMesh);

  // Soft warm atmospheric glow behind Jupiter
  const warmGlowTex = createGlowSpriteTexture('#ffe6b0', '#b87a2a');
  const jupiterHalo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: warmGlowTex,
      color: 0xd4a853,
      transparent: true,
      opacity: 0.34,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  jupiterHalo.scale.set(2.05, 2.05, 1);
  gimbal.add(jupiterHalo);

  // 2. Ornate Armillary Sphere Rings
  const armillary = new THREE.Group();
  gimbal.add(armillary);

  // Outer Horizon Ring (slightly broader flat band)
  const horizonRing = new THREE.Mesh(
    new THREE.TorusGeometry(1.76, 0.022, 18, 128),
    burnishedBronzeMat
  );
  horizonRing.rotation.x = Math.PI / 2;
  armillary.add(horizonRing);

  const horizonTrim = new THREE.Mesh(
    new THREE.TorusGeometry(1.76, 0.008, 12, 128),
    brightGoldMat
  );
  horizonTrim.rotation.x = Math.PI / 2;
  horizonTrim.position.y = 0.02;
  armillary.add(horizonTrim);

  // Primary & Secondary Meridian Rings (orthogonal vertical rings)
  const meridianA = new THREE.Mesh(
    new THREE.TorusGeometry(1.62, 0.02, 18, 128),
    antiqueBrassMat
  );
  armillary.add(meridianA);

  const meridianB = new THREE.Mesh(
    new THREE.TorusGeometry(1.62, 0.017, 18, 128),
    burnishedBronzeMat
  );
  meridianB.rotation.y = Math.PI / 2;
  armillary.add(meridianB);

  // Celestial Equator Ring
  const equatorRing = new THREE.Mesh(
    new THREE.TorusGeometry(1.52, 0.016, 16, 128),
    antiqueBrassMat
  );
  equatorRing.rotation.x = Math.PI / 2;
  armillary.add(equatorRing);

  // Tilted Ecliptic Band (23.5° obliquity) with engraved degree ticks
  const eclipticGroup = new THREE.Group();
  eclipticGroup.rotation.z = THREE.MathUtils.degToRad(23.5);
  armillary.add(eclipticGroup);

  const eclipticOuter = new THREE.Mesh(
    new THREE.TorusGeometry(1.57, 0.024, 16, 128),
    brightGoldMat
  );
  eclipticOuter.rotation.x = Math.PI / 2;
  eclipticGroup.add(eclipticOuter);

  const eclipticInner = new THREE.Mesh(
    new THREE.TorusGeometry(1.50, 0.01, 12, 128),
    antiqueBrassMat
  );
  eclipticInner.rotation.x = Math.PI / 2;
  eclipticGroup.add(eclipticInner);

  // 48 Instanced engraved degree ticks around the ecliptic ring
  const tickCount = 48;
  const tickGeo = new THREE.BoxGeometry(0.01, 0.014, 0.068);
  const tickInst = new THREE.InstancedMesh(tickGeo, brightGoldMat, tickCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < tickCount; i++) {
    const a = (i / tickCount) * Math.PI * 2;
    const isMajor = i % 4 === 0;
    const r = 1.535;
    dummy.position.set(Math.cos(a) * r, 0, Math.sin(a) * r);
    dummy.rotation.set(0, -a + Math.PI / 2, 0);
    dummy.scale.set(isMajor ? 1.6 : 0.9, isMajor ? 1.5 : 1.0, isMajor ? 1.35 : 0.78);
    dummy.updateMatrix();
    tickInst.setMatrixAt(i, dummy.matrix);
  }
  tickInst.instanceMatrix.needsUpdate = true;
  eclipticGroup.add(tickInst);

  // Polar Axis Spindle & Ornate Brass Finials
  const axisSpindle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.012, 0.012, 3.55, 16),
    antiqueBrassMat
  );
  armillary.add(axisSpindle);

  const northFinial = new THREE.Mesh(
    new THREE.SphereGeometry(0.052, 20, 20),
    brightGoldMat
  );
  northFinial.position.y = 1.78;
  armillary.add(northFinial);

  const southFinial = new THREE.Mesh(
    new THREE.SphereGeometry(0.052, 20, 20),
    brightGoldMat
  );
  southFinial.position.y = -1.78;
  armillary.add(southFinial);

  // 3. Jupiter's 4 Galilean Moons (Io, Europa, Ganymede, Callisto)
  const moonsPlane = new THREE.Group();
  moonsPlane.rotation.x = 0.08;
  moonsPlane.rotation.z = -0.06;
  gimbal.add(moonsPlane);

  const moonGlowTex = createGlowSpriteTexture('#fff8e7', '#d4a853');
  const moonDefs = [
    {
      name: 'Io',
      rx: 0.95,
      rz: 0.91,
      size: 0.048,
      color: 0xe8c468,
      emissive: 0x7d5714,
      speed: 1.35,
      phase: 0.4,
      tilt: 0.02,
    },
    {
      name: 'Europa',
      rx: 1.15,
      rz: 1.11,
      size: 0.042,
      color: 0xe3eef8,
      emissive: 0x3b5878,
      speed: 0.85,
      phase: 2.2,
      tilt: -0.03,
    },
    {
      name: 'Ganymede',
      rx: 1.38,
      rz: 1.32,
      size: 0.062,
      color: 0xc9b59b,
      emissive: 0x5c4732,
      speed: 0.54,
      phase: 4.1,
      tilt: 0.04,
    },
    {
      name: 'Callisto',
      rx: 1.66,
      rz: 1.59,
      size: 0.055,
      color: 0x9fa3ad,
      emissive: 0x3a3f4a,
      speed: 0.34,
      phase: 5.3,
      tilt: -0.02,
    },
  ];

  const moons = [];
  for (let i = 0; i < moonDefs.length; i++) {
    const def = moonDefs[i];
    const orbitHolder = new THREE.Group();
    orbitHolder.rotation.x = def.tilt;
    moonsPlane.add(orbitHolder);

    const orbitLine = createEllipticalOrbit(
      def.rx,
      def.rz,
      128,
      i === 1 ? 0xdbeafe : 0xd4a853,
      0.34 - i * 0.04
    );
    orbitHolder.add(orbitLine);

    const moonHolder = new THREE.Group();
    orbitHolder.add(moonHolder);

    const moonMesh = new THREE.Mesh(
      new THREE.SphereGeometry(def.size, 24, 20),
      new THREE.MeshStandardMaterial({
        color: def.color,
        emissive: def.emissive,
        emissiveIntensity: 0.42,
        roughness: 0.55,
        metalness: 0.12,
      })
    );
    moonHolder.add(moonMesh);

    const moonHalo = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: moonGlowTex,
        color: def.color,
        transparent: true,
        opacity: 0.62,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    moonHalo.scale.setScalar(def.size * 6.5);
    moonHolder.add(moonHalo);

    moons.push({ def, moonHolder, moonHalo, orbitLine });
  }

  const fadables = collectFadableMaterials(group);

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    // Jupiter rotates steadily around its tilted axis
    jupiterMesh.rotation.y = time * 0.24;

    // Scroll choreography: smoothly tilts armillary gimbal to reveal orbital geometry
    gimbal.rotation.x = 0.22 + scrollProgress * 0.48 + Math.sin(time * 0.35) * 0.03;
    gimbal.rotation.y = -0.35 + scrollProgress * 0.95 + time * 0.06;
    gimbal.rotation.z = 0.14 - scrollProgress * 0.22;

    // Armillary precession & ecliptic breathing
    armillary.rotation.y = time * 0.11;
    eclipticGroup.rotation.y = -time * 0.07 + scrollProgress * 0.6;

    // Voice reactivity pulses golden brightness & halo softly
    brightGoldMat.emissiveIntensity *= 1 + audioAmp * 1.75;
    jupiterHalo.scale.setScalar(2.05 * (1 + audioAmp * 0.18));

    // Advance the 4 Galilean moons along their elliptical Keplerian orbits
    for (let i = 0; i < moons.length; i++) {
      const { def, moonHolder, moonHalo } = moons[i];
      const theta = def.phase + time * def.speed + scrollProgress * (1.2 - i * 0.2);
      moonHolder.position.set(
        Math.cos(theta) * def.rx,
        0,
        Math.sin(theta) * def.rz
      );
      moonHalo.scale.setScalar(def.size * (6.2 + audioAmp * 3.0));
    }
  }

  return {
    id: 'galileo',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
