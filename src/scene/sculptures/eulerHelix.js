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
 * Parametric Complex Exponential Helix curve:
 * P(t) = (R * cos(theta), y, R * sin(theta)) visualizing e^(i*theta) across R.
 */
class ComplexHelixCurve extends THREE.Curve {
  constructor(radius = 1.32, height = 3.1, turns = 3.0, phaseOffset = 0) {
    super();
    this.radius = radius;
    this.height = height;
    this.turns = turns;
    this.phaseOffset = phaseOffset;
  }

  getPoint(t, optionalTarget = new THREE.Vector3()) {
    const theta = (t - 0.5) * Math.PI * 2 * this.turns + this.phaseOffset;
    const y = (t - 0.5) * this.height;
    return optionalTarget.set(
      Math.cos(theta) * this.radius,
      y,
      Math.sin(theta) * this.radius
    );
  }
}

/**
 * Leonhard Euler Sculpture:
 * Luminous 3D emerald/gold complex exponential helix e^(i*theta) with
 * moving phasor cursor, surrounding a sleek faceted & golden-wireframe
 * icosahedron (V - E + F = 2) with 12 glowing golden vertices and an
 * intricate inner golden torus knot accent.
 */
export function createEulerHelix() {
  const group = new THREE.Group();
  group.name = 'sculpture-euler';

  const rig = new THREE.Group();
  rig.rotation.set(0.18, 0.25, -0.12);
  group.add(rig);

  // Materials
  const emeraldTubeMat = new THREE.MeshPhysicalMaterial({
    color: 0x34d399,
    emissive: 0x0b7a53,
    emissiveIntensity: 0.55,
    metalness: 0.45,
    roughness: 0.2,
    clearcoat: 1.0,
    clearcoatRoughness: 0.12,
    envMapIntensity: 1.55,
  });

  const goldMat = new THREE.MeshStandardMaterial({
    color: 0xe6c16d,
    emissive: 0x9b6d1f,
    emissiveIntensity: 0.36,
    metalness: 0.92,
    roughness: 0.18,
    envMapIntensity: 1.6,
  });

  const facetedPolyMat = new THREE.MeshPhysicalMaterial({
    color: 0x0f3b30,
    emissive: 0x074031,
    emissiveIntensity: 0.28,
    metalness: 0.28,
    roughness: 0.14,
    transmission: 0.52,
    ior: 1.48,
    thickness: 1.1,
    flatShading: true,
    clearcoat: 1.0,
    envMapIntensity: 1.65,
  });

  // 1. Complex Exponential Helix (e^(i*theta)) & Conjugate Hairline (e^(-i*theta))
  const helixRadius = 1.32;
  const helixHeight = 3.1;
  const helixTurns = 3.0;
  const primaryCurve = new ComplexHelixCurve(helixRadius, helixHeight, helixTurns, 0);

  const helixTubeGeo = new THREE.TubeGeometry(primaryCurve, 260, 0.028, 14, false);
  const helixTube = new THREE.Mesh(helixTubeGeo, emeraldTubeMat);
  rig.add(helixTube);

  // Delicate outer translucent emerald sheath for subtle glow
  const helixGlowGeo = new THREE.TubeGeometry(primaryCurve, 220, 0.056, 10, false);
  const helixGlowMat = new THREE.MeshBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.15,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  rig.add(new THREE.Mesh(helixGlowGeo, helixGlowMat));

  // Conjugate hairline helix (pi phase shifted) in subtle antique gold
  const conjCurve = new ComplexHelixCurve(helixRadius, helixHeight, helixTurns, Math.PI);
  const conjPoints = conjCurve.getPoints(200);
  const conjLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(conjPoints),
    new THREE.LineBasicMaterial({
      color: 0xe5c168,
      transparent: true,
      opacity: 0.32,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  rig.add(conjLine);

  // Central imaginary/real phase axis + reference unit circles at y = -1.03, 0, +1.03
  const axisLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -helixHeight * 0.56, 0),
      new THREE.Vector3(0, helixHeight * 0.56, 0),
    ]),
    new THREE.LineBasicMaterial({
      color: 0x6ee7b7,
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  rig.add(axisLine);

  const planeYs = [-helixHeight / 3, 0, helixHeight / 3];
  for (let i = 0; i < planeYs.length; i++) {
    const circle = createOrbitLine(helixRadius, 96, i === 1 ? 0x34d399 : 0xe5c168, i === 1 ? 0.26 : 0.14);
    circle.position.y = planeYs[i];
    rig.add(circle);
  }

  // Phase marker golden beads at multiples of pi/2 along the helix
  const markerCount = 13;
  const markerGeo = new THREE.SphereGeometry(0.044, 16, 16);
  const markerInst = new THREE.InstancedMesh(markerGeo, goldMat, markerCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < markerCount; i++) {
    const t = i / (markerCount - 1);
    const pt = primaryCurve.getPoint(t);
    dummy.position.copy(pt);
    dummy.scale.setScalar(i % 2 === 0 ? 1.15 : 0.78);
    dummy.updateMatrix();
    markerInst.setMatrixAt(i, dummy.matrix);
  }
  markerInst.instanceMatrix.needsUpdate = true;
  rig.add(markerInst);

  // Animated Phase Cursor Orb + Radial Phasor Vector (0, y, 0) -> P(t)
  const glowTex = createGlowSpriteTexture('#ecfdf5', '#34d399');
  const cursorOrb = new THREE.Mesh(
    new THREE.SphereGeometry(0.072, 20, 20),
    new THREE.MeshBasicMaterial({ color: 0xfef3c7 })
  );
  rig.add(cursorOrb);

  const cursorHalo = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowTex,
      color: 0x6ee7b7,
      transparent: true,
      opacity: 0.88,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  cursorHalo.scale.set(0.65, 0.65, 1);
  cursorOrb.add(cursorHalo);

  const phasorGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(helixRadius, 0, 0),
  ]);
  const phasorLine = new THREE.Line(
    phasorGeo,
    new THREE.LineBasicMaterial({
      color: 0xfde68a,
      transparent: true,
      opacity: 0.68,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  rig.add(phasorLine);

  // 2. Central Geodesic Polyhedron (V - E + F = 2: 12 - 30 + 20 = 2)
  const polyGroup = new THREE.Group();
  rig.add(polyGroup);

  const icosaGeo = new THREE.IcosahedronGeometry(0.72, 0);
  const icosaMesh = new THREE.Mesh(icosaGeo, facetedPolyMat);
  polyGroup.add(icosaMesh);

  // Crisp 30 golden edges
  const icosaEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(icosaGeo),
    new THREE.LineBasicMaterial({
      color: 0xf2cf7d,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  polyGroup.add(icosaEdges);

  // Extract the exact 12 unique vertices for glowing golden vertex nodes
  const posAttr = icosaGeo.attributes.position;
  const uniqueVerts = [];
  const seen = new Set();
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);
    const key = `${Math.round(x * 1000)}_${Math.round(y * 1000)}_${Math.round(z * 1000)}`;
    if (!seen.has(key)) {
      seen.add(key);
      uniqueVerts.push(new THREE.Vector3(x, y, z));
    }
  }

  const vertexGeo = new THREE.SphereGeometry(0.046, 16, 16);
  const vertexNodes = [];
  for (let i = 0; i < uniqueVerts.length; i++) {
    const vMesh = new THREE.Mesh(vertexGeo, goldMat);
    vMesh.position.copy(uniqueVerts[i]);
    polyGroup.add(vMesh);
    vertexNodes.push(vMesh);
  }

  // 3. Delicate Inner Golden Torus Knot Accent (topology / graph elegance)
  const knotMesh = new THREE.Mesh(
    new THREE.TorusKnotGeometry(0.31, 0.022, 128, 16, 2, 3),
    goldMat
  );
  polyGroup.add(knotMesh);

  const fadables = collectFadableMaterials(group);
  const cursorPos = new THREE.Vector3();

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    // Smooth global rotation driven by time & scroll
    rig.rotation.y = 0.25 + time * 0.16 + scrollProgress * 1.4;
    rig.rotation.x = 0.18 + Math.sin(time * 0.3) * 0.06 + (scrollProgress - 0.5) * 0.28;

    // Polyhedron counter-rotates cleanly to reveal icosahedral symmetry
    polyGroup.rotation.y = -time * 0.34 - scrollProgress * 0.9;
    polyGroup.rotation.x = time * 0.19;
    knotMesh.rotation.z = time * 0.45;
    knotMesh.rotation.x = -time * 0.3;

    // Trace the glowing complex phasor smoothly along the helix via scroll + subtle drift
    const tCursor = (lerp(0.08, 0.92, scrollProgress) + Math.sin(time * 0.55) * 0.035 + 1) % 1;
    primaryCurve.getPoint(tCursor, cursorPos);
    cursorOrb.position.copy(cursorPos);

    const pAttr = phasorGeo.attributes.position;
    pAttr.setXYZ(0, 0, cursorPos.y, 0);
    pAttr.setXYZ(1, cursorPos.x, cursorPos.y, cursorPos.z);
    pAttr.needsUpdate = true;

    // Voice reactivity softly energizes helix emission, vertex nodes & phasor orb
    emeraldTubeMat.emissiveIntensity *= 1 + audioAmp * 1.35;
    goldMat.emissiveIntensity *= 1 + audioAmp * 1.55;
    cursorHalo.scale.setScalar(0.62 + audioAmp * 0.42 + Math.sin(time * 3.0) * 0.04);

    const vScale = 1 + audioAmp * 0.32;
    for (let i = 0; i < vertexNodes.length; i++) {
      vertexNodes[i].scale.setScalar(vScale);
    }
  }

  return {
    id: 'euler',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
