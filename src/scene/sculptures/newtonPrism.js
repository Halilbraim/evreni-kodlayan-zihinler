import * as THREE from 'three';
import {
  applyPresence,
  collectFadableMaterials,
  createGlowSpriteTexture,
  disposeHierarchy,
  lerp,
} from './utils.js';

/**
 * Generates a linear grayscale fade texture for Three.js `alphaMap`
 * (which samples the green RGB channel, NOT canvas alpha).
 *
 * CylinderGeometry UV mapping:
 *   v = 1 (top, +Y)    -> canvas y = 0
 *   v = 0 (bottom, -Y) -> canvas y = height
 */
function createBeamAlphaMap({ fadeTop = true, fadeBottom = false } = {}) {
  const width = 32;
  const height = 256;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  // Solid black base guarantees green channel is strictly 0 where faded out
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, width, height);

  const grad = ctx.createLinearGradient(0, 0, 0, height);
  if (fadeTop && !fadeBottom) {
    // Exits prism at bottom (y=height -> bright) and feathers softly to 0 at far tip (y=0)
    grad.addColorStop(0.0, '#000000');
    grad.addColorStop(0.14, '#141414');
    grad.addColorStop(0.32, '#4a4a4a');
    grad.addColorStop(0.56, '#a6a6a6');
    grad.addColorStop(0.82, '#ececec');
    grad.addColorStop(0.96, '#ffffff');
    grad.addColorStop(1.0, '#dcdcdc');
  } else if (!fadeTop && fadeBottom) {
    // Enters from far left at bottom (y=height -> 0) and peaks cleanly at prism face (y=0)
    grad.addColorStop(0.0, '#ffffff');
    grad.addColorStop(0.12, '#f4f4f4');
    grad.addColorStop(0.45, '#b8b8b8');
    grad.addColorStop(0.72, '#525252');
    grad.addColorStop(0.88, '#161616');
    grad.addColorStop(1.0, '#000000');
  } else {
    grad.addColorStop(0.0, '#000000');
    grad.addColorStop(0.2, '#b0b0b0');
    grad.addColorStop(0.5, '#ffffff');
    grad.addColorStop(0.8, '#b0b0b0');
    grad.addColorStop(1.0, '#000000');
  }

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Isaac Newton Sculpture:
 * Lustrous dark-stage crystal optical triangular prism (`transmission: 0.94`,
 * `ior: 1.52`, `thickness: 1.4`, `roughness: 0.05`) with crisp illuminated
 * crystal bevels, feathered pure white incoming laser beam, glowing internal
 * spectral dispersion wedge visible inside the glass, 7 smoothly feathering
 * additive spectral beams (Red -> Violet), floating photon motes, and a
 * delicate gravitational Keplerian orbit arc.
 */
export function createNewtonPrism() {
  const group = new THREE.Group();
  group.name = 'sculpture-newton';

  const opticalRig = new THREE.Group();
  opticalRig.rotation.set(0.16, 0.34, 0.0);
  group.add(opticalRig);

  // 1. Equilateral Crystal Triangular Prism (beveled ExtrudeGeometry)
  const R = 0.88;
  const halfBase = R * Math.cos(Math.PI / 6); // ~0.762
  const bottomY = -R * 0.5; // -0.44
  const depth = 1.06;

  const triShape = new THREE.Shape();
  triShape.moveTo(0, R);
  triShape.lineTo(-halfBase, bottomY);
  triShape.lineTo(halfBase, bottomY);
  triShape.closePath();

  const prismGeo = new THREE.ExtrudeGeometry(triShape, {
    depth,
    bevelEnabled: true,
    bevelThickness: 0.042,
    bevelSize: 0.036,
    bevelSegments: 4,
    curveSegments: 8,
  });
  prismGeo.translate(0, 0, -depth / 2);
  prismGeo.computeVertexNormals();

  // Tuned dark-stage optical crystal: real physical transmission + IOR without
  // washing the flat front face out into milky studio gray.
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x7da4d4,
    metalness: 0.02,
    roughness: 0.05,
    transmission: 0.94,
    ior: 1.52,
    thickness: 1.4,
    attenuationColor: new THREE.Color(0x25487a),
    attenuationDistance: 2.2,
    iridescence: 0.52,
    iridescenceIOR: 1.38,
    clearcoat: 0.45,
    clearcoatRoughness: 0.05,
    specularIntensity: 0.95,
    specularColor: new THREE.Color(0xe0f2fe),
    envMapIntensity: 0.42,
  });

  const prismGroup = new THREE.Group();
  opticalRig.add(prismGroup);

  const prismMesh = new THREE.Mesh(prismGeo, glassMat);
  prismMesh.renderOrder = 2;
  prismGroup.add(prismMesh);

  // Crisp illuminated crystal bevel edges for jewel-like silhouette on obsidian stage
  const edgeGeo = new THREE.EdgesGeometry(prismGeo, 22);
  const edgeMat = new THREE.LineBasicMaterial({
    color: 0xe0f2fe,
    transparent: true,
    opacity: 0.72,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const prismEdges = new THREE.LineSegments(edgeGeo, edgeMat);
  prismEdges.renderOrder = 5;
  prismGroup.add(prismEdges);

  // Subtle crystalline specular inner contour frame (adds depth without flatness)
  const innerRimMat = new THREE.LineBasicMaterial({
    color: 0x93c5fd,
    transparent: true,
    opacity: 0.34,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const innerRim = new THREE.LineSegments(edgeGeo, innerRimMat);
  innerRim.scale.set(0.955, 0.955, 0.955);
  innerRim.renderOrder = 4;
  prismGroup.add(innerRim);

  // Linear grayscale alphaMaps for silky optical ray feathering
  const beamAlphaOut = createBeamAlphaMap({ fadeTop: true, fadeBottom: false });
  const beamAlphaIn = createBeamAlphaMap({ fadeTop: false, fadeBottom: true });

  // Key optical anchor points on the left & right faces of the prism
  const pIn = new THREE.Vector3(-0.42, 0.16, 0);
  const pOrigin = new THREE.Vector3(-2.22, -0.40, 0);

  // 2. Incoming Pure White Laser Beam (core + soft volumetric glow sheath)
  const inDir = new THREE.Vector3().subVectors(pIn, pOrigin);
  const inLen = inDir.length();
  const inQuat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    inDir.clone().normalize()
  );

  const incomingGroup = new THREE.Group();
  incomingGroup.position.copy(pOrigin).addScaledVector(inDir, 0.5);
  incomingGroup.quaternion.copy(inQuat);
  opticalRig.add(incomingGroup);

  const whiteCoreMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    alphaMap: beamAlphaIn,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const whiteCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.017, 0.02, inLen, 16, 1, true),
    whiteCoreMat
  );
  whiteCore.renderOrder = 8;
  incomingGroup.add(whiteCore);

  const whiteSheathMat = new THREE.MeshBasicMaterial({
    color: 0xdbeafe,
    alphaMap: beamAlphaIn,
    transparent: true,
    opacity: 0.28,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const whiteSheath = new THREE.Mesh(
    new THREE.CylinderGeometry(0.068, 0.082, inLen, 16, 1, true),
    whiteSheathMat
  );
  whiteSheath.renderOrder = 7;
  incomingGroup.add(whiteSheath);

  // Entry refraction flare sprite on left glass face
  const glowTex = createGlowSpriteTexture('#ffffff', '#93c5fd');
  const entryFlare = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowTex,
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
    })
  );
  entryFlare.position.copy(pIn);
  entryFlare.scale.set(0.42, 0.42, 1);
  entryFlare.renderOrder = 12;
  opticalRig.add(entryFlare);

  // 3. Internal Glowing Spectral Dispersion Fan (rendered visibly inside the crystal glass)
  const spectralColors = [
    { name: 'Red', hex: 0xff3b30, baseAngle: -0.18 },
    { name: 'Orange', hex: 0xff8c24, baseAngle: -0.24 },
    { name: 'Yellow', hex: 0xffd633, baseAngle: -0.30 },
    { name: 'Green', hex: 0x34d399, baseAngle: -0.36 },
    { name: 'Cyan', hex: 0x38bdf8, baseAngle: -0.42 },
    { name: 'Blue', hex: 0x4f6ef7, baseAngle: -0.48 },
    { name: 'Violet', hex: 0x9b5de5, baseAngle: -0.54 },
  ];

  const exitPoints = spectralColors.map((_, i) => {
    const t = lerp(0.54, 0.73, i / (spectralColors.length - 1));
    return new THREE.Vector3(halfBase * t, R - (R - bottomY) * t, 0);
  });

  // Internal wedge triangle fan mesh (depthTest: false + renderOrder: 10 so it shines cleanly inside glass!)
  const wedgeVerts = [];
  const wedgeCols = [];
  const cWhite = new THREE.Color(0xffffff);
  for (let i = 0; i < spectralColors.length - 1; i++) {
    const c1 = new THREE.Color(spectralColors[i].hex);
    const c2 = new THREE.Color(spectralColors[i + 1].hex);
    wedgeVerts.push(
      pIn.x, pIn.y, 0,
      exitPoints[i].x, exitPoints[i].y, 0,
      exitPoints[i + 1].x, exitPoints[i + 1].y, 0
    );
    wedgeCols.push(
      cWhite.r, cWhite.g, cWhite.b,
      c1.r, c1.g, c1.b,
      c2.r, c2.g, c2.b
    );
  }
  const wedgeGeo = new THREE.BufferGeometry();
  wedgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(wedgeVerts, 3));
  wedgeGeo.setAttribute('color', new THREE.Float32BufferAttribute(wedgeCols, 3));
  const wedgeMat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.58,
    blending: THREE.AdditiveBlending,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const internalWedge = new THREE.Mesh(wedgeGeo, wedgeMat);
  internalWedge.renderOrder = 10;
  opticalRig.add(internalWedge);

  // Crisp luminous internal refracted ray filaments across the crystal interior
  const innerRayVerts = [];
  const innerRayCols = [];
  for (let i = 0; i < spectralColors.length; i++) {
    const c = new THREE.Color(spectralColors[i].hex);
    innerRayVerts.push(
      pIn.x, pIn.y, 0,
      exitPoints[i].x, exitPoints[i].y, 0
    );
    innerRayCols.push(
      cWhite.r, cWhite.g, cWhite.b,
      c.r, c.g, c.b
    );
  }
  const innerRaysGeo = new THREE.BufferGeometry();
  innerRaysGeo.setAttribute('position', new THREE.Float32BufferAttribute(innerRayVerts, 3));
  innerRaysGeo.setAttribute('color', new THREE.Float32BufferAttribute(innerRayCols, 3));
  const innerRaysMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.85,
    blending: THREE.AdditiveBlending,
    depthTest: false,
    depthWrite: false,
  });
  const innerRays = new THREE.LineSegments(innerRaysGeo, innerRaysMat);
  innerRays.renderOrder = 11;
  opticalRig.add(innerRays);

  // Soft prismatic caustic glow along the exit face
  const exitMid = exitPoints[3];
  const exitFlare = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowTex,
      color: 0xe0f2fe,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
    })
  );
  exitFlare.position.copy(exitMid);
  exitFlare.scale.set(0.46, 0.52, 1);
  exitFlare.renderOrder = 12;
  opticalRig.add(exitFlare);

  // 4. Seven Smoothly Feathered Additive Spectral Dispersed Beams (Red -> Violet)
  const beamLength = 2.08;
  const spectralBeams = [];

  for (let i = 0; i < spectralColors.length; i++) {
    const spec = spectralColors[i];
    const pivot = new THREE.Group();
    pivot.position.copy(exitPoints[i]);
    opticalRig.add(pivot);

    // Cylinder aligned along +X: base (v=0) at prism exit, tip (v=1) at +beamLength (faded to 0)
    const coreGeo = new THREE.CylinderGeometry(0.016, 0.009, beamLength, 12, 1, true);
    coreGeo.translate(0, beamLength / 2, 0);
    coreGeo.rotateZ(-Math.PI / 2);

    const sheathGeo = new THREE.CylinderGeometry(0.068, 0.026, beamLength, 12, 1, true);
    sheathGeo.translate(0, beamLength / 2, 0);
    sheathGeo.rotateZ(-Math.PI / 2);

    const auraGeo = new THREE.CylinderGeometry(0.115, 0.042, beamLength, 12, 1, true);
    auraGeo.translate(0, beamLength / 2, 0);
    auraGeo.rotateZ(-Math.PI / 2);

    const coreMat = new THREE.MeshBasicMaterial({
      color: spec.hex,
      alphaMap: beamAlphaOut,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const sheathMat = new THREE.MeshBasicMaterial({
      color: spec.hex,
      alphaMap: beamAlphaOut,
      transparent: true,
      opacity: 0.30,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const auraMat = new THREE.MeshBasicMaterial({
      color: spec.hex,
      alphaMap: beamAlphaOut,
      transparent: true,
      opacity: 0.12,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    const sheathMesh = new THREE.Mesh(sheathGeo, sheathMat);
    const auraMesh = new THREE.Mesh(auraGeo, auraMat);
    coreMesh.renderOrder = 9;
    sheathMesh.renderOrder = 8;
    auraMesh.renderOrder = 7;

    pivot.add(coreMesh);
    pivot.add(sheathMesh);
    pivot.add(auraMesh);

    pivot.rotation.z = spec.baseAngle;
    spectralBeams.push({ pivot, spec, coreMat, sheathMat, index: i });
  }

  // 5. Delicate Gravitational Keplerian Orbit Arc (nod to Principia)
  const orbitGroup = new THREE.Group();
  orbitGroup.rotation.set(0.68, -0.32, 0.42);
  opticalRig.add(orbitGroup);

  const orbitPts = [];
  const orbitRx = 1.62;
  const orbitRz = 1.24;
  for (let i = 0; i < 128; i++) {
    const a = (i / 128) * Math.PI * 2;
    orbitPts.push(new THREE.Vector3(Math.cos(a) * orbitRx + 0.2, 0, Math.sin(a) * orbitRz));
  }
  const orbitLine = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(orbitPts),
    new THREE.LineBasicMaterial({
      color: 0xbfdbfe,
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  orbitGroup.add(orbitLine);

  const orbitingMass = new THREE.Mesh(
    new THREE.SphereGeometry(0.048, 20, 20),
    new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      emissive: 0x93c5fd,
      emissiveIntensity: 0.45,
      metalness: 0.85,
      roughness: 0.16,
    })
  );
  orbitGroup.add(orbitingMass);

  // 6. Subtle Floating Spectral Photon Motes
  const moteCount = 96;
  const motePos = new Float32Array(moteCount * 3);
  const moteCol = new Float32Array(moteCount * 3);
  const moteSeeds = new Float32Array(moteCount * 3);

  for (let i = 0; i < moteCount; i++) {
    const band = spectralColors[i % spectralColors.length];
    const c = new THREE.Color(band.hex);
    const dist = 0.30 + ((i * 37) % 100) / 100 * 1.85;
    const angle = band.baseAngle + (((i * 19) % 100) / 100 - 0.5) * 0.14;
    const zJitter = (((i * 53) % 100) / 100 - 0.5) * 0.68;

    motePos[i * 3] = 0.46 + Math.cos(angle) * dist;
    motePos[i * 3 + 1] = 0.05 + Math.sin(angle) * dist;
    motePos[i * 3 + 2] = zJitter;

    moteSeeds[i * 3] = dist;
    moteSeeds[i * 3 + 1] = angle;
    moteSeeds[i * 3 + 2] = zJitter;

    moteCol[i * 3] = c.r;
    moteCol[i * 3 + 1] = c.g;
    moteCol[i * 3 + 2] = c.b;
  }

  const motesGeo = new THREE.BufferGeometry();
  motesGeo.setAttribute('position', new THREE.BufferAttribute(motePos, 3));
  motesGeo.setAttribute('color', new THREE.BufferAttribute(moteCol, 3));

  const motesMat = new THREE.PointsMaterial({
    size: 0.05,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.48,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const photonMotes = new THREE.Points(motesGeo, motesMat);
  opticalRig.add(photonMotes);

  const fadables = collectFadableMaterials(group);

  function setPresence(weight, baseScale = 1.0) {
    applyPresence(group, fadables, weight, baseScale);
  }

  function update(time, dt, scrollProgress = 0, audioAmp = 0) {
    if (!group.visible) return;

    // Scroll rotates the optical assembly & fans out the 7 spectral beams dynamically
    opticalRig.rotation.y = 0.30 + (scrollProgress - 0.5) * 0.58 + Math.sin(time * 0.32) * 0.04;
    opticalRig.rotation.x = 0.15 + Math.sin(scrollProgress * Math.PI) * 0.13;
    prismGroup.rotation.z = (scrollProgress - 0.5) * 0.12;

    // Fan dispersion widens dramatically as user scrolls through Newton
    const fanSpread = 0.80 + scrollProgress * 0.60 + audioAmp * 0.14;
    const centerIndex = 3;
    for (let i = 0; i < spectralBeams.length; i++) {
      const b = spectralBeams[i];
      const delta = (b.index - centerIndex) * -0.068 * fanSpread;
      b.pivot.rotation.z = -0.34 + delta;
      b.pivot.scale.x = 0.88 + scrollProgress * 0.18 + audioAmp * 0.10;
    }

    // Pulse entry & exit caustic flares with voice amplitude
    const flareScale = 0.40 + Math.sin(time * 3.1) * 0.04 + audioAmp * 0.24;
    entryFlare.scale.set(flareScale, flareScale, 1);
    const exitScale = 0.46 + audioAmp * 0.22;
    exitFlare.scale.set(exitScale, exitScale * 1.15, 1);

    // Keplerian orbiting mass
    const orbitAngle = time * 0.75 + scrollProgress * 2.2;
    orbitingMass.position.set(
      Math.cos(orbitAngle) * orbitRx + 0.2,
      0,
      Math.sin(orbitAngle) * orbitRz
    );

    // Gently drift photon motes outward along the spectrum fan
    const posAttr = motesGeo.attributes.position;
    for (let i = 0; i < moteCount; i++) {
      const baseDist = moteSeeds[i * 3];
      const baseAngle = moteSeeds[i * 3 + 1];
      const zBase = moteSeeds[i * 3 + 2];
      const travel = ((baseDist + time * 0.26) % 1.85) + 0.2;
      const spreadAngle = -0.34 + (baseAngle + 0.36) * fanSpread;
      posAttr.setXYZ(
        i,
        0.46 + Math.cos(spreadAngle) * travel,
        0.05 + Math.sin(spreadAngle) * travel,
        zBase + Math.sin(time * 0.9 + i) * 0.04
      );
    }
    posAttr.needsUpdate = true;
  }

  return {
    id: 'newton',
    group,
    setPresence,
    update,
    dispose: () => disposeHierarchy(group),
  };
}
