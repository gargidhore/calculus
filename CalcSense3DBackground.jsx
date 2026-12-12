import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Environment, Lightformer } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';

const TAU = Math.PI * 2;
const UP_AXIS = new THREE.Vector3(0, 1, 0);

// ---------------------------------------------------------------------------
// Mathematical Spine & Rolling Möbius–Saddle Surface Evaluator
// ---------------------------------------------------------------------------

/**
 * Evaluates the 3D position `P(s, w)` on the rolling Möbius–saddle ribbon
 * at spine parameter `s` in [0, 2π], cross-sectional offset `w` in [-W, W],
 * and continuous roll `phase`.
 */
function evaluateRibbonPosition(s, w, phase, outVec) {
  // Sweeping 3D saddle-deformed closed spine
  const cx = 5.4 * Math.sin(s) + 1.15 * Math.sin(2 * s);
  const cy = 1.85 * Math.sin(2 * s);
  const cz = 5.8 * Math.cos(s) - 1.1;

  // Analytical spine tangent dC/ds
  const tx = 5.4 * Math.cos(s) + 2.3 * Math.cos(2 * s);
  const ty = 3.7 * Math.cos(2 * s);
  const tz = -5.8 * Math.sin(s);
  const invT = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz);
  const ux = tx * invT;
  const uy = ty * invT;
  const uz = tz * invT;

  // Smooth periodic reference normal N_ref = normalize(T × (0, 1, 0))
  // Safe everywhere because (ux, uz) is never simultaneously zero on this curve.
  let nx = -uz;
  let ny = 0;
  let nz = ux;
  const invN = 1 / Math.sqrt(nx * nx + nz * nz);
  nx *= invN;
  nz *= invN;

  // Binormal B_ref = T × N_ref
  const bx = uy * nz - uz * ny;
  const by = uz * nx - ux * nz;
  const bz = ux * ny - uy * nx;

  // Möbius half-twist (0.5 * s) + rolling hyperbolic saddle undulation
  const rollArg = 2 * (s - phase);
  const twist = 0.5 * s + 0.45 * Math.sin(rollArg);
  const cosTw = Math.cos(twist);
  const sinTw = Math.sin(twist);

  // Twisted width & normal directions
  const wx = cosTw * nx + sinTw * bx;
  const wy = cosTw * ny + sinTw * by;
  const wz = cosTw * nz + sinTw * bz;

  const hnx = -sinTw * nx + cosTw * bx;
  const hny = -sinTw * ny + cosTw * by;
  const hnz = -sinTw * nz + cosTw * bz;

  // Hyperbolic paraboloid cross-sectional saddle curvature
  const saddleLift = 0.3 * (w * w - 0.42) * Math.cos(rollArg);

  outVec.set(
    cx + w * wx + saddleLift * hnx,
    cy + w * wy + saddleLift * hny,
    cz + w * wz + saddleLift * hnz
  );
}

const _pA = new THREE.Vector3();
const _pB = new THREE.Vector3();
const _pC = new THREE.Vector3();
const _dS = new THREE.Vector3();
const _dW = new THREE.Vector3();

/**
 * Computes both position and exact surface normal via central differences.
 */
function evaluateRibbonPointAndNormal(s, w, phase, outPos, outNormal) {
  const eps = 0.0025;
  evaluateRibbonPosition(s, w, phase, outPos);

  evaluateRibbonPosition(s + eps, w, phase, _pA);
  evaluateRibbonPosition(s - eps, w, phase, _pB);
  _dS.subVectors(_pA, _pB);

  evaluateRibbonPosition(s, w + eps, phase, _pA);
  evaluateRibbonPosition(s, w - eps, phase, _pC);
  _dW.subVectors(_pA, _pC);

  outNormal.crossVectors(_dS, _dW).normalize();
}

// ---------------------------------------------------------------------------
// Input Tracker (Scroll Fly-Through + Damped Cursor Orbit)
// ---------------------------------------------------------------------------

function useInputRef() {
  const inputRef = useRef({
    scrollY: typeof window !== 'undefined' ? window.scrollY : 0,
    lastScrollY: typeof window !== 'undefined' ? window.scrollY : 0,
    scrollVelocity: 0,
    pointerX: 0,
    pointerY: 0,
  });

  useEffect(() => {
    const onScroll = () => {
      const y = window.scrollY;
      const delta = y - inputRef.current.lastScrollY;
      inputRef.current.lastScrollY = y;
      inputRef.current.scrollY = y;
      inputRef.current.scrollVelocity = THREE.MathUtils.clamp(
        inputRef.current.scrollVelocity + Math.abs(delta) * 0.02,
        0,
        5.5
      );
    };

    const onPointerMove = (e) => {
      const nx = (e.clientX / window.innerWidth) * 2 - 1;
      const ny = (e.clientY / window.innerHeight) * 2 - 1;
      inputRef.current.pointerX = THREE.MathUtils.clamp(nx, -1, 1);
      inputRef.current.pointerY = THREE.MathUtils.clamp(ny, -1, 1);
    };

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('pointermove', onPointerMove);
    };
  }, []);

  return inputRef;
}

// ---------------------------------------------------------------------------
// 1. Endless Rolling Möbius & Saddle Ribbon
// ---------------------------------------------------------------------------

const SEG_S = 180;
const SEG_W = 16;
const HALF_WIDTH = 1.15;

function RollingMobiusRibbon({ phaseRef }) {
  const tmpPos = useMemo(() => new THREE.Vector3(), []);
  const tmpNorm = useMemo(() => new THREE.Vector3(), []);

  const geometry = useMemo(() => {
    const vertCount = (SEG_S + 1) * (SEG_W + 1);
    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const ribbonCoords = new Float32Array(vertCount * 2);
    const indices = [];

    let ptr2 = 0;
    for (let i = 0; i <= SEG_S; i++) {
      const s = (i / SEG_S) * TAU;
      for (let j = 0; j <= SEG_W; j++) {
        const w = ((j / SEG_W) * 2 - 1) * HALF_WIDTH;
        ribbonCoords[ptr2++] = s;
        ribbonCoords[ptr2++] = w;
      }
    }

    const rowStride = SEG_W + 1;
    for (let i = 0; i < SEG_S; i++) {
      for (let j = 0; j < SEG_W; j++) {
        const a = i * rowStride + j;
        const b = (i + 1) * rowStride + j;
        const c = (i + 1) * rowStride + (j + 1);
        const d = i * rowStride + (j + 1);
        indices.push(a, b, d, b, c, d);
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geom.setAttribute('aRibbonCoord', new THREE.BufferAttribute(ribbonCoords, 2));
    geom.setIndex(indices);
    return geom;
  }, []);

  const uniforms = useMemo(
    () => ({
      uPhase: { value: 0 },
      uCyan: { value: new THREE.Color('#00f5d4') },
      uViolet: { value: new THREE.Color('#7c3aed') },
      uAmber: { value: new THREE.Color('#f59e0b') },
    }),
    []
  );

  const material = useMemo(() => {
    const mat = new THREE.MeshPhysicalMaterial({
      color: '#070b18',
      metalness: 0.22,
      roughness: 0.16,
      clearcoat: 1.0,
      clearcoatRoughness: 0.12,
      iridescence: 0.88,
      iridescenceIOR: 1.45,
      iridescenceThicknessRange: [150, 560],
      ior: 1.52,
      reflectivity: 0.92,
      envMapIntensity: 1.45,
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uPhase = uniforms.uPhase;
      shader.uniforms.uCyan = uniforms.uCyan;
      shader.uniforms.uViolet = uniforms.uViolet;
      shader.uniforms.uAmber = uniforms.uAmber;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec2 aRibbonCoord;
          varying vec2 vRibbonCoord;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vRibbonCoord = aRibbonCoord;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uPhase;
          uniform vec3 uCyan;
          uniform vec3 uViolet;
          uniform vec3 uAmber;
          varying vec2 vRibbonCoord;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          // Symmetric across w=0 so the Möbius 180° seam is completely seamless
          float sRoll = vRibbonCoord.x - uPhase;
          float absW = abs(vRibbonCoord.y);

          // Glowing fiber-optic longitudinal isolines
          float wScaled = absW * 4.2;
          float wDist = abs(fract(wScaled - 0.5) - 0.5) / max(fwidth(wScaled), 0.0001);
          float wLine = 1.0 - smoothstep(0.0, 1.35, wDist);

          // Outer edge fiber-optic rim
          float edgeRim = smoothstep(0.96, 1.15, absW);

          // Rolling transverse calculus grid ticks
          float sScaled = sRoll * 5.72957795; // 360 / 2pi / 10
          float sDist = abs(fract(sScaled - 0.5) - 0.5) / max(fwidth(sScaled), 0.0001);
          float sLine = 1.0 - smoothstep(0.0, 1.3, sDist);

          vec3 seamColor = mix(uViolet, uCyan, 0.5 + 0.5 * sin(sRoll * 2.0));
          totalEmissiveRadiance += seamColor * (wLine * 0.65 + sLine * 0.25);
          totalEmissiveRadiance += mix(uCyan, uAmber, 0.35) * edgeRim * 1.15;`
        );
    };

    mat.customProgramCacheKey = () => 'calcsense-mobius-ribbon-v1';
    return mat;
  }, [uniforms]);

  useEffect(() => {
    return () => {
      geometry.dispose();
      material.dispose();
    };
  }, [geometry, material]);

  useFrame(() => {
    const phase = phaseRef.current;
    uniforms.uPhase.value = phase;

    const posAttr = geometry.attributes.position;
    const normAttr = geometry.attributes.normal;
    const coordAttr = geometry.attributes.aRibbonCoord;
    const posArr = posAttr.array;
    const normArr = normAttr.array;
    const coordArr = coordAttr.array;
    const count = posAttr.count;

    for (let i = 0; i < count; i++) {
      const s = coordArr[i * 2];
      const w = coordArr[i * 2 + 1];
      evaluateRibbonPointAndNormal(s, w, phase, tmpPos, tmpNorm);

      const idx = i * 3;
      posArr[idx] = tmpPos.x;
      posArr[idx + 1] = tmpPos.y;
      posArr[idx + 2] = tmpPos.z;

      normArr[idx] = tmpNorm.x;
      normArr[idx + 1] = tmpNorm.y;
      normArr[idx + 2] = tmpNorm.z;
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
  });

  return <mesh geometry={geometry} material={material} />;
}

// ---------------------------------------------------------------------------
// 2. Concentric Gyroscopic Coordinate Rings (Astrolabe)
// ---------------------------------------------------------------------------

const RING_SPECS = [
  { radius: 7.4, tilt: [0.42, 0.25, 0.15], speed: [0.06, -0.09, 0.03], color: '#00f5d4' },
  { radius: 9.2, tilt: [-0.55, 0.4, -0.3], speed: [-0.05, 0.07, -0.04], color: '#7c3aed' },
  { radius: 11.1, tilt: [0.18, -0.6, 0.48], speed: [0.04, 0.05, 0.06], color: '#f59e0b' },
];

const TICK_COUNT = 72;

function GyroscopicRing({ spec, titaniumMat }) {
  const groupRef = useRef(null);
  const ticksRef = useRef(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const glassRingMat = useMemo(() => {
    const mat = new THREE.MeshPhysicalMaterial({
      color: '#0a1020',
      metalness: 0.18,
      roughness: 0.14,
      clearcoat: 1.0,
      iridescence: 0.7,
      envMapIntensity: 1.3,
      transparent: true,
      opacity: 0.42,
      side: THREE.DoubleSide,
      depthWrite: false,
    });

    const accent = new THREE.Color(spec.color);
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uAccent = { value: accent };
      shader.uniforms.uRadius = { value: spec.radius };

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vLocalRingPos;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vLocalRingPos = position;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uAccent;
          uniform float uRadius;
          varying vec3 vLocalRingPos;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          float r = length(vLocalRingPos.xy);
          float angle = atan(vLocalRingPos.y, vLocalRingPos.x);

          // Polar coordinate concentric isolines
          float rScaled = (r - uRadius) * 6.0;
          float rLine = 1.0 - smoothstep(0.0, 1.35, abs(fract(rScaled - 0.5) - 0.5) / max(fwidth(rScaled), 0.0001));

          // Degree radial ticks
          float aScaled = angle * 11.4591559; // 72 ticks around 2pi
          float aLine = 1.0 - smoothstep(0.0, 1.4, abs(fract(aScaled - 0.5) - 0.5) / max(fwidth(aScaled), 0.0001));

          totalEmissiveRadiance += uAccent * (rLine * 0.55 + aLine * 0.25);`
        );
    };
    mat.customProgramCacheKey = () => `astrolabe-ring-${spec.radius}`;
    return mat;
  }, [spec.color, spec.radius]);

  // Populate instanced degree ticks once on mount
  useEffect(() => {
    const mesh = ticksRef.current;
    if (!mesh) return;
    for (let i = 0; i < TICK_COUNT; i++) {
      const theta = (i / TICK_COUNT) * TAU;
      const isMajor = i % 6 === 0;
      const rTick = spec.radius - (isMajor ? 0.28 : 0.22);
      dummy.position.set(Math.cos(theta) * rTick, Math.sin(theta) * rTick, 0);
      dummy.rotation.set(0, 0, theta);
      dummy.scale.set(isMajor ? 1.8 : 0.9, 1, 1);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [dummy, spec.radius]);

  useEffect(() => {
    return () => glassRingMat.dispose();
  }, [glassRingMat]);

  useFrame((_, rawDelta) => {
    const grp = groupRef.current;
    if (!grp) return;
    const dt = Math.min(rawDelta, 0.05);
    grp.rotation.x += spec.speed[0] * dt;
    grp.rotation.y += spec.speed[1] * dt;
    grp.rotation.z += spec.speed[2] * dt;
  });

  return (
    <group ref={groupRef} rotation={spec.tilt}>
      {/* Anodized dark titanium outer bezel */}
      <mesh material={titaniumMat}>
        <torusGeometry args={[spec.radius, 0.055, 16, 128]} />
      </mesh>

      {/* Frosted glass polar-coordinate band */}
      <mesh material={glassRingMat}>
        <ringGeometry args={[spec.radius - 0.56, spec.radius - 0.07, 128, 1]} />
      </mesh>

      {/* Instanced 3D degree ticks */}
      <instancedMesh ref={ticksRef} args={[undefined, undefined, TICK_COUNT]}>
        <boxGeometry args={[0.14, 0.022, 0.028]} />
        <meshStandardMaterial
          color={spec.color}
          emissive={spec.color}
          emissiveIntensity={1.4}
          roughness={0.25}
        />
      </instancedMesh>
    </group>
  );
}

function AstrolabeRings() {
  const titaniumMat = useMemo(
    () =>
      new THREE.MeshPhysicalMaterial({
        color: '#111827',
        metalness: 0.9,
        roughness: 0.26,
        clearcoat: 0.4,
        envMapIntensity: 1.5,
      }),
    []
  );

  useEffect(() => () => titaniumMat.dispose(), [titaniumMat]);

  return (
    <group>
      {RING_SPECS.map((spec) => (
        <GyroscopicRing key={spec.radius} spec={spec} titaniumMat={titaniumMat} />
      ))}
    </group>
  );
}

// ---------------------------------------------------------------------------
// 3. Dynamic Tangent Plane & Critical Point Probes
// ---------------------------------------------------------------------------

const PROBE_CONFIGS = [
  { id: 'max', sOffset: 0.4, wOffset: 0.2, speed: 0.22, color: '#00f5d4' },
  { id: 'lagrange-1', sOffset: 2.1, wOffset: -0.25, speed: 0.18, color: '#f59e0b' },
  { id: 'min', sOffset: 3.7, wOffset: 0.15, speed: 0.25, color: '#7c3aed' },
  { id: 'lagrange-2', sOffset: 5.1, wOffset: -0.15, speed: 0.2, color: '#f59e0b' },
];

function RibbonProbes({ phaseRef }) {
  const probeRefs = useRef([]);
  const amberLightRef = useRef(null);
  const tmpPos = useMemo(() => new THREE.Vector3(), []);
  const tmpNorm = useMemo(() => new THREE.Vector3(), []);

  const squareGeom = useMemo(() => new THREE.PlaneGeometry(1.35, 1.35), []);
  const borderGeom = useMemo(() => new THREE.EdgesGeometry(squareGeom), [squareGeom]);
  const glassSquareMat = useMemo(
    () =>
      new THREE.MeshPhysicalMaterial({
        color: '#cffafe',
        metalness: 0.1,
        roughness: 0.12,
        clearcoat: 1.0,
        iridescence: 0.65,
        envMapIntensity: 1.8,
        transparent: true,
        opacity: 0.22,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    []
  );

  useEffect(() => {
    return () => {
      squareGeom.dispose();
      borderGeom.dispose();
      glassSquareMat.dispose();
    };
  }, [squareGeom, borderGeom, glassSquareMat]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const phase = phaseRef.current;

    PROBE_CONFIGS.forEach((cfg, i) => {
      const grp = probeRefs.current[i];
      if (!grp) return;

      const s = (cfg.sOffset + t * cfg.speed) % TAU;
      const w = cfg.wOffset + Math.sin(t * 0.6 + i) * 0.28;

      evaluateRibbonPointAndNormal(s, w, phase, tmpPos, tmpNorm);
      grp.position.copy(tmpPos).addScaledVector(tmpNorm, 0.03);
      grp.quaternion.setFromUnitVectors(UP_AXIS, tmpNorm);

      // Anchor warm golden-amber highlight light near primary Lagrange probe
      if (i === 1 && amberLightRef.current) {
        amberLightRef.current.position.copy(tmpPos).addScaledVector(tmpNorm, 1.1);
      }
    });
  });

  return (
    <>
      <pointLight
        ref={amberLightRef}
        color="#f59e0b"
        intensity={4.2}
        distance={12}
        decay={2}
      />
      {PROBE_CONFIGS.map((cfg, i) => (
        <group
          key={cfg.id}
          ref={(el) => {
            probeRefs.current[i] = el;
          }}
        >
          {/* Optical-glass tangent square */}
          <mesh geometry={squareGeom} material={glassSquareMat} rotation={[-Math.PI / 2, 0, 0]} />
          <lineSegments geometry={borderGeom} rotation={[-Math.PI / 2, 0, 0]}>
            <lineBasicMaterial color={cfg.color} transparent opacity={0.85} />
          </lineSegments>

          {/* Glowing critical-point energy orb */}
          <mesh position={[0, 0.07, 0]}>
            <sphereGeometry args={[0.12, 20, 20]} />
            <meshStandardMaterial
              color={cfg.color}
              emissive={cfg.color}
              emissiveIntensity={2.8}
              toneMapped={false}
            />
          </mesh>

          {/* Normal vector stem */}
          <mesh position={[0, 0.38, 0]}>
            <cylinderGeometry args={[0.012, 0.012, 0.65, 8]} />
            <meshBasicMaterial color={cfg.color} transparent opacity={0.65} />
          </mesh>
        </group>
      ))}
    </>
  );
}

// ---------------------------------------------------------------------------
// 4. Volumetric Math Syntax Dust & Microscopic Motes
// ---------------------------------------------------------------------------

const HOLO_SYMBOLS = [
  { label: '∂f/∂x', pos: [-6.4, 3.8, -2.5], color: '#00f5d4' },
  { label: '∇²f', pos: [6.2, 4.1, -4.2], color: '#7c3aed' },
  { label: 'J(u,v)', pos: [-4.8, -3.4, 2.4], color: '#f59e0b' },
  { label: '∮', pos: [5.5, -2.9, 1.8], color: '#00f5d4' },
  { label: 'λ', pos: [0.4, 5.2, -5.8], color: '#a78bfa' },
];

function createHoloTexture(text, color) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '600 44px "JetBrains Mono", "Cambria Math", serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = color;
    ctx.shadowBlur = 16;
    ctx.fillStyle = color;
    ctx.fillText(text, 128, 64);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

const MOTE_COUNT = 220;

function VolumetricMathDust() {
  const spriteRefs = useRef([]);
  const motesRef = useRef(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const symbols = useMemo(
    () =>
      HOLO_SYMBOLS.map((s) => ({
        ...s,
        texture: createHoloTexture(s.label, s.color),
      })),
    []
  );

  const motes = useMemo(() => {
    const arr = [];
    for (let i = 0; i < MOTE_COUNT; i++) {
      const r = 3.5 + Math.random() * 11.5;
      const theta = Math.random() * TAU;
      const y = (Math.random() - 0.5) * 11;
      arr.push({
        r,
        theta,
        y,
        angularSpeed: (Math.random() - 0.5) * 0.08,
        bobPhase: Math.random() * TAU,
        scale: 0.45 + Math.random() * 0.9,
      });
    }
    return arr;
  }, []);

  useEffect(() => {
    return () => symbols.forEach((s) => s.texture.dispose());
  }, [symbols]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = clock.getElapsedTime();

    symbols.forEach((sym, i) => {
      const sp = spriteRefs.current[i];
      if (!sp) return;
      sp.position.y = sym.pos[1] + Math.sin(t * 0.45 + i * 1.5) * 0.35;
      sp.position.x = sym.pos[0] + Math.cos(t * 0.3 + i) * 0.25;
    });

    const mesh = motesRef.current;
    if (!mesh) return;
    for (let i = 0; i < MOTE_COUNT; i++) {
      const m = motes[i];
      m.theta += m.angularSpeed * dt;
      dummy.position.set(
        Math.cos(m.theta) * m.r,
        m.y + Math.sin(t * 0.6 + m.bobPhase) * 0.25,
        Math.sin(m.theta) * m.r
      );
      dummy.scale.setScalar(m.scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  });

  return (
    <group>
      {symbols.map((sym, i) => (
        <sprite
          key={sym.label}
          ref={(el) => {
            spriteRefs.current[i] = el;
          }}
          position={sym.pos}
          scale={[2.1, 1.05, 1]}
        >
          <spriteMaterial map={sym.texture} transparent opacity={0.34} depthWrite={false} fog />
        </sprite>
      ))}

      <instancedMesh ref={motesRef} args={[undefined, undefined, MOTE_COUNT]}>
        <icosahedronGeometry args={[0.028, 0]} />
        <meshBasicMaterial color="#93c5fd" transparent opacity={0.5} fog />
      </instancedMesh>
    </group>
  );
}

// ---------------------------------------------------------------------------
// 5. Kinetic Astrolabe Assembly, Scroll Fly-Through & Damped Cursor Orbit
// ---------------------------------------------------------------------------

function KineticSculpture({ inputRef }) {
  const assemblyRef = useRef(null);
  const phaseRef = useRef(0);
  const { camera } = useThree();

  const smoothed = useRef({
    tiltX: 0,
    tiltY: 0,
    scrollRatio: 0,
  });

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const input = inputRef.current;

    // Decay scroll velocity and advance continuous ribbon roll
    input.scrollVelocity = THREE.MathUtils.damp(input.scrollVelocity, 0, 4.2, dt);
    phaseRef.current += (0.42 + input.scrollVelocity * 0.9) * dt;

    // Scroll-driven fly-through along Z and subtle focal pitch
    const maxScroll = Math.max(
      1,
      typeof document !== 'undefined'
        ? document.documentElement.scrollHeight - window.innerHeight
        : 1000
    );
    const targetScrollRatio = THREE.MathUtils.clamp(input.scrollY / maxScroll, 0, 1);
    smoothed.current.scrollRatio = THREE.MathUtils.damp(
      smoothed.current.scrollRatio,
      targetScrollRatio,
      3.8,
      dt
    );

    const camZ = 16.5 - smoothed.current.scrollRatio * 7.2;
    const camY = 3.2 - smoothed.current.scrollRatio * 1.4;
    camera.position.set(0, camY, camZ);
    camera.lookAt(0, -0.3 * smoothed.current.scrollRatio, -1.0);

    // Spring-damped cursor orbit tilting the entire astrolabe assembly
    const targetTiltY = input.pointerX * 0.16;
    const targetTiltX = input.pointerY * 0.11;
    smoothed.current.tiltX = THREE.MathUtils.damp(smoothed.current.tiltX, targetTiltX, 4.5, dt);
    smoothed.current.tiltY = THREE.MathUtils.damp(smoothed.current.tiltY, targetTiltY, 4.5, dt);

    if (assemblyRef.current) {
      assemblyRef.current.rotation.x = smoothed.current.tiltX;
      assemblyRef.current.rotation.y = smoothed.current.tiltY;
    }
  });

  return (
    <group ref={assemblyRef}>
      <RollingMobiusRibbon phaseRef={phaseRef} />
      <AstrolabeRings />
      <RibbonProbes phaseRef={phaseRef} />
      <VolumetricMathDust />
    </group>
  );
}

// ---------------------------------------------------------------------------
// Main Exported Background Component
// ---------------------------------------------------------------------------

/**
 * Full-screen, fixed-position 3D kinetic mathematical sculpture background
 * for CalcSense ("Rolling Calculus Astrolabe & Möbius Ribbon").
 */
export default function CalcSense3DBackground() {
  const inputRef = useInputRef();

  return (
    <div
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: -1,
        pointerEvents: 'none',
        backgroundColor: '#030610',
        overflow: 'hidden',
      }}
    >
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 3.2, 16.5], fov: 44, near: 0.1, far: 100 }}
        gl={{
          antialias: true,
          alpha: false,
          powerPreference: 'high-performance',
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.05,
        }}
      >
        <color attach="background" args={['#030610']} />
        <fogExp2 attach="fog" args={['#030610', 0.036]} />

        {/* Procedural Studio Environment Map */}
        <Environment resolution={256} frames={1}>
          <Lightformer
            form="rect"
            intensity={2.6}
            color="#00f5d4"
            scale={[18, 4, 1]}
            position={[0, 10, 4]}
            rotation={[Math.PI / 2.6, 0, 0]}
          />
          <Lightformer
            form="rect"
            intensity={3.0}
            color="#7c3aed"
            scale={[16, 5, 1]}
            position={[-12, 3, -8]}
            rotation={[0, Math.PI / 3, 0]}
          />
          <Lightformer
            form="circle"
            intensity={2.0}
            color="#f59e0b"
            scale={[5, 5, 1]}
            position={[11, 2, 5]}
            rotation={[0, -Math.PI / 2.5, 0]}
          />
        </Environment>

        {/* Cinematic Lighting */}
        <hemisphereLight args={['#1e293b', '#030610', 0.45]} />
        <directionalLight position={[6, 12, 8]} intensity={2.2} color="#00f5d4" />
        <directionalLight position={[-10, 5, -10]} intensity={2.6} color="#7c3aed" />

        {/* Kinetic Sculpture */}
        <KineticSculpture inputRef={inputRef} />

        {/* Subtle Bloom for Fiber-Optic Seams & Critical Orbs */}
        <EffectComposer multisampling={0}>
          <Bloom
            intensity={0.42}
            luminanceThreshold={0.78}
            luminanceSmoothing={0.28}
            mipmapBlur
          />
        </EffectComposer>
      </Canvas>

      {/* Atmospheric contrast scrim for foreground UI, KaTeX, and Plotly legibility */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          background:
            'radial-gradient(circle at 50% 45%, rgba(3, 6, 16, 0.06) 0%, rgba(3, 6, 16, 0.5) 72%, rgba(3, 6, 16, 0.88) 100%)',
        }}
      />
    </div>
  );
}
