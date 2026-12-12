import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Environment, Lightformer } from '@react-three/drei';

// ---------------------------------------------------------------------------
// Mathematical Surface & Analytical Gradient
// ---------------------------------------------------------------------------

/**
 * Evaluates the rolling multivariable calculus surface height `y = f(x, z)`
 * and its analytical partial derivatives `(df/dx, df/dz)` at world-space
 * coordinates `(x, z)` for a given scroll/time phase.
 *
 * Combines a periodic wave `sin(u) * cos(v)` with hyperbolic paraboloid
 * saddle terms so maxima, minima, and saddle points emerge naturally.
 *
 * @param {number} x - World X coordinate.
 * @param {number} z - World Z coordinate.
 * @param {number} phase - Continuous phase offset driving forward wave motion.
 * @param {Float32Array} out - Pre-allocated 3-element array: [height, dhdx, dhdz].
 */
function evaluateSurface(x, z, phase, out) {
  const kx = 0.42;
  const kz = 0.42;
  const u = x * kx;
  const v = (z - phase) * kz;

  // Primary trigonometric wave: sin(u) * cos(v)
  const sinU = Math.sin(u);
  const cosU = Math.cos(u);
  const sinV = Math.sin(v);
  const cosV = Math.cos(v);
  const hTrig = 1.25 * sinU * cosV;
  const dhdxTrig = 1.25 * kx * cosU * cosV;
  const dhdzTrig = -1.25 * kz * sinU * sinV;

  // Periodic hyperbolic paraboloid saddle lattice: sin^2(0.5u) - cos^2(0.5v)
  const u2 = 0.5 * u;
  const v2 = 0.5 * v;
  const hSaddle = 0.65 * (Math.sin(u2) * Math.sin(u2) - Math.cos(v2) * Math.cos(v2));
  const dhdxSaddle = 0.65 * (0.5 * kx) * Math.sin(u);
  const dhdzSaddle = 0.65 * (0.5 * kz) * Math.sin(v);

  // Macro hyperbolic paraboloid envelope: (x^2 - z^2) gently windowed by a Gaussian
  const r2 = x * x + z * z;
  const env = Math.exp(-0.0032 * r2);
  const saddleMacro = 0.014 * (x * x * 0.45 - z * z * 0.12);
  const hMacro = saddleMacro * env;
  const dhdxMacro = (0.014 * 0.9 * x - 0.0064 * x * saddleMacro) * env;
  const dhdzMacro = (-0.014 * 0.24 * z - 0.0064 * z * saddleMacro) * env;

  out[0] = hTrig + hSaddle + hMacro;
  out[1] = dhdxTrig + dhdxSaddle + dhdxMacro;
  out[2] = dhdzTrig + dhdzSaddle + dhdzMacro;
}

// ---------------------------------------------------------------------------
// Shared Interaction State (Scroll & Mouse Parallax)
// ---------------------------------------------------------------------------

/**
 * Tracks window scroll position/velocity and normalized pointer coordinates
 * without triggering React re-renders.
 */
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
        inputRef.current.scrollVelocity + Math.abs(delta) * 0.018,
        0,
        6.0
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
// Rolling Calculus Surface + Topological Contour Isolines
// ---------------------------------------------------------------------------

const GRID_X = 128;
const GRID_Z = 128;
const TERRAIN_WIDTH = 46;
const TERRAIN_DEPTH = 52;

function RollingSurface({ phaseRef }) {
  const meshRef = useRef(null);
  const evalScratch = useMemo(() => new Float32Array(3), []);

  // Pre-build indexed XZ plane geometry so vertices update directly in place
  const geometry = useMemo(() => {
    const geom = new THREE.PlaneGeometry(TERRAIN_WIDTH, TERRAIN_DEPTH, GRID_X, GRID_Z);
    geom.rotateX(-Math.PI / 2);
    return geom;
  }, []);

  // Shader uniforms shared with MeshPhysicalMaterial's onBeforeCompile hook
  const uniforms = useMemo(
    () => ({
      uPhase: { value: 0 },
      uCyan: { value: new THREE.Color('#00f5d4') },
      uIndigo: { value: new THREE.Color('#6366f1') },
    }),
    []
  );

  const material = useMemo(() => {
    const mat = new THREE.MeshPhysicalMaterial({
      color: '#070b19',
      metalness: 0.35,
      roughness: 0.28,
      clearcoat: 0.88,
      clearcoatRoughness: 0.16,
      iridescence: 0.78,
      iridescenceIOR: 1.38,
      iridescenceThicknessRange: [140, 520],
      envMapIntensity: 1.15,
    });

    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uPhase = uniforms.uPhase;
      shader.uniforms.uCyan = uniforms.uCyan;
      shader.uniforms.uIndigo = uniforms.uIndigo;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vTerrainPos;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vTerrainPos = position;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uPhase;
          uniform vec3 uCyan;
          uniform vec3 uIndigo;
          varying vec3 vTerrainPos;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
          // Screen-space anti-aliased topological contour isolines
          float contourStep = 0.38;
          float hScaled = vTerrainPos.y / contourStep;
          float contourDist = abs(fract(hScaled - 0.5) - 0.5) / max(fwidth(hScaled), 0.0001);
          float minorContour = 1.0 - smoothstep(0.0, 1.35, contourDist);

          float majorStep = 1.52;
          float hMajor = vTerrainPos.y / majorStep;
          float majorDist = abs(fract(hMajor - 0.5) - 0.5) / max(fwidth(hMajor), 0.0001);
          float majorContour = 1.0 - smoothstep(0.0, 1.6, majorDist);

          // Delicate scrolling coordinate grid in (x, z - phase)
          vec2 gridCoord = vec2(vTerrainPos.x, vTerrainPos.z - uPhase) * 0.75;
          vec2 gridDeriv = max(fwidth(gridCoord), vec2(0.0001));
          vec2 gridLines = abs(fract(gridCoord - 0.5) - 0.5) / gridDeriv;
          float gridLine = 1.0 - smoothstep(0.0, 1.25, min(gridLines.x, gridLines.y));

          // Smooth radial fade so lines dissolve cleanly before the horizon
          float distFade = exp(-0.0028 * dot(vTerrainPos.xz, vTerrainPos.xz));

          vec3 contourGlow = mix(uIndigo, uCyan, clamp(vTerrainPos.y * 0.35 + 0.5, 0.0, 1.0));
          totalEmissiveRadiance += contourGlow * (minorContour * 0.28 + majorContour * 0.85) * distFade;
          totalEmissiveRadiance += uIndigo * (gridLine * 0.16) * distFade;`
        );
    };

    mat.customProgramCacheKey = () => 'calcsense-rolling-terrain-v1';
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
    const posArr = posAttr.array;
    const normArr = normAttr.array;
    const count = posAttr.count;

    for (let i = 0; i < count; i++) {
      const idx = i * 3;
      const x = posArr[idx];
      const z = posArr[idx + 2];

      evaluateSurface(x, z, phase, evalScratch);
      posArr[idx + 1] = evalScratch[0];

      // Analytical normal: normalize(-dh/dx, 1, -dh/dz)
      const nx = -evalScratch[1];
      const nz = -evalScratch[2];
      const invLen = 1 / Math.sqrt(nx * nx + 1 + nz * nz);
      normArr[idx] = nx * invLen;
      normArr[idx + 1] = invLen;
      normArr[idx + 2] = nz * invLen;
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
  });

  return <mesh ref={meshRef} geometry={geometry} material={material} receiveShadow />;
}

// ---------------------------------------------------------------------------
// Sliding Frosted-Glass Tangent Planes & Critical Point Orbs
// ---------------------------------------------------------------------------

const UP_AXIS = new THREE.Vector3(0, 1, 0);

const MARKER_CONFIGS = [
  { id: 'max', baseX: -4.2, baseZ: 2.2, color: '#00f5d4', kind: 'max' },
  { id: 'saddle-1', baseX: 3.4, baseZ: -0.8, color: '#f59e0b', kind: 'saddle' },
  { id: 'min', baseX: -1.6, baseZ: -5.4, color: '#6366f1', kind: 'min' },
  { id: 'saddle-2', baseX: 4.8, baseZ: 4.5, color: '#f59e0b', kind: 'saddle' },
];

function TangentMarkers({ phaseRef }) {
  const groupRefs = useRef([]);
  const saddleLightRef = useRef(null);
  const evalScratch = useMemo(() => new Float32Array(3), []);
  const normalVec = useMemo(() => new THREE.Vector3(), []);

  const planeGeom = useMemo(() => new THREE.PlaneGeometry(2.4, 2.4), []);
  const edgeGeom = useMemo(() => new THREE.EdgesGeometry(planeGeom), [planeGeom]);

  const glassMaterial = useMemo(
    () =>
      new THREE.MeshPhysicalMaterial({
        color: '#bae6fd',
        metalness: 0.12,
        roughness: 0.14,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
        iridescence: 0.55,
        envMapIntensity: 1.8,
        transparent: true,
        opacity: 0.24,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    []
  );

  useEffect(() => {
    return () => {
      planeGeom.dispose();
      edgeGeom.dispose();
      glassMaterial.dispose();
    };
  }, [planeGeom, edgeGeom, glassMaterial]);

  useFrame(({ clock }) => {
    const phase = phaseRef.current;
    const t = clock.getElapsedTime();

    MARKER_CONFIGS.forEach((cfg, i) => {
      const grp = groupRefs.current[i];
      if (!grp) return;

      // Gentle lateral drift so each marker explores neighboring curvature
      const x = cfg.baseX + Math.sin(t * 0.28 + i * 1.7) * 0.9;
      const z = cfg.baseZ + Math.cos(t * 0.22 + i * 1.3) * 0.7;

      evaluateSurface(x, z, phase, evalScratch);
      const y = evalScratch[0];

      normalVec.set(-evalScratch[1], 1, -evalScratch[2]).normalize();
      grp.position.set(x, y + 0.04, z);
      grp.quaternion.setFromUnitVectors(UP_AXIS, normalVec);

      // Keep the warm amber accent light anchored near the primary saddle marker
      if (i === 1 && saddleLightRef.current) {
        saddleLightRef.current.position.set(x, y + 1.35, z);
      }
    });
  });

  return (
    <>
      <pointLight
        ref={saddleLightRef}
        color="#f59e0b"
        intensity={3.5}
        distance={11}
        decay={2}
      />
      {MARKER_CONFIGS.map((cfg, i) => (
        <group
          key={cfg.id}
          ref={(el) => {
            groupRefs.current[i] = el;
          }}
        >
          {/* Frosted-glass tangent plane (rotated into XZ local plane) */}
          <mesh geometry={planeGeom} material={glassMaterial} rotation={[-Math.PI / 2, 0, 0]} />
          <lineSegments geometry={edgeGeom} rotation={[-Math.PI / 2, 0, 0]}>
            <lineBasicMaterial color={cfg.color} transparent opacity={0.7} />
          </lineSegments>

          {/* Critical-point glowing orb */}
          <mesh position={[0, 0.08, 0]}>
            <sphereGeometry args={[0.14, 24, 24]} />
            <meshStandardMaterial
              color={cfg.color}
              emissive={cfg.color}
              emissiveIntensity={2.2}
              roughness={0.2}
            />
          </mesh>

          {/* Subtle surface normal vector stem */}
          <mesh position={[0, 0.48, 0]}>
            <cylinderGeometry args={[0.015, 0.015, 0.8, 8]} />
            <meshBasicMaterial color={cfg.color} transparent opacity={0.55} />
          </mesh>
        </group>
      ))}
    </>
  );
}

// ---------------------------------------------------------------------------
// Floating Billboarded Math Notation & Instanced Luminous Dust Motes
// ---------------------------------------------------------------------------

const MATH_SYMBOLS = [
  { text: '∂z/∂x', pos: [-7.5, 4.2, -3.5], color: '#00f5d4' },
  { text: '∂²f/∂x∂y', pos: [6.8, 4.8, -6.0], color: '#818cf8' },
  { text: '∇f', pos: [-3.2, 5.4, -9.0], color: '#00f5d4' },
  { text: 'J(u,v)', pos: [8.2, 3.6, 1.5], color: '#f59e0b' },
  { text: 'λ', pos: [-8.8, 3.5, 2.0], color: '#818cf8' },
];

function createSymbolTexture(label, color) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '600 44px "JetBrains Mono", "Fira Code", "Cambria Math", serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = color;
    ctx.shadowBlur = 14;
    ctx.fillStyle = color;
    ctx.fillText(label, 128, 64);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function FloatingMathNotation() {
  const spriteRefs = useRef([]);

  const items = useMemo(
    () =>
      MATH_SYMBOLS.map((sym) => ({
        ...sym,
        texture: createSymbolTexture(sym.text, sym.color),
      })),
    []
  );

  useEffect(() => {
    return () => {
      items.forEach((item) => item.texture.dispose());
    };
  }, [items]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    items.forEach((item, i) => {
      const sprite = spriteRefs.current[i];
      if (!sprite) return;
      sprite.position.y = item.pos[1] + Math.sin(t * 0.45 + i * 1.4) * 0.35;
      sprite.position.x = item.pos[0] + Math.cos(t * 0.25 + i) * 0.25;
    });
  });

  return (
    <group>
      {items.map((item, i) => (
        <sprite
          key={item.text}
          ref={(el) => {
            spriteRefs.current[i] = el;
          }}
          position={item.pos}
          scale={[2.2, 1.1, 1]}
        >
          <spriteMaterial
            map={item.texture}
            transparent
            opacity={0.34}
            depthWrite={false}
            fog
          />
        </sprite>
      ))}
    </group>
  );
}

const MOTE_COUNT = 180;

function LuminousDustMotes() {
  const instancedRef = useRef(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const motes = useMemo(() => {
    const arr = [];
    for (let i = 0; i < MOTE_COUNT; i++) {
      arr.push({
        x: (Math.random() - 0.5) * 34,
        y: 1.2 + Math.random() * 9.5,
        z: (Math.random() - 0.5) * 36,
        speedZ: 0.45 + Math.random() * 0.75,
        bobPhase: Math.random() * Math.PI * 2,
        scale: 0.5 + Math.random() * 0.9,
      });
    }
    return arr;
  }, []);

  useFrame(({ clock }, rawDelta) => {
    const mesh = instancedRef.current;
    if (!mesh) return;
    const delta = Math.min(rawDelta, 0.05);
    const t = clock.getElapsedTime();

    for (let i = 0; i < MOTE_COUNT; i++) {
      const m = motes[i];
      m.z += m.speedZ * delta;
      if (m.z > 18) m.z = -18;

      dummy.position.set(m.x, m.y + Math.sin(t * 0.7 + m.bobPhase) * 0.25, m.z);
      dummy.scale.setScalar(m.scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh ref={instancedRef} args={[undefined, undefined, MOTE_COUNT]}>
      <icosahedronGeometry args={[0.032, 0]} />
      <meshBasicMaterial color="#7dd3fc" transparent opacity={0.55} fog />
    </instancedMesh>
  );
}

// ---------------------------------------------------------------------------
// Camera Rig (Scroll-Driven Speed & Pitch + Damped ±5° Mouse Parallax)
// ---------------------------------------------------------------------------

const BASE_CAM_POS = new THREE.Vector3(0, 7.2, 15.5);
const BASE_LOOK_AT = new THREE.Vector3(0, 0.2, -3.5);
const MAX_PARALLAX_RAD = THREE.MathUtils.degToRad(5);

function CameraAndSimulationRig({ inputRef, phaseRef }) {
  const { camera } = useThree();
  const smoothed = useRef({
    yaw: 0,
    pitch: 0,
    scrollPitch: 0,
  });

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    const input = inputRef.current;

    // Decay scroll velocity smoothly back to zero
    input.scrollVelocity = THREE.MathUtils.damp(input.scrollVelocity, 0, 4.5, delta);

    // Advance continuous wave phase (base flow + scroll acceleration)
    phaseRef.current += (0.85 + input.scrollVelocity * 1.45) * delta;

    // Damped ±5° cursor parallax
    const targetYaw = -input.pointerX * MAX_PARALLAX_RAD;
    const targetPitch = -input.pointerY * (MAX_PARALLAX_RAD * 0.65);

    const maxScroll = Math.max(
      1,
      typeof document !== 'undefined'
        ? document.documentElement.scrollHeight - window.innerHeight
        : 1000
    );
    const scrollRatio = THREE.MathUtils.clamp(input.scrollY / maxScroll, 0, 1);
    const targetScrollPitch = scrollRatio * 0.14;

    smoothed.current.yaw = THREE.MathUtils.damp(smoothed.current.yaw, targetYaw, 4.2, delta);
    smoothed.current.pitch = THREE.MathUtils.damp(smoothed.current.pitch, targetPitch, 4.2, delta);
    smoothed.current.scrollPitch = THREE.MathUtils.damp(
      smoothed.current.scrollPitch,
      targetScrollPitch,
      3.5,
      delta
    );

    const offsetX = Math.sin(smoothed.current.yaw) * BASE_CAM_POS.z;
    const offsetY =
      BASE_CAM_POS.y +
      Math.sin(smoothed.current.pitch) * 3.2 -
      smoothed.current.scrollPitch * 2.4;
    const offsetZ = Math.cos(smoothed.current.yaw) * BASE_CAM_POS.z;

    camera.position.set(offsetX, offsetY, offsetZ);
    camera.lookAt(BASE_LOOK_AT.x, BASE_LOOK_AT.y - smoothed.current.scrollPitch * 2.0, BASE_LOOK_AT.z);
  });

  return null;
}

// ---------------------------------------------------------------------------
// Main Exported Background Component
// ---------------------------------------------------------------------------

/**
 * Full-screen, fixed-position 3D multivariable calculus background for CalcSense.
 * Renders at z-index: -1 with pointer-events: none so foreground UI & charts
 * remain 100% interactive and legible.
 */
export default function CalculusTerrainBackground() {
  const inputRef = useInputRef();
  const phaseRef = useRef(0);

  return (
    <div
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: -1,
        pointerEvents: 'none',
        backgroundColor: '#040711',
        overflow: 'hidden',
      }}
    >
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 7.2, 15.5], fov: 42, near: 0.1, far: 100 }}
        gl={{
          antialias: true,
          alpha: false,
          powerPreference: 'high-performance',
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.08,
        }}
      >
        <color attach="background" args={['#040711']} />
        <fogExp2 attach="fog" args={['#040711', 0.044]} />

        {/* Studio HDRI-style procedural reflections (zero external network fetches) */}
        <Environment resolution={256} frames={1}>
          <Lightformer
            form="rect"
            intensity={2.4}
            color="#00f5d4"
            scale={[18, 4, 1]}
            position={[0, 10, -4]}
            rotation={[Math.PI / 2.4, 0, 0]}
          />
          <Lightformer
            form="rect"
            intensity={2.8}
            color="#6366f1"
            scale={[16, 5, 1]}
            position={[-12, 4, -8]}
            rotation={[0, Math.PI / 3, 0]}
          />
          <Lightformer
            form="circle"
            intensity={1.6}
            color="#f59e0b"
            scale={[4, 4, 1]}
            position={[10, 3, 4]}
            rotation={[0, -Math.PI / 2.5, 0]}
          />
        </Environment>

        {/* Lighting Rig */}
        <hemisphereLight args={['#1e293b', '#040711', 0.45]} />
        <directionalLight position={[4, 14, 6]} intensity={2.1} color="#00f5d4" />
        <directionalLight position={[-10, 6, -12]} intensity={2.4} color="#6366f1" />

        {/* Simulation & Camera */}
        <CameraAndSimulationRig inputRef={inputRef} phaseRef={phaseRef} />

        {/* 3D Scene Elements */}
        <RollingSurface phaseRef={phaseRef} />
        <TangentMarkers phaseRef={phaseRef} />
        <FloatingMathNotation />
        <LuminousDustMotes />
      </Canvas>

      {/* Subtle atmospheric scrim to guarantee foreground UI legibility */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          background:
            'radial-gradient(circle at 50% 45%, rgba(4, 7, 17, 0.08) 0%, rgba(4, 7, 17, 0.52) 72%, rgba(4, 7, 17, 0.85) 100%)',
        }}
      />
    </div>
  );
}
