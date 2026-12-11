// How a CBCT becomes a panoramic: an interactive walk through cbct2pano on real scans.
// Coordinates: everything the algorithm builds lives in the head frame q = (x right, y back, z down), in mm.
// The `frame` group maps it to the screen's world (x, -z, y), so "up" on screen is up for the patient.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const Q = new URLSearchParams(location.search);
const STILL = Q.has('still');
const RECORD = Q.has('record');  // frames are stepped from outside (window.tick), page furniture hidden: used to make the GIFs
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const CASES = ['regular', 'open'];
const COL = { blue: 0x58c4dd, yellow: 0xffd84a, green: 0x83c167, red: 0xfc6255, chalk: 0xf3efe2 };
const $ = (id) => document.getElementById(id);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (t, a = 0, b = 1) => { const x = clamp((t - a) / (b - a)); return x * x * (3 - 2 * x); };

// ---------------------------------------------------------------------------------------------- renderer
const canvas = $('stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: STILL || RECORD });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0c1016);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 5, 4000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a3442, 1.15));
const sun = new THREE.DirectionalLight(0xffffff, 1.7);
sun.position.set(-160, 320, -260);
scene.add(sun);
const frame = new THREE.Group();
frame.matrixAutoUpdate = false;
frame.matrix.set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
scene.add(frame);
const toWorld = (x, y, z) => new THREE.Vector3(x, -z, y);

// ------------------------------------------------------------------------------------------------ loading
const bin = async (url, T) => new T(await (await fetch(url)).arrayBuffer());
const image = (url, raw = false) => new Promise((ok, no) => new THREE.TextureLoader().load(url, (t) => {
  t.colorSpace = raw ? THREE.NoColorSpace : THREE.SRGBColorSpace;
  t.anisotropy = 8;
  ok(t);
}, undefined, no));

function quad(corners, uvs, map, opts = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(corners.flat(), 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs.flat(), 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  return new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map, side: THREE.DoubleSide, transparent: true, depthWrite: false, ...opts }));
}

async function loadCase(slug) {
  const base = `./data/${slug}/`;
  const m = await (await fetch(base + 'meta.json')).json();
  const C = { slug, m, root: new THREE.Group(), mesh: {}, labels: [] };
  const L = m.arch.length, [z0, z1] = m.z_range, tr = m.trough;
  const R = m.R;
  C.L = L; C.z0 = z0; C.z1 = z1;

  // geometry helpers on this scan
  C.archAt = (s) => {
    const n = m.arch.xy.length, i = clamp(s / m.arch.step, 0, n - 1.001), i0 = Math.floor(i), f = i - i0;
    const a = m.arch.xy[i0], b = m.arch.xy[i0 + 1], na = m.arch.normal[i0], nb = m.arch.normal[i0 + 1];
    const nx = na[0] * (1 - f) + nb[0] * f, ny = na[1] * (1 - f) + nb[1] * f, l = Math.hypot(nx, ny);
    return { x: a[0] * (1 - f) + b[0] * f, y: a[1] * (1 - f) + b[1] * f, nx: nx / l, ny: ny / l };
  };
  C.field = (F, s, z) => {
    const [h, w] = tr.shape;
    const gx = clamp((s - tr.s0) / tr.cell, 0, w - 1.001), gz = clamp((z - tr.z0) / tr.cell, 0, h - 1.001);
    const x0 = Math.floor(gx), y0 = Math.floor(gz), fx = gx - x0, fy = gz - y0, i = y0 * w + x0;
    return (F[i] * (1 - fx) + F[i + 1] * fx) * (1 - fy) + (F[i + w] * (1 - fx) + F[i + w + 1] * fx) * fy;
  };
  C.surface = (s, z, d) => { const a = C.archAt(s); return [a.x + d * a.nx, a.y + d * a.ny, z]; };

  // the head: meshes, slices, biting ends and bite plane, rotating about the centre of the bite
  const tips = m.tips.map((t) => t.p);
  const ctr = tips.length ? [0, 1, 2].map((k) => tips.reduce((a, p) => a + p[k], 0) / tips.length) : [0, 0, 0];
  const Rc = R.map((row) => row[0] * ctr[0] + row[1] * ctr[1] + row[2] * ctr[2]);
  C.zc = Rc[2];
  C.qR = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(
    R[0][0], R[0][1], R[0][2], 0, R[1][0], R[1][1], R[1][2], 0, R[2][0], R[2][1], R[2][2], 0, 0, 0, 0, 1));
  C.squash = new THREE.Group();
  C.head = new THREE.Group();
  C.head.position.set(...Rc);
  C.inner = new THREE.Group();
  C.inner.position.set(-ctr[0], -ctr[1], -ctr[2]);
  C.head.add(C.inner); C.squash.add(C.head); C.root.add(C.squash);

  await Promise.all(m.meshes.map(async (d) => {
    const [pos, idx] = await Promise.all([bin(`${base}${d.key}.pos.bin`, Float32Array), bin(`${base}${d.key}.idx.bin`, Uint32Array)]);
    for (let i = 0; i < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ color: d.colour, roughness: d.key === 'metal' ? 0.25 : 0.6,
      metalness: d.key === 'metal' ? 0.7 : 0.0, transparent: true, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, mat);
    mesh.userData.base = d.opacity;
    C.mesh[d.key] = mesh;
    C.inner.add(mesh);
  }));

  const [ax, co, sa, evidence, sections, pano] = await Promise.all([
    image(base + 'slice_axial.jpg'), image(base + 'slice_coronal.jpg'), image(base + 'slice_sagittal.jpg'),
    image(base + 'evidence.png'), image(base + 'sections.jpg'), image(base + 'pano.jpg', true)]);
  const [X, Y, Z] = m.slices.size, [cx, cy, cz] = m.slices.at, c0 = m.c0;
  const P = (x, y, z) => [x - c0[0], y - c0[1], z - c0[2]];
  C.slices = new THREE.Group();
  C.slices.add(quad([P(0, 0, cz), P(X, 0, cz), P(X, Y, cz), P(0, Y, cz)], [[0, 1], [1, 1], [1, 0], [0, 0]], ax));
  C.slices.add(quad([P(0, cy, 0), P(X, cy, 0), P(X, cy, Z), P(0, cy, Z)], [[0, 1], [1, 1], [1, 0], [0, 0]], co));
  C.slices.add(quad([P(cx, 0, 0), P(cx, Y, 0), P(cx, Y, Z), P(cx, 0, Z)], [[0, 1], [1, 1], [1, 0], [0, 0]], sa));
  C.inner.add(C.slices);

  C.tips = new THREE.Group();
  const ball = new THREE.SphereGeometry(1.7, 16, 12);
  for (const t of m.tips) {
    const s = new THREE.Mesh(ball, new THREE.MeshBasicMaterial({ color: t.capped ? COL.yellow : COL.green, transparent: true, depthTest: false }));
    s.renderOrder = 8;
    s.position.set(...t.p);
    C.tips.add(s);
  }
  C.inner.add(C.tips);
  const disc = new THREE.CircleGeometry(60, 72);
  const n = new THREE.Vector3(-m.plane.a, -m.plane.b, 1).normalize();
  C.bite = new THREE.Mesh(disc, new THREE.MeshBasicMaterial({ color: COL.green, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  C.bite.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
  C.bite.position.set(...ctr);
  C.inner.add(C.bite);
  C.horiz = new THREE.Mesh(disc, new THREE.MeshBasicMaterial({ color: 0x9aa3ad, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  C.horiz.position.set(...Rc);
  C.root.add(C.horiz);

  // seen from above: where teeth, canals and lower jawbone are, and the curve through them
  const e = m.evidence;
  C.evidence = quad([[e.x0, e.y0, C.zc], [e.x1, e.y0, C.zc], [e.x1, e.y1, C.zc], [e.x0, e.y1, C.zc]],
    [[0, 1], [1, 1], [1, 0], [0, 0]], evidence);
  C.root.add(C.evidence);
  const pts = [];
  for (let s = 0; s <= L; s += 2) { const a = C.archAt(s); pts.push(new THREE.Vector3(a.x, a.y, C.zc)); }
  C.archSeg = pts.length * 3;
  C.arch = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), C.archSeg, 0.8, 8),
    new THREE.MeshBasicMaterial({ color: COL.blue }));
  C.root.add(C.arch);

  // the three directions at one point of the curve
  C.triad = new THREE.Group();
  const up = new THREE.Vector3(0, 1, 0);
  const arrow = (c) => {  // a shaft and a head thick enough to read, always drawn over the anatomy
    const g = new THREE.Group(), mat = new THREE.MeshBasicMaterial({ color: c, depthTest: false, transparent: true });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 20, 12), mat);
    const head = new THREE.Mesh(new THREE.ConeGeometry(2.4, 7, 16), mat);
    shaft.position.y = 10; head.position.y = 23.5;
    shaft.renderOrder = head.renderOrder = 12;
    g.add(shaft, head);
    g.setDirection = (v) => g.quaternion.setFromUnitVectors(up, v);
    C.triad.add(g);
    return g;
  };
  C.arrows = { s: arrow(COL.blue), d: arrow(COL.red), z: arrow(COL.chalk) };
  C.root.add(C.triad);

  // one vertical cut across the arch, with the scan on it
  C.secMeta = m.sections;
  C.section = quad([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], [[0, 1], [1, 1], [1, 0], [0, 0]], sections, { opacity: 0 });
  sections.repeat.set(1 / m.sections.cols, 1 / m.sections.rows);
  C.root.add(C.section);
  const line = (c, nPts) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nPts * 3), 3));
    const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: c, transparent: true, depthTest: false }));
    l.renderOrder = 10;
    C.root.add(l);
    return l;
  };
  C.nz = Math.floor(z1 - z0) + 1;
  C.lineD = line(COL.green, C.nz); C.lineIn = line(COL.yellow, C.nz); C.lineOut = line(COL.yellow, C.nz);
  C.nRays = Math.floor((z1 - z0) / 2.5);
  const rg = new THREE.BufferGeometry();
  rg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(C.nRays * 6), 3));
  C.rays = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: COL.chalk, transparent: true, depthTest: false }));
  C.rays.renderOrder = 11;
  C.root.add(C.rays);

  // focal surface and slab, as sheets over (s, z)
  const ns = Math.floor(L) + 1, nz = C.nz, yFlat = Math.min(...m.arch.xy.map((p) => p[1])) - 45;
  C.yFlat = yFlat;
  const pos = new Float32Array(ns * nz * 3), flat = new Float32Array(ns * nz * 3), uv = new Float32Array(ns * nz * 2);
  const pin = new Float32Array(ns * nz * 3), pout = new Float32Array(ns * nz * 3), idx = [];
  for (let j = 0; j < nz; j++) for (let i = 0; i < ns; i++) {
    const s = Math.min(i, L), z = Math.min(z0 + j, z1), k = j * ns + i;
    const D = C.field(tr.D, s, z), W = C.field(tr.W, s, z);
    pos.set(C.surface(s, z, D), k * 3); pin.set(C.surface(s, z, D - W), k * 3); pout.set(C.surface(s, z, D + W), k * 3);
    flat.set([L / 2 - s, yFlat, z], k * 3);
    uv.set([s / L, 1 - (z - z0) / (z1 - z0)], k * 2);
    if (i < ns - 1 && j < nz - 1) idx.push(k, k + 1, k + ns, k + 1, k + ns + 1, k + ns);
  }
  const sheet = (p) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setIndex(idx); return g; };
  const fg = sheet(pos);
  fg.setAttribute('flatPos', new THREE.BufferAttribute(flat, 3));
  fg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  C.focal = new THREE.Mesh(fg, new THREE.ShaderMaterial({
    transparent: true, side: THREE.DoubleSide, depthWrite: false,
    uniforms: { map: { value: pano }, paint: { value: 0 }, unroll: { value: 0 }, opacity: { value: 0 }, tint: { value: new THREE.Color(COL.green) } },
    vertexShader: `attribute vec3 flatPos; uniform float unroll; varying vec2 vUv;
      void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(mix(position, flatPos, unroll), 1.0); }`,
    fragmentShader: `uniform sampler2D map; uniform float paint, opacity; uniform vec3 tint; varying vec2 vUv;
      void main(){ float done = step(vUv.x, paint); float grid = step(0.94, fract(vUv.x * 40.0)) + step(0.94, fract(vUv.y * 18.0));
        vec4 bare = vec4(tint, 0.30 + 0.25 * min(grid, 1.0)); vec4 img = vec4(texture2D(map, vUv).rgb, 1.0);
        gl_FragColor = mix(bare, img, done); gl_FragColor.a *= opacity; }`,
  }));
  C.focal.renderOrder = 5;
  C.root.add(C.focal);
  const slabMat = () => new THREE.MeshBasicMaterial({ color: COL.yellow, transparent: true, side: THREE.DoubleSide, depthWrite: false });
  C.slabIn = new THREE.Mesh(sheet(pin), slabMat()); C.slabOut = new THREE.Mesh(sheet(pout), slabMat());
  C.slabIn.renderOrder = C.slabOut.renderOrder = 4;
  C.root.add(C.slabIn, C.slabOut);
  C.wMax = Math.max(...tr.W) * 2;
  return C;
}

// -------------------------------------------------------------------------------------------------- steps
const HOME = { pos: [150, 80, -270], target: [0, -6, 8] };
const deg = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)}°`;
const BASE = { slices: 0, bone: 1, teeth: 1, soft: 0, tips: 0, bite: 0, horiz: 0, level: 0, squash: 0, evidence: 0, arch: 0,
  triad: 0, section: 0, focal: 0, slab: 0, rays: 0, paint: 0, unroll: 0 };
const STEPS = [
  { name: 'The scan', title: 'A block of grey values', dur: 4, cam: () => HOME,
    text: (C) => `<p>A cone-beam CT is a three-dimensional block: here ${C.m.slices.size.map((v) => Math.round(v)).join(' × ')} mm,
      one grey value every ${C.m.spacing[0].toFixed(1)} mm. These are three flat cuts through it.</p>
      <p>A panoramic is a single picture of the whole dental arch. The arch is curved, so no flat cut can show it:
      we need a <span class="b">curved</span> one. The whole problem is deciding where it goes.</p>
      <p class="fact">Next, or the right arrow key, moves on. Every step can be replayed.</p>`,
    at: () => ({ slices: 1, bone: 0, teeth: 0 }) },
  { name: 'Structures', title: 'First, find the anatomy', dur: 5, cam: () => HOME,
    text: (C) => `<p>A neural network labels every voxel as one of 77 structures: each tooth and its <span class="r">pulp</span>,
      the jawbones, the alveolar canals (orange), crowns and implants.</p>
      <p>From here on the method is pure geometry on these shapes. The grey values are not looked at again until the last step.</p>
      <p class="fact">Drag to turn the head, scroll to zoom. Teeth are drawn glassy so the pulps show.</p>`,
    at: (t) => ({ slices: 1 - smooth(t, 0.1, 0.6) * 0.85, bone: smooth(t, 0.2, 0.7), teeth: smooth(t, 0, 0.5), soft: smooth(t, 0.5, 1) }) },
  { name: 'Which way is up', title: 'Level the bite, then tip it', dur: 9, cam: () => ({ pos: [330, 75, -60], target: [0, 0, 0] }),
    text: (C) => `<p>Heads sit differently in every scanner. Each tooth gives one dot, its <span class="g">biting end</span>, and a plane
      is fitted through them: the <span class="g">bite plane</span>. In this scan it is tilted ${deg(C.m.info.scan_pitch_deg)} in pitch and
      ${deg(C.m.info.scan_roll_deg)} in roll against the scanner's horizontal (grey).</p>
      <p>The head is then turned until the bite plane has no roll and slopes ${Math.round(C.m.info.pitch_deg)}° down towards the front: the
      position of a patient in a panoramic machine, and the reason the teeth smile in the picture. Every row of the panoramic
      will be a horizontal plane of the head in this position.</p>
      <p class="fact">${C.m.plane.teeth} teeth used. Yellow dots are teeth under a crown: they count for less.</p>`,
    at: (t) => ({ bone: 0.5, tips: smooth(t, 0.05, 0.25), bite: smooth(t, 0.2, 0.4), horiz: smooth(t, 0.2, 0.4), level: smooth(t, 0.55, 0.9) }) },
  { name: 'From above', title: 'One curve through the arch', dur: 9, cam: () => ({ pos: [0, 400, -60], target: [0, 0, 8] }),
    text: (C) => `<p>Look down on the head and forget height: teeth, canals and lower jawbone pile up into a horseshoe.</p>
      <p>A smooth <span class="b">curve</span> is drawn through its middle and continued straight at both ends. There is a single curve
      for both jaws; where the two dental arches do not line up, it runs between them.</p>
      <p class="fact">${Math.round(C.L)} mm long here, never bending tighter than a ${Math.round(C.m.info.min_radius)} mm radius.</p>`,
    at: (t) => ({ level: 1, bone: 0.8, squash: smooth(t, 0.08, 0.4), evidence: smooth(t, 0.3, 0.5), arch: smooth(t, 0.5, 0.95) }) },
  { name: 'Coordinates', title: 'Along, down, across', dur: 6, sweep: true, cam: () => ({ pos: [185, 140, -245], target: [0, -8, 0] }),
    text: () => `<p>The curve gives every point of the head three numbers: <i class="v b">s</i>, how far along the arch;
      <i class="v">z</i>, how far down; <i class="v r">d</i>, how far in front of the curve or behind it.</p>
      <p>The moving plane is one value of <i class="v b">s</i>: a vertical cut across the arch, with the scan on it.
      Each such cut will become <em>one column</em> of the panoramic.</p>`,
    at: (t) => ({ level: 1, bone: 0.35, teeth: 0.9, arch: 1, triad: smooth(t, 0.1, 0.4), section: smooth(t, 0.3, 0.7) }) },
  { name: 'Focal surface', title: 'Where each cut should look', dur: 6, sweep: true, cam: () => ({ pos: [185, 140, -245], target: [0, -8, 0] }),
    text: () => `<p>On every cut, one depth matters most. A smooth sheet is fitted through the anatomy, pulled hardest by
      <span class="r">pulps</span> and canals, then by teeth, only faintly by bone: the <span class="g">focal surface</span>.</p>
      <p>It leans with inclined teeth and slides from one arch to the other, which is how jaws that do not line up share one image.
      Watch the green line on the moving cut pass through the pulp.</p>`,
    at: (t) => ({ level: 1, bone: 0.12, teeth: 0.9, soft: 1, arch: 1, section: 1, focal: smooth(t, 0.1, 0.6) }) },
  { name: 'Slab', title: 'Thick enough for everything', dur: 6, sweep: true, cam: () => ({ pos: [185, 140, -245], target: [0, -8, 0] }),
    text: (C) => `<p>A sheet has no thickness, and a molar is a centimetre wide. Around the focal surface the method opens a
      <span class="y">slab</span>, as thin as it can be while every voxel of every tooth, pulp and canal stays inside.</p>
      <p>Its thickness changes smoothly, so the picture never shows a seam.</p>
      <p class="fact">Here: 8 mm where nothing asks for more, up to ${C.wMax.toFixed(0)} mm at the widest teeth;
      ${(100 * (C.m.info.coverage ?? 1)).toFixed(2)}% of tooth, pulp and canal voxels are inside.${(C.m.info.coverage ?? 1) < 0.9999
        ? ' The rest is the white fleck floating far from the jaws: a piece of vertebra the network took for a tooth. The method leaves it out and says so.' : ''}</p>`,
    at: (t) => ({ level: 1, bone: 0.1, teeth: 0.9, soft: 1, arch: 1, section: 1, focal: 0.8, slab: smooth(t, 0.1, 0.6) }) },
  { name: 'Rays', title: 'One ray, one pixel', dur: 16, sweep: true, paint: true, cam: () => ({ pos: [140, 100, -300], target: [0, -8, -5] }),
    text: () => `<p>Now the grey values come back. Through each point of the sheet a horizontal ray crosses the slab; the scan is
      sampled along it and the samples are blended into one pixel, weighted towards the focal surface.</p>
      <p>Cut after cut, the picture is painted onto the sheet.</p>
      <p class="fact">Other styles only change the blend: plain average, maximum, or a 1.5 mm slice.</p>`,
    at: () => ({ level: 1, bone: 0.05, teeth: 0.35, soft: 0.6, arch: 1, section: 1, focal: 1, slab: 0.5, rays: 1 }) },
  { name: 'Unroll', title: 'Flatten the sheet', dur: 8,
    cam: (C) => ({ pos: [0, -(C.z0 + C.z1) / 2 - 28, C.yFlat - 1.9 * C.L - 60], target: [0, -(C.z0 + C.z1) / 2 - 28, C.yFlat] }),
    text: (C) => `<p>Unrolled, the sheet is the panoramic. Columns are millimetres along the arch, rows are millimetres of height:
      distances on it are true, and the patient's right is on the left, as in a radiograph.</p>
      <p>Switch scan at the top right and step through again: the same rules ${C.slug === 'open'
        ? 'handled this open mouth, with its crowns, implant and missing molars' : 'also handle an open mouth with missing teeth'}.</p>`,
    at: (t) => ({ level: 1, bone: 0.5 * (1 - smooth(t, 0, 0.3)), teeth: 1 - smooth(t, 0, 0.35), arch: 1 - smooth(t, 0, 0.3),
      focal: 1, paint: 1, unroll: smooth(t, 0.2, 0.85) }) },
];

// --------------------------------------------------------------------------------------------- the player
let C = null, step = clamp(parseInt(Q.get('step') ?? '1') - 1, 0, STEPS.length - 1), tau = 0, userS = null, follow = true;
const S = { ...BASE };
const cache = {};
const tags = {};
for (const [k, html] of Object.entries({ s: '<i class="v b">s</i>', d: '<i class="v r">d</i>', z: '<i class="v">z</i>',
  bite: '<span class="g">bite plane</span>', horiz: 'horizontal' })) {
  const el = document.createElement('div'); el.className = 'tag'; el.innerHTML = html; document.body.appendChild(el); tags[k] = el;
}
function place(el, world, alpha) {
  const p = world.clone().project(camera);
  el.style.opacity = p.z < 1 ? clamp(alpha) : 0;
  el.style.transform = `translate(-50%,-50%) translate(${(p.x + 1) / 2 * innerWidth}px,${(1 - p.y) / 2 * innerHeight}px)`;
}
const world = (q) => toWorld(q[0], q[1], q[2]);

function show() {
  const st = STEPS[step];
  $('stepno').textContent = `Step ${step + 1} of ${STEPS.length}`;
  $('title').textContent = st.title;
  $('text').innerHTML = st.text(C);
  $('sweep').style.display = st.sweep ? 'flex' : 'none';
  $('prev').disabled = step === 0; $('next').disabled = step === STEPS.length - 1;
  [...$('rail').children].forEach((li, i) => (i === step ? li.firstChild.setAttribute('aria-current', 'step') : li.firstChild.removeAttribute('aria-current')));
  history.replaceState(null, '', `?case=${C.slug}&step=${step + 1}`);
}
let sweepStart = 0, fakeT = 0;
const clock = () => (RECORD ? fakeT : performance.now() / 1000);
function go(i) { step = clamp(i, 0, STEPS.length - 1); tau = REDUCED ? 1 : 0; userS = null; follow = true; sweepStart = clock(); show(); }

async function setCase(slug) {
  $('loading').style.display = 'grid';
  if (C) frame.remove(C.root);
  C = cache[slug] ?? (cache[slug] = await loadCase(slug));
  frame.add(C.root);
  [...$('cases').children].forEach((b) => b.setAttribute('aria-pressed', b.dataset.slug === slug));
  tau = REDUCED ? 1 : 0; userS = null; follow = true;
  show();
  $('loading').style.display = 'none';
}

function setOpacity(mesh, v) {
  if (!mesh) return;
  mesh.visible = v > 0.01;
  mesh.material.opacity = v;
  mesh.material.depthWrite = v > 0.7;
}

const tmpQ = new THREE.Quaternion(), ident = new THREE.Quaternion();
function update(dt, time) {
  const st = STEPS[step];
  tau = Math.min(1, tau + dt / st.dur);
  const T = { ...BASE, ...st.at(tau, C) };
  const k = STILL ? 1 : 1 - Math.exp(-dt * 7);
  for (const key in S) S[key] += (T[key] - S[key]) * k;
  let sFrac = userS ?? (st.paint ? smooth(tau, 0.04, 0.96) : REDUCED ? 0.3 : 0.5 - 0.44 * Math.cos((time - sweepStart) * 0.45));
  if (Q.has('s')) sFrac = parseFloat(Q.get('s'));
  if (userS === null) $('spos').value = sFrac;
  const paint = st.paint ? sFrac : S.paint;

  // the head
  C.head.quaternion.copy(tmpQ.slerpQuaternions(ident, C.qR, S.level));
  const sq = 1 - 0.985 * S.squash;
  C.squash.scale.z = sq; C.squash.position.z = C.zc * (1 - sq);
  const glass = 0.42 + 0.58 * (1 - S.soft);  // teeth turn glassy to let the pulps show
  for (const [key, mesh] of Object.entries(C.mesh)) {
    const b = mesh.userData.base;
    if (key === 'mandible' || key === 'maxilla' || key === 'sinuses') setOpacity(mesh, b * S.bone * (1 - 0.6 * S.squash));
    else if (key.startsWith('teeth')) setOpacity(mesh, S.teeth * glass);
    else setOpacity(mesh, S.teeth > 0.02 ? Math.min(1, S.teeth * 1.6) : 0);
  }
  C.slices.visible = S.slices > 0.01; C.slices.children.forEach((q) => { q.material.opacity = S.slices; });
  C.tips.visible = S.tips > 0.01; C.tips.children.forEach((t) => { t.material.opacity = S.tips; });
  C.bite.visible = S.bite > 0.01; C.bite.material.opacity = 0.34 * S.bite;
  C.horiz.visible = S.horiz > 0.01; C.horiz.material.opacity = 0.2 * S.horiz;
  C.evidence.visible = S.evidence > 0.01; C.evidence.material.opacity = S.evidence;
  C.arch.visible = S.arch > 0.005; C.arch.geometry.setDrawRange(0, Math.floor(S.arch * C.archSeg) * 48);

  // the moving cut
  const sm = C.secMeta, kSec = clamp(Math.round((sFrac * C.L - sm.s[0]) / (sm.s[1] - sm.s[0])), 0, sm.count - 1);
  const s = sm.s[kSec], a = C.archAt(s), h = sm.half;
  const sp = C.section.geometry.attributes.position, z0 = C.z0, z1 = C.z1;
  sp.setXYZ(0, a.x - h * a.nx, a.y - h * a.ny, z0); sp.setXYZ(1, a.x + h * a.nx, a.y + h * a.ny, z0);
  sp.setXYZ(2, a.x + h * a.nx, a.y + h * a.ny, z1); sp.setXYZ(3, a.x - h * a.nx, a.y - h * a.ny, z1);
  sp.needsUpdate = true;
  C.section.material.map.offset.set((kSec % sm.cols) / sm.cols, 1 - (Math.floor(kSec / sm.cols) + 1) / sm.rows);
  C.section.visible = S.section > 0.01; C.section.material.opacity = 0.96 * S.section;
  const tr = C.m.trough;
  for (let j = 0; j < C.nz; j++) {
    const z = Math.min(z0 + j, z1), D = C.field(tr.D, s, z), W = C.field(tr.W, s, z);
    C.lineD.geometry.attributes.position.setXYZ(j, ...C.surface(s, z, D));
    C.lineIn.geometry.attributes.position.setXYZ(j, ...C.surface(s, z, D - W));
    C.lineOut.geometry.attributes.position.setXYZ(j, ...C.surface(s, z, D + W));
  }
  for (const [l, v] of [[C.lineD, S.focal], [C.lineIn, S.slab], [C.lineOut, S.slab]]) {
    l.geometry.attributes.position.needsUpdate = true; l.visible = v * S.section > 0.02; l.material.opacity = v * S.section;
  }
  const rp = C.rays.geometry.attributes.position;
  for (let j = 0; j < C.nRays; j++) {
    const z = z0 + 1.25 + j * 2.5, D = C.field(tr.D, s, z), W = C.field(tr.W, s, z);
    rp.setXYZ(2 * j, ...C.surface(s, z, D - W)); rp.setXYZ(2 * j + 1, ...C.surface(s, z, D + W));
  }
  rp.needsUpdate = true; C.rays.visible = S.rays * S.section > 0.02; C.rays.material.opacity = 0.9 * S.rays;

  // sheets
  const u = C.focal.material.uniforms;
  u.opacity.value = S.focal; u.paint.value = paint * (S.focal > 0.5 ? 1 : 0); u.unroll.value = S.unroll;
  C.focal.visible = S.focal > 0.01;
  for (const m of [C.slabIn, C.slabOut]) { m.visible = S.slab > 0.01; m.material.opacity = 0.17 * S.slab; }

  // the three directions and their names
  C.triad.visible = S.triad > 0.02;
  C.triad.position.set(a.x, a.y, C.zc);
  C.arrows.s.setDirection(new THREE.Vector3(a.ny, -a.nx, 0)); C.arrows.d.setDirection(new THREE.Vector3(a.nx, a.ny, 0));
  C.arrows.z.setDirection(new THREE.Vector3(0, 0, 1));
  place(tags.s, world([a.x + 27 * a.ny, a.y - 27 * a.nx, C.zc]), S.triad);
  place(tags.d, world([a.x + 27 * a.nx, a.y + 27 * a.ny, C.zc]), S.triad);
  place(tags.z, world([a.x, a.y, C.zc + 27]), S.triad);
  const edge = new THREE.Vector3(0, 62, 0);
  place(tags.bite, C.bite.localToWorld(edge.clone()), S.bite * (1 - S.squash));
  place(tags.horiz, C.horiz.localToWorld(edge.clone().set(0, -62, 0)), S.horiz * (1 - S.squash));

  // camera
  if (follow) {
    const g = st.cam(C), kc = STILL ? 1 : 1 - Math.exp(-dt * 2.6);
    camera.position.lerp(new THREE.Vector3(...g.pos), kc);
    controls.target.lerp(new THREE.Vector3(...g.target), kc);
  }
  controls.update();
}

// ------------------------------------------------------------------------------------------------- wiring
function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.fov = innerWidth < innerHeight ? 50 : 32;  // portrait screens need a wider view
  // on wide screens the caption covers the left: draw the scene off-centre, to the right and a little up
  if (RECORD) camera.clearViewOffset();
  else if (innerWidth > 1000) camera.setViewOffset(innerWidth, innerHeight, -0.13 * innerWidth, 0.03 * innerHeight, innerWidth, innerHeight);
  else camera.setViewOffset(innerWidth, innerHeight, 0, 0.2 * innerHeight, innerWidth, innerHeight);  // caption below
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();
controls.addEventListener('start', () => { follow = false; });
$('prev').onclick = () => go(step - 1);
$('next').onclick = () => go(step + 1);
$('replay').onclick = () => go(step);
$('spos').oninput = (e) => { userS = parseFloat(e.target.value); };
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); go(step + 1); }
  if (e.key === 'ArrowLeft') go(step - 1);
});
STEPS.forEach((st, i) => {
  const li = document.createElement('li'), b = document.createElement('button');
  b.innerHTML = `${i + 1}<span>. ${st.name}</span>`;
  b.onclick = () => go(i);
  li.appendChild(b); $('rail').appendChild(li);
});

(async () => {
  const metas = await Promise.all(CASES.map(async (slug) => (await fetch(`./data/${slug}/meta.json`)).json()));
  CASES.forEach((slug, i) => {
    const b = document.createElement('button');
    b.dataset.slug = slug;
    b.innerHTML = `${metas[i].title}<small>${metas[i].blurb}</small>`;
    b.onclick = () => setCase(slug);
    $('cases').appendChild(b);
  });
  camera.position.set(...HOME.pos);
  controls.target.set(...HOME.target);
  await setCase(CASES.includes(Q.get('case')) ? Q.get('case') : CASES[0]);
  if (Q.has('tau')) tau = parseFloat(Q.get('tau'));
  if (STILL) { Object.assign(S, BASE, STEPS[step].at(tau, C)); const g = STEPS[step].cam(C); camera.position.set(...g.pos); controls.target.set(...g.target); }
  if (RECORD) {
    document.body.classList.add('record');
    window.tick = (dt) => { fakeT += dt; update(dt, fakeT); renderer.render(scene, camera); };
    window.goStep = (i) => go(i);
    window.setCase = setCase;
    window.setZoom = (z) => { camera.zoom = z; camera.updateProjectionMatrix(); };
    window.tick(0);
    document.title = 'ready';
    return;
  }
  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = STILL ? 0 : Math.min(0.1, (now - last) / 1000);
    last = now;
    update(dt, now / 1000);
    renderer.render(scene, camera);
    if (STILL) document.title = 'ready';
  });
})().catch((e) => { $('loading').textContent = `Could not load the scan: ${e.message}`; console.error(e); });
