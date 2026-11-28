/* MuJoCo WASM + Three.js viewport.
 *
 * Physics, the TorchScript locomotion policy and GLIM stay in the Python
 * process.  This module only receives a ~0.5 kB pose packet (qpos + mocap),
 * runs MuJoCo forward kinematics inside WebAssembly, and renders the resulting
 * geom poses with Three.js.  The same compiled MJB as the simulator is used,
 * so mesh geometry, transforms and the two virtual arms cannot drift.
 */
import * as THREE from 'three';
import loadMujoco from '@mujoco/mujoco';

const CATEGORY_STYLE = {
  food:       { color: '#19c46a', zh: '食品箱', code: 'FOOD' },
  tool:       { color: '#9aa7b6', zh: '工具箱', code: 'TOOL' },
  instrument: { color: '#337df4', zh: '仪器箱', code: 'INSTR' },
  medicine:   { color: '#e8474d', zh: '药品箱', code: 'MED' },
};

const DYNAMIC_BODY = /^(base_link|(FL|FR|RL|RR)_(hip|thigh|calf|foot)|block_\d+|arm_[LR]_(mount|upper|fore|wrist))$/;
const SKIP_STATIC_GEOM = new Set(['arena', 'extra_area_floor', 'ground']);
const MUJOCO = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };
const Z = new THREE.Vector3(0, 0, 1);

const $ = (s) => document.querySelector(s);
const labelTextures = new Map();
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const viewer = {
  ready: false,
  error: null,
  fps: 0,
  packets: 0,
  lastPacketAt: 0,
  setCamera: (mode) => setCamera(mode),
  orbit: (daz, del, ddist) => orbitBy(daz, del, ddist),
  resetCamera: () => setCamera('chase'),
};
window.RoboconViewer = viewer;

let renderer = null;
let scene = null;
let camera = null;
let mj = null;
let model = null;
let data = null;
let config = null;
let dynamic = [];
let modelBodyNames = [];
let modelGeomNames = [];
let modelJointNames = [];
let freeQuatAddresses = [];
let clockLast = 0;
let fpsAccum = 0;
let fpsFrames = 0;
let packets = [];
let latest = null;
let interpQpos = null;
let interpMocapPos = null;
let interpMocapQuat = null;
let followTarget = new THREE.Vector3(7.6, 0, 0.35);
let cameraReady = false;

const cam = {
  mode: 'chase',
  az: 145,
  el: 24,
  dist: 8,
  orbit: { az: 145, el: 25, dist: 6.2 },
  look: new THREE.Vector3(7.6, 0, 0.35),
};

// --------------------------------------------------------------- materials
function srgb(hex) { return new THREE.Color(hex); }

function makeSkyTexture() {
  const c = document.createElement('canvas');
  c.width = 1024; c.height = 512;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, c.height);
  g.addColorStop(0.00, '#0b1a2e');
  g.addColorStop(0.36, '#3d6f9e');
  g.addColorStop(0.49, '#a9c3d8');
  g.addColorStop(0.52, '#d9c69c');
  g.addColorStop(0.60, '#7a6747');
  g.addColorStop(1.00, '#2a241c');
  ctx.fillStyle = g; ctx.fillRect(0, 0, c.width, c.height);
  // Soft sun glow near the upper-right sky.
  const sun = ctx.createRadialGradient(c.width * 0.72, c.height * 0.28, 2, c.width * 0.72, c.height * 0.28, 90);
  sun.addColorStop(0, 'rgba(255,247,224,0.95)');
  sun.addColorStop(0.25, 'rgba(255,234,188,0.35)');
  sun.addColorStop(1, 'rgba(255,234,188,0)');
  ctx.fillStyle = sun; ctx.fillRect(0, 0, c.width, c.height);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.mapping = THREE.EquirectangularReflectionMapping;
  return tex;
}

function makeFloorTexture(base, edge, repeatX, repeatY) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = base; ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 2600; i++) {
    const a = Math.random() * 0.05;
    ctx.fillStyle = Math.random() > 0.5 ? `rgba(255,255,255,${a})` : `rgba(24,20,8,${a})`;
    const s = 1 + Math.random() * 2.2;
    ctx.fillRect(Math.random() * 512, Math.random() * 512, s, s);
  }
  ctx.strokeStyle = edge;
  ctx.globalAlpha = 0.5;
  ctx.lineWidth = 2;
  ctx.strokeRect(0, 0, 512, 512);
  ctx.globalAlpha = 1;
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeBoxTexture(category) {
  // Fallback only: the exact rule-book stickers are loaded from
  // /static/assets/labels/*.png during init.
  const st = CATEGORY_STYLE[category] || CATEGORY_STYLE.food;
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#f6f2e7'; ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = st.color; ctx.lineWidth = 3; ctx.strokeRect(12, 12, 232, 232);
  ctx.fillStyle = st.color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.font = 'bold 48px "Noto Sans CJK SC", sans-serif';
  ctx.fillText(st.zh, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function materialForGeom(g) {
  const matid = model.geom_matid[g];
  const rgba = matid >= 0
    ? model.mat_rgba.slice(matid * 4, matid * 4 + 4)
    : model.geom_rgba.slice(g * 4, g * 4 + 4);
  const name = modelGeomNames[g] || '';
  const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
  const isArm = name.startsWith('arm_');
  if (name.includes('_cup_')) {
    return new THREE.MeshStandardMaterial({ color: 0x101216, metalness: 0.15, roughness: 0.62 });
  }
  if (isArm) return new THREE.MeshStandardMaterial({ color, metalness: 0.82, roughness: 0.3 });
  if (matid >= 0) {
    const mname = modelMatName(matid);
    if (mname === 'metal') return new THREE.MeshStandardMaterial({ color: 0xd6dde3, metalness: 0.9, roughness: 0.28 });
    if (mname === 'black') return new THREE.MeshStandardMaterial({ color: 0x181a1e, metalness: 0.28, roughness: 0.5 });
    if (mname === 'white') return new THREE.MeshStandardMaterial({ color: 0xeeeeee, metalness: 0.1, roughness: 0.65 });
    if (mname === 'gray') return new THREE.MeshStandardMaterial({ color: 0xb9c2ca, metalness: 0.78, roughness: 0.34 });
  }
  return new THREE.MeshStandardMaterial({ color, metalness: 0.05, roughness: 0.88 });
}

function modelMatName(id) {
  const m = model.mat(id);
  const name = m.name || '';
  m.delete?.();
  return name;
}

// --------------------------------------------------------------- geometry
function meshGeometry(meshId) {
  if (!meshGeometry.cache) meshGeometry.cache = new Map();
  if (meshGeometry.cache.has(meshId)) return meshGeometry.cache.get(meshId);
  const va = model.mesh_vertadr[meshId];
  const vn = model.mesh_vertnum[meshId];
  const fa = model.mesh_faceadr[meshId];
  const fn = model.mesh_facenum[meshId];
  const verts = model.mesh_vert;
  const faces = model.mesh_face;
  const pos = new Float32Array(fn * 9);
  for (let i = 0; i < fn; i++) {
    for (let k = 0; k < 3; k++) {
      const v = faces[(fa + i) * 3 + k];
      const o = (va + v) * 3;
      pos[i * 9 + k * 3] = verts[o];
      pos[i * 9 + k * 3 + 1] = verts[o + 1];
      pos[i * 9 + k * 3 + 2] = verts[o + 2];
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.computeVertexNormals();
  meshGeometry.cache.set(meshId, geo);
  return geo;
}

function primitiveGeometry(model, g) {
  const type = model.geom_type[g];
  const sx = model.geom_size[g * 3];
  const sy = model.geom_size[g * 3 + 1];
  const sz = model.geom_size[g * 3 + 2];
  let geo;
  if (type === MUJOCO.MESH) return meshGeometry(model.geom_dataid[g]);
  if (type === MUJOCO.BOX) geo = new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz);
  else if (type === MUJOCO.SPHERE) geo = new THREE.SphereGeometry(sx, 22, 16);
  else if (type === MUJOCO.CYLINDER) {
    geo = new THREE.CylinderGeometry(sx, sx, 2 * sy, 28, 1);
    geo.rotateX(Math.PI / 2);
  } else if (type === MUJOCO.CAPSULE) {
    geo = new THREE.CapsuleGeometry(sx, 2 * sy, 8, 20);
    geo.rotateX(Math.PI / 2);
  } else if (type === MUJOCO.ELLIPSOID) {
    geo = new THREE.SphereGeometry(1, 22, 16);
    geo.scale(sx, sy, sz);
  } else {
    geo = new THREE.BoxGeometry(0.05, 0.05, 0.05);
  }
  if (geo.index) geo = geo.toNonIndexed();
  geo.computeVertexNormals();
  return geo;
}

function matrixFromGeom(g, out = new THREE.Matrix4()) {
  const p = data.geom_xpos;
  const m = data.geom_xmat;
  const o = g * 3, q = g * 9;
  // MuJoCo stores a row-major rotation; its columns are the world images of
  // the local axes, which is exactly Three.js' makeBasis() input.
  out.makeBasis(
    new THREE.Vector3(m[q], m[q + 3], m[q + 6]),
    new THREE.Vector3(m[q + 1], m[q + 4], m[q + 7]),
    new THREE.Vector3(m[q + 2], m[q + 5], m[q + 8]),
  );
  out.setPosition(p[o], p[o + 1], p[o + 2]);
  return out;
}

function geomColor(g) {
  const matid = model.geom_matid[g];
  const rgba = matid >= 0
    ? model.mat_rgba.slice(matid * 4, matid * 4 + 4)
    : model.geom_rgba.slice(g * 4, g * 4 + 4);
  return [rgba[0], rgba[1], rgba[2]];
}

// ------------------------------------------------------------------ scene
async function buildStaticGeometry() {
  const entries = [];
  let totalVerts = 0;
  const tmp = new THREE.Matrix4();
  const v = new THREE.Vector3();
  const n = new THREE.Vector3();
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_group[g] === 3) continue;             // collision-only geom
    if (model.geom_rgba[g * 4 + 3] <= 0.001) continue;   // invisible marker
    const name = modelGeomNames[g];
    if (SKIP_STATIC_GEOM.has(name)) continue;
    const bodyName = modelBodyNames[model.geom_bodyid[g]] || '';
    if (DYNAMIC_BODY.test(bodyName)) continue;
    let geo = primitiveGeometry(model, g);
    if (geo.index) geo = geo.toNonIndexed();
    if (!geo.attributes.normal) geo.computeVertexNormals();
    const count = geo.attributes.position.count;
    totalVerts += count;
    entries.push({ geo, g, color: geomColor(g), count });
    if (entries.length % 90 === 0) {
      setLoadingStage(`构建静态几何 ${entries.length} 个体 …`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  const pos = new Float32Array(totalVerts * 3);
  const nor = new Float32Array(totalVerts * 3);
  const col = new Float32Array(totalVerts * 3);
  let cursor = 0;
  for (const e of entries) {
    matrixFromGeom(e.g, tmp);
    const nm = new THREE.Matrix3().getNormalMatrix(tmp);
    const gp = e.geo.attributes.position.array;
    const gn = e.geo.attributes.normal.array;
    for (let i = 0; i < e.count; i++) {
      const o = cursor + i * 3;
      v.set(gp[i * 3], gp[i * 3 + 1], gp[i * 3 + 2]).applyMatrix4(tmp);
      n.set(gn[i * 3], gn[i * 3 + 1], gn[i * 3 + 2]).applyMatrix3(nm).normalize();
      pos[o] = v.x; pos[o + 1] = v.y; pos[o + 2] = v.z;
      nor[o] = n.x; nor[o + 1] = n.y; nor[o + 2] = n.z;
      col[o] = e.color[0]; col[o + 1] = e.color[1]; col[o + 2] = e.color[2];
    }
    cursor += e.count * 3;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.88, metalness: 0.04 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = true;
  mesh.castShadow = true;
  scene.add(mesh);
  setLoadingStage(`静态几何 ${entries.length} 个 · ${(totalVerts / 3).toFixed(0)} 三角形`);
}

function addFloors() {
  // Arena 14 x 6 m, annex 6 x 4 m, and a large dark surround.
  const arenaMat = new THREE.MeshStandardMaterial({
    map: makeFloorTexture('#bd9b2b', 'rgba(74,58,10,0.55)', 7, 3),
    roughness: 0.92, metalness: 0.02,
  });
  const annexMat = new THREE.MeshStandardMaterial({
    map: makeFloorTexture('#bd9b2b', 'rgba(74,58,10,0.55)', 3, 2),
    roughness: 0.92, metalness: 0.02,
  });
  const arena = new THREE.Mesh(new THREE.PlaneGeometry(14, 6), arenaMat);
  arena.position.set(0, 0, 0.0005);
  arena.receiveShadow = true;
  scene.add(arena);
  const annex = new THREE.Mesh(new THREE.PlaneGeometry(6, 4), annexMat);
  annex.position.set(11, 0, 0.0006);
  annex.receiveShadow = true;
  scene.add(annex);
  const groundMat = new THREE.MeshStandardMaterial({
    map: makeFloorTexture('#3a3126', 'rgba(255,255,255,0.05)', 18, 18),
    roughness: 0.98, metalness: 0.0,
  });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(90, 90), groundMat);
  ground.position.set(3.5, 0, -0.001);
  ground.receiveShadow = true;
  scene.add(ground);
}

function makeRuleBox(texture, category) {
  // Six separate faces instead of BoxGeometry UVs: this keeps the sticker
  // upright on every side and lets the exact PDF label image be used.
  const group = new THREE.Group();
  const geo = new THREE.PlaneGeometry(0.2, 0.2);
  const mat = new THREE.MeshStandardMaterial({ map: texture, roughness: 0.86, metalness: 0.02 });
  const faces = [
    [0, 0, 0.1], [0, 0, -0.1],
    [0, 0.1, 0], [0, -0.1, 0],
    [0.1, 0, 0], [-0.1, 0, 0],
  ];
  for (const [x, y, z] of faces) {
    const face = new THREE.Mesh(geo, mat);
    face.position.set(x, y, z);
    if (z > 0) {
      face.rotation.set(0, 0, 0);
    } else if (z < 0) {
      face.rotation.set(Math.PI, 0, 0);
    } else {
      face.up.set(0, 0, 1);
      face.lookAt(x * 2, y * 2, z * 2);
    }
    face.castShadow = true;
    face.receiveShadow = true;
    group.add(face);
  }
  const color = (CATEGORY_STYLE[category] || CATEGORY_STYLE.food).color;
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(0.2, 0.2, 0.2)),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.4 }),
  );
  group.add(edges);
  return group;
}

function buildDynamic() {
  const tmpQ = new THREE.Quaternion();
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_group[g] === 3) continue;
    const bodyName = modelBodyNames[model.geom_bodyid[g]] || '';
    if (!DYNAMIC_BODY.test(bodyName)) continue;
    const geomName = modelGeomNames[g];
    let geo, mat;
    let mesh;
    if (bodyName.startsWith('block_')) {
      const idx = Number(bodyName.split('_')[1]);
      const category = config.storage?.[idx]?.category || 'food';
      const texture = labelTextures.get(category) || makeBoxTexture(category);
      mesh = makeRuleBox(texture, category);
    } else {
      geo = primitiveGeometry(model, g);
      mat = materialForGeom(g);
      mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
    mesh.matrixAutoUpdate = false;
    mesh.frustumCulled = false;
    scene.add(mesh);
    dynamic.push({ geom: g, mesh });
  }
}

function updateDynamic() {
  const tmp = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  for (const item of dynamic) {
    matrixFromGeom(item.geom, tmp);
    item.mesh.matrix.copy(tmp);
    item.mesh.matrixWorldNeedsUpdate = true;
  }
}

function addBlobShadow() {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(128, 128, 8, 128, 128, 124);
  g.addColorStop(0, 'rgba(0,0,0,0.55)');
  g.addColorStop(0.45, 'rgba(0,0,0,0.26)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 256, 256);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.75 });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.15, 0.9), mat);
  mesh.position.z = 0.012;
  mesh.renderOrder = 2;
  scene.add(mesh);
  return mesh;
}

// ------------------------------------------------------------------ camera
function setCamera(mode, silent = false) {
  if (!['chase', 'wide', 'top', 'orbit'].includes(mode)) return;
  cam.mode = mode;
  document.querySelectorAll('.cam').forEach((b) => b.classList.toggle('active', b.dataset.cam === mode));
  if (mode === 'orbit') {
    cam.orbit.az = cam.az;
    cam.orbit.el = cam.el;
    cam.orbit.dist = cam.dist;
  }
  if (!silent) {
    try { fetch('/api/camera', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode }) }); } catch { /* optional */ }
  }
}

function orbitBy(daz, del, ddist) {
  cam.mode = 'orbit';
  cam.orbit.az = (cam.orbit.az + daz) % 360;
  cam.orbit.el = clamp(cam.orbit.el + del, 2, 88);
  cam.orbit.dist = clamp(cam.orbit.dist + ddist, 1.4, 20);
  document.querySelectorAll('.cam').forEach((b) => b.classList.toggle('active', b.dataset.cam === 'orbit'));
}

function updateCamera(dt) {
  if (!camera) return;
  const robot = window.__robotPose || { x: 7.6, y: 0, yaw: 0 };
  let az, el, dist;
  if (cam.mode === 'top') {
    cam.look.lerp(new THREE.Vector3(3.5, 0, 0), 1 - Math.exp(-5 * dt));
    az = 180; el = 88; dist = 16.5;
  } else if (cam.mode === 'wide') {
    cam.look.lerp(new THREE.Vector3(3.5, 0, 0.45), 1 - Math.exp(-5 * dt));
    az = 142; el = 26; dist = 10.2;
  } else if (cam.mode === 'orbit') {
    cam.look.lerp(new THREE.Vector3(robot.x, robot.y, 0.32), 1 - Math.exp(-7 * dt));
    az = cam.orbit.az; el = cam.orbit.el; dist = cam.orbit.dist;
  } else {
    const tx = robot.x + Math.cos(robot.yaw) * 1.05;
    const ty = robot.y + Math.sin(robot.yaw) * 1.05;
    cam.look.lerp(new THREE.Vector3(tx, ty, 0.32), 1 - Math.exp(-4.5 * dt));
    az = (robot.yaw * 180 / Math.PI) + 180;
    el = 20; dist = 4.4;
  }
  const k = 1 - Math.exp(-6.5 * dt);
  cam.az += ((az - cam.az + 540) % 360 - 180) * k;
  cam.el += (el - cam.el) * k;
  cam.dist += (dist - cam.dist) * k;
  const a = cam.az * Math.PI / 180;
  const e = cam.el * Math.PI / 180;
  const target = cam.look;
  camera.position.set(
    target.x + cam.dist * Math.cos(e) * Math.cos(a),
    target.y + cam.dist * Math.cos(e) * Math.sin(a),
    target.z + cam.dist * Math.sin(e),
  );
  camera.up.set(0, 0, 1);
  camera.lookAt(target);
}

// ------------------------------------------------------------------- pose
function parsePose(buffer) {
  const dv = new DataView(buffer);
  if (dv.byteLength < 20) return null;
  if (dv.getUint32(0, true) !== 0x52424f50) return null;
  const seq = dv.getUint32(4, true);
  const resetId = dv.getUint32(8, true);
  const time = dv.getFloat64(12, true);
  const nq = model.nq;
  const nm = model.nmocap;
  if (dv.byteLength < 20 + (nq + nm * 7) * 4) return null;
  const qpos = new Float32Array(nq);
  const mp = new Float32Array(nm * 3);
  const mq = new Float32Array(nm * 4);
  for (let i = 0; i < nq; i++) qpos[i] = dv.getFloat32(20 + i * 4, true);
  const mo = 20 + nq * 4;
  for (let i = 0; i < nm * 3; i++) mp[i] = dv.getFloat32(mo + i * 4, true);
  const qo = mo + nm * 12;
  for (let i = 0; i < nm * 4; i++) mq[i] = dv.getFloat32(qo + i * 4, true);
  return { seq, reset: resetId, time, qpos, mp, mq };
}

async function pollPose() {
  try {
    const r = await fetch('/api/pose', { cache: 'no-store' });
    if (!r.ok) throw new Error(`pose ${r.status}`);
    const p = parsePose(await r.arrayBuffer());
    if (p) {
      if (viewer._lastReset !== p.reset) {
        // A simulator reset is a state discontinuity; drop the previous
        // interpolation history so the viewer jumps immediately.
        viewer._lastReset = p.reset;
        packets.length = 0;
      }
      packets.push(p);
      if (packets.length > 90) packets.shift();
      latest = p;
      viewer.packets++;
      viewer.lastPacketAt = performance.now();
    }
  } catch (e) {
    if (!viewer.error) viewer.error = `位姿流中断: ${e.message}`;
  } finally {
    setTimeout(pollPose, 12);
  }
}

function slerp(a, b, t, out, oa = 0, ob = 0, ow = 0) {
  const ax = a[oa], ay = a[oa + 1], az = a[oa + 2], aw = a[oa + 3];
  let bx = b[ob], by = b[ob + 1], bz = b[ob + 2], bw = b[ob + 3];
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; dot = -dot; }
  if (dot > 0.9995) {
    out[ow] = ax + (bx - ax) * t; out[ow + 1] = ay + (by - ay) * t;
    out[ow + 2] = az + (bz - az) * t; out[ow + 3] = aw + (bw - aw) * t;
  } else {
    const theta = Math.acos(clamp(dot, -1, 1));
    const s = Math.sin(theta);
    const w1 = Math.sin((1 - t) * theta) / s;
    const w2 = Math.sin(t * theta) / s;
    out[ow] = ax * w1 + bx * w2; out[ow + 1] = ay * w1 + by * w2;
    out[ow + 2] = az * w1 + bz * w2; out[ow + 3] = aw * w1 + bw * w2;
  }
  const n = Math.hypot(out[ow], out[ow + 1], out[ow + 2], out[ow + 3]) || 1;
  out[ow] /= n; out[ow + 1] /= n; out[ow + 2] /= n; out[ow + 3] /= n;
}

function applyInterpolated() {
  if (!latest || !data) return;
  const target = latest.time - 0.055;
  let a = packets[0], b = packets[0];
  for (const p of packets) {
    if (p.time <= target) a = p;
    if (p.time >= target) { b = p; break; }
  }
  if (!a) a = latest;
  if (!b) b = latest;
  const span = b.time - a.time;
  const t = span > 1e-6 ? clamp((target - a.time) / span, 0, 1) : 0;
  if (!interpQpos || interpQpos.length !== model.nq) {
    interpQpos = new Float32Array(model.nq);
    interpMocapPos = new Float32Array(model.nmocap * 3);
    interpMocapQuat = new Float32Array(model.nmocap * 4);
  }
  for (let i = 0; i < model.nq; i++) interpQpos[i] = a.qpos[i] + (b.qpos[i] - a.qpos[i]) * t;
  for (const adr of freeQuatAddresses) slerp(a.qpos, b.qpos, t, interpQpos, adr, adr, adr);
  for (let i = 0; i < model.nmocap * 3; i++) interpMocapPos[i] = a.mp[i] + (b.mp[i] - a.mp[i]) * t;
  for (let i = 0; i < model.nmocap; i++) slerp(a.mq, b.mq, t, interpMocapQuat, i * 4, i * 4, i * 4);
  data.qpos.set(interpQpos);
  data.mocap_pos.set(interpMocapPos);
  data.mocap_quat.set(interpMocapQuat);
  mj.mj_kinematics(model, data);
  updateDynamic();
  // Robot pose for camera/HUD.
  let rootAdr = 0;
  for (let j = 0; j < model.njnt; j++) {
    if (modelJointNames[j] === 'root') { rootAdr = model.jnt_qposadr[j]; break; }
  }
  const qw = interpQpos[rootAdr + 3], qx = interpQpos[rootAdr + 4];
  const qy = interpQpos[rootAdr + 5], qz = interpQpos[rootAdr + 6];
  const yaw = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
  window.__robotPose = { x: interpQpos[rootAdr], y: interpQpos[rootAdr + 1], z: interpQpos[rootAdr + 2], yaw };
  viewer.robot = window.__robotPose;
  if (blobShadow) {
    blobShadow.position.set(window.__robotPose.x, window.__robotPose.y, 0.012);
  }
}

let blobShadow = null;

// ------------------------------------------------------------------- init
function setLoadingStage(text) {
  const el = $('#viewerStage');
  if (el) el.textContent = text;
}

function fail(message) {
  viewer.error = message;
  const el = $('#viewerLoading');
  if (el) {
    el.classList.add('error');
    const st = $('#viewerStage');
    if (st) st.textContent = message;
  }
  console.error('[viewer]', message);
}

async function init() {
  try {
    config = await (await fetch('/api/config', { cache: 'no-store' })).json();
    setLoadingStage('加载 MuJoCo WASM 运行时 …');
    mj = await loadMujoco({ locateFile: (f) => `/static/vendor/mujoco/${f}` });
    setLoadingStage('下载编译后的 MuJoCo 场景 …');
    const sceneResp = await fetch(`/scene.mjb?v=${config.scene_version || 0}`, { cache: 'force-cache' });
    if (!sceneResp.ok) throw new Error(`scene.mjb ${sceneResp.status}`);
    const mjb = new Uint8Array(await sceneResp.arrayBuffer());
    const vfs = new mj.MjVFS();
    vfs.addBuffer('scene.mjb', mjb);
    model = mj.MjModel.from_binary_path('scene.mjb', vfs);
    data = new mj.MjData(model);
    data.qpos.set(model.qpos0);
    mj.mj_kinematics(model, data);
    modelBodyNames = [];
    for (let i = 0; i < model.nbody; i++) {
      const b = model.body(i);
      modelBodyNames[i] = b.name || '';
      b.delete?.();
    }
    modelGeomNames = [];
    for (let g = 0; g < model.ngeom; g++) {
      const gg = model.geom(g);
      modelGeomNames[g] = gg.name || '';
      gg.delete?.();
    }
    freeQuatAddresses = [];
    modelJointNames = [];
    for (let j = 0; j < model.njnt; j++) {
      const jj = model.jnt(j);
      modelJointNames[j] = jj.name || '';
      jj.delete?.();
      if (modelJointNames[j] === 'root' || modelJointNames[j].startsWith('block_')) {
        freeQuatAddresses.push(model.jnt_qposadr[j] + 3);
      }
    }
    setupRenderer();
    setupSceneEnvironment();
    addFloors();
    await buildStaticGeometry();
    setLoadingStage('加载规则书物资标签 …');
    for (const category of Object.keys(CATEGORY_STYLE)) {
      try {
        const tex = await new THREE.TextureLoader().loadAsync(`/static/assets/labels/${category}.png`);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = 8;
        labelTextures.set(category, tex);
      } catch (e) {
        console.warn('[viewer] label texture missing', category, e);
      }
    }
    buildDynamic();
    blobShadow = addBlobShadow();
    // Initial camera and first pose.
    cameraReady = false;
    viewer.ready = true;
    const loading = $('#viewerLoading');
    if (loading) loading.classList.add('hidden');
    const badge = $('#viewerBadge');
    if (badge) badge.textContent = `${model.nq} qpos · ${model.ngeom} geoms · ${model.nmesh} meshes`;
    pollPose();
    requestAnimationFrame(frame);
  } catch (e) {
    fail(`${e?.name || 'Error'}: ${e?.message || e}`);
  }
}

function setupRenderer() {
  const host = $('#viewport');
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', alpha: false });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setSize(host.clientWidth || 1280, host.clientHeight || 720, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.92;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  host.appendChild(renderer.domElement);
  camera = new THREE.PerspectiveCamera(47, (host.clientWidth || 16) / (host.clientHeight || 9), 0.04, 220);
  camera.up.set(0, 0, 1);
  camera.position.set(9, -7, 4);
  camera.lookAt(7.6, 0, 0.35);
}

function setupSceneEnvironment() {
  scene = new THREE.Scene();
  const sky = makeSkyTexture();
  scene.background = sky;
  scene.environment = sky;
  scene.fog = new THREE.Fog(0x8fa5b8, 28, 95);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envRT = pmrem.fromEquirectangular(sky);
  scene.environment = envRT.texture;

  const hemi = new THREE.HemisphereLight(0xc7dcf5, 0x4b3f2a, 0.38);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfff0d8, 2.25);
  sun.position.set(10, -14, 19);
  sun.castShadow = true;
  sun.shadow.mapSize.set(3072, 3072);
  sun.shadow.camera.left = -18;
  sun.shadow.camera.right = 18;
  sun.shadow.camera.top = 14;
  sun.shadow.camera.bottom = -14;
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 60;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  sun.target.position.set(5, 0, 0);
  scene.add(sun, sun.target);
  const fill = new THREE.DirectionalLight(0x9fc2ff, 0.42);
  fill.position.set(-12, 9, 8);
  scene.add(fill);
}

function frame(now) {
  requestAnimationFrame(frame);
  if (!renderer) return;
  const dt = clockLast ? clamp((now - clockLast) / 1000, 0.001, 0.1) : 0.016;
  clockLast = now;
  fpsAccum += dt; fpsFrames++;
  if (fpsAccum >= 0.5) {
    viewer.fps = fpsFrames / fpsAccum;
    fpsAccum = 0; fpsFrames = 0;
  }
  applyInterpolated();
  const host = $('#viewport');
  if (host && (renderer.domElement.width !== Math.round(host.clientWidth * renderer.getPixelRatio()) ||
      renderer.domElement.height !== Math.round(host.clientHeight * renderer.getPixelRatio()))) {
    renderer.setSize(host.clientWidth, host.clientHeight, false);
    camera.aspect = host.clientWidth / Math.max(1, host.clientHeight);
    camera.updateProjectionMatrix();
  }
  updateCamera(dt);
  renderer.render(scene, camera);
}

// ------------------------------------------------------------------- input
function bindInput() {
  const host = $('#viewport');
  if (!host) return;
  let drag = null;
  host.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button')) return;
    drag = { x: e.clientX, y: e.clientY, moved: 0 };
    host.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  host.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    if (drag.moved > 2) orbitBy(-dx * 0.3, dy * 0.25, 0);
  });
  const up = () => { drag = null; };
  host.addEventListener('pointerup', up);
  host.addEventListener('pointercancel', up);
  host.addEventListener('wheel', (e) => {
    if (e.target.closest('button')) return;
    e.preventDefault();
    orbitBy(0, 0, e.deltaY * 0.006);
  }, { passive: false });
}

window.addEventListener('resize', () => {
  if (!renderer) return;
  const host = $('#viewport');
  if (!host) return;
  renderer.setSize(host.clientWidth, host.clientHeight, false);
  camera.aspect = host.clientWidth / Math.max(1, host.clientHeight);
  camera.updateProjectionMatrix();
});

bindInput();
init();
