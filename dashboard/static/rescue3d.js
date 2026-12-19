/*
 * 3D rescue scene for the live simulation view (three.js).
 *
 * The setting (a two-storey college block that collapses, campus, safe zone, rescuer) is rebuilt in the browser
 * from the team's Blender scene (WiFi_Rescue_Sim, build_scene.py). Everything that MOVES or CHANGES comes from the
 * real backend, through the dashboard's /api/stream snapshot:
 *   sim/truth    -> trapped people (positions, motion), the pet (cat, drawn with the team's fox model), the fan
 *   ld2410c      -> purple distance arc        ld2450 -> yellow target markers
 *   detect/result-> green "SYSTEM" markers, ring and label (the models' decision), never the ground truth
 *   CSI rate     -> blue WiFi waves and packets between router and ESP32 (both carried by the rescuer: display only)
 * The engine's 5 x 4 m room is drawn over the rubble pile at a uniform SCALE (2.6x). The WiFi data is real ESP32
 * recordings from ordinary rooms, not through rubble; the page says so.
 *
 * Interface used by app.js (same idea as room.js):
 *   new Rescue3D(hostDiv, cfg); view.update(snapshot); view.setLayer(name, on); view.layers
 *   view.setView('site'|'top'|'low'|'outside'|'follow'); view.toggleXray(); view.toggleWaves(); view.replayIntro()
 *   view.toggleDrone() (F); view.switchControl() (C); view.setMoveKeys({up,down,left,right,run}) (arrow keys); view.ctrl
 *   The rescuer and the drone are scenery the user drives; neither is a sensor (see buildDrone).
 * Blender coordinates (Z up, metres) are used inside a group rotated -90 deg about X; Blender Euler XYZ = three 'ZYX'.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

const SCALE = 2.6;                      // display metres per room metre
const LAYERS = ['truth', 'system', 'tracks', 'ld2410c', 'csi', 'labels'];

function mulberry32(a) {
  return () => {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const col = h => new THREE.Color(h);
const setRot = (o, r) => o.rotation.set(r[0], r[1], r[2], 'ZYX');

// merge axis-aligned boxes [[sx,sy,sz],[cx,cy,cz]] into one geometry (no extra addon needed)
function boxesGeometry(parts) {
  const pos = [], nor = [];
  for (const [s, c] of parts) {
    const g = new THREE.BoxGeometry(s[0], s[1], s[2]).toNonIndexed();
    g.translate(c[0], c[1], c[2]);
    pos.push(...g.attributes.position.array); nor.push(...g.attributes.normal.array);
    g.dispose();
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  return g;
}

export class Rescue3D {
  constructor(host, cfg) {
    this.host = host; this.cfg = cfg; this.layers = LAYERS;
    this.W = cfg.room.width_m; this.D = cfg.room.depth_m;
    const L = cfg.room.layout_m || {};
    this.L = { router: L.router || [0.3, this.D / 2], esp32: L.esp32 || [this.W - 0.3, this.D / 2],
      radar: L.ld2410c || [this.W / 2, 0], fan: L.fan || [this.W - 0.5, this.D - 0.5] };
    this.show = Object.fromEntries(LAYERS.map(k => [k, true]));
    this.xray = true; this.waves = true; this.snap = null; this.lastT = performance.now();
    this.t = 0; this.intro = null; this.camAnim = null; this.viewName = 'site';
    this.ctrl = 'rescuer'; this.moveKeys = {}; this.run = false;   // who the arrow keys move: 'rescuer' | 'drone'

    // ---------------------------------------------------------------- renderer, scene, camera
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true });
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    host.appendChild(r.domElement);
    this.labelLayer = document.createElement('div'); this.labelLayer.className = 'labels3d'; host.appendChild(this.labelLayer);

    const sc = this.scene = new THREE.Scene();
    sc.background = col('#070b12'); sc.fog = new THREE.Fog('#070b12', 60, 140);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 400);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true; this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 4; this.controls.maxDistance = 120;
    this.controls.addEventListener('start', () => { this.camAnim = null; if (this.viewName === 'follow') this.viewName = 'free'; });

    sc.add(new THREE.HemisphereLight('#9fb6d6', '#0b0f16', 0.9));
    const sun = new THREE.DirectionalLight('#fff6ea', 2.2);
    sun.position.set(-18, 30, 14); sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -26, right: 26, top: 26, bottom: -26, near: 1, far: 90 });
    sun.shadow.bias = -0.0004; sc.add(sun);
    const fill = new THREE.PointLight('#cfe0ff', 60, 40, 1.6); fill.position.set(0, 12, 2); sc.add(fill);

    this.world = new THREE.Group(); this.world.rotation.x = -Math.PI / 2; sc.add(this.world);
    this.overlay = new THREE.Group(); this.world.add(this.overlay);   // markers drawn on top (no depth test)

    this.M = {
      ground: new THREE.MeshStandardMaterial({ color: '#0d1117', roughness: 0.95 }),
      plinth: new THREE.MeshStandardMaterial({ color: '#1e242e', roughness: 0.8 }),
      road: new THREE.MeshStandardMaterial({ color: '#171c24', roughness: 0.9 }),
      line: new THREE.MeshStandardMaterial({ color: '#5c6878', roughness: 0.6 }),
      bld: new THREE.MeshStandardMaterial({ color: '#dce2ea', roughness: 0.8 }),
      win: new THREE.MeshStandardMaterial({ color: '#2e5c8f', roughness: 0.2, emissive: '#2e5c8f', emissiveIntensity: 0.6 }),
      trunk: new THREE.MeshStandardMaterial({ color: '#3b4350', roughness: 0.9 }),
      leaf: new THREE.MeshStandardMaterial({ color: '#3f6f80', roughness: 0.9 }),
      white: new THREE.MeshStandardMaterial({ color: '#f7f9fc', roughness: 0.3 }),
      dark: new THREE.MeshStandardMaterial({ color: '#1c2129', roughness: 0.5 }),
      blue: new THREE.MeshStandardMaterial({ color: '#378add', roughness: 0.35, emissive: '#378add', emissiveIntensity: 0.6 }),
      led: new THREE.MeshStandardMaterial({ color: '#5ab0ff', emissive: '#5ab0ff', emissiveIntensity: 3 }),
      helmet: new THREE.MeshStandardMaterial({ color: '#2f7fd6', roughness: 0.3 }),
      pad: new THREE.MeshStandardMaterial({ color: '#1b3d66', roughness: 0.7 }),
      cross: new THREE.MeshStandardMaterial({ color: '#f4f7fb', emissive: '#f4f7fb', emissiveIntensity: 0.25 }),
      stretcher: new THREE.MeshStandardMaterial({ color: '#2b5e9a', roughness: 0.5 }),
      person: new THREE.MeshStandardMaterial({ color: '#f2f5f9', roughness: 0.32 }),
      trapped: new THREE.MeshStandardMaterial({ color: '#f7f9fc', roughness: 0.35, emissive: '#ffffff', emissiveIntensity: 0.25 }),
      joint: new THREE.MeshStandardMaterial({ color: '#aeb8c6', roughness: 0.4 }),
      purple: new THREE.MeshStandardMaterial({ color: '#8b7cf6', emissive: '#8b7cf6', emissiveIntensity: 0.8 }),
      yellow: new THREE.MeshStandardMaterial({ color: '#f5c542', emissive: '#f5c542', emissiveIntensity: 0.8 }),
    };

    this.buildSite();
    this.buildRubble();
    this.buildDevices();
    this.buildFan();
    this.buildPeople();
    this.buildOverlays();
    this.buildDrone();
    this.loadPet();

    // a click (not a drag) on the pile sends the one you control (rescuer or flying drone) there
    let down = null;
    r.domElement.addEventListener('pointerdown', e => { down = e.button === 0 ? [e.clientX, e.clientY] : null; });
    r.domElement.addEventListener('pointerup', e => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || this.intro) { down = null; return; }
      down = null;
      const rect = r.domElement.getBoundingClientRect(), rc = new THREE.Raycaster(), hit = new THREE.Vector3();
      rc.setFromCamera(new THREE.Vector2((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1), this.camera);
      if (rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -1), hit)) this.sendTo(clamp(hit.x, -16, 16), clamp(-hit.z, -12, 12));
    });

    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(host); this.resize();
    this.setCamera('outside', 0);
    this.replayIntro();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  // ------------------------------------------------------------------ helpers
  mesh(geo, mat, parent = this.world, pos = [0, 0, 0], shadow = true) {
    const m = new THREE.Mesh(geo, mat); m.position.set(...pos);
    m.castShadow = shadow; m.receiveShadow = true; parent.add(m); return m;
  }
  box(size, pos, mat, parent = this.world, bottom = false) {
    const m = this.mesh(new THREE.BoxGeometry(...size), mat, parent, pos);
    if (bottom) m.geometry.translate(0, 0, size[2] / 2);
    return m;
  }
  cyl(r, h, pos, mat, parent = this.world, seg = 20) {   // cylinder along Z (Blender up)
    const g = new THREE.CylinderGeometry(r, r, h, seg); g.rotateX(Math.PI / 2);
    return this.mesh(g, mat, parent, pos);
  }
  sphere(r, pos, mat, parent = this.world, scale = [1, 1, 1], seg = 20) {
    const m = this.mesh(new THREE.SphereGeometry(r, seg, Math.max(8, seg / 2)), mat, parent, pos);
    m.scale.set(...scale); return m;
  }
  capsule(r, len, mat, parent, pos = [0, 0, 0], scale = [1, 1, 1]) {   // hangs down from its origin
    const g = new THREE.CapsuleGeometry(r, Math.max(0.001, len - 2 * r), 6, 14);
    g.rotateX(Math.PI / 2); g.translate(0, 0, -len / 2); g.scale(scale[0], scale[1], 1);
    return this.mesh(g, mat, parent, pos);
  }
  group(parent, pos = [0, 0, 0]) { const g = new THREE.Group(); g.position.set(...pos); parent.add(g); return g; }
  room2pile(x, y) { return [(x - this.W / 2) * SCALE, (y - this.D / 2) * SCALE]; }
  toThree(x, y, z) { return new THREE.Vector3(x, z, -y); }

  // ------------------------------------------------------------------ campus (decor)
  buildSite() {
    const M = this.M;
    this.box([140, 140, 0.2], [0, 0, -0.1], M.ground).castShadow = false;
    this.box([15.6, 9.6, 0.04], [0, 0, 0], M.plinth);
    this.box([60, 4, 0.02], [0, -13.5, 0], M.road);
    for (let i = 0; i < 12; i++) this.box([1.6, 0.12, 0.022], [-27 + i * 5, -13.5, 0.002], M.line);
    for (const [x, y, w, d, h] of [[-24, 4, 10, 8, 6.4], [24, 3, 9, 9, 9.6], [0, 22, 16, 7, 6.4]]) {
      this.box([w, d, h], [x, y, 0], M.bld, this.world, true);
      for (let f = 0; f < Math.floor(h / 3.2); f++)
        for (let k = 0; k < Math.floor(w / 2.4); k++)
          this.box([1.2, 0.06, 1.2], [x - w / 2 + 1.4 + k * 2.4, y - d / 2 - 0.02, f * 3.2 + 1.2], M.win);
    }
    for (const [x, y, s] of [[-16, -7, 1.2], [-17, 10, 1.4], [16, -8, 1.1], [16.5, 11, 1.3], [-8, 15, 1.0], [8, 15.5, 1.2],
      [-30, -4, 1.3], [31, -3, 1.2], [-11, -17, 1.1], [11, -17, 1.3]]) {
      this.cyl(0.14 * s, 1.4 * s, [x, y, 0.7 * s], M.trunk, this.world, 10);
      this.sphere(1.0 * s, [x, y, 2.2 * s], M.leaf, this.world, [1, 1, 1.15], 14);
    }
    const S = [13.5, -8.6];   // safe zone, stretchers, ambulance
    this.box([5, 3.4, 0.03], [S[0], S[1], 0], M.pad);
    this.box([1.6, 0.45, 0.035], [S[0] - 1.4, S[1], 0], M.cross);
    this.box([0.45, 1.6, 0.035], [S[0] - 1.4, S[1], 0], M.cross);
    for (let i = 0; i < 3; i++) {
      const sx = S[0] - 0.2 + i * 0.95;
      this.box([0.6, 1.9, 0.08], [sx, S[1] - 0.2, 0.42], M.stretcher);
      for (const dx of [-0.25, 0.25]) for (const dy of [-0.85, 0.85]) this.box([0.04, 0.04, 0.4], [sx + dx, S[1] - 0.2 + dy, 0.2], M.dark);
    }
    this.box([2.2, 4.6, 2.2], [S[0] + 1, S[1] + 3.7, 0.35], M.white, this.world, true);
    this.box([2.24, 4.64, 0.25], [S[0] + 1, S[1] + 3.7, 1.35], M.blue);
    this.ambLight = this.box([0.9, 0.3, 0.14], [S[0] + 1, S[1] + 1.6, 2.62], M.led.clone());
    for (const dx of [-1.1, 1.1]) for (const dy of [-1.5, 1.5]) {
      const w = this.cyl(0.36, 0.25, [S[0] + 1 + dx, S[1] + 3.7 + dy, 0.36], M.dark, this.world, 16);
      w.rotation.y = Math.PI / 2;
    }
  }

  // ------------------------------------------------------------------ the college block (port of build_scene.py)
  buildRubble() {
    const rnd = mulberry32(11), U = (a, b) => a + (b - a) * rnd();
    const FH = 3.2, X0 = -7, X1 = 7, Y0 = -4, Y1 = 4, CT = 0.4, WT = 0.22, ST = 0.26;
    const SH = { col: '#a9b5c4', slab: '#c2cbd7', wall: '#dce2ea', part: '#ced6e0', desk: '#8fa2b8', debris: '#aeb9c7' };
    const P = this.pieces = [];
    const piece = (parts, kind, iloc, irot = [0, 0, 0], geo = null) => {
      const c = col(SH[kind]); const j = U(-0.03, 0.03); c.r += j; c.g += j; c.b += j;
      const mat = new THREE.MeshStandardMaterial({ color: c, roughness: 0.85, transparent: true, opacity: 1 });
      const m = this.mesh(geo || boxesGeometry(parts), mat);
      const p = { m, kind, i: { loc: [...iloc], rot: [...irot], scl: [1, 1, 1] }, c: { loc: [...iloc], rot: [...irot], scl: [1, 1, 1] }, delay: 0 };
      P.push(p); return p;
    };
    const bx = (s, bottom = false) => [[s, [0, 0, bottom ? s[2] / 2 : 0]]];
    const panel = (w, t, h, door = false) => {
      const [hw, z0, z1] = door ? [1.0, -h / 2, -h / 2 + 2.1] : [w * 0.55, -h / 2 + 0.95, -h / 2 + 2.35];
      const side = (w - hw) / 2, parts = [];
      if (z0 > -h / 2 + 1e-3) parts.push([[w, t, z0 + h / 2], [0, 0, (-h / 2 + z0) / 2]]);
      parts.push([[w, t, h / 2 - z1], [0, 0, (z1 + h / 2) / 2]]);
      parts.push([[side, t, z1 - z0], [-w / 2 + side / 2, 0, (z0 + z1) / 2]]);
      parts.push([[side, t, z1 - z0], [w / 2 - side / 2, 0, (z0 + z1) / 2]]);
      if (!door) parts.push([[0.06, t * 0.5, z1 - z0], [0, 0, (z0 + z1) / 2]]);
      return parts;
    };
    for (const x of [-7, -3.5, 0, 3.5, 7]) for (const y of [-4, 0, 4]) {
      const lo = piece(bx([CT, CT, FH], true), 'col', [x, y, 0]);
      lo.c.rot = [U(-0.22, 0.22), U(-0.22, 0.22), U(-0.3, 0.3)]; lo.c.scl = [1, 1, U(0.22, 0.5)]; lo.delay = U(0.3, 0.7);
      const hi = piece(bx([CT, CT, FH], true), 'col', [x, y, FH]);
      hi.c.loc = [x + U(-1.2, 1.2), y + U(-1, 1), U(0.9, 1.6)];
      hi.c.rot = [Math.PI / 2 + U(-0.25, 0.25), U(-0.2, 0.2), U(0, 6.28)]; hi.delay = U(0, 0.3);
    }
    for (const [lvl, z] of [[1, FH], [2, 2 * FH]]) for (let i = 0; i < 4; i++) for (let j = 0; j < 2; j++) {
      const cx = X0 + 1.75 + i * 3.5, cy = Y0 + 2 + j * 4;
      const p = piece(bx([3.5, 4, ST]), 'slab', [cx, cy, z + ST / 2 - 0.13]);
      if (lvl === 1) { p.c.loc = [cx + U(-0.35, 0.35), cy + U(-0.35, 0.35), U(0.55, 1.0)]; p.c.rot = [U(-0.22, 0.22), U(-0.22, 0.22), U(-0.12, 0.12)]; p.delay = U(0.25, 0.5); }
      else { p.c.loc = [cx + U(-0.7, 0.7), cy + U(-0.7, 0.7), U(1.35, 2.0)]; p.c.rot = [U(-0.32, 0.32), U(-0.32, 0.32), U(-0.25, 0.25)]; p.delay = U(0, 0.2); }
    }
    const sides = [];
    for (let i = 0; i < 4; i++) { const cx = X0 + 1.75 + i * 3.5; sides.push(['front', cx, Y0, 0, -1, 3.5 - CT, 0], ['back', cx, Y1, 0, 1, 3.5 - CT, 0]); }
    for (let j = 0; j < 2; j++) { const cy = Y0 + 2 + j * 4; sides.push(['left', X0, cy, -1, 0, 4 - CT, Math.PI / 2], ['right', X1, cy, 1, 0, 4 - CT, Math.PI / 2]); }
    for (const [side, bxx, byy, nx, ny, w, rz] of sides) for (let f = 0; f < 2; f++) {
      const door = side === 'front' && f === 0 && Math.abs(bxx + 1.75) < 0.1, h = FH - ST;
      const p = piece(panel(w, WT, h, door), 'wall', [bxx, byy, f * FH + h / 2], [0, 0, rz]);
      if (rnd() < 0.62) {
        const dist = h / 2 + 0.15 + f * U(1.0, 1.8);
        p.c.rot = ny !== 0 ? [(ny < 0 ? 1 : -1) * Math.PI / 2 + U(-0.18, 0.18), U(-0.12, 0.12), U(-0.15, 0.15)]
          : [(nx > 0 ? 1 : -1) * Math.PI / 2 + U(-0.18, 0.18), U(-0.12, 0.12), Math.PI / 2 + U(-0.15, 0.15)];
        p.c.loc = [bxx + nx * dist + U(-0.4, 0.4) * Math.abs(ny), byy + ny * dist + U(-0.4, 0.4) * Math.abs(nx), WT / 2 + 0.03 + f * U(0.15, 0.35)];
      } else {
        const dist = U(0.7, 1.7), lean = U(0.7, 1.15) * (rnd() < 0.5 ? 1 : -1);
        p.c.rot = ny !== 0 ? [lean * -ny, U(-0.15, 0.15), U(-0.2, 0.2)] : [lean * nx, U(-0.15, 0.15), Math.PI / 2 + U(-0.2, 0.2)];
        p.c.loc = [bxx - nx * dist, byy - ny * dist, U(1.1, 1.8)];
      }
      p.delay = f === 1 ? U(0.1, 0.6) : U(0.4, 0.9);
    }
    for (let j = 0; j < 2; j++) for (let f = 0; f < 2; f++) {
      const cy = Y0 + 2 + j * 4, h = FH - ST;
      const p = piece(panel(4 - CT, 0.15, h, true), 'part', [0, cy, f * FH + h / 2], [0, 0, Math.PI / 2]);
      p.c.loc = [U(-1, 1), cy + U(-0.6, 0.6), U(0.9, 1.7)]; p.c.rot = [U(-1.1, 1.1), U(-0.3, 0.3), Math.PI / 2 + U(-0.4, 0.4)]; p.delay = U(0.2, 0.7);
    }
    for (let f = 0; f < 2; f++) for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) {
      const x = [-5.6, -4.0, -2.4, 2.2, 3.8, 5.4][(c + r * 2) % 6], y = -1.6 + r * 3;
      const p = piece(bx([1.1, 0.55, 0.75], true), 'desk', [x, y, f * FH + 0.01]);
      p.c.loc = [x + U(-0.8, 0.8), y + U(-0.8, 0.8), U(0.4, 1.6)]; p.c.rot = [U(-1.5, 1.5), U(-1.5, 1.5), U(-3, 3)]; p.delay = U(0.1, 0.6);
    }
    // finished pile -> surface heights for debris chunks and device stands
    this.applyPose(1);
    const debris = [];
    for (let i = 0; i < 46; i++) {
      const x = U(-8, 8), y = U(-5.2, 5.2), s = [U(0.15, 0.45), U(0.15, 0.4), U(0.1, 0.3)];
      const g = new THREE.IcosahedronGeometry(1, 1); g.scale(s[0] * U(0.8, 1.2), s[1] * U(0.8, 1.2), s[2] * U(0.8, 1.2));
      const p = piece(null, 'debris', [x * 0.6, y * 0.6, 3], [0, 0, 0], g);
      p.i.scl = [0.001, 0.001, 0.001]; p.c.rot = [U(0, 6.3), U(0, 6.3), U(0, 6.3)]; p.delay = U(0.5, 1.2);
      debris.push([p, x, y, s[2]]);
    }
    for (const [p, x, y, sz] of debris) p.c.loc = [x, y, this.surfaceZ(x, y) + sz * 0.6];
    for (const p of P) {   // quaternions for smooth interpolation
      for (const k of ['i', 'c']) { const e = new THREE.Euler(...p[k].rot, 'ZYX'); p[k].q = new THREE.Quaternion().setFromEuler(e); }
    }
    this.applyPose(1);
  }
  surfaceZ(x, y) {
    this.world.updateMatrixWorld(true);
    const rc = new THREE.Raycaster(this.toThree(x, y, 40), new THREE.Vector3(0, -1, 0), 0, 80);
    const hit = rc.intersectObjects(this.pieces.filter(p => p.kind !== 'debris' || p.i.q).map(p => p.m), false)[0];
    return hit ? Math.max(0, hit.point.y) : 0;
  }
  applyPose(t) {   // t: collapse progress in seconds since start (>= 3 -> fully collapsed); 1 = collapsed instantly
    const qa = new THREE.Quaternion();
    for (const p of this.pieces) {
      const u = t >= 1 && !this.intro ? 1 : clamp((t * 1.2 - p.delay) / 1.2, 0, 1);
      let e = u * u;                                                    // falls: accelerates
      if (u > 0.82) e += 0.05 * Math.sin(Math.PI * (u - 0.82) / 0.18);  // small bounce on landing
      for (let k = 0; k < 3; k++) {
        p.m.position.setComponent(k, p.i.loc[k] + (p.c.loc[k] - p.i.loc[k]) * e);
        p.m.scale.setComponent(k, p.i.scl[k] + (p.c.scl[k] - p.i.scl[k]) * Math.min(1, e));
      }
      if (p.i.q) { qa.copy(p.i.q).slerp(p.c.q, Math.min(1, e)); p.m.quaternion.copy(qa); }
      else setRot(p.m, u >= 1 ? p.c.rot : p.i.rot);
    }
  }
  setXray(on) {
    this.xray = on;
    for (const p of this.pieces) {
      const m = p.m.material;
      m.opacity = on ? 0.2 : 1; m.depthWrite = !on; m.needsUpdate = true;
      p.m.castShadow = !on;
    }
  }

  // ------------------------------------------------------------------ sensors, rescuer, fan
  stand(x, y, height, mat) {   // tripod on the rubble surface; returns the top position (Blender coords)
    const z0 = this.surfaceZ(x, y), g = this.group(this.world, [x, y, z0]);
    for (let k = 0; k < 3; k++) {
      const a = k * 2.094, leg = this.cyl(0.02, height * 1.04, [Math.cos(a) * 0.22, Math.sin(a) * 0.22, height / 2], this.M.dark, g, 6);
      leg.rotation.set(-Math.sin(a) * 0.2, Math.cos(a) * 0.2, 0);
    }
    this.cyl(0.03, height, [0, 0, height / 2], this.M.dark, g, 8);
    return [x, y, z0 + height];
  }
  buildDevices() {
    const M = this.M, [dx, dy] = this.room2pile(...this.L.radar);
    // both radars on one tripod at the front edge (as in the engine: centre of the near wall)
    const z0 = this.surfaceZ(dx, dy - 0.6);
    this.radarPos = [dx, dy, z0 + 1.2];
    this.stand(dx, dy - 0.6, 1.2);
    const rp = this.radarPos;
    this.box([0.22, 0.05, 0.16], [rp[0] - 0.16, rp[1] - 0.58, rp[2]], M.purple);
    this.box([0.22, 0.05, 0.16], [rp[0] + 0.16, rp[1] - 0.58, rp[2]], M.yellow);
    // rescuer outside the collapse, carrying the WiFi pair (user request, Dec 17 2026): router (WiFi TX) in the left
    // hand, ESP32 (CSI RX) in the right. Display only: the real recordings used a router and ESP32 fixed in a room.
    const rs = this.rescuer = this.person(true);
    rs.root.position.set(dx - 1.4, dy - 1.6, this.surfaceZ(dx - 1.4, dy - 1.6)); setRot(rs.root, [0, 0, 0.35]);
    const rtr = this.group(rs.elL, [0, 0.06, -0.33]);
    this.box([0.16, 0.06, 0.2], [0, 0, 0], M.white, rtr); this.box([0.13, 0.01, 0.03], [0, 0.035, 0.06], M.led, rtr);
    for (const o of [-0.05, 0.05]) this.cyl(0.008, 0.16, [o, 0.11, -0.08], M.white, rtr, 6).rotation.x = Math.PI / 2;
    const esp = this.group(rs.elR, [0, 0.06, -0.33]);
    this.box([0.1, 0.04, 0.16], [0, 0, 0], M.dark, esp); this.box([0.07, 0.01, 0.03], [0, 0.025, 0.04], M.led, esp);
    this.handTx = rtr; this.handRx = esp;
    this.devices = { radar: rp };
  }
  buildFan() {
    const [x, y] = this.room2pile(...this.L.fan), z = this.surfaceZ(x, y), M = this.M;
    const g = this.fan = this.group(this.world, [x, y, z]);
    this.box([0.5, 0.4, 0.08], [0, 0, 0.04], M.dark, g);
    this.cyl(0.035, 1.1, [0, 0, 0.6], M.dark, g, 10);
    const head = this.fanHead = this.group(g, [0, 0, 1.2]); head.rotation.z = Math.PI * 0.8;
    const ring = this.mesh(new THREE.TorusGeometry(0.34, 0.02, 8, 32), M.white, head); ring.rotation.x = Math.PI / 2;
    this.blades = this.group(head, [0, 0.02, 0]);
    for (let k = 0; k < 3; k++) {
      const b = this.box([0.1, 0.012, 0.3], [0, 0, 0.16], M.blue, this.blades);
      const pivot = this.group(this.blades); pivot.add(b); pivot.rotation.y = k * 2.094;
    }
    this.cyl(0.06, 0.1, [0, -0.04, 0], M.dark, head, 12).rotation.x = Math.PI / 2;
    this.dust = [];
    const dm = new THREE.MeshBasicMaterial({ color: '#b9c2ce', transparent: true, opacity: 0, depthWrite: false });
    for (let i = 0; i < 14; i++) { const d = this.sphere(1, [0, 0, -50], dm.clone(), this.world, [1, 1, 1], 12); d.castShadow = false; this.dust.push({ m: d, t: 99, dur: 1, s0: 1, s1: 1, z: -50 }); }
  }

  // ------------------------------------------------------------------ people (faceless mannequins, like the Blender scene)
  person(helmet = false) {
    const M = this.M, m = helmet ? M.person : M.trapped, p = {};
    p.root = this.group(this.world);
    p.pel = this.group(p.root, [0, 0, 0.95]);
    this.sphere(0.13, [0, 0, -0.02], m, p.pel, [1.3, 0.85, 0.8], 14);
    p.spine = this.group(p.pel, [0, 0, 0.04]);
    p.torso = this.capsule(0.15, 0.56, m, p.spine, [0, 0, 0.58], [1.2, 0.78, 1]);
    p.neck = this.group(p.spine, [0, 0, 0.56]);
    this.cyl(0.045, 0.1, [0, 0, 0.04], M.joint, p.neck, 10);
    this.sphere(0.105, [0, 0, 0.18], m, p.neck, [0.92, 1, 1.15], 16);
    if (helmet) {
      const h = this.mesh(new THREE.SphereGeometry(0.125, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2), M.helmet, p.neck, [0, 0, 0.215]);
      h.rotation.x = Math.PI / 2;
      this.box([0.2, 0.08, 0.02], [0, 0.11, 0.2], M.helmet, p.neck);
      this.box([0.37, 0.25, 0.05], [0, 0, 0.3], M.blue, p.spine);
    }
    for (const [s, sx] of [['L', -1], ['R', 1]]) {
      const sh = p['sh' + s] = this.group(p.spine, [sx * 0.215, 0, 0.47]);
      this.capsule(0.05, 0.3, m, sh);
      const el = p['el' + s] = this.group(sh, [0, 0, -0.29]);
      this.capsule(0.043, 0.27, m, el); this.sphere(0.048, [0, 0, -0.29], M.joint, el, [1, 1, 1], 10);
      const hp = p['hip' + s] = this.group(p.pel, [sx * 0.095, 0, -0.05]);
      this.capsule(0.072, 0.44, m, hp);
      const kn = p['kn' + s] = this.group(hp, [0, 0, -0.43]);
      this.capsule(0.056, 0.42, m, kn); this.box([0.09, 0.22, 0.06], [0, 0.05, -0.43], M.joint, kn);
    }
    return p;
  }
  pose(p, motion, t, phase = 0) {
    const J = ['shL', 'shR', 'elL', 'elR', 'hipL', 'hipR', 'knL', 'knR'];
    for (const j of J) p[j].rotation.set(0, 0, 0);
    p.pel.position.z = 0.95; p.spine.rotation.set(0, 0, 0);
    const breath = 1 + 0.035 * Math.sin(t * 2 * Math.PI * 16 / 60 + phase);   // ~16 breaths a minute
    p.torso.scale.set(breath, breath, 1);
    if (motion === 'walking') {
      const f = t * 2 * Math.PI * 1.7 + phase, s = Math.sin(f);
      p.hipL.rotation.x = 0.5 * s; p.hipR.rotation.x = -0.5 * s;
      p.knL.rotation.x = -0.9 * Math.max(0, -Math.sin(f + 0.6)); p.knR.rotation.x = -0.9 * Math.max(0, Math.sin(f + 0.6));
      p.shL.rotation.x = -0.4 * s; p.shR.rotation.x = 0.4 * s; p.elL.rotation.x = 0.35; p.elR.rotation.x = 0.35;
      p.pel.position.z = 0.95 + 0.025 * Math.abs(Math.cos(f));
    } else if (motion === 'sitting') {
      p.pel.position.z = 0.5; p.hipL.rotation.x = p.hipR.rotation.x = 1.45; p.knL.rotation.x = p.knR.rotation.x = -1.45;
      p.shL.rotation.x = p.shR.rotation.x = 0.35; p.elL.rotation.x = p.elR.rotation.x = 0.7; p.spine.rotation.x = 0.08;
    } else if (motion === 'fall') {   // lying, small movements
      const tw = 0.08 * Math.sin(t * 3.1 + phase);
      p.shL.rotation.x = 2.6 + tw; p.shR.rotation.x = 0.3 - tw; p.hipL.rotation.x = 0.25; p.knL.rotation.x = -0.5;
    } else {                          // standing
      p.shL.rotation.y = 0.06; p.shR.rotation.y = -0.06; p.elL.rotation.x = p.elR.rotation.x = 0.12;
    }
  }
  buildPeople() {
    this.people = [];
    for (let i = 0; i < 3; i++) {
      const p = this.person(false);
      p.root.visible = false; p.pos = null; p.target = null; p.yaw = 0; p.phase = i * 1.9;
      this.people.push(p);
    }
  }
  loadPet() {
    const mgr = new THREE.LoadingManager();
    mgr.setURLModifier(u => /fox_palette/i.test(u) ? '/static/models/animals/fox_palette.png' : u);
    this.pet = null; this.petPos = null; this.petTarget = null; this.petYaw = 0;
    new FBXLoader(mgr).load('/static/models/animals/fox_roblox.fbx', obj => {
      const box = new THREE.Box3().setFromObject(obj), size = box.getSize(new THREE.Vector3());
      const s = 0.5 / Math.max(size.x, size.z, 1e-6);   // about cat size (50 cm long)
      obj.scale.multiplyScalar(s);
      const b2 = new THREE.Box3().setFromObject(obj); obj.position.y -= b2.min.y;
      obj.traverse(o => {
        if (o.isMesh) {
          o.castShadow = true;
          for (const m of [].concat(o.material)) if (m && m.map) { m.map.magFilter = THREE.NearestFilter; m.map.colorSpace = THREE.SRGBColorSpace; }
        }
      });
      const holder = new THREE.Group(); holder.add(obj); holder.visible = false; this.scene.add(holder);
      this.pet = holder;
      if (obj.animations && obj.animations.length) { this.mixer = new THREE.AnimationMixer(obj); this.mixer.clipAction(obj.animations[0]).play(); }
    }, undefined, () => {   // fallback: a simple cat-sized shape
      const holder = new THREE.Group(), m = new THREE.MeshStandardMaterial({ color: '#e08a3c' });
      const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.1, 0.3, 4, 10), m); body.rotation.x = Math.PI / 2; body.position.y = 0.15;
      holder.add(body); holder.visible = false; this.scene.add(holder); this.pet = holder;
    });
  }

  // ------------------------------------------------------------------ overlays: radar, system decision, WiFi
  overlayMat(color, opacity = 0.9) {
    return new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false, side: THREE.DoubleSide });
  }
  buildOverlays() {
    const o = this.overlay;
    const ring = (r, w, color, op, a0 = 0, a1 = Math.PI * 2) => {
      const m = new THREE.Mesh(new THREE.RingGeometry(r - w, r + w, 96, 1, a0, a1 - a0), this.overlayMat(color, op));
      m.renderOrder = 10; o.add(m); return m;
    };
    // LD2410C distance arc (unit radius, scaled per frame), facing into the pile (+Y)
    this.ldArc = ring(1, 0.012, '#8b7cf6', 0.9, 0.08, Math.PI - 0.08);
    this.ldArc.position.set(this.radarPos[0], this.radarPos[1], 0.05);
    // system decision ring around the pile
    this.sysRing = ring(8.6, 0.09, '#22c55e', 0.0);
    this.sysRing2 = ring(8.6, 0.04, '#22c55e', 0.0);
    // pet marker: the cat is small and under the rubble, so an orange ring shows through
    this.petRing = ring(0.55, 0.05, '#f59e0b', 0.9); this.petRing.visible = false;
    // LD2450 target markers and system pins
    this.tracks = [];
    for (let i = 0; i < 3; i++) {
      const g = new THREE.Group(); g.visible = false; o.add(g);
      const d = new THREE.Mesh(new THREE.CircleGeometry(0.32, 24), this.overlayMat('#f5c542', 0.55)); d.renderOrder = 11; g.add(d);
      const c = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.5, 32), this.overlayMat('#f5c542', 0.95)); c.renderOrder = 11; g.add(c);
      this.tracks.push(g);
    }
    this.pins = [];
    for (let i = 0; i < 3; i++) {
      const g = new THREE.Group(); g.visible = false; o.add(g);
      const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 3.4, 8), this.overlayMat('#22c55e', 0.75));
      beam.rotation.x = Math.PI / 2; beam.position.z = 1.7; beam.renderOrder = 12; g.add(beam);
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.22, 16, 10), this.overlayMat('#22c55e', 0.95));
      head.position.z = 3.5; head.renderOrder = 12; g.add(head);
      const base = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.62, 32), this.overlayMat('#22c55e', 0.9)); base.position.z = 0.06; base.renderOrder = 12; g.add(base);
      this.pins.push(g);
    }
    // CSI link and packets
    const lg = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(1, 0, 0)]);
    this.link = new THREE.Line(lg, new THREE.LineDashedMaterial({ color: '#38bdf8', dashSize: 0.3, gapSize: 0.2, transparent: true, opacity: 0.8, depthTest: false }));
    this.link.computeLineDistances(); this.link.renderOrder = 9; this.scene.add(this.link);
    this.packets = [];
    for (let i = 0; i < 10; i++) {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.07, 10, 8), new THREE.MeshBasicMaterial({ color: '#7dd3fc', depthTest: false, transparent: true }));
      m.renderOrder = 9; m.visible = false; this.scene.add(m); this.packets.push({ m, u: i / 10 });
    }
    this.wavePool = [];
    for (let i = 0; i < 6; i++) {
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 20),
        new THREE.MeshBasicMaterial({ color: '#378add', transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide, wireframe: false }));
      m.visible = false; this.scene.add(m); this.wavePool.push({ m, t: 99 });
    }
    this.nextWave = 0;
    // labels
    this.labels = {};
    const mk = (key, cls) => { const d = document.createElement('div'); d.className = 'lbl ' + cls; this.labelLayer.appendChild(d); this.labels[key] = d; return d; };
    mk('router', 'dev').textContent = 'Router (WiFi TX)';
    mk('esp32', 'dev').textContent = 'ESP32 (CSI RX)';
    mk('radar', 'dev').textContent = 'LD2410C + LD2450';
    mk('fan', 'noise');
    mk('pet', 'truth');
    for (let i = 0; i < 3; i++) { mk('p' + i, 'truth'); mk('t' + i, 'track'); }
    mk('sys', 'sys');
  }

  // ------------------------------------------------------------------ rescue drone (port of build_scene.py DRONE_* and the
  // runtime's step_drone / update_drone_obj). It is part of the team's scene but NOT a sensor of this system: the backend
  // has no drone, so it only flies; every detection still comes from the ESP32 CSI + the two radars.
  buildDrone() {
    const M = this.M, rs = this.rescuer.root.position;
    const d = this.drone = { flying: false, x: rs.x + 1.4, y: rs.y - 0.9, z: 0, yaw: 0.35, spin: 0, target: null,
      gz: 0, gzT: 0, moving: false };
    d.z = d.gz = this.surfaceZ(d.x, d.y);
    d.root = this.group(this.world, [d.x, d.y, d.z]); d.root.scale.setScalar(SCALE);
    const b = d.body = this.group(d.root);
    this.box([0.34, 0.34, 0.1], [0, 0, 0.14], M.white, b);
    this.box([0.14, 0.02, 0.03], [0, 0.18, 0.14], M.led, b);
    this.cyl(0.06, 0.05, [0, 0, 0.07], M.blue, b, 16);
    d.rotors = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([sx, sy]) => {
      this.box([0.46, 0.04, 0.03], [sx * 0.16, sy * 0.16, 0.15], M.dark, b).rotation.z = Math.atan2(sy, sx);
      this.box([0.02, 0.02, 0.1], [sx * 0.1, sy * 0.1, 0.05], M.dark, b);
      const ro = this.group(b, [sx * 0.32, sy * 0.32, 0.19]);
      this.cyl(0.03, 0.06, [0, 0, -0.02], M.dark, ro, 10); this.box([0.38, 0.035, 0.008], [0, 0, 0.015], M.blue, ro);
      return ro;
    });
    // plumb line and footprint ring under the hovering drone (as drawn in the Blender runtime)
    const dash = op => new THREE.LineDashedMaterial({ color: '#8cc7ff', dashSize: 0.35, gapSize: 0.25, transparent: true, opacity: op, depthTest: false });
    this.droneLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]), dash(0.6));
    const pts = []; for (let i = 0; i <= 96; i++) { const a = i / 96 * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a), Math.sin(a), 0)); }
    this.droneFoot = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), dash(0.5));
    for (const l of [this.droneLine, this.droneFoot]) { l.computeLineDistances(); l.renderOrder = 9; l.visible = false; this.overlay.add(l); }
    const el = document.createElement('div'); el.className = 'lbl dev drone'; this.labelLayer.appendChild(el); this.labels.drone = el;
    const er = document.createElement('div'); er.className = 'lbl dev drone'; this.labelLayer.appendChild(er); this.labels.rescuer = er;
    // the rescuer can walk over the pile (Blender runtime step_rescuer); state in Blender coordinates
    const p = this.rescuer.root.position;
    this.rs = { x: p.x, y: p.y, yaw: 0.35, target: null, moving: false, gz: p.z, gzT: 0 };
  }
  // ---- who the arrow keys move (Blender: C switches rescuer <-> drone, the drone must be flying)
  switchControl() {
    if (this.ctrl === 'rescuer' && !this.drone.flying) return null;   // launch the drone first (F)
    this.ctrl = this.ctrl === 'rescuer' ? 'drone' : 'rescuer';
    return this.ctrl;
  }
  setMoveKeys(keys) { this.moveKeys = keys; this.run = !!keys.run; }
  toggleDrone() {   // F: launch (control goes to the drone) / land beside the rescuer (control back to the rescuer)
    if (this.intro) return false;
    const d = this.drone; d.flying = !d.flying; d.target = null;
    this.ctrl = d.flying ? 'drone' : 'rescuer';
    if (this.viewName === 'site') this.setCamera('site', 1.5);   // reframe for / after the flight
    return d.flying;
  }
  sendTo(x, y) {    // click on the pile: the one you control goes there
    if (this.ctrl === 'drone' && this.drone.flying) this.drone.target = [x, y];
    else this.rs.target = [x, y];
  }
  get droneFlying() { return this.drone.flying; }
  moveVector() {    // arrow keys relative to the camera, in Blender ground coordinates (or null)
    const k = this.moveKeys || {};
    const f = (k.up ? 1 : 0) - (k.down ? 1 : 0), s = (k.right ? 1 : 0) - (k.left ? 1 : 0);
    if (!f && !s) return null;
    const c = this.controls.target.clone().sub(this.camera.position);
    let fx = c.x, fy = -c.z; const n = Math.hypot(fx, fy) || 1; fx /= n; fy /= n;   // camera forward on the ground
    const vx = fx * f + fy * s, vy = fy * f - fx * s, m = Math.hypot(vx, vy);
    return [vx / m, vy / m];
  }
  stepRescuer(dt, t, live) {
    const r = this.rs, root = this.rescuer.root;
    if (!live) return;
    const kv = this.ctrl === 'rescuer' ? this.moveVector() : null;
    let dx = 0, dy = 0;
    if (kv) { r.target = null; const sp = this.run ? 5 : 3; dx = kv[0] * sp * dt; dy = kv[1] * sp * dt; }
    else if (r.target) {
      const ex = r.target[0] - r.x, ey = r.target[1] - r.y, dist = Math.hypot(ex, ey);
      if (dist < 0.15) r.target = null; else { const st = Math.min(dist, 3 * dt); dx = ex / dist * st; dy = ey / dist * st; }
    }
    r.moving = !!(dx || dy);
    if (r.moving) {
      r.x = clamp(r.x + dx, -16, 16); r.y = clamp(r.y + dy, -12, 12);
      const want = Math.atan2(dy, dx) - Math.PI / 2, e = ((want - r.yaw + 3 * Math.PI) % (2 * Math.PI)) - Math.PI; r.yaw += e * Math.min(1, dt * 8);
    }
    if (t > r.gzT) { r.gz = this.surfaceZ(r.x, r.y); r.gzT = t + 0.1; }
    root.position.set(r.x, r.y, root.position.z + (r.gz - root.position.z) * Math.min(1, dt * 8));
    setRot(root, [0, 0, r.yaw]);
    this.pose(this.rescuer, r.moving ? 'walking' : 'standing', t, 0.7);
    const rr = this.rescuer;   // both forearms forward: router in the left hand, ESP32 in the right
    rr.shR.rotation.x = rr.shL.rotation.x = 0.9; rr.elR.rotation.x = rr.elL.rotation.x = 0.7;
  }
  stepDrone(dt, t, live) {
    const d = this.drone, wantFoot = live && d.flying && this.waves;
    d.root.visible = live;
    this.droneLine.visible = this.droneFoot.visible = wantFoot;
    if (!live) return;
    if (t > d.gzT) { d.gz = this.surfaceZ(d.x, d.y); d.gzT = t + 0.2; }   // rubble height below (raycast, not every frame)
    const head = (dx, dy, k) => { const want = Math.atan2(-dx, dy), e = ((want - d.yaw + 3 * Math.PI) % (2 * Math.PI)) - Math.PI; d.yaw += e * Math.min(1, k); };
    d.moving = false;
    if (!d.flying) {   // parked beside the rescuer; when landing it flies back at height, then comes down
      const px = this.rs.x + 1.4, py = this.rs.y - 0.9, dx = px - d.x, dy = py - d.y, dist = Math.hypot(dx, dy);
      if (dist > 0.05) { const st = Math.min(dist, 4 * dt); d.x += dx / dist * st; d.y += dy / dist * st; if (dist > 0.3) head(dx, dy, dt * 6); d.moving = dist > 0.3; }
      d.z += ((dist < 0.6 ? d.gz : d.gz + 6) - d.z) * Math.min(1, dt * 1.5);
    } else {   // arrow keys fly it (Shift = faster); a click sends it; otherwise it hovers where it was left
      const kv = this.ctrl === 'drone' ? this.moveVector() : null;
      if (kv) {
        d.target = null; const sp = this.run ? 6 : 3.5;
        d.x = clamp(d.x + kv[0] * sp * dt, -18, 18); d.y = clamp(d.y + kv[1] * sp * dt, -14, 14); head(kv[0], kv[1], dt * 6); d.moving = true;
      } else if (d.target) {
        const dx = d.target[0] - d.x, dy = d.target[1] - d.y, dist = Math.hypot(dx, dy);
        if (dist < 0.1) d.target = null;
        else { const st = Math.min(dist, 3.5 * dt); d.x += dx / dist * st; d.y += dy / dist * st; head(dx, dy, dt * 6); d.moving = true; }
      }
      d.z += (d.gz + 6 - d.z) * Math.min(1, dt * 1.5);
    }
    const air = d.z > d.gz + 0.15;
    d.root.position.set(d.x, d.y, d.z + (d.flying ? 0.15 * Math.sin(t * 2.2) : 0)); d.root.rotation.z = d.yaw;
    d.body.rotation.x += ((d.moving && air ? -0.18 : 0) - d.body.rotation.x) * Math.min(1, dt * 4);
    d.spin += dt * (d.flying || air ? 45 : 0);
    d.rotors.forEach((ro, i) => { ro.rotation.z = d.spin * (i % 2 ? 1 : -1); });
    if (wantFoot) {
      this.droneLine.position.set(d.x, d.y, d.z); this.droneLine.scale.set(1, 1, Math.max(0.1, d.z - d.gz));
      this.droneFoot.position.set(d.x, d.y, d.gz + 0.1); this.droneFoot.scale.setScalar(8);   // sqrt(10^2 - 6^2): Blender demo range
      this.droneFoot.material.opacity = 0.4 + 0.15 * Math.sin(t * 2.4);
    }
  }

  // ------------------------------------------------------------------ camera
  camPreset(name) {
    const V = THREE.Vector3;
    switch (name) {
      case 'follow': {   // follows the one you control: chase view behind the flying drone, or behind the rescuer
        if (this.ctrl === 'drone' && this.drone.flying) {
          const d = this.drone, w = this.toThree(d.x, d.y, d.z), back = new V(Math.sin(d.yaw), 0, Math.cos(d.yaw));
          return [w.clone().add(back.multiplyScalar(9)).add(new V(0, 5, 0)), this.toThree(d.x - 2 * Math.sin(d.yaw), d.y + 2 * Math.cos(d.yaw), d.gz)];
        }
        const r = this.rs, w = this.toThree(r.x, r.y, r.gz + 1.2), back = new V(Math.sin(r.yaw), 0, Math.cos(r.yaw));
        return [w.clone().add(back.multiplyScalar(7)).add(new V(0, 4.5, 0)), this.toThree(r.x - 3 * Math.sin(r.yaw), r.y + 3 * Math.cos(r.yaw), r.gz + 0.5)];
      }
      case 'top': return [new V(0, 34, 0.1), new V(0, 0, 0)];
      case 'low': return [new V(2, 2.6, 15.5), new V(0, 1.1, 0)];
      case 'outside': return [new V(40, 26, 46), new V(0, 3, 0)];
      default:   // site; pulled back and raised while the drone flies, so the drone 6 m up stays in the picture
        return this.drone && this.drone.flying ? [new V(17, 15, 21), new V(0, 3.2, 0.5)] : [new V(13, 11.5, 15.5), new V(0, 0.8, 0.5)];
    }
  }
  setCamera(name, dur = 1.2) {
    this.viewName = name;
    const [pos, tgt] = this.camPreset(name);
    if (!dur) { this.camera.position.copy(pos); this.controls.target.copy(tgt); this.controls.update(); return; }
    this.camAnim = { p0: this.camera.position.clone(), t0: this.controls.target.clone(), p1: pos, t1: tgt, u: 0, dur };
  }
  setView(name) { this.setCamera(name); }
  cycleView() {
    const order = ['site', 'follow', 'top', 'low', 'outside'];
    this.setCamera(order[(order.indexOf(this.viewName) + 1) % order.length]); return this.viewName;
  }
  toggleXray() { this.setXray(!this.xray); return this.xray; }
  toggleWaves() { this.waves = !this.waves; return this.waves; }
  replayIntro() {
    this.intro = { t: 0 }; this.setXray(false); this.applyPose(0); this.setCamera('outside', 0);
    this.setCamera('outside', 0.01);
  }
  skipIntro() { if (this.intro) { this.intro = null; this.applyPose(1); this.setXray(true); this.setCamera('site', 0.8); } }
  get introRunning() { return !!this.intro; }

  // ------------------------------------------------------------------ data in
  setLayer(name, on) { this.show[name] = on; }
  update(snap) { this.snap = snap; }

  // ------------------------------------------------------------------ per frame
  resize() {
    const w = this.host.clientWidth || 800, h = this.host.clientHeight || 500;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
  frame() {
    const now = performance.now(), dt = Math.min(0.05, (now - this.lastT) / 1000); this.lastT = now;
    this.t += dt; const t = this.t;
    const S = this.snap, truth = S && S.alive && S.alive.engine ? S.truth : null;
    const result = S && S.alive && S.alive.inference ? S.result : null;

    // intro: standing building -> shake + collapse -> fly to the site
    if (this.intro) {
      const it = this.intro; it.t += dt;
      const ct = Math.max(0, it.t - 1.6);
      this.applyPose(ct);
      if (it.t > 1.6 && it.t < 4.2) { const a = 0.12 * Math.sin(it.t * 40) * (1 - (it.t - 1.6) / 2.6); this.camera.position.x += a; this.camera.position.y += a * 0.6; }
      if (it.t > 1.9 && it.t < 3.5 && Math.random() < 0.3) this.puff(...[(Math.random() - 0.5) * 14, (Math.random() - 0.5) * 8], 1.5, 2.2);
      if (it.t > 4.4 && !it.flew) { it.flew = true; this.setCamera('site', 2.2); }
      if (it.t > 5.4 && !this.xray) this.setXray(true);
      if (it.t > 6.8) { this.intro = null; this.applyPose(1); }
    }
    const live = !this.intro;

    // camera animation
    if (this.camAnim) {
      const a = this.camAnim; a.u = Math.min(1, a.u + dt / a.dur); const e = a.u < 0.5 ? 2 * a.u * a.u : 1 - Math.pow(-2 * a.u + 2, 2) / 2;
      this.camera.position.lerpVectors(a.p0, a.p1, e); this.controls.target.lerpVectors(a.t0, a.t1, e);
      if (a.u >= 1) this.camAnim = null;
    } else if (this.viewName === 'follow') {
      const [p, tg] = this.camPreset('follow'); this.camera.position.lerp(p, 0.04); this.controls.target.lerp(tg, 0.08);
    }
    this.controls.update();

    // ---------------- ground truth: people, pet, fan
    const pos = truth ? truth.positions_m || [] : [], motion = truth ? truth.motion : null;
    this.people.forEach((p, i) => {
      const on = live && this.show.truth && i < pos.length;
      p.root.visible = on;
      if (!on) { p.pos = null; return; }
      const [bx, by] = this.room2pile(...pos[i]);
      if (!p.pos) p.pos = [bx, by];
      const k = 1 - Math.exp(-dt / 0.9), ox = p.pos[0], oy = p.pos[1];
      p.pos[0] += (bx - p.pos[0]) * k; p.pos[1] += (by - p.pos[1]) * k;
      const vx = p.pos[0] - ox, vy = p.pos[1] - oy;
      if (Math.hypot(vx, vy) > 0.002) p.yaw = Math.atan2(vy, vx) - Math.PI / 2;
      const lying = motion === 'fall';
      p.root.position.set(p.pos[0], p.pos[1], lying ? 0.13 : 0);
      setRot(p.root, lying ? [Math.PI / 2, 0, p.yaw] : [0, 0, p.yaw]);
      this.pose(p, motion, t, p.phase);
    });
    this.stepRescuer(dt, t, live);
    this.stepDrone(dt, t, live);
    if (this.pet) {
      const cp = truth && truth.cat ? truth.cat_position_m : null, on = live && this.show.truth && !!cp;
      this.pet.visible = on;
      if (on) {
        const [bx, by] = this.room2pile(...cp);
        if (!this.petPos) this.petPos = [bx, by];
        const k = 1 - Math.exp(-dt / 0.7), ox = this.petPos[0], oy = this.petPos[1];
        this.petPos[0] += (bx - ox) * k; this.petPos[1] += (by - oy) * k;
        const vx = this.petPos[0] - ox, vy = this.petPos[1] - oy;
        if (Math.hypot(vx, vy) > 0.002) this.petYaw = Math.atan2(vx, -vy);
        this.pet.position.copy(this.toThree(this.petPos[0], this.petPos[1], 0)); this.pet.rotation.y = this.petYaw;
        this.pet.position.y += Math.hypot(vx, vy) > 0.004 ? 0.02 * Math.abs(Math.sin(t * 9)) : 0;
      } else this.petPos = null;
      this.petRing.visible = on;
      if (on) { this.petRing.position.set(this.petPos[0], this.petPos[1], 0.06); const s = 1 + 0.1 * Math.sin(t * 5); this.petRing.scale.set(s, s, 1); }
    }
    if (this.mixer) this.mixer.update(dt);
    const fanOn = !!(truth && truth.fan) && live;
    this.blades.rotation.y += fanOn ? dt * 18 : 0;
    if (fanOn && Math.random() < dt * 2.2) {   // dust from the fan / machinery
      const fp = this.fan.position; this.puff(fp.x + (Math.random() - 0.5) * 2, fp.y + (Math.random() - 0.5) * 2, 0.5, 0.8);
    }
    this.ambLight.material.emissiveIntensity = 1 + 3 * (Math.sin(t * 7) > 0 ? 1 : 0);
    for (const d of this.dust) {
      d.t += dt; const u = d.t / d.dur;
      if (u >= 1) { d.m.material.opacity = 0; continue; }
      const s = d.s0 + (d.s1 - d.s0) * u; d.m.scale.set(s, s, s * 0.7); d.m.position.z = d.z + u * 0.8;
      d.m.material.opacity = 0.35 * (1 - u);
    }

    // ---------------- radar outputs
    const ld = S && S.ld2410c, l50 = S && S.ld2450;
    const ldOn = live && this.show.ld2410c && ld && ld.presence && ld.distance_cm > 0;
    this.ldArc.visible = !!ldOn;
    if (ldOn) { const r = ld.distance_cm / 100 * SCALE; this.ldArc.scale.set(r, r, 1); }
    const tg = (live && this.show.tracks && l50 && l50.targets) || [];
    const trackPts = [];
    this.tracks.forEach((g, i) => {
      const tr = tg[i]; g.visible = !!tr;
      if (!tr) return;
      const [x, y] = this.room2pile(this.L.radar[0] + tr.x_mm / 1000, this.L.radar[1] + tr.y_mm / 1000);
      g.position.set(x, y, 0.08); const s = 1 + 0.12 * Math.sin(t * 6 + i); g.scale.set(s, s, 1);
      trackPts.push([x, y]);
    });

    // ---------------- system decision (models + fusion), never the ground truth
    const sysOn = live && this.show.system && result;
    const pres = sysOn && result.presence, intr = sysOn && result.intrusion;
    const ringCol = intr ? '#22c55e' : '#f59e0b';
    for (const [m, base] of [[this.sysRing, 0.55], [this.sysRing2, 0.3]]) {
      m.material.color.set(ringCol);
      m.material.opacity = pres ? base * (0.65 + 0.35 * Math.sin(t * (intr ? 5 : 3))) : 0;
    }
    const sc2 = 1 + 0.05 * ((t * 0.8) % 1); this.sysRing2.scale.set(sc2, sc2, 1);
    const n = intr ? Math.min(3, result.person_count || 0) : 0;
    this.pins.forEach((g, i) => {
      g.visible = i < n;
      if (i >= n) return;
      const p = trackPts[i] || [(i - (n - 1) / 2) * 1.6, 0];   // WiFi gives no position: centre of the pile
      g.position.set(p[0], p[1], 0); g.userData.located = !!trackPts[i];
      g.children[1].position.z = 3.5 + 0.12 * Math.sin(t * 4 + i);
    });

    // ---------------- WiFi: link, packets, waves
    const rate = S && S.csi ? S.csi.rate_hz || 0 : 0, csiOn = live && this.show.csi && rate > 5;
    this.link.visible = csiOn;
    // the WiFi pair is in the rescuer's hands: link, packets and waves start there and move with the rescuer
    const a = this.handTx.getWorldPosition(new THREE.Vector3()), b = this.handRx.getWorldPosition(new THREE.Vector3());
    if (csiOn) {
      const pa = this.link.geometry.attributes.position; pa.setXYZ(0, a.x, a.y, a.z); pa.setXYZ(1, b.x, b.y, b.z);
      pa.needsUpdate = true; this.link.geometry.computeBoundingSphere(); this.link.computeLineDistances();
    }
    this.packets.forEach(pk => {
      pk.m.visible = csiOn; if (!csiOn) return;
      pk.u = (pk.u + dt * 0.45) % 1; pk.m.position.lerpVectors(a, b, pk.u);
    });
    if (csiOn && this.waves && t > this.nextWave) {
      this.nextWave = t + 0.9;
      const w = this.wavePool.find(x => x.t >= 1) || this.wavePool[0]; w.t = 0; w.m.position.copy(a); w.m.visible = true;
    }
    for (const w of this.wavePool) {
      if (w.t >= 1) { w.m.visible = false; continue; }
      w.t += dt / 2.6; const r = 0.3 + w.t * 14; w.m.scale.set(r, r, r); w.m.material.opacity = 0.16 * (1 - w.t);
    }

    // ---------------- labels
    const show = this.show.labels && live;
    const place = (key, v3, html, visible = true) => {
      const el = this.labels[key];
      if (!show || !visible) { el.style.display = 'none'; return; }
      const p = v3.clone().project(this.camera);
      if (p.z > 1 || p.z < -1) { el.style.display = 'none'; return; }
      el.style.display = 'block';
      if (html != null && el._h !== html) { el.innerHTML = html; el._h = html; }
      el.style.transform = `translate(-50%,-100%) translate(${(p.x + 1) / 2 * this.host.clientWidth}px,${(1 - p.y) / 2 * this.host.clientHeight}px)`;
    };
    const dv = this.devices;
    place('router', a, null, false); place('esp32', b, null, false);   // named in the rescuer's label instead
    place('radar', this.toThree(dv.radar[0], dv.radar[1] - 0.6, dv.radar[2] + 0.4), null);
    const fp = this.fan.position;
    place('fan', this.toThree(fp.x, fp.y, fp.z + 1.7), `Fan / machinery · <b>${fanOn ? 'ON' : 'off'}</b>`, true);
    const MOT = { walking: 'moving', standing: 'standing', sitting: 'sitting still', fall: 'fallen, lying' };
    this.people.forEach((p, i) => place('p' + i, this.toThree(p.root.position.x, p.root.position.y, motion === 'fall' ? 0.7 : 2.05),
      `<i>truth</i> P${i + 1} · ${MOT[motion] || motion || ''}`, p.root.visible));
    if (this.pet) place('pet', this.pet.position.clone().add(new THREE.Vector3(0, 0.7, 0)), '<i>truth</i> pet (cat)', this.pet.visible);
    const dr = this.drone, dState = !dr.flying ? (dr.moving ? 'landing' : 'parked') : dr.moving ? 'flying' : 'hovering 6 m';
    const you = who => this.ctrl === who ? ' · <b>you control</b>' : '';
    place('drone', this.toThree(dr.x, dr.y, dr.z + 1.4), `Drone · ${dState}${you('drone')}<br><small>visual only: no drone data in this system</small>`, true);
    place('rescuer', this.toThree(this.rs.x, this.rs.y, this.rescuer.root.position.z + 2.3), `Rescuer${you('rescuer')}<br><small>holds router (WiFi TX) + ESP32 (CSI RX)</small>`, true);
    this.tracks.forEach((g, i) => place('t' + i, this.toThree(g.position.x, g.position.y, 0.9),
      `LD2450 T${i + 1}`, g.visible && this.show.tracks));
    if (sysOn && pres) {
      const c = intr ? 'PERSON DETECTED' : 'Possible person · confirming';
      const where = intr && n && !this.pins[0].userData.located ? '<br><small>WiFi gives no position: marker at the pile centre</small>' : '';
      place('sys', this.toThree(0, -0.5, 4.6), `<i>system</i> ${c}<br><b>${result.person_count} ${result.person_count === 1 ? 'person' : 'people'}${result.motion ? ' · ' + result.motion : ''}</b> · conf ${Number(result.confidence).toFixed(2)}${where}`);
      this.labels.sys.classList.toggle('pending', !intr);
    } else place('sys', new THREE.Vector3(), '', false);

    this.renderer.render(this.scene, this.camera);
  }
  puff(x, y, s0, s1) {
    const d = this.dust.find(q => q.t >= (q.dur || 0)) || this.dust[0];
    Object.assign(d, { t: 0, dur: 1.8 + Math.random(), s0, s1: s1 + Math.random(), z: 0.4 });
    d.m.position.set(x, y, 0.4);
  }
}
Rescue3D.LAYERS = LAYERS;
window.Rescue3D = Rescue3D;
if (window.__r3dReady) window.__r3dReady(Rescue3D);
