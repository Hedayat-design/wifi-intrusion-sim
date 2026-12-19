/*
 * 3D house scene for the live simulation view (three.js).
 *
 * Rebuilt in the browser from the team's Blender scene (WiFi_Intrusion_Sim, build_scene.py): a house whose monitored
 * room is the engine's 5 x 4 m room, with the Wi-Fi router and ESP32 CSI receiver, the LD2410C and LD2450 radars on the
 * near wall, a pedestal fan, faceless mannequins and the cat. No Blender is needed. Room coordinates are the engine's
 * own (metres, origin at the near-left corner, radars on the y = 0 wall), so nothing is rescaled.
 *
 * Everything that moves or changes comes from the real backend, through the dashboard's /api/stream snapshot:
 *   sim/truth     -> people (positions, motion), the cat, the fan               (ground truth)
 *   ld2410c       -> teal distance arc, teal coverage pulses                   (simulated radar output)
 *   ld2450        -> purple track boxes                                       (simulated radar output)
 *   CSI packets   -> blue waves; the router-ESP32 link ripples with csi.activity, the measured variation of the
 *                    real replayed CSI amplitude over the last second (dashboard/server.py)
 *   detect/result -> floor tint (amber confirming, red intrusion), green SYSTEM markers and label (models + fusion)
 * The Blender file's own demo rules (its made-up WiFi / radar probabilities) are NOT used.
 *
 * Interface used by app.js:
 *   new House3D(hostDiv, cfg); view.update(snapshot); view.setLayer(name, on); view.layers
 *   view.cycleView(); view.toggleHouse(); view.houseView; view.toggleWaves(); view.replayIntro(); view.skipIntro()
 * Blender coordinates (Z up) are used inside a group rotated -90 deg about X; Blender Euler XYZ = three 'ZYX'.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const LAYERS = ['truth', 'system', 'tracks', 'ld2410c', 'csi', 'labels'];
const WALL_H = 2.6, T = 0.12;
const COL = { wifi: '#378add', ld2410: '#1d9e75', ld2450: '#7f77dd', person: '#f4f6f9', cat: '#ba7517',
  green: '#22c55e', amber: '#e69e1a', red: '#dc3330' };
// Blender viewport views: loc (target), dist, yaw / tilt in degrees (runtime VIEWS; distances a bit larger for the panel)
const VIEWS = {
  house: { loc: [0.4, 3.3, 0.3], dist: 19, yaw: 24, tilt: 55 },
  room: { loc: [2.4, 1.85, 0.3], dist: 10.2, yaw: 24, tilt: 52 },
  top: { loc: [2.5, 2.0, 0.0], dist: 9.5, yaw: 0, tilt: 1 },
  front: { loc: [2.5, 2.2, 0.8], dist: 8.2, yaw: 0, tilt: 70 },
  follow: { loc: [2.5, 2.0, 0.6], dist: 6.0, yaw: 26, tilt: 58 },
  outside: { loc: [0.25, 3.5, 1.2], dist: 30, yaw: -32, tilt: 66 },
};
const VIEW_ORDER = ['house', 'room', 'top', 'front', 'follow'];
const SEATS = [[1.95, 3.52], [2.85, 3.52], [0.72, 3.12]];

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, k) => a + (b - a) * k;
const ease = k => { k = clamp(k, 0, 1); return k * k * (3 - 2 * k); };
const setRot = (o, r) => o.rotation.set(r[0], r[1], r[2], 'ZYX');

export class House3D {
  constructor(host, cfg) {
    this.host = host; this.cfg = cfg; this.layers = LAYERS;
    this.W = cfg.room.width_m; this.D = cfg.room.depth_m;
    const L = cfg.room.layout_m || {};
    this.L = { router: L.router || [0.3, this.D / 2], esp32: L.esp32 || [this.W - 0.3, this.D / 2],
      radar: L.ld2410c || [this.W / 2, 0], fan: L.fan || [this.W - 0.5, this.D - 0.5] };
    this.show = Object.fromEntries(LAYERS.map(k => [k, true]));
    this.waves = true; this.snap = null; this.lastT = performance.now(); this.t = 0;
    this.roofK = 1; this.cutK = 1; this.houseView = false; this.tween = null; this.intro = null; this.viewName = 'house';
    this.wallK = 0; this.insideT = 0;
    this.linkAmp = 0.004; this.radarPulse = 0;

    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true });
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.localClippingEnabled = true;
    host.appendChild(r.domElement);
    this.labelLayer = document.createElement('div'); this.labelLayer.className = 'labels3d'; host.appendChild(this.labelLayer);

    const sc = this.scene = new THREE.Scene();
    sc.background = new THREE.Color('#0b1018'); sc.fog = new THREE.Fog('#0b1018', 45, 110);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 300);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true; this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 1.5; this.controls.maxDistance = 60;
    this.controls.addEventListener('start', () => { this.tween = null; if (this.viewName === 'follow') this.viewName = 'free'; });

    sc.add(new THREE.HemisphereLight('#b4c8e4', '#0b0f16', 1.0));
    const sun = new THREE.DirectionalLight('#fffaf2', 2.0);
    sun.position.set(2.5 + 11.6, 23.4, -2 + 14.8); sun.target.position.set(2.5, 0, -2); sc.add(sun.target);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 11, bottom: -11, near: 1, far: 70 });
    sun.shadow.bias = -0.0005; sc.add(sun);
    const fill = new THREE.PointLight('#eaf2ff', 16, 10, 1.4); fill.position.set(2.5, 3.2, -2.0); sc.add(fill);

    this.world = new THREE.Group(); this.world.rotation.x = -Math.PI / 2; sc.add(this.world);
    // clipping to the monitored room (three space: x = x, z = -y, y = height)
    this.roomClip = [new THREE.Plane(new THREE.Vector3(1, 0, 0), -0.06), new THREE.Plane(new THREE.Vector3(-1, 0, 0), this.W - 0.06),
      new THREE.Plane(new THREE.Vector3(0, 0, -1), -0.06), new THREE.Plane(new THREE.Vector3(0, 0, 1), this.D - 0.06),
      new THREE.Plane(new THREE.Vector3(0, -1, 0), WALL_H)];

    const S = (c, rough = 0.6, extra = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: rough, ...extra });
    // palette of the team's latest WiFi_Intrusion_Sim (dark theme, white faceless mannequins)
    this.M = {
      wall: S('#f2f4f7', 0.8), rwall: S('#eef2f7', 0.8), oak: S('#2e3644', 0.45), tile: S('#252b35', 0.6),
      grass: S('#0d1117', 0.95), path: S('#2c333e', 0.9), glass: S('#6fa6d8', 0.08, { emissive: '#6fa6d8', emissiveIntensity: 0.3 }), frame: S('#e6eaf0', 0.5),
      sofa: S('#c9d2de', 0.8), sofa2: S('#dde4ec', 0.8), wood: S('#5b6676', 0.5), woodL: S('#e6eaf0', 0.5), rug: S('#38465a', 1),
      dark: S('#1c2129', 0.5), white: S('#f7f9fc', 0.3), plant: S('#4e9a7a', 0.8), pot: S('#e9edf2', 0.5), bed: S('#e4e9f0', 0.9),
      led: S('#378add', 0.3, { emissive: '#378add', emissiveIntensity: 2.5 }), pcb: S('#1f6e3a', 0.5), pcbBlue: S('#1e4e8c', 0.5),
      chip: S('#b8bcc2', 0.3, { metalness: 0.8 }), teal: S('#1d9e75', 0.4, { emissive: '#1d9e75', emissiveIntensity: 1.2 }),
      purple: S('#7f77dd', 0.4, { emissive: '#7f77dd', emissiveIntensity: 1.2 }), fan: S('#a9b1bc', 0.4), fanD: S('#4a515c', 0.5),
      trunk: S('#3b4350', 0.9), leaf: S('#3f6f80', 0.9), mark: S('#378add', 0.5, { emissive: '#378add', emissiveIntensity: 0.8 }),
      person: ['#f4f6f9', '#eef1f5', '#e8ecf1'].map(c => S(c, 0.32)), joint: S('#aeb8c6', 0.4),
      cat: S('#ba7517', 0.7), catD: S('#7a4c0f', 0.7),
      roof: S('#2b3647', 0.7, { transparent: true, opacity: 1, side: THREE.DoubleSide }),
      clear: S('#d9e6f2', 0.3, { transparent: true, opacity: 0.35 }),
    };

    this.buildHouse();
    this.buildRoom();
    this.buildDevices();
    this.buildFan();
    this.buildOutside();
    this.buildPeople();
    this.buildCat();
    this.buildOverlays();

    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(host); this.resize();
    this.replayIntro();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  // ------------------------------------------------------------------ helpers (Blender coordinates)
  mesh(geo, mat, parent = this.world, pos = [0, 0, 0], shadow = true) {
    const m = new THREE.Mesh(geo, mat); m.position.set(...pos);
    m.castShadow = shadow; m.receiveShadow = true; parent.add(m); return m;
  }
  box(size, pos, mat, parent = this.world, bottom = false) {
    const g = new THREE.BoxGeometry(...size); if (bottom) g.translate(0, 0, size[2] / 2);
    return this.mesh(g, mat, parent, pos);
  }
  cyl(r, h, pos, mat, parent = this.world, seg = 20) {
    const g = new THREE.CylinderGeometry(r, r, h, seg); g.rotateX(Math.PI / 2); return this.mesh(g, mat, parent, pos);
  }
  cone(r1, r2, h, pos, mat, parent = this.world, seg = 20) {   // r1 bottom, r2 top (Blender create_cone)
    const g = new THREE.CylinderGeometry(r2, r1, h, seg); g.rotateX(Math.PI / 2); return this.mesh(g, mat, parent, pos);
  }
  sphere(r, pos, mat, parent = this.world, scale = [1, 1, 1], seg = 20) {
    const m = this.mesh(new THREE.SphereGeometry(r, seg, Math.max(8, seg / 2)), mat, parent, pos); m.scale.set(...scale); return m;
  }
  capsule(r, len, mat, parent, pos = [0, 0, 0], scale = [1, 1, 1]) {   // hangs down from its origin
    const g = new THREE.CapsuleGeometry(r, Math.max(0.001, len - 2 * r), 6, 14);
    g.rotateX(Math.PI / 2); g.translate(0, 0, -len / 2); g.scale(scale[0], scale[1], 1);
    return this.mesh(g, mat, parent, pos);
  }
  group(parent, pos = [0, 0, 0]) { const g = new THREE.Group(); g.position.set(...pos); parent.add(g); return g; }
  v3(x, y, z) { return new THREE.Vector3(x, z, -y); }   // Blender -> three world
  v0(x, y, z) { return new THREE.Vector3(x, y, z); }    // Blender coordinates inside this.world

  // ------------------------------------------------------------------ house shell (port of build_scene.py)
  buildHouse() {
    const M = this.M;
    this.walls = []; this.wins = []; this.ext = [];
    this.box([90, 90, 0.2], [0, 0, -0.105], M.grass).castShadow = false;
    this.ext.push(this.box([1.4, 7.0, 0.04], [-2.1, -3.6, 0], M.path), this.box([2.6, 1.4, 0.12], [-2.1, -0.75, 0], M.path));
    this.box([9.9, 7.4, 0.12], [0.25, 3.5, -0.06], M.dark);
    this.box([5.3, 4.3, 0.12], [2.5, 2.0, -0.061], M.dark);
    this.box([this.W - T, this.D - T, 0.02], [this.W / 2, this.D / 2, 0.01], M.oak);
    this.box([4.5, 4.0, 0.02], [-2.25, 2.0, 0.005], M.tile);
    this.box([9.5, 3.0, 0.02], [0.25, 5.5, 0.005], M.tile);
    // every wall has its own fading material (latest Blender version: walls turn see-through instead of being cut down)
    const addWall = (size, pos, room = false) => {
      const mat = (room ? M.rwall : M.wall).clone(); mat.transparent = true;
      const m = this.box(size, pos, mat, this.world, true); m.castShadow = false;
      this.walls.push({ m, x: pos[0], y: pos[1], horiz: size[0] >= size[1] }); return m;
    };
    const wall = (a, b, room = false) => {
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]), horiz = Math.abs(b[1] - a[1]) < 1e-6;
      return addWall(horiz ? [L + T, T, WALL_H] : [T, L + T, WALL_H], [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0], room);
    };
    wall([-4.5, 0], [-2.6, 0]); wall([-1.6, 0], [-0.06, 0]); wall([0, 0], [5, 0], true); addWall([1.0, T, 0.5], [-2.1, 0, 2.1]);
    wall([5, 0], [5, 4], true); wall([5, 4.06], [5, 7]); wall([-4.5, 7], [5, 7]); wall([-4.5, 0], [-4.5, 7]);
    wall([0, 0], [0, 0.5], true); wall([0, 1.3], [0, 4], true); addWall([T, 0.8, 0.5], [0, 0.9, 2.1], true);
    wall([-4.5, 4], [-2.0, 4]); wall([-1.2, 4], [-0.06, 4]); wall([0, 4], [5, 4], true); addWall([0.8, T, 0.5], [-1.6, 4, 2.1]);
    wall([0, 4.06], [0, 5]); wall([0, 5.8], [0, 7]); addWall([T, 0.8, 0.5], [0, 5.4, 2.1]);
    const win = (x, y, w, axis, z0 = 1.0, h = 1.1) => {
      const parts = axis === 'x'
        ? [[[w, 0.02, h], [x, y, z0 + h / 2], M.glass], [[w + 0.12, 0.16, 0.06], [x, y, z0 + h], M.frame], [[w + 0.12, 0.2, 0.06], [x, y, z0], M.frame]]
        : [[[0.02, w, h], [x, y, z0 + h / 2], M.glass], [[0.16, w + 0.12, 0.06], [x, y, z0 + h], M.frame], [[0.2, w + 0.12, 0.06], [x, y, z0], M.frame]];
      for (const [s, p, m] of parts) this.wins.push(this.box(s, p, m));
    };
    win(-3.6, -0.07, 1.2, 'x'); win(5.07, 5.5, 1.2, 'y'); win(-2.5, 7.07, 1.4, 'x'); win(2.5, 7.07, 1.4, 'x');
    win(-4.57, 2.0, 1.4, 'y'); win(-4.57, 5.5, 1.2, 'y');
    this.wins.push(this.box([0.95, 0.05, 2.08], [-2.1, -0.02, 0], M.wood, this.world, true));
    // glass-room outline, so the monitored room keeps its shape when its walls are see-through
    const ol = [], rect = [[0, 0], [this.W, 0], [this.W, this.D], [0, this.D]];
    rect.forEach((p, i) => { const q = rect[(i + 1) % 4]; ol.push(this.v0(p[0], p[1], WALL_H), this.v0(q[0], q[1], WALL_H), this.v0(p[0], p[1], 0.03), this.v0(p[0], p[1], WALL_H)); });
    this.outline = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ol), new THREE.LineBasicMaterial({ color: '#bfdbff', transparent: true, opacity: 0.25 }));
    this.world.add(this.outline);
    // roof: two slopes + gables; lifts and fades when the camera flies in
    this.roof = this.group(this.world);
    const x0 = -4.85, x1 = 5.35, y0 = -0.35, y1 = 7.35, ym = 3.5, ez = WALL_H - 0.05, rz = 4.3;
    const tri = pts => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts.flat(), 3)); g.computeVertexNormals(); return g; };
    const A = [x0, y0, ez], B = [x1, y0, ez], C = [x1, ym, rz], D = [x0, ym, rz], E = [x0, y1, ez], F = [x1, y1, ez];
    this.mesh(tri([A, B, C, A, C, D, D, C, F, D, F, E]), M.roof, this.roof);
    for (const xx of [-4.5, 5.0]) this.mesh(tri([[xx, 0, WALL_H], [xx, 7, WALL_H], [xx, ym, rz - 0.12]]), M.roof, this.roof);
  }

  buildRoom() {
    const M = this.M;
    this.box([2.6, 1.7, 0.012], [2.5, 1.75, 0.026], M.rug);
    this.box([2.0, 0.75, 0.42], [2.4, 3.55, 0.21], M.sofa); this.box([2.0, 0.2, 0.45], [2.4, 3.84, 0.62], M.sofa);
    this.box([0.18, 0.75, 0.25], [1.49, 3.55, 0.54], M.sofa); this.box([0.18, 0.75, 0.25], [3.31, 3.55, 0.54], M.sofa);
    this.box([0.82, 0.6, 0.1], [1.98, 3.5, 0.46], M.sofa2); this.box([0.82, 0.6, 0.1], [2.82, 3.5, 0.46], M.sofa2);
    this.box([0.7, 0.7, 0.42], [0.62, 3.25, 0.21], M.sofa); this.box([0.7, 0.16, 0.45], [0.62, 3.6, 0.62], M.sofa);
    this.box([0.14, 0.7, 0.22], [0.24, 3.25, 0.52], M.sofa);
    this.cyl(0.16, 0.34, [0.38, 0.42, 0.17], M.pot); this.sphere(0.3, [0.38, 0.42, 0.62], M.plant, this.world, [1, 1, 1.3], 16);
    // other rooms (simple)
    this.box([2.2, 0.85, 0.45], [-2.6, 3.45, 0.225], M.sofa2); this.box([2.2, 0.2, 0.4], [-2.6, 3.8, 0.62], M.sofa2);
    this.box([1.8, 0.4, 0.45], [-2.6, 0.35, 0.225], M.wood); this.box([1.3, 0.06, 0.75], [-2.6, 0.35, 0.85], M.dark);
    this.box([2.4, 1.6, 0.012], [-2.6, 2.0, 0.02], M.rug); this.box([1.0, 0.6, 0.06], [-2.6, 2.1, 0.4], M.woodL);
    this.box([3.6, 0.6, 0.9], [-2.6, 6.65, 0.45], M.white); this.box([3.62, 0.62, 0.04], [-2.6, 6.65, 0.92], M.dark);
    this.box([1.4, 0.9, 0.05], [-2.4, 5.3, 0.74], M.woodL);
    for (const dx of [-0.6, 0.6]) for (const dy of [-0.35, 0.35]) this.box([0.05, 0.05, 0.72], [-2.4 + dx, 5.3 + dy, 0.36], M.wood);
    this.box([1.6, 2.0, 0.45], [2.8, 5.9, 0.225], M.wood); this.box([1.55, 1.95, 0.2], [2.8, 5.88, 0.55], M.bed);
    this.box([1.2, 0.35, 0.12], [2.8, 6.65, 0.7], M.white); this.box([1.2, 0.6, 2.0], [0.8, 6.6, 1.0], M.woodL);
  }

  buildDevices() {
    const M = this.M, [rx, ry] = this.L.router, [ex, ey] = this.L.esp32, [dx] = this.L.radar;
    // router on a console table
    this.box([0.4, 0.7, 0.04], [rx, ry, 0.72], M.woodL);
    for (const a of [-0.15, 0.15]) for (const b of [-0.3, 0.3]) this.box([0.04, 0.04, 0.7], [rx + a, ry + b, 0.35], M.wood);
    const router = this.group(this.world, [rx, ry, 0.74]);
    this.box([0.18, 0.28, 0.05], [0, 0, 0.03], M.white, router);
    [-0.11, 0, 0.11].forEach((o, i) => { const a = this.cyl(0.008, 0.2, [-0.07, o, 0.15], M.white, router, 8); a.rotation.y = i !== 1 ? -0.25 : 0; });
    this.routerLed = this.box([0.005, 0.12, 0.008], [0.092, 0, 0.035], M.led.clone(), router);
    // ESP32 on a small stand
    this.cyl(0.2, 0.03, [ex, ey, 0.7], M.woodL); this.cyl(0.025, 0.7, [ex, ey, 0.35], M.dark); this.cyl(0.16, 0.02, [ex, ey, 0.01], M.dark);
    const esp = this.group(this.world, [ex, ey, 0.72]);
    this.box([0.14, 0.22, 0.05], [0, 0, 0.025], M.clear, esp); this.box([0.1, 0.18, 0.008], [0, 0, 0.012], M.pcb, esp);
    this.box([0.05, 0.06, 0.008], [0, 0.03, 0.02], M.chip, esp); this.box([0.08, 0.02, 0.006], [0, 0.075, 0.02], M.dark, esp);
    this.box([0.01, 0.01, 0.006], [0.03, -0.06, 0.02], M.led, esp);
    // radars on the near wall. The engine models both at the centre of the near wall (layout_m), so they are drawn
    // side by side there (the Blender file had them 1.5 m apart).
    this.radars = { ld2410c: [dx - 0.2, 0.07, 0.9], ld2450: [dx + 0.2, 0.07, 0.9] };
    for (const [nm, accent] of [['ld2410c', M.teal], ['ld2450', M.purple]]) {
      const e = this.group(this.world, this.radars[nm]);
      this.box([0.2, 0.02, 0.12], [0, 0, 0], M.white, e); this.box([0.14, 0.012, 0.07], [0, 0.016, 0], M.pcbBlue, e);
      this.box([0.06, 0.008, 0.04], [0, 0.024, 0], M.chip, e); this.box([0.2, 0.022, 0.012], [0, 0, -0.066], accent, e);
    }
    // coverage fans on the floor (120 deg, clipped to the room)
    const fanPoly = (sx, rmax = 6) => {
      const s = new THREE.Shape(); s.moveTo(sx, 0.08);
      for (let i = 0; i <= 48; i++) {
        const a = (30 + 120 * i / 48) * Math.PI / 180, cx = Math.cos(a), cy = Math.sin(a); let t = rmax;
        if (cy > 1e-6) t = Math.min(t, (this.D - 0.02 - 0.08) / cy);
        if (cx > 1e-6) t = Math.min(t, (this.W - 0.06 - sx) / cx);
        if (cx < -1e-6) t = Math.min(t, (0.06 - sx) / cx);
        s.lineTo(sx + cx * t, 0.08 + cy * t);
      }
      return new THREE.ShapeGeometry(s);
    };
    const flat = (c, op) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: op, depthWrite: false });
    this.cone2410 = this.mesh(fanPoly(this.radars.ld2410c[0]), flat(COL.ld2410, 0.1), this.world, [0, 0, 0.035], false);
    this.cone2450 = this.mesh(fanPoly(this.radars.ld2450[0]), flat(COL.ld2450, 0.1), this.world, [0, 0, 0.04], false);
    const tint = new THREE.PlaneGeometry(this.W - 0.14, this.D - 0.14);
    this.tint = this.mesh(tint, flat('#ffffff', 0), this.world, [this.W / 2, this.D / 2, 0.03], false);
  }

  buildFan() {
    const M = this.M, [x, y] = this.L.fan;
    const f = this.fan = this.group(this.world, [x, y, 0]);
    f.rotation.z = Math.atan2(-(this.W / 2 - x), (this.D / 2 - y));
    this.cyl(0.18, 0.03, [0, 0, 0.015], M.fanD, f); this.cyl(0.02, 1.05, [0, 0, 0.55], M.fan, f, 10);
    const head = this.fanHead = this.group(f, [0, 0, 1.1]);
    this.sphere(0.07, [0, -0.06, 0], M.fanD, head, [1, 1.4, 1], 14);
    this.rotor = this.group(head, [0, 0.05, 0]);
    for (let i = 0; i < 3; i++) {
      const piv = this.group(this.rotor); piv.rotation.y = 2 * Math.PI * i / 3;
      const b = this.sphere(0.1, [0.11, 0, 0], M.fan, piv, [1, 0.12, 0.5], 16); b.rotation.x = 0.35;
    }
    this.sphere(0.035, [0, 0.01, 0], M.fanD, this.rotor, [1, 1, 1], 10);
    const g = this.mesh(new THREE.TorusGeometry(0.24, 0.008, 8, 48), M.fan, head, [0, 0.04, 0]); g.rotation.x = Math.PI / 2;
    this.fanSpeed = 0; this.fanOsc = 0;
  }

  buildOutside() {
    const M = this.M;
    for (const [x, y, s] of [[-7.5, -3, 1.2], [-8.5, 3.5, 1.4], [-7.2, 8.6, 1.1], [10.5, 1.0, 1.3], [8.6, 4.0, 1.0],
      [7.6, 9.0, 1.4], [1.5, 10.5, 1.2], [-3.0, 10.8, 1.0]]) {
      this.ext.push(this.cyl(0.12 * s, 1.2 * s, [x, y, 0.6 * s], M.trunk, this.world, 10),
        this.sphere(0.9 * s, [x, y, 1.9 * s], M.leaf, this.world, [1, 1, 1.15], 14));
    }
    for (const x of [-6.0, -5.2, -0.6]) this.ext.push(this.sphere(0.45, [x, x > -5 ? -1.0 : 1.0, 0.25], M.leaf, this.world, [1.3, 1, 0.75], 12));
  }

  // ------------------------------------------------------------------ people (faceless mannequins) and the cat
  person(i) {
    const M = this.M, m = M.person[i], p = {};
    p.root = this.group(this.world);
    p.pel = this.group(p.root, [0, 0, 0.95]);
    this.sphere(0.13, [0, 0, -0.02], m, p.pel, [1.3, 0.85, 0.8], 14);
    p.spine = this.group(p.pel, [0, 0, 0.04]);
    this.capsule(0.15, 0.56, m, p.spine, [0, 0, 0.58], [1.2, 0.78, 1]);
    p.neck = this.group(p.spine, [0, 0, 0.56]);
    this.cyl(0.045, 0.1, [0, 0, 0.04], M.joint, p.neck, 10);
    this.sphere(0.105, [0, 0, 0.18], m, p.neck, [0.92, 1, 1.15], 16);
    for (const [s, sx] of [['L', -1], ['R', 1]]) {
      const sh = p['sh' + s] = this.group(p.spine, [sx * 0.215, 0, 0.47]);
      this.sphere(0.06, [0, 0, 0], M.joint, sh, [1, 1, 1], 10); this.capsule(0.05, 0.3, m, sh);
      const el = p['el' + s] = this.group(sh, [0, 0, -0.29]);
      this.capsule(0.043, 0.27, m, el); this.sphere(0.048, [0, 0, -0.29], M.joint, el, [1, 1, 1], 10);
      const hp = p['hip' + s] = this.group(p.pel, [sx * 0.095, 0, -0.05]);
      this.capsule(0.072, 0.44, m, hp);
      const kn = p['kn' + s] = this.group(hp, [0, 0, -0.43]);
      this.sphere(0.058, [0, 0, 0], M.joint, kn, [1, 1, 1], 10); this.capsule(0.056, 0.42, m, kn);
      this.box([0.09, 0.22, 0.06], [0, 0.05, -0.43], M.joint, kn);
    }
    p.pose = {}; p.pos = null; p.yaw = 0; p.phase = i * 1.9; p.fallT = 0; p.idx = i;
    p.root.visible = false;
    return p;
  }
  buildPeople() { this.people = [0, 1, 2].map(i => this.person(i)); }
  // pose targets from the Blender runtime (pose_target)
  poseTarget(p, motion, t) {
    const P = { pz: 0.95, rz: 0, rx: 0, spine: 0, neck: 0, shL: 0.05, shR: 0.05, elL: 0.12, elR: 0.12, hipL: 0, hipR: 0, knL: -0.02, knR: -0.02 };
    if (motion === 'fall') {
      const f = ease(p.fallT / 0.9);
      return Object.assign(P, { rx: -Math.PI / 2 * f, rz: 0.12 * f, shL: 2.7 * f, shR: 2.5 * f, elL: 0.2, elR: 0.3, knL: -0.4 * f, knR: -0.2 * f, neck: 0.3 * f });
    }
    if (motion === 'walking') {
      const s = Math.sin(p.phase), co = Math.cos(p.phase);
      return Object.assign(P, { pz: 0.93 + 0.025 * Math.abs(co), spine: -0.06, hipL: 0.5 * s, hipR: -0.5 * s,
        knL: -0.15 - 0.85 * Math.max(0, co), knR: -0.15 - 0.85 * Math.max(0, -co), shL: -0.45 * s, shR: 0.45 * s, elL: 0.35, elR: 0.35 });
    }
    const breath = 0.02 * Math.sin(t * 1.7 + p.idx);
    if (motion === 'sitting') {
      if (p.seated) return Object.assign(P, { pz: 0.5, hipL: 1.5, hipR: 1.5, knL: -1.5, knR: -1.5, spine: 0.08 + breath, shL: 0.35, shR: 0.35, elL: 0.9, elR: 0.9 });
      return Object.assign(P, { pz: 0.2, hipL: 2.2, hipR: 2.2, knL: -2.5, knR: -2.5, spine: -0.05 + breath, shL: 0.6, shR: 0.6, elL: 0.7, elR: 0.7 });
    }
    return Object.assign(P, { spine: breath, shL: 0.05 + breath, shR: 0.05 + breath });
  }

  buildCat() {
    const M = this.M, c = this.cat = { root: this.group(this.world), pos: null, yaw: 0, phase: 0, speed: 0 };
    const rig = c.rig = this.group(c.root);
    this.sphere(0.11, [0, 0, 0.23], M.cat, rig, [0.95, 1.9, 0.9], 16);
    this.sphere(0.075, [0, 0.21, 0.33], M.cat, rig, [1, 0.95, 0.9], 14);
    this.sphere(0.03, [0, 0.27, 0.315], M.catD, rig, [1.2, 1, 0.8], 10);
    for (const sx of [-1, 1]) { const e = this.cone(0.028, 0.0, 0.06, [sx * 0.04, 0.21, 0.4], M.catD, rig, 4); e.rotation.y = sx * 0.2; }
    c.tail = this.group(rig, [0, -0.2, 0.26]); this.capsule(0.022, 0.3, M.catD, c.tail); c.tail.rotation.x = -2.4;
    c.legs = [];
    for (const [x, y, sg] of [[-0.055, 0.13, 1], [0.055, 0.13, -1], [-0.055, -0.13, -1], [0.055, -0.13, 1]]) {
      const lg = this.group(rig, [x, y, 0.2]); this.capsule(0.026, 0.2, M.cat, lg); c.legs.push([lg, sg]);
    }
    c.root.visible = false;
  }

  // ------------------------------------------------------------------ overlays: radar outputs, WiFi, system decision
  buildOverlays() {
    const flat = (c, op, clip = false) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: op, depthWrite: false,
      side: THREE.DoubleSide, clippingPlanes: clip ? this.roomClip : null });
    // LD2410C distance arc (unit radius, scaled per frame), clipped to the room
    this.arc = this.mesh(new THREE.RingGeometry(0.985, 1.0, 96, 1, Math.PI / 6, Math.PI * 2 / 3), flat(COL.ld2410, 0.95, true),
      this.world, [this.radars.ld2410c[0], 0, 0.045], false);
    // LD2450 track boxes
    this.trackBoxes = [];
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(0.6, 0.6, 1.85).translate(0, 0, 0.925));
    for (let i = 0; i < 3; i++) {
      const g = this.group(this.world); g.visible = false;
      g.add(new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: COL.ld2450, transparent: true, opacity: 0.95 })));
      const sq = this.mesh(new THREE.PlaneGeometry(0.6, 0.6), flat(COL.ld2450, 0.25), g, [0, 0, 0.05], false); sq.renderOrder = 2;
      g.userData.pos = null; this.trackBoxes.push(g);
    }
    // system decision markers (green, floating above each detected person)
    this.pins = [];
    for (let i = 0; i < 3; i++) {
      const g = this.group(this.world); g.visible = false;
      const m = new THREE.MeshBasicMaterial({ color: COL.green, transparent: true, opacity: 0.95, depthTest: false });
      const cone = this.mesh(new THREE.ConeGeometry(0.12, 0.28, 16).rotateX(-Math.PI / 2), m, g, [0, 0, 2.25], false); cone.renderOrder = 20;
      const ring = this.mesh(new THREE.RingGeometry(0.34, 0.42, 32), flat(COL.green, 0.85), g, [0, 0, 0.06], false); ring.renderOrder = 3;
      this.pins.push(g);
    }
    // WiFi: router -> ESP32 link (beads that ripple with the measured CSI variation), waves, echoes, multipath rays
    this.R = new THREE.Vector3(this.L.router[0], this.L.router[1], 0.9); this.E = new THREE.Vector3(this.L.esp32[0], this.L.esp32[1], 0.86);
    this.beads = [];
    const bm = new THREE.MeshBasicMaterial({ color: COL.wifi });
    for (let i = 0; i < 46; i++) { const b = this.mesh(new THREE.SphereGeometry(0.022, 8, 6), bm, this.world, [0, 0, 0], false); this.beads.push(b); }
    this.wavePool = [];
    for (let i = 0; i < 6; i++) {
      const m = this.mesh(new THREE.SphereGeometry(1, 40, 20), flat(COL.wifi, 0, true), this.world, [0, 0, 0], false);
      m.material.side = THREE.FrontSide; m.visible = false; this.wavePool.push({ m, t: 99, hit: new Set() });
    }
    this.nextWave = 0;
    this.echoes = [];
    for (let i = 0; i < 8; i++) {
      const m = this.mesh(new THREE.TorusGeometry(1, 0.025, 8, 40), flat('#7fb8f0', 0), this.world, [0, 0, 0], false);
      m.visible = false; this.echoes.push({ m, t: 99, size: 1 });
    }
    this.rays = [];
    for (let i = 0; i < 5; i++) {
      const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()]);
      const l = new THREE.Line(g, new THREE.LineDashedMaterial({ color: '#8cc7ff', dashSize: 0.12, gapSize: 0.1, transparent: true, opacity: 0.5 }));
      l.visible = false; this.world.add(l); this.rays.push(l);
    }
    // labels
    this.labels = {};
    const mk = (key, cls, text) => { const d = document.createElement('div'); d.className = 'lbl ' + cls; if (text) d.textContent = text; this.labelLayer.appendChild(d); this.labels[key] = d; };
    mk('router', 'dev', 'Router (WiFi TX)'); mk('esp32', 'dev', 'ESP32 (CSI RX)');
    mk('ld2410c', 'dev ld2410', 'LD2410C'); mk('ld2450', 'dev ld2450', 'LD2450');
    mk('fan', 'noise'); mk('cat', 'truth');
    for (let i = 0; i < 3; i++) { mk('p' + i, 'truth'); mk('t' + i, 'track p'); }
    mk('sys', 'sys');
  }

  // ------------------------------------------------------------------ camera (Blender view parameters)
  viewParams() {   // current camera as {loc, dist, yaw, tilt}
    const tg = this.controls.target, off = this.camera.position.clone().sub(tg);
    const bx = off.x, by = -off.z, bz = off.y, d = off.length();
    return { loc: [tg.x, -tg.z, tg.y], dist: d, tilt: Math.acos(clamp(bz / d, -1, 1)) * 180 / Math.PI, yaw: Math.atan2(bx, -by) * 180 / Math.PI };
  }
  applyView(v) {
    const T_ = v.tilt * Math.PI / 180, Y = v.yaw * Math.PI / 180;
    const off = [v.dist * Math.sin(T_) * Math.sin(Y), -v.dist * Math.sin(T_) * Math.cos(Y), v.dist * Math.cos(T_)];
    this.controls.target.copy(this.v3(...v.loc));
    this.camera.position.copy(this.v3(v.loc[0] + off[0], v.loc[1] + off[1], v.loc[2] + off[2]));
  }
  followLoc() {
    const p = this.people.find(x => x.root.visible);
    if (p) return [p.root.position.x, p.root.position.y, 0.8];
    if (this.cat.root.visible) return [this.cat.root.position.x, this.cat.root.position.y, 0.3];
    return [this.W / 2, this.D / 2, 0.6];
  }
  startTween(dst, dur, roof = null, cut = null, delay = 0) {
    const src = this.viewParams();
    const dy = ((dst.yaw - src.yaw + 540) % 360) - 180;
    this.tween = { src, dst: { ...dst, yaw: src.yaw + dy }, t: -delay, dur, r0: this.roofK, r1: roof == null ? this.roofK : roof, c0: this.cutK, c1: cut == null ? this.cutK : cut };
  }
  setView(name, dur = 1.2) {
    this.viewName = name;
    const v = { ...VIEWS[name] || VIEWS.house };
    if (name === 'follow') v.loc = this.followLoc();
    if (this.houseView && name !== 'outside') { this.houseView = false; return this.startTween(v, dur, 0, 0); }
    this.startTween(v, dur);
  }
  cycleView() { this.setView(VIEW_ORDER[(VIEW_ORDER.indexOf(this.viewName) + 1) % VIEW_ORDER.length]); return this.viewName; }
  toggleHouse() {   // roof on: the whole house from outside / back inside: roof off, walls facing the camera see-through
    this.houseView = !this.houseView; this.intro = null;
    if (this.houseView) { this.viewName = 'outside'; this.startTween({ ...VIEWS.outside, yaw: -40, dist: 26 }, 2.0, 1, 1); }
    else { this.viewName = 'house'; this.startTween(VIEWS.house, 2.0, 0, 0); }
    return this.houseView;
  }
  toggleWaves() { this.waves = !this.waves; return this.waves; }
  replayIntro() {   // outside the house, slow drift, then fly in while the roof lifts; then the near walls fade
    this.houseView = false; this.roofK = 1; this.cutK = 1; this.wallK = 0; this.insideT = 0; this.viewName = 'house';
    this.applyView({ ...VIEWS.outside, yaw: -48, dist: 34 }); this.controls.update();
    this.intro = { t: 0 };
    this.startTween(VIEWS.house, 5.5, 0, 0, 2.2);
  }
  skipIntro() { if (this.intro) { this.intro = null; this.tween = null; this.roofK = 0; this.cutK = 0; this.applyView(VIEWS.house); } }
  get introRunning() { return !!this.intro; }

  // ------------------------------------------------------------------ data in
  setLayer(name, on) { this.show[name] = on; }
  update(snap) { this.snap = snap; }
  resize() {
    const w = this.host.clientWidth || 800, h = this.host.clientHeight || 500;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------------ per frame
  frame() {
    const now = performance.now(), dt = Math.min(0.05, (now - this.lastT) / 1000); this.lastT = now;
    this.t += dt; const t = this.t;
    const S = this.snap, truth = S && S.alive && S.alive.engine ? S.truth : null;
    const result = S && S.alive && S.alive.inference ? S.result : null;

    // ---------------- camera, roof, cut walls
    if (this.intro) {
      this.intro.t += dt;
      if (this.tween && this.tween.t < 0) {   // slow drift around the house before diving in
        const v = this.viewParams(); v.yaw += dt * 6; v.dist -= dt * 1.5; this.applyView(v); this.tween.src = this.viewParams();
      }
      if (this.intro.t > 8.2) this.intro = null;
    }
    const tw = this.tween;
    if (tw) {
      tw.t += dt;
      if (tw.t >= 0) {
        const k = ease(tw.t / tw.dur), a = tw.src, b = tw.dst;
        const v = { loc: a.loc.map((x, i) => lerp(x, b.loc[i], k)), dist: lerp(a.dist, b.dist, k), yaw: lerp(a.yaw, b.yaw, k), tilt: lerp(a.tilt, b.tilt, k) };
        if (this.viewName === 'follow') { const e = this.followLoc(); v.loc = v.loc.map((x, i) => lerp(x, e[i], k)); }
        this.applyView(v);
        this.roofK = lerp(tw.r0, tw.r1, ease(tw.t / tw.dur / 0.55));
        this.cutK = lerp(tw.c0, tw.c1, ease((tw.t / tw.dur - 0.25) / 0.5));
        if (tw.t >= tw.dur) this.tween = null;
      }
    } else if (this.viewName === 'follow') {
      const e = this.followLoc(), tg = this.controls.target, n = this.v3(...e), k = Math.min(1, dt * 4);
      const d = n.clone().sub(tg).multiplyScalar(k); tg.add(d); this.camera.position.add(d);
    }
    this.controls.update();
    this.roof.position.z = 3.5 * (1 - this.roofK);
    this.M.roof.opacity = clamp(this.roofK * 1.6 - 0.3, 0, 1); this.roof.visible = this.roofK > 0.02;
    this.M.roof.depthWrite = this.M.roof.opacity > 0.98;
    const interior = this.cutK < 0.5;
    for (const o of this.wins) o.visible = !interior;   // inside: windows, garden and path go away
    for (const o of this.ext) o.visible = !interior;
    // 2.5 s after arriving inside, outer walls facing the camera turn see-through and inner walls glass-like
    if (interior && !this.tween) this.insideT += dt; else if (!interior) this.insideT = 0;
    const wantK = interior && this.insideT > 2.5 ? 1 : 0;
    this.wallK = clamp(this.wallK + (wantK > this.wallK ? dt / 1.0 : -dt / 0.6), 0, 1);
    const camX = this.camera.position.x, camY = -this.camera.position.z, kw = Math.min(1, dt * 6);
    for (const w of this.walls) {
      let a = 1;
      if (this.wallK > 0) {
        const outer = w.horiz ? (Math.abs(w.y) < 0.1 || Math.abs(w.y - 7) < 0.1) : (Math.abs(w.x + 4.5) < 0.1 || Math.abs(w.x - 5) < 0.1);
        if (outer) {
          const nx = w.horiz ? 0 : (w.x > 0.25 ? 1 : -1), ny = w.horiz ? (w.y > 3.5 ? 1 : -1) : 0;
          const vx = camX - w.x, vy = camY - w.y, ln = Math.hypot(vx, vy) || 1;
          if ((nx * vx + ny * vy) / ln > -0.2) a = lerp(1, 0.08, this.wallK);
        } else a = lerp(1, 0.3, this.wallK);
      }
      const m = w.m.material; m.opacity = lerp(m.opacity, a, kw); m.depthWrite = m.opacity > 0.97;
    }
    this.outline.material.opacity = 0.25 + 0.45 * this.wallK;

    // ---------------- ground truth: people, cat, fan
    const pos = truth ? truth.positions_m || [] : [], motion = truth ? truth.motion : null;
    this.people.forEach((p, i) => {
      const on = this.show.truth && i < pos.length;
      p.root.visible = on;
      if (!on) { p.pos = null; p.fallT = 0; return; }
      const [tx, ty] = pos[i];
      if (!p.pos) { p.pos = [tx, ty]; p.pose = {}; }
      const k = 1 - Math.exp(-dt / 0.9), ox = p.pos[0], oy = p.pos[1];
      p.pos[0] += (tx - ox) * k; p.pos[1] += (ty - oy) * k;
      const vx = (p.pos[0] - ox) / Math.max(dt, 1e-3), vy = (p.pos[1] - oy) / Math.max(dt, 1e-3), spd = Math.hypot(vx, vy);
      if (spd > 0.08) {
        const want = Math.atan2(vy, vx) - Math.PI / 2, d = ((want - p.yaw + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
        p.yaw += d * Math.min(1, dt * 6);
      }
      p.seated = motion === 'sitting' && SEATS.some(s => Math.hypot(s[0] - p.pos[0], s[1] - p.pos[1]) < 0.5);
      if (motion === 'walking') p.phase += dt * Math.max(0.7, spd) * 5.4;
      p.fallT = motion === 'fall' ? p.fallT + dt : 0;
      const tgt = this.poseTarget(p, motion, t), kk = motion === 'fall' ? 1 : Math.min(1, dt * 12);
      for (const key in tgt) p.pose[key] = lerp(p.pose[key] ?? tgt[key], tgt[key], kk);
      const P = p.pose;
      // a fall tips the body forward from the feet; shift it back so the body is centred on the person's position
      const back = motion === 'fall' ? 0.85 * ease(p.fallT / 0.9) : 0;
      p.root.position.set(p.pos[0] - back * -Math.sin(p.yaw), p.pos[1] - back * Math.cos(p.yaw), P.rz); setRot(p.root, [P.rx, 0, p.yaw]);
      p.pel.position.z = P.pz;
      for (const j of ['spine', 'neck', 'shL', 'shR', 'elL', 'elR', 'hipL', 'hipR', 'knL', 'knR']) p[j].rotation.x = P[j];
    });
    const c = this.cat, cp = truth && truth.cat ? truth.cat_position_m : null, catOn = this.show.truth && !!cp;
    c.root.visible = catOn;
    if (catOn) {
      if (!c.pos) c.pos = [...cp];
      const k = 1 - Math.exp(-dt / 0.6), ox = c.pos[0], oy = c.pos[1];
      c.pos[0] += (cp[0] - ox) * k; c.pos[1] += (cp[1] - oy) * k;
      const vx = (c.pos[0] - ox) / Math.max(dt, 1e-3), vy = (c.pos[1] - oy) / Math.max(dt, 1e-3);
      c.speed = lerp(c.speed, Math.hypot(vx, vy), Math.min(1, dt * 5));
      if (c.speed > 0.08) { const want = Math.atan2(vy, vx) - Math.PI / 2, d = ((want - c.yaw + 3 * Math.PI) % (2 * Math.PI)) - Math.PI; c.yaw += d * Math.min(1, dt * 8); }
      const moving = c.speed > 0.15;
      if (moving) c.phase += dt * c.speed * 9 + dt * 4;
      const s = moving ? Math.sin(c.phase) : 0;
      for (const [lg, sg] of c.legs) lg.rotation.x = 0.6 * s * sg;
      const sit = moving ? 0 : 1;
      c.rig.rotation.x = lerp(c.rig.rotation.x, 0.32 * sit, Math.min(1, dt * 6));
      c.rig.position.z = lerp(c.rig.position.z, -0.04 * sit, Math.min(1, dt * 6));
      c.tail.rotation.y = 0.35 * Math.sin(t * (moving ? 5 : 1.5));
      c.root.position.set(c.pos[0], c.pos[1], 0); c.root.rotation.z = c.yaw;
    } else c.pos = null;
    const fanOn = !!(truth && truth.fan);
    this.fanSpeed = lerp(this.fanSpeed, fanOn ? 22 : 0, Math.min(1, dt * (fanOn ? 1.2 : 0.5)));
    this.rotor.rotation.y += this.fanSpeed * dt;
    if (fanOn) { this.fanOsc += dt * 0.6; this.fanHead.rotation.z = 0.45 * Math.sin(this.fanOsc); }

    // ---------------- radar outputs
    const ld = S && S.ld2410c, l50 = S && S.ld2450, radarOn = interior && !!S;
    const ldDet = !!(ld && ld.presence);
    this.radarPulse = Math.max(0, this.radarPulse - dt * 1.2);
    if (ldDet && this.radarPulse <= 0) this.radarPulse = 1;
    this.cone2410.visible = this.cone2450.visible = radarOn;
    this.cone2410.material.opacity = (this.show.ld2410c ? 0.10 : 0.05) + (this.show.ld2410c && ldDet ? 0.16 * this.radarPulse : 0);
    const tg = (radarOn && this.show.tracks && l50 && l50.targets) || [];
    this.cone2450.material.opacity = (this.show.tracks ? 0.10 : 0.05) + 0.04 * tg.length;
    const arcOn = radarOn && this.show.ld2410c && ldDet && ld.distance_cm > 0;
    this.arc.visible = arcOn;
    if (arcOn) { const r = ld.distance_cm / 100; this.arc.scale.set(r, r, 1); }
    const trackPts = [];
    this.trackBoxes.forEach((g, i) => {
      const tr = tg[i]; g.visible = !!tr;
      if (!tr) { g.userData.pos = null; return; }
      const x = this.L.radar[0] + tr.x_mm / 1000, y = this.L.radar[1] + tr.y_mm / 1000;
      if (!g.userData.pos) g.userData.pos = [x, y];
      const k = Math.min(1, dt * 8); g.userData.pos[0] = lerp(g.userData.pos[0], x, k); g.userData.pos[1] = lerp(g.userData.pos[1], y, k);
      g.position.set(g.userData.pos[0], g.userData.pos[1], 0); trackPts.push(g.userData.pos);
    });

    // ---------------- system decision (models + fusion), never the ground truth
    const sysOn = interior && this.show.system && result;
    const pres = sysOn && result.presence, intr = sysOn && result.intrusion;
    const tc = intr ? COL.red : COL.amber, ta = intr ? 0.2 + 0.05 * Math.sin(t * 3) : pres ? 0.18 : 0;
    this.tint.material.color.lerp(new THREE.Color(tc), Math.min(1, dt * 4));
    this.tint.material.opacity = lerp(this.tint.material.opacity, ta, Math.min(1, dt * 4));
    this.tint.visible = interior;
    const n = intr ? Math.min(3, result.person_count || 0) : 0;
    this.pins.forEach((g, i) => {
      g.visible = i < n;
      if (i >= n) return;
      const p = trackPts[i] || [this.W / 2 + (i - (n - 1) / 2) * 0.7, this.D / 2];   // WiFi gives no position: room centre
      g.position.set(p[0], p[1], 0); g.userData.located = !!trackPts[i];
      g.children[0].position.z = 2.25 + 0.06 * Math.sin(t * 4 + i);
    });

    // ---------------- WiFi
    const rate = S && S.csi ? S.csi.rate_hz || 0 : 0, csiOn = interior && this.show.csi && rate > 5;
    const act = S && S.csi && S.csi.activity != null ? S.csi.activity : 0;
    const want = csiOn ? 0.004 + 0.13 * clamp((act - 0.035) / 0.2, 0, 1) : 0;
    this.linkAmp = lerp(this.linkAmp, want, 0.08);
    const n0 = this.beads.length;
    this.beads.forEach((b, i) => {
      b.visible = csiOn; if (!csiOn) return;
      const s = i / (n0 - 1), env = Math.sin(Math.PI * s);
      b.position.lerpVectors(this.R, this.E, s);
      b.position.z += this.linkAmp * Math.sin(2 * Math.PI * (s * 6 - t * 1.6)) * env;
      b.position.y += 0.6 * this.linkAmp * Math.sin(2 * Math.PI * (s * 4 + t * 1.1)) * env;
    });
    const refl = [];
    if (this.show.truth) {
      this.people.forEach((p, i) => { if (p.root.visible) refl.push(['p' + i, p.pos[0], p.pos[1], motion === 'sitting' ? 0.8 : motion === 'fall' ? 0.25 : 1.15, 1]); });
      if (c.root.visible) refl.push(['cat', c.pos[0], c.pos[1], 0.25, 0.5]);
      if (fanOn) refl.push(['fan', this.L.fan[0], this.L.fan[1], 1.1, 0.6]);
    }
    if (csiOn && this.waves && t > this.nextWave) {
      this.nextWave = t + 0.75;
      const w = this.wavePool.find(x => x.t >= 2.8) || this.wavePool[0]; w.t = 0; w.hit = new Set();
    }
    for (const w of this.wavePool) {
      if (w.t >= 2.8 || !csiOn) { w.m.visible = false; w.t = Math.max(w.t, 2.8); continue; }
      w.t += dt; const r = Math.max(0.05, 5 * w.t / 2.8);
      w.m.visible = true; w.m.position.copy(this.R); w.m.scale.set(r, r, r);
      w.m.material.opacity = 0.16 * Math.pow(1 - w.t / 2.8, 1.3);
      for (const [key, x, y, z, size] of refl) {
        const d = Math.hypot(x - this.R.x, y - this.R.y, z - this.R.z);
        if (!w.hit.has(key) && Math.abs(d - r) < 0.18) {
          w.hit.add(key);
          const e = this.echoes.find(q => q.t >= 0.9) || this.echoes[0]; Object.assign(e, { t: 0, size }); e.m.position.set(x, y, z);
        }
      }
    }
    for (const e of this.echoes) {
      if (e.t >= 0.9 || !csiOn) { e.m.visible = false; e.t = 0.9; continue; }
      e.t += dt; const r = 0.15 + 0.9 * e.size * e.t / 0.9;
      e.m.visible = true; e.m.scale.set(r, r, r); e.m.material.opacity = 0.85 * (1 - e.t / 0.9);
    }
    this.rays.forEach((l, i) => {
      const q = refl[i]; l.visible = !!(csiOn && q);
      if (!l.visible) return;
      const P = l.geometry.attributes.position;
      P.setXYZ(0, this.R.x, this.R.y, this.R.z); P.setXYZ(1, q[1], q[2], q[3]); P.setXYZ(2, this.E.x, this.E.y, this.E.z);
      P.needsUpdate = true; l.computeLineDistances(); l.material.opacity = 0.3 + 0.25 * (0.5 + 0.5 * Math.sin(t * 3 + i));
    });
    this.routerLed.material.emissiveIntensity = (Math.floor(t * 6) % 3) && rate > 5 ? 3 : 0.3;

    // ---------------- labels
    const show = this.show.labels && !this.intro;
    const place = (key, v3, html, visible = true) => {
      const el = this.labels[key];
      if (!show || !visible) { el.style.display = 'none'; return; }
      const p = v3.clone().project(this.camera);
      if (p.z > 1 || p.z < -1) { el.style.display = 'none'; return; }
      el.style.display = 'block';
      if (html != null && el._h !== html) { el.innerHTML = html; el._h = html; }
      el.style.transform = `translate(-50%,-100%) translate(${(p.x + 1) / 2 * this.host.clientWidth}px,${(1 - p.y) / 2 * this.host.clientHeight}px)`;
    };
    place('router', this.v3(this.R.x, this.R.y, 1.25), null, interior);
    place('esp32', this.v3(this.E.x, this.E.y, 1.15), null, interior);
    const r1 = this.radars.ld2410c, r2 = this.radars.ld2450;
    place('ld2410c', this.v3(r1[0] - 0.25, r1[1], r1[2] - 0.15), `LD2410C${ldDet ? ' · <b>' + (ld.distance_cm / 100).toFixed(1) + ' m</b>' : ''}`, interior);
    place('ld2450', this.v3(r2[0] + 0.25, r2[1], r2[2] - 0.15), `LD2450 · <b>${tg.length}</b> ${tg.length === 1 ? 'target' : 'targets'}`, interior);
    place('fan', this.v3(this.L.fan[0], this.L.fan[1], 1.55), `Fan · <b>${fanOn ? 'ON' : 'off'}</b>`, interior);
    const MOT = { walking: 'walking', standing: 'standing', sitting: 'sitting', fall: 'fallen' };
    this.people.forEach((p, i) => place('p' + i, this.v3(p.root.position.x, p.root.position.y, motion === 'fall' ? 0.6 : 2.0),
      `<i>truth</i> P${i + 1} · ${MOT[motion] || motion || ''}`, p.root.visible && interior));
    place('cat', this.v3(c.root.position.x, c.root.position.y, 0.55), '<i>truth</i> cat', c.root.visible && interior);
    this.trackBoxes.forEach((g, i) => place('t' + i, this.v3(g.position.x, g.position.y, 0.12), `T${i + 1}`, g.visible));
    if (sysOn && pres) {
      const msg = intr ? 'INTRUSION' : 'Possible person · confirming';
      const where = intr && n && !this.pins[0].userData.located ? '<br><small>WiFi gives no position: marker at the room centre</small>' : '';
      place('sys', this.v3(this.W / 2, this.D, 2.35), `<i>system</i> ${msg}<br><b>${result.person_count} ${result.person_count === 1 ? 'person' : 'people'}${result.motion ? ' · ' + result.motion : ''}</b> · conf ${Number(result.confidence).toFixed(2)}${where}`);
      this.labels.sys.classList.toggle('pending', !intr);
    } else place('sys', new THREE.Vector3(), '', false);

    this.renderer.render(this.scene, this.camera);
  }
}
House3D.LAYERS = LAYERS;
window.House3D = House3D;
if (window.__r3dReady) window.__r3dReady(House3D);
