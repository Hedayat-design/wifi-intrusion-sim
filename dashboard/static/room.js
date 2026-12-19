/*
 * Room view: top-down canvas of the virtual room (no charts).
 *
 * Small interface, so another renderer (for example a 3D scene) can replace it later:
 *   const view = new RoomView(canvas, tooltipElement, config);   // config from /api/config
 *   view.update(snapshot);                                       // every snapshot from /api/stream
 *   view.setLayer(name, on);                                     // truth | tracks | ld2410c | rings | csi
 *
 * Everything drawn comes from the snapshot: sim/truth (people, cat, fan), sensors/ld2450 targets,
 * sensors/ld2410c distance and the CSI packet rate. Nothing is generated here. Ground-truth positions
 * arrive once a second and are interpolated between updates so movement looks smooth.
 */
(function () {
  'use strict';
  const C = {
    floor: '#0b1622', grid: '#12202e', gridMajor: '#1a2b3d', axis: '#4b5d73', wall: '#5f7590',
    person: '#3ecf8e', personDark: '#0b2a1f', cat: '#ff9f43', track: '#ffd24a', ld2410c: '#a98bff',
    csi: '#3fd0e0', bad: '#ff5d6c', device: '#15263a', text: '#c9d6e5', muted: '#7d8ea4', fan: '#9fb0c4',
  };
  const LAYERS = ['truth', 'tracks', 'ld2410c', 'rings', 'csi'];

  class RoomView {
    constructor(canvas, tip, cfg) {
      this.c = canvas; this.g = canvas.getContext('2d'); this.tip = tip;
      this.W = cfg.room.width_m; this.D = cfg.room.depth_m;
      const L = cfg.room.layout_m || {};
      this.L = {
        router: L.router || [0.3, this.D / 2], esp32: L.esp32 || [this.W - 0.3, this.D / 2],
        ld2410c: L.ld2410c || [this.W / 2, 0], ld2450: L.ld2450 || [this.W / 2, 0], fan: L.fan || [this.W - 0.5, this.D - 0.5],
      };
      this.rm = cfg.radar_model || {};
      this.layers = Object.fromEntries(LAYERS.map(k => [k, true]));
      this.people = []; this.cat = null; this.tracks = []; this.ld = null; this.fan = false;
      this.csi = { rate_hz: 0 }; this.truthTs = null; this.interval = 1000; this.speed = 1; this.preset = null;
      this.fanAngle = 0; this.csiPhase = 0; this.hits = []; this.mouse = null; this.paused = false;
      this.resize();
      new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
      canvas.addEventListener('mousemove', e => {
        const r = canvas.getBoundingClientRect();
        this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      });
      canvas.addEventListener('mouseleave', () => { this.mouse = null; this.tip.style.display = 'none'; });
      this.last = performance.now();
      requestAnimationFrame(t => this.frame(t));
    }

    setLayer(name, on) { this.layers[name] = on; }

    // ------------------------------------------------------------ geometry
    resize() {
      const w = this.c.parentElement.clientWidth || 800, m = 38, maxH = 540;
      const s = Math.min((w - 2 * m) / this.W, (maxH - 2 * m) / this.D);
      this.s = s; this.m = m; this.ox = (w - this.W * s) / 2;
      this.cssW = w; this.cssH = Math.round(this.D * s + 2 * m);
      const dpr = window.devicePixelRatio || 1;
      this.c.width = Math.round(w * dpr); this.c.height = Math.round(this.cssH * dpr);
      this.c.style.height = this.cssH + 'px';
      this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    X(x) { return this.ox + x * this.s; }
    Y(y) { return this.m + (this.D - y) * this.s; }   // y = 0 is the near wall (radars), drawn at the bottom

    // ------------------------------------------------------------ data in
    update(snap) {
      const t = snap.truth, now = performance.now();
      const st = snap.status || {};
      this.paused = !!st.paused; this.speed = st.speed || 1;
      if (!t) { this.people = []; this.cat = null; }
      else if (t.ts !== this.truthTs) {
        if (this.truthTs != null) this.interval = Math.min(2000, Math.max(200, (t.ts - this.truthTs) * 1000));
        const pos = t.positions_m || [];
        const sceneChanged = pos.length !== this.people.length || t.preset !== this.preset;
        const maxJump = 1.5 * this.speed + 0.4;
        this.people = pos.map((p, i) => {
          const o = this.people[i];
          if (!o || sceneChanged || Math.hypot(p[0] - o.cur[0], p[1] - o.cur[1]) > maxJump)
            return { from: p.slice(), to: p.slice(), cur: p.slice(), t0: now, trail: [], heading: -Math.PI / 2 };
          return { from: o.cur.slice(), to: p.slice(), cur: o.cur.slice(), t0: now, trail: o.trail, heading: o.heading, lastTrail: o.lastTrail };
        });
        if (t.cat_position_m) {
          const p = t.cat_position_m, o = this.cat;
          this.cat = o && Math.hypot(p[0] - o.cur[0], p[1] - o.cur[1]) < 2.5 * this.speed + 0.4
            ? { from: o.cur.slice(), to: p.slice(), cur: o.cur.slice(), t0: now }
            : { from: p.slice(), to: p.slice(), cur: p.slice(), t0: now };
        } else this.cat = null;
        this.truthTs = t.ts; this.preset = t.preset; this.motion = t.motion; this.fan = !!t.fan;
      }
      const age = snap.age_s || {};
      const fresh = k => snap[k] && age[k] != null && age[k] < 1.5;
      const r = this.L.ld2450;
      this.tracks = fresh('ld2450') ? (snap.ld2450.targets || []).map((tg, i) => ({
        i: i + 1, x: r[0] + tg.x_mm / 1000, y: r[1] + tg.y_mm / 1000, speed: tg.speed_cms, raw: tg,
      })) : [];
      this.ld = fresh('ld2410c') ? snap.ld2410c : null;
      this.csi = snap.csi || { rate_hz: 0 };
      this.csiBad = !!(st.csi_synthetic || this.csi.source === 'synthetic');
      this.csiFile = st.csi_file;
    }

    // ------------------------------------------------------------ animation
    frame(t) {
      const dt = Math.min(0.1, (t - this.last) / 1000); this.last = t;
      for (const p of this.people) {
        const k = Math.min(1, (t - p.t0) / this.interval);
        const nx = p.from[0] + (p.to[0] - p.from[0]) * k, ny = p.from[1] + (p.to[1] - p.from[1]) * k;
        const dx = nx - p.cur[0], dy = ny - p.cur[1];
        if (Math.hypot(dx, dy) > 0.001) p.heading = Math.atan2(dy, dx);
        p.cur = [nx, ny];
        if (!p.lastTrail || t - p.lastTrail > 120) {
          const lt = p.trail[p.trail.length - 1];
          if (!lt || Math.hypot(lt[0] - nx, lt[1] - ny) > 0.02) { p.trail.push([nx, ny]); if (p.trail.length > 28) p.trail.shift(); }
          p.lastTrail = t;
        }
      }
      if (this.cat) {
        const c = this.cat, k = Math.min(1, (t - c.t0) / this.interval);
        c.cur = [c.from[0] + (c.to[0] - c.from[0]) * k, c.from[1] + (c.to[1] - c.from[1]) * k];
      }
      if (this.fan && !this.paused) this.fanAngle += dt * 10;
      if (this.csi.rate_hz > 0) this.csiPhase = (this.csiPhase + dt * 0.55) % 1;
      this.draw();
      this.hover();
      requestAnimationFrame(tt => this.frame(tt));
    }

    // ------------------------------------------------------------ drawing
    draw() {
      const g = this.g, W = this.W, D = this.D, s = this.s;
      this.hits = [];
      g.clearRect(0, 0, this.cssW, this.cssH);

      // floor + grid (0.5 m minor, 1 m major)
      g.fillStyle = C.floor; g.fillRect(this.X(0), this.Y(D), W * s, D * s);
      g.lineWidth = 1;
      for (let x = 0; x <= W + 1e-6; x += 0.5) {
        g.strokeStyle = x % 1 === 0 ? C.gridMajor : C.grid;
        g.beginPath(); g.moveTo(this.X(x) + .5, this.Y(D)); g.lineTo(this.X(x) + .5, this.Y(0)); g.stroke();
      }
      for (let y = 0; y <= D + 1e-6; y += 0.5) {
        g.strokeStyle = y % 1 === 0 ? C.gridMajor : C.grid;
        g.beginPath(); g.moveTo(this.X(0), this.Y(y) + .5); g.lineTo(this.X(W), this.Y(y) + .5); g.stroke();
      }
      g.fillStyle = C.axis; g.font = '10px ui-monospace, Consolas, monospace'; g.textAlign = 'center';
      for (let x = 0; x <= W; x++) g.fillText(x + ' m', this.X(x), this.Y(D) - 8);
      g.textAlign = 'right';
      for (let y = 1; y <= D; y++) g.fillText(y + ' m', this.X(0) - 6, this.Y(y) + 3);

      g.save();
      g.beginPath(); g.rect(this.X(0), this.Y(D), W * s, D * s); g.clip();

      // radar range rings (from the LD2450 position)
      if (this.layers.rings) {
        const [rx, ry] = this.L.ld2450;
        g.setLineDash([3, 6]); g.strokeStyle = 'rgba(255,210,74,.16)'; g.lineWidth = 1;
        for (let r = 1; r <= 6; r++) { g.beginPath(); g.arc(this.X(rx), this.Y(ry), r * s, Math.PI, 2 * Math.PI); g.stroke(); }
        g.setLineDash([]);
        g.fillStyle = 'rgba(255,210,74,.35)'; g.font = '9.5px ui-monospace, Consolas, monospace'; g.textAlign = 'left';
        for (let r = 1; r <= Math.min(4, D); r++) g.fillText(r + ' m', this.X(rx) + 4, this.Y(ry + r) + 11);
      }

      // WiFi CSI link (router -> ESP32), packets move while CSI is arriving
      if (this.layers.csi) this.drawCsi(g);

      // LD2410C distance arc
      if (this.layers.ld2410c && this.ld && this.ld.presence) {
        const [rx, ry] = this.L.ld2410c, d = this.ld.distance_cm / 100;
        g.strokeStyle = 'rgba(169,139,255,.22)'; g.lineWidth = Math.max(6, 0.3 * s);
        g.beginPath(); g.arc(this.X(rx), this.Y(ry), d * s, Math.PI, 2 * Math.PI); g.stroke();
        g.strokeStyle = C.ld2410c; g.lineWidth = 1.5;
        g.beginPath(); g.arc(this.X(rx), this.Y(ry), d * s, Math.PI, 2 * Math.PI); g.stroke();
        const ax = this.X(rx) - d * s * Math.cos(Math.PI / 3), ay = this.Y(ry) - d * s * Math.sin(Math.PI / 3);
        g.fillStyle = C.ld2410c; g.font = '600 11px Inter, Segoe UI, sans-serif'; g.textAlign = 'right';
        g.fillText('LD2410C ' + d.toFixed(2) + ' m', ax - 6, ay);
        this.hits.push({ x: ax, y: ay, r: 18, title: 'LD2410C reading (radar output)', lines: [
          'Presence: yes · ' + (this.ld.moving ? 'moving' : 'still') + ' target',
          'Distance to nearest target: ' + d.toFixed(2) + ' m',
          'The arc shows that distance from the radar (the LD2410C has no angle).'] });
      }

      this.drawFan(g);

      // ground truth: trails, people, cat
      if (this.layers.truth) {
        for (const p of this.people) {
          if (p.trail.length < 2) continue;
          for (let i = 1; i < p.trail.length; i++) {
            g.strokeStyle = `rgba(62,207,142,${0.05 + 0.4 * i / p.trail.length})`; g.lineWidth = 2;
            g.beginPath(); g.moveTo(this.X(p.trail[i - 1][0]), this.Y(p.trail[i - 1][1]));
            g.lineTo(this.X(p.trail[i][0]), this.Y(p.trail[i][1])); g.stroke();
          }
        }
        this.people.forEach((p, i) => this.drawPerson(g, p, i));
        if (this.cat) this.drawCat(g, this.cat);
      }

      // LD2450 tracks (radar output)
      if (this.layers.tracks) for (const tr of this.tracks) this.drawTrack(g, tr);
      g.restore();

      // walls
      g.strokeStyle = C.wall; g.lineWidth = 4; g.lineJoin = 'round';
      g.strokeRect(this.X(0), this.Y(D), W * s, D * s);
      g.fillStyle = C.muted; g.font = '10.5px Inter, Segoe UI, sans-serif'; g.textAlign = 'center';
      g.fillText('near wall', this.X(W / 2), this.Y(0) + 32);

      this.drawDevices(g);
    }

    drawCsi(g) {
      const [ax, ay] = this.L.router, [bx, by] = this.L.esp32;
      const x1 = this.X(ax), y1 = this.Y(ay), x2 = this.X(bx), y2 = this.Y(by);
      const on = this.csi.rate_hz > 0, col = this.csiBad ? C.bad : C.csi;
      g.setLineDash([6, 7]); g.lineWidth = 1.5;
      g.strokeStyle = on ? (this.csiBad ? 'rgba(255,93,108,.5)' : 'rgba(63,208,224,.42)') : 'rgba(125,142,164,.25)';
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
      if (on) {
        for (let k = 0; k < 6; k++) {
          const f = (this.csiPhase + k / 6) % 1;
          g.fillStyle = col; g.globalAlpha = 0.25 + 0.75 * Math.sin(Math.PI * f);
          g.beginPath(); g.arc(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f, 2.6, 0, 7); g.fill();
        }
        g.globalAlpha = 1;
      }
      g.fillStyle = on ? col : C.muted; g.font = '600 10.5px Inter, Segoe UI, sans-serif'; g.textAlign = 'center';
      const label = on ? `WiFi CSI · ${this.csi.rate_hz} pkt/s${this.csiBad ? ' · SYNTHETIC' : ''}` : 'WiFi CSI · no packets';
      g.fillText(label, (x1 + x2) / 2, (y1 + y2) / 2 - 8);
    }

    drawFan(g) {
      const [fx, fy] = this.L.fan, x = this.X(fx), y = this.Y(fy), r = Math.max(13, 0.24 * this.s);
      g.save(); g.translate(x, y);
      g.globalAlpha = this.fan ? 1 : 0.35;
      g.strokeStyle = this.fan ? C.fan : C.muted; g.lineWidth = 1.2;
      g.beginPath(); g.arc(0, 0, r, 0, 7); g.stroke();
      g.rotate(this.fanAngle);
      g.fillStyle = this.fan ? 'rgba(159,176,196,.55)' : 'rgba(125,142,164,.4)';
      for (let k = 0; k < 3; k++) {
        g.rotate(2 * Math.PI / 3);
        g.beginPath(); g.ellipse(0, -r * 0.5, r * 0.2, r * 0.45, 0, 0, 7); g.fill();
      }
      g.fillStyle = C.fan; g.beginPath(); g.arc(0, 0, 3, 0, 7); g.fill();
      g.restore();
      g.fillStyle = this.fan ? C.text : C.muted; g.font = '10.5px Inter, Segoe UI, sans-serif'; g.textAlign = 'center';
      g.fillText(this.fan ? 'fan · on' : 'fan · off', x, y + r + 13);
      this.hits.push({ x, y, r: r + 4, title: 'Fan · ' + (this.fan ? 'running' : 'off') + ' (ground truth)', lines: [
        'False-trigger source. The radar simulator turns it into rare LD2410C triggers.',
        'No ESP32 recording with a fan exists, so the WiFi data in fan scenes is real empty-room CSI.'] });
    }

    drawPerson(g, p, i) {
      const x = this.X(p.cur[0]), y = this.Y(p.cur[1]), s = this.s, r = Math.max(9, 0.17 * s), m = this.motion;
      g.fillStyle = 'rgba(62,207,142,.10)'; g.beginPath(); g.arc(x, y, r * 2, 0, 7); g.fill();
      if (m === 'fall') {
        g.save(); g.translate(x, y); g.rotate(0.5);
        g.fillStyle = C.person; g.beginPath(); g.ellipse(0, 0, r * 1.7, r * 0.75, 0, 0, 7); g.fill(); g.restore();
        g.strokeStyle = C.bad; g.lineWidth = 2; g.setLineDash([4, 4]);
        g.beginPath(); g.arc(x, y, r * 2.2, 0, 7); g.stroke(); g.setLineDash([]);
      } else {
        if (m === 'sitting') { g.fillStyle = '#26384d'; g.fillRect(x - r * 1.2, y - r * 0.2, r * 2.4, r * 1.5); }
        if (m === 'walking') {
          const h = -p.heading;   // canvas y points down
          g.fillStyle = C.person;
          g.beginPath(); g.moveTo(x + Math.cos(h) * r * 1.9, y + Math.sin(h) * r * 1.9);
          g.lineTo(x + Math.cos(h + 2.5) * r, y + Math.sin(h + 2.5) * r);
          g.lineTo(x + Math.cos(h - 2.5) * r, y + Math.sin(h - 2.5) * r); g.closePath(); g.fill();
        }
        if (m === 'standing') { g.strokeStyle = C.person; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, r + 4, 0, 7); g.stroke(); }
        g.fillStyle = C.person; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
      }
      g.fillStyle = C.personDark; g.font = `700 ${Math.max(9, r * 0.9)}px Inter, Segoe UI, sans-serif`; g.textAlign = 'center';
      g.fillText('P' + (i + 1), x, y + r * 0.33);
      g.fillStyle = C.text; g.font = '10.5px Inter, Segoe UI, sans-serif';
      g.fillText(m || '', x, y + r * 2 + 12);
      this.hits.push({ x, y, r: r * 1.8, title: `Person ${i + 1} (ground truth)`, lines: [
        `Position x ${p.cur[0].toFixed(2)} m, y ${p.cur[1].toFixed(2)} m`, `Motion: ${m}`] });
    }

    drawCat(g, c) {
      const x = this.X(c.cur[0]), y = this.Y(c.cur[1]), r = Math.max(6, 0.09 * this.s);
      g.fillStyle = 'rgba(255,159,67,.12)'; g.beginPath(); g.arc(x, y, r * 2.3, 0, 7); g.fill();
      g.fillStyle = C.cat;
      g.beginPath(); g.moveTo(x - r * 0.9, y - r * 0.4); g.lineTo(x - r * 0.55, y - r * 1.6); g.lineTo(x - r * 0.05, y - r * 0.8); g.fill();
      g.beginPath(); g.moveTo(x + r * 0.9, y - r * 0.4); g.lineTo(x + r * 0.55, y - r * 1.6); g.lineTo(x + r * 0.05, y - r * 0.8); g.fill();
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
      g.fillStyle = C.text; g.font = '10.5px Inter, Segoe UI, sans-serif'; g.textAlign = 'center';
      g.fillText('cat', x, y + r + 13);
      this.hits.push({ x, y, r: r * 2.2, title: 'Cat (ground truth)', lines: [
        `Position x ${c.cur[0].toFixed(2)} m, y ${c.cur[1].toFixed(2)} m`,
        'The radars can pick it up; the system must not count it as a person.'] });
    }

    drawTrack(g, tr) {
      const x = this.X(tr.x), y = this.Y(tr.y), k = 7;
      g.strokeStyle = C.track; g.lineWidth = 1.6;
      g.beginPath(); g.moveTo(x, y - k); g.lineTo(x + k, y); g.lineTo(x, y + k); g.lineTo(x - k, y); g.closePath(); g.stroke();
      g.beginPath(); g.moveTo(x - k - 4, y); g.lineTo(x - k + 1, y); g.moveTo(x + k - 1, y); g.lineTo(x + k + 4, y); g.stroke();
      g.fillStyle = C.track; g.font = '600 10px ui-monospace, Consolas, monospace'; g.textAlign = 'left';
      g.fillText('T' + tr.i, x + k + 5, y - 5);
      this.hits.push({ x, y, r: 12, title: `LD2450 target T${tr.i} (radar output)`, lines: [
        `x ${tr.raw.x_mm} mm, y ${tr.raw.y_mm} mm from the radar`, `Speed ${tr.speed} cm/s`,
        'Position noise and missed frames come from the radar simulator.'] });
    }

    drawDevices(g) {
      const box = (x, y, w, h, stroke) => {
        g.fillStyle = C.device; g.strokeStyle = stroke; g.lineWidth = 1.6;
        g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, 5); g.fill(); g.stroke();
      };
      const label = (t, x, y, col) => { g.fillStyle = col || C.text; g.font = '600 10.5px Inter, Segoe UI, sans-serif'; g.textAlign = 'center'; g.fillText(t, x, y); };

      // router
      let [x, y] = [this.X(this.L.router[0]), this.Y(this.L.router[1])];
      g.strokeStyle = C.csi; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(x - 7, y - 9); g.lineTo(x - 10, y - 19); g.moveTo(x + 7, y - 9); g.lineTo(x + 10, y - 19); g.stroke();
      box(x, y, 30, 18, C.csi);
      g.fillStyle = C.csi; for (let k = -1; k <= 1; k++) { g.beginPath(); g.arc(x + k * 6, y, 1.6, 0, 7); g.fill(); }
      label('Router', x, y + 22);
      this.hits.push({ x, y, r: 18, title: 'WiFi router (transmitter)', lines: ['Its packets cross the room to the ESP32; people disturb the channel (CSI).'] });

      // ESP32
      [x, y] = [this.X(this.L.esp32[0]), this.Y(this.L.esp32[1])];
      g.strokeStyle = C.muted; g.lineWidth = 1;
      for (let k = -2; k <= 2; k++) { g.beginPath(); g.moveTo(x - 15, y + k * 4); g.lineTo(x - 11, y + k * 4); g.moveTo(x + 11, y + k * 4); g.lineTo(x + 15, y + k * 4); g.stroke(); }
      box(x, y, 22, 24, C.csi);
      g.fillStyle = C.csi; g.font = '700 8px Inter, Segoe UI, sans-serif'; g.textAlign = 'center'; g.fillText('ESP', x, y + 3);
      label('ESP32 · CSI', x, y + 26);
      const c = this.csi;
      this.hits.push({ x, y, r: 18, title: 'ESP32 CSI receiver' + (c.node ? ' · ' + c.node : ''), lines: [
        c.rate_hz ? `${c.rate_hz} packets/s · ${c.subcarriers} subcarriers` : 'No CSI packets right now',
        'Source: ' + (c.source || '–') + (this.csiFile ? ' · ' + this.csiFile : '')] });

      // radars on the near wall (both modelled at the same point; drawn side by side)
      const rx = this.X(this.L.ld2450[0]), ry = this.Y(this.L.ld2450[1]);
      const m410 = this.rm.ld2410c || {}, m450 = this.rm.ld2450 || {};
      [[rx - 28, C.ld2410c, 'LD2410C', ['Presence radar: presence, moving / still, distance.',
        `Assumed: detects a moving person ${pct(m410.p_detect_moving_person)}, still ${pct(m410.p_detect_still_person)}, cat ${pct(m410.p_detect_cat)}, fan false trigger ${pct(m410.p_false_trigger_fan)} per frame.`]],
       [rx + 28, C.track, 'LD2450', ['Tracking radar: up to 3 targets with x, y and speed.',
        `Assumed: tracks a moving person ${pct(m450.p_track_moving_person)}, still ${pct(m450.p_track_still_person)}, cat ${pct(m450.p_track_cat)} per frame.`]]]
        .forEach(([x0, col, name, lines]) => {
          box(x0, ry, 30, 14, col);
          g.fillStyle = col; g.beginPath(); g.arc(x0, ry - 7, 5, Math.PI, 2 * Math.PI); g.fill();
          label(name, x0, ry + 19, col);
          this.hits.push({ x: x0, y: ry, r: 16, title: name + ' (simulated radar)', lines: [...lines, 'Both radars are modelled at the centre of this wall.'] });
        });
    }

    hover() {
      if (!this.mouse) return;
      let best = null, bd = 1e9;
      for (const h of this.hits) {
        const d = Math.hypot(h.x - this.mouse.x, h.y - this.mouse.y);
        if (d < h.r && d < bd) { best = h; bd = d; }
      }
      const tip = this.tip;
      if (!best) { tip.style.display = 'none'; this.c.style.cursor = 'crosshair'; return; }
      this.c.style.cursor = 'help';
      tip.innerHTML = `<b>${esc(best.title)}</b>${best.lines.map(l => `<span>${esc(l)}</span>`).join('<br>')}`;
      tip.style.display = 'block';
      const tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = this.mouse.x + 14, top = this.mouse.y + 14;
      if (left + tw > this.cssW - 6) left = this.mouse.x - tw - 14;
      if (top + th > this.cssH - 6) top = this.mouse.y - th - 14;
      tip.style.left = Math.max(6, left) + 'px'; tip.style.top = Math.max(6, top) + 'px';
    }
  }

  function pct(v) { return v == null ? '?' : Math.round(v * 100) + '%'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  window.RoomView = RoomView;
  window.ROOM_LAYERS = LAYERS;
})();
