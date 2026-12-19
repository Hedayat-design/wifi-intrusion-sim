/*
 * Dashboard page logic. All values come from the dashboard server (/api/stream), which only relays
 * what the scenario engine, the radar simulators and the inference service publish on MQTT.
 * Buttons send commands to /api/cmd, which publishes them on sim/control.
 */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fix = (v, d = 2) => (v == null || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
  const pct = (a, b) => b ? Math.round(100 * a / b) + '%' : '–';
  const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
  const ICON = {
    clear: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/></svg>',
    pending: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/></svg>',
    idle: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M9 10v4M15 10v4"/></svg>',
    offline: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M2 8.5a15 15 0 0 1 20 0M5.5 12a10 10 0 0 1 13 0M9 15.5a5 5 0 0 1 6 0"/><path d="M3 3l18 18"/></svg>',
  };

  let CFG = null, S = null, view = null, is3d = false, serverUp = false, lastMsgAt = 0;
  let events = [], lastEventId = 0, logFilter = 'all', intrusionSince = null, resultsLoaded = false;
  let layerNames = { truth: ['Ground truth', '#f2f5f9'], system: ['System decision', 'var(--green)'], tracks: ['LD2450 targets', 'var(--yellow)'],
    ld2410c: ['LD2410C distance', 'var(--purple)'], rings: ['Range rings', 'var(--amber)'], csi: ['WiFi', 'var(--cyan)'], labels: ['Labels', 'var(--muted)'] };
  // The 3D view is chosen in simulation/config.json -> room.scene_3d ('rescue' or 'house', both are team Blender scenes).
  // Each entry holds the module and the page wording for that scene; engine names and behaviour are the same for both.
  const SCENES = {
    rescue: {
      file: 'rescue3d.js', cls: 'Rescue3D', view: 'site', name: 'Rescue demo', nameTitle: 'Collapsed college block, rescuer and drone (team file WiFi_Rescue_Sim)',
      eyebrow: 'Rescue scene · collapsed college block · driven live by the backend',
      toggle: ['X-ray', 'See-through rubble (G)', true], intro: ['Replay collapse', 'Replay the collapse (I)'],
      viewTitle: 'Camera: site → follow (the one you control) → top → low → outside (V)',
      // after the collapse every trapped person lies fallen: the page locks the engine's motion to 'fall' (lock_motion)
      motionLock: 'fall', controls: true,
      presets: { empty: ['Nobody trapped', '0 people'], walk1: ['1 person trapped', '1 fallen · real fall CSI'],
        two: ['2 people trapped', '2 fallen · no real data'], three: ['3 people trapped', '3 fallen · no real data'],
        still: ['1 trapped, new spot', '1 fallen · real fall CSI'], fan: ['Fan / machinery only', '0 people + fan'],
        cat: ['Pet (cat) only', '0 people + cat'], pcat: ['Person + pet', '1 fallen + cat'] },
      people: 'Trapped people', cat: 'Pet (cat)', fan: 'Fan / machinery',
      legend: `<span><i style="--c:#f2f5f9"></i>Trapped person, fallen (ground truth)</span>
        <span><i style="--c:#2f7fd6"></i>Rescuer (you move it)</span>
        <span><i style="--c:var(--orange)"></i>Pet / cat (ground truth, fox model)</span>
        <span><i class="sq" style="--c:var(--yellow)"></i>LD2450 target (radar output)</span>
        <span><i class="ring" style="--c:var(--purple)"></i>LD2410C distance (radar output)</span>
        <span><i style="--c:var(--cyan)"></i>WiFi link and waves (router + ESP32 in the rescuer's hands)</span>
        <span><i style="--c:#cfe6ff"></i>Rescue drone (scenery, not a sensor)</span>
        <span><i style="--c:var(--green)"></i>System decision (models + fusion)</span>`,
      caption: room => `The collapsed building is a visual setting. The WiFi data is <b>real ESP32 recordings from ordinary rooms</b>
        (test split), not through rubble, and the radars are simulators with assumed error rates. The rescuer is drawn carrying
        the router and the ESP32 (display only: in the recordings both stood fixed in the room). The engine's ${room} room is
        drawn over the pile at 2.6× scale. Green markers show only what the system decided; WiFi gives no position, so without a
        radar target the marker sits at the pile centre. After the collapse every trapped person lies <b>fallen</b>: the WiFi data is
        then the real WiFall fall recordings for 1 person; for 2–3 fallen people no real recording exists and the engine sends flagged
        synthetic data (red warning). You move the rescuer and the drone (arrow keys, <kbd>C</kbd> switches, <kbd>F</kbd> drone take
        off / land); both are scenery: the system has no drone sensor and the rescuer carries no sensor, so they never change a detection.`,
      help: { v: 'Camera: site → follow (the one you control) → top → low → outside', t: 'X-ray rubble / WiFi waves on or off', i: 'Replay the building collapse', key: 'G' },
    },
    house: {
      file: 'house3d.js', cls: 'House3D', view: 'house', name: 'House intrusion demo', nameTitle: 'House with the monitored room (team file WiFi_Intrusion_Sim)',
      eyebrow: 'House with the monitored room · driven live by the backend',
      toggle: ['Roof on', 'Roof on: the whole house from outside / back inside (E)', false], intro: ['Replay intro', 'Replay the intro: outside the house, then into the room (I)'],
      viewTitle: 'Camera: whole house → room → top → front → follow (V)',
      presets: {}, people: 'People', cat: 'Cat', fan: 'Fan',
      layers: { truth: ['Ground truth', '#f2f5f9'], tracks: ['LD2450 tracks', '#7f77dd'], ld2410c: ['LD2410C distance', '#1d9e75'], csi: ['WiFi', 'var(--blue)'] },
      legend: `<span><i style="--c:#f2f5f9"></i>Person (ground truth)</span>
        <span><i style="--c:#ba7517"></i>Cat (ground truth)</span>
        <span><i class="sq" style="--c:#7f77dd"></i>LD2450 tracks (radar output)</span>
        <span><i class="ring" style="--c:#1d9e75"></i>LD2410C distance (radar output)</span>
        <span><i style="--c:#378add"></i>WiFi link, waves, echoes</span>
        <span><i style="--c:var(--green)"></i>System decision · floor amber = confirming, red = intrusion</span>`,
      caption: room => `The monitored room is the engine's ${room} room at true size. The WiFi data is <b>real ESP32 recordings</b>
        (test split) replayed in real time; the router–ESP32 link ripples with the measured variation of that signal. Waves, echoes
        and dashed reflection paths are an illustration drawn from the ground-truth positions. The radars are simulators with assumed
        error rates. Green markers and the floor colour show only what the system decided; WiFi gives no position, so without an
        LD2450 track the marker sits at the room centre.`,
      help: { v: 'Camera: whole house → room → top → front → follow', t: 'Roof on (whole house from outside) or back inside / WiFi waves on or off', i: 'Replay the intro (outside the house, then into the room)', key: 'E' },
    },
  };
  let SC = SCENES.rescue;
  // Simulation type picked on the page (remembered in this browser); otherwise the config default
  const simPick = () => { try { return new URLSearchParams(location.search).get('sim') || localStorage.getItem('sim3d'); } catch (e) { return null; } };
  function chooseSim(key) {
    try { localStorage.setItem('sim3d', key); } catch (e) { /* storage blocked: the URL still carries it */ }
    const u = new URL(location.href); u.searchParams.set('sim', key); location.href = u.toString();
  }

  // ------------------------------------------------------------------ API
  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (!r.ok) {
      let msg = 'HTTP ' + r.status;
      try { const j = await r.json(); msg = j.detail || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    return r.json();
  }
  // choosing a scene by hand stops auto-play, otherwise its next step replaces the choice a few seconds later
  const SCENE_CMDS = ['preset', 'add_person', 'remove_person', 'set_motion', 'cat', 'fan', 'clear'];
  async function cmd(c, label) {
    if (SCENE_CMDS.includes(c.cmd) && S && S.status && S.status.autoplay) {
      try { await api('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ cmd: 'autoplay', on: false }) });
        toast('Auto-play stopped: you picked the scene'); } catch (e) { /* the scene command below reports errors */ }
    }
    if (SCENE_CMDS.includes(c.cmd) && !SC.motionLock && S && S.status && S.status.motion_lock) {   // house page after a rescue visitor
      try { await api('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ cmd: 'lock_motion', motion: null }) }); }
      catch (e) { /* reported below */ }
    }
    $('cmdMsg').textContent = 'Sending…';
    return api('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(c) })
      .then(() => { $('cmdMsg').textContent = 'Sent: ' + (label || c.cmd); })
      .catch(e => { $('cmdMsg').textContent = ''; toast(e.message, true); });
  }
  let toastTimer = null;
  function toast(msg, bad) {
    const t = $('toast'); t.textContent = msg; t.className = 'toast show' + (bad ? ' bad' : '');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.className = 'toast'; }, 3500);
  }

  // ------------------------------------------------------------------ setup
  async function init() {
    try { CFG = await api('/api/config'); }
    catch (e) { serverUp = false; renderOffline(); setTimeout(init, 2000); return; }
    const simKey = SCENES[simPick()] ? simPick() : (SCENES[CFG.room.scene_3d] ? CFG.room.scene_3d : 'rescue');
    SC = SCENES[simKey];
    $('simSeg').innerHTML = Object.entries(SCENES).map(([k, s]) =>
      `<button data-sim="${k}" class="${k === simKey ? 'on' : ''}" title="${esc(s.nameTitle)}${k === CFG.room.scene_3d ? ' · config default' : ''}">${esc(s.name)}</button>`).join('');
    $('simSeg').onclick = e => { const b = e.target.closest('[data-sim]'); if (b && b.dataset.sim !== simKey) chooseSim(b.dataset.sim); };
    applySceneText();
    sendMotionLock();
    let R3D = null;
    try { const m = await import('/static/' + SC.file); R3D = m[SC.cls]; }
    catch (e) { console.error('3D view failed to load', e); }
    try { if (!R3D) throw new Error('3D module not loaded'); view = new R3D($('scene3d'), CFG); is3d = true; window.sceneView = view; }
    catch (e) {   // no WebGL: the 2D top-down room
      console.warn('3D view unavailable, using the 2D room view:', e);
      $('stage').classList.add('flat');
      $('roomEyebrow').textContent = `Virtual room · top-down · ${CFG.room.width_m} × ${CFG.room.depth_m} m (3D view needs WebGL)`;
      view = new RoomView($('room'), $('tip'), CFG);
    }
    buildControls();
    buildStage();
    buildLayers();
    buildLogFilter();
    const rm = CFG.radar_model;
    $('radarNote').innerHTML = `Radar frames come from software simulators with <b>assumed</b> rates (LD2410C detects a moving person
      ${Math.round(rm.ld2410c.p_detect_moving_person * 100)}% of frames; LD2450 tracks a still person ${Math.round(rm.ld2450.p_track_still_person * 100)}%).
      These are not measured.`;
    connect();
  }

  function applySceneText() {
    const room = `${CFG.room.width_m} × ${CFG.room.depth_m} m`;
    if (SC.layers) layerNames = { ...layerNames, ...SC.layers };
    CFG.presets.forEach(p => {
      const r = SC.presets[p.name]; if (!r) return;
      if (Array.isArray(r)) [p.label, p.hint] = r; else p.label = r;
    });
    if (SC.motionLock) CFG.motions = [SC.motionLock];   // only the locked motion is offered
    $('motionLabel').innerHTML = SC.motionLock ? `Motion <small>(all trapped people ${SC.motionLock === 'fall' ? 'fallen' : SC.motionLock}, locked)</small>` : 'Motion <kbd>M</kbd>';
    document.querySelectorAll('.helpRescue').forEach(r => { r.style.display = SC.controls ? '' : 'none'; });
    if (SC.controls) { $('pPlus').title = 'Add a person (+)'; $('pMinus').title = 'Remove a person (−)'; }   // arrows move the rescuer / drone
    $('roomEyebrow').textContent = SC.eyebrow;
    $('sceneLegend').innerHTML = SC.legend;
    $('sceneCaption').innerHTML = SC.caption(room);
    $('peopleLabel').textContent = `${SC.people} (0–3)`;
    $('viewName').textContent = SC.view; $('viewName').parentElement.title = SC.viewTitle;
    const tb = document.querySelector('#stageTools [data-v="toggle"]');
    tb.textContent = SC.toggle[0]; tb.title = SC.toggle[1]; tb.classList.toggle('on', SC.toggle[2]);
    const ib = document.querySelector('#stageTools [data-v="intro"]'); ib.textContent = SC.intro[0]; ib.title = SC.intro[1];
    $('helpView').textContent = SC.help.v; $('helpToggle').textContent = SC.help.t; $('helpIntro').textContent = SC.help.i;
    $('helpToggleKey').textContent = SC.help.key;
  }
  // The rescue demo locks the engine's motion to 'fall'; the house demo unlocks it. Re-sent if the engine restarts.
  let lockSentAt = 0, oldEngineWarned = false;
  function sendMotionLock() {
    lockSentAt = Date.now();
    api('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cmd: 'lock_motion', motion: SC.motionLock || null }) })
      .catch(e => { if (SC.motionLock) warnOldEngine(); });
  }
  function warnOldEngine() {
    if (oldEngineWarned) return; oldEngineWarned = true;
    toast('The running system is older than this page: restart it (stop.cmd, then start.cmd) to load the motion lock. Until then the page itself sets every trapped person to fallen.', true);
  }
  let fallSentAt = 0;
  // One simulation is shared by every open page (e.g. visitors of the hosted site). Only a rescue page that is on
  // screen keeps re-applying its lock; a house page unlocks once on load and again only when its user picks a scene.
  function checkMotionLock() {
    const st = S && S.status; if (!st || !S.alive.engine) return;
    if (!SC.motionLock || document.visibilityState !== 'visible') return;
    if (!('motion_lock' in st)) {   // engine started before lock_motion existed: keep people fallen with set_motion
      warnOldEngine();
      if (st.people > 0 && st.motion !== SC.motionLock && Date.now() - fallSentAt > 1500) {
        fallSentAt = Date.now();
        api('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cmd: 'set_motion', motion: SC.motionLock }) }).catch(() => {});
      }
      return;
    }
    if (Date.now() - lockSentAt < 4000) return;
    if ((st.motion_lock || null) !== (SC.motionLock || null)) sendMotionLock();
  }
  // x-ray (rescue) or house view (house): one toolbar button, state read back from the view
  const toggleState = () => (view && (view.xray !== undefined ? view.xray : view.houseView)) || false;

  function connect() {
    const es = new EventSource('/api/stream');
    es.onmessage = e => {
      serverUp = true; lastMsgAt = Date.now();
      const s = JSON.parse(e.data);
      if (s.event_id < lastEventId) { events = []; lastEventId = 0; }   // server restarted
      for (const ev of s.events) if (ev.id > lastEventId) { events.push(ev); lastEventId = ev.id; ev.fresh = true; }
      if (events.length > 500) events = events.slice(-500);
      S = s;
      render();
    };
    es.onerror = () => { /* EventSource reconnects by itself; the watchdog shows the outage */ };
  }
  setInterval(() => {
    $('clock').textContent = new Date().toLocaleTimeString();
    if (serverUp && Date.now() - lastMsgAt > 3000) { serverUp = false; renderOffline(); }
  }, 500);

  function buildControls() {
    $('presets').innerHTML = CFG.presets.map((p, i) =>
      `<button data-preset="${p.name}" title="${esc(p.label)} (${i + 1}) · engine preset '${esc(p.name)}'"><kbd>${i + 1}</kbd><b>${esc(p.label)}</b><small>${esc(p.hint)}</small></button>`).join('');
    $('presets').onclick = e => { const b = e.target.closest('[data-preset]'); if (b) preset(b.dataset.preset); };
    $('motionSeg').innerHTML = CFG.motions.map(m => `<button data-motion="${m}">${cap(m)}</button>`).join('');
    $('motionSeg').onclick = e => { const b = e.target.closest('[data-motion]'); if (b) cmd({ cmd: 'set_motion', motion: b.dataset.motion }, 'motion ' + b.dataset.motion); };
    $('speedSeg').innerHTML = [0.5, 1, 2, 4].map(v => `<button data-speed="${v}">${v}×</button>`).join('');
    $('speedSeg').onclick = e => { const b = e.target.closest('[data-speed]'); if (b) cmd({ cmd: 'speed', value: Number(b.dataset.speed) }, 'speed ' + b.dataset.speed + '×'); };
    $('sourceSeg').innerHTML = [['replay', 'Replay'], ['upload', 'Upload']].concat(CFG.public ? [] : [['live', 'Live ESP32']])
      .map(([v, l]) => `<button data-source="${v}">${l}</button>`).join('');
    $('sourceSeg').onclick = e => { const b = e.target.closest('[data-source]'); if (b) cmd({ cmd: 'source', mode: b.dataset.source }, 'CSI source ' + b.dataset.source); };
    $('pPlus').onclick = () => cmd({ cmd: 'add_person' }, 'add person');
    $('pMinus').onclick = () => cmd({ cmd: 'remove_person' }, 'remove person');
    $('catSw').onchange = e => cmd({ cmd: 'cat', on: e.target.checked }, e.target.checked ? 'cat on' : 'cat off');
    $('fanSw').onchange = e => cmd({ cmd: 'fan', on: e.target.checked }, e.target.checked ? 'fan on' : 'fan off');
    $('clearBtn').onclick = () => cmd({ cmd: 'clear' }, 'clear room');
    $('pauseBtn').onclick = togglePause;
    $('autoBtn').onclick = () => cmd({ cmd: 'autoplay', on: !(S && S.status && S.status.autoplay) }, 'auto-play');
    $('fileIn').onchange = () => {
      const f = $('fileIn').files[0];
      $('fileName').textContent = f ? f.name : 'Choose CSV…'; $('uploadBtn').disabled = !f;
    };
    $('uploadBtn').onclick = async () => {
      const f = $('fileIn').files[0]; if (!f) return;
      const fd = new FormData(); fd.append('file', f);
      $('uploadBtn').disabled = true;
      try { const r = await api('/api/upload', { method: 'POST', body: fd }); toast('Uploaded ' + r.saved + '; CSI source is now the upload'); }
      catch (e) { toast('Upload failed: ' + e.message, true); }
      finally { $('uploadBtn').disabled = false; }
    };
    $('resetStats').onclick = () => api('/api/stats/reset', { method: 'POST' }).catch(e => toast(e.message, true));
    $('exportLog').onclick = exportLog;
  }
  function preset(name) { const p = CFG.presets.find(x => x.name === name); cmd({ cmd: 'preset', name }, 'preset ' + (p ? p.label : name)); }
  function togglePause() { cmd({ cmd: S && S.status && S.status.paused ? 'resume' : 'pause' }, S && S.status && S.status.paused ? 'resume' : 'pause'); }

  // ------------------------------------------------------------------ 3D stage: toolbar, full screen, HUD
  const isFull = () => !!document.fullscreenElement || $('stage').classList.contains('pseudo-full');
  function onFullChange() {
    document.querySelector('#stageTools [data-v="full"]').textContent = isFull() ? 'Exit full screen' : 'Full screen';
    if (view && view.resize) setTimeout(() => view.resize(), 60);
    if (S) renderHud(resultLive() ? S.result : null);
  }
  function fullscreen() {
    // real full screen where the browser allows it; otherwise the view fills the whole window (embedded browsers)
    const st = $('stage');
    if (document.fullscreenElement) return document.exitFullscreen();
    if (st.classList.contains('pseudo-full')) { st.classList.remove('pseudo-full'); return onFullChange(); }
    const fallback = () => { if (!document.fullscreenElement) { st.classList.add('pseudo-full'); onFullChange(); } };
    if (st.requestFullscreen) { st.requestFullscreen().catch(() => {}); setTimeout(fallback, 500); } else fallback();
  }
  function stageAction(a) {
    if (!is3d && a !== 'full') return;
    const btn = q => document.querySelector(`#stageTools [data-v="${q}"]`);
    if (a === 'view') $('viewName').textContent = view.cycleView();
    else if (a === 'toggle') { view.toggleXray ? view.toggleXray() : view.toggleHouse(); $('viewName').textContent = view.viewName; }
    else if (a === 'waves') btn('waves').classList.toggle('on', view.toggleWaves());
    else if (a === 'intro') { view.replayIntro(); $('viewName').textContent = view.viewName; }
    else if (a === 'skip') view.skipIntro();
    else if (a === 'drone') { if (!view.toggleDrone) return; btn('drone').classList.toggle('on', view.toggleDrone()); }
    else if (a === 'ctrl') {
      if (!view.switchControl) return;
      if (view.switchControl() === null) toast('Launch the drone first (F), then C switches control to it');
    }
    else if (a === 'full') fullscreen();
    if (is3d) btn('toggle').classList.toggle('on', toggleState());
  }
  function buildStage() {
    $('stageTools').onclick = e => { const b = e.target.closest('[data-v]'); if (b) stageAction(b.dataset.v); };
    if (!is3d) document.querySelectorAll('#stageTools [data-v]:not([data-v="full"])').forEach(b => { b.style.display = 'none'; });
    const hasDrone = is3d && !!view.toggleDrone;
    $('droneBtn').style.display = hasDrone ? '' : 'none';
    $('ctrlBtn').style.display = is3d && view.switchControl ? '' : 'none';
    document.addEventListener('fullscreenchange', onFullChange);
    setInterval(() => {
      if (!is3d) return;
      $('skipIntro').style.display = view.introRunning ? '' : 'none';
      if (hasDrone) $('droneBtn').classList.toggle('on', view.droneFlying);
      if (view.ctrl && $('ctrlName').textContent !== view.ctrl) $('ctrlName').textContent = view.ctrl;
      if ($('viewName').textContent !== view.viewName) $('viewName').textContent = view.viewName;
      document.querySelector('#stageTools [data-v="toggle"]').classList.toggle('on', toggleState());   // e.g. x-ray comes on after the intro
    }, 300);
    // full-screen control bar: the same commands as the control table
    $('hudCtl').innerHTML = `
      <div class="hud-presets">${CFG.presets.map((p, i) => `<button data-preset="${p.name}" title="${esc(p.label)} (${i + 1})"><kbd>${i + 1}</kbd>${esc(p.label)}</button>`).join('')}</div>
      <div class="hud-row">
        <span class="lbl">${SC.people}</span><button data-h="minus">−</button><output id="hudP">–</output><button data-h="plus">+</button>
        <span class="lbl">Motion</span>${CFG.motions.map(m => `<button data-motion="${m}">${cap(m)}</button>`).join('')}
        <button data-h="cat" id="hudCat">${SC.cat}</button><button data-h="fan" id="hudFan">${SC.fan}</button>
        <button data-h="clear">Clear</button><button data-h="pause" id="hudPause">Pause</button>
        <span class="lbl">Speed</span>${[0.5, 1, 2, 4].map(v => `<button data-speed="${v}">${v}×</button>`).join('')}
      </div>`;
    $('hudCtl').onclick = e => {
      const b = e.target.closest('button'); if (!b) return;
      const st = (S && S.status) || {};
      if (b.dataset.preset) preset(b.dataset.preset);
      else if (b.dataset.motion) cmd({ cmd: 'set_motion', motion: b.dataset.motion }, 'motion ' + b.dataset.motion);
      else if (b.dataset.speed) cmd({ cmd: 'speed', value: Number(b.dataset.speed) }, 'speed ' + b.dataset.speed + '×');
      else ({ minus: () => cmd({ cmd: 'remove_person' }, 'remove person'), plus: () => cmd({ cmd: 'add_person' }, 'add person'),
        cat: () => cmd({ cmd: 'cat', on: !st.cat }, st.cat ? 'cat off' : 'cat on'), fan: () => cmd({ cmd: 'fan', on: !st.fan }, st.fan ? 'fan off' : 'fan on'),
        clear: () => cmd({ cmd: 'clear' }, 'clear'), pause: togglePause }[b.dataset.h] || (() => {}))();
    };
  }
  function renderHud(r) {
    if (!isFull()) return;
    $('hudStatus').className = 'hud-status ' + $('banner').className.replace('banner', '').trim();
    $('hudStatus').innerHTML = `<div class="t">${esc($('bTitle').textContent)}</div><div class="s">${$('bSub').innerHTML}</div>
      <div class="k">${['kPresence', 'kCount', 'kMotion', 'kConf'].map((id, i) => `<span>${['Presence', 'People', 'Motion', 'Confidence'][i]}<b>${esc($(id).textContent)}</b></span>`).join('')}</div>`;
    $('hudCmp').innerHTML = $('cmpBody').innerHTML;
    $('hudLog').innerHTML = events.slice(-6).reverse().map(e =>
      `<div class="${e.level}"><time>${new Date(e.ts * 1000).toLocaleTimeString()}</time>${esc(e.msg)}</div>`).join('');
    const st = S.status || {};
    $('hudP').textContent = st.people ?? '–';
    $('hudCat').classList.toggle('on', !!st.cat); $('hudFan').classList.toggle('on', !!st.fan);
    $('hudPause').textContent = st.paused ? 'Resume' : 'Pause';
    $('hudCtl').querySelectorAll('[data-preset]').forEach(b => b.classList.toggle('on', b.dataset.preset === st.preset));
    $('hudCtl').querySelectorAll('[data-motion]').forEach(b => b.classList.toggle('on', b.dataset.motion === st.motion));
    $('hudCtl').querySelectorAll('[data-speed]').forEach(b => b.classList.toggle('on', Number(b.dataset.speed) === Number(st.speed)));
  }

  function buildLayers() {
    const L = (view && view.layers) || ROOM_LAYERS;
    $('layers').innerHTML = L.map(k => `<span class="chip on" data-layer="${k}" style="--c:${layerNames[k][1]}"><i></i>${layerNames[k][0]}</span>`).join('');
    $('layers').onclick = e => {
      const c = e.target.closest('[data-layer]'); if (!c) return;
      c.classList.toggle('on'); view.setLayer(c.dataset.layer, c.classList.contains('on'));
    };
  }
  function buildLogFilter() {
    const opts = [['all', 'All'], ['alert', 'Alerts'], ['detection', 'Detection'], ['scene', 'Scene'], ['check', 'Checks'], ['system', 'System']];
    $('logFilter').innerHTML = opts.map(([v, l]) => `<button data-f="${v}" class="${v === logFilter ? 'on' : ''}">${l}</button>`).join('');
    $('logFilter').onclick = e => {
      const b = e.target.closest('[data-f]'); if (!b) return;
      logFilter = b.dataset.f;
      [...$('logFilter').children].forEach(x => x.classList.toggle('on', x === b));
      renderLog(true);
    };
  }

  // ------------------------------------------------------------------ render
  function render() {
    const r = resultLive() ? S.result : null;
    if (r && r.intrusion) { if (!intrusionSince) intrusionSince = Date.now(); } else intrusionSince = null;
    view.update(S);
    renderHealth(); renderBanner(r); renderWarnings(r); renderOverlay();
    renderCompare(r); renderFusion(r); renderSensors(); renderStats(); renderControls(); renderLog(false); renderHud(r);
  }
  const resultLive = () => S && S.result && S.alive.inference;

  function setPill(id, cls, text) { const p = $(id); p.className = 'pill ' + cls; p.lastChild.textContent = text; }
  function renderHealth() {
    setPill('hServer', serverUp ? 'on' : 'off', 'Dashboard');
    if (!serverUp || !S) { ['hMqtt', 'hEngine', 'hInference'].forEach(id => setPill(id, '', $(id).lastChild.textContent)); return; }
    setPill('hMqtt', S.mqtt_connected ? 'on' : 'off', 'Broker');
    const st = S.status || {};
    setPill('hEngine', S.alive.engine ? (st.paused ? 'wait' : 'on') : 'off', S.alive.engine && st.paused ? 'Engine · paused' : 'Engine');
    setPill('hInference', S.alive.inference ? 'on' : (S.alive.engine && st.paused ? 'wait' : 'off'), 'Inference');
  }

  function setBanner(cls, title, sub) {
    $('banner').className = 'banner ' + cls;
    $('bIcon').innerHTML = ICON[cls] || ICON.idle;
    $('bTitle').textContent = title; $('bSub').innerHTML = sub;
  }
  function renderOffline() {
    setBanner('offline', 'Dashboard server not reachable',
      'Start it from the repo root: <code>.\\.venv\\Scripts\\python.exe -m uvicorn --app-dir dashboard server:app --port 8000</code>');
    renderHealth();
    ['kPresence', 'kCount', 'kMotion', 'kConf', 'kWin'].forEach(id => { $(id).textContent = '–'; });
  }
  function renderBanner(r) {
    const st = S.status || {}, thr = CFG.fusion.presence_threshold, need = CFG.fusion.intrusion_consecutive || 2;
    if (!S.mqtt_connected) setBanner('offline', 'No connection to the MQTT broker', CFG.public ? 'The server is starting or restarting: try again in a minute'
      : `Broker ${esc(CFG.mqtt.host)}:${CFG.mqtt.port} · start mosquitto or Docker Desktop`);
    else if (!S.alive.engine) setBanner('idle', 'Waiting for the scenario engine', 'Start <code>simulation/scenario_engine.py</code> (or <code>docker compose up</code>)');
    else if (!r) {
      if (st.paused) setBanner('idle', 'Simulation paused', 'No sensor data is flowing, so the inference service is waiting. Press Space or Resume.');
      else setBanner('offline', 'No decisions: inference service not running', 'Start it: <code>.\\.venv\\Scripts\\python.exe inference\\service.py</code> (loading the models takes about 20 s)');
    } else if (r.intrusion) {
      const since = intrusionSince ? Math.round((Date.now() - intrusionSince) / 1000) : 0;
      setBanner('alert', 'Intrusion detected',
        `${r.person_count} ${r.person_count === 1 ? 'person' : 'people'}${r.motion ? ' · ' + esc(r.motion) : ''} · confidence ${fix(r.confidence)} · active for ${since} s`);
    } else if (r.presence) setBanner('pending', 'Presence detected · confirming',
      `Confidence ${fix(r.confidence)} ≥ ${fix(thr)}. An intrusion is raised after ${need} windows in a row.`);
    else setBanner('clear', 'Room clear', `No person detected · confidence ${fix(r.confidence)} < threshold ${fix(thr)}`);

    const set = (id, v) => { $(id).textContent = v; };
    if (r) {
      set('kPresence', r.presence ? 'Present' : 'Empty'); set('kCount', r.person_count);
      set('kMotion', r.motion ? cap(r.motion) : '–'); set('kConf', fix(r.confidence));
      set('kWin', r.intrusion ? `${need} / ${need}` : r.presence ? `1 / ${need}` : `0 / ${need}`);
    } else ['kPresence', 'kCount', 'kMotion', 'kConf', 'kWin'].forEach(id => set(id, '–'));
  }

  function renderWarnings(r) {
    const st = S.status || {}, w = [];
    if (st.csi_synthetic || S.csi.source === 'synthetic' || (r && r.csi_source === 'synthetic'))
      w.push(['red', 'SYNTHETIC CSI', `No real ESP32 recording exists for scene <code>${esc(st.csi_bucket)}</code>. The CSI shown is a placeholder and the WiFi model ignores it; the decision uses the radars only.`]);
    if (S.alive.engine && st.source === 'replay' && (st.cat || st.fan) && !st.csi_synthetic)
      w.push(['', 'Note', `No ESP32 recording contains a ${st.cat && st.fan ? 'cat or a fan' : st.cat ? 'cat' : 'fan'}. The WiFi data in this scene is real ${st.people ? 'person' : 'empty-room'} CSI (<code>${esc(st.csi_file)}</code>); only the simulated radars see the ${st.cat ? 'cat' : 'fan'}.`]);
    if (S.alive.engine && st.source === 'live' && !S.alive.csi)
      w.push(['info', 'Live mode', 'Waiting for a real ESP32 to publish on <code>' + esc(CFG.topics.csi) + '</code>. Until then the decision uses the radars only.']);
    if (r && r.note && !(st.csi_synthetic))
      w.push(['info', 'WiFi not used', esc(r.note) + '. Radar weights are rescaled to sum to 1.']);
    $('warnings').innerHTML = w.map(([c, t, m]) => `<div class="warn ${c}"><b>${t}</b><span>${m}</span></div>`).join('');
  }

  function renderOverlay() {
    const o = $('roomOverlay');
    let html = '';
    if (!S.mqtt_connected) html = '<div><b>No MQTT broker</b>The room appears when the scenario engine is running.</div>';
    else if (!S.alive.engine || !S.truth) html = '<div><b>Waiting for the scenario engine</b><code>.\\.venv\\Scripts\\python.exe simulation\\scenario_engine.py</code></div>';
    o.innerHTML = html; o.classList.toggle('show', !!html);
  }

  function row(name, truth, sys, ok) {
    const icon = ok == null ? '<span class="na">–</span>' : ok ? '<span class="ok">✓</span>' : '<span class="bad">✗</span>';
    return `<tr><td>${name}</td><td>${truth}</td><td>${sys}</td><td class="match">${icon}</td></tr>`;
  }
  function renderCompare(r) {
    const t = S.alive.engine ? S.truth : null, st = S.status || {};
    const chips = [];
    if (t) {
      const p = CFG.presets.find(x => x.name === t.preset);
      chips.push(`<span class="chip on" style="--c:var(--cyan)"><i></i>${p ? esc(p.label) : 'Custom scene'}</span>`);
      chips.push(`<span class="chip ${t.cat ? 'on' : ''}" style="--c:var(--orange)"><i></i>${SC.cat} ${t.cat ? 'present' : 'absent'}</span>`);
      chips.push(`<span class="chip ${t.fan ? 'on' : ''}" style="--c:var(--fan, #9fb0c4)"><i></i>${SC.fan} ${t.fan ? 'on' : 'off'}</span>`);
      if (st.source) chips.push(`<span class="chip on" style="--c:var(--blue)"><i></i>CSI: ${esc(st.source)}</span>`);
    }
    $('sceneChips').innerHTML = chips.join('');
    if (!t) { $('cmpBody').innerHTML = `<tr><td colspan="4" class="empty">No ground truth yet.</td></tr>`; $('matchTag').textContent = '–'; return; }
    const none = '<span class="na">–</span>';
    const yes = v => v ? 'Present' : 'Empty';
    let rows = '', okAll = true;
    const add = (n, tv, sv, ok) => { rows += row(n, tv, sv, r ? ok : null); if (r && ok === false) okAll = false; };
    add('Presence', yes(t.presence), r ? yes(r.presence) : none, r ? r.presence === t.presence : null);
    add('People count', t.people, r ? `${r.person_count}<span class="tag">${r.count_source === 'ld2450' ? 'LD2450' : 'CNN'}</span>` : none,
      r ? r.person_count === t.people : null);
    const motionOk = r ? (t.motion || null) === (r.motion || null) : null;
    add('Motion', t.motion ? cap(t.motion) : none, r ? (r.motion ? cap(r.motion) : none) : none, motionOk);
    // alarm expected whenever a person is in the room; "confirming" (present, not yet 2 windows) is neither right nor wrong
    const confirming = r && t.presence && r.presence && !r.intrusion;
    add('Intrusion alarm', t.presence ? 'Expected' : 'Not expected',
      r ? (r.intrusion ? '<span class="bad">Raised</span>' : confirming ? 'Confirming' : 'Not raised') : none,
      r ? (confirming ? null : r.intrusion === t.presence) : null);
    rows += row('Confidence', none, r ? fix(r.confidence) : none, null);
    $('cmpBody').innerHTML = rows;
    const tag = $('matchTag');
    tag.textContent = !r ? 'no decision' : okAll ? 'all match' : 'mismatch';
    tag.style.color = !r ? '' : okAll ? 'var(--green)' : 'var(--amber)';
  }

  function renderFusion(r) {
    const f = CFG.fusion, wifi = r ? r.sources.wifi : null, a = r ? r.sources.ld2410c : null, b = r ? r.sources.ld2450_targets : null;
    const wifiMissing = r && wifi == null;
    const sumR = (a != null ? f.w_ld2410c : 0) + (b != null ? f.w_ld2450 : 0);
    const eff = w => (wifiMissing && f.renormalise_if_wifi_missing && sumR) ? w / sumR : w;
    const items = [
      ['WiFi CSI', 'Random Forest presence probability', wifi, f.w_wifi, wifi, 'var(--cyan)', wifiMissing ? 'not used' : null],
      ['LD2410C', 'presence in ≥ half of the last second', a, eff(f.w_ld2410c), a, 'var(--purple)', a == null && r ? 'no frames' : null],
      ['LD2450', 'tracks ≥ 1 target (median over 1 s)', b, eff(f.w_ld2450), b == null ? null : (b >= 1 ? 1 : 0), 'var(--yellow)', b == null && r ? 'no frames' : null],
    ];
    $('fusionRows').innerHTML = items.map(([name, desc, raw, w, v, col, off]) => {
      const contrib = v == null ? null : v * w;
      const shown = raw == null ? '–' : name === 'LD2450' ? `${raw} target${raw === 1 ? '' : 's'} → ${v}` : name === 'WiFi CSI' ? fix(raw) : raw;
      return `<div class="frow ${off || !r ? 'off' : ''}">
        <div class="fname">${name}<small>${off ? esc(off) : desc}</small></div>
        <div class="fval"><b>${shown}</b> × ${fix(w)} = <b>${contrib == null ? '–' : fix(contrib)}</b></div>
        <div class="meter"><i style="width:${contrib == null ? 0 : Math.min(100, contrib * 100)}%;--c:${col}"></i></div></div>`;
    }).join('');
    $('fusionTag').textContent = !r ? 'no decision' : wifiMissing ? 'radar only' : 'WiFi + 2 radars';
    const thr = f.presence_threshold;
    $('confVal').textContent = r ? fix(r.confidence) : '–';
    const bar = $('confBar');
    bar.style.width = (r ? Math.min(100, r.confidence * 100) : 0) + '%';
    bar.style.background = !r ? 'var(--faint)' : r.confidence >= thr ? (r.intrusion ? 'var(--red)' : 'var(--amber)') : 'var(--green)';
    $('confThr').style.left = `calc(${thr * 100}% - 1px)`;
    $('thrLabel').textContent = 'threshold ' + fix(thr);
    const kv = [];
    if (r) {
      kv.push(['People count', `${r.person_count} (${r.count_source === 'ld2450' ? 'LD2450 override: stable ' + f.count_override_stable_windows + ' windows, within ±' + f.count_override_max_diff : 'CNN-BiLSTM'})`]);
      kv.push(['CNN count before override', r.wifi_count == null ? '–' : r.wifi_count]);
      kv.push(['Motion (CNN-BiLSTM)', r.motion ? cap(r.motion) : (r.presence ? '–' : 'shown only when present')]);
      kv.push(['Model time per window', r.model_ms == null ? '–' : r.model_ms + ' ms']);
      kv.push(['Decision time', new Date(r.timestamp).toLocaleTimeString()]);
    }
    $('decisionKv').innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('');
  }

  function renderSensors() {
    const c = S.csi, a = S.ld2410c, b = S.ld2450, age = S.age_s, st = S.status || {};
    const fresh = k => age[k] != null && age[k] < 1.5;
    const rows = [];
    const csiOn = S.alive.csi && c.rate_hz > 0;
    rows.push(['var(--cyan)', csiOn, 'ESP32 WiFi CSI', `${c.node || 'esp32'} · ${c.source || '–'}`,
      csiOn ? `${c.rate_hz}<small>packets / s</small>` : '–<small>no packets</small>',
      csiOn ? `${c.subcarriers} subcarriers${st.csi_file && c.source !== 'live' ? ' · ' + st.csi_file : ''}` : '']);
    const aOn = fresh('ld2410c');
    rows.push(['var(--purple)', aOn && a.presence, 'LD2410C presence radar', 'simulated · 10 frames / s',
      aOn ? (a.presence ? `Present<small>${a.moving ? 'moving' : 'still'} · ${(a.distance_cm / 100).toFixed(2)} m</small>` : 'No target<small>&nbsp;</small>') : '–<small>no frames</small>', '']);
    const bOn = fresh('ld2450'), tg = bOn ? b.targets || [] : [];
    rows.push(['var(--yellow)', bOn && tg.length > 0, 'LD2450 tracking radar', 'simulated · 10 frames / s',
      bOn ? `${tg.length}<small>target${tg.length === 1 ? '' : 's'}</small>` : '–<small>no frames</small>',
      tg.map((t, i) => `T${i + 1} (${(t.x_mm / 1000).toFixed(2)}, ${(t.y_mm / 1000).toFixed(2)}) m · ${t.speed_cms} cm/s`).join('   ')]);
    $('sensors').innerHTML = rows.map(([col, on, name, sub, val, detail]) =>
      `<div class="sensor"><span class="dot ${on ? 'on' : ''}" style="--c:${col}"></span>
        <div class="sname">${name}<small>${esc(sub)}</small></div><div class="sval">${val}</div>
        ${detail ? `<div class="detail">${esc(detail)}</div>` : ''}</div>`).join('');
  }

  function renderStats() {
    const s = S.stats;
    const cell = (label, v, small) => `<div class="stat"><span>${label}</span><b>${v}</b><small>${small}</small></div>`;
    $('stats').innerHTML = [
      cell('Windows', s.n, 'decisions compared'),
      cell('Presence', pct(s.presence_ok, s.n), `${s.presence_ok} of ${s.n} agree`),
      cell('Count', pct(s.count_ok, s.n), `${s.count_ok} of ${s.n} agree`),
      cell('Motion', pct(s.motion_ok, s.motion_n), `${s.motion_ok} of ${s.motion_n} agree`),
      cell('False alarms', pct(s.false_alarms, s.empty_n), `${s.false_alarms} of ${s.empty_n} empty windows`),
      cell('Missed', pct(s.missed, s.present_n), `${s.missed} of ${s.present_n} occupied windows`),
    ].join('');
    $('statsNote').textContent = `Counted since ${new Date(s.since * 1000).toLocaleTimeString()}. Live demo counters, not test-set results: `
      + `the first ${S.settle_s} s after each scene change are skipped, and windows overlap.`;
  }

  function renderControls() {
    const st = S.status || {}, up = S.alive.engine && S.mqtt_connected;
    checkMotionLock();
    document.querySelectorAll('#controls button, #controls input').forEach(el => {
      if (el.id !== 'uploadBtn' && el.id !== 'fileIn') el.disabled = !up;
    });
    if (!up) return;
    document.querySelectorAll('[data-preset]').forEach(b => b.classList.toggle('on', b.dataset.preset === st.preset));
    $('pVal').textContent = st.people ?? '–';
    $('pPlus').disabled = st.people >= 3; $('pMinus').disabled = !st.people;
    document.querySelectorAll('[data-motion]').forEach(b => b.classList.toggle('on', b.dataset.motion === st.motion));
    if (document.activeElement !== $('catSw')) $('catSw').checked = !!st.cat;
    if (document.activeElement !== $('fanSw')) $('fanSw').checked = !!st.fan;
    $('pauseBtn').textContent = st.paused ? 'Resume' : 'Pause';
    $('pauseBtn').classList.toggle('primary', !!st.paused);
    $('autoBtn').classList.toggle('on', !!st.autoplay);
    document.querySelectorAll('[data-speed]').forEach(b => b.classList.toggle('on', Number(b.dataset.speed) === Number(st.speed)));
    document.querySelectorAll('[data-source]').forEach(b => b.classList.toggle('on', b.dataset.source === st.source));
  }

  let renderedLogId = -1;
  function renderLog(force) {
    if (!force && renderedLogId === lastEventId) return;
    renderedLogId = lastEventId;
    const shown = events.filter(e => logFilter === 'all' || (logFilter === 'alert' ? e.level === 'alert' || e.level === 'warn' : e.cat === logFilter));
    const lvl = { alert: 'ALERT', warn: 'WARN', ok: 'OK', info: 'INFO' };
    $('log').innerHTML = shown.length ? shown.slice().reverse().slice(0, 300).map(e => {
      const cls = (e.level === 'alert' ? 'alert ' : '') + (e.fresh && !force ? 'new' : '');
      e.fresh = false;
      return `<div class="logrow ${cls}"><time>${new Date(e.ts * 1000).toLocaleTimeString()}</time>
        <span class="lvl ${e.level}">${lvl[e.level] || e.level}</span><span class="cat">${esc(e.cat)}</span><span>${esc(e.msg)}</span></div>`;
    }).join('') : '<div class="empty">No events for this filter.</div>';
  }
  function exportLog() {
    const rows = [['time', 'level', 'category', 'message'], ...events.map(e => [new Date(e.ts * 1000).toISOString(), e.level, e.cat, e.msg])];
    const csv = rows.map(r => r.map(v => '"' + String(v).replace(/"/g, '""') + '"').join(',')).join('\r\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    a.download = 'event_log_' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-') + '.csv';
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ------------------------------------------------------------------ results tab (tables only)
  function mdInline(s) {
    return esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  }
  function md(text) {
    const lines = text.split(/\r?\n/); let html = '', i = 0, para = [], list = [];
    const flush = () => {
      if (para.length) { html += `<p>${mdInline(para.join(' '))}</p>`; para = []; }
      if (list.length) { html += `<ul>${list.map(l => `<li>${mdInline(l)}</li>`).join('')}</ul>`; list = []; }
    };
    const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
    while (i < lines.length) {
      const l = lines[i];
      if (l.trim().startsWith('|')) {
        flush();
        const head = cells(l); i++;
        if (i < lines.length && /^\s*\|?\s*:?-+/.test(lines[i])) i++;
        const body = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) { body.push(cells(lines[i])); i++; }
        const num = v => /^-?[\d.,]+\s?%?$/.test(v);
        html += `<div class="tablewrap"><table><thead><tr>${head.map(h => `<th>${mdInline(h)}</th>`).join('')}</tr></thead><tbody>${
          body.map(r => `<tr>${r.map(c => `<td class="${num(c) ? 'num' : ''}">${mdInline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
        continue;
      }
      const h = l.match(/^(#{1,3})\s+(.*)/);
      if (h) { flush(); html += `<h${h[1].length}>${mdInline(h[2])}</h${h[1].length}>`; }
      else if (/^\s*[-*]\s+/.test(l)) { if (para.length) { html += `<p>${mdInline(para.join(' '))}</p>`; para = []; } list.push(l.replace(/^\s*[-*]\s+/, '')); }
      else if (!l.trim()) flush();
      else para.push(l.trim());
      i++;
    }
    flush();
    return html;
  }
  async function loadResults() {
    resultsLoaded = true;
    const box = $('results');
    box.innerHTML = '<div class="card empty">Loading…</div>';
    try {
      const r = await api('/api/results');
      if (!r.available) { box.innerHTML = '<div class="card empty">No result tables found. Run <code>training/make_tables.py</code> after training.</div>'; return; }
      const t = r.tables, parts = [];
      if (t.model_comparison) parts.push(`<section class="card md">${md(t.model_comparison.markdown)}</section>`);
      parts.push(`<div class="warn info"><b>Reading these numbers</b><span>Measured by the training scripts on held-out TEST recordings (split by session / person), not by this live demo.
        The live agreement counters on the simulation tab are a demo check only. Charts of these results belong in the report and slides, not in the simulation view.</span></div>`);
      const names = { system_eval: 'Whole system: ablation, false alarms, radar noise, latency (simulated scenes)',
                      rf_baseline: 'Random Forest: full results', cnn_bilstm: 'CNN-BiLSTM: full results' };
      for (const k of ['system_eval', 'rf_baseline', 'cnn_bilstm']) if (t[k]) parts.push(`<details class="card"><summary>${names[k]}</summary><div class="md">${md(t[k].markdown)}</div></details>`);
      box.innerHTML = parts.join('');
    } catch (e) { box.innerHTML = `<div class="card empty">Could not load results: ${esc(e.message)}</div>`; resultsLoaded = false; }
  }

  // ------------------------------------------------------------------ tabs, keys, help
  document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
    document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === b));
    document.querySelectorAll('.tabpane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + b.dataset.tab));
    if (b.dataset.tab === 'results' && !resultsLoaded) loadResults();
  });
  $('reloadResults').onclick = loadResults;
  const help = on => $('help').classList.toggle('show', on);
  $('helpBtn').onclick = () => help(true);
  $('helpClose').onclick = () => help(false);
  $('help').onclick = e => { if (e.target.id === 'help') help(false); };
  const ARROWS = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right' };
  const moveKeys = {};
  const releaseMove = () => { for (const k in moveKeys) moveKeys[k] = false; if (view && view.setMoveKeys) view.setMoveKeys(moveKeys); };
  document.addEventListener('keyup', e => {
    const dir = ARROWS[e.key];
    if (e.key === 'Shift') moveKeys.run = false;
    if (dir) moveKeys[dir] = false;
    if ((dir || e.key === 'Shift') && view && view.setMoveKeys) view.setMoveKeys(moveKeys);
  });
  window.addEventListener('blur', releaseMove);
  document.addEventListener('keydown', e => {
    if ((e.target.closest && e.target.closest('input, select, textarea')) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'Escape') { if ($('stage').classList.contains('pseudo-full')) { $('stage').classList.remove('pseudo-full'); onFullChange(); } return help(false); }
    if (e.key === '?') return help(!$('help').classList.contains('show'));
    if (!CFG || !$('tab-live').classList.contains('active')) return;
    // rescue demo: arrow keys move the rescuer / drone, C switches control, F drone take off / land
    if (SC.controls && is3d && view.setMoveKeys) {
      const dir = ARROWS[e.key];
      if (dir) { e.preventDefault(); moveKeys[dir] = true; moveKeys.run = e.shiftKey; view.setMoveKeys(moveKeys); return; }
      const lk = e.key.toLowerCase();
      if (lk === 'c' || lk === 'f') { e.preventDefault(); if (!e.repeat) stageAction(lk === 'c' ? 'ctrl' : 'drone'); return; }
    }
    const vk = { enter: 'full', v: 'view', g: 'toggle', e: 'toggle', w: 'waves', i: 'intro' }[e.key.toLowerCase()];
    if (vk && !(vk === 'full' && e.target.closest('button'))) { e.preventDefault(); return stageAction(vk); }
    if (!S || !S.alive.engine) return;
    const st = S.status || {}, k = e.key.toLowerCase();
    let handled = true;
    if (/^[1-8]$/.test(k) && CFG.presets[+k - 1]) preset(CFG.presets[+k - 1].name);
    else if (k === 'arrowup' || k === '+') { if ((st.people || 0) < 3) cmd({ cmd: 'add_person' }, 'add person'); }
    else if (k === 'arrowdown' || k === '-') { if (st.people) cmd({ cmd: 'remove_person' }, 'remove person'); }
    else if (k === 'm') { if (SC.motionLock) return; const ms = CFG.motions, n = ms[(ms.indexOf(st.motion) + 1) % ms.length]; cmd({ cmd: 'set_motion', motion: n }, 'motion ' + n); }
    else if (k === 'c') cmd({ cmd: 'cat', on: !st.cat }, st.cat ? 'cat off' : 'cat on');
    else if (k === 'f') cmd({ cmd: 'fan', on: !st.fan }, st.fan ? 'fan off' : 'fan on');
    else if (k === 'x') cmd({ cmd: 'clear' }, 'clear room');
    else if (k === ' ') togglePause();
    else if (k === 'a') cmd({ cmd: 'autoplay', on: !st.autoplay }, 'auto-play');
    else handled = false;
    if (handled) e.preventDefault();
  });

  init();
})();
