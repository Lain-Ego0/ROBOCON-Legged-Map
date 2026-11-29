(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const fmtTime = (t) => {
    if (!isFinite(t)) t = 0;
    const m = Math.floor(t / 60), s = t % 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const statusZh = { storage: "在库", carried: "搬运中", home: "已归位", stack: "叠放", loose: "散落" };

  let config = null;
  let state = null;
  let mode = "logistics";
  let started = false;
  let paused = false;
  let cameraMode = "chase";
  let mapView = "mission";
  let routeDraft = [];          // waypoints inside the drawing overlay
  let drawCursor = null;        // rubber-band cursor in world coordinates
  let guideIndex = 0;
  let mapImg = null;
  let lastPoll = performance.now();
  let lastSimTime = 0;
  let simRate = 1.0;
  let errorHistory = [];
  let inlierHistory = [];
  let dragging = null;
  let toastTimer = null;
  let layoutEditing = false;
  let layoutConfirmed = false;
  let layoutDrag = null;
  let viewerErrorShown = false;

  const modeButtons = [];
  const treeNodes = new Map();
  const cargoCards = new Map();

  function toast(text, tone = "ok") {
    const el = $("#toast");
    el.textContent = text;
    el.style.borderColor = tone === "warn" ? "rgba(244,179,90,.6)" : "rgba(89,239,199,.45)";
    el.style.color = tone === "warn" ? "#f4b35a" : "#59efc7";
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  async function post(url, body) {
    try {
      const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
      if (!r.ok) throw new Error(await r.text());
      return await r.json().catch(() => ({}));
    } catch (e) {
      toast("请求失败: " + e.message, "warn");
      return null;
    }
  }

  // ------------------------------------------------------------- bootstrap
  async function boot() {
    try {
      config = await (await fetch("/api/config", { cache: "no-store" })).json();
    } catch {
      setTimeout(boot, 800);
      return;
    }
    buildModeButtons();
    buildLegend();
    buildTree();
    buildCargoGrid();
    mapImg = new Image();
    mapImg.src = "/map.png";
    layoutConfirmed = false;
    const startButton = $("#btnStart");
    startButton.disabled = true;
    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);
    bindControls();
    poll();
    setInterval(poll, 120);
    pollDepth();
    setInterval(pollDepth, 250);
  }

  function buildModeButtons() {
    const seg = $("#modeSeg");
    seg.innerHTML = "";
    for (const [id, m] of Object.entries(config.modes)) {
      const b = document.createElement("button");
      b.textContent = m.short;
      b.title = m.label;
      b.onclick = () => setMode(id);
      b.dataset.mode = id;
      seg.appendChild(b);
      modeButtons.push(b);
    }
    setModeUI("logistics");
  }

  function setModeUI(id) {
    mode = id;
    document.body.classList.toggle("mode-obstacle", id === "obstacle");
    document.body.classList.toggle("mode-mission", id !== "obstacle");
    for (const b of modeButtons) b.classList.toggle("on", b.dataset.mode === id);
    $("#modeDesc").textContent = config.modes[id]?.description || "";
    $("#manualPad").classList.toggle("show", id === "manual");
    if (id !== "logistics" && layoutEditing) {
      layoutEditing = false;
      $("#btnLayoutEdit").classList.remove("on");
      $("#btnLayoutConfirm").hidden = true;
      $("#layoutHint").hidden = true;
      $("#minimap").classList.remove("layout-editing");
    }
    $("#btnStart").disabled = (id === "logistics" && !layoutConfirmed)
      || (id === "obstacle" && !state?.obstacle?.route);
    $("#btnLayoutEdit").disabled = started || id !== "logistics";
    if (id === "manual") setCamera("wide");
    setMapView(id === "obstacle" ? "obstacle" : "mission");
    if (id === "obstacle") setTimeout(maybeShowGuide, 400);
  }

  function setMapView(view) {
    mapView = view;
    const label = $("#mapLabel");
    if (label) label.textContent = view === "obstacle" ? "OBSTACLE COURSE · 障碍赛区" : "MISSION FIELD · 任务赛区";
    resizeCanvas();
  }

  async function setMode(id) {
    if (mode === id) return;
    setModeUI(id);
    const ok = await post("/api/mode", { mode: id });
    if (ok) {
      started = false;
      paused = false;
      $("#btnStart").textContent = "启动自主任务";
      toast("切换模式 · " + config.modes[id].label);
    }
  }

  function buildLegend() {
    const box = $("#legend");
    box.innerHTML = "";
    for (const c of config.categories) {
      const d = document.createElement("div");
      d.className = "item";
      d.innerHTML = `<span class="dot" style="background:${c.color};box-shadow:0 0 8px ${c.color}66"></span><span>${c.zh}</span>`;
      box.appendChild(d);
    }
  }

  function buildTree() {
    const host = $("#tree");
    host.innerHTML = "";
    const walk = (node, depth, parent) => {
      const wrap = document.createElement("div");
      const row = document.createElement("div");
      row.className = "tree-node" + (node.leaf ? " leaf" : "");
      row.dataset.id = node.id;
      row.innerHTML = `<span class="junc"></span><span class="lbl">${node.label}</span>` +
        (node.hint ? `<span class="hint">${node.hint}</span>` : "");
      wrap.appendChild(row);
      treeNodes.set(node.id, row);
      if (node.children && node.children.length) {
        const kids = document.createElement("div");
        kids.className = "tree-children";
        for (const child of node.children) walk(child, depth + 1, kids);
        wrap.appendChild(kids);
      }
      parent.appendChild(wrap);
    };
    walk(config.tree, 0, host);
  }

  function updateTree(path, nodeStates) {
    for (const n of treeNodes.values()) {
      n.classList.remove("active", "done");
    }
    const active = new Set(path || []);
    for (const id of active) {
      const n = treeNodes.get(id);
      if (n) n.classList.add("active");
    }
    if (nodeStates) {
      for (const [id, val] of Object.entries(nodeStates)) {
        const n = treeNodes.get(id);
        if (n && val === "active") n.classList.add("active");
      }
    }
  }

  function buildCargoGrid() {
    const grid = $("#cargoGrid");
    grid.innerHTML = "";
    for (let i = 0; i < 8; i++) {
      const el = document.createElement("div");
      el.className = "cargo";
      el.innerHTML = `<span class="cat"></span><div class="meta"><b></b><span></span></div><em></em>`;
      grid.appendChild(el);
      cargoCards.set(i, el);
    }
  }

  function bindControls() {
    $("#btnStart").onclick = async () => {
      if (!layoutConfirmed && mode === "logistics") { toast("请先编辑并确认物资布置", "warn"); return; }
      if (mode === "obstacle" && !state?.obstacle?.route) { toast("请先点“绘制轨迹”画一条参考轨迹", "warn"); return; }
      const ok = await post("/api/mission", { action: "start" });
      if (ok) {
        started = true;
        paused = false;
        $("#btnPause").textContent = "暂停";
        $("#btnStart").textContent = "任务进行中";
        toast("自主任务已启动");
      }
    };
    $("#btnMission").onclick = async () => {
      if (!layoutConfirmed && mode === "logistics") { toast("请先编辑并确认物资布置", "warn"); return; }
      const ok = await post("/api/mission", { action: "start" });
      if (ok) {
        started = true;
        $("#btnStart").textContent = "任务进行中";
        toast("自主任务已启动");
      }
    };
    $("#btnPause").onclick = async () => {
      paused = !paused;
      await post("/api/mission", { action: paused ? "pause" : "resume" });
      $("#btnPause").textContent = paused ? "继续" : "暂停";
      toast(paused ? "仿真已暂停" : "仿真继续");
    };
    $("#btnReset").onclick = async () => {
      await post("/api/mission", { action: "reset" });
      started = false;
      paused = false;
      $("#btnPause").textContent = "暂停";
      $("#btnStart").textContent = "启动自主任务";
      toast("场景已重置");
    };
    $("#btnReloc").onclick = async () => {
      await post("/api/mission", { action: "relocalize" });
      toast("已触发 GLIM 全局重定位");
    };
    $("#btnLayoutEdit").onclick = () => {
      if (started || mode !== "logistics") return;
      layoutEditing = !layoutEditing;
      if (layoutEditing) {
        setMapView("mission");
        layoutConfirmed = false;
        $("#btnStart").disabled = true;
      }
      $("#btnLayoutEdit").classList.toggle("on", layoutEditing);
      $("#btnLayoutConfirm").hidden = !layoutEditing;
      $("#layoutHint").hidden = !layoutEditing;
      $("#minimap").classList.toggle("layout-editing", layoutEditing);
      drawMap();
    };
    $("#btnLayoutConfirm").onclick = async () => {
      const result = await post("/api/storage-layout", { storage: config.storage.map((p, id) => ({ id, x: p.x, y: p.y })) });
      if (!result) return;
      layoutConfirmed = true;
      layoutEditing = false;
      $("#btnLayoutEdit").classList.remove("on");
      $("#btnLayoutConfirm").hidden = true;
      $("#layoutHint").hidden = true;
      $("#minimap").classList.remove("layout-editing");
      $("#btnStart").disabled = false;
      drawMap();
      toast("物资布置已确认，可以启动任务");
    };
    $$(".cam").forEach((b) => {
      b.onclick = () => setCamera(b.dataset.cam);
    });
    $("#btnDrawRoute").onclick = () => openDrawOverlay();
    $("#btnDrawUndo").onclick = () => { routeDraft.pop(); drawOverlayScene(); };
    $("#btnDrawClear").onclick = () => { routeDraft = []; drawOverlayScene(); };
    $("#btnDrawCancel").onclick = () => closeDrawOverlay();
    $("#btnDrawDone").onclick = () => applyDraftRoute();
    $("#btnGuideSkip").onclick = () => closeGuide();
    $("#btnGuideNext").onclick = () => nextGuide();
    const mapCanvas = $("#minimap");
    const mapPoint = (event) => {
      const r = mapCanvas.getBoundingClientRect();
      const [x0, x1, y0, y1] = viewBounds();
      const pad = 8;
      const sx = (mapCanvas.width - pad * 2) / (x1 - x0);
      const sy = (mapCanvas.height - pad * 2) / (y1 - y0);
      const scale = Math.min(sx, sy);
      const ox = pad + ((mapCanvas.width - pad * 2) - (x1 - x0) * scale) / 2;
      const oy = pad + ((mapCanvas.height - pad * 2) - (y1 - y0) * scale) / 2;
      const px = (event.clientX - r.left) * mapCanvas.width / r.width;
      const py = (event.clientY - r.top) * mapCanvas.height / r.height;
      return [(px - ox) / scale + x0, y1 - (py - oy) / scale];
    };
    mapCanvas.addEventListener("pointerdown", (event) => {
      if (!layoutEditing || started) return;
      const [x, y] = mapPoint(event);
      const index = config.storage.findIndex((p) => Math.hypot(p.x - x, p.y - y) < 0.24);
      if (index < 0) return;
      layoutDrag = { index, pointerId: event.pointerId };
      mapCanvas.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    mapCanvas.addEventListener("pointermove", (event) => {
      if (!layoutDrag || event.pointerId !== layoutDrag.pointerId) return;
      let [x, y] = mapPoint(event);
      x = clamp(x, 8.2, 13.8); y = clamp(y, -1.8, 1.8);
      const slot = config.storage_slots.find((p) => Math.hypot(p.x - x, p.y - y) <= 0.28);
      if (slot) [x, y] = [slot.x, slot.y];
      config.storage[layoutDrag.index].x = x;
      config.storage[layoutDrag.index].y = y;
      layoutConfirmed = false;
      $("#btnStart").disabled = true;
      drawMap();
      event.preventDefault();
    });
    const finishLayoutDrag = (event) => {
      if (layoutDrag && event.pointerId === layoutDrag.pointerId) layoutDrag = null;
    };
    mapCanvas.addEventListener("pointerup", finishLayoutDrag);
    mapCanvas.addEventListener("pointercancel", finishLayoutDrag);
    // Manual key handling.
    const valid = new Set(["w", "a", "s", "d", "q", "e", "space", "shift"]);
    const pressed = new Set();
    const syncKeys = () => post("/api/keys", { keys: [...pressed] });
    const norm = (e) => ({ KeyW: "w", KeyS: "s", KeyA: "a", KeyD: "d", KeyQ: "q", KeyE: "e", Space: "space", ShiftLeft: "shift", ShiftRight: "shift" })[e.code] || e.key.toLowerCase();
    document.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      const k = norm(e);
      if (!valid.has(k) || mode !== "manual") return;
      e.preventDefault();
      if (!pressed.has(k)) { pressed.add(k); syncKeys(); }
    });
    document.addEventListener("keyup", (e) => {
      const k = norm(e);
      if (pressed.delete(k)) { e.preventDefault(); syncKeys(); }
    });
    window.addEventListener("blur", () => { if (pressed.size) { pressed.clear(); syncKeys(); } });
    $$(".manual-pad button").forEach((b) => {
      const k = b.dataset.key;
      const down = (e) => { e.preventDefault(); b.classList.add("on"); pressed.add(k); syncKeys(); };
      const up = () => { b.classList.remove("on"); pressed.delete(k); syncKeys(); };
      b.addEventListener("pointerdown", down);
      ["pointerup", "pointercancel", "pointerleave"].forEach((ev) => b.addEventListener(ev, up));
    });
    // Camera orbit drag is owned by the Three.js viewport module.
  }

  function setCamera(id, silent = false) {
    cameraMode = id;
    $$(".cam").forEach((b) => b.classList.toggle("active", b.dataset.cam === id));
    if (window.RoboconViewer && window.RoboconViewer.ready) window.RoboconViewer.setCamera(id);
  }

  function resizeCanvas() {
    const c = $("#minimap");
    const r = c.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const [x0, x1, y0, y1] = viewBounds();
    const cssW = Math.max(300, r.width || 320);
    const cssH = Math.max(150, Math.min(430, cssW * (y1 - y0) / (x1 - x0)));
    c.style.height = `${cssH}px`;
    c.width = Math.round(cssW * dpr);
    c.height = Math.round(cssH * dpr);
    drawMap();
  }

  // ------------------------------------------------------- depth camera panel
  function renderPerception(p) {
    if (!p) return;
    const dets = Array.isArray(p.detections) ? p.detections : [];
    const age = p.age == null ? "--" : `${Number(p.age).toFixed(2)} s`;
    $("#depthMeta").textContent = `D435i · ${p.hz ?? 10} Hz · ${dets.length} 个箱体 · 帧龄 ${age}`;
    const host = $("#depthDets");
    host.innerHTML = "";
    for (const det of dets.slice(0, 6)) {
      const cat = config.categories.find((c) => c.id === det.category);
      const chip = document.createElement("span");
      chip.className = "depth-chip";
      chip.style.borderLeftColor = cat?.color || "#59efc7";
      const pos = det.position || [0, 0, 0];
      chip.innerHTML = `${cat?.zh || det.category} (${Number(pos[0]).toFixed(2)},${Number(pos[1]).toFixed(2)})
        <em>${Number(det.confidence ?? 0).toFixed(2)}</em>`;
      host.appendChild(chip);
    }
  }

  function pollDepth() {
    const img = $("#depthImage");
    if (!img) return;
    const url = `/api/perception.jpg?t=${Date.now()}`;
    img.onload = () => { $("#depthEmpty").classList.add("hidden"); };
    img.onerror = () => { $("#depthEmpty").classList.remove("hidden"); };
    img.src = url;
  }

  // ------------------------------------------------------------------ poll
  async function poll() {
    let s;
    try {
      s = await (await fetch("/api/state", { cache: "no-store" })).json();
    } catch {
      $("#streamText").textContent = "RECONNECTING";
      $("#streamDot").classList.remove("on");
      return;
    }
    const now = performance.now();
    if (s.sim_time > lastSimTime) {
      const dt = (now - lastPoll) / 1000;
      simRate = clamp((s.sim_time - lastSimTime) / Math.max(dt, 1e-3), 0.1, 4);
    }
    lastSimTime = s.sim_time;
    lastPoll = now;
    state = s;
    if (s.mode && s.mode !== mode) {
      mode = s.mode;
      setModeUI(mode);
    }
    started = !!s.started;
    paused = !!s.paused;
    if (!layoutEditing && s.layout_confirmed !== undefined) layoutConfirmed = !!s.layout_confirmed;
    const hasRoute = mode !== "obstacle" || Boolean(state?.obstacle?.route);
    $("#btnStart").disabled = (mode === "logistics" && !layoutConfirmed) || !hasRoute;
    $("#btnLayoutEdit").disabled = started || mode !== "logistics";
    render();
  }

  function render() {
    if (!state || !config) return;
    const d = state.decision || {};
    const sc = state.score || {};
    const robot = state.robot || {};
    const loc = state.loc || {};
    // Header
    $("#timer").textContent = fmtTime(d.time || 0);
    $("#timerSub").textContent = d.finished ? "已结束" : (state.started ? (state.paused ? "已暂停" : "计时中") : "待机");
    const obstacle = mode === "obstacle";
    if (d.finished) {
      $("#btnStart").textContent = obstacle ? "轨迹完成" : "任务已结束";
      $("#btnMission").textContent = obstacle ? "轨迹完成" : "任务已结束";
    } else if (state.started) {
      $("#btnStart").textContent = state.paused ? "已暂停" : (obstacle ? "跟踪中" : "任务进行中");
      $("#btnMission").textContent = state.paused ? "已暂停" : (obstacle ? "跟踪中" : "任务进行中");
    } else {
      $("#btnStart").textContent = obstacle ? "开始跟踪" : "启动自主任务";
      $("#btnMission").textContent = obstacle ? "开始跟踪" : "开始任务";
    }
    $("#btnPause").textContent = state.paused ? "继续" : "暂停";
    $("#score").textContent = `${sc.total ?? 0}`;
    $("#carry").textContent = `${state.stats?.carried ?? 0} / 2`;
    $("#carrySub").textContent = (state.stats?.carried ?? 0) === 0 ? "空载" : "双吸盘";
    const locEl = $("#locState");
    const glim = loc.glim_status || {};
    const hasGlimPose = Boolean(glim.ready && loc.glim_valid && loc.glim_pose);
    const guard = loc.guard || "";
    const status = guard ? "定位异常" : hasGlimPose ? "GLIM 3D" : glim.ready && loc.glim_pose ? "GLIM 位姿过期" : glim.ready ? "GLIM 初始化" : "GLIM 未运行";
    locEl.textContent = status;
    locEl.className = guard ? "red" : hasGlimPose ? "mint" : glim.ready ? "amber" : "red";
    $("#locErr").textContent = guard || (loc.glim_error == null ? "等待有效位姿" : `误差 ${loc.glim_error.toFixed(3)} m`);
    $("#hudLoc").textContent = status;
    $("#hudLocHz").textContent = guard ? "GUARD" : hasGlimPose ? `${(loc.glim_latency_ms ?? 0).toFixed(0)} ms` : "等待初始化";
    const dot = $("#locDot");
    dot.className = "dot" + (guard ? " bad" : hasGlimPose ? "" : glim.ready ? " warn" : " bad");
    $("#hudErr").textContent = loc.glim_error == null ? "--" : `${loc.glim_error.toFixed(3)} m`;
    $("#hudInlier").textContent = `${glim.processed_scans ?? 0}`;
    $("#hudRmse").textContent = `${glim.dropped_scans ?? 0}`;
    $("#inlierBar").style.width = `${clamp((glim.ready ? 100 : 0), 0, 100)}%`;
    // Phase
    const task = d.task;
    $("#phase").textContent = task?.note || d.status || "待机";
    $("#phaseSub").textContent = d.finished
      ? (mode === "obstacle" ? "参考轨迹已完成" : "任务结束")
      : (d.reason || "等待自主任务启动");
    // Telemetry
    const cmd = robot.command || [0, 0, 0];
    const vel = robot.velocity || [0, 0];
    setBar("#barVx", cmd[0], 1.15, "#valVx");
    setBar("#barVy", cmd[1], 0.55, "#valVy");
    setBar("#barWz", cmd[2], 1.2, "#valWz");
    $("#valSpeed").textContent = Math.hypot(vel[0], vel[1]).toFixed(2);
    $("#valZ").textContent = (robot.z ?? 0).toFixed(2);
    $("#valDist").textContent = (state.stats?.distance ?? 0).toFixed(1);
    // Decision tree
    updateTree(d.decision_path, d.node_states);
    $("#decisionReason").textContent = d.reason || "等待决策树";
    renderPerception(state.perception);
    if (task) {
      const labels = { pick: "取箱任务", deliver: "投放任务", return: "返回任务", tour: "航线任务" };
      $("#taskName").textContent = labels[task.kind] || task.kind || "任务";
      $("#taskState").textContent = (task.state || "").toUpperCase();
      $("#taskNote").textContent = task.note || "—";
      const prog = task.timeout > 0 ? clamp((task.elapsed || 0) / task.timeout * 100, 0, 100) : 0;
      $("#taskBar").style.width = `${prog}%`;
    } else {
      $("#taskName").textContent = "—"; $("#taskState").textContent = "IDLE";
      $("#taskNote").textContent = "决策树空闲"; $("#taskBar").style.width = "0%";
    }
    // Cargo
    for (const c of state.cargo || []) {
      const el = cargoCards.get(c.id);
      if (!el) continue;
      const cat = config.categories.find((x) => x.id === c.category);
      el.querySelector(".cat").style.background = cat?.color || "#888";
      el.querySelector("b").textContent = cat?.zh || c.category;
      el.querySelector(".meta span").textContent = `#${c.id} · ${statusZh[c.status] || c.status}`;
      const item = (state.score?.items || []).find((x) => x.id === c.id);
      el.querySelector("em").textContent = item ? `+${item.points}` : "";
      el.className = "cargo" + (c.status === "carried" ? " carried" : c.status === "home" || c.status === "stack" ? " home" : c.status === "loose" ? " loose" : "");
    }
    // KV
    $("#kvEst").textContent = fmtPose(loc.glim_pose);
    $("#kvGt").textContent = fmtPose(robot.gt);
    $("#kvYawErr").textContent = loc.glim_yaw_error == null ? "--" : `${(loc.glim_yaw_error * 180 / Math.PI).toFixed(1)}°`;
    $("#kvCorr").textContent = `${glim.processed_scans ?? 0} / ${glim.dropped_scans ?? 0}`;
    $("#kvLatency").textContent = loc.glim_latency_ms == null ? "--" : `${loc.glim_latency_ms.toFixed(0)} ms`;
    // Obstacle-only panels
    if (obstacle && state.obstacle) renderObstacle(state.obstacle);
    // Logs
    renderLogs(d.logs || []);
    // Renderer status: the image stream is replaced by the WebAssembly viewport.
    const vr = window.RoboconViewer;
    const rendererOk = !!vr?.ready;
    $("#streamDot").classList.toggle("on", rendererOk && !state.error);
    if (state.error) $("#streamText").textContent = "SIM ERROR";
    else if (vr?.error) $("#streamText").textContent = "VIEWER ERROR";
    else if (!rendererOk) $("#streamText").textContent = "WASM LOADING";
    else $("#streamText").textContent = "MUJOCO WASM · THREE.JS";
    const vfps = vr?.ready ? Math.round(vr.fps || 0) : 0;
    $("#simFps").textContent = `SIM ${(simRate * 50).toFixed(0)} Hz · VIEW ${vfps} FPS · ${state.paused ? "PAUSED" : "RUNNING"}`;
    $("#policyInfo").textContent = config.policy || "S-DOG POLICY";
    if (state.error) toast("仿真错误: " + state.error, "warn");
    if (vr?.error && !viewerErrorShown) { viewerErrorShown = true; toast("渲染器: " + vr.error, "warn"); }
    // history for scan chart
    errorHistory.push(loc.glim_error ?? 0); inlierHistory.push(glim.ready ? 1 : 0);
    if (errorHistory.length > 140) { errorHistory.shift(); inlierHistory.shift(); }
    drawScanChart();
    drawMap();
  }

  // ------------------------------------------------------------- obstacle
  function renderObstacle(ob) {
    const route = ob.route || null;
    const terrain = ob.terrain || {};
    const total = route?.total || 0;
    const hasRoute = Boolean(route);
    const status = $("#routeStatus");
    if (status) {
      status.textContent = hasRoute
        ? `已应用参考轨迹 · ${total.toFixed(1)} m · ${(route.points || []).length} 航点`
        : "未绘制参考轨迹 · 点右上角“绘制轨迹”";
    }
    $("#routeName").textContent = hasRoute ? route.name : "—";
    $("#routeProgress").textContent = `${(route?.progress || 0).toFixed(1)} / ${total.toFixed(1)}`;
    $("#routeBar").style.width = `${clamp(((route.progress || 0) / Math.max(total, 0.1)) * 100, 0, 100)}%`;
    $("#kvRemain").textContent = `${(route.remain || 0).toFixed(2)} m`;
    $("#kvCross").textContent = `${(route.cross_track || 0).toFixed(3)} m`;
    $("#kvHead").textContent = `${(route.heading_error || 0).toFixed(1)}°`;
    const cmd = state.robot?.command || [0, 0, 0];
    $("#kvCmd").textContent = `vx ${cmd[0].toFixed(2)} · ωz ${cmd[2].toFixed(2)}`;
    $("#kvRise").textContent = `${(terrain.rise || 0).toFixed(3)} m`;
    $("#kvDrop").textContent = `${(terrain.drop || 0).toFixed(3)} m`;
    $("#kvKnown").textContent = `${Math.round((terrain.known_ratio || 0) * 100)} %`;
    $("#kvScale").textContent = `${(terrain.speed_scale ?? 1).toFixed(2)}`;
    $("#terrainScale").textContent = `${(terrain.speed_scale ?? 1).toFixed(2)}`;
    $("#terrainNote").textContent = terrain.blocked ? "BLOCKED" : ((terrain.speed_scale ?? 1) < 0.9 ? "SLOW" : "CLEAR");
    $("#elevTag").textContent = `${terrain.resolution ?? 0.06} m`;
    drawElevation(terrain, route);
  }

  function drawElevation(terrain, route) {
    const c = $("#elevCanvas");
    if (!c || !terrain.grid || !terrain.cols) return;
    const rows = terrain.rows || terrain.grid.length;
    const cols = terrain.cols || terrain.grid[0].length;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssW = c.clientWidth || 360;
    const cssH = Math.round(cssW * (rows / cols));
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
      c.style.height = `${cssH}px`;
    }
    const ctx = c.getContext("2d");
    const cellW = c.width / cols;
    const cellH = c.height / rows;
    ctx.clearRect(0, 0, c.width, c.height);
    for (let r = 0; r < rows; r++) {
      const row = terrain.grid[r];
      for (let col = 0; col < cols; col++) {
        const h = row[col];
        let color;
        if (h < -0.5) color = "#0a0f16";
        else if (h < 0.08) color = "#13324a";
        else if (h < 0.22) color = "#1f6f7a";
        else if (h < 0.45) color = "#4fb45f";
        else if (h < 0.75) color = "#d9a13a";
        else color = "#d05050";
        ctx.fillStyle = color;
        ctx.fillRect(col * cellW, (rows - 1 - r) * cellH, cellW + 0.6, cellH + 0.6);
      }
    }
    const bounds = config?.bounds || [-7.35, 14.35, -3.15, 3.15];
    const [x0, x1, y0, y1] = bounds;
    const X = (x) => ((x - x0) / (x1 - x0)) * c.width;
    const Y = (y) => ((y1 - y) / (y1 - y0)) * c.height;
    const pts = route.points || [];
    if (pts.length > 1) {
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
      ctx.strokeStyle = "rgba(89,239,199,.55)";
      ctx.lineWidth = Math.max(1.2, c.width * 0.004);
      ctx.setLineDash([c.width * 0.012, c.width * 0.008]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const est = state.robot?.est;
    if (est) {
      const px = X(est[0]), py = Y(est[1]);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(-(est[2] || 0));
      ctx.beginPath();
      ctx.moveTo(0, -c.width * 0.016);
      ctx.lineTo(c.width * 0.011, c.width * 0.012);
      ctx.lineTo(-c.width * 0.011, c.width * 0.012);
      ctx.closePath();
      ctx.fillStyle = "#59efc7";
      ctx.fill();
      ctx.restore();
    }
    const look = route.lookahead;
    if (look) {
      ctx.beginPath();
      ctx.arc(X(look[0]), Y(look[1]), Math.max(2, c.width * 0.008), 0, Math.PI * 2);
      ctx.strokeStyle = "#f4b35a";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }


  // ------------------------------------------------------- route drawing
  const DRAW_BOUNDS = [-7.2, 7.6, -3.0, 3.0];

  function drawView(w, h) {
    const [x0, x1, y0, y1] = DRAW_BOUNDS;
    const pad = 12;
    const s = Math.min((w - pad * 2) / (x1 - x0), (h - pad * 2) / (y1 - y0));
    const ox = pad + ((w - pad * 2) - (x1 - x0) * s) / 2;
    const oy = pad + ((h - pad * 2) - (y1 - y0) * s) / 2;
    return { s, ox, oy, x0, x1, y0, y1, X: (x) => ox + (x - x0) * s, Y: (y) => oy + (y1 - y) * s };
  }

  function drawWorld(e) {
    const c = $("#drawCanvas");
    const r = c.getBoundingClientRect();
    const v = drawView(c.width, c.height);
    const px = (e.clientX - r.left) * c.width / r.width;
    const py = (e.clientY - r.top) * c.height / r.height;
    return [(px - v.ox) / v.s + v.x0, v.y1 - (py - v.oy) / v.s];
  }

  function openDrawOverlay() {
    if (mode !== "obstacle") { toast("请先切到障碍赛模式", "warn"); return; }
    routeDraft = [];
    drawCursor = null;
    const overlay = $("#drawOverlay");
    overlay.hidden = false;
    const c = $("#drawCanvas");
    c.onclick = (e) => { routeDraft.push(drawWorld(e)); drawOverlayScene(); };
    c.ondblclick = (e) => { e.preventDefault(); applyDraftRoute(); };
    c.onmousemove = (e) => { drawCursor = drawWorld(e); drawOverlayScene(); };
    c.onmouseleave = () => { drawCursor = null; drawOverlayScene(); };
    requestAnimationFrame(() => { sizeDrawCanvas(); drawOverlayScene(); });
  }

  function closeDrawOverlay() {
    $("#drawOverlay").hidden = true;
    routeDraft = [];
    drawCursor = null;
    drawMap();
  }

  function sizeDrawCanvas() {
    const c = $("#drawCanvas");
    if (!c) return;
    const r = c.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.max(480, Math.round(r.width * dpr));
    c.height = Math.max(320, Math.round(r.height * dpr));
  }

  function drawOverlayScene() {
    const c = $("#drawCanvas");
    if (!c) return;
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#05090f"; ctx.fillRect(0, 0, w, h);
    const v = drawView(w, h);
    if (mapImg && mapImg.complete) {
      const iw = mapImg.naturalWidth, ih = mapImg.naturalHeight;
      const [wx0, wx1, wy0, wy1] = WORLD;
      ctx.globalAlpha = 0.95;
      ctx.drawImage(mapImg,
        (v.x0 - wx0) / (wx1 - wx0) * iw, (wy1 - v.y1) / (wy1 - wy0) * ih,
        (v.x1 - v.x0) / (wx1 - wx0) * iw, (v.y1 - v.y0) / (wy1 - wy0) * ih,
        v.ox, v.oy, (v.x1 - v.x0) * v.s, (v.y1 - v.y0) * v.s);
      ctx.globalAlpha = 1;
    }
    // existing applied route, faint
    const applied = state?.obstacle?.route?.points || [];
    if (applied.length > 1) {
      ctx.beginPath();
      applied.forEach((p, i) => i ? ctx.lineTo(v.X(p[0]), v.Y(p[1])) : ctx.moveTo(v.X(p[0]), v.Y(p[1])));
      ctx.strokeStyle = "rgba(89,239,199,.35)"; ctx.lineWidth = Math.max(1.5, v.s * 0.012);
      ctx.stroke();
    }
    // draft
    if (routeDraft.length) {
      ctx.beginPath();
      routeDraft.forEach((p, i) => i ? ctx.lineTo(v.X(p[0]), v.Y(p[1])) : ctx.moveTo(v.X(p[0]), v.Y(p[1])));
      ctx.strokeStyle = "#f4b35a"; ctx.lineWidth = Math.max(2, v.s * 0.018);
      ctx.stroke();
      for (const [px, py] of routeDraft) {
        ctx.beginPath(); ctx.arc(v.X(px), v.Y(py), Math.max(3, v.s * 0.05), 0, Math.PI * 2);
        ctx.fillStyle = "#ffd08a"; ctx.fill();
        ctx.strokeStyle = "#1a1206"; ctx.lineWidth = 1; ctx.stroke();
      }
      if (drawCursor) {
        const last = routeDraft[routeDraft.length - 1];
        ctx.beginPath();
        ctx.moveTo(v.X(last[0]), v.Y(last[1]));
        ctx.lineTo(v.X(drawCursor[0]), v.Y(drawCursor[1]));
        ctx.strokeStyle = "rgba(244,179,90,.55)"; ctx.lineWidth = 1.6;
        ctx.setLineDash([6, 5]); ctx.stroke(); ctx.setLineDash([]);
      }
    }
    const length = routeDraft.reduce((acc, p, i) => i
      ? acc + Math.hypot(p[0] - routeDraft[i - 1][0], p[1] - routeDraft[i - 1][1]) : 0, 0);
    $("#drawInfo").textContent = `${routeDraft.length} 个航点 · ${length.toFixed(1)} m`;
    $("#btnDrawDone").disabled = routeDraft.length < 2;
    $("#btnDrawUndo").disabled = routeDraft.length === 0;
    $("#btnDrawClear").disabled = routeDraft.length === 0;
  }

  async function applyDraftRoute() {
    if (routeDraft.length < 2) { toast("至少添加两个航点", "warn"); return; }
    const ok = await post("/api/route", { points: routeDraft });
    if (ok && ok.ok) {
      closeDrawOverlay();
      toast(`参考轨迹已应用 · ${ok.route?.length ?? 0} m`);
    }
  }

  // ------------------------------------------------------------- guide
  const GUIDE_STEPS = [
    ["切到障碍赛", "在左上角“任务模式”里选择“障碍赛”。场地态势会自动切到障碍赛场地，任务赛的物资/决策树面板会隐藏。"],
    ["绘制参考轨迹", "点场地态势右上角的“绘制轨迹”，会弹出放大的地图：点击添加航点，双击或“完成并应用”结束。"],
    ["开始跟踪", "点“开始跟踪”。机器人用 GLIM 定位跟踪轨迹，并按高程图在障碍前自动降速。"],
  ];

  function guideSeen() {
    try { return localStorage.getItem("robocon.guide.obstacle") === "1"; } catch { return true; }
  }

  function maybeShowGuide() {
    if (mode !== "obstacle" || guideSeen()) return;
    showGuide(0);
  }

  function showGuide(index) {
    guideIndex = index;
    const [title, body] = GUIDE_STEPS[index];
    $("#guideStep").textContent = `${index + 1} / ${GUIDE_STEPS.length}`;
    $("#guideTitle").textContent = title;
    $("#guideBody").textContent = body;
    $("#btnGuideNext").textContent = index + 1 >= GUIDE_STEPS.length ? "完成" : "下一步";
    $("#guideModal").hidden = false;
  }

  function nextGuide() {
    if (guideIndex + 1 >= GUIDE_STEPS.length) { closeGuide(); return; }
    showGuide(guideIndex + 1);
  }

  function closeGuide() {
    $("#guideModal").hidden = true;
    try { localStorage.setItem("robocon.guide.obstacle", "1"); } catch { /* ignore */ }
  }

  function fmtPose(p) {
    if (!p) return "--";
    return `${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${(p[2] * 180 / Math.PI).toFixed(0)}°`;
  }

  function setBar(sel, value, limit, valSel) {
    const bar = $(sel);
    if (!bar) return;
    const pct = clamp(Math.abs(value) / limit * 50, 0, 50);
    bar.style.width = `${pct * 2}%`;
    bar.style.marginLeft = value < 0 ? `${50 - pct * 2}%` : "50%";
    bar.style.background = value < 0 ? "linear-gradient(90deg,#f4b35a,#ff8a5c)" : "linear-gradient(90deg,#58b6ff,#59efc7)";
    if (valSel) $(valSel).textContent = value.toFixed(2);
  }

  function renderLogs(logs) {
    const box = $("#logs");
    const rows = logs.slice(-9).reverse();
    box.innerHTML = rows.map((l) => `<div class="log ${l.kind}"><span class="t">${fmtTime(l.t).slice(0,5)}</span><span class="k"></span><span>${escapeHtml(l.text)}</span></div>`).join("");
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ---------------------------------------------------------------- minimap
  const WORLD = [-7.35, 14.35, -3.15, 3.15];
  function viewBounds() {
    if (mode !== "obstacle") return [7.05, 14.32, -2.28, 2.28];
    return [-7.2, 7.6, -3.0, 3.0];
  }

  function drawMap() {
    const c = $("#minimap");
    if (!c) return;
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);
    const [x0, x1, y0, y1] = viewBounds();
    const pad = 8;
    const sx = (w - pad * 2) / (x1 - x0);
    const sy = (h - pad * 2) / (y1 - y0);
    const s = Math.min(sx, sy);
    const ox = pad + ((w - pad * 2) - (x1 - x0) * s) / 2;
    const oy = pad + ((h - pad * 2) - (y1 - y0) * s) / 2;
    const X = (x) => ox + (x - x0) * s;
    const Y = (y) => oy + (y1 - y) * s;
    // background image crop
    if (mapImg && mapImg.complete) {
      const iw = mapImg.naturalWidth, ih = mapImg.naturalHeight;
      const [wx0, wx1, wy0, wy1] = WORLD;
      const srcX = (x0 - wx0) / (wx1 - wx0) * iw;
      const srcY = (wy1 - y1) / (wy1 - wy0) * ih;
      const srcW = (x1 - x0) / (wx1 - wx0) * iw;
      const srcH = (y1 - y0) / (wy1 - wy0) * ih;
      ctx.globalAlpha = 0.92;
      ctx.drawImage(mapImg, srcX, srcY, srcW, srcH, ox, oy, (x1 - x0) * s, (y1 - y0) * s);
      ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = "#050a10"; ctx.fillRect(0, 0, w, h);
    }
    // Home zones pulse (mission field only)
    const t = performance.now() / 900;
    const obstacle = mode === "obstacle";
    if (config && !obstacle) {
      for (const [cat, p] of Object.entries(config.home)) {
        const color = config.categories.find((x) => x.id === cat)?.color || "#fff";
        ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, s * 0.018);
        ctx.globalAlpha = 0.55 + 0.35 * Math.sin(t + p[1]);
        ctx.strokeRect(X(p[0] - 0.15), Y(p[1] + 0.15), 0.3 * s, 0.3 * s);
        ctx.globalAlpha = 1;
      }
    }
    // Reference route (obstacle) + draft stroke
    if (obstacle) {
      const route = state?.obstacle?.route;
      if (route?.points?.length > 1) {
        ctx.beginPath();
        route.points.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
        ctx.strokeStyle = "rgba(89,239,199,.9)"; ctx.lineWidth = Math.max(1.8, s * 0.016);
        ctx.stroke();
        for (let i = 0; i < route.points.length; i += 10) {
          const [px, py] = route.points[i];
          ctx.beginPath(); ctx.arc(X(px), Y(py), Math.max(1.4, s * 0.012), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(89,239,199,.75)"; ctx.fill();
        }
      }
    }
    // Path
    const path = obstacle ? [] : (state?.path || []);
    if (path.length > 1) {
      ctx.beginPath();
      path.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.strokeStyle = "rgba(88,182,255,.8)"; ctx.lineWidth = Math.max(1.5, s * 0.012);
      ctx.setLineDash([s * 0.12, s * 0.08]); ctx.stroke(); ctx.setLineDash([]);
    }
    if (state?.target && !obstacle) {
      const [tx, ty] = state.target;
      ctx.strokeStyle = "#f4b35a"; ctx.lineWidth = Math.max(1.4, s * 0.01);
      ctx.beginPath(); ctx.arc(X(tx), Y(ty), Math.max(3, s * 0.11), 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(tx) - s * 0.18, Y(ty)); ctx.lineTo(X(tx) + s * 0.18, Y(ty));
      ctx.moveTo(X(tx), Y(ty) - s * 0.18); ctx.lineTo(X(tx), Y(ty) + s * 0.18); ctx.stroke();
    }
    // Scan points transformed by estimated pose
    const loc = state?.loc;
    if (loc && loc.scan && loc.scan.length) {
      const ex = state.robot?.est?.[0] ?? 0, ey = state.robot?.est?.[1] ?? 0, eyaw = state.robot?.est?.[2] ?? 0;
      const c0 = Math.cos(eyaw), s0 = Math.sin(eyaw);
      ctx.fillStyle = "rgba(120,190,220,.55)";
      for (const [px, py] of loc.scan) {
        const wx = ex + c0 * px - s0 * py, wy = ey + s0 * px + c0 * py;
        ctx.fillRect(X(wx), Y(wy), Math.max(1, s * 0.012), Math.max(1, s * 0.012));
      }
    }
    // Trail: navigation is 3-D, so prefer the GLIM path.  The legacy 2-D
    // localizer trail is only a fallback while GLIM is still initialising.
    const trail = (loc?.glim_trajectory?.length > 1) ? loc.glim_trajectory : loc?.trajectory;
    if (trail?.length > 1) {
      ctx.beginPath();
      trail.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.strokeStyle = "rgba(89,239,199,.35)"; ctx.lineWidth = Math.max(1, s * 0.008); ctx.stroke();
    }
    // Cargo (mission only)
    const cargoForMap = obstacle ? [] : layoutEditing
      ? config.storage.map((p, id) => ({ id, category: p.category, status: "storage", pos: [p.x, p.y] }))
      : (state?.cargo || []);
    for (const c of cargoForMap) {
      const cat = config.categories.find((x) => x.id === c.category);
      const color = cat?.color || "#aaa";
      const [bx, by] = c.pos;
      ctx.fillStyle = color;
      ctx.globalAlpha = c.status === "carried" ? 0.95 : 0.8;
      ctx.fillRect(X(bx - 0.1), Y(by + 0.1), 0.2 * s, 0.2 * s);
      if (layoutEditing) {
        ctx.strokeStyle = "#f5f7f8"; ctx.lineWidth = Math.max(1, s * 0.012);
        ctx.strokeRect(X(bx - 0.1), Y(by + 0.1), 0.2 * s, 0.2 * s);
        ctx.fillStyle = "#101820"; ctx.font = `${Math.max(9, s * 0.12)}px sans-serif`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(String(c.id + 1), X(bx), Y(by));
      }
      ctx.globalAlpha = 1;
      if (c.status === "carried") {
        ctx.strokeStyle = "#59efc7"; ctx.lineWidth = 2;
        ctx.strokeRect(X(bx - 0.15), Y(by + 0.15), 0.3 * s, 0.3 * s);
      }
    }
    // Robot
    if (state?.robot?.est) {
      const [rx, ry, ryaw] = state.robot.est;
      const size = Math.max(5, s * 0.24);
      ctx.save(); ctx.translate(X(rx), Y(ry)); ctx.rotate(-ryaw + Math.PI / 2);
      ctx.shadowColor = "#59efc7"; ctx.shadowBlur = 12;
      ctx.fillStyle = "#59efc7";
      ctx.beginPath(); ctx.moveTo(0, -size); ctx.lineTo(size * 0.62, size * 0.7); ctx.lineTo(0, size * 0.34); ctx.lineTo(-size * 0.62, size * 0.7); ctx.closePath(); ctx.fill();
      ctx.restore();
      ctx.strokeStyle = "rgba(89,239,199,.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(X(rx), Y(ry), size * 1.9, 0, Math.PI * 2); ctx.stroke();
    }
  }

  // ------------------------------------------------------------- scan chart
  function drawScanChart() {
    const c = $("#scanChart");
    if (!c) return;
    const r = c.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)) {
      c.width = Math.max(80, Math.round(r.width * dpr));
      c.height = Math.max(50, Math.round(r.height * dpr));
    }
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(80,130,160,.12)"; ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) { const y = h * i / 4; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    const draw = (arr, max, color, fill) => {
      if (arr.length < 2) return;
      ctx.beginPath();
      arr.forEach((v, i) => {
        const x = i / (arr.length - 1) * w;
        const y = h - clamp(v / max, 0, 1) * (h - 4) - 2;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.stroke();
      if (fill) {
        ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill();
      }
    };
    draw(errorHistory, 0.35, "#f4b35a", "rgba(244,179,90,.08)");
    draw(inlierHistory, 1, "#59efc7", "rgba(89,239,199,.07)");
    ctx.font = `${9 * dpr}px monospace`;
    ctx.fillStyle = "#f4b35a"; ctx.fillText("ERR", 5 * dpr, 11 * dpr);
    ctx.fillStyle = "#59efc7"; ctx.fillText("INLIERS", 34 * dpr, 11 * dpr);
  }

  boot();
})();
