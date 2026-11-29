/* Obstacle-course dashboard: reference route + elevation map + GLIM health. */
(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmt = (v, n = 2) => (Number.isFinite(v) ? Number(v).toFixed(n) : "--");

  let config = null;
  let state = null;
  let paused = false;
  let started = false;
  let lastPoll = performance.now();
  let lastSim = 0;
  let simRate = 1;
  let elevCanvas = null;

  function toast(text, tone = "ok") {
    const el = $("#toast");
    if (!el) return;
    el.textContent = text;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 2000);
  }

  async function post(url, body) {
    try {
      const r = await fetch(url, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      if (!r.ok) throw new Error(await r.text());
      return await r.json().catch(() => ({}));
    } catch (e) {
      toast("请求失败: " + e.message, "warn");
      return null;
    }
  }

  async function boot() {
    try {
      config = await (await fetch("/api/config", { cache: "no-store" })).json();
    } catch {
      setTimeout(boot, 800);
      return;
    }
    $("#kvPolicy").textContent = config.policy || "--";
    if (config.policy_note) $("#policyNote").textContent = config.policy_note + "（先作为通过性测试基线）";
    if (config.route) {
      $("#routeName").textContent = config.route.name || "route";
      $("#progress").textContent = `0.0 / ${fmt(config.route.length, 1)}`;
    }
    $("#elevTag").textContent = `${config.elevation?.resolution ?? 0.06} m`;
    elevCanvas = $("#elevCanvas");
    bind();
    poll();
    setInterval(poll, 120);
  }

  function bind() {
    $("#btnStart").onclick = async () => {
      const ok = await post("/api/obstacle", { action: "start" });
      if (ok && ok.ok) { started = true; toast("参考轨迹跟踪已启动"); }
      else if (ok && ok.error) toast(ok.error, "warn");
    };
    $("#btnPause").onclick = async () => {
      paused = !paused;
      await post("/api/obstacle", { action: paused ? "pause" : "resume" });
      $("#btnPause").textContent = paused ? "继续" : "暂停";
    };
    $("#btnReset").onclick = async () => {
      await post("/api/obstacle", { action: "reset" });
      started = false; paused = false;
      $("#btnPause").textContent = "暂停";
      $("#btnStart").textContent = "开始跟踪";
      toast("场景已重置");
    };
    $$(".cam").forEach((b) => {
      b.onclick = () => {
        $$(".cam").forEach((x) => x.classList.toggle("active", x === b));
        post("/api/camera", { mode: b.dataset.cam });
      };
    });
  }

  async function poll() {
    let s;
    try {
      s = await (await fetch("/api/state", { cache: "no-store" })).json();
    } catch {
      $("#streamText").textContent = "RECONNECTING";
      return;
    }
    const now = performance.now();
    if (s.sim_time > lastSim) simRate = clamp((s.sim_time - lastSim) / Math.max((now - lastPoll) / 1000, 1e-3), 0.1, 4);
    lastSim = s.sim_time; lastPoll = now; state = s;
    started = !!s.started; paused = !!s.paused;
    render();
  }

  function render() {
    if (!config || !state) return;
    const d = state.route || {};
    const t = state.terrain || {};
    const loc = state.loc || {};
    const robot = state.robot || {};

    $("#timer").textContent = fmtTime(state.sim_time || 0);
    $("#timerSub").textContent = state.started ? (state.paused ? "已暂停" : "跟踪中") : "待机";
    const total = config.route?.length || d.total || 0;
    $("#progress").textContent = `${fmt(d.progress, 1)} / ${fmt(total, 1)}`;
    $("#locState").textContent = loc.glim_valid ? "GLIM 3D" : "位姿过期";
    $("#locState").className = loc.glim_valid ? "mint" : "amber";
    $("#locErr").textContent = loc.glim_error == null ? "误差 --" : `误差 ${fmt(loc.glim_error, 3)} m`;
    $("#terrainScale").textContent = fmt(t.speed_scale, 2);
    $("#terrainNote").textContent = t.blocked ? "BLOCKED" : (t.speed_scale < 0.9 ? "SLOW" : "CLEAR");

    const bar = $("#routeBar");
    if (bar) bar.style.width = `${clamp((d.progress / Math.max(total, 0.1)) * 100, 0, 100)}%`;
    $("#kvRemain").textContent = `${fmt(d.remain, 2)} m`;
    $("#kvCross").textContent = `${fmt(d.cross_track, 3)} m`;
    $("#kvHead").textContent = `${fmt(d.heading_error, 1)}°`;
    const cmd = robot.command || [0, 0, 0];
    $("#kvCmd").textContent = `vx ${fmt(cmd[0], 2)} · ωz ${fmt(cmd[2], 2)}`;
    $("#kvRise").textContent = `${fmt(t.rise, 3)} m`;
    $("#kvDrop").textContent = `${fmt(t.drop, 3)} m`;
    $("#kvKnown").textContent = `${fmt((t.known_ratio || 0) * 100, 0)} %`;
    $("#kvScale").textContent = fmt(t.speed_scale, 2);

    // HUD
    $("#hudLoc").textContent = loc.glim_valid ? "TRACKING" : "STALE";
    $("#hudLocHz").textContent = loc.glim_age_ms == null ? "--" : `${fmt(loc.glim_age_ms, 0)} ms`;
    $("#hudErr").textContent = loc.glim_error == null ? "--" : `${fmt(loc.glim_error, 3)} m`;
    $("#hudScan").textContent = `${loc.glim_status?.processed_scans ?? 0}`;
    $("#hudDrop").textContent = `${loc.glim_status?.dropped_scans ?? 0}`;
    $("#inlierBar").style.width = `${clamp(100 - (loc.glim_error || 0) * 200, 5, 100)}%`;
    $("#locDot").className = "dot" + (loc.glim_valid ? "" : " warn");
    $("#phase").textContent = d.done ? "轨迹完成" : (state.started ? (state.paused ? "已暂停" : "跟踪参考轨迹") : "待机");
    $("#phaseSub").textContent = d.done ? "参考轨迹已走完" : `剩余 ${fmt(d.remain, 1)} m · 横向偏差 ${fmt(d.cross_track, 2)} m`;

    $("#barVx").style.width = `${clamp(Math.abs(cmd[0]) / 1.15 * 100, 0, 100)}%`;
    $("#barVy").style.width = `${clamp(Math.abs(cmd[1]) / 0.55 * 100, 0, 100)}%`;
    $("#barWz").style.width = `${clamp(Math.abs(cmd[2]) / 1.2 * 100, 0, 100)}%`;
    $("#valVx").textContent = fmt(cmd[0], 2);
    $("#valVy").textContent = fmt(cmd[1], 2);
    $("#valWz").textContent = fmt(cmd[2], 2);
    const vel = robot.velocity || [0, 0];
    $("#valSpeed").textContent = fmt(Math.hypot(vel[0], vel[1]), 2);
    $("#valZ").textContent = fmt(robot.z, 3);
    $("#valDist").textContent = fmt(state.stats?.distance, 1);

    $("#kvEst").textContent = fmtPose(loc.glim_pose);
    $("#kvGt").textContent = fmtPose(robot.gt);
    $("#kvAge").textContent = loc.glim_age_ms == null ? "--" : `${fmt(loc.glim_age_ms, 0)} ms`;
    $("#kvGuard").textContent = loc.guard || "OK";
    $("#streamText").textContent = `SIM ${Math.round(simRate * 50)} Hz · VIEW ${Math.round(window.RoboconViewer?.fps || 0)} FPS`;
    $("#streamDot").classList.toggle("on", !!window.RoboconViewer?.ready && !state.error);

    renderLogs(state.logs || []);
    drawElevation();
  }

  function fmtPose(p) {
    if (!p) return "--";
    return `${fmt(p[0], 2)}, ${fmt(p[1], 2)}, ${fmt((p[2] || 0) * 180 / Math.PI, 0)}°`;
  }

  function fmtTime(t) {
    const m = Math.floor(t / 60), s = t % 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
  }

  function renderLogs(logs) {
    const host = $("#logs");
    if (!host) return;
    host.innerHTML = "";
    for (const item of logs.slice(-10)) {
      const el = document.createElement("div");
      el.className = "log";
      el.innerHTML = `<span class="t">${fmt(item.t, 0)}</span><span>${item.text}</span>`;
      host.appendChild(el);
    }
  }

  // ------------------------------------------------------------- elevation
  function drawElevation() {
    const c = elevCanvas;
    const t = state.terrain;
    if (!c || !t || !t.grid || !t.cols) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssW = c.clientWidth || 360;
    const cssH = Math.round(cssW * (t.rows / t.cols));
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
      c.style.height = `${cssH}px`;
    }
    const ctx = c.getContext("2d");
    const cellW = c.width / t.cols;
    const cellH = c.height / t.rows;
    ctx.clearRect(0, 0, c.width, c.height);
    for (let r = 0; r < t.rows; r++) {
      const row = t.grid[r];
      for (let col = 0; col < t.cols; col++) {
        const h = row[col];
        let color;
        if (h < -0.5) color = "#0a0f16";
        else if (h < 0.08) color = "#13324a";
        else if (h < 0.22) color = "#1f6f7a";
        else if (h < 0.45) color = "#4fb45f";
        else if (h < 0.75) color = "#d9a13a";
        else color = "#d05050";
        ctx.fillStyle = color;
        // the grid rows run south -> north in world space
        ctx.fillRect(col * cellW, (t.rows - 1 - r) * cellH, cellW + 0.6, cellH + 0.6);
      }
    }
    // route + robot overlay in world coordinates
    const bounds = config.elevation?.bounds || [-7.2, 14.2, -3.2, 3.2];
    const [x0, x1, y0, y1] = bounds;
    const X = (x) => ((x - x0) / (x1 - x0)) * c.width;
    const Y = (y) => ((y1 - y) / (y1 - y0)) * c.height;
    const route = state.route?.points || [];
    if (route.length > 1) {
      ctx.beginPath();
      route.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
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
    const look = state.route?.lookahead;
    if (look) {
      ctx.beginPath();
      ctx.arc(X(look[0]), Y(look[1]), Math.max(2, c.width * 0.008), 0, Math.PI * 2);
      ctx.strokeStyle = "#f4b35a";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }

  boot();
})();
