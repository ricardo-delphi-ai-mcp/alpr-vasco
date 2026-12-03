const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const VIEWS = {
  live: ["VASCO", "O que vc quer mais?"],
  overview: ["Visão geral", "Monitoramento de placas em tempo real"],
  process: ["Processar", "Analise imagens, vídeos e links do YouTube"],
  detections: ["Detecções", "Histórico completo de placas lidas"],
  allowlist: ["Lista de acesso", "Veículos autorizados e observações"],
};

const STATUS = {
  queued: ["Na fila", "muted"],
  downloading: ["Baixando", "info"],
  processing: ["Analisando", "warn"],
  done: ["Concluído", "ok"],
  error: ["Erro", "danger"],
  canceled: ["Cancelado", "muted"],
};

const KIND = { youtube: "YouTube", video: "Vídeo", image: "Imagem", live: "Ao vivo" };
const FORMAT = { mercosul: "Mercosul", antiga: "Placa antiga", outro: "Outro formato" };

const ICONS = {
  youtube: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="2.5" y="5.5" width="19" height="13" rx="3.5"/><path d="M10 9.5l5 2.5-5 2.5z" fill="currentColor" stroke="none"/></svg>',
  video: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="2.5" y="5.5" width="14" height="13" rx="2.5"/><path d="M16.5 10l5-3v10l-5-3z"/></svg>',
  image: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4.5" width="18" height="15" rx="2.5"/><circle cx="8.5" cy="9.5" r="1.6"/><path d="M4 17l5.5-5 4 3.5 3-2.5L20 17"/></svg>',
  live: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="2.4" fill="currentColor" stroke="none"/><path d="M7.8 7.8a6 6 0 000 8.4M16.2 7.8a6 6 0 010 8.4M4.9 4.9a10 10 0 000 14.2M19.1 4.9a10 10 0 010 14.2"/></svg>',
};

const state = {
  view: "live",
  page: 0,
  limit: 12,
  filters: { plate: "", job: "", allowed: false },
  detection: null,
  file: null,
  jobs: [],
  jobStatus: {},
  busy: false,
  searchTimer: null,
  toastTimer: null,
  live: null,
  liveStreaming: false,
  liveMode: null,
  snapshotTimer: null,
  snapshotFps: 0,
  mjpegWatchdog: null,
  mjpegFailures: 0,
  liveSource: "webcam",
  liveOptionsLoaded: false,
  pendingStreamRestart: false,
  streamQuality: localStorage.getItem("vasco.quality.v2") || "low",
  focusPreferred: localStorage.getItem("vasco.focus.v2") !== "0",
};

const STREAM_QUALITY = {
  low: { w: 480, q: 50, fps: 3, mode: "snapshot" },
  medium: { w: 640, q: 62, fps: 10, mode: "mjpeg" },
  high: { w: 1024, q: 75, fps: 15, mode: "mjpeg" },
};

function effectiveStreamQuality() {
  if (state.streamQuality !== "auto") return state.streamQuality;
  const conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection || {};
  if (conn.saveData) return "low";
  const type = conn.effectiveType || "";
  if (type === "slow-2g" || type === "2g" || type === "3g") return "low";
  if (window.matchMedia("(max-width: 760px)").matches) return "low";
  if (type === "4g") return "medium";
  return "high";
}

function currentStreamPreset() {
  return STREAM_QUALITY[effectiveStreamQuality()] || STREAM_QUALITY.medium;
}

function snapshotOnly() {
  // Safari (macOS e todos os navegadores no iOS) não renderiza MJPEG contínuo.
  const ua = navigator.userAgent || "";
  const ios = /iPad|iPhone|iPod/.test(ua)
    || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const safari = /safari/i.test(ua) && !/chrome|chromium|crios|fxios|edg/i.test(ua);
  return ios || safari;
}

function snapshotPreset(preset = currentStreamPreset()) {
  return { ...preset, mode: "snapshot", fps: Math.min(preset.fps, 5) };
}

function streamUrl() {
  const preset = currentStreamPreset();
  return `/api/live/stream?w=${preset.w}&q=${preset.q}&fps=${preset.fps}&t=${Date.now()}`;
}

function frameUrl(preset = currentStreamPreset()) {
  return `/api/live/frame?w=${preset.w}&q=${preset.q}&t=${Date.now()}`;
}

function stopLiveStream() {
  state.liveStreaming = false;
  state.liveMode = null;
  clearTimeout(state.snapshotTimer);
  clearTimeout(state.mjpegWatchdog);
  state.snapshotTimer = null;
  state.mjpegWatchdog = null;
  const img = $("#live-img");
  if (!img) return;
  img.onload = null;
  img.onerror = null;
  img.removeAttribute("src");
}

function startLiveStream() {
  if (!state.live || !state.live.running || state.view !== "live" || document.hidden) return;
  stopLiveStream();
  const preset = currentStreamPreset();
  state.liveStreaming = true;
  state.liveMode = preset.mode === "snapshot" || snapshotOnly() ? "snapshot" : "mjpeg";
  if (state.liveMode === "snapshot") startSnapshots(snapshotPreset(preset));
  else startMjpeg();
}

function startSnapshotFallback() {
  stopLiveStream();
  state.liveStreaming = true;
  startSnapshots(snapshotPreset());
}

function startMjpeg() {
  const img = $("#live-img");
  state.liveMode = "mjpeg";
  img.onload = () => { state.mjpegFailures = 0; };
  img.src = streamUrl();
  state.mjpegWatchdog = setTimeout(() => {
    if (!state.liveStreaming || state.liveMode !== "mjpeg") return;
    if (img.naturalWidth === 0) {
      // Safari/iOS não renderiza MJPEG contínuo; rede muito lenta também cai aqui.
      startSnapshotFallback();
    }
  }, 6000);
}

function startSnapshots(preset) {
  const img = $("#live-img");
  state.liveMode = "snapshot";
  state.snapshotFps = preset.fps;
  const interval = 1000 / Math.max(1, Number(preset.fps) || 3);
  let last = 0;

  const schedule = () => {
    if (!state.liveStreaming || state.liveMode !== "snapshot" || document.hidden) return;
    const wait = Math.max(0, last + interval - Date.now());
    state.snapshotTimer = setTimeout(() => {
      if (!state.liveStreaming || state.liveMode !== "snapshot" || document.hidden) return;
      last = Date.now();
      img.onload = () => schedule();
      img.onerror = () => {
        if (!state.liveStreaming || state.liveMode !== "snapshot") return;
        state.snapshotTimer = setTimeout(schedule, 900);
      };
      img.src = frameUrl(preset);
    }, wait);
  };
  schedule();
}

function restartLiveStream() {
  stopLiveStream();
  state.mjpegFailures = 0;
  if (state.live && state.live.running && state.view === "live" && !document.hidden) {
    startLiveStream();
  }
}

/* ------------------------------------------------------------------ helpers */

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return res.json();
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

const numFmt = new Intl.NumberFormat("pt-BR");
const fmtNum = (n) => numFmt.format(Number(n) || 0);
const pct = (v) => Math.round((Number(v) || 0) * 100);

function plateText(value) {
  const raw = String(value || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  return /^[A-Z]{3}[0-9]{4}$/.test(raw) ? `${raw.slice(0, 3)}-${raw.slice(3)}` : raw;
}

function fmtDate(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString("pt-BR", {
    day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

function fmtDuration(sec) {
  const total = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function truncate(text, len) {
  const value = String(text || "");
  return value.length > len ? `${value.slice(0, len - 1)}…` : value;
}

function toast(message, kind = "") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast show ${kind}`.trim();
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.className = "toast"; }, 4200);
}

function emptyState(title, sub = "") {
  return `<div class="empty"><strong>${esc(title)}</strong>${esc(sub)}</div>`;
}

function statusPill(status) {
  const [label, tone] = STATUS[status] || [status, "muted"];
  return `<span class="pill ${tone}">${esc(label)}</span>`;
}

function confBar(conf) {
  const value = Math.min(100, Math.max(0, pct(conf)));
  return `<div class="conf"><span class="conf-bar"><i style="width:${value}%"></i></span><b>${value}%</b></div>`;
}

function thumb(url, alt) {
  if (!url) return '<div class="thumb"></div>';
  return `<img class="thumb" src="${esc(url)}" alt="${esc(alt)}" loading="lazy">`;
}

function formatBadge(fmt) {
  const tone = fmt === "mercosul" ? "accent" : "muted";
  return `<span class="pill ${tone}">${esc(FORMAT[fmt] || "Outro")}</span>`;
}

/* -------------------------------------------------------------------- router */

function route() {
  const name = (location.hash || "#live").slice(1);
  const view = VIEWS[name] ? name : "live";
  state.view = view;

  $$(".view").forEach((el) => el.classList.toggle("active", el.id === `view-${view}`));
  $$(".nav a").forEach((el) => el.classList.toggle("active", el.dataset.view === view));

  const [title, sub] = VIEWS[view];
  $("#page-title").textContent = title;
  $("#page-sub").textContent = sub;
  applyFocus();

  if (view !== "live" && state.liveStreaming) {
    stopLiveStream();
  }

  if (view === "detections") loadDetections();
  if (view === "allowlist") loadAllowlist();
  if (view === "live") loadLiveStatus();
  if (view === "overview") refreshLive();
}

/* --------------------------------------------------------------------- stats */

function renderStats(data) {
  $("#st-total").textContent = fmtNum(data.total);
  $("#st-today").textContent = fmtNum(data.today);
  $("#st-unique").textContent = fmtNum(data.unique);
  $("#st-avg").textContent = `${pct(data.avg_confidence)}%`;
  $("#st-avg-foot").textContent = `${fmtNum(data.buckets[0]?.count || 0)} leituras ≥ 90%`;
  $("#st-jobs").textContent = fmtNum(data.jobs_done);
  $("#st-videos").textContent = fmtNum(data.videos);
  $("#active-count").textContent = fmtNum(data.active_jobs);

  const max = Math.max(1, ...data.hourly.map((h) => h.count));
  $("#hourly-chart").innerHTML = data.hourly.map((h) => {
    const height = h.count ? Math.max(3, (h.count / max) * 100) : 2;
    return `<div class="bar-col" title="${esc(h.label)}: ${fmtNum(h.count)} detecção(ões)">
      <div class="bar-area"><div class="bar" style="height:${height}%"></div></div>
      <span class="bar-label">${esc(h.label)}</span>
    </div>`;
  }).join("");

  const total = data.buckets.reduce((acc, b) => acc + b.count, 0);
  const donut = $("#conf-donut");
  let cursor = 0;
  const parts = [];
  for (const bucket of data.buckets) {
    if (!bucket.count) continue;
    const from = (cursor / total) * 360;
    cursor += bucket.count;
    const to = (cursor / total) * 360;
    parts.push(`${bucket.color} ${from}deg ${to}deg`);
  }
  donut.style.background = parts.length ? `conic-gradient(${parts.join(",")})` : "var(--line)";
  $("#donut-total").textContent = fmtNum(total);
  $("#conf-legend").innerHTML = data.buckets.map((b) => `
    <li><span class="legend-dot" style="background:${b.color}"></span>
      <span>${esc(b.label)}</span><span class="legend-count">${fmtNum(b.count)}</span></li>
  `).join("");

  $("#top-plates").innerHTML = data.top.length
    ? data.top.map((row, i) => `
      <li><span class="rank">${String(i + 1).padStart(2, "0")}</span>
        <span class="rank-plate">${esc(plateText(row.plate))}</span>
        <span class="rank-count"><b>${fmtNum(row.count)}×</b></span></li>
    `).join("")
    : `<li class="empty" style="grid-template-columns:1fr">Nenhuma placa registrada ainda</li>`;

  $("#recent-body").innerHTML = data.recent.length
    ? data.recent.map((d) => `
      <tr data-det="${d.id}">
        <td><div class="plate-cell">${thumb(d.crop_url, plateText(d.plate))}
          <div><span class="plate">${esc(plateText(d.plate))}</span>
            <span class="plate-format">${esc(FORMAT[d.plate_format] || "Outro")}</span></div></div></td>
        <td>${confBar(d.confidence)}</td>
        <td><span class="src">${esc(KIND[d.job_kind] || "—")}</span></td>
        <td class="muted small">${fmtDate(d.created_at)}</td>
      </tr>`).join("")
    : `<tr><td colspan="4">${emptyState("Nenhuma detecção ainda", "Processe um vídeo ou envie uma imagem.")}</td></tr>`;
}

/* ---------------------------------------------------------------------- jobs */

function jobRow(job) {
  const isLive = job.kind === "live";
  const liveRunning = isLive && job.status === "processing";
  const [statusLabel, tone] = STATUS[job.status] || [job.status, "muted"];
  const active = ["queued", "downloading", "processing"].includes(job.status);
  const progress = Math.min(100, Math.max(0, Math.round((job.progress || 0) * 100)));
  const dets = job.detections ? `${fmtNum(job.detections)} placa(s)` : "sem placas";
  const pill = liveRunning
    ? '<span class="pill live"><span class="dot"></span> ao vivo</span>'
    : `<span class="pill ${tone}">${esc(statusLabel)}</span>`;
  return `<div class="job-row ${liveRunning ? "live" : ""}">
    <div class="job-icon ${esc(job.kind)}">${ICONS[job.kind] || ICONS.video}</div>
    <div class="job-main">
      <div class="job-title">
        <strong title="${esc(job.title || job.source || job.id)}">${esc(job.title || job.source || job.id)}</strong>
        ${pill}
      </div>
      <div class="job-meta">${esc(KIND[job.kind] || "Vídeo")} · ${dets} · ${fmtDate(job.created_at)}</div>
      <div class="progress ${liveRunning ? "live" : ""}"><i style="width:${active ? progress : (job.status === "done" ? 100 : progress)}%"></i></div>
      <div class="job-msg">${esc(job.message || "")}${job.error ? ` — ${esc(job.error)}` : ""}</div>
    </div>
    <div class="job-actions">
      ${liveRunning
        ? '<button class="btn ghost sm" data-live-stop>Encerrar</button>'
        : active
          ? `<button class="btn ghost sm" data-cancel="${esc(job.id)}">Cancelar</button>`
          : `<button class="btn ghost sm" data-del="${esc(job.id)}">Remover</button>`}
    </div>
  </div>`;
}

function renderJobs(selector, items) {
  const el = $(selector);
  if (!items.length) {
    el.innerHTML = emptyState("Nenhum processamento", "Envie um vídeo ou cole um link do YouTube.");
    return;
  }
  el.innerHTML = items.map(jobRow).join("");
}

function renderJobFilter(items) {
  const select = $("#det-job");
  const current = select.value;
  select.innerHTML = '<option value="">Todos os processamentos</option>' + items.map((j) =>
    `<option value="${esc(j.id)}">${esc(truncate(j.title || j.source || j.id, 48))}</option>`
  ).join("");
  select.value = current;
}

async function loadJobs() {
  const data = await api("/api/jobs?limit=30");
  const previous = state.jobStatus;
  for (const job of data.items) {
    const old = previous[job.id];
    if (old && old !== job.status) {
      if (job.status === "done") {
        if (job.kind === "live") toast(`Sessão ao vivo encerrada: ${job.detections} placa(s)`, "ok");
        else toast(`Processamento concluído: ${job.detections} placa(s)`, "ok");
      }
      if (job.status === "error") toast(`Falha no processamento: ${job.error || job.message}`, "error");
    }
    previous[job.id] = job.status;
  }
  state.jobs = data.items;
  renderJobs("#jobs-preview", data.items.slice(0, 3));
  renderJobs("#process-jobs", data.items);
  renderJobFilter(data.items);
  $("#jobs-summary").textContent = `${data.items.length} no total`;
}

async function refreshLive() {
  if (state.busy || document.hidden) return;
  state.busy = true;
  try {
    const stats = await api("/api/stats");
    renderStats(stats);
    await loadJobs();
    if (state.view === "detections") await loadDetections();
    if (state.view === "allowlist") await loadAllowlist();
  } catch (err) {
    console.error(err);
  } finally {
    state.busy = false;
  }
}

/* -------------------------------------------------------------------- ao vivo */

function agoText(age) {
  const seconds = Math.max(0, Math.round(Number(age) || 0));
  return seconds <= 1 ? "agora" : `há ${seconds} s`;
}

function renderLiveActive(items) {
  const el = $("#live-active");
  if (!items.length) {
    el.innerHTML = `<li class="live-empty">${
      state.live && state.live.running
        ? "Nenhuma placa na cena agora"
        : "As placas reconhecidas aparecem aqui"
    }</li>`;
    return;
  }
  el.innerHTML = items.map((item) => `
    <li class="live-plate">
      <div class="live-plate-thumb">
        ${item.crop_url ? `<img src="${esc(item.crop_url)}" alt="${esc(plateText(item.plate))}" loading="lazy">` : ""}
      </div>
      <div class="live-plate-main">
        <div class="live-plate-top">
          <span class="plate">${esc(plateText(item.plate))}</span>
          ${item.allowed ? '<span class="pill ok">ok</span>' : ""}
        </div>
        ${confBar(item.confidence)}
        <span class="live-plate-meta">${fmtNum(item.votes)} leitura(s) · ${agoText(item.age)}</span>
      </div>
    </li>`).join("");
}

function renderLiveEvents(items) {
  const body = $("#live-events");
  if (!items.length) {
    body.innerHTML = `<tr><td colspan="5">${emptyState(
      "Nenhuma leitura nesta sessão",
      "Inicie uma transmissão para ver as placas entrarem em tempo real."
    )}</td></tr>`;
    return;
  }
  body.innerHTML = items.map((event) => `
    <tr data-open="${event.id}">
      <td><div class="plate-cell">${thumb(event.crop_url, plateText(event.plate))}
        <div><span class="plate">${esc(plateText(event.plate))}</span>
          <span class="plate-format">${esc(FORMAT[event.plate_format] || "Outro")}</span></div></div></td>
      <td>${confBar(event.confidence)}</td>
      <td class="muted small">${agoText(event.age)}</td>
      <td>${event.allowed ? '<span class="pill ok">Autorizado</span>' : '<span class="pill muted">Não listado</span>'}</td>
      <td><button class="icon-btn" data-open="${event.id}" title="Ver detalhes">→</button></td>
    </tr>`).join("");
}

function renderLive(data) {
  state.live = data;
  const running = Boolean(data.running);
  const status = data.status || "idle";
  const liveOn = status === "live";
  const preparing = status === "preparing";
  const active = data.active || [];
  const events = data.events || [];

  if (running && data.source_type === "file" && data.source_label) {
    localStorage.setItem("vasco.lastfile", data.source_label);
    syncFocusSourceHint();
  }

  $("#lv-frames").textContent = fmtNum(data.frames);
  $("#lv-dets").textContent = fmtNum(data.detections);
  $("#lv-active").textContent = fmtNum(active.length);
  $("#lv-time").textContent = fmtDuration(data.elapsed);

  const people = data.people || {};
  $("#lv-people").textContent = fmtNum(people.now || 0);
  $("#lv-men").textContent = fmtNum(people.men || 0);
  $("#lv-women").textContent = fmtNum(people.women || 0);
  $("#lv-people-total").textContent = fmtNum(people.total || 0);
  const peopleNote = $("#live-people-note");
  if (people.error) {
    peopleNote.textContent = `Pessoas: ${people.error}`;
  } else if (!people.enabled) {
    peopleNote.textContent = "Contagem de pessoas desativada nesta sessão";
  } else if (!people.gender) {
    peopleNote.textContent = "Gênero desativado · contagem de pessoas ativa";
  } else {
    const bits = [];
    if (people.men_total || people.women_total) {
      bits.push(`${fmtNum(people.men_total || 0)} homem(ns)`);
      bits.push(`${fmtNum(people.women_total || 0)} mulher(es)`);
    }
    if (people.unknown) bits.push(`${fmtNum(people.unknown)} sem classificação agora`);
    peopleNote.textContent = bits.length
      ? `Sessão: ${bits.join(" · ")} · estimativa por rosto`
      : "Estimativa por rosto · pode variar com a iluminação";
  }
  const preset = currentStreamPreset();
  const displayFps = state.liveMode === "snapshot"
    ? (state.snapshotFps || preset.fps)
    : Math.min(Math.max(1, Math.round(data.fps || 0)), preset.fps);
  $("#live-fps").textContent = liveOn ? `${displayFps} fps` : "— fps";
  $("#live-badge-text").textContent = liveOn ? "ao vivo" : preparing ? "preparando" : "offline";
  const badge = $("#live-badge");
  badge.classList.toggle("live", liveOn);
  badge.classList.toggle("warn", preparing);
  badge.classList.toggle("muted", !liveOn && !preparing);
  $("#live-pill-text").textContent = liveOn ? "ao vivo" : "local";

  const img = $("#live-img");
  const shouldStream = (preparing || liveOn) && state.view === "live" && !document.hidden;
  if (liveOn && state.pendingStreamRestart) {
    state.pendingStreamRestart = false;
    restartLiveStream();
  }
  if (shouldStream && !state.liveStreaming) {
    startLiveStream();
  }
  if ((!running || !shouldStream) && state.liveStreaming) {
    stopLiveStream();
  }
  img.classList.toggle("hidden", !liveOn);

  const placeholder = $("#live-placeholder");
  placeholder.classList.toggle("hidden", liveOn);
  if (!running) {
    const ended = status === "stopped" || status === "error";
    $("#live-ph-title").textContent = status === "error"
      ? "Falha na transmissão"
      : ended ? "Transmissão encerrada" : "Nenhuma transmissão ativa";
    $("#live-ph-sub").textContent = ended
      ? (data.error || data.message || "A fonte de vídeo foi encerrada.")
      : "Escolha uma fonte ao lado e clique em iniciar.";
    $("#live-ph-note").textContent = ended && data.detections
      ? `${fmtNum(data.detections)} placa(s) lida(s) nesta sessão.`
      : "As placas aparecem aqui e no histórico no mesmo instante.";
  } else if (preparing) {
    $("#live-ph-title").textContent = "Preparando transmissão…";
    $("#live-ph-sub").textContent = data.message || "Conectando à fonte de vídeo.";
    $("#live-ph-note").textContent = "A imagem começa assim que a fonte estiver pronta.";
  }

  const toggle = $("#live-toggle");
  toggle.classList.toggle("primary", !running);
  toggle.classList.toggle("danger", running);
  $("#live-toggle-label").textContent = running ? "Encerrar transmissão" : "Iniciar transmissão";

  $$("#live-source-tabs button").forEach((button) => {
    button.disabled = running;
  });
  ["#live-camera", "#live-url", "#live-file", "#live-interval", "#live-conf", "#live-scan", "#live-people", "#live-gender", "#live-rio-cam"]
    .forEach((selector) => {
      const element = $(selector);
      if (element) element.disabled = running;
    });

  const focusPlates = $("#focus-plates");
  if (focusPlates && !liveOptionsBusy) focusPlates.checked = data.plates_enabled !== false;
  const focusPeople = $("#focus-people");
  if (focusPeople && !liveOptionsBusy) focusPeople.checked = Boolean(people.enabled);

  $("#live-scene-sub").textContent = running
    ? (data.source_label ? `${truncate(data.source_label, 46)} · ${fmtNum(data.detections)} leitura(s)` : "Procurando placas…")
    : "Aguardando transmissão";
  $("#live-scene-pill").classList.toggle("hidden", !liveOn);

  renderLiveActive(active);
  renderLiveEvents(events);
  applyFocus();
}

function applyFocus() {
  const running = Boolean(state.live && state.live.running);
  const focus = state.focusPreferred && state.view === "live" && running;
  document.body.classList.toggle("focus", focus);
  const toggle = $("#focus-toggle");
  if (toggle) {
    toggle.style.display = state.view === "live" ? "" : "none";
    toggle.textContent = focus ? "Modo completo" : "Modo foco";
  }
  const quality = $("#quality-pick");
  if (quality) quality.style.display = state.view === "live" ? "" : "none";
}

async function loadLiveStatus() {
  if (document.hidden) return;
  try {
    const data = await api("/api/live/status");
    renderLive(data);
  } catch (err) {
    console.error(err);
  }
}

let liveOptionsBusy = false;

function defaultLocalVideo() {
  return localStorage.getItem("vasco.lastfile") || "teste2.mp4";
}

function syncFocusSourceHint() {
  const input = $("#focus-url");
  if (input) input.placeholder = `Cole a URL do vídeo ou stream (vazio = ${defaultLocalVideo()})`;
}

async function applyFocusSource() {
  const input = $("#focus-url");
  const button = $("#focus-apply");
  const url = (input ? input.value : "").trim();
  const source = url ? "url" : "file";
  const value = url || defaultLocalVideo();
  const people = $("#focus-people") ? $("#focus-people").checked : true;
  const plates = $("#focus-plates") ? $("#focus-plates").checked : true;
  const gender = $("#live-gender") ? $("#live-gender").checked : true;

  if (button) button.disabled = true;
  try {
    const data = await api("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source,
        value,
        interval: Number($("#live-interval").value || 0.2),
        min_conf: Number($("#live-conf").value || 0.45),
        detect_plates: plates,
        detect_people: people,
        detect_gender: gender,
      }),
    });
    state.liveSource = source;
    state.pendingStreamRestart = true;
    if (source === "file") {
      localStorage.setItem("vasco.lastfile", value);
      if ($("#live-file")) $("#live-file").value = value;
    } else if ($("#live-url")) {
      $("#live-url").value = value;
    }
    if ($("#live-people")) $("#live-people").checked = people;
    if ($("#live-gender")) $("#live-gender").checked = gender;
    syncFocusSourceHint();
    renderLive(data);
    toast(source === "url" ? "Transmitindo a URL" : `Transmitindo ${value}`, "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

async function applyLiveOptions(partial) {
  if (liveOptionsBusy) return;
  liveOptionsBusy = true;
  try {
    const data = await api("/api/live/options", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(partial),
    });
    renderLive(data);
  } catch (err) {
    toast(err.message || "Falha ao atualizar o reconhecimento", "error");
    loadLiveStatus();
  } finally {
    liveOptionsBusy = false;
  }
}

async function startLive() {
  const source = state.liveSource;
  let value = "";
  if (source === "webcam") {
    value = $("#live-camera").value || "0";
  } else if (source === "url") {
    value = $("#live-url").value.trim();
    if (!value) {
      toast("Informe a URL do vídeo ou stream", "error");
      return;
    }
  } else {
    value = $("#live-file").value;
    if (!value) {
      toast("Escolha um arquivo de vídeo", "error");
      return;
    }
  }

  const toggle = $("#live-toggle");
  toggle.disabled = true;
  try {
    const data = await api("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source,
        value,
        interval: Number($("#live-interval").value),
        min_conf: Number($("#live-conf").value),
        detect_people: $("#live-people").checked,
        detect_gender: $("#live-gender").checked,
      }),
    });
    renderLive(data);
    if (source === "file") localStorage.setItem("vasco.lastfile", value);
    toast("Transmissão iniciada", "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    toggle.disabled = false;
  }
}

async function stopLive() {
  try {
    const data = await api("/api/live/stop", { method: "POST" });
    renderLive(data);
    toast("Transmissão encerrada");
    refreshLive();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function scanCameras() {
  const button = $("#live-scan");
  button.disabled = true;
  const original = button.textContent;
  button.textContent = "Procurando…";
  try {
    const data = await api("/api/live/cameras");
    const select = $("#live-camera");
    if (data.items.length) {
      select.innerHTML = data.items
        .map((camera) => `<option value="${camera.index}">${esc(camera.label)}</option>`)
        .join("");
      toast(`${data.items.length} câmera(s) encontrada(s)`, "ok");
    } else {
      select.innerHTML = '<option value="0">Nenhuma webcam encontrada</option>';
      toast("Nenhuma webcam encontrada. Use URL ou arquivo.", "error");
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

async function loadLiveOptions() {
  if (state.liveOptionsLoaded) return;
  state.liveOptionsLoaded = true;
  try {
    const data = await api("/api/live/videos");
    const select = $("#live-file");
    select.innerHTML = data.items.length
      ? data.items.map((video) => `<option value="${esc(video.name)}">${esc(video.name)}</option>`).join("")
      : '<option value="">Nenhum vídeo disponível</option>';
  } catch (_) {
    state.liveOptionsLoaded = false;
  }
  try {
    const data = await api("/api/live/cameras");
    if (data.items.length) {
      $("#live-camera").innerHTML = data.items
        .map((camera) => `<option value="${camera.index}">${esc(camera.label)}</option>`)
        .join("");
    } else if (state.liveSource === "webcam" && !(state.live && state.live.running)) {
      setLiveSource("file");
    }
  } catch (_) { /* webcam é opcional */ }
}

function setLiveSource(source) {
  state.liveSource = source;
  $$("#live-source-tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.src === source);
  });
  $$("[data-panel]").forEach((panel) => {
    panel.classList.toggle("hidden", panel.dataset.panel !== source);
  });
}

/* ----------------------------------------------------------------- detections */

function detectionRow(d) {
  const seen = d.job_kind && d.job_kind !== "image" && d.first_seen
    ? `<small>${d.job_kind === "live" ? "sessão" : "vídeo"} ${fmtDuration(d.first_seen)}</small>` : "";
  return `<tr data-det="${d.id}">
    <td><div class="plate-cell">${thumb(d.crop_url, plateText(d.plate))}
      <div><span class="plate">${esc(plateText(d.plate))}</span>
        <span class="plate-format">${esc(FORMAT[d.plate_format] || "Outro")}</span></div></div></td>
    <td>${confBar(d.confidence)}</td>
    <td><span class="src">${esc(KIND[d.job_kind] || "—")}<small>${esc(truncate(d.job_title || "", 30))}</small></span></td>
    <td class="muted small">${fmtDate(d.created_at)}${seen}</td>
    <td>${d.allowed ? '<span class="pill ok">Autorizado</span>' : '<span class="pill muted">Não listado</span>'}</td>
    <td><button class="icon-btn" data-open="${d.id}" title="Ver detalhes">→</button></td>
  </tr>`;
}

async function loadDetections() {
  const params = new URLSearchParams({
    limit: String(state.limit),
    offset: String(state.page * state.limit),
  });
  if (state.filters.plate) params.set("plate", state.filters.plate);
  if (state.filters.job) params.set("job_id", state.filters.job);
  if (state.filters.allowed) params.set("allowed", "true");

  const data = await api(`/api/detections?${params}`);
  $("#det-body").innerHTML = data.items.length
    ? data.items.map(detectionRow).join("")
    : `<tr><td colspan="6">${emptyState("Nenhuma detecção encontrada", "Ajuste os filtros ou processe um novo vídeo.")}</td></tr>`;

  const pages = Math.max(1, Math.ceil(data.total / state.limit));
  $("#det-count").textContent = `${fmtNum(data.total)} registro(s)`;
  $("#det-page").textContent = `Página ${state.page + 1} de ${pages}`;
  $("#det-prev").disabled = state.page === 0;
  $("#det-next").disabled = (state.page + 1) * state.limit >= data.total;
}

function exportUrl() {
  const params = new URLSearchParams();
  if (state.filters.plate) params.set("plate", state.filters.plate);
  if (state.filters.job) params.set("job_id", state.filters.job);
  if (state.filters.allowed) params.set("allowed", "true");
  const qs = params.toString();
  return `/api/detections/export.csv${qs ? `?${qs}` : ""}`;
}

/* ---------------------------------------------------------------------- modal */

async function openDetection(id) {
  try {
    const d = await api(`/api/detections/${id}`);
    state.detection = d;
    $("#m-img").src = d.snapshot_url || d.crop_url || "";
    $("#m-plate").textContent = plateText(d.plate);
    $("#m-format").textContent = FORMAT[d.plate_format] || "Outro";
    $("#m-format").className = `pill ${d.plate_format === "mercosul" ? "accent" : "muted"}`;
    const extras = d.allowed
      ? `Autorizado${d.allow_label ? ` · ${d.allow_label}` : ""}`
      : "Não está na lista de acesso";
    $("#m-sub").textContent = `${d.job_title || "Processamento"} · ${extras}`;
    $("#m-conf").textContent = `${pct(d.confidence)}%`;
    $("#m-votes").textContent = `${fmtNum(d.votes)} leitura(s)`;
    $("#m-time").textContent = d.job_kind === "image" ? "—" : fmtDuration(d.first_seen);
    $("#m-job").textContent = KIND[d.job_kind] || "—";
    $("#m-note").value = d.note || "";
    $("#m-allow").textContent = d.allowed ? "Remover da lista" : "Autorizar placa";
    $("#m-allow").className = `btn ${d.allowed ? "danger" : "ghost"}`;
    $("#m-snapshot").href = d.snapshot_url || d.crop_url || "#";
    $("#modal").classList.remove("hidden");
  } catch (err) {
    toast(err.message, "error");
  }
}

function closeModal() {
  $("#modal").classList.add("hidden");
  state.detection = null;
}

/* ------------------------------------------------------------------ allowlist */

async function loadAllowlist() {
  const data = await api("/api/allowlist");
  $("#allow-count").textContent = `${data.items.length} placa(s) cadastrada(s)`;
  $("#allow-body").innerHTML = data.items.length
    ? data.items.map((row) => `
      <tr>
        <td><span class="plate">${esc(plateText(row.plate))}</span></td>
        <td>${esc(row.label || "—")}</td>
        <td class="muted small">${fmtDate(row.created_at)}</td>
        <td><button class="btn ghost sm" data-allow-del="${esc(row.plate)}">Remover</button></td>
      </tr>`).join("")
    : `<tr><td colspan="4">${emptyState("Lista vazia", "Cadastre a primeira placa autorizada ao lado.")}</td></tr>`;
}

/* ------------------------------------------------------------------ processing */

function setFile(file) {
  if (!file) return;
  const name = file.name.toLowerCase();
  const ok = /\.(jpe?g|png|webp|bmp|mp4|mov|mkv|avi|webm|m4v)$/.test(name);
  if (!ok) {
    toast("Formato não suportado. Use JPG, PNG, WEBP, MP4, MOV ou MKV.", "error");
    return;
  }
  state.file = file;
  $("#file-name").textContent = `${file.name} · ${(file.size / (1024 * 1024)).toFixed(1)} MB`;
  $("#file-picked").classList.remove("hidden");
  $("#file-submit").disabled = false;
}

function clearFile() {
  state.file = null;
  $("#file-input").value = "";
  $("#file-picked").classList.add("hidden");
  $("#file-submit").disabled = true;
}

async function submitFile() {
  if (!state.file) return;
  const button = $("#file-submit");
  button.disabled = true;
  button.textContent = "Processando…";
  const form = new FormData();
  form.append("file", state.file);
  form.append("interval", $("#file-interval").value);
  form.append("max_duration", $("#file-max").value);
  try {
    const job = await api("/api/jobs/upload", { method: "POST", body: form });
    if (job.kind === "image" && job.status === "done") {
      showImageResult(job);
      toast(`Imagem analisada: ${job.detections} placa(s)`, "ok");
    } else if (job.status === "error") {
      toast(job.error || "Falha ao analisar a imagem", "error");
    } else {
      toast("Vídeo enviado para a fila de processamento", "ok");
    }
    clearFile();
    await refreshLive();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    button.textContent = "Processar arquivo";
    button.disabled = !state.file;
  }
}

function showImageResult(job) {
  $("#image-result-img").src = job.annotated_url || "";
  $("#image-result-title").textContent = `${job.title} · ${job.detections} placa(s) detectada(s)`;
  $("#image-result-plates").innerHTML = job.items.length
    ? job.items.map((d) => `
      <div class="chip"><strong>${esc(plateText(d.plate))}</strong><small>${pct(d.confidence)}%</small></div>
    `).join("")
    : '<p class="muted small">Nenhuma placa legível foi encontrada nesta imagem.</p>';
  $("#image-result").classList.remove("hidden");
  $("#image-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* --------------------------------------------------------------------- events */

function bindEvents() {
  window.addEventListener("hashchange", route);

  document.addEventListener("click", (event) => {
    const open = event.target.closest("[data-open]");
    if (open) { openDetection(open.dataset.open); return; }

    const row = event.target.closest("tr[data-det]");
    if (row && !event.target.closest("button, a")) { openDetection(row.dataset.det); return; }

    if (event.target.closest("[data-live-stop]")) { stopLive(); return; }

    const cancel = event.target.closest("[data-cancel]");
    if (cancel) {
      api(`/api/jobs/${cancel.dataset.cancel}/cancel`, { method: "POST" })
        .then(() => { toast("Processamento cancelado"); return refreshLive(); })
        .catch((err) => toast(err.message, "error"));
      return;
    }

    const del = event.target.closest("[data-del]");
    if (del) {
      if (!confirm("Remover este processamento e todas as detecções dele?")) return;
      api(`/api/jobs/${del.dataset.del}`, { method: "DELETE" })
        .then(() => { toast("Processamento removido"); return refreshLive(); })
        .catch((err) => toast(err.message, "error"));
      return;
    }

    const allowDel = event.target.closest("[data-allow-del]");
    if (allowDel) {
      api(`/api/allowlist/${encodeURIComponent(allowDel.dataset.allowDel)}`, { method: "DELETE" })
        .then(() => { toast("Placa removida da lista"); return refreshLive(); })
        .catch((err) => toast(err.message, "error"));
      return;
    }

    if (event.target.closest("[data-close]")) closeModal();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeModal();
  });

  $("#yt-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.target.querySelector("button[type=submit]");
    button.disabled = true;
    const original = button.textContent;
    button.textContent = "Enviando…";
    try {
      await api("/api/jobs/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: $("#yt-url").value.trim(),
          interval: Number($("#yt-interval").value),
          max_duration: Number($("#yt-max").value),
        }),
      });
      $("#yt-url").value = "";
      toast("Vídeo adicionado à fila de processamento", "ok");
      await refreshLive();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      button.disabled = false;
      button.textContent = original;
    }
  });

  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((evt) => dropzone.addEventListener(evt, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((evt) => dropzone.addEventListener(evt, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag");
  }));
  dropzone.addEventListener("drop", (event) => {
    if (event.dataTransfer.files.length) setFile(event.dataTransfer.files[0]);
  });

  $("#file-clear").addEventListener("click", clearFile);
  $("#file-submit").addEventListener("click", submitFile);
  $("#image-result-close").addEventListener("click", () => $("#image-result").classList.add("hidden"));

  $("#focus-toggle").addEventListener("click", () => {
    state.focusPreferred = !state.focusPreferred;
    localStorage.setItem("vasco.focus.v2", state.focusPreferred ? "1" : "0");
    applyFocus();
  });

  const focusPlates = $("#focus-plates");
  if (focusPlates) {
    focusPlates.addEventListener("change", () => {
      applyLiveOptions({ detect_plates: focusPlates.checked });
    });
  }
  const focusPeople = $("#focus-people");
  if (focusPeople) {
    focusPeople.addEventListener("change", () => {
      applyLiveOptions({ detect_people: focusPeople.checked });
    });
  }
  const focusApply = $("#focus-apply");
  if (focusApply) focusApply.addEventListener("click", applyFocusSource);
  const focusUrl = $("#focus-url");
  if (focusUrl) {
    focusUrl.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        applyFocusSource();
      }
    });
    syncFocusSourceHint();
  }

  const quality = $("#stream-quality");
  if (quality) {
    quality.value = state.streamQuality;
    quality.addEventListener("change", () => {
      state.streamQuality = quality.value;
      localStorage.setItem("vasco.quality.v2", state.streamQuality);
      restartLiveStream();
    });
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (state.liveStreaming) stopLiveStream();
      return;
    }
    if (state.view === "live") loadLiveStatus();
  });

  $$("#live-source-tabs button").forEach((button) => {
    button.addEventListener("click", () => {
      if (!state.live || !state.live.running) setLiveSource(button.dataset.src);
    });
  });
  const rioCam = $("#live-rio-cam");
  if (rioCam) {
    rioCam.addEventListener("change", () => {
      if (!rioCam.value) return;
      setLiveSource("url");
      $("#live-url").value = rioCam.value;
      toast("Câmera escolhida. Clique em Iniciar transmissão.");
    });
  }
  const peopleToggle = $("#live-people");
  if (peopleToggle) {
    const genderToggle = $("#live-gender");
    const syncPeople = () => {
      genderToggle.disabled = !peopleToggle.checked;
    };
    peopleToggle.addEventListener("change", syncPeople);
    syncPeople();
  }
  $("#live-toggle").addEventListener("click", () => {
    if (state.live && state.live.running) stopLive();
    else startLive();
  });
  $("#live-scan").addEventListener("click", scanCameras);
  $("#live-img").addEventListener("error", () => {
    if (state.liveMode !== "mjpeg") return;
    state.mjpegFailures += 1;
    stopLiveStream();
    if (state.mjpegFailures >= 2) {
      // MJPEG indisponível (iPhone/Safari ou rede instável): modo por fotos.
      if (state.live && state.live.running && state.view === "live" && !document.hidden) {
        startSnapshotFallback();
      }
      return;
    }
    setTimeout(() => {
      if (state.live && state.live.running) loadLiveStatus();
    }, 1200);
  });

  $("#det-search").addEventListener("input", (event) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.filters.plate = event.target.value.trim();
      state.page = 0;
      loadDetections();
    }, 300);
  });
  $("#det-job").addEventListener("change", (event) => {
    state.filters.job = event.target.value;
    state.page = 0;
    loadDetections();
  });
  $("#det-allowed").addEventListener("change", (event) => {
    state.filters.allowed = event.target.checked;
    state.page = 0;
    loadDetections();
  });
  $("#det-prev").addEventListener("click", () => {
    if (state.page > 0) { state.page -= 1; loadDetections(); }
  });
  $("#det-next").addEventListener("click", () => {
    state.page += 1;
    loadDetections();
  });
  $("#det-export").addEventListener("click", () => { window.location.href = exportUrl(); });

  $("#allow-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await api("/api/allowlist", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          plate: $("#allow-plate").value.trim(),
          label: $("#allow-label").value.trim(),
        }),
      });
      $("#allow-plate").value = "";
      $("#allow-label").value = "";
      toast("Placa adicionada à lista de acesso", "ok");
      await refreshLive();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#m-save").addEventListener("click", async () => {
    if (!state.detection) return;
    try {
      await api(`/api/detections/${state.detection.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: $("#m-note").value }),
      });
      toast("Observação salva", "ok");
      state.detection.note = $("#m-note").value;
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#m-allow").addEventListener("click", async () => {
    if (!state.detection) return;
    const det = state.detection;
    try {
      if (det.allowed) {
        await api(`/api/allowlist/${encodeURIComponent(det.plate)}`, { method: "DELETE" });
        toast("Placa removida da lista de acesso");
      } else {
        await api("/api/allowlist", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ plate: det.plate, label: "" }),
        });
        toast("Placa autorizada", "ok");
      }
      await refreshLive();
      await openDetection(det.id);
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#m-delete").addEventListener("click", async () => {
    if (!state.detection) return;
    if (!confirm("Excluir esta detecção do histórico?")) return;
    try {
      await api(`/api/detections/${state.detection.id}`, { method: "DELETE" });
      closeModal();
      toast("Detecção excluída");
      await refreshLive();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

async function checkHealth() {
  try {
    const data = await api("/api/health");
    $("#engine-dot").classList.toggle("on", data.engine);
    $("#engine-label").textContent = data.engine ? "Motor ONNX" : "Carregando motor";
    $("#engine-sub").textContent = data.engine ? "pronto · execução local" : "inicializando modelos…";
  } catch (_) {
    $("#engine-dot").classList.remove("on");
    $("#engine-sub").textContent = "sem conexão";
  }
}

/* ----------------------------------------------------------------------- boot */

document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  setLiveSource("webcam");
  loadLiveOptions();
  route();
  checkHealth();
  refreshLive();
  loadLiveStatus();
  setInterval(refreshLive, 4000);
  setInterval(loadLiveStatus, 1000);
  setInterval(checkHealth, 12000);
});
