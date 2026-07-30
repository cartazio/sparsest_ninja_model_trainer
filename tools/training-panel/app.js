const state = {
  cursor: 0,
  config: null,
  updates: [],
  reports: [],
  source: "",
};

const byId = (id) => document.getElementById(id);
const fmt = (value, digits = 4) =>
  Number.isFinite(value) ? value.toFixed(digits) : "—";

function consume(record) {
  if (record.kind === "config") state.config = record;
  if (record.kind === "update") state.updates.push(record);
  if (record.kind === "report") state.reports.push(record);
  state.updates = state.updates.slice(-5000);
  state.reports = state.reports.slice(-1000);
}

function render() {
  const update = state.updates.at(-1);
  const validation = [...state.reports]
    .reverse()
    .find((record) => Number.isFinite(record.val_loss));
  const config = state.config;

  byId("task-loss").textContent = fmt(update?.task_loss);
  byId("val-loss").textContent = fmt(validation?.val_loss);
  byId("step").textContent = update?.step?.toLocaleString() ?? "—";
  byId("objective-count").textContent = config
    ? `${config.objectives_per_update.toLocaleString()} objectives / update`
    : "waiting for run";
  const throughput =
    update && config && update.wall_s > 0
      ? (update.step * config.objectives_per_update) / update.wall_s
      : NaN;
  byId("throughput").textContent = Number.isFinite(throughput)
    ? Math.round(throughput).toLocaleString()
    : "—";
  byId("model").textContent = config
    ? `${config.n_layer}L × d${config.d_model}`
    : "—";
  byId("context").textContent = config
    ? `${config.seq_len.toLocaleString()} bytes`
    : "—";
  byId("cycle").textContent = config?.prime_cycle?.join(" · ") ?? "—";
  byId("cml").textContent = config ? (config.cml ? "active" : "bypassed") : "—";
  byId("source").textContent = state.source
    ? state.source.split(/[\\/]/).at(-1)
    : "—";
  drawChart();
}

function drawChart() {
  const canvas = byId("loss-chart");
  const box = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(box.width * ratio));
  canvas.height = Math.max(1, Math.floor(box.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const width = box.width;
  const height = box.height;
  const pad = { left: 56, right: 22, top: 18, bottom: 34 };
  const task = state.updates.map((r) => [r.step, r.task_loss]);
  const val = state.reports
    .filter((r) => Number.isFinite(r.val_loss))
    .map((r) => [r.step, r.val_loss]);
  const all = [...task, ...val];
  if (!all.length) {
    ctx.fillStyle = "#647486";
    ctx.font = "14px ui-monospace";
    ctx.fillText("Waiting for the first UPDATE record…", pad.left, height / 2);
    return;
  }

  const xMin = Math.min(...all.map(([x]) => x));
  const xMax = Math.max(xMin + 1, ...all.map(([x]) => x));
  const rawMin = Math.min(...all.map(([, y]) => y));
  const rawMax = Math.max(...all.map(([, y]) => y));
  const margin = Math.max(0.02, (rawMax - rawMin) * 0.15);
  const yMin = rawMin - margin;
  const yMax = rawMax + margin;
  const x = (value) =>
    pad.left +
    ((value - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
  const y = (value) =>
    pad.top +
    ((yMax - value) / (yMax - yMin)) * (height - pad.top - pad.bottom);

  ctx.strokeStyle = "rgba(145, 167, 187, .16)";
  ctx.fillStyle = "#718295";
  ctx.font = "11px ui-monospace";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const value = yMin + ((yMax - yMin) * i) / 4;
    const py = y(value);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(width - pad.right, py);
    ctx.stroke();
    ctx.fillText(value.toFixed(3), 8, py + 4);
  }

  function line(points, color, lineWidth) {
    if (!points.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.beginPath();
    points.forEach(([px, py], index) => {
      if (index === 0) ctx.moveTo(x(px), y(py));
      else ctx.lineTo(x(px), y(py));
    });
    ctx.stroke();
  }
  line(task, "#5ce1e6", 2);
  line(val, "#ff9b71", 2.5);
  ctx.fillStyle = "#718295";
  ctx.fillText(`step ${xMin}`, pad.left, height - 10);
  ctx.textAlign = "right";
  ctx.fillText(`step ${xMax}`, width - pad.right, height - 10);
  ctx.textAlign = "left";
}

async function poll() {
  try {
    const response = await fetch(`/api/metrics?after=${state.cursor}`, {
      cache: "no-store",
    });
    const payload = await response.json();
    if (payload.reset) {
      state.cursor = 0;
      state.config = null;
      state.updates = [];
      state.reports = [];
    }
    payload.records.forEach(consume);
    state.cursor = payload.next;
    state.source = payload.source;
    byId("status").textContent = "live";
    document.body.dataset.connected = "true";
    render();
  } catch {
    byId("status").textContent = "reconnecting";
    document.body.dataset.connected = "false";
  } finally {
    setTimeout(poll, 1000);
  }
}

window.addEventListener("resize", drawChart);
render();
poll();
