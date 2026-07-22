#!/usr/bin/env -S uv run --script
"""Serve a live, dependency-free dashboard from a NightRoad console log."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


METRIC_ROW = re.compile(r"^[0-9]+\t")
FIELDS = (
    "step", "task", "val", "density_pct", "lambda", "ratio_set",
    "nursery_pct", "young_pct", "tenured_pct", "wall_s",
)


def parse_run_metadata(path: pathlib.Path) -> dict[str, int | float | str | bool]:
    """Recover compact run identity from the trainer's comment preamble."""
    metadata: dict[str, int | float | str | bool] = {}
    if not path.exists():
        return metadata
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if METRIC_ROW.match(line):
                break
            if line.startswith("# arch"):
                for field, pattern in {
                    "arch": r"\barch = ([^ ]+)",
                    "arm": r"\barm = ([^ ]+)",
                }.items():
                    match = re.search(pattern, line)
                    if match:
                        metadata[field] = match.group(1)
            elif line.startswith("# seeds"):
                match = re.search(r"\brun=(\d+)", line)
                if match:
                    metadata["run_seed"] = match.group(1)
            elif line.startswith("# FULL"):
                patterns = {
                    "code": r"\bcode ([0-9a-f]+)",
                    "d_model": r"\bd_model (\d+)",
                    "layers": r"\bn_layer (\d+)",
                    "heads": r"\bq_head (\d+)",
                    "seq_len": r"\bseq_len (\d+)",
                    "objective": r"\bobjective=([^ ]+)",
                }
                for field, pattern in patterns.items():
                    match = re.search(pattern, line)
                    if match:
                        metadata[field] = (
                            int(match.group(1))
                            if field in {"d_model", "layers", "heads", "seq_len"}
                            else match.group(1)
                        )
                implementation = re.search(r"\battention_impl (.*?) objective=", line)
                if implementation:
                    metadata["attention_impl"] = implementation.group(1)
                projection = re.search(r"\bprojection_impl ([^ ]+)", line)
                if projection:
                    metadata["projection_impl"] = projection.group(1)
                for field, pattern in {
                    "degree": r"\bdegree: (\d+)",
                    "local_radius": r"\blocal_radius: (\d+)",
                }.items():
                    match = re.search(pattern, line)
                    if match:
                        metadata[field] = int(match.group(1))
                counts = re.search(r"\((\d+) live / (\d+) ambient\)", line)
                if counts:
                    live, ambient = int(counts.group(1)), int(counts.group(2))
                    metadata["live_weights"] = live
                    metadata["ambient_weights"] = ambient
                    metadata["weight_density_pct"] = 100.0 * live / ambient
            elif line.startswith("# attention support"):
                match = re.search(
                    r"layers=(\d+) row_degree=(\d+)\.\.(\d+) "
                    r"column_degree=(\d+)\.\.(\d+)",
                    line,
                )
                if match:
                    metadata.update({
                        "support_layers": int(match.group(1)),
                        "row_degree_min": int(match.group(2)),
                        "row_degree_max": int(match.group(3)),
                        "column_degree_min": int(match.group(4)),
                        "column_degree_max": int(match.group(5)),
                    })
            elif line.startswith("# corpus spans"):
                match = re.search(r"\bindex=(\S+)", line)
                if match:
                    name = pathlib.Path(match.group(1)).name
                    metadata["corpus"] = name.removesuffix(".bin.spans.tsv")
    if "degree" in metadata and "seq_len" in metadata:
        metadata["attention_density_pct"] = (
            100.0 * int(metadata["degree"]) / int(metadata["seq_len"])
        )
        metadata["score_reduction"] = int(metadata["seq_len"]) / int(metadata["degree"])
    implementation = metadata.get("attention_impl")
    if isinstance(implementation, str) and implementation.startswith("Expander"):
        metadata["attention_flavor"] = (
            f"expander-k{metadata.get('degree', '?')}"
            f"-local{metadata.get('local_radius', '?')}"
        )
    elif implementation == "DenseBidirectional":
        metadata["attention_flavor"] = "dense-bidi"
        metadata["attention_density_pct"] = 100.0
        metadata["score_reduction"] = 1.0
    elif isinstance(implementation, str):
        metadata["attention_flavor"] = implementation.lower()
    return metadata


def parse_metrics(path: pathlib.Path) -> list[dict[str, int | float | None]]:
    if not path.exists():
        return []
    rows: list[dict[str, int | float | None]] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if not METRIC_ROW.match(line):
                continue
            values = line.rstrip("\n").split("\t")
            if len(values) != len(FIELDS):
                continue
            try:
                row: dict[str, int | float | None] = {"step": int(values[0])}
                for field, text in zip(FIELDS[1:], values[1:]):
                    value = float(text)
                    row[field] = value if math.isfinite(value) else None
            except ValueError:
                continue
            rows.append(row)
    return rows


PAGE = r"""
<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NightRoad live curves</title>
<style>
  :root { color-scheme: light dark; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  * { box-sizing: border-box; }
  body { margin: 0; background: Canvas; color: CanvasText; }
  main { max-width: 1400px; margin: 0 auto; padding: 24px clamp(16px,3vw,42px) 40px; }
  header { display: flex; gap: 18px; align-items: baseline; flex-wrap: wrap; }
  h1 { font: 650 20px system-ui; margin: 0; letter-spacing: -.02em; }
  #status { opacity: .7; }
  #identity { margin-top: 7px; color: color-mix(in srgb, CanvasText 68%, transparent); font-size: 12px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit,minmax(140px,1fr)); gap: 8px; margin: 18px 0 12px; }
  .metric,.fact { border: 1px solid color-mix(in srgb, CanvasText 14%, transparent); border-radius: 8px; padding: 10px 12px; background: color-mix(in srgb, CanvasText 2.5%, Canvas); }
  .metric b { display: block; font: 620 21px system-ui; font-variant-numeric: tabular-nums; }
  .metric span { opacity: .65; font-size: 12px; }
  section { margin-top: 22px; }
  h2 { font: 620 15px system-ui; margin: 0; }
  .subtitle { margin: 3px 0 8px; opacity: .62; font-size: 11px; }
  .chart { position: relative; border: 1px solid color-mix(in srgb, CanvasText 12%, transparent); border-radius: 9px; padding: 4px; }
  canvas { width: 100%; height: 360px; display: block; touch-action: none; }
  .legend { display: flex; gap: 18px; flex-wrap: wrap; font-size: 12px; margin: 8px 0; }
  .key::before { content: ""; display: inline-block; width: 12px; height: 3px; margin: 0 6px 2px 0; background: var(--c); }
  .plot-tools { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin:7px 0; font-size:11px; }
  .plot-tools span { opacity:.65; }
  .plot-tools button { appearance:none; border:1px solid color-mix(in srgb, CanvasText 18%, transparent); border-radius:999px; padding:3px 9px; background:Canvas; color:CanvasText; cursor:pointer; font:inherit; }
  .plot-tools button.active { border-color:#4f8cff; background:color-mix(in srgb,#4f8cff 14%,Canvas); font-weight:650; }
  .tooltip { position: fixed; z-index: 3; display: none; pointer-events: none; width: min(390px,calc(100vw - 16px)); padding: 8px 10px; border-radius: 7px; border: 1px solid color-mix(in srgb, CanvasText 20%, transparent); background: color-mix(in srgb, Canvas 94%, transparent); box-shadow: 0 4px 18px #0002; font-size: 11px; line-height: 1.55; backdrop-filter: blur(8px); }
  .tooltip b { font-size: 12px; }
  .tooltip .row { display:flex; justify-content:space-between; gap:16px; }
  .tooltip .row.active { margin: 1px -5px; padding: 1px 5px; border-radius: 4px; background: color-mix(in srgb, CanvasText 8%, transparent); font-weight: 650; }
  .tip-label { display:flex; align-items:center; gap:7px; }
  .tip-mark { display:inline-block; flex:0 0 auto; width:13px; height:3px; background:var(--c); }
  .tip-mark.dot { width:7px; height:7px; border-radius:50%; }
  .tip-mark.diamond { width:8px; height:8px; transform:rotate(45deg); }
  .facts { display: grid; grid-template-columns: repeat(auto-fit,minmax(205px,1fr)); gap: 8px; }
  .fact b { display:block; font: 600 14px system-ui; margin-bottom: 4px; }
  .fact span { opacity: .7; font-size: 11px; line-height: 1.45; display:block; }
  details.explainer { margin: 9px 0; padding: 8px 10px; border-left: 3px solid color-mix(in srgb, #286cff 55%, transparent); background: color-mix(in srgb, CanvasText 3%, Canvas); font-size: 11px; line-height: 1.5; }
  details.explainer summary { cursor:pointer; font-weight:650; font-family:system-ui; }
  .explain-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:8px 18px; margin-top:8px; }
  .explain-grid p { margin:0; }
  #topologySection[hidden] { display:none; }
  #topology { height: 180px; }
  @media (max-width: 650px) { canvas { height: 300px; } main { padding-top:16px; } }
</style>
<main>
<header><h1>NightRoad live curves</h1><span id="status">waiting for metrics</span></header>
<div id="identity">reading run identity…</div>
<div class="metrics">
  <div class="metric"><b id="step">—</b><span>step</span></div>
  <div class="metric"><b id="task">—</b><span>training loss · nats/byte · 5-step average</span></div>
  <div class="metric"><b id="val">—</b><span id="valLabel">held-out loss · nats/byte</span></div>
  <div class="metric"><b id="rate">—</b><span>end-to-end steps / second</span></div>
  <div class="metric"><b id="weightDensity">—</b><span>active projection weights</span></div>
  <div class="metric"><b id="attentionDensity">—</b><span>attention matrix occupancy</span></div>
</div>
<section>
  <h2>Next-byte prediction loss</h2>
  <div class="subtitle">Every vertical value is loss in nats per byte; lower is better. Hover for exact values.</div>
  <details class="explainer">
    <summary>How to read this chart and its units</summary>
    <div class="explain-grid">
      <p><b>Vertical axis.</b> Loss is −ln(probability assigned to the correct next byte). A loss of 3 nats means about 5% probability for the correct byte.</p>
      <p><b>Nats versus bits.</b> exp(loss) is perplexity, an “equally likely choices” equivalent. 3 nats ≈ 20.1 choices; 3 bits = 8 choices; 8 choices = ln(8) ≈ 2.079 nats.</p>
      <p><b>Blue.</b> Actual training measurements, each averaged over 5 optimizer steps. Units: nats/byte.</p>
      <p><b>Orange diamonds.</b> Actual held-out measurements, each averaged over the same 8 fixed unseen bytes. Units: nats/byte. Dashed segments are visual guides, not intermediate samples.</p>
      <p><b>Horizontal axis.</b> Optimizer step. Lower loss is better; held-out loss matters most for comparing model flavors.</p>
    </div>
  </details>
  <div class="legend"><span class="key" style="--c:#4f8cff">training loss · actual 5-step averages</span><span class="key" style="--c:#ef7d57">held-out loss · actual 8-byte averages</span></div>
  <div class="plot-tools"><span>horizontal axis:</span><button id="wallAxis" class="active" type="button">wall time · primary</button><button id="stepAxis" type="button">optimizer step · diagnostic</button></div>
  <div class="chart"><canvas id="loss" aria-label="Training and validation loss chart"></canvas></div>
</section>
<section id="supportSection">
  <h2>Support facts</h2>
  <div class="subtitle">different denominators are kept separate</div>
  <div id="facts" class="facts"></div>
</section>
<section id="topologySection" hidden>
  <h2>Projection topology evolution</h2>
  <div class="subtitle">age cohorts; only shown when collection produced measurements</div>
  <div class="legend"><span class="key" style="--c:#b276e8">nursery %</span><span class="key" style="--c:#d9a441">young %</span><span class="key" style="--c:#d85c8d">tenured %</span></div>
  <div class="chart"><canvas id="topology" aria-label="Projection topology age cohort chart"></canvas></div>
</section>
<div id="tooltip" class="tooltip" role="status"></div>
</main>
<script>
const colors = {task:'#4f8cff', val:'#ef7d57', nursery_pct:'#b276e8', young_pct:'#d9a441', tenured_pct:'#d85c8d'};
const states = new WeakMap(), tooltip=document.getElementById('tooltip');
let xMode='wall';
function niceStep(span,target=5){const raw=span/target,p=10**Math.floor(Math.log10(raw)),n=raw/p;return (n<=1?1:n<=2?2:n<=5?5:10)*p;}
function fmt(v,n=4){return v==null?'—':Number(v).toFixed(n)}
function installHover(canvas){if(canvas.dataset.hover)return;canvas.dataset.hover='yes';
  canvas.addEventListener('pointermove',event=>{const state=states.get(canvas);if(!state||!state.rows.length)return;const rect=canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
    if(x<state.plot.l||x>rect.width-state.plot.r){state.hover=null;tooltip.style.display='none';render(canvas);return;}
    const xfield=state.options.xfield||'step';let best=0,dist=Infinity;state.rows.forEach((r,i)=>{const d=Math.abs(state.X(r[xfield])-x);if(d<dist){dist=d;best=i;}});state.hover=best;render(canvas);
    let nearest=null,ydist=Infinity;state.series.forEach(s=>{if(state.rows[best][s.field]==null)return;const d=Math.abs(state.Y(state.rows[best][s.field])-y);if(d<ydist){ydist=d;nearest=s.field;}});state.activeField=ydist<=14?nearest:null;render(canvas);
    const r=state.rows[best],active=f=>state.activeField===f?' active':'';tooltip.innerHTML=`<b>step ${r.step}</b><div class="row"><span>cumulative wall time</span><span>${fmt(r.wall_total_s??r.wall_s,2)} seconds</span></div><div class="row${active('task')}"><span class="tip-label"><i class="tip-mark dot" style="--c:${colors.task}"></i>training measurement · actual 5-step average</span><span>${fmt(r.task)} nats/byte</span></div><div class="row${active('val')}"><span class="tip-label"><i class="tip-mark diamond" style="--c:${colors.val}"></i>held-out measurement · actual 8-byte average</span><span>${r.val==null?'not sampled here':fmt(r.val)+' nats/byte'}</span></div>`;
    tooltip.style.display='block';const tw=tooltip.offsetWidth,th=tooltip.offsetHeight,left=event.clientX>innerWidth*.62?event.clientX-tw-14:event.clientX+14;tooltip.style.left=Math.max(8,Math.min(innerWidth-tw-8,left))+'px';tooltip.style.top=Math.max(8,Math.min(innerHeight-th-8,event.clientY-th-14))+'px';});
  canvas.addEventListener('pointerleave',()=>{const state=states.get(canvas);if(state){state.hover=null;state.activeField=null;render(canvas);}tooltip.style.display='none';});
}
function chart(canvas, rows, series, options={}) {const previous=states.get(canvas),hoverStep=previous?.hover==null?null:previous.rows[previous.hover]?.step,hover=hoverStep==null?null:rows.findIndex(r=>r.step===hoverStep);states.set(canvas,{rows,series,options,hover:hover<0?null:hover,activeField:previous?.activeField??null});installHover(canvas);render(canvas);}
function render(canvas) {
  const state=states.get(canvas);if(!state)return;const {rows,series,options}=state;
  const dpr = window.devicePixelRatio || 1, rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * dpr)); canvas.height = Math.max(1, Math.round(rect.height * dpr));
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0);
  const w=rect.width,h=rect.height,p={l:84,r:18,t:16,b:38};state.plot=p;
  ctx.clearRect(0,0,w,h); ctx.font='11px ui-monospace'; ctx.fillStyle=getComputedStyle(document.body).color; ctx.globalAlpha=.6;
  if (!rows.length) { ctx.fillText('waiting for metric rows',p.l,p.t+18); return; }
  const xfield=options.xfield||'step',xs=rows.map(r=>r[xfield]),vals=[]; series.forEach(s=>rows.forEach(r=>{if(r[s.field]!=null) vals.push(r[s.field]);}));
  if (!vals.length) return;
  let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...vals),ymax=Math.max(...vals);
  if(xmin===xmax){xmin-=1;xmax+=1;} if(ymin===ymax){ymin-=1;ymax+=1;}
  let ys=niceStep((ymax-ymin)*1.12);ymin=Math.floor((ymin-(ymax-ymin)*.06)/ys)*ys;ymax=Math.ceil((ymax+(ymax-ymin)*.06)/ys)*ys;
  const X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r), Y=y=>p.t+(ymax-y)/(ymax-ymin)*(h-p.t-p.b);state.X=X;state.Y=Y;
  const ink=getComputedStyle(document.body).color;ctx.strokeStyle=ink;ctx.fillStyle=ink;ctx.textBaseline='middle';
  for(let y=ymin,i=0;y<=ymax+ys*.25&&i<20;y+=ys,i++){const py=Y(y);ctx.globalAlpha=.12;ctx.beginPath();ctx.moveTo(p.l,py);ctx.lineTo(w-p.r,py);ctx.stroke();ctx.globalAlpha=.62;ctx.textAlign='right';ctx.fillText(y.toFixed(ys<.1?2:1),p.l-10,py);ctx.textAlign='start';}
  const xstep=niceStep(xmax-xmin,6),xstart=Math.ceil(xmin/xstep)*xstep;ctx.textBaseline='alphabetic';for(let step=xstart,i=0;step<=xmax+xstep*.1&&i<20;step+=xstep,i++){const x=X(step),label=Math.round(step).toString();ctx.globalAlpha=.55;ctx.fillText(label,Math.max(p.l,Math.min(w-p.r-ctx.measureText(label).width,x-ctx.measureText(label).width/2)),h-12);}
  ctx.globalAlpha=.55;const xlabel=options.xlabel||'optimizer step';ctx.fillText(xlabel,(p.l+w-p.r)/2-ctx.measureText(xlabel).width/2,h-2);
  if(options.ylabel){ctx.save();ctx.translate(14,(p.t+h-p.b)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.fillText(options.ylabel,0,0);ctx.restore();ctx.textAlign='start';}
  series.forEach(s=>{ctx.strokeStyle=colors[s.field];ctx.globalAlpha=state.activeField===s.field?1:(s.alpha??1);ctx.lineWidth=(s.width??2)+(state.activeField===s.field?1:0);ctx.setLineDash(s.dash||[]);ctx.beginPath();let open=false;
    rows.forEach(r=>{if(r[s.field]==null)return;const x=X(r[xfield]),y=Y(r[s.field]);if(!open){ctx.moveTo(x,y);open=true;}else ctx.lineTo(x,y);});ctx.stroke();ctx.setLineDash([]);
    if(s.markers){ctx.fillStyle=colors[s.field];ctx.globalAlpha=1;rows.forEach(r=>{if(r[s.field]==null)return;const x=X(r[xfield]),y=Y(r[s.field]),z=s.markerSize||3;ctx.beginPath();if(s.diamond){ctx.moveTo(x,y-z);ctx.lineTo(x+z,y);ctx.lineTo(x,y+z);ctx.lineTo(x-z,y);ctx.closePath();}else ctx.arc(x,y,z,0,Math.PI*2);ctx.fill();});}});
  if(state.hover!=null){const r=rows[state.hover],x=X(r[xfield]);ctx.strokeStyle=ink;ctx.globalAlpha=.35;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,p.t);ctx.lineTo(x,h-p.b);ctx.stroke();series.forEach(s=>{if(r[s.field]==null)return;ctx.fillStyle=colors[s.field];ctx.globalAlpha=1;ctx.beginPath();ctx.arc(x,Y(r[s.field]),state.activeField===s.field?7:4,0,Math.PI*2);ctx.fill();ctx.strokeStyle=getComputedStyle(document.body).backgroundColor;ctx.lineWidth=2;ctx.stroke();});}
}
async function update(){
  try { const response=await fetch('/data',{cache:'no-store'}), payload=await response.json(), rows=payload.rows,meta=payload.meta||{};
    const age=payload.mtime_ns==null?null:Math.max(0,Math.floor((Date.now()-payload.mtime_ns/1e6)/1000));
    document.getElementById('status').textContent=rows.length?(age==null?'metrics loaded':`log changed ${age}s ago`):'waiting for metrics';
    document.getElementById('identity').textContent=[meta.arch&&meta.arm&&`${meta.arch}/${meta.arm}`,meta.attention_flavor,meta.projection_impl&&`${meta.projection_impl.toLowerCase()} projection`,meta.objective&&`objective ${meta.objective}`,meta.seq_len&&`T=${meta.seq_len}`,meta.d_model&&`d=${meta.d_model}`,meta.layers&&`${meta.layers} layers`,meta.heads&&`${meta.heads} heads`,meta.corpus,meta.code&&`code ${meta.code}`,meta.run_seed&&`root ${meta.run_seed}`].filter(Boolean).join(' · ');
    if(rows.length){const r=rows[rows.length-1], first=rows[0], dt=r.wall_s-first.wall_s, ds=r.step-first.step,lastVal=[...rows].reverse().find(x=>x.val!=null);
      document.getElementById('step').textContent=r.step;
      document.getElementById('task').textContent=fmt(r.task);
      document.getElementById('val').textContent=lastVal?fmt(lastVal.val):'—';
      document.getElementById('valLabel').textContent=lastVal?`held-out loss · nats/byte · step ${lastVal.step}`:'held-out loss · nats/byte · not sampled';
      document.getElementById('weightDensity').textContent=fmt(meta.weight_density_pct??r.density_pct,5)+'%';
      document.getElementById('attentionDensity').textContent=meta.attention_density_pct==null?'—':fmt(meta.attention_density_pct,4)+'%';
      document.getElementById('rate').textContent=dt>0?fmt(ds/dt,3):'—';}
    chart(document.getElementById('loss'),rows,[
      {field:'task',alpha:.82,width:1.8,markers:true,markerSize:2.2},
      {field:'val',width:1.7,dash:[6,5],markers:true,markerSize:5,diamond:true},
    ],{ylabel:'loss (nats/byte)',xfield:xMode==='wall'?'wall_total_s':'step',xlabel:xMode==='wall'?'cumulative wall time (seconds)':'optimizer step'});
    const exact=meta.row_degree_min===meta.row_degree_max&&meta.column_degree_min===meta.column_degree_max;
    const tokenFact=meta.attention_flavor==='dense-bidi'?'dense bidirectional; 100% of T²; full score matrix':meta.degree==null?'unknown':`strict k=${meta.degree}; ${fmt(meta.attention_density_pct,5)}% of T²; ${fmt(meta.score_reduction,1)}× fewer score cells`;
    document.getElementById('facts').innerHTML=`
      <div class="fact"><b>Token attention</b><span>${tokenFact}</span></div>
      <div class="fact"><b>Regularity</b><span>${exact?`verified ${meta.row_degree_min}-in / ${meta.column_degree_min}-out in the run preamble`:'not recovered from log'}; support shared across heads within each layer</span></div>
      <div class="fact"><b>Projection support</b><span>${rows.length?fmt(meta.weight_density_pct??rows[rows.length-1].density_pct,5)+'% active weights':'waiting'}${meta.live_weights?` (${meta.live_weights.toLocaleString()} / ${meta.ambient_weights.toLocaleString()})`:''}; separate coordinate space from token attention</span></div>
      <div class="fact"><b>Topology evolution</b><span>disabled for this arm (check_every=0); age cohorts are unmeasured, not zero</span></div>`;
    const topologyActive=rows.some(r=>(r.nursery_pct||0)>0||(r.young_pct||0)>0||(r.tenured_pct||0)>0);
    document.getElementById('topologySection').hidden=!topologyActive;
    if(topologyActive)chart(document.getElementById('topology'),rows,[{field:'nursery_pct',markers:true},{field:'young_pct',markers:true},{field:'tenured_pct',markers:true}],{ylabel:'share (%)'});
  } catch(error) { document.getElementById('status').textContent=String(error); }
}
function setAxis(mode){xMode=mode;document.getElementById('wallAxis').classList.toggle('active',mode==='wall');document.getElementById('stepAxis').classList.toggle('active',mode==='step');update();}
document.getElementById('wallAxis').addEventListener('click',()=>setAxis('wall'));
document.getElementById('stepAxis').addEventListener('click',()=>setAxis('step'));
window.addEventListener('resize',()=>document.querySelectorAll('canvas').forEach(render)); update(); setInterval(update,750);
</script>
"""


def handler_for(
    log_path: pathlib.Path, wall_offset_s: float = 0.0,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib protocol name
            if self.path.split("?", 1)[0] == "/data":
                rows = parse_metrics(log_path)
                for row in rows:
                    if row["wall_s"] is not None:
                        row["wall_total_s"] = float(row["wall_s"]) + wall_offset_s
                metadata = parse_run_metadata(log_path)
                metadata["wall_offset_s"] = wall_offset_s
                body = json.dumps({
                    "rows": rows,
                    "meta": metadata,
                    "mtime_ns": log_path.stat().st_mtime_ns if log_path.exists() else None,
                }, separators=(",", ":")).encode()
                content_type = "application/json"
            elif self.path.split("?", 1)[0] == "/":
                body = PAGE.encode()
                content_type = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    return Handler


def self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "console.log"
        path.write_text(
            "noise\nstep\ttask\tval\tdensity%\tlambda\tratio_set\tnursery%\tyoung%\ttenured%\twall\n"
            "5\t4.2\tNaN\t1.0\t1e-3\t.1\t0\t100\t0\t2.5\n",
            encoding="utf-8",
        )
        rows = parse_metrics(path)
        assert rows == [{
            "step": 5, "task": 4.2, "val": None, "density_pct": 1.0,
            "lambda": 1e-3, "ratio_set": .1, "nursery_pct": 0.0,
            "young_pct": 100.0, "tenured_pct": 0.0, "wall_s": 2.5,
        }]
        assert parse_run_metadata(path) == {}
        path.write_text(
            "# arch = mini arm = g8 batch = 1\n"
            "# seeds run=1718291692782557375 init=1718291692782557375\n"
            "# FULL CML transformer code 41c40ae58797 d_model 768 n_layer 17 q_head 12 seq_len 257 "
            "attention_impl Expander { degree: 10, local_radius: 0, switches_per_edge: 8 } "
            "objective=final-next-byte projection_impl Panel born 0.99731% -> target 0.99731% density "
            "(1000003 live / 100270080 ambient)\n"
            "# attention support layers=17 row_degree=10..10 column_degree=10..10\n"
            "# corpus spans train_docs=2504 index=data/pulpsf_gutenberg.bin.spans.tsv\n",
            encoding="utf-8",
        )
        metadata = parse_run_metadata(path)
        assert metadata["seq_len"] == 257
        assert metadata["degree"] == 10
        assert math.isclose(float(metadata["attention_density_pct"]), 1000 / 257)
        assert math.isclose(float(metadata["weight_density_pct"]), 100000300 / 100270080)
        assert metadata["run_seed"] == "1718291692782557375"
        assert metadata["attention_flavor"] == "expander-k10-local0"
        assert metadata["arch"] == "mini" and metadata["arm"] == "g8"
        assert metadata["projection_impl"] == "Panel"
        assert metadata["corpus"] == "pulpsf_gutenberg"
        assert metadata["row_degree_min"] == metadata["column_degree_max"] == 10
    print("live_curves self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=pathlib.Path, nargs="?")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--wall-offset", type=float, default=0.0,
        help="seconds completed before this resumed log segment",
    )
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.log is None:
        parser.error("log is required unless --self-test is used")
    server = ThreadingHTTPServer(
        (args.host, args.port), handler_for(args.log.resolve(), args.wall_offset)
    )
    url = f"http://{args.host}:{server.server_port}/"
    print(f"NightRoad live curves: {url} <- {args.log.resolve()}", flush=True)
    if args.open:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
