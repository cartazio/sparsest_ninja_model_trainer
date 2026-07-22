#!/usr/bin/env -S uv run --script
"""Serve a live NightRoad dashboard from a console log."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import pathlib
import re
import threading
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


METRIC_ROW = re.compile(r"^[0-9]+\t")
UPDATE_ROW = re.compile(r"^UPDATE\t")
FIELDS = (
    "step", "task", "val", "density_pct", "lambda", "ratio_set",
    "nursery_pct", "young_pct", "tenured_pct", "wall_s",
)
ECHARTS_JS = pathlib.Path(__file__).resolve().parents[1] / "node_modules/echarts/dist/echarts.min.js"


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
                    metadata["corpus_index"] = match.group(1)
                    name = pathlib.Path(match.group(1)).name
                    metadata["corpus"] = name.removesuffix(".bin.spans.tsv")
            elif line.startswith("# training sampler rolling-book"):
                match = re.search(r"\bstride=(\d+) overlap=(\d+) boundary=(\S+)", line)
                if match:
                    metadata.update({
                        "sample_stride": int(match.group(1)),
                        "sample_overlap": int(match.group(2)),
                        "sample_boundary": match.group(3),
                    })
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


def parse_metrics(path: pathlib.Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    by_step: dict[int, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if UPDATE_ROW.match(line):
                values = line.rstrip("\n").split("\t")
                if len(values) != 5:
                    continue
                try:
                    step, task, wall = int(values[1]), float(values[2]), float(values[3])
                    samples = []
                    for sample in values[4].split(","):
                        start, loss = sample.split(":", 1)
                        samples.append({"global_start": int(start), "loss": float(loss)})
                except ValueError:
                    continue
                row = by_step.setdefault(step, {field: None for field in FIELDS})
                row.update({
                    "step": step, "task": task, "wall_s": wall,
                    "task_exact": True, "samples": samples,
                })
                continue
            if not METRIC_ROW.match(line):
                continue
            values = line.rstrip("\n").split("\t")
            if len(values) != len(FIELDS):
                continue
            try:
                parsed_row: dict[str, int | float | None] = {"step": int(values[0])}
                for field, text in zip(FIELDS[1:], values[1:]):
                    if text == "NA":
                        parsed_row[field] = None
                        continue
                    value = float(text)
                    parsed_row[field] = value if math.isfinite(value) else None
            except ValueError:
                continue
            step = int(parsed_row["step"])
            row = by_step.setdefault(step, {field: None for field in FIELDS})
            if row.get("task_exact"):
                row["task_average"] = parsed_row["task"]
                row["report_wall_s"] = parsed_row["wall_s"]
                parsed_row.pop("task")
                parsed_row.pop("wall_s")
            row.update(parsed_row)
    return [by_step[step] for step in sorted(by_step)]


def display_authors(catalog_text: str) -> str:
    people = [part.strip() for part in catalog_text.split(";")]
    creators = [person for person in people if not re.search(r"\[[^]]+\]", person)] or people
    displayed = []
    for person in creators[:3]:
        fields = [field.strip() for field in person.split(",")]
        if len(fields) >= 2:
            displayed.append(f"{fields[1]} {fields[0]}")
        else:
            displayed.append(person)
    return " & ".join(displayed)


class CorpusCatalog:
    def __init__(self, spans: list[tuple[int, int, str]], labels: dict[str, dict[str, str]]):
        self.spans = spans
        self.starts = [span[0] for span in spans]
        self.labels = labels

    def resolve(self, global_start: int) -> dict[str, int | str] | None:
        index = bisect.bisect_right(self.starts, global_start) - 1
        if index < 0:
            return None
        start, end, document_id = self.spans[index]
        if global_start >= end:
            return None
        result: dict[str, int | str] = {
            "document_id": document_id,
            "document": document_id[:12],
            "document_offset": global_start - start,
        }
        result.update(self.labels.get(document_id, {}))
        return result


def load_corpus_catalog(index_text: object) -> CorpusCatalog | None:
    if not isinstance(index_text, str) or not index_text:
        return None
    supplied = pathlib.Path(index_text).expanduser()
    candidates = [supplied]
    if not supplied.is_absolute():
        candidates.extend([pathlib.Path.cwd() / supplied, pathlib.Path(__file__).parent.parent / supplied])
    span_alias = next((candidate for candidate in candidates if candidate.exists()), None)
    if span_alias is None:
        return None
    span_path = span_alias.resolve()
    spans = []
    with span_path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 4:
                spans.append((int(fields[1]), int(fields[2]), fields[3]))
    labels: dict[str, dict[str, str]] = {}
    archive_documents: dict[str, dict[str, str]] = {}
    ledger_paths = (
        span_alias.with_name(span_alias.name.removesuffix(".spans.tsv") + ".sources.jsonl"),
        span_path.with_name(span_path.name.removesuffix(".spans.tsv") + ".sources.jsonl"),
    )
    ledger_path = next((candidate for candidate in ledger_paths if candidate.exists()), None)
    if ledger_path is not None:
        with ledger_path.open("r", encoding="utf-8", errors="replace") as source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                document_id = record.get("document_id")
                if not isinstance(document_id, str):
                    continue
                label = (
                    record.get("title") or record.get("subject")
                    or record.get("name") or record.get("member")
                )
                if not label:
                    label = record.get("url") or record.get("dataset") or document_id[:12]
                source_label = record.get("channel") or record.get("dataset") or label
                labels[document_id] = {"document": str(label), "source": str(source_label)}
                for field in ("author", "channel", "date", "subject"):
                    value = record.get(field)
                    if value:
                        labels[document_id][field] = str(value)
                member, archive = record.get("member"), record.get("archive")
                match = re.search(r"(?:^|/)pg(\d+)\.txt$", member) if isinstance(member, str) else None
                if match and isinstance(archive, str):
                    gutenberg_id = match.group(1)
                    labels[document_id]["gutenberg_id"] = gutenberg_id
                    archive_documents.setdefault(archive, {})[gutenberg_id] = document_id
    for archive_text, documents in archive_documents.items():
        archive = pathlib.Path(archive_text).expanduser()
        if not archive.exists():
            continue
        try:
            with zipfile.ZipFile(archive) as source:
                metadata_member = next(
                    (name for name in source.namelist() if name.endswith("/pulp_meta.json") or name == "pulp_meta.json"),
                    None,
                )
                if metadata_member is None:
                    continue
                metadata = json.loads(source.read(metadata_member))
        except (OSError, zipfile.BadZipFile, json.JSONDecodeError):
            continue
        entries = metadata.get("pulp", []) if isinstance(metadata, dict) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            document_id = documents.get(str(entry.get("Text#", "")))
            title = entry.get("Title")
            if document_id is None or not isinstance(title, str) or not title:
                continue
            labels[document_id]["document"] = title
            authors = entry.get("Authors")
            if isinstance(authors, str) and authors:
                labels[document_id]["author"] = display_authors(authors)
    return CorpusCatalog(sorted(spans), labels)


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
  .metric.sample b { font-size:14px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  section { margin-top: 22px; }
  h2 { font: 620 15px system-ui; margin: 0; }
  .subtitle { margin: 3px 0 8px; opacity: .62; font-size: 11px; }
  .chart { position: relative; border: 1px solid color-mix(in srgb, CanvasText 12%, transparent); border-radius: 9px; padding: 4px; }
  canvas { width: 100%; height: 360px; display: block; touch-action: none; }
  #loss { width:100%; height:420px; }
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
  .echarts-tip { max-width:min(520px,calc(100vw - 24px)); padding:9px 11px !important; border-radius:7px !important; font:11px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace !important; }
  .echarts-tip b { font-size:12px; }
  .echarts-tip .row { display:flex; justify-content:space-between; gap:18px; }
  .tip-label { display:flex; align-items:center; gap:7px; }
  .tip-mark { display:inline-block; flex:0 0 auto; width:13px; height:3px; background:var(--c); }
  .tip-mark.dot { width:7px; height:7px; border-radius:50%; }
  .tip-mark.diamond { width:8px; height:8px; transform:rotate(45deg); }
  .facts { display: grid; grid-template-columns: repeat(auto-fit,minmax(205px,1fr)); gap: 8px; }
  .sample-ledger { width:100%; border-collapse:collapse; font-size:11px; }
  .sample-ledger th,.sample-ledger td { padding:6px 8px; border-bottom:1px solid color-mix(in srgb,CanvasText 11%,transparent); text-align:left; vertical-align:top; }
  .sample-ledger th { opacity:.6; font-weight:600; }
  .sample-ledger td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  .fact b { display:block; font: 600 14px system-ui; margin-bottom: 4px; }
  .fact span { opacity: .7; font-size: 11px; line-height: 1.45; display:block; }
  details.explainer { margin: 9px 0; padding: 8px 10px; border-left: 3px solid color-mix(in srgb, #286cff 55%, transparent); background: color-mix(in srgb, CanvasText 3%, Canvas); font-size: 11px; line-height: 1.5; }
  details.explainer summary { cursor:pointer; font-weight:650; font-family:system-ui; }
  .explain-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:8px 18px; margin-top:8px; }
  .explain-grid p { margin:0; }
  #topologySection[hidden] { display:none; }
  #returnLive { margin-left:auto; }
  #returnLive:disabled { opacity:.35; cursor:default; }
  #topology { height: 180px; }
  @media (max-width: 650px) { canvas,#loss { height: 300px; } main { padding-top:16px; } }
</style>
<main>
<header><h1>NightRoad live curves</h1><span id="status">waiting for metrics</span></header>
<div id="identity">reading run identity…</div>
<div class="metrics">
  <div class="metric"><b id="step">—</b><span>step</span></div>
  <div class="metric"><b id="task">—</b><span id="taskLabel">training loss · nats/byte</span></div>
  <div class="metric"><b id="val">—</b><span id="valLabel">held-out loss · nats/byte</span></div>
  <div class="metric"><b id="rate">—</b><span>end-to-end steps / second</span></div>
  <div class="metric"><b id="weightDensity">—</b><span>active projection weights</span></div>
  <div class="metric"><b id="attentionDensity">—</b><span>attention matrix occupancy</span></div>
  <div class="metric sample"><b id="sampleDoc">—</b><span id="sampleOffset">latest training document</span></div>
</div>
<section>
  <h2>Next-byte prediction loss</h2>
  <div class="subtitle">Every vertical value is loss in nats per byte; lower is better. Hover for exact values.</div>
  <details class="explainer">
    <summary>How to read this chart and its units</summary>
    <div class="explain-grid">
      <p><b>Vertical axis.</b> Loss is −ln(probability assigned to the correct next byte). A loss of 3 nats means about 5% probability for the correct byte.</p>
      <p><b>Nats versus bits.</b> exp(loss) is perplexity, an “equally likely choices” equivalent. 3 nats ≈ 20.1 choices; 3 bits = 8 choices; 8 choices = ln(8) ≈ 2.079 nats.</p>
      <p><b>Blue.</b> Actual training measurements. Instrumented logs show every optimizer update; older logs show report-window averages. Units: nats/byte.</p>
      <p><b>Orange diamonds.</b> Actual held-out measurements, each averaged over the same 8 fixed unseen bytes. Units: nats/byte. Dashed segments are visual guides, not intermediate samples.</p>
      <p><b>Green.</b> Running minimum of the observed held-out values. It records best-so-far arrival and never substitutes for the orange trajectory.</p>
      <p><b>Horizontal axis.</b> Optimizer step. Lower loss is better; held-out loss matters most for comparing model flavors.</p>
    </div>
  </details>
  <div class="legend"><span id="trainLegend" class="key" style="--c:#4f8cff">training loss measurements</span><span class="key" style="--c:#293f72">training 31-update mean</span><span class="key" style="--c:#9b6dd6">training record birth/death staircase</span><span class="key" style="--c:#ef7d57">held-out loss · actual 8-byte averages</span><span class="key" style="--c:#41a66a">held-out running minimum</span></div>
  <div class="plot-tools"><span>horizontal axis:</span><button id="wallAxis" class="active" type="button">wall time · primary</button><button id="stepAxis" type="button">optimizer step · diagnostic</button><span>bottom handles = time · right handles = loss range</span><button id="returnLive" type="button" disabled>return to live</button></div>
  <div class="chart"><div id="loss" role="img" aria-label="Training and validation loss chart with an interactive overview navigator"></div></div>
</section>
<section>
  <h2>Training-loss lifecycle</h2>
  <div class="subtitle">exact update losses; 31-update rolling statistics; each new record is born when it replaces the previous incumbent</div>
  <div id="trainingFacts" class="facts"></div>
</section>
<section>
  <h2>Held-out trajectory statistics</h2>
  <div class="subtitle">empirical order statistics over actual fixed-probe evaluations; no smoothing</div>
  <div id="trajectoryFacts" class="facts"></div>
</section>
<section>
  <h2>Recent training samples</h2>
  <div class="subtitle">exact source identity for each optimizer update; newest first</div>
  <div id="sampleHistory">waiting for per-update sample provenance</div>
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
<script src="/echarts.min.js"></script>
<script>
const colors = {task:'#4f8cff', task_mean:'#293f72', task_min:'#9b6dd6', val:'#ef7d57', val_min:'#41a66a', nursery_pct:'#b276e8', young_pct:'#d9a441', tenured_pct:'#d85c8d'};
const states = new WeakMap(), tooltip=document.getElementById('tooltip');
let xMode='wall',updating=false,allChartRows=[],zoomLive=true,zoomWidth=180,yZoomStart=0,yZoomEnd=100,applyingZoom=false,renderedLastStep=null,lossChartReady=false;
const lossElement=document.getElementById('loss'),lossChart=echarts.init(lossElement,null,{renderer:'canvas'});
function niceStep(span,target=5){const raw=span/target,p=10**Math.floor(Math.log10(raw)),n=raw/p;return (n<=1?1:n<=2?2:n<=5?5:10)*p;}
function fmt(v,n=4){return v==null?'—':Number(v).toFixed(n)}
function esc(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function quantile(values,p){if(!values.length)return null;const xs=[...values].sort((a,b)=>a-b),h=(xs.length-1)*p,lo=Math.floor(h),hi=Math.ceil(h);if(lo===hi)return xs[lo];return xs[lo]*(hi-h)+xs[hi]*(h-lo);}
function withLossStats(rows,windowSize=31){let valBest=null,taskBest=null,births=0;return rows.map((row,index)=>{if(row.val!=null)valBest=valBest==null?row.val:Math.min(valBest,row.val);let taskRecordBirth=false;if(row.task!=null&&(taskBest==null||row.task<taskBest)){taskBest=row.task;taskRecordBirth=true;births++;}const recent=rows.slice(Math.max(0,index-windowSize+1),index+1).map(item=>item.task).filter(value=>value!=null);return {...row,val_min:valBest,task_min:taskBest,task_record_birth:taskRecordBirth,task_record_count:births,task_roll_mean:recent.reduce((sum,value)=>sum+value,0)/recent.length,task_roll_p10:quantile(recent,.1),task_roll_median:quantile(recent,.5),task_roll_p90:quantile(recent,.9)};});}
function wallOf(row){return row.wall_total_s??row.wall_s;}
function point(row,index,field){return row[field]==null?null:{value:[xMode==='wall'?wallOf(row):row.step,row[field]],rowIndex:index};}
function lossTooltip(params){
  const task=params.find(p=>p.seriesName==='training'),any=task??params[0];if(!any)return '';
  const row=allChartRows[any.data.rowIndex],kind=row.task_exact?'exact optimizer update':'report-window average';
  const samples=(row.samples||[]).map((sample,index)=>`<div class="row"><span>${row.samples.length>1?`sample ${index+1} · `:''}${esc(sample.document??('global '+sample.global_start))}${sample.author?` — ${esc(sample.author)}`:''}</span><span>${sample.gutenberg_id?`Gutenberg ${esc(sample.gutenberg_id)} · `:''}${sample.document_offset==null?'':`offset ${sample.document_offset.toLocaleString()} · `}${fmt(sample.loss)} nats</span></div>`).join('');
  return `<b>step ${row.step}</b><div class="row"><span>cumulative wall time</span><span>${fmt(wallOf(row),2)} seconds</span></div><div class="row"><span>training · ${kind}</span><span>${fmt(row.task)} nats/byte</span></div><div class="row"><span>training · 31-update mean</span><span>${fmt(row.task_roll_mean)} nats/byte</span></div><div class="row"><span>training record incumbent${row.task_record_birth?' · born here':''}</span><span>${fmt(row.task_min)} nats/byte</span></div>${samples}<div class="row"><span>held-out · fixed 8-window probe</span><span>${row.val==null?'not sampled here':fmt(row.val)+' nats/byte'}</span></div><div class="row"><span>best held-out through step</span><span>${fmt(row.val_min)} nats/byte</span></div>`;
}
function lossSeries(){const common={type:'line',connectNulls:false,animation:false,clip:true};return [
    {...common,id:'training',name:'training',data:allChartRows.map((row,index)=>point(row,index,'task')),showSymbol:false,sampling:'minmax',lineStyle:{color:colors.task,width:1.2,opacity:.62},itemStyle:{color:colors.task}},
    {...common,id:'training-mean',name:'training 31-update mean',data:allChartRows.map((row,index)=>point(row,index,'task_roll_mean')),showSymbol:false,lineStyle:{color:colors.task_mean,width:2.2},itemStyle:{color:colors.task_mean}},
    {...common,id:'training-record',name:'training record incumbent',data:allChartRows.map((row,index)=>point(row,index,'task_min')),step:'end',showSymbol:false,lineStyle:{color:colors.task_min,width:1.5},itemStyle:{color:colors.task_min}},
    {type:'scatter',id:'training-births',name:'training record births',data:allChartRows.map((row,index)=>row.task_record_birth?point(row,index,'task_min'):null).filter(Boolean),symbol:'circle',symbolSize:6,itemStyle:{color:colors.task_min},animation:false},
    {...common,id:'held-out',name:'held-out',data:allChartRows.map((row,index)=>point(row,index,'val')).filter(Boolean),symbol:'diamond',symbolSize:8,showSymbol:true,lineStyle:{color:colors.val,width:1.7,type:'dashed'},itemStyle:{color:colors.val}},
    {...common,id:'held-out-record',name:'held-out running minimum',data:allChartRows.map((row,index)=>point(row,index,'val_min')).filter(Boolean),showSymbol:false,lineStyle:{color:colors.val_min,width:1.5},itemStyle:{color:colors.val_min}},
  ];}
function renderLoss(reset=false){
  if(!allChartRows.length)return;const first=xMode==='wall'?wallOf(allChartRows[0]):allChartRows[0].step,latest=xMode==='wall'?wallOf(allChartRows.at(-1)):allChartRows.at(-1).step,span=Math.max(1,latest-first),width=Math.min(span,zoomWidth),start=zoomLive?Math.max(0,100*(latest-width-first)/span):undefined;
  const series=lossSeries();
  if(lossChartReady&&!reset){lossChart.setOption({series},{lazyUpdate:true});renderedLastStep=allChartRows.at(-1).step;return;}
  applyingZoom=true;
  lossChart.setOption({animation:false,textStyle:{fontFamily:'ui-monospace, SFMono-Regular, Menlo, monospace'},grid:{left:70,right:58,top:18,bottom:78},tooltip:{trigger:'axis',axisPointer:{type:'cross',snap:true},className:'echarts-tip',confine:true,formatter:lossTooltip},xAxis:{type:'value',name:xMode==='wall'?'cumulative wall time (seconds)':'optimizer step',nameLocation:'middle',nameGap:28,axisLabel:{formatter:xMode==='wall'?'{value}s':'{value}'}},yAxis:{type:'value',name:'loss (nats/byte)',nameLocation:'middle',nameGap:48,scale:true,splitLine:{lineStyle:{opacity:.18}}},dataZoom:[{id:'x-inside',type:'inside',xAxisIndex:0,filterMode:'none',zoomOnMouseWheel:true,moveOnMouseMove:true,moveOnMouseWheel:false,start:zoomLive?start:undefined,end:zoomLive?100:undefined},{id:'x-slider',type:'slider',xAxisIndex:0,filterMode:'none',height:34,bottom:8,showDataShadow:true,realtime:true,brushSelect:true,start:zoomLive?start:undefined,end:zoomLive?100:undefined},{id:'y-slider',type:'slider',yAxisIndex:0,filterMode:'none',width:18,right:8,top:22,bottom:78,showDataShadow:false,realtime:true,start:yZoomStart,end:yZoomEnd}],series},{notMerge:true,lazyUpdate:false});
  applyingZoom=false;lossChartReady=true;renderedLastStep=allChartRows.at(-1).step;document.getElementById('returnLive').disabled=zoomLive;
}
lossChart.on('datazoom',event=>{if(applyingZoom||!allChartRows.length)return;for(const zoom of (event.batch??[event])){const id=zoom.dataZoomId??event.dataZoomId??'';if(id==='y-slider'){yZoomStart=zoom.start??yZoomStart;yZoomEnd=zoom.end??yZoomEnd;continue;}if(!id.startsWith('x-'))continue;const start=zoom.start??0,end=zoom.end??100,first=xMode==='wall'?wallOf(allChartRows[0]):allChartRows[0].step,latest=xMode==='wall'?wallOf(allChartRows.at(-1)):allChartRows.at(-1).step;zoomWidth=Math.max(1,(end-start)/100*Math.max(1,latest-first));zoomLive=end>=99.5;}document.getElementById('returnLive').disabled=zoomLive;});
function installHover(canvas){if(canvas.dataset.hover)return;canvas.dataset.hover='yes';
  canvas.addEventListener('pointermove',event=>{const state=states.get(canvas);if(!state||!state.rows.length)return;const rect=canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
    if(x<state.plot.l||x>rect.width-state.plot.r){state.hover=null;tooltip.style.display='none';render(canvas);return;}
    const xfield=state.options.xfield||'step';let best=0,dist=Infinity;state.rows.forEach((r,i)=>{const d=Math.abs(state.X(r[xfield])-x);if(d<dist){dist=d;best=i;}});state.hover=best;render(canvas);
    let nearest=null,ydist=Infinity;state.series.forEach(s=>{if(state.rows[best][s.field]==null)return;const d=Math.abs(state.Y(state.rows[best][s.field])-y);if(d<ydist){ydist=d;nearest=s.field;}});state.activeField=ydist<=14?nearest:null;render(canvas);
    const r=state.rows[best],active=f=>state.activeField===f?' active':'',kind=r.task_exact?'exact optimizer update':'report-window average';
    const samples=(r.samples||[]).map((sample,index)=>`<div class="row"><span>${r.samples.length>1?`sample ${index+1} · `:''}${esc(sample.document??('global '+sample.global_start))}${sample.author?` — ${esc(sample.author)}`:''}</span><span>${sample.gutenberg_id?`Gutenberg ${esc(sample.gutenberg_id)} · `:''}${sample.document_offset==null?'':`offset ${sample.document_offset.toLocaleString()} · `}${fmt(sample.loss)} nats</span></div>`).join('');
    tooltip.innerHTML=`<b>step ${r.step}</b><div class="row"><span>cumulative wall time</span><span>${fmt(r.wall_total_s??r.wall_s,2)} seconds</span></div><div class="row${active('task')}"><span class="tip-label"><i class="tip-mark dot" style="--c:${colors.task}"></i>training measurement · ${kind}</span><span>${fmt(r.task)} nats/byte</span></div>${samples}<div class="row${active('val')}"><span class="tip-label"><i class="tip-mark diamond" style="--c:${colors.val}"></i>held-out measurement · actual 8-byte average</span><span>${r.val==null?'not sampled here':fmt(r.val)+' nats/byte'}</span></div><div class="row${active('val_min')}"><span class="tip-label"><i class="tip-mark" style="--c:${colors.val_min}"></i>best held-out value through this step</span><span>${fmt(r.val_min)} nats/byte</span></div>`;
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
  if(updating)return;updating=true;
  try { const response=await fetch('/data',{cache:'no-store'}), payload=await response.json(), rows=payload.rows,meta=payload.meta||{};
    const age=payload.mtime_ns==null?null:Math.max(0,Math.floor((Date.now()-payload.mtime_ns/1e6)/1000));
    document.getElementById('status').textContent=rows.length?(age==null?'metrics loaded':`log changed ${age}s ago`):'waiting for metrics';
    document.getElementById('identity').textContent=[meta.arch&&meta.arm&&`${meta.arch}/${meta.arm}`,meta.attention_flavor,meta.projection_impl&&`${meta.projection_impl.toLowerCase()} projection`,meta.objective&&`objective ${meta.objective}`,meta.seq_len&&`T=${meta.seq_len}`,meta.sample_stride&&`rolling stride=${meta.sample_stride} overlap=${meta.sample_overlap}`,meta.d_model&&`d=${meta.d_model}`,meta.layers&&`${meta.layers} layers`,meta.heads&&`${meta.heads} heads`,meta.corpus,meta.code&&`code ${meta.code}`,meta.run_seed&&`root ${meta.run_seed}`].filter(Boolean).join(' · ');
    if(rows.length){const r=rows[rows.length-1], first=rows[0], dt=r.wall_s-first.wall_s, ds=r.step-first.step,lastVal=[...rows].reverse().find(x=>x.val!=null),lastSample=[...rows].reverse().find(x=>x.samples?.length),exact=rows.some(x=>x.task_exact);
      document.getElementById('step').textContent=r.step;
      document.getElementById('task').textContent=fmt(r.task);
      document.getElementById('taskLabel').textContent=exact?'training loss · nats/byte · exact update':'training loss · nats/byte · report average';
      document.getElementById('trainLegend').textContent=exact?'training loss · exact optimizer updates':'training loss · report-window averages';
      document.getElementById('val').textContent=lastVal?fmt(lastVal.val):'—';
      document.getElementById('valLabel').textContent=lastVal?`held-out loss · nats/byte · step ${lastVal.step}`:'held-out loss · nats/byte · not sampled';
      document.getElementById('weightDensity').textContent=fmt(meta.weight_density_pct??r.density_pct,5)+'%';
      document.getElementById('attentionDensity').textContent=meta.attention_density_pct==null?'—':fmt(meta.attention_density_pct,4)+'%';
      const sample=lastSample?.samples[0],shortDoc=sample?.document?.split('/').pop();document.getElementById('sampleDoc').textContent=shortDoc??'—';document.getElementById('sampleOffset').textContent=sample?`${sample.author?`by ${sample.author} · `:''}${sample.gutenberg_id?`Gutenberg ${sample.gutenberg_id} · `:''}byte ${sample.document_offset?.toLocaleString()??'—'} · step ${lastSample.step}`:'latest training document';
      document.getElementById('rate').textContent=dt>0?fmt(ds/dt,3):'—';}
    allChartRows=withLossStats(rows);if(allChartRows.at(-1)?.step!==renderedLastStep)renderLoss();const training=allChartRows.filter(row=>row.task!=null),trainingValues=training.map(row=>row.task),trainingBest=training.reduce((a,b)=>a==null||b.task<a.task?b:a,null),trainingLast=training.at(-1),incumbent=[...training].reverse().find(row=>row.task_record_birth),trainPassage=threshold=>training.find(row=>row.task<=threshold),trainFraction=threshold=>trainingValues.length?100*trainingValues.filter(value=>value<=threshold).length/trainingValues.length:null;
    document.getElementById('trainingFacts').innerHTML=trainingValues.length?`
      <div class="fact"><b>Minimum</b><span>${fmt(trainingBest.task)} nats/byte at step ${trainingBest.step} / ${fmt(wallOf(trainingBest),1)}s; ${trainingValues.length} exact updates</span></div>
      <div class="fact"><b>Median and middle half</b><span>median ${fmt(quantile(trainingValues,.5))}; p10–p90 ${fmt(quantile(trainingValues,.1))}–${fmt(quantile(trainingValues,.9))} nats/byte</span></div>
      <div class="fact"><b>First passage and residence</b><span>≤3.5: ${trainPassage(3.5)?`step ${trainPassage(3.5).step}`:'not observed'}; ≤3.0: ${trainPassage(3.0)?`step ${trainPassage(3.0).step}`:'not observed'}; ${fmt(trainFraction(3.0),1)}% ≤3.0</span></div>
      <div class="fact"><b>Record births and deaths</b><span>${trainingLast.task_record_count} births; ${Math.max(0,trainingLast.task_record_count-1)} replaced incumbents; current record born step ${incumbent.step}, age ${trainingLast.step-incumbent.step} updates / ${fmt(wallOf(trainingLast)-wallOf(incumbent),1)}s</span></div>`:'<div class="fact"><b>Waiting</b><span>no exact training updates in this log yet</span></div>';
    const validations=rows.filter(row=>row.val!=null),values=validations.map(row=>row.val),best=validations.reduce((a,b)=>a==null||b.val<a.val?b:a,null),lastVal=validations.at(-1);
    const passage=threshold=>validations.find(row=>row.val<=threshold),fraction=threshold=>values.length?100*values.filter(value=>value<=threshold).length/values.length:null;
    document.getElementById('trajectoryFacts').innerHTML=values.length?`
      <div class="fact"><b>Minimum</b><span>${fmt(best.val)} nats/byte at step ${best.step} / ${fmt(best.wall_total_s??best.wall_s,1)}s; ${values.length} probe evaluations</span></div>
      <div class="fact"><b>Median and middle half</b><span>median ${fmt(quantile(values,.5))}; p25–p75 ${fmt(quantile(values,.25))}–${fmt(quantile(values,.75))} nats/byte</span></div>
      <div class="fact"><b>First passage</b><span>≤3.5: ${passage(3.5)?`step ${passage(3.5).step} / ${fmt(passage(3.5).wall_total_s??passage(3.5).wall_s,1)}s`:'not observed'}; ≤3.0: ${passage(3.0)?`step ${passage(3.0).step} / ${fmt(passage(3.0).wall_total_s??passage(3.0).wall_s,1)}s`:'not observed'}</span></div>
      <div class="fact"><b>Residence and current gap</b><span>${fmt(fraction(3.5),1)}% ≤3.5; ${fmt(fraction(3.0),1)}% ≤3.0; latest−best ${fmt(lastVal.val-best.val)} nats</span></div>`:'<div class="fact"><b>Waiting</b><span>no held-out evaluations in this log yet</span></div>';
    const recentSamples=rows.filter(row=>row.samples?.length).flatMap(row=>row.samples.map(sample=>({step:row.step,...sample}))).slice(-12).reverse();
    document.getElementById('sampleHistory').innerHTML=recentSamples.length?`<table class="sample-ledger"><thead><tr><th>step</th><th>book</th><th>author</th><th>source position</th><th>loss</th></tr></thead><tbody>${recentSamples.map(sample=>`<tr><td class="num">${sample.step}</td><td>${esc(sample.document??sample.source??sample.document_id)}</td><td>${esc(sample.author??'—')}</td><td>${sample.gutenberg_id?`Gutenberg ${esc(sample.gutenberg_id)} · `:''}byte ${sample.document_offset?.toLocaleString()??'—'}</td><td class="num">${fmt(sample.loss)} nats</td></tr>`).join('')}</tbody></table>`:'waiting for per-update sample provenance';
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
  finally { updating=false; }
}
function setAxis(mode){xMode=mode;zoomWidth=mode==='wall'?180:300;zoomLive=true;lossChartReady=false;document.getElementById('wallAxis').classList.toggle('active',mode==='wall');document.getElementById('stepAxis').classList.toggle('active',mode==='step');renderLoss(true);}
document.getElementById('wallAxis').addEventListener('click',()=>setAxis('wall'));
document.getElementById('stepAxis').addEventListener('click',()=>setAxis('step'));
document.getElementById('returnLive').addEventListener('click',()=>{zoomLive=true;lossChartReady=false;renderLoss(true);});
window.addEventListener('resize',()=>{lossChart.resize();document.querySelectorAll('#topology').forEach(render);}); update(); setInterval(update,250);
</script>
"""


def handler_for(
    log_path: pathlib.Path, wall_offset_s: float = 0.0,
    history_logs: tuple[pathlib.Path, ...] = (),
) -> type[BaseHTTPRequestHandler]:
    catalog = load_corpus_catalog(parse_run_metadata(log_path).get("corpus_index"))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib protocol name
            if self.path.split("?", 1)[0] == "/data":
                by_step: dict[int, dict[str, object]] = {}
                for segment, offset in (
                    *((history, 0.0) for history in history_logs),
                    (log_path, wall_offset_s),
                ):
                    for row in parse_metrics(segment):
                        if row["wall_s"] is not None:
                            row["wall_total_s"] = float(row["wall_s"]) + offset
                        by_step[int(row["step"])] = row
                rows = [by_step[step] for step in sorted(by_step)]
                for row in rows:
                    if catalog is not None:
                        for sample in row.get("samples", []):
                            resolved = catalog.resolve(int(sample["global_start"]))
                            if resolved is not None:
                                sample.update(resolved)
                metadata = parse_run_metadata(log_path)
                metadata["wall_offset_s"] = wall_offset_s
                body = json.dumps({
                    "rows": rows,
                    "meta": metadata,
                    "mtime_ns": max(
                        (path.stat().st_mtime_ns for path in (*history_logs, log_path) if path.exists()),
                        default=None,
                    ),
                }, separators=(",", ":")).encode()
                content_type = "application/json"
            elif self.path.split("?", 1)[0] == "/echarts.min.js":
                if not ECHARTS_JS.exists():
                    self.send_error(503, "run npm install to provide the local ECharts asset")
                    return
                body = ECHARTS_JS.read_bytes()
                content_type = "text/javascript; charset=utf-8"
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
        path.write_text(
            "5\t4.2\tNA\t1.0\t1e-3\t.1\t0\t100\t0\t2.5\n",
            encoding="utf-8",
        )
        assert parse_metrics(path)[0]["val"] is None
        path.write_text(
            "UPDATE\t5\t4.1000\t2.400\t110:4.1000\n"
            "5\t4.2\t3.9\t1.0\t1e-3\t.1\t0\t100\t0\t2.5\n",
            encoding="utf-8",
        )
        merged = parse_metrics(path)
        assert len(merged) == 1
        assert merged[0]["task"] == 4.1 and merged[0]["task_average"] == 4.2
        assert merged[0]["wall_s"] == 2.4 and merged[0]["report_wall_s"] == 2.5
        assert merged[0]["task_exact"] is True
        assert merged[0]["samples"] == [{"global_start": 110, "loss": 4.1}]
        assert parse_run_metadata(path) == {}
        path.write_text(
            "# arch = mini arm = g8 batch = 1\n"
            "# seeds run=1718291692782557375 init=1718291692782557375\n"
            "# FULL CML transformer code 41c40ae58797 d_model 768 n_layer 17 q_head 12 seq_len 257 "
            "attention_impl Expander { degree: 10, local_radius: 0, switches_per_edge: 8 } "
            "objective=final-next-byte projection_impl Panel born 0.99731% -> target 0.99731% density "
            "(1000003 live / 100270080 ambient)\n"
            "# attention support layers=17 row_degree=10..10 column_degree=10..10\n"
            "# corpus spans train_docs=2504 index=data/pulpsf_gutenberg.bin.spans.tsv\n"
            "# training sampler rolling-book stride=64 overlap=193 boundary=uniform-random-book-start\n",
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
        assert metadata["corpus_index"] == "data/pulpsf_gutenberg.bin.spans.tsv"
        assert metadata["sample_stride"] == 64 and metadata["sample_overlap"] == 193

        archive = pathlib.Path(directory) / "books.zip"
        with zipfile.ZipFile(archive, "w") as target:
            target.writestr("bundle/pulp_meta.json", json.dumps({"pulp": [{
                "Text#": "42", "Title": "A Better Name",
                "Authors": "Example, Alice, 1900-1980; Artist, Ida [Illustrator]",
            }]}))
        spans = pathlib.Path(directory) / "tiny.bin.spans.tsv"
        spans.write_text("# header\ntrain\t100\t200\tdoc-1\n", encoding="utf-8")
        spans.with_name("tiny.bin.sources.jsonl").write_text(
            json.dumps({
                "document_id": "doc-1", "member": "books/pg42.txt", "archive": str(archive),
            }) + "\n", encoding="utf-8",
        )
        catalog = load_corpus_catalog(str(spans))
        assert catalog is not None
        assert catalog.resolve(110) == {
            "document_id": "doc-1", "document": "A Better Name", "document_offset": 10,
            "source": "books/pg42.txt", "gutenberg_id": "42", "author": "Alice Example",
        }

        thread_spans = pathlib.Path(directory) / "threads.bin.spans.tsv"
        thread_spans.write_text("# header\ntrain\t200\t300\tdoc-2\n", encoding="utf-8")
        thread_spans.with_name("threads.bin.sources.jsonl").write_text(
            json.dumps({
                "document_id": "doc-2", "subject": "Type classes and fractions",
                "author": "Alice Example", "channel": "comp.lang.functional",
                "date": "1997/12/24",
            }) + "\n",
            encoding="utf-8",
        )
        thread_catalog = load_corpus_catalog(str(thread_spans))
        assert thread_catalog is not None
        assert thread_catalog.resolve(211) == {
            "document_id": "doc-2", "document": "Type classes and fractions",
            "document_offset": 11, "source": "comp.lang.functional",
            "subject": "Type classes and fractions", "author": "Alice Example",
            "channel": "comp.lang.functional", "date": "1997/12/24",
        }
        span_alias = pathlib.Path(directory) / "current.bin.spans.tsv"
        ledger_alias = pathlib.Path(directory) / "current.bin.sources.jsonl"
        span_alias.symlink_to(thread_spans.name)
        ledger_alias.symlink_to(thread_spans.with_name("threads.bin.sources.jsonl").name)
        alias_catalog = load_corpus_catalog(str(span_alias))
        assert alias_catalog is not None
        assert alias_catalog.resolve(211)["document"] == "Type classes and fractions"
        assert catalog.resolve(200) is None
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
    parser.add_argument(
        "--history-log", action="append", type=pathlib.Path, default=[],
        help="earlier zero-based wall-time segment; repeat in chronological order",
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
        (args.host, args.port), handler_for(
            args.log.resolve(), args.wall_offset,
            tuple(path.resolve() for path in args.history_log),
        )
    )
    url = f"http://{args.host}:{server.server_port}/"
    print(f"NightRoad live curves: {url} <- {args.log.resolve()}", flush=True)
    if args.open:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
