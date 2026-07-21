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
  body { margin: 20px; background: Canvas; color: CanvasText; }
  header { display: flex; gap: 24px; align-items: baseline; flex-wrap: wrap; }
  h1 { font: 600 18px system-ui; margin: 0; }
  #status { opacity: .7; }
  .metrics { display: flex; gap: 24px; flex-wrap: wrap; margin: 14px 0; }
  .metric b { display: block; font: 600 22px system-ui; }
  .metric span { opacity: .65; font-size: 12px; }
  section { margin-top: 18px; }
  h2 { font: 500 14px system-ui; margin: 0 0 6px; }
  canvas { width: 100%; height: 280px; display: block; }
  .legend { display: flex; gap: 18px; font-size: 12px; margin-bottom: 4px; }
  .key::before { content: ""; display: inline-block; width: 12px; height: 3px; margin: 0 6px 2px 0; background: var(--c); }
</style>
<header><h1>NightRoad live curves</h1><span id="status">waiting for metrics</span></header>
<div class="metrics">
  <div class="metric"><b id="step">—</b><span>step</span></div>
  <div class="metric"><b id="task">—</b><span>train loss</span></div>
  <div class="metric"><b id="val">—</b><span>validation loss</span></div>
  <div class="metric"><b id="rate">—</b><span>steps / second</span></div>
  <div class="metric"><b id="density">—</b><span>live density</span></div>
</div>
<section>
  <h2>Loss</h2>
  <div class="legend"><span class="key" style="--c:#4f8cff">training</span><span class="key" style="--c:#ef7d57">validation</span></div>
  <canvas id="loss"></canvas>
</section>
<section>
  <h2>Topology state</h2>
  <div class="legend"><span class="key" style="--c:#56b870">density %</span><span class="key" style="--c:#b276e8">nursery %</span><span class="key" style="--c:#d9a441">young %</span><span class="key" style="--c:#d85c8d">tenured %</span></div>
  <canvas id="topology"></canvas>
</section>
<script>
const colors = {task:'#4f8cff', val:'#ef7d57', density_pct:'#56b870', nursery_pct:'#b276e8', young_pct:'#d9a441', tenured_pct:'#d85c8d'};
function draw(canvas, rows, fields) {
  const dpr = window.devicePixelRatio || 1, rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, rect.width * dpr); canvas.height = Math.max(1, rect.height * dpr);
  const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const w=rect.width,h=rect.height,p={l:48,r:14,t:10,b:28};
  ctx.clearRect(0,0,w,h); ctx.font='11px ui-monospace'; ctx.fillStyle=getComputedStyle(document.body).color; ctx.globalAlpha=.6;
  if (!rows.length) { ctx.fillText('waiting for metric rows',p.l,p.t+18); return; }
  const xs=rows.map(r=>r.step), vals=[]; fields.forEach(f=>rows.forEach(r=>{if(r[f]!=null) vals.push(r[f]);}));
  if (!vals.length) return;
  let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...vals),ymax=Math.max(...vals);
  if(xmin===xmax){xmin-=1;xmax+=1;} if(ymin===ymax){ymin-=1;ymax+=1;} const pad=(ymax-ymin)*.08; ymin-=pad;ymax+=pad;
  const X=x=>p.l+(x-xmin)/(xmax-xmin)*(w-p.l-p.r), Y=y=>p.t+(ymax-y)/(ymax-ymin)*(h-p.t-p.b);
  ctx.strokeStyle=getComputedStyle(document.body).color;ctx.globalAlpha=.15;ctx.beginPath();
  for(let i=0;i<5;i++){const y=p.t+i*(h-p.t-p.b)/4;ctx.moveTo(p.l,y);ctx.lineTo(w-p.r,y);}ctx.stroke();
  ctx.globalAlpha=.65;ctx.fillText(xmin.toFixed(0),p.l,h-8);ctx.fillText(xmax.toFixed(0),w-p.r-ctx.measureText(xmax.toFixed(0)).width,h-8);
  ctx.fillText(ymax.toFixed(3),2,p.t+4);ctx.fillText(ymin.toFixed(3),2,h-p.b);
  fields.forEach(f=>{ctx.strokeStyle=colors[f];ctx.globalAlpha=1;ctx.lineWidth=2;ctx.beginPath();let open=false;
    rows.forEach(r=>{if(r[f]==null){open=false;return;}const x=X(r.step),y=Y(r[f]);if(!open){ctx.moveTo(x,y);open=true;}else ctx.lineTo(x,y);});ctx.stroke();});
}
function fmt(v,n=4){return v==null?'—':Number(v).toFixed(n)}
async function update(){
  try { const response=await fetch('/data',{cache:'no-store'}), payload=await response.json(), rows=payload.rows;
    document.getElementById('status').textContent=rows.length?`updated ${new Date().toLocaleTimeString()}`:'waiting for metrics';
    if(rows.length){const r=rows[rows.length-1], first=rows[0], dt=r.wall_s-first.wall_s, ds=r.step-first.step;
      document.getElementById('step').textContent=r.step;
      document.getElementById('task').textContent=fmt(r.task);
      document.getElementById('val').textContent=fmt(r.val);
      document.getElementById('density').textContent=fmt(r.density_pct,3)+'%';
      document.getElementById('rate').textContent=dt>0?fmt(ds/dt,3):'—';}
    draw(document.getElementById('loss'),rows,['task','val']);
    draw(document.getElementById('topology'),rows,['density_pct','nursery_pct','young_pct','tenured_pct']);
  } catch(error) { document.getElementById('status').textContent=String(error); }
}
window.addEventListener('resize',update); update(); setInterval(update,750);
</script>
"""


def handler_for(log_path: pathlib.Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib protocol name
            if self.path.split("?", 1)[0] == "/data":
                body = json.dumps({"rows": parse_metrics(log_path)}, separators=(",", ":")).encode()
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
    print("live_curves self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=pathlib.Path, nargs="?")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.log is None:
        parser.error("log is required unless --self-test is used")
    server = ThreadingHTTPServer((args.host, args.port), handler_for(args.log.resolve()))
    url = f"http://{args.host}:{server.server_port}/"
    print(f"NightRoad live curves: {url} <- {args.log.resolve()}", flush=True)
    if args.open:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
