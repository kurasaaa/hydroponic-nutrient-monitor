"""Web dashboard: open http://<pi-address>:5050 from any phone/laptop on the same Wi-Fi.

    python scripts/dashboard.py            # run alongside: python scripts/run_system.py
    python scripts/dashboard.py --port 8080

Read-only view of the CSV logs written by run_system.py (so it can never break logging):
live sensor values, warnings, latest photo + CNN / NPK result, leaf metrics, sensor trend
charts, recent classifications, CSV downloads, and a "Capture now" button (asks the running
monitor to capture + classify immediately).

Anyone on the same network can open it. Do not port-forward it to the internet.
"""
import argparse
import csv
import io
import math
import sys
from collections import deque
from pathlib import Path

import _bootstrap  # noqa: F401
from flask import Flask, abort, jsonify, request, send_file

from src.sensors.alerts import environment_warnings
from src.sensors.packet import SENSOR_FIELDS
from src.sensors.serial_source import PUMP_COMMAND
from src.utils.config import ConfigError, load_config, resolve_path
from src.utils.timeutil import now, parse_iso


def newest(folder: Path, pattern: str) -> Path | None:
    files = [p for p in folder.glob(pattern) if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def tail_rows(path: Path | None, n: int) -> list[dict]:
    """Last n rows of a CSV without loading the whole file into pandas."""
    if path is None or not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            header = fh.readline()
            lines = deque(fh, maxlen=n)
    except OSError:
        return []
    return list(csv.DictReader(io.StringIO(header + "".join(lines))))


def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def create_app(cfg: dict) -> Flask:
    app = Flask(__name__)
    sensor_dir = resolve_path(cfg["sensors"]["log_file"]).parent
    inf_log = resolve_path(cfg["logging"]["inference_log"])
    inf_dir, image_dir = inf_log.parent, inf_log.parent / "images"
    history = int(cfg.get("dashboard", {}).get("history_rows", 2000))

    def sensor_log():
        return newest(sensor_dir, "sensor_log*.csv")

    def inference_log():
        return newest(inf_dir, "inference_log*.csv")

    @app.get("/")
    def index():
        return PAGE

    @app.get("/api/latest")
    def latest():
        s = (tail_rows(sensor_log(), 1) or [{}])[-1]
        i = (tail_rows(inference_log(), 1) or [{}])[-1]
        values = {k: num(s.get(k)) for k in SENSOR_FIELDS}
        warnings = environment_warnings(values if s else None, cfg, s.get("pump_state", "") or "")
        age = None
        if s.get("timestamp"):
            try:
                age = (now() - parse_iso(s["timestamp"])).total_seconds()
            except (ValueError, TypeError):
                pass
        if age is None or age > 120:
            warnings.append("SENSORS: NO RECENT DATA - is run_system.py running / ESP32 connected?")
        return jsonify({"sensor": s, "values": values, "sensor_age_seconds": age, "inference": i,
                        "warnings": warnings})

    @app.get("/api/sensors")
    def sensors():
        rows = tail_rows(sensor_log(), min(int(request.args.get("n", history)), 20000))
        return jsonify([{"t": r.get("timestamp"), "source": r.get("source"),
                         **{k: num(r.get(k)) for k in SENSOR_FIELDS}} for r in rows])

    @app.get("/api/inference")
    def inference():
        return jsonify(tail_rows(inference_log(), min(int(request.args.get("n", 50)), 5000)))

    @app.get("/image/<name>")
    def image(name):
        if name == "latest":
            name = Path((tail_rows(inference_log(), 1) or [{}])[-1].get("image_path") or "x").name
        p = (image_dir / Path(name).name).resolve()   # only files inside the images folder
        if p.parent != image_dir.resolve() or not p.is_file():
            abort(404)
        return send_file(p, max_age=0)

    @app.post("/api/capture")
    def capture():
        inf_dir.mkdir(parents=True, exist_ok=True)
        (inf_dir / "capture_request").write_text(now().isoformat())
        return jsonify({"ok": True, "message": "Capture requested - the photo appears within a few seconds "
                                               "if run_system.py is running."})

    @app.post("/api/pump")
    def pump():
        cmd = "PUMP " + str((request.get_json(silent=True) or {}).get("cmd", "")).upper().strip()
        if not PUMP_COMMAND.fullmatch(cmd):
            return jsonify({"ok": False, "message": "Invalid pump command."}), 400
        inf_dir.mkdir(parents=True, exist_ok=True)
        (inf_dir / "pump_request").write_text(cmd)
        return jsonify({"ok": True, "message": f"Sent {cmd}. The pump state updates with the next sensor reading."})

    @app.get("/download/<which>")
    def download(which):
        p = {"sensors": sensor_log(), "inference": inference_log()}.get(which)
        if p is None or not p.exists():
            abort(404)
        return send_file(p, as_attachment=True, download_name=p.name)

    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hydroponic Monitor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#f4f6f3;--card:#fff;--ink:#1d2a1f;--mute:#667;--line:#dde3dc;--ok:#2e7d32;--warn:#b26a00;--bad:#c62828;--acc:#2f6f4f}
@media (prefers-color-scheme:dark){:root{--bg:#111613;--card:#1a211c;--ink:#e6ece6;--mute:#9aa59c;--line:#2b352d;--acc:#7cc39a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,sans-serif}
header{padding:14px 16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
h1{font-size:19px;margin:0}main{padding:0 16px 32px;display:grid;gap:14px;max-width:1200px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile .k{color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.04em}.tile .v{font-size:22px;font-weight:600}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}@media(max-width:800px){.two{grid-template-columns:1fr}}
img{width:100%;border-radius:8px;background:#000;min-height:120px}.warn{color:var(--bad);font-weight:600}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.sim{background:#fff3cd;color:#7a5a00}button,a.btn{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:8px 14px;font-size:14px;cursor:pointer;text-decoration:none}
a.btn{background:transparent;color:var(--acc);border:1px solid var(--acc)}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}.scroll{overflow-x:auto}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}.charts canvas{max-height:200px}
small{color:var(--mute)}
</style></head><body>
<header><h1>Hydroponic Plant Monitor</h1><div><span id="src" class="pill">…</span> <span id="clock"><small></small></span></div></header>
<main>
<div class="card" id="warnbox"><b>Status</b><div id="warnings"><small>loading…</small></div></div>
<div class="card"><div class="grid" id="tiles"></div><small id="age"></small></div>
<div class="two">
 <div class="card"><b>Latest photo</b> <small id="imgts"></small><img id="photo" alt="Latest captured plant photo">
  <p><button onclick="capture()">Capture now</button> <small id="capmsg"></small></p></div>
 <div class="card"><b>CNN classification result</b><div id="pred"><small>No classification yet.</small></div></div>
</div>
<div class="card"><b>Water pump</b> <small>(top-up relay; each run is capped at the firmware's safety limit)</small>
 <p><button onclick="pump('RUN '+document.getElementById('psec').value)">Run pump</button>
  for <select id="psec"><option>5</option><option selected>10</option><option>20</option><option>30</option></select> s
  <button onclick="pump('STOP')" style="background:var(--bad)">Stop + lock</button>
  <button onclick="pump('RESET')">Unlock</button></p><small id="pumpmsg"></small></div>
<div class="card"><b>Sensor trends</b> <small>(last readings)</small><div class="charts" id="charts"></div></div>
<div class="card"><b>Recent classifications</b> <a class="btn" href="/download/inference">Download CSV</a>
 <a class="btn" href="/download/sensors">Sensor CSV</a><div class="scroll"><table id="hist"></table></div></div>
</main>
<script>
const F=[["water_temp_c","Water temp","°C",1],["air_temp_c","Air temp","°C",1],["humidity_pct","Humidity","%",1],
["pressure_hpa","Pressure","hPa",1],["ph","pH","",2],["tds_ppm","TDS","ppm",0],["water_level_cm","Water level","cm",1]];
const fmt=(v,d,u="")=>v==null||v===""||isNaN(+v)?"—":(+v).toFixed(d)+(u?" "+u:"");
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let charts={};
async function latest(){
 const r=await (await fetch("/api/latest")).json(),s=r.sensor||{},i=r.inference||{};
 document.getElementById("tiles").innerHTML=F.map(([k,l,u,d])=>`<div class="tile"><div class="k">${l}</div><div class="v">${fmt(r.values[k],d,u)}</div></div>`).join("")
  +`<div class="tile"><div class="k">Pump</div><div class="v">${esc(s.pump_state||"—")}</div></div>`;
 const sim=s.source==="simulated";const p=document.getElementById("src");p.textContent=sim?"SIMULATED sensors":(s.source?"ESP32 sensors (real)":"no sensor data");p.className="pill"+(sim?" sim":"");
 document.getElementById("age").textContent=r.sensor_age_seconds==null?"":`Last reading ${Math.round(r.sensor_age_seconds)} s ago (${esc(s.timestamp)})`;
 document.getElementById("warnings").innerHTML=r.warnings.length?r.warnings.map(w=>`<div class="warn">⚠ ${esc(w)}</div>`).join(""):`<div style="color:var(--ok)">✓ No warnings</div>`;
 if(i.timestamp){
  document.getElementById("photo").src="/image/latest?t="+encodeURIComponent(i.timestamp);document.getElementById("imgts").textContent=i.timestamp;
  const pc=i.predicted_class||"",c=+i.confidence;
  document.getElementById("pred").innerHTML=`<div class="tile"><div class="k">Binary CNN (study model)</div><div class="v">${esc(pc.replace(/_/g,"-"))}</div>
  <small>confidence ${fmt(c*100,1,"%")} · CONTROL ${fmt(i.control_probability,2)} · N-WITHHELD ${fmt(i.nitrogen_withheld_probability,2)}</small></div><br>
  <div class="tile"><div class="k">YOLO NPK model</div><div class="v">${esc((i.npk_class||"—").replace(/_/g," "))}</div><small>${esc((i.npk_probabilities||"").split(";").filter(Boolean).map(p=>{const [k,v]=p.split("=");return `${k.replace("_DEFICIENT","").replace(/_/g," ")} ${fmt(+v,2)}`}).join(" · "))}</small></div><br>
  <div class="tile"><div class="k">Leaf measures (OpenCV)</div><small>canopy ${fmt(i.canopy_fraction*100,1,"%")} · ExG greenness ${fmt(i.greenness_exg,3)} · hue ${fmt(i.mean_hue,1)}</small></div>`;}
}
async function trends(){
 const rows=await (await fetch("/api/sensors")).json();if(!window.Chart||!rows.length)return;
 const labels=rows.map(r=>(r.t||"").slice(5,16).replace("T"," "));const box=document.getElementById("charts");
 for(const [k,l,u] of F){ if(!rows.some(r=>r[k]!=null))continue;
  if(!charts[k]){const d=document.createElement("div");d.innerHTML=`<small>${l} ${u?"("+u+")":""}</small><canvas></canvas>`;box.appendChild(d);
   charts[k]=new Chart(d.querySelector("canvas"),{type:"line",data:{labels:[],datasets:[{data:[],borderColor:getComputedStyle(document.documentElement).getPropertyValue("--acc"),pointRadius:0,borderWidth:1.5,spanGaps:true}]},
   options:{animation:false,plugins:{legend:{display:false}},scales:{x:{ticks:{maxTicksLimit:5}}}}});}
  charts[k].data.labels=labels;charts[k].data.datasets[0].data=rows.map(r=>r[k]);charts[k].update();}
}
async function hist(){
 const rows=(await (await fetch("/api/inference?n=30")).json()).reverse();
 document.getElementById("hist").innerHTML="<tr><th>Time</th><th>CNN</th><th>Conf.</th><th>NPK</th><th>Canopy</th><th>ExG</th><th>Warnings</th></tr>"+
 rows.map(r=>`<tr><td><a href="/image/${encodeURIComponent((r.image_path||"").split(/[\\/]/).pop())}" target="_blank">${esc(r.timestamp)}</a></td><td>${esc(r.predicted_class)}</td><td>${fmt(r.confidence*100,0,"%")}</td><td>${esc(r.npk_class)}</td><td>${fmt(r.canopy_fraction*100,1,"%")}</td><td>${fmt(r.greenness_exg,3)}</td><td>${esc(r.warnings)}</td></tr>`).join("");
}
async function capture(){const r=await (await fetch("/api/capture",{method:"POST"})).json();document.getElementById("capmsg").textContent=r.message;setTimeout(()=>{latest();hist()},4000);}
async function pump(c){const r=await (await fetch("/api/pump",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({cmd:c})})).json();document.getElementById("pumpmsg").textContent=r.message;setTimeout(latest,3000);}
function tick(){latest().catch(()=>{});document.querySelector("#clock small").textContent=new Date().toLocaleTimeString();}
tick();trends();hist();setInterval(tick,5000);setInterval(()=>{trends().catch(()=>{});hist().catch(()=>{})},30000);
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    d = cfg.get("dashboard", {})
    host, port = args.host or d.get("host", "0.0.0.0"), args.port or d.get("port", 5000)
    print(f"Dashboard: http://localhost:{port}  (on a phone: http://<this-computer's-IP>:{port})")
    create_app(cfg).run(host=host, port=port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
