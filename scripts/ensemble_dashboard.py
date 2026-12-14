"""Read-only localhost dashboard for the fixed-ensemble manuscript experiments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timezone
from bindra.manuscript.generator_dashboard import snapshot as generator_snapshot,panel_html
from bindra.manuscript.docking_dashboard import snapshot as docking_snapshot, generator_summary


def read(path, fallback=None):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):return fallback


def snapshot(root):
    root=Path(root)
    telemetry=generator_snapshot(root)
    source=read(root/"study_sources.json",{}).get("benchmark_root", "runs/manuscript/20261012/broad-esmc-last")
    final=read(Path(source)/"davis/optimization/final/summary.json",{})
    rows=[]
    for request in telemetry["runs"]:
        arm,seed=request["arm"],request["seed"]
        phase=request['phase']
        rows.append({"arm":arm,"seed":seed,"state":'validation / checkpoint' if phase=='validation_or_checkpoint' else phase,
            "epoch":request['epoch'],"batch":request['batch'],"batches":request['batches'],
            "best_validation_loss":request['best_validation_loss'],
            "training_loss":request['latest_training_loss'],
            "samples_exported":request['samples_exported'],"history":request['history']})
    structures=read(root/'structures/summary.json',read(root/'structures/prepared.json',{}))
    queries=read(Path(telemetry['generator_root'])/'query_selection.json',{})
    docking=read(root/'docking/summary.json',{})
    cases=read(root/'docking/cases.json',{}).get('cases',[])
    native=[read(root/'docking'/item['folder']/'redocking.json') for item in cases]
    assessed=sum(item is not None for item in native)
    docking={**docking,'qualifying_receptors':sum(bool(item and item.get('gate',{}).get('passed')) for item in native),
        'selected_receptors':len(cases),'assessed_receptors':assessed}
    if cases and assessed<len(cases):
        docking={**docking,'state':f'native_redocking_in_progress ({assessed}/{len(cases)} receptors)',
            'assessed_receptors':assessed,'selected_receptors':len(cases)}
    return {"checked_at":datetime.now(timezone.utc).isoformat(),"status":read(root/"status.json",{}),
        "model":final.get("ensemble_metrics",{}),"ensemble":read(root/"ensemble.json",{}),
        "verification":read(root/"verification/complete.json"),
        "cohort":read(root/"generator/cohort/cohort_manifest.json"),"fishing":read(root/"fishing/prepared.json"),
        "structures":{key:structures.get(key) for key in ('n_complexes','n_target_groups')},
        "graph_qc":read(root/'generator/graph_qc.json'),
        "cache":read(root/"generator/condition_cache/progress.json"),"queries":{key:queries.get(key) for key in ('selected','primary_strict_kd_queries','maximum','shortfall')},
        "generator":rows,"generator_planned_fits":telemetry["counts"]["planned_runs"],
        "generator_summary":generator_summary(telemetry),"generator_counts":telemetry['counts'],
        "docking":docking,"docking_live":docking_snapshot(root),
        "acceptance":read(root/"study_acceptance.json")}


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BINDRA | Ensemble study</title>
<style>*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:#172b3a;font:15px system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 4px}h2{font-size:18px;margin:0 0 15px}.muted{color:#536874}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:23px 0}.card,section{background:white;border:1px solid #d6e0e8;border-radius:12px;padding:20px}.card strong{display:block;font-size:30px;color:#0072b2}.card span{font-size:13px;color:#536874}section{margin:16px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{text-align:left;padding:11px;border-bottom:1px solid #e6edf2}th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#536874}code{font-size:12px}#stages{display:flex;gap:8px;flex-wrap:wrap}.stage{padding:9px 12px;border-radius:6px;background:#eef2f6;font-size:13px}.complete{background:#e2f3ed;color:#006b4a}.running{background:#e0f0fb;color:#005d91}.failed{background:#ffeded;color:#9d2525}progress{width:100%;height:12px;accent-color:#0072b2}.notice{padding:13px 16px;border-left:4px solid #e69f00;background:#fff7e7}svg{width:100%;height:180px}button{background:#0072b2;color:white;border:0;border-radius:5px;padding:7px 12px;cursor:pointer}footer{padding:20px 0;color:#536874;font-size:12px}@media(max-width:650px){main{padding:15px}.grid{grid-template-columns:repeat(2,1fr)}h1{font-size:25px}.card{padding:15px}.card strong{font-size:24px}}</style>
<main><h1>BINDRA <span class="muted">/ ensemble manuscript study</span></h1><div class="muted">Binding INference Design Retrieval and Attention · Davis pKd · fixed three-model predictor</div>
<div class="grid"><div class="card"><span>Frozen Davis test MSE · pKd²</span><strong id="mse">—</strong><span>5,010 official test pairs</span></div><div class="card"><span>Concordance index</span><strong id="ci">—</strong><span>Equal mean of three predictions</span></div><div class="card"><span>Generator fits completed</span><strong id="fits">—</strong><span>Staged comparison and confirmation</span></div><div class="card"><span>Generated draws exported</span><strong id="draws">0</strong><span>100 draws per held-out query</span></div></div>
<section><h2>Execution</h2><div id="stages"></div><p id="active"></p><progress id="bar" value="0" max="1"></progress><p class="muted" id="cache"></p><div class="notice" id="note">Affinity checkpoints and Davis test predictions remain frozen. Supporting results appear only after actual completion.</div></section>
<section><h2>Data and validation coverage</h2><div class="scroll"><table><tbody id="coverage"></tbody></table></div></section>
<section><h2>Generator training and sampling</h2><div class="scroll"><table><thead><tr><th>Condition</th><th>Seed</th><th>Status</th><th>Epoch</th><th>Batch</th><th>Best validation loss</th><th>Draws</th></tr></thead><tbody id="rows"></tbody></table></div><p class="muted">Validation selects generator checkpoints. Sampling, docking, and ensemble scores never update the affinity model.</p></section>
<section><h2>Evidence boundaries</h2><p>Primary affinity predictions are pKd. Ki and IC50 label separate generator cohorts; they are not affinity heads of this model. Crystal agreement, attention sensitivity, measured analog recovery, and docking plausibility are reported separately.</p><p class="muted">Member disagreement is descriptive, not a calibrated confidence interval. Historical test exposure and all exclusions remain in the manuscript audit.</p></section><footer id="time"></footer></main>
<script>const stages=['verify','prepare','cache','structures','fishing','generator','docking','report'];const el=x=>document.getElementById(x);function txt(id,t){el(id).textContent=t}function cell(row,v){let t=document.createElement('td');t.textContent=v??'—';row.append(t)}const fmt=v=>v==null?'—':Number(v).toFixed(5);async function update(){try{let r=await fetch('/progress.json',{cache:'no-store'});let d=await r.json();txt('mse',fmt(d.model.mse));txt('ci',fmt(d.model.concordance_index));txt('fits',d.generator.filter(x=>x.state==='complete').length+' / '+(d.generator_planned_fits??d.generator.length));txt('draws',d.generator.reduce((a,x)=>a+x.samples_exported,0).toLocaleString());el('stages').replaceChildren();for(let s of stages){let p=document.createElement('span');let state=d.status.steps?.[s]?.state??'queued';p.className='stage '+state;p.textContent=s+' · '+state;el('stages').append(p)}txt('active',(d.status.active_step??'Waiting for next stage')+' — '+(d.status.state??'preparing'));txt('note',d.status.error??'The three affinity checkpoints and original Davis test predictions remain frozen. New generator parameters are trained independently.');let current=d.generator.find(x=>x.state==='training');el('bar').max=current?.batches??1;el('bar').value=current?.batch??0;txt('cache',d.cache?'Feature cache: member '+d.cache.member+'/3 · '+d.cache.completed+'/'+d.cache.total+' target/seed contexts':'Frozen feature cache progress will appear here.');el('coverage').replaceChildren();for(let [a,b] of [['Generator train / validation / test pairs',d.cohort?JSON.stringify(d.cohort.counts):'Audit running'],['Verified-assay delta pairs',d.cohort?.verified_delta_pairs],['Eligible fishing target groups',d.fishing?.n_queries],['Fishing candidates',d.fishing?.n_candidates],['Crystal complexes / target groups',d.structures?d.structures.n_complexes+' / '+d.structures.n_target_groups:'Pending QC'],['Selected generator queries',d.queries?.selected],['Prediction reproduction gate',d.verification?'Passed':'Pending or investigating'],['Docking',d.docking?.state??'Queued']]){let row=document.createElement('tr');cell(row,a);cell(row,b);el('coverage').append(row)}el('rows').replaceChildren();for(let x of d.generator){let row=document.createElement('tr');for(let v of [x.arm,x.seed,x.state,x.epoch+' / 20',x.batch==null?'—':x.batch+' / '+x.batches,fmt(x.best_validation_loss),x.samples_exported])cell(row,v);el('rows').append(row)}txt('time','Updated '+new Date(d.checked_at).toLocaleString()+' · read-only monitor · refreshes every 5 seconds')}catch(e){txt('time','Refresh unavailable: '+e.message)}}update();setInterval(update,5000);</script></html>'''


HTML=HTML.replace("['verify','prepare','cache','structures','fishing','generator','docking','report']",
                  "['verify','prepare','structures','exposure','fishing','cache','generator','docking','report']")
HTML=HTML.replace("d.status.error??", "(d.status.state==='failed'?d.status.error:null)??")
HTML=HTML.replace("d.verification?'Passed':'Pending or investigating'",
                  "d.verification?'Passed ≤1 BF16 output step; original predictions retained':'Pending or investigating'")
HTML=HTML.replace("el('bar').max=current?.batches??1;el('bar').value=current?.batch??0;",
    "el('bar').max=current?.batches??((d.cache?.total??0)*3||1);el('bar').value=current?.batch??(d.cache?((d.cache.member-1)*d.cache.total+d.cache.completed):0);")
HTML=HTML.replace("['Verified-assay delta pairs',d.cohort?.verified_delta_pairs]",
    "['Encodable training / validation edits',d.graph_qc?JSON.stringify(d.graph_qc.counts):'Graph QC running'],['Verified-assay delta pairs',d.cohort?.verified_delta_pairs]")
HTML=HTML.replace("['Docking',d.docking?.state??'Queued']",
    "['Docking',d.docking?.state??'Queued'],['Native receptors qualifying',d.docking?d.docking.qualifying_receptors+' / '+d.docking.selected_receptors:'Pending'],['Excluded generator graphs',d.graph_qc?.excluded],['Manuscript artifacts',d.acceptance?.manuscript_ready?'Ready':'Review and experiments pending'],['Figures awaiting visual review',d.acceptance?.figures_pending_visual_review?.length],['Literature review gaps',d.acceptance?.literature_review_pending?.length]")
HTML=HTML.replace('<section><h2>Data and validation coverage</h2>',panel_html()+'<section><h2>Data and validation coverage</h2>')
HTML=HTML.replace('<title>BINDRA | Ensemble study</title>','<title>BINDRA | Ensemble study</title><link rel="icon" href="data:,">')
HTML=HTML.replace('Generator fits completed','Generator runs trained + sampled')
HTML=HTML.replace('Staged comparison and confirmation','Six conditions · three seeds each')
HTML=HTML.replace(panel_html(),
    (Path(__file__).resolve().parents[1]/'bindra/manuscript/study_dashboard.html').read_text(encoding='utf-8')+panel_html(),1)
HTML=HTML.replace("['Docking',d.docking?.state??'Queued']", "['Docking',d.docking_live?.phase??d.docking?.state??'Queued']")
HTML=HTML.replace("el('bar').max=current?.batches??((d.cache?.total??0)*3||1);el('bar').value=current?.batch??(d.cache?((d.cache.member-1)*d.cache.total+d.cache.completed):0);",
    "if(d.status.active_step==='docking'){el('bar').max=d.docking_live?.planned_searches||1;el('bar').value=d.docking_live?.generated_assessment_complete?el('bar').max:(d.docking_live?.qc_exports??0)}else if(d.status.active_step==='generator'){el('bar').max=current?.batches??d.generator_planned_fits??1;el('bar').value=current?.batch??d.generator.filter(x=>x.state==='complete').length}else{el('bar').max=stages.length;el('bar').value=stages.filter(s=>d.status.steps?.[s]?.state==='complete').length}")
HTML=HTML.replace("txt('time','Updated '", "if(typeof globalThis.bindraStudyRender==='function')globalThis.bindraStudyRender(d);txt('time','Updated '")
from bindra.manuscript.dashboard_theme import apply_theme
HTML=apply_theme(HTML,'ensemble')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='runs/manuscript/20261017/ensemble-case-studies');parser.add_argument('--port',type=int,default=8768);parser.add_argument('--once',action='store_true');args=parser.parse_args()
    if args.once:print(json.dumps(snapshot(args.root),indent=2));return
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/','/progress.json','/generator.json','/health'):
                self.send_error(404);return
            data=json.dumps(generator_snapshot(args.root),allow_nan=False).encode() if self.path=='/generator.json' else json.dumps(snapshot(args.root)).encode() if self.path=='/progress.json' else b'ok' if self.path=='/health' else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if self.path in ('/progress.json','/generator.json') else 'text/plain' if self.path=='/health' else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'BINDRA ensemble dashboard: http://127.0.0.1:{args.port}/',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
