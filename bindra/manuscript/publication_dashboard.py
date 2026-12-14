"""Read-only live dashboard for final-model replacement studies, port 8770."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit,unquote

from .final_study import ROOT,SOURCE,STAGES


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default


def snapshot(root=ROOT):
    root=Path(root);state=read(root/'status.json',{})
    try:
        import psutil
        alive=bool(state.get('pid') and psutil.pid_exists(state['pid']))
    except ImportError:alive=None
    attention=root/'attention';prepared=read(attention/'structures/prepared.json',{})
    cases=[{'case':row['folder'],'target':row['target'],'resolution_A':row['resolution'],
            'state':'complete' if (attention/'structures'/row['folder']/'complete.json').exists() else 'pending'}
           for row in prepared.get('complexes',[])]
    from .generator_dashboard import snapshot as generator_snapshot
    generator=generator_snapshot(attention) if (attention/'generator/schedule.json').exists() else {}
    benchmarks=[]
    path=SOURCE/'results.csv'
    if path.exists():
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                if row['arm'] not in ('C-matched','F'):continue
                benchmarks.append({'model':'BINDRA' if row['arm']=='C-matched' else 'BINDRA-iBAM',
                    'protocol':row['protocol'],'n_test':int(row['n_test']),'mse':float(row['mse']),'CI':float(row['concordance_index'])})
    stages=[{'name':name,**state.get('steps',{}).get(name,{'state':'queued'})} for name in STAGES]
    if alive is False and state.get('state')=='running':
        displayed_state='worker_stopped'
    else:displayed_state=state.get('state','preparing')
    figures=[str(p.relative_to(root)).replace('\\','/') for p in (attention/'figures').glob('*.pdf')]
    mapping=attention/'structures/6YOJ_P4N'
    figures += [str(p.relative_to(root)).replace('\\','/') for p in mapping.glob('*.pdf')]
    planning=read(root/'qa/eta-planning-basis.json',{})
    review=read(root/'review_progress.json',{})
    docking={}
    docking_path=root/'tables/docking_counts.csv'
    if docking_path.exists():
        with docking_path.open(newline='') as handle:
            docking={key:int(value) for key,value in next(csv.DictReader(handle),{}).items()}
    eta=(f"Provisional planning range: {planning['remaining_hours_low']}–{planning['remaining_hours_high']} hours remaining at the recorded estimate time; "
         'based on prior compact runs, pending new conditioning/first-fit profiling. Excludes pauses and new failures.'
         if planning else 'Profiling the new conditioning, training and sampling; no total ETA published yet')
    if review.get('state')=='research_package_complete':
        eta='Experiments and research-package review complete. No GPU job remains. Journal-specific submission preparation is separate.'
    elif state.get('state') in ('computations_complete_review_pending','research_package_complete'):
        eta='All experiments complete. Remaining work is final narrative, table and reproducibility review; no training time remains.'
    return {'checked_at':datetime.now(timezone.utc).isoformat(),'state':displayed_state,'worker_alive':alive,
        'active_stage':state.get('active_step'),'error':state.get('error'),'stages':stages,
        'models':read(root/'study.json',{}).get('roles',{}),'benchmarks':benchmarks,'cases':cases,
        'case_count_complete':sum(x['state']=='complete' for x in cases),'case_count_planned':len(cases) or 30,
        'cache':read(attention/'generator/condition_cache/progress.json',{}),
        'features':read(root/'features/progress.json',{}),'generator':generator,
        'acceleration':read(root/'acceleration_policy.json',{}),
        'conditioning_profile':read(attention/'generator/condition_cache/batch_profile.json',{}),
        'ligand_profile':read(root/'features/ligand_batch_profile.json',{}),
        'fishing':{role:read(root/role/'fishing/summary.json',{}).get('n_queries',0) for role in ('primary','attention')},
        'acceptance':read(root/'acceptance.json',{}).get('manuscript_ready',False),'figures':figures,
        'review':review,'docking':docking,
        'eta':eta,'eta_planning_basis':planning,
        'scope':'New final-model cases and 18 independently trained generators. Superseded studies are archived and excluded from active case results.'}


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BINDRA | Publication studies</title><style>
:root{color-scheme:light;--bg:#f2f5f8;--card:#fff;--ink:#172f40;--muted:#596d7c;--line:#d4dfe7;--accent:#0072b2;--notice:#fff3d6}
:root[data-theme=dark]{color-scheme:dark;--bg:#101922;--card:#192633;--ink:#e6edf3;--muted:#afc0ce;--line:#35495b;--accent:#56b4e9;--notice:#3c321d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px system-ui,sans-serif}main{max-width:1360px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 8px}h2{font-size:19px;margin:0 0 14px}p{line-height:1.5}.muted{color:var(--muted)}a{color:var(--accent)}button{float:right;padding:8px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}.card,section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}section{margin:16px 0}.card strong{display:block;font-size:29px;color:var(--accent);margin:7px 0}.card span{font-size:13px;color:var(--muted)}.notice{padding:13px;background:var(--notice);border-left:4px solid #e69f00;line-height:1.5}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;border-bottom:1px solid var(--line);padding:10px}th{color:var(--muted)}.chips{display:flex;gap:8px;flex-wrap:wrap}.chip{border:1px solid var(--line);border-radius:6px;padding:7px 10px;font-size:12px}.complete{border-color:#009e73}.running,.caching,.training,.sampling{border-color:#56b4e9}.failed,.worker_stopped{border-color:#d55e00}progress{width:100%;height:14px;accent-color:var(--accent)}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.metrics p{margin:5px 0}footer{color:var(--muted);font-size:12px;padding:16px 0}@media(max-width:760px){main{padding:15px}.grid{grid-template-columns:repeat(2,1fr)}.metrics{grid-template-columns:1fr}h1{font-size:24px}}
</style><main><button id="theme">Toggle dark mode</button><h1>BINDRA / final-model publication studies</h1>
<div class="muted">Binding INference Design Retrieval and Attention</div>
<p id="scope" class="notice"></p><p><a href="/api/status">Live JSON</a> · <a href="http://127.0.0.1:8769/">Frozen benchmark audit</a></p>
<div class="grid"><div class="card"><span>Final-model structural cases</span><strong id="cases">0 / 30</strong><span>Frozen panel; new maps and controls</span></div><div class="card"><span>Generator training</span><strong id="training">0 / 18</strong><span>Six conditions × three seeds</span></div><div class="card"><span>Generated draws exported</span><strong id="draws">0</strong><span>100 per query, arm and seed</span></div><div class="card"><span>Active stage</span><strong id="stage">Preparing</strong><span id="worker"></span></div></div>
<section><h2>Live execution</h2><div id="stages" class="chips"></div><p id="eta"></p><p id="error" class="notice" hidden></p><div class="metrics"><div><strong>Frozen encoder features</strong><p id="features"></p></div><div><strong>Member-specific conditioning cache</strong><p id="cache"></p></div><div><strong>Active generator</strong><p id="active"></p></div></div><progress id="progress" max="1" value="0"></progress></section>
<section><h2>Primary outcome: verified Davis prediction performance</h2><p class="muted">Fixed three-model ensembles; test outcomes do not change the validation-selected model. Case-study reruns do not alter these predictions.</p><div class="scroll"><table><thead><tr><th>Model</th><th>Protocol</th><th>Test pairs</th><th>MSE (pKd²) ↓</th><th>CI ↑</th></tr></thead><tbody id="benchmarks"></tbody></table></div></section>
<section><h2>Independent generator conditions and seeds</h2><p class="muted">Validation denoising loss selects generator checkpoints; it is not DTA MSE or chemical utility.</p><div class="scroll"><table><thead><tr><th>Condition</th><th>Seed</th><th>Phase</th><th>Epoch</th><th>Best validation loss</th><th>Queries sampled</th><th>Draws</th></tr></thead><tbody id="runs"></tbody></table></div></section>
<section><h2>Structural panel</h2><div class="scroll"><table><thead><tr><th>Complex</th><th>Target group</th><th>Resolution (Å)</th><th>Replacement study</th></tr></thead><tbody id="panel"></tbody></table></div></section>
<section><h2>New figures and review</h2><p id="review"></p><ul id="figures"></ul></section><footer id="updated"></footer></main>
<script>
const el=id=>document.getElementById(id),text=(id,v)=>el(id).textContent=v,fmt=(v,n=5)=>v==null?'—':Number(v).toFixed(n);
const saved=localStorage.getItem('bindra-publication-theme');document.documentElement.dataset.theme=saved||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light');el('theme').onclick=()=>{const t=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=t;localStorage.setItem('bindra-publication-theme',t)};
function row(id,values){const tr=document.createElement('tr');for(const value of values){const td=document.createElement('td');td.textContent=value??'—';tr.append(td)}el(id).append(tr)}
async function update(){try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);const d=await response.json(),g=d.generator??{},counts=g.counts??{};text('scope',d.scope);text('cases',d.case_count_complete+' / '+d.case_count_planned);text('training',(counts.training_complete??0)+' / 18');text('draws',(counts.samples_exported??0).toLocaleString());text('stage',d.active_stage??d.state);text('worker',d.worker_alive?'Worker active':d.state);text('eta',d.eta);el('error').hidden=!d.error;text('error',d.error??'');el('stages').replaceChildren();for(const s of d.stages){const chip=document.createElement('span');chip.className='chip '+s.state;chip.textContent=s.name+' / '+s.state;el('stages').append(chip)}const f=d.features??{},c=d.cache??{},a=g.active; text('features',f.phase?f.phase+': '+(f.completed??0)+' / '+(f.total??0):'Preparing/reusing checksum-bound upstream encodings');text('cache',c.total?'Member '+c.member+'/3: '+c.completed.toLocaleString()+' / '+c.total.toLocaleString()+' contexts':'Pending new final-model cache');text('active',a&&a.phase!=='queued'?a.arm+' / '+a.seed+' / '+a.phase+' / epoch '+(a.epochs_saved??0)+' / patience '+(a.epochs_since_best??0)+'/'+(a.patience_limit??3):'Queued');el('progress').value=c.total?((c.member-1)*c.total+c.completed)/(3*c.total):0;for(const id of ['benchmarks','runs','panel','figures'])el(id).replaceChildren();for(const b of d.benchmarks)row('benchmarks',[b.model,b.protocol.replaceAll('_',' '),b.n_test.toLocaleString(),fmt(b.mse),fmt(b.CI)]);for(const r of g.runs??[])row('runs',[r.arm,r.seed,r.phase,r.epochs_saved??0,fmt(r.best_validation_loss),r.sampled_queries??0,r.samples_exported??0]);for(const c of d.cases)row('panel',[c.case,c.target,fmt(c.resolution_A,2),c.state]);for(const path of d.figures){const li=document.createElement('li'),link=document.createElement('a');link.textContent=path;link.href='/artifact/'+path;li.append(link);el('figures').append(li)}text('review',d.acceptance?'Reviewed manuscript package ready':'New figures and model-specific evidence require final review; old case results are excluded from this dashboard.');text('updated','Checked '+new Date(d.checked_at).toLocaleString()+' · live files · refresh every 5 seconds')}catch(error){text('updated','Refresh unavailable: '+error.message)}}update();setInterval(update,5000);
</script></html>'''

# Keep performance decisions visible, including rejected accelerations. An
# enabled config flag alone is never presented as a successful numerical gate.
HTML=HTML.replace('<section><h2>Primary outcome:', '''<section><h2>Speed and numerical safeguards</h2>
<div class="metrics"><div><strong>Frozen ligand encoding</strong><p id="encoder-speed">Awaiting profile</p></div>
<div><strong>Conditioning batches</strong><p id="conditioning-speed">Awaiting profile</p></div>
<div><strong>Generator acceleration</strong><p id="compiler-speed">Awaiting training gate</p></div></div>
<p class="muted">Shared encoder/graph caches · memory-mapped chemistry vectors · bf16 · fused AdamW · length buckets · trimmed graphs · bounded memory cache · optimizer/EMA/RNG resumption. All 18 fits and sampling budgets retained.</p></section>
<section><h2>Primary outcome:''')
HTML=HTML.replace('async function update(){', '''function renderSpeed(d){
 const e=d.ligand_profile??{},c=d.conditioning_profile??{},a=d.generator?.active?.acceleration??{};
 text('encoder-speed',e.selected_batch_size?('Batch '+e.selected_batch_size+(e.selected_batch_size===1?' / conservative single-graph path':' / numeric and throughput gate passed')+(d.features?.molecules_per_second?' / '+Number(d.features.molecules_per_second).toFixed(1)+' molecules/s':'')):'Preparing cached encoder inputs');
 text('conditioning-speed',c.selected_batch_size?('Batch '+c.selected_batch_size+(c.measured_speedup?' / profile '+Number(c.measured_speedup).toFixed(2)+'× scalar throughput':'')+(Object.values(c.numerical_checks??{}).some(x=>!x)?' / numerical gate failed; scalar fallback':'')+(c.reason?' / '+c.reason:'')):'Pending new-model throughput and numerical profile');
 text('compiler-speed',a.requested?(a.passed?'Generator prediction/gradient gate passed; '+a.backend:'Generator acceleration numerical gate failed'):'Inductor/Triton configured; per-fit prediction/gradient check pending');
}
async function update(){''')
HTML=HTML.replace("text('scope',d.scope);", "renderSpeed(d);text('scope',d.scope);")
HTML=HTML.replace('<title>BINDRA | Publication studies</title>', '<title>BINDRA | Publication studies</title><link rel="icon" href="data:,">')
HTML=HTML.replace('.card strong{display:block;', '.card strong{display:block;overflow-wrap:anywhere;')
HTML=HTML.replace('</style>', '#figures a{overflow-wrap:anywhere}@media(max-width:760px){.card strong{font-size:24px}.card{padding:16px}}</style>')
HTML=HTML.replace('<section><h2>New figures and review</h2>',
    '<section><h2>Docking assessment</h2><p id="docking"></p><p class="muted">Preparation attrition is retained. Pose QC is conditional on preparation; repeated search poses are not independent compounds. One eligible generated query/receptor; docking does not establish binding.</p></section><section><h2>New figures and review</h2>')
HTML=HTML.replace("text('stage',d.active_stage??d.state);", "text('stage',d.active_stage??(d.review?.state==='research_package_complete'?'Complete':d.state==='computations_complete_review_pending'?'Final review':d.state));")
HTML=HTML.replace("text('worker',d.worker_alive?'Worker active':d.state);", "text('worker',d.worker_alive?'Worker active':counts.training_complete===18?'No GPU worker needed':d.state);")
HTML=HTML.replace("text('review',d.acceptance?'Reviewed manuscript package ready':'New figures and model-specific evidence require final review; old case results are excluded from this dashboard.');", "text('review',(d.review?.figures_reviewed??0)+' / '+(d.review?.figures_expected??0)+' figures reviewed; '+(d.review?.tables_consolidated??0)+' source-linked tables. Research review: '+(d.review?.state??'pending').replaceAll('_',' ')+'. Journal submission readiness is separate.'); const dk=d.docking??{};text('docking',dk.selected_compounds==null?'Awaiting docking exports':dk.selected_compounds+' selected compound instances; '+dk.preparation_failures+' preparation failures; '+dk.prepared_compounds+' prepared; '+dk.PoseBusters_passes+'/'+dk.searches+' poses pass QC.');")
HTML=HTML.replace(":'Queued');el('progress')", ":counts.training_complete===18?'All fits and sampling complete':'Queued');el('progress')")
HTML=HTML.replace("'Inductor/Triton configured; per-fit prediction/gradient check pending'", "(d.generator?.counts?.training_complete===18?'All 18 fits complete; numerical gates recorded per fit':'Inductor/Triton configured; per-fit prediction/gradient check pending')")


def handler(root=ROOT):
    root=Path(root).resolve()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route=unquote(urlsplit(self.path).path)
            if route=='/api/status':payload=json.dumps(snapshot(root),allow_nan=False).encode();kind='application/json; charset=utf-8'
            elif route=='/':payload=HTML.encode();kind='text/html; charset=utf-8'
            elif route.startswith('/artifact/'):
                path=(root/route.removeprefix('/artifact/')).resolve()
                if not path.is_relative_to(root) or path.suffix.lower() not in ('.pdf','.svg','.png','.tiff','.csv','.sdf') or not path.is_file():
                    self.send_error(404);return
                payload=path.read_bytes();kind='application/pdf' if path.suffix=='.pdf' else 'application/octet-stream'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    return Handler


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(ROOT));p.add_argument('--port',type=int,default=8770);args=p.parse_args()
    ThreadingHTTPServer(('127.0.0.1',args.port),handler(args.root)).serve_forever()

