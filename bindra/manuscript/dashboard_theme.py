"""Shared, local-only appearance controls for the two read-only dashboards."""
from html import escape

BOOTSTRAP=r'''<script id="bindra-theme-bootstrap">
(()=>{const key='bindra-dashboard-theme';let preference='system';try{preference=localStorage.getItem(key)||'system'}catch{}if(!['system','light','dark'].includes(preference))preference='system';const media=window.matchMedia?.('(prefers-color-scheme: dark)');function apply(){document.documentElement.dataset.theme=preference==='system'?(media?.matches?'dark':'light'):preference;document.documentElement.dataset.themePreference=preference}window.bindraTheme={set(value){preference=['system','light','dark'].includes(value)?value:'system';try{localStorage.setItem(key,preference)}catch{}apply()},get:()=>preference};media?.addEventListener?.('change',()=>{if(preference==='system')apply()});apply()})();
</script>'''

STYLE=r'''<style id="bindra-dashboard-theme">
:root{color-scheme:light;--page:#eef2f6;--surface:#fff;--soft:#f1f6fa;--text:#172b3a;--muted:#536874;--line:#d6e0e8;--accent:#0072b2;--plot-train:#0072b2;--plot-validation:#d55e00;--grid:#e0e6ec;--notice:#fff7e7;--notice-text:#644810;--success:#e2f3ed;--success-text:#006b4a;--running:#e0f0fb;--running-text:#005d91;--failure:#ffeded;--failure-text:#9d2525}
html[data-theme=dark]{color-scheme:dark;--page:#0b1220;--surface:#131f31;--soft:#1b2b41;--text:#e4ecf7;--muted:#adbed4;--line:#33475f;--accent:#75c5ff;--plot-train:#56b4e9;--plot-validation:#f0a25b;--grid:#33475f;--notice:#352c1b;--notice-text:#f1d7a6;--success:#163c33;--success-text:#88dfc5;--running:#173650;--running-text:#a0d9ff;--failure:#482329;--failure-text:#ffc0c5}
body{background:var(--page);color:var(--text)}a,.gm a{color:var(--accent)}.card,section{background:var(--surface);border-color:var(--line)}.card strong,.gm-stat strong{color:var(--accent)}.muted,footer,.card span,th,dt,.empty,.gm-help,.gm-stat span,.gm-label{color:var(--muted)}td,th{border-color:var(--line)}.stage,.chip,.gm-stat{background:var(--soft)}.stage.complete,.chip.complete,.chip.evaluated{background:var(--success);color:var(--success-text)}.stage.running,.chip.running,.gm-phase{background:var(--running);color:var(--running-text)}.stage.failed,.chip.failed{background:var(--failure);color:var(--failure-text)}.notice,.gm .gm-quality-note{background:var(--notice);color:var(--notice-text)}select,.gm select{background:var(--surface);color:var(--text);border-color:var(--line)}button{background:var(--soft);color:var(--text);border:1px solid var(--line)}input,progress{accent-color:var(--accent)}summary{cursor:pointer}.gm-chart text{fill:var(--muted)}.gm-chart line{stroke:var(--grid)}.gm-chart polyline[stroke="#0072b2"]{stroke:var(--plot-train)}.gm-chart polyline[stroke="#d55e00"]{stroke:var(--plot-validation)}.gm-chart circle[fill="#0072b2"]{fill:var(--plot-train)}.gm-chart circle[fill="#d55e00"]{fill:var(--plot-validation)}.gm-legend i[style*="#0072b2"]{background:var(--plot-train)!important}.gm-legend i[style*="#d55e00"]{background:var(--plot-validation)!important}
.dashboard-toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:22px}.dashboard-nav{display:flex;gap:7px;align-items:center;flex-wrap:wrap}.dashboard-nav a{font-size:13px;text-decoration:none;padding:7px 10px;border-radius:6px}.dashboard-nav a[aria-current=page]{background:var(--soft);color:var(--text);font-weight:650}.dashboard-appearance{display:flex;gap:9px;align-items:center;color:var(--muted);font-size:13px}.dashboard-appearance select{border:1px solid var(--line);border-radius:6px;padding:6px 9px;font:inherit}.dashboard-toolbar :focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px}.gm-specs{padding:10px 12px;border:1px solid var(--line);border-radius:6px;font-size:13px;color:var(--muted)}.gm-progress-label{display:flex;justify-content:space-between;gap:12px;margin:14px 0 5px;font-size:13px;color:var(--muted)}@media(max-width:450px){.dashboard-toolbar{gap:8px}.dashboard-nav a{padding:6px 8px}.dashboard-appearance select{padding:6px}.gm-progress-label{flex-wrap:wrap;gap:3px}}
</style>'''

CONTROLS=r'''<div class="dashboard-appearance"><label for="dashboard-theme">Theme</label><select id="dashboard-theme" aria-label="Color theme"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select></div>'''
WIRE=r'''<script id="bindra-theme-controls">(()=>{const select=document.getElementById('dashboard-theme');select.value=window.bindraTheme.get();select.addEventListener('change',()=>window.bindraTheme.set(select.value))})();</script>'''


def apply_theme(html,active):
    if 'id="bindra-theme-bootstrap"' in html:return html
    links=[]
    for key,title,port in [('ensemble','Ensemble + generator',8768),('followup','Follow-up DTA',8769)]:
        current=' aria-current="page"' if active==key else ''
        links.append(f'<a href="http://127.0.0.1:{port}/"{current}>{escape(title)}</a>')
    toolbar='<div class="dashboard-toolbar"><nav class="dashboard-nav" aria-label="Study dashboards">'+''.join(links)+'</nav>'+CONTROLS+'</div>'
    html=html.replace('<style>',BOOTSTRAP+'<style>',1)
    html=html.replace('<main>','<main>'+toolbar+WIRE,1)
    return html.replace('</main>',STYLE+'</main>',1)
