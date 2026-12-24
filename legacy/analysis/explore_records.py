import json
def html(B,data,read):
    def pack(rows):
        fields=list(dict.fromkeys(k for r in rows for k in r))
        return [fields,[[r.get(k) for k in fields]for r in rows]]
    all_data={n:pack(r)for n,r in data.items()}
    for n,p in [('departures','analysis/exits.csv'),('donors','evidence/attribution.csv'),('veto','evidence/direct_veto.csv'),('snapshots','evidence/snapshot_grid.csv')]:
        all_data[n]=pack(read(p))
    v=json.dumps(all_data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (B/'index.html').write_text(PAGE.replace('DATA_TOKEN',v),encoding='utf8',newline='\n')
PAGE=r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DwellServe | Explore recorded results</title>
<style>
*{box-sizing:border-box}body{font:15px/1.45 "Segoe UI",Arial,sans-serif;margin:0 auto;background:#f7f9fb;color:#122941;max-width:1650px;padding:3.4vw}header{border-top:4px solid #0476a6;padding-top:18px}p{max-width:1060px;color:#354c61}h1{font-size:32px;letter-spacing:-.8px;line-height:1.1;margin:.55em 0}b{color:#006594}nav{display:flex;gap:12px;align-items:end;flex-wrap:wrap;margin:24px 0 18px}label{display:grid;gap:5px;font-weight:600;font-size:13px}select,button,input{max-width:100%;font:inherit;font-size:14px;line-height:1.4;height:39px;padding:8px 12px;border-radius:6px;border:1px solid #adbfce;background:white;color:#142942}button{cursor:pointer}button:hover{background:#e8f2fe}button:disabled{color:#adb3b7;cursor:auto}input{width:285px}#save{background:#00698f;color:white}#box{max-height:60vh;overflow:auto;background:white;border:1px solid #cad7df;border-radius:8px}table{font-size:13.2px;font-variant-numeric:tabular-nums;border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%}td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #e1e7ed}th{background:#e5eef4;position:sticky;top:0;z-index:2;font-weight:650;cursor:pointer}tr:nth-child(even){background:#f5f8fb}td:first-child,th:first-child{position:sticky;left:0;background:#eaf3f8;color:#075679;font-weight:600}th:first-child{z-index:3}tr:hover td{background:#fff1df}footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:14px}#count{margin-right:auto}.pos{color:#0069a2}.neg{color:#ae460f}a{color:#00698f}small{font-size:13px;color:#416071}details{margin-top:22px}summary{font-weight:600;cursor:pointer}
</style>
<header><b>DWELLSERVE &nbsp; / &nbsp; DATA COMPANION</b><h1>Explore the experiment records</h1>
<p>Filter by seed, case, date, site or policy. Each term must occur in the same row. Select a column heading to sort. Everything runs locally. <a href="DwellServe-Seed-Atlas.pdf">Open the printable tables and figures</a>.</p></header>
<nav><label>Record set<select id="view"></select></label><label>Filter<input type="search" id="query" placeholder="e.g. 791070037 or caltech retire"></label><button id="reset">Reset</button><button id="save">Download filtered CSV</button></nav>
<p id="hint"></p><div id="box"><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<footer><b id="count"></b><button id="prev">Previous</button><small id="number"></small><button id="next">Next</button></footer>
<details><summary>How to interpret the columns</summary><p>T is the average timely fraction per departure with losses. D and A count distinct sessions with affected and all-cause late calls. Blank rates have no denominator. Positive differences are blue, negative differences are orange. Differences subtract Keep from Retire. A higher T and lower D or A are favorable. The displayed values are rounded. CSV exports preserve the available precision.</p><p>Development and grid exports overlap. Several stress rows also occur in the mask comparison. Never pool across sources. The reported aggregate T sums the per-exit fractions and divides by all loss-bearing exits. Device repeats and logical workers are separate from the site-day sampling units.</p></details>
<script>
const all=DATA_TOKEN;
const names={runs:"All policy records",frozen_pairs:"Frozen pairs",departures:"Ordered departures",donors:"Donor interventions",veto:"Exchange vetoes",snapshots:"Capacity checks",slot:"A40 single slot",duo:"A40 simultaneous",a40_history:"A40 boundary",l20_transfer:"L20 transfer",a40_cells:"Device medians",signs:"Paired sign counts"};
const g=s=>document.getElementById(s);
for(let n of Object.keys(names))g("view").add(new Option(names[n],n));
let data=[],keys=[],matches=[],pg=0,sortcol=-1,dir=1;const page=60;
function load(){let n=g("view").value;[keys,data]=all[n];sortcol=-1;dir=1;
g("hint").textContent=({runs:"Search 962 seeds. Family and source identify overlapping configuration exports. Setting is the grid code or eligibility percent.",frozen_pairs:"350 paired seeds. The two zero-departure days retain their session counts.",departures:"The exit index starts at zero within each job and policy. Zero-loss departures are retained.",donors:"A gain means the reference path was timely and the intervention was late.",snapshots:"Recorded and preloaded scenarios. These are simulated feasibility counts.",duo:"Elapsed time is in seconds. Each pair uses two session-specific inputs.",slot:"Setup, notification and elapsed columns use milliseconds.",l20_transfer:"One input epoch per case, six recovery paths. Times are in milliseconds."})[n]||"Use the field names to trace each record to the included CSV files.";
filter()}
function filter(){let terms=g("query").value.toLowerCase().split(/\s+/).filter(Boolean);matches=terms.length?data.filter(r=>{let s=r.join(" ").toLowerCase();return terms.every(t=>s.includes(t))}):data.slice();pg=0;order()}
function order(){if(sortcol>=0)matches.sort((a,b)=>{a=a[sortcol];b=b[sortcol];if(a==null||b==null)return Number(a==null)-Number(b==null);return dir*(isFinite(a)&&isFinite(b)?Number(a)-Number(b):String(a).localeCompare(String(b)))});render()}
function render(){g("head").textContent="";g("body").textContent="";let header=g("head").insertRow();keys.forEach((s,i)=>{let th=document.createElement("th");th.textContent=s+(i===sortcol?(dir===1?" ↑":" ↓"):"");th.onclick=()=>{dir=i===sortcol?-dir:1;sortcol=i;pg=0;order()};header.appendChild(th)});
for(let row of matches.slice(pg*page,(pg+1)*page)){let tr=g("body").insertRow();row.forEach((x,i)=>{let td=tr.insertCell();td.textContent=x==null||x===""?"—":(!isNaN(x)&&String(x).includes(".")?Number(x).toFixed(4):x);if(keys[i].startsWith("delta_"))td.className=x>0?"pos":x<0?"neg":""})}
let c=matches.length;g("count").textContent=c.toLocaleString("en-US")+" / "+data.length.toLocaleString("en-US")+" rows";g("prev").disabled=pg===0;g("next").disabled=(pg+1)*page>=c;g("number").textContent=c?"Page "+(pg+1)+" of "+Math.ceil(c/page):"No matches";g("save").disabled=!c;g("box").scrollTop=0}
g("view").onchange=()=>{g("query").value="";load()};g("query").oninput=filter;g("prev").onclick=()=>{pg--;render()};g("next").onclick=()=>{pg++;render()};g("reset").onclick=()=>{g("query").value="";load()};
g("save").onclick=()=>{let text=[keys,...matches].map(row=>row.map(v=>'"'+String(v??"").replace(/"/g,'""')+'"').join(",")).join("\r\n");let a=document.createElement("a");a.download=g("view").value+".csv";a.href=URL.createObjectURL(new Blob([text],{type:"text/csv;charset=utf-8"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)};load();
</script></html>"""

