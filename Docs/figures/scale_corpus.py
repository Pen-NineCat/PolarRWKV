"""Emit an offline, self-contained scale and corpus viewer using verified archive rows."""
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/"Results/archives/rwkv7-l8-l12-scale-corpus-s012-v1.zip"
DOC = ROOT/"Docs/Results/L8_L12_规模语料交互.html"
with ZipFile(ARCHIVE) as z:
    rows = json.loads(z.read("analysis/paired.json"))["rows"]
fields = "arm layers corpus seed e1 books e1_nll books_nll absolute storage saving_seed gap drawn_gap".split()
values = [{k:r[k] for k in fields} for r in rows]
DOC.write_text("""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PolarRWKV · 规模与语料</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:#172e35;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1150px;padding:4% 3%;margin:auto}
h1{margin:.1em 0;font-size:clamp(25px,4vw,40px);letter-spacing:-1px}h2{font-size:21px;margin:1.4em 0 .4em}
small,footer{color:#52656b}small{letter-spacing:2px;font-weight:600}header,.controls,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:15px}header{justify-content:space-between}select{background:white;border:1px solid #abbdbd;color:#172e35;border-radius:7px;font:inherit;padding:6px 11px}
#charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(282px,1fr));gap:14px;margin-top:14px}
article,.paper{background:#fff;border-radius:13px;border:1px solid #dbe3df;overflow:auto}article{padding:15px 17px}article b{font-size:16px}svg{display:block;width:100%}
line{stroke-width:3}text{font:13px system-ui;fill:currentColor;font-variant-numeric:tabular-nums}.note{padding-top:8px;border-top:1px solid #e5e9e4}
table{width:100%;font-size:14px;white-space:nowrap;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:9px 15px;border-bottom:1px solid #e5e9e4}th:first-child,td:first-child{text-align:left}
th{background:#e9f0ee}footer{margin:20px 0}.dot{display:inline-block;height:10px;width:10px;border-radius:10px;margin-right:5px}
</style><main>
<small>POLARRWKV　/　36 个模型　/　固定 4096 万字节目标</small>
<header><h1>扩充语料后，扩模收益如何变化？</h1>
<div class="controls"><select id="metric" aria-label="指标"><option value="e1">E1 Top-1 (%)</option><option value="books">六书 Top-1 (%)</option><option value="e1_nll">E1 NLL</option><option value="books_nll">六书 NLL</option><option value="gap">固定原窗差距</option><option value="drawn_gap">实际已见窗差距</option></select>
<select id="seed" aria-label="训练种子"><option value="all">三种子均值</option><option value="0">种子 0</option><option value="1">种子 1</option><option value="2">种子 2</option></select></div></header>
<p id="caption"></p><div class="legend"><span><i class="dot" style="background:#107867"></i>L8 · 463 万参数</span>
<span><i class="dot" style="background:#814bbc"></i>L12 · 3270 万参数</span><span>三图共用纵轴，左侧为原语料，右侧为扩充语料。</span></div>
<section id="charts" aria-live="polite"></section>
<h2>质量与资源开销</h2><div class="paper"><table><thead><tr><th>语料 / 方案</th><th>规模</th><th id="metricName"></th><th>百万次移位加 / 字节</th><th>相对 T4 节省</th><th>权重 MiB</th></tr></thead><tbody id="list"></tbody></table></div>
<footer>六部作品按书等权。差距为全验证 NLL 减相应训练窗 NLL。节省按同规模同语料的 T4 成本计算，均值使用成本之比。移位加只计分级载荷相关操作，权重按 FP32 参数净存储估算。三对种子的差中差用于探索。</footer></main>
<script>
const rows=__DATA__, $=id=>document.getElementById(id), arms=['T4','K4_budget','K4_budget_OV_T4'];
function draw(){
 const k=$('metric').value, s=$('seed').value, acc=['e1','books'].includes(k), n=acc?3:5;
 const selected=rows.filter(r=>s==='all'||r.seed===Number(s)), vals=selected.map(r=>r[k]);
 const lower=Math.min(...vals),upper=Math.max(...vals),Y=x=>195-155*(x-lower)/(upper-lower);
 const avg=(l,c,a,f)=>{let set=selected.filter(r=>r.layers===l&&r.corpus===c&&r.arm===a);return set.reduce((t,r)=>t+r[f],0)/set.length};
 const signed=x=>(x>=0?'+':'')+x.toFixed(n);
 $('caption').textContent='差中差 = L12 换语料的变化 − L8 换语料的变化。'+(acc?'正值表示 L12 的准确率提高更多，单位为百分点。':k.endsWith('nll')?'负值表示 L12 的 NLL 降低更多。':'负值表示 L12 的差距收窄更多。请结合未见书分数判断泛化。');
 $('charts').innerHTML=arms.map(a=>{
   let gains=[],svg='';
   for(let l of [8,12]){
     let x=avg(l,'original',a,k),y=avg(l,'expanded',a,k),color=l===8?'#107867':'#814bbc';
     gains.push(y-x);
     svg+='<g style="color:'+color+'"><line stroke="currentColor" x1="77" y1="'+Y(x)+'" x2="223" y2="'+Y(y)+'"/>';
     for(let [pos,v] of [[77,x],[223,y]]) svg+='<circle cx="'+pos+'" cy="'+Y(v)+'" r="5" fill="currentColor"/><text text-anchor="'+(pos===77?'end':'start')+'" x="'+(pos===77?66:234)+'" y="'+(Y(v)+4)+'">'+v.toFixed(n)+'</text>';
     svg+='</g>';
   }
   return '<article><b>'+a+'</b><svg viewBox="0 0 300 235">'+svg+'<text x="77" text-anchor="middle" y="226">11 部</text><text x="223" text-anchor="middle" y="226">52 部</text></svg><div class="note">L8 '+signed(gains[0])+'　L12 '+signed(gains[1])+'<br><b>差中差 '+signed(gains[1]-gains[0])+'</b></div></article>';
 }).join('');
 $('metricName').textContent=$('metric').selectedOptions[0].textContent;
 let html='';
 for(let c of ['original','expanded'])for(let l of [8,12])for(let a of arms){
   let cost=avg(l,c,a,'absolute');
   let v=[(c==='original'?'原':'扩充')+' / '+a,'L'+l,avg(l,c,a,k).toFixed(n),(cost/1e6).toFixed(4),(100*(1-cost/avg(l,c,'T4','absolute'))).toFixed(3)+'%',(avg(l,c,a,'storage')/2**20).toFixed(2)];
   html+='<tr><td>'+v.join('</td><td>')+'</td></tr>';
 }
 $('list').innerHTML=html;
}
$('metric').onchange=$('seed').onchange=draw;draw();
</script></html>""".replace("__DATA__",json.dumps(values,separators=(",",":"))),encoding="utf8",newline="\n")
