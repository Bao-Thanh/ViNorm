"""Self-contained HTML. User text is always inserted using textContent."""
import json


def render(info, rows):
    data = json.dumps([info, rows], ensure_ascii=False).replace("<", r"\u003c")
    return PAGE.replace("__PAYLOAD__", data)


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ViNorm · Đánh giá PhoBERT</title>
<style>
body{max-width:1200px;margin:auto;padding:30px 4%;background:#f3f6fb;color:#132a45;font:15px/1.55 system-ui}
h1,h2{letter-spacing:-.04em;margin-bottom:8px}small{font-weight:700;color:#086962;letter-spacing:.12em}
section,article{background:white;border:1px solid #d9e1ed;border-radius:14px;padding:18px;margin:12px 0;overflow:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px;border-bottom:1px solid #eee}th{color:#476075;font-size:13px}
input,select,button{border-radius:8px;padding:10px;border:1px solid #c0cede;background:white;font:inherit;margin:3px}
button:enabled{cursor:pointer;color:#005e51}p{overflow-wrap:anywhere;white-space:pre-wrap}
.bad{color:#b63222}.ok{color:#007465}#note{color:#983709}#count{padding:0 10px}
</style><small>VINORM / PHASE 02</small><h1>Phát hiện bình luận độc hại</h1>
<div id="meta"></div><p id="note"></p><section><table id="scores"></table>
<p>Đơn vị % · Δ so với E0 tính bằng điểm phần trăm · P, R và F1 cho lớp độc hại</p>
<details><summary>Ma trận nhầm lẫn và thời gian</summary><table id="counts"></table>
Thời gian gồm nạp bộ chuẩn hóa, chuẩn hóa, tách từ và dự đoán. PhoBERT được nạp chung trước khi đo.</details></section>
<h2>Đối chiếu từng bình luận</h2>
<input id="q" placeholder="Tìm văn bản hoặc ID" aria-label="Tìm kiếm">
<select id="method" aria-label="Phương pháp"></select><select id="mode" aria-label="Lọc">
<option>Tất cả</option><option>Sai → Đúng</option><option>Đúng → Sai</option><option>Cảnh báo nhầm</option>
<option>Bỏ sót</option><option>Văn bản thay đổi</option></select>
<div id="items"></div><button id="prev">← Trước</button><span id="count"></span><button id="next">Sau →</button>
<script>
const [info,rows]=__PAYLOAD__, el=id=>document.getElementById(id),
methods=Object.keys(info.scores), fmt=x=>x==null?'—':(100*x).toFixed(2),
label=x=>x?'Độc hại':'Sạch';
el('meta').textContent=[info.split.toUpperCase(),info.complete?'Đủ 4 phương pháp':'Chạy một phần',
rows.length+' câu','Epoch '+info.model.best.epoch,'Ngưỡng '+info.model.threshold,info.device].join('  ·  ');
el('note').textContent=[...Object.entries(info.errors).map(([m,e])=>m+' lỗi — '+e),
...Object.entries(info.overlap).filter(([k,n])=>n).map(([k,n])=>n+' nội dung trùng với '+k)].join('\\n');
function add(parent,tag,text,cls=''){
 const n=document.createElement(tag);n.textContent=text;n.className=cls;parent.append(n);return n
}
function line(id,values,tag='td'){
 const row=el(id).insertRow();return values.map(v=>add(row,tag,v))
}
line('scores',['Mã','Macro-F1','Δ','Accuracy','P','R','F1','FPR','FNR','Sửa đúng','Làm sai'],'th');
line('counts',['Mã','TN','FP','FN','TP','Đổi văn bản','Giây'],'th');
for(const [m,s] of Object.entries(info.scores)){
 const cells=line('scores',[m,fmt(s.macro_f1),s.delta_pp.toFixed(2),...[s.accuracy,s.precision,s.recall,s.f1,s.fpr,s.fnr].map(fmt),s.fixed,s.broken]);
 cells[1].style.background='linear-gradient(to right,#a8e7d7 '+fmt(s.macro_f1)+'%,transparent 0)';
 line('counts',[m,s.tn,s.fp,s.fn,s.tp,s.changed,s.seconds.toFixed(2)]);
 add(el('method'),'option',m)
}
let page=0;
function show(){
 const m=el('method').value, q=el('q').value.toLowerCase(),f=el('mode').selectedIndex;
 const hits=rows.filter(({id,label:y,outputs:o})=>{
 const a=o.E0.prediction,b=o[m].prediction;
 return [true,a!==y&&b===y,a===y&&b!==y,b===1&&!y,b===0&&y,o.E0.text!==o[m].text][f]
 && [id,o.E0.text,o[m].text].some(t=>t.toLowerCase().includes(q))});
 el('items').replaceChildren();
 for(const r of hits.slice(page*15,page*15+15)){
 const card=add(el('items'),'article','');add(card,'b',r.id+' · Nhãn thật — '+label(r.label));
 for(const k of new Set(['E0',m])){
 const v=r.outputs[k];add(card,'p',[k,label(v.prediction),'P(độc hại) '+fmt(v.probability)+'%',v.text].join('  ·  '),v.prediction===r.label?'ok':'bad')
 }}
 el('count').textContent=hits.length+' câu · Trang '+(page+1)+' / '+Math.max(1,Math.ceil(hits.length/15));
 el('prev').disabled=!page;el('next').disabled=(page+1)*15>=hits.length
}
el('method').selectedIndex=methods.length>1?1:0;
for(const id of ['method','mode','q'])el(id).oninput=()=>{page=0;show()};
el('prev').onclick=()=>{page--;show()};el('next').onclick=()=>{page++;show()};show()
</script></html>"""
