const query=document.querySelector('#query'), output=document.querySelector('#output'), button=document.querySelector('#submit'), error=document.querySelector('#error');
query.addEventListener('input',()=>document.querySelector('#count').textContent=query.value.length+' / 1200');
document.querySelectorAll('.sample').forEach(b=>b.addEventListener('click',()=>{query.value=b.textContent;query.dispatchEvent(new Event('input'));query.focus()}));
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e};
const pct=n=>(n*100).toFixed(1)+'%';
function render(data){
 output.replaceChildren();
 data.results.forEach(r=>{
  const block=el('div',undefined,'prediction'); block.append(el('p',r.model,'eyebrow'),el('strong',r.prediction),el('p','Skor model: '+pct(r.confidence),'muted'));
  if(r.known_tokens/r.token_count<.5)block.append(el('p','Banyak kata di luar kosakata model. Prediksi mungkin kurang dapat diandalkan.','warning'));
  r.scores.forEach(s=>{const l=el('div',undefined,'bar-label');l.append(el('span',s.label),el('span',pct(s.score)));const track=el('div',undefined,'track'),fill=el('div',undefined,'fill');fill.style.width=pct(s.score);track.append(fill);block.append(l,track)});
  block.append(el('h3','Pengaruh kata'),el('p','Perubahan skor kategori teratas ketika satu kata dihapus (bukan SHAP).','muted'));
  const chips=el('div',undefined,'influence'); r.influence.forEach(w=>chips.append(el('span',w.word+' '+(w.delta>=0?'+':'')+(w.delta*100).toFixed(1)+' pp','chip'+(w.delta<0?' negative':''))));block.append(chips);output.append(block);
 })
}
button.addEventListener('click',async()=>{error.textContent='';button.disabled=true;button.textContent='Memproses…';try{const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:query.value,model:document.querySelector('#model').value})});const data=await res.json();if(!res.ok)throw Error(data.error);render(data)}catch(e){error.textContent=e.message||'Gagal melakukan prediksi.'}finally{button.disabled=false;button.textContent='Klasifikasikan pertanyaan →'}});
