# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Graficos dinamicos adicionales del informe (post-proceso del HTML, como tribunal_vistas).

  1. Explorador de metricas: cualquier dato medido, modelo a modelo.
  2. Mapa de calor prompts x modelos: donde falla cada modelo.
  3. Curvas ordenadas por prompt: robustez de cada modelo.
  4. Reparto real de bits por parametros (de los _mse.json de compare_mse).
  5. SQNR / MSE del peso capa a capa (mismo origen).

Todo sale de report_data (medidas del lote) y de capas_peso (peso real por capa). Nada es ilustrativo.
Uso suelto:  python informe_extras.py <carpeta_del_lote>   -> escribe index_extras.html
"""
import json
import re
import sys
from pathlib import Path

MARCA = "informe-extras"

# campo de report_data -> (etiqueta, unidad, "↑"/"↓", decimales)
METRICAS_MODELO = [
    ("avg_psnr_db", "PSNR", "dB", "↑", 2), ("avg_ssim", "SSIM", "", "↑", 4), ("avg_lpips", "LPIPS", "", "↓", 4),
    ("fid_score", "FID", "", "↓", 2), ("avg_latent_mse", "MSE del latente", "", "↓", 5),
    ("avg_latent_mae", "MAE del latente", "", "↓", 4), ("avg_latent_sqnr_db", "SQNR del latente", "dB", "↑", 2),
    ("avg_latent_cosine", "Coseno del latente", "", "↑", 4), ("avg_pixel_diff", "Diferencia de píxel", "", "↓", 2),
    ("avg_hist_corr", "Correlación de histograma", "", "↑", 4), ("avg_fft_loss", "Pérdida FFT", "", "↓", 3),
    ("peso_sqnr", "SQNR del peso (capas cuantizadas)", "dB", "↑", 2), ("peso_mse", "MSE del peso (capas cuantizadas)", "", "↓", 7),
    ("avg_vram_gb", "VRAM pico", "GB", "↓", 2), ("avg_vram_suelo", "VRAM estática", "GB", "↓", 2),
    ("avg_time_s", "Tiempo por imagen", "s", "↓", 2), ("size_gb", "Peso en disco", "GB", "↓", 2),
    ("bits_per_weight", "Bits por peso", "b", "↓", 2), ("avg_tflops", "TFLOPS medios", "", "↑", 3),
]
# clave por prompt -> (etiqueta, "↑"/"↓", decimales)
METRICAS_PROMPT = [
    ("psnr_db", "PSNR (dB)", "↑", 2), ("ssim", "SSIM", "↑", 3), ("lpips", "LPIPS", "↓", 3),
    ("latent_mse", "MSE del latente", "↓", 4), ("latent_sqnr", "SQNR del latente (dB)", "↑", 2),
    ("mean_pixel_diff", "Diferencia de píxel", "↓", 2), ("fft_loss", "Pérdida FFT", "↓", 2),
]

_CSS = """
/* informe-extras */
.ix-panel{margin-bottom:1.5rem}
.ix-panel h2{font-family:'Outfit','Segoe UI',system-ui,sans-serif;margin:0 0 .4rem;font-size:1.25rem}
.ix-sub{color:var(--text-muted);font-size:.85rem;margin:0 0 .8rem;line-height:1.55}
.ix-ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:.6rem}
.ix-ctl b{font:600 .7rem monospace;color:var(--text-muted);letter-spacing:.1em;margin-right:4px}
.ix-ctl button,.ix-ctl select{background:rgba(255,255,255,.05);color:var(--text-main);border:1px solid var(--border);border-radius:6px;padding:4px 11px;cursor:pointer;font:inherit;font-size:.83rem}
.ix-ctl select option{background:#111625}
.ix-ctl button.on{background:var(--text-main);color:var(--bg)}
.ix-wrap{position:relative;background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:12px}
.ix-wrap canvas{display:block;width:100%}
.ix-tip{position:absolute;pointer-events:none;display:none;background:#0e1622;border:1px solid var(--border-glow);border-radius:6px;padding:6px 9px;font:12px monospace;color:var(--text-main);z-index:5;max-width:360px;white-space:normal}
.ix-nota{color:var(--text-muted);font-size:.82rem;margin-top:.6rem;line-height:1.55}
.ix-dos{display:grid;grid-template-columns:1fr;gap:1.5rem}
.ix-ley{display:flex;flex-wrap:wrap;gap:10px;font-size:.8rem;color:var(--text-muted);margin-top:.5rem}
.ix-ley i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.rejilla-graficas{grid-template-columns:1fr!important}
.tv-prompt{-webkit-line-clamp:1!important;padding:.3rem .75rem!important;line-height:1.4}
.tv-prompt:not(.abierto)::before{content:'▸ ';color:var(--neon-blue)}
.tv-prompt.abierto::before{content:'▾ ';color:var(--neon-blue)}
"""

_JS = r"""
(function(){
  var M=__M__, PP=__PP__, CAP=__CAP__, MM=__MM__, MP=__MP__;
  var pm=document.getElementById('page-metrics'); if(!pm) return;
  var NOM=Object.keys(M), COMP=NOM.filter(function(n){return n!=='baseline';});
  var COL={xeiron:'#00f2fe',gguf:'#ff9f00',base:'#7c8aa5'};
  var BITCOL={'4 bits':'#38bdf8','5 bits':'#22d3ee','6 bits':'#34d399','7 bits':'#fbbf24','8 bits':'#fb7185','sin cuantizar':'#7c8aa5'};
  function fam(n){return n==='baseline'?'base':(n.indexOf('gguf')===0?'gguf':'xeiron');}
  function fx(v,d){return (v===null||v===undefined||isNaN(v))?'—':v.toFixed(d).replace('.',',');}
  function el(t,c,h){var e=document.createElement(t);if(c)e.className=c;if(h!==undefined)e.innerHTML=h;return e;}
  function panel(tit,sub){var p=el('div','glass-panel ix-panel');p.appendChild(el('h2','',tit));p.appendChild(el('p','ix-sub',sub));return p;}
  function anchoEt(a){var c=document.createElement('canvas').getContext('2d');c.font='12px sans-serif';return Math.ceil(a.reduce(function(m,s){return Math.max(m,c.measureText(s).width);},0))+20;}
  function lienzo(p){var w=el('div','ix-wrap'),cv=document.createElement('canvas'),tip=el('div','ix-tip');w.appendChild(cv);w.appendChild(tip);p.appendChild(w);return {wrap:w,cv:cv,tip:tip};}
  function prep(o,H){var d=Math.min(2,window.devicePixelRatio||1),W=Math.max(320,o.wrap.clientWidth);o.cv.width=W*d;o.cv.height=H*d;o.cv.style.height=H+'px';
    var c=o.cv.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,W,H);return {c:c,W:W,H:H};}
  function vivo(o,f){new ResizeObserver(function(){f();}).observe(o.wrap);
    new MutationObserver(function(){if(pm.classList.contains('active'))setTimeout(f,60);}).observe(pm,{attributes:true,attributeFilter:['class']});f();}
  function selector(ctl,etq,ops,cb){ctl.appendChild(el('b','',etq));var s=document.createElement('select');
    ops.forEach(function(o,i){var x=document.createElement('option');x.value=i;x.textContent=o;s.appendChild(x);});s.onchange=function(){cb(+s.value);};ctl.appendChild(s);return s;}
  function tipEn(o,ev,html){var r=o.wrap.getBoundingClientRect();o.tip.innerHTML=html;o.tip.style.display='block';
    var x=ev.clientX-r.left+12,y=ev.clientY-r.top+12;if(x+o.tip.offsetWidth>r.width-4)x=ev.clientX-r.left-o.tip.offsetWidth-12;o.tip.style.left=Math.max(4,x)+'px';o.tip.style.top=y+'px';}
  function ticks(lo,hi,n){var sp=hi-lo;if(sp<=0)return [lo];var raw=sp/n,p=Math.pow(10,Math.floor(Math.log(raw)/Math.LN10)),f=raw/p,s=(f<1.5?1:f<3?2:f<7?5:10)*p,out=[],t=Math.ceil(lo/s)*s;
    for(;t<=hi+1e-9;t+=s)out.push(+t.toFixed(10));return out;}
  function nd(t){var a=Math.abs(t);return a===0?0:(a>=100?0:a>=10?1:a>=1?2:a>=0.01?3:5);}
  var cont=el('div','ix-cont');

  /* ---------- 1. explorador de metricas ---------- */
  (function(){
    var p=panel('📈 Explorador de métricas','Elige cualquier dato medido y compara todos los modelos. La flecha indica si es mejor más alto (↑) o más bajo (↓); el mejor de los comprimidos va en verde. El original aparece como referencia cuando el dato tiene sentido para él.');
    var ctl=el('div','ix-ctl');p.appendChild(ctl);var o=lienzo(p),nota=el('div','ix-nota');p.appendChild(nota);cont.appendChild(p);
    var cur=0,rows=[];
    selector(ctl,'DATO',MM.map(function(m){return m[1]+(m[2]?' ('+m[2]+')':'')+' '+m[3];}),function(i){cur=i;dib();});
    function dib(){
      var m=MM[cur],k=m[0],asc=m[3]==='↓',vals=NOM.map(function(n){return {n:n,v:M[n].s[k]};}).filter(function(x){return x.v!==null&&x.v!==undefined;});
      var comp=vals.filter(function(x){return x.n!=='baseline';});comp.sort(function(a,b){return asc?a.v-b.v:b.v-a.v;});
      var base=vals.filter(function(x){return x.n==='baseline';}),lista=base.concat(comp),n=lista.length,T=14,B=30,rh=34,H=T+B+Math.max(1,n)*rh,q=prep(o,H),c=q.c,W=q.W,L=Math.min(W*.5,anchoEt(lista.map(function(x){return M[x.n].l;}))),R=90;
      rows=[];
      if(!n){c.fillStyle='#9ca3af';c.font='13px sans-serif';c.textAlign='center';c.fillText('Sin datos de '+m[1]+' en este lote.',W/2,H/2);nota.innerHTML='';return;}
      var mx=Math.max.apply(null,lista.map(function(x){return Math.abs(x.v);}))||1,best=comp.length?comp[0].n:null;
      ticks(0,mx,5).forEach(function(t){var x=L+(W-L-R)*t/mx;c.strokeStyle='rgba(255,255,255,.06)';c.beginPath();c.moveTo(x,T);c.lineTo(x,H-B);c.stroke();
        c.fillStyle='#9ca3af';c.font='11px monospace';c.textAlign='center';c.fillText(fx(t,nd(mx/5)),x,H-B+16);});
      lista.forEach(function(x,i){var y=T+i*rh,w=(W-L-R)*Math.abs(x.v)/mx;
        c.fillStyle=x.n===best?'#34d399':COL[fam(x.n)];c.globalAlpha=x.n==='baseline'?.5:.9;c.fillRect(L,y+7,Math.max(1,w),rh-14);c.globalAlpha=1;
        c.fillStyle='#f3f4f6';c.font='12px sans-serif';c.textAlign='right';c.fillText(M[x.n].l,L-10,y+rh/2+4);
        c.textAlign='left';c.font='12px monospace';c.fillText(fx(x.v,m[4])+(m[2]?' '+m[2]:''),L+w+8,y+rh/2+4);rows.push({y0:y,y1:y+rh,x:x});});
      nota.innerHTML=best?('Mejor de los comprimidos en <b>'+m[1]+'</b>: <b>'+M[best].l+'</b> ('+fx(comp[0].v,m[4])+(m[2]?' '+m[2]:'')+')'+(comp.length>1?'. Segundo: '+M[comp[1].n].l+' ('+fx(comp[1].v,m[4])+').':'.')):'';
    }
    o.cv.addEventListener('mousemove',function(ev){var r=o.cv.getBoundingClientRect(),y=ev.clientY-r.top,h=null;rows.forEach(function(w){if(y>=w.y0&&y<w.y1)h=w;});
      if(!h){o.tip.style.display='none';return;}var m=MM[cur];tipEn(o,ev,'<b>'+M[h.x.n].l+'</b><br>'+m[1]+': '+fx(h.x.v,m[4])+(m[2]?' '+m[2]:''));});
    o.cv.addEventListener('mouseleave',function(){o.tip.style.display='none';});
    setTimeout(function(){vivo(o,dib);},0);
  })();

  /* ---------- 2 y 3. por prompt: mapa de calor y curvas ordenadas ---------- */
  if(PP.length>1&&COMP.length){(function(){
    var fila=el('div','ix-dos');cont.appendChild(fila);
    var p1=panel('🌡️ Mapa de calor: prompts × modelos','Cada columna es un prompt y cada fila un modelo. Verde = se parece más al original; rojo = se aleja más. Una columna roja en todos los modelos es un prompt difícil; una fila con manchas rojas es un modelo irregular.');
    var c1=el('div','ix-ctl');p1.appendChild(c1);var o1=lienzo(p1),n1=el('div','ix-nota');p1.appendChild(n1);fila.appendChild(p1);
    var p2=panel('📉 Curvas ordenadas por prompt','Para cada modelo, sus prompts ordenados del peor al mejor. Una curva más alta (o más baja, según el dato) en todo el recorrido es un modelo mejor en todos los casos; si dos curvas se cruzan, cada uno gana en unos prompts.');
    var c2=el('div','ix-ctl');p2.appendChild(c2);var o2=lienzo(p2),ley=el('div','ix-ley');p2.appendChild(ley);fila.appendChild(p2);
    var cur=0,celdas=[],geo=null;
    function val(q,n,k){var m=q.m[n];return (m&&m[k]!==null&&m[k]!==undefined)?m[k]:null;}
    var ops=MP.map(function(m){return m[1]+' '+m[2];});
    var s1=selector(c1,'DATO',ops,function(i){cur=i;s2.value=i;dib();}),s2=selector(c2,'DATO',ops,function(i){cur=i;s1.value=i;dib();});
    function color(t){var r=t<.5?248:Math.round(248-(248-52)*(t-.5)*2),g=t<.5?Math.round(113+(191-113)*t*2):Math.round(191+(211-191)*(t-.5)*2),b=t<.5?Math.round(113-(113-36)*t*2):Math.round(36+(153-36)*(t-.5)*2);return 'rgb('+r+','+g+','+b+')';}
    function dib(){
      var m=MP[cur],k=m[0],asc=m[2]==='↓',todos=[];PP.forEach(function(q){COMP.forEach(function(n){var v=val(q,n,k);if(v!==null)todos.push(v);});});
      /* mapa de calor */
      var rh=30,T=10,B=26,H=T+B+COMP.length*rh,q1=prep(o1,H),c=q1.c,W=q1.W,L=Math.min(W*.4,anchoEt(COMP.map(function(n){return M[n].l;}))),R=10;celdas=[];
      if(todos.length<2){c.fillStyle='#9ca3af';c.font='13px sans-serif';c.textAlign='center';c.fillText('Sin datos de '+m[1]+' por prompt.',W/2,H/2);n1.innerHTML='';}
      else{
        var s=todos.slice().sort(function(a,b){return a-b;}),lo=s[Math.floor(s.length*.02)],hi=s[Math.ceil(s.length*.98)-1],cw=(W-L-R)/PP.length;
        COMP.forEach(function(n,i){var y=T+i*rh;c.fillStyle='#f3f4f6';c.font='12px sans-serif';c.textAlign='right';c.fillText(M[n].l,L-8,y+rh/2+4);
          PP.forEach(function(q,j){var v=val(q,n,k);if(v===null){c.fillStyle='rgba(255,255,255,.05)';}
            else{var t=hi>lo?Math.max(0,Math.min(1,(v-lo)/(hi-lo))):.5;c.fillStyle=color(asc?1-t:t);}
            c.fillRect(L+j*cw,y+2,Math.max(1,cw-(cw>4?1:0)),rh-4);celdas.push({x0:L+j*cw,x1:L+(j+1)*cw,y0:y,y1:y+rh,q:q,n:n,v:v});});});
        c.fillStyle='#9ca3af';c.font='11px monospace';c.textAlign='left';c.fillText('prompt 1',L,H-8);c.textAlign='right';c.fillText('prompt '+PP.length,W-R,H-8);
        var peor={};PP.forEach(function(q){var a=[];COMP.forEach(function(n){var v=val(q,n,k);if(v!==null)a.push(v);});if(a.length)peor[q.id]=a.reduce(function(x,y){return x+y;},0)/a.length;});
        var ids=Object.keys(peor).sort(function(a,b){return asc?peor[b]-peor[a]:peor[a]-peor[b];}).slice(0,5);
        n1.innerHTML='Escala de color entre el percentil 2 y el 98 ('+fx(lo,m[3])+' – '+fx(hi,m[3])+'). Prompts más difíciles para el conjunto de modelos: <b>'+ids.join(', ')+'</b>.';
      }
      /* curvas ordenadas */
      var H2=Math.max(440,H),q2=prep(o2,H2),d=q2.c,W2=q2.W,L2=56,R2=14,T2=14,B2=30;geo=null;ley.innerHTML='';
      if(todos.length<2){d.fillStyle='#9ca3af';d.font='13px sans-serif';d.textAlign='center';d.fillText('Sin datos de '+m[1]+' por prompt.',W2/2,H2/2);return;}
      var mn=Math.min.apply(null,todos),mxv=Math.max.apply(null,todos),pad=(mxv-mn)*.05||1;mn-=pad;mxv+=pad;
      var Y=function(v){return T2+(H2-T2-B2)*(1-(v-mn)/(mxv-mn));};
      ticks(mn,mxv,5).forEach(function(t){d.strokeStyle='rgba(255,255,255,.06)';d.beginPath();d.moveTo(L2,Y(t));d.lineTo(W2-R2,Y(t));d.stroke();
        d.fillStyle='#9ca3af';d.font='11px monospace';d.textAlign='right';d.fillText(fx(t,nd(mxv-mn)),L2-6,Y(t)+4);});
      d.textAlign='center';d.fillText(asc?'peor → mejor (prompts ordenados de mayor a menor)':'peor → mejor (prompts ordenados de menor a mayor)',(L2+W2-R2)/2,H2-8);
      var paleta=['#00f2fe','#38bdf8','#818cf8','#c084fc','#ff9f00','#fbbf24','#fb7185','#f87171','#a3e635','#34d399'],ik=0,ig=0;
      COMP.forEach(function(n){var a=[];PP.forEach(function(q){var v=val(q,n,k);if(v!==null)a.push(v);});if(a.length<2)return;a.sort(function(x,y){return asc?y-x:x-y;});
        var col=fam(n)==='gguf'?paleta[4+(ig++)%4]:paleta[(ik++)%4];d.strokeStyle=col;d.lineWidth=2;d.setLineDash(fam(n)==='gguf'?[6,4]:[]);d.beginPath();
        a.forEach(function(v,i){var x=L2+(W2-L2-R2)*i/(a.length-1);if(i)d.lineTo(x,Y(v));else d.moveTo(x,Y(v));});d.stroke();d.setLineDash([]);
        var med=a[Math.floor(a.length/2)];ley.appendChild(el('span','','<i style="background:'+col+'"></i>'+M[n].l+' · mediana '+fx(med,m[3])+' · peor '+fx(a[0],m[3])));});
    }
    o1.cv.addEventListener('mousemove',function(ev){var r=o1.cv.getBoundingClientRect(),x=ev.clientX-r.left,y=ev.clientY-r.top,h=null;
      for(var i=0;i<celdas.length;i++){var w=celdas[i];if(x>=w.x0&&x<w.x1&&y>=w.y0&&y<w.y1){h=w;break;}}
      if(!h){o1.tip.style.display='none';return;}var m=MP[cur];tipEn(o1,ev,'<b>'+M[h.n].l+'</b> · prompt '+h.q.id+'<br>'+m[1]+': '+fx(h.v,m[3])+'<br><span style="opacity:.75">'+h.q.t+'</span>');});
    o1.cv.addEventListener('mouseleave',function(){o1.tip.style.display='none';});
    setTimeout(function(){vivo(o1,dib);},0);
  })();}

  /* ---------- 4 y 5. peso real por capa ---------- */
  var CN=Object.keys(CAP);
  if(CN.length){(function(){
    var fila=el('div','ix-dos');cont.appendChild(fila);
    var p1=panel('🧬 Reparto real de bits','Qué fracción de los parámetros de cada modelo se guarda con cada número de bits. Son los formatos reales de cada capa, leídos al comparar el fichero con el peso original. «Sin cuantizar» son capas que se dejan intactas (normas, sesgos y capas pequeñas o sensibles).');
    var o1=lienzo(p1),ley=el('div','ix-ley');p1.appendChild(ley);fila.appendChild(p1);
    var etqs=[];CN.forEach(function(n){Object.keys(CAP[n].rep).forEach(function(k){if(etqs.indexOf(k)<0)etqs.push(k);});});etqs.sort();
    function colB(k){return BITCOL[k]||'#a78bfa';}
    etqs.forEach(function(k){ley.appendChild(el('span','','<i style="background:'+colB(k)+'"></i>'+k));});
    var segs=[];
    function d1(){var rh=38,T=10,B=26,H=T+B+CN.length*rh,q=prep(o1,H),c=q.c,W=q.W,L=Math.min(W*.4,anchoEt(CN.map(function(n){return M[n]?M[n].l:n;}))),R=14;segs=[];
      CN.forEach(function(n,i){var y=T+i*rh,x=L;c.fillStyle='#f3f4f6';c.font='12px sans-serif';c.textAlign='right';c.fillText(M[n]?M[n].l:n,L-8,y+rh/2+4);
        etqs.forEach(function(k){var f=CAP[n].rep[k]||0;if(!f)return;var w=(W-L-R)*f;c.fillStyle=colB(k);c.fillRect(x,y+6,Math.max(1,w-1),rh-12);
          if(w>46){c.fillStyle='#0b0f19';c.font='bold 11px monospace';c.textAlign='center';c.fillText(fx(f*100,1)+' %',x+w/2,y+rh/2+4);}
          segs.push({x0:x,x1:x+w,y0:y,y1:y+rh,n:n,k:k,f:f});x+=w;});});
      c.fillStyle='#9ca3af';c.font='11px monospace';c.textAlign='left';c.fillText('0 %',L,H-8);c.textAlign='right';c.fillText('100 % de los parámetros',W-R,H-8);}
    o1.cv.addEventListener('mousemove',function(ev){var r=o1.cv.getBoundingClientRect(),x=ev.clientX-r.left,y=ev.clientY-r.top,h=null;segs.forEach(function(s){if(x>=s.x0&&x<s.x1&&y>=s.y0&&y<s.y1)h=s;});
      if(!h){o1.tip.style.display='none';return;}tipEn(o1,ev,'<b>'+(M[h.n]?M[h.n].l:h.n)+'</b><br>'+h.k+': '+fx(h.f*100,2)+' % de los parámetros');});
    o1.cv.addEventListener('mouseleave',function(){o1.tip.style.display='none';});

    var p2=panel('🔬 Error del peso, capa a capa','Cada punto es una capa cuantizada del modelo elegido, en el orden del fichero. El color es su número de bits. Arriba = la capa se parece más a la original. Permite ver qué zonas del modelo sufren más y cómo responde el reparto de bits.');
    var c2=el('div','ix-ctl');p2.appendChild(c2);var o2=lienzo(p2),n2=el('div','ix-nota');p2.appendChild(n2);fila.appendChild(p2);
    var cm=0,modo=0,pts=[];
    selector(c2,'MODELO',CN.map(function(n){return M[n]?M[n].l:n;}),function(i){cm=i;d2();});
    selector(c2,'DATO',['SQNR del peso (dB) ↑','MSE del peso (escala log) ↓'],function(i){modo=i;d2();});
    function d2(){var n=CN[cm],Ls=CAP[n].L,H=420,q=prep(o2,H),c=q.c,W=q.W,L=60,R=14,T=14,B=30;pts=[];
      var vs=Ls.map(function(l){return modo===0?l[2]:(l[3]>0?Math.log(l[3])/Math.LN10:null);}).filter(function(v){return v!==null;});
      if(vs.length<2){c.fillStyle='#9ca3af';c.font='13px sans-serif';c.textAlign='center';c.fillText('Sin capas cuantizadas con dato.',W/2,H/2);n2.innerHTML='';return;}
      var mn=Math.min.apply(null,vs),mx=Math.max.apply(null,vs),pad=(mx-mn)*.06||1;mn-=pad;mx+=pad;var N=CAP[n].nt;
      var X=function(i){return L+(W-L-R)*i/Math.max(1,N-1);},Y=function(v){return T+(H-T-B)*(1-(v-mn)/(mx-mn));};
      ticks(mn,mx,5).forEach(function(t){c.strokeStyle='rgba(255,255,255,.06)';c.beginPath();c.moveTo(L,Y(t));c.lineTo(W-R,Y(t));c.stroke();
        c.fillStyle='#9ca3af';c.font='11px monospace';c.textAlign='right';c.fillText(modo===0?fx(t,0):'1e'+fx(t,0),L-6,Y(t)+4);});
      c.textAlign='center';c.fillStyle='#9ca3af';c.fillText('capas en el orden del fichero ('+Ls.length+' cuantizadas de '+N+')',(L+W-R)/2,H-8);
      Ls.forEach(function(l){var v=modo===0?l[2]:(l[3]>0?Math.log(l[3])/Math.LN10:null);if(v===null)return;var x=X(l[0]),y=Y(v);
        c.fillStyle=colB(l[1]+' bits');c.globalAlpha=.85;c.beginPath();c.arc(x,y,3.2,0,6.2832);c.fill();c.globalAlpha=1;pts.push({x:x,y:y,l:l});});
      var s=CAP[n];n2.innerHTML='<b>'+(M[n]?M[n].l:n)+'</b>: SQNR medio de las capas cuantizadas <b>'+fx(s.sq,2)+' dB</b>, MSE medio '+(s.mse!==null?s.mse.toExponential(2).replace('.',','):'—')+'. Las capas sin cuantizar no entran en la media.';}
    o2.cv.addEventListener('mousemove',function(ev){var r=o2.cv.getBoundingClientRect(),x=ev.clientX-r.left,y=ev.clientY-r.top,h=null,bd=81;
      pts.forEach(function(p){var d=(p.x-x)*(p.x-x)+(p.y-y)*(p.y-y);if(d<bd){bd=d;h=p;}});
      if(!h){o2.tip.style.display='none';return;}tipEn(o2,ev,'<b>'+h.l[4]+'</b><br>'+h.l[1]+' bits · SQNR '+fx(h.l[2],2)+' dB · MSE '+(h.l[3]!==null?h.l[3].toExponential(2).replace('.',','):'—'));});
    o2.cv.addEventListener('mouseleave',function(){o2.tip.style.display='none';});
    setTimeout(function(){vivo(o1,d1);vivo(o2,d2);},0);
  })();}

  /* colocar: antes del glosario si existe, si no al final de la pagina de metricas */
  var g=pm.querySelector('.tv-glos');while(g&&g.parentNode!==pm)g=g.parentNode;
  if(g)pm.insertBefore(cont,g);else pm.appendChild(cont);
})();
"""


def _num(v):
    try:
        v = float(v)
    except Exception:
        return None
    return None if v != v else v


def _datos(report_data, project_root, etq):
    import capas_peso
    modelos, cap = {}, {}
    for n, m in report_data.get("models", {}).items():
        if m.get("no_ejecutado"):
            continue
        s = {k: _num(m.get(k)) for k, *_ in METRICAS_MODELO}
        es_base = n == "baseline"
        # valores de relleno -> sin dato
        if es_base:
            for k in ("avg_psnr_db", "avg_ssim", "avg_lpips", "fid_score", "avg_latent_mse", "avg_latent_mae", "avg_latent_sqnr_db",
                      "avg_latent_cosine", "avg_pixel_diff", "avg_hist_corr", "avg_fft_loss", "bits_per_weight"):
                s[k] = None
        else:
            if s["avg_psnr_db"] is not None and s["avg_psnr_db"] >= 99.9:
                s["avg_psnr_db"] = None
            if s["fid_score"] is not None and (s["fid_score"] <= 0 or s["fid_score"] >= 999):
                s["fid_score"] = None
        for k in ("avg_vram_gb", "avg_vram_suelo", "avg_time_s", "size_gb", "avg_tflops", "bits_per_weight"):
            if s.get(k) is not None and s[k] <= 0:
                s[k] = None
        s["peso_sqnr"] = s["peso_mse"] = None
        if not es_base:
            r = capas_peso.leer(project_root, n)
            if r and r["n_cuant"]:
                s["peso_sqnr"], s["peso_mse"] = r["sqnr_cuant_db"], r["mse_cuant"]
                cap[n] = {"rep": r["reparto"], "sq": r["sqnr_cuant_db"], "mse": r["mse_cuant"], "nt": r["n_total"],
                          "L": [[c["i"], c["b"] or 0, round(c["sqnr"], 3), c["mse"], c["n"]] for c in r["capas"] if c["sqnr"] is not None]}
        modelos[n] = {"l": etq(n), "s": s}
    pp = []
    for p in report_data.get("prompts", []):
        ms = {}
        for n, x in (p.get("metrics") or {}).items():
            if n == "baseline" or n not in modelos:
                continue
            d = {k: _num(x.get(k)) for k, *_ in METRICAS_PROMPT}
            if d["psnr_db"] is not None and d["psnr_db"] >= 99.9:
                d = {k: None for k in d}
            ms[n] = d
        t = " ".join(str(p.get("prompt", "")).split())
        pp.append({"id": p.get("id"), "t": t[:140] + ("…" if len(t) > 140 else ""), "m": ms})
    return modelos, pp, cap


def aplicar(html, report_data, project_root, etq=None):
    """Devuelve el HTML con los graficos dinamicos adicionales. Idempotente."""
    if MARCA in html:
        return html
    etq = etq or (lambda n: n)
    modelos, pp, cap = _datos(report_data, project_root, etq)
    if not modelos:
        return html

    def j(x):
        return json.dumps(x, separators=(",", ":"), ensure_ascii=False, default=float).replace("</", "<\\/")
    js = (_JS.replace("__M__", j(modelos)).replace("__PP__", j(pp)).replace("__CAP__", j(cap))
             .replace("__MM__", j([list(m) for m in METRICAS_MODELO])).replace("__MP__", j([list(m) for m in METRICAS_PROMPT])))
    i = html.find("</style>")
    k = html.rfind("</body>")
    if i < 0 or k < 0:
        raise ValueError("HTML del informe sin </style> o </body>")
    html = html[:i] + _CSS + html[i:]
    k = html.rfind("</body>")
    return html[:k] + "<script>\n" + js + "\n</script>\n" + html[k:]


if __name__ == "__main__":
    d = Path(sys.argv[1])
    raiz = Path(__file__).resolve().parents[5]
    datos = json.loads((d / "report_data.json").read_text(encoding="utf-8"))
    out = d / "index_extras.html"
    out.write_text(aplicar((d / "index.html").read_text(encoding="utf-8"), datos, raiz), encoding="utf-8")
    print(out)
