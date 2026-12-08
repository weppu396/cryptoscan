"""TradingView-style single-pointer axis scaling for Streamlit Plotly charts.

The chart body keeps Plotly pan; transparent hit zones over axis labels capture
single-pointer drags and scale only the selected axis. No zoom buttons.
"""
import json
import uuid
import streamlit.components.v1 as components


def plotly_chart(fig, use_container_width=True, key=None, config=None, **kwargs):
    import plotly.utils
    spec = json.dumps(fig.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder)
    height = int(fig.layout.height or 640) + 10
    config = dict(config or {})
    config.setdefault("responsive", True)
    config.setdefault("displaylogo", False)
    config.setdefault("scrollZoom", True)
    config["displayModeBar"] = True
    # Selection tools have no trading function in this read-only chart.
    removed = set(config.get("modeBarButtonsToRemove", []))
    removed.update(("lasso2d", "select2d"))
    config["modeBarButtonsToRemove"] = sorted(removed)
    config["modeBarButtons"] = [[button for button in group if button not in ("lasso2d", "select2d")] for group in config.get("modeBarButtons", [])] if config.get("modeBarButtons") else config.get("modeBarButtons")
    fig.update_layout(dragmode="pan")
    spec = json.dumps(fig.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder)
    live_symbol = str(kwargs.get("live_symbol") or "").upper().replace("/", "").split(":")[0]
    parts = str(fig.layout.uirevision or "").split("|")
    ray_key = "cryptoscan:rays:" + str(key or fig.layout.uirevision or "chart")
    view_key = "cryptoscan:view:v2:" + str(key or fig.layout.uirevision or "chart")
    html = """<!doctype html><html><head><meta charset="utf-8">
    <style>html,body{margin:0;width:100%;height:100%;background:#0f1116;overflow:hidden}
    #root{width:100%;height:100vh;position:relative}
    :fullscreen #root{width:100vw;height:100vh}
    #root:fullscreen{width:100vw;height:100vh;background:#0f1116}
    #plot{width:100%;height:100%}
    .axis-hit{position:absolute;z-index:12;background:transparent;touch-action:none;cursor:ns-resize}
    #time-hit{cursor:ew-resize}
    /* Hide Plotly selection buttons even if its modebar ignores config. */
    .modebar-btn[data-title*="Lasso"],.modebar-btn[data-title*="lasso"],
    .modebar-btn[data-title*="Box Select"],.modebar-btn[data-title*="Box select"],
    .modebar-btn[data-title*="Select Data"]{display:none!important}
    #cross-h,#cross-v{position:absolute;z-index:9;pointer-events:none;display:none}
    #cross-h{height:0;border-top:1px dashed rgba(220,230,245,.65)}
    #cross-v{width:0;border-left:1px dashed rgba(220,230,245,.45)}
    #cross-price{position:absolute;z-index:13;pointer-events:none;display:none;background:#29384b;color:#fff;font:12px sans-serif;padding:4px 5px;border-radius:3px;white-space:nowrap;transform:translateY(-50%)}
    .modebar{z-index:30!important;opacity:1!important;visibility:visible!important;right:5px!important;top:3px!important}
    #ray-tools{position:absolute;top:2px;left:8px;z-index:20;display:flex;gap:4px}
    #ray-tools button{background:#252b38;color:#e4d5ff;border:1px solid #69528d;border-radius:4px;padding:4px 8px;cursor:pointer}
    #quote-status{position:absolute;bottom:4px;left:8px;z-index:14;pointer-events:none;color:#f59e0b;font:11px sans-serif}
    #quote-line{position:absolute;z-index:9;pointer-events:none;display:none;border-top:1px dashed #22b8cf}
    #quote-label{position:absolute;z-index:14;pointer-events:none;display:none;color:#22b8cf;background:#10242a;font:12px sans-serif;padding:2px}
    #ray-layer{position:absolute;inset:0;width:100%;height:100%;z-index:10;pointer-events:none}
    /* Plotly controls must remain clickable even when the drawing SVG is active. */
    .modebar-container{z-index:31!important;pointer-events:auto!important}
    .modebar-btn{pointer-events:auto!important}
    </style></head><body><div id="root"><div id="plot"></div><div id="quote-line"></div><div id="quote-label"></div><div id="quote-status"></div><svg id="ray-layer"></svg><div id="ray-tools"><button id="chart-fullscreen" title="Expand chart to full screen">⛶ Full Screen</button><button id="ray-add">↦ Ray</button><button id="zone-add">▭ Zone</button><button id="ray-edit">Adjust</button><button id="ray-delete">Delete selected</button></div>
    <div id="price-hit" class="axis-hit" aria-label="Drag to scale price"></div>
    <div id="time-hit" class="axis-hit" aria-label="Drag to scale time"></div><div id="cross-h"></div><div id="cross-v"></div><div id="cross-price"></div></div>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <script>
    const data=__DATA__, cfg=__CONFIG__, viewKey=__VIEW_KEY__, liveSymbol=__LIVE_SYMBOL__;
    const plot=document.getElementById('plot'), price=document.getElementById('price-hit'),
          time=document.getElementById('time-hit');
    const root=document.getElementById('root');
    const crossH=document.getElementById('cross-h'),crossV=document.getElementById('cross-v'),crossPrice=document.getElementById('cross-price');
    if(!window.Plotly){root.innerHTML='<p style="color:#ffb4b4">Chart library could not load. Check internet connection.</p>';}
    else {
      const quoteLine=document.getElementById('quote-line'),quoteLabel=document.getElementById('quote-label'),quoteStatus=document.getElementById('quote-status');
      const fullscreenButton=document.getElementById('chart-fullscreen');
      function resizeChart(){
        Plotly.Plots.resize(plot).then(()=>{zones();drawRays();paintQuote();});
      }
      fullscreenButton.addEventListener('click',async()=>{
        try{
          if(document.fullscreenElement)await document.exitFullscreen();
          else await root.requestFullscreen({navigationUI:'hide'});
        }catch(err){
          quoteStatus.textContent='Fullscreen blocked by browser iframe permissions · try F11';
          quoteStatus.style.color='#f59e0b';
        }
      });
      document.addEventListener('fullscreenchange',()=>{
        fullscreenButton.textContent=document.fullscreenElement?'⛶ Exit Full Screen':'⛶ Full Screen';
        requestAnimationFrame(()=>setTimeout(resizeChart,100));
      });

      let latestQuote=null,quoteBusy=false;
      function paintQuote(){
        const f=plot._fullLayout;if(!f||!latestQuote)return;
        const x=f.xaxis,y=f.yaxis,py=y.l2p(latestQuote.price);
        if(!Number.isFinite(py)){quoteLine.style.display='none';quoteLabel.style.display='none';return;}
        if(py<0||py>y._length){quoteLine.style.display='none';quoteLabel.textContent='LIVE '+latestQuote.price.toPrecision(8)+' (off scale)';quoteLabel.style.cssText='display:block;left:'+(x._offset+x._length+2)+'px;top:'+(y._offset+Math.max(0,Math.min(y._length,py))-9)+'px';return;}
        quoteLine.style.cssText='display:block;left:'+x._offset+'px;top:'+(y._offset+py)+'px;width:'+x._length+'px';
        quoteLabel.textContent='LIVE '+latestQuote.price.toPrecision(8);
        quoteLabel.style.cssText='display:block;left:'+(x._offset+x._length+2)+'px;top:'+(y._offset+py-9)+'px';
      }
      async function pollQuote(){
        if(quoteBusy||!liveSymbol||document.hidden)return;
        if(latestQuote&&Date.now()-latestQuote.ts<7000)return;
        quoteBusy=true;
        try{
          const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),3000);
          try{
            let value=NaN,source='';
            const endpoints=[
              ['Binance spot','https://data-api.binance.vision/api/v3/ticker/price?symbol='+encodeURIComponent(liveSymbol)],
              ['Binance futures','https://fapi.binance.com/fapi/v1/ticker/price?symbol='+encodeURIComponent(liveSymbol)],
              ['Bybit linear','https://api.bybit.com/v5/market/tickers?category=linear&symbol='+encodeURIComponent(liveSymbol)],
              ['Bybit spot','https://api.bybit.com/v5/market/tickers?category=spot&symbol='+encodeURIComponent(liveSymbol)]
            ];
            for(const [name,url] of endpoints){
              try{
                const response=await fetch(url,{signal:controller.signal,cache:'no-store'});
                if(!response.ok)continue;
                const result=await response.json();
                const candidate=Number(name.startsWith('Bybit')?result.result?.list?.[0]?.lastPrice:result.price);
                if(Number.isFinite(candidate)&&candidate>0){value=candidate;source=name;break;}
              }catch(err){}
            }
            if(!Number.isFinite(value)||value<=0)throw Error('No live market source');
            latestQuote={price:value,ts:Date.now()};paintQuote();
            quoteStatus.textContent=source+' quote · '+new Date().toLocaleTimeString()+' · 5s';
            quoteStatus.style.color='#22b8cf';
          }finally{clearTimeout(timeout);}
        }catch(e){
          quoteStatus.textContent='STALE · Live price API blocked/unavailable; chart snapshot only';
          quoteStatus.style.color='#f59e0b';
          if(!latestQuote){quoteLine.style.display='none';quoteLabel.style.display='none';}
        }finally{quoteBusy=false;}
      }
      // Stream live trades when permitted by the browser/network; REST polling
      // remains the fallback. No Streamlit rerun or chart remount is involved.
      if(liveSymbol){
        quoteStatus.textContent='Connecting live price · '+liveSymbol;
        let stream=null;
        try{
          stream=new WebSocket('wss://stream.binance.com:9443/ws/'+liveSymbol.toLowerCase()+'@trade');
          stream.onmessage=event=>{
            try{
              const trade=JSON.parse(event.data),value=Number(trade.p);
              if(Number.isFinite(value)&&value>0){
                latestQuote={price:value,ts:Date.now()};paintQuote();
                quoteStatus.textContent='LIVE · Binance trades · '+new Date().toLocaleTimeString();
                quoteStatus.style.color='#22b8cf';
              }
            }catch(e){}
          };
          stream.onerror=()=>{quoteStatus.textContent='Live trade stream unavailable · checking REST';};
        }catch(e){}
        pollQuote();setInterval(pollQuote,5000);
        setInterval(()=>{if(latestQuote&&Date.now()-latestQuote.ts>12000){quoteStatus.textContent='STALE · no fresh trades received';quoteStatus.style.color='#f59e0b';}},3000);
      }
      // Restore user-controlled axis ranges when Streamlit replaces the iframe.
      try {
        const saved=JSON.parse(sessionStorage.getItem(viewKey)||'null');
        if(saved) for(const [axis,range] of [['xaxis',saved.x],['yaxis',saved.y]]){
          if(Array.isArray(range)&&range.length===2)
            data.layout[axis]=Object.assign({},data.layout[axis]||{},
              {range:range,autorange:false});
        }
      }catch(e){}
      function saveView(){
        const f=plot._fullLayout;
        if(!f||!f.xaxis||!f.yaxis)return;
        const v={x:f.xaxis.range.slice(),y:f.yaxis.range.slice()};
        try{sessionStorage.setItem(viewKey,JSON.stringify(v));}catch(e){}
      }
      const numeric=v=>v instanceof Date?v.getTime():typeof v==='number'?v:Date.parse(v);
      const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
      function zones(){
        const full=plot._fullLayout;if(!full)return;
        const x=full.xaxis,y=full.yaxis;
        const plotLeft=x._offset,plotTop=y._offset,plotW=x._length,plotH=y._length;
        // Price axis is immediately to the right of the candle domain, not the VP gutter.
        const right=clamp(plotLeft+plotW,0,root.clientWidth-2);
        price.style.left=right+'px';price.style.top=plotTop+'px';
        price.style.width=Math.max(25,Math.min(68,root.clientWidth-right))+'px';
        price.style.height=plotH+'px';
        time.style.left=plotLeft+'px';time.style.top=(plotTop+plotH)+'px';
        time.style.width=plotW+'px';
        time.style.height=Math.max(20,Math.min(36,root.clientHeight-(plotTop+plotH)))+'px';
      }
      const rayKey=__RAY_KEY__, svg=document.getElementById('ray-layer');
      let rays=[], selected=-1, mode='', moving=false, zoneStart=null, zonesDrawn=[], selectedZone=-1;
      function loadRays(){if(rayKey)try{const v=JSON.parse(localStorage.getItem(rayKey)||'[]');if(Array.isArray(v))rays=v.filter(r=>Number.isFinite(r.t)&&Number.isFinite(r.p)).slice(-100)}catch(e){}}
      function saveRays(){if(rayKey)try{localStorage.setItem(rayKey,JSON.stringify(rays))}catch(e){}}
      const zoneKey=rayKey.replace(':rays:',':zones:');
      function loadZones(){try{const a=JSON.parse(localStorage.getItem(zoneKey)||'[]');if(Array.isArray(a))zonesDrawn=a.filter(z=>Number.isFinite(z.t)&&Number.isFinite(z.hi)&&Number.isFinite(z.lo)).slice(-100)}catch(e){}}
      function saveZones(){try{localStorage.setItem(zoneKey,JSON.stringify(zonesDrawn))}catch(e){}}
      function paintZones(){const f=plot._fullLayout;if(!f)return;const x=f.xaxis,y=f.yaxis;
        zonesDrawn.forEach((z,i)=>{const a=x.l2p(z.t),top=y.l2p(z.hi),bottom=y.l2p(z.lo);
          if(a>x._length||Math.max(top,bottom)<0||Math.min(top,bottom)>y._length)return;
          const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
          const x0=x._offset+Math.max(0,a),x1=x._offset+x._length;
          for(const [k,v] of Object.entries({x:x0,y:y._offset+Math.min(top,bottom),width:Math.max(0,x1-x0),height:Math.abs(bottom-top),fill:'rgba(56,189,248,0.14)',stroke:i===selectedZone?'#facc15':'#38bdf8','stroke-width':i===selectedZone?2.5:1.4,'pointer-events':'none'}))rect.setAttribute(k,v);
          svg.appendChild(rect);
        });}
      function paintPreview(q){if(!zoneStart||!q)return;const f=plot._fullLayout,x=f.xaxis,y=f.yaxis;
        const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
        const a=x._offset+Math.max(0,x.l2p(zoneStart.t)),b=x._offset+x._length;
        const top=y._offset+Math.min(y.l2p(zoneStart.p),y.l2p(q.p));
        for(const [k,v] of Object.entries({x:a,y:top,width:Math.max(0,b-a),height:Math.abs(y.l2p(zoneStart.p)-y.l2p(q.p)),fill:'rgba(56,189,248,0.20)',stroke:'#7dd3fc','stroke-width':2,'stroke-dasharray':'5 3','pointer-events':'none'}))rect.setAttribute(k,v);
        svg.appendChild(rect);}

      function setMode(m){mode=m;svg.style.pointerEvents='auto';svg.style.cursor=(m==='add'||m==='zone')?'crosshair':'ns-resize';
        document.getElementById('ray-add').style.background=m==='add'?'#7543ad':'';
        document.getElementById('ray-edit').style.background=m==='edit'?'#7543ad':'';
        document.getElementById('zone-add').style.background=m==='zone'?'#7543ad':'';}
      function point(e){const f=plot._fullLayout,b=svg.getBoundingClientRect(),x=f.xaxis,y=f.yaxis;
        const px=e.clientX-b.left-x._offset,py=e.clientY-b.top-y._offset;
        if(px<0||px>x._length||py<0||py>y._length)return null;
        return {t:x.p2l(px),p:y.p2l(py),px,py};}
      function drawRays(){const f=plot._fullLayout;if(!f)return;const x=f.xaxis,y=f.yaxis;svg.replaceChildren();
        // A bare SVG with unpainted background does not reliably receive
        // pointerdown events. Keep a transparent hit target under drawings.
        const hit=document.createElementNS('http://www.w3.org/2000/svg','rect');
        for(const [k,v] of Object.entries({x:0,y:0,width:'100%',height:'100%',fill:'transparent','pointer-events':'all'}))hit.setAttribute(k,v);
        svg.appendChild(hit);
        paintZones();
        rays.forEach((r,i)=>{const a=x.l2p(r.t),b=y.l2p(r.p);
          if(a>x._length||b<0||b>y._length)return;
          const line=document.createElementNS('http://www.w3.org/2000/svg','line');
          for(const [k,v] of Object.entries({x1:x._offset+Math.max(0,a),x2:x._offset+x._length,y1:y._offset+b,y2:y._offset+b,stroke:'#a855f7','stroke-width':i===selected?3:1.7}))line.setAttribute(k,v);
          svg.appendChild(line);});}
      // Plotly tools and custom drawing are mutually exclusive only while
      // dragging; selecting either toolbar changes the active pointer owner.
      // Return control to Plotly when a zoom/pan modebar tool is selected.
      root.addEventListener('pointerdown',e=>{
        if(e.target.closest('.modebar'))setMode('');
      },true);
      document.getElementById('ray-add').onclick=()=>setMode(mode==='add'?'':'add');
      document.getElementById('zone-add').onclick=()=>setMode(mode==='zone'?'':'zone');
      document.getElementById('ray-edit').onclick=()=>setMode(mode==='edit'?'':'edit');
      document.getElementById('ray-delete').onclick=()=>{if(selectedZone>=0){zonesDrawn.splice(selectedZone,1);selectedZone=-1;saveZones();drawRays();}else if(selected>=0){rays.splice(selected,1);selected=-1;saveRays();drawRays();}else setMode('edit');};
      // Own the navigation drag directly. Plotly's built-in drag handlers
      // can be blocked by iframe overlays, but relayout works reliably.
      let navDrag=null;
      svg.addEventListener('pointerdown',e=>{
        if(mode||e.button!==0)return;
        const q=point(e);if(!q)return;
        const f=plot._fullLayout,x=f.xaxis,y=f.yaxis;
        navDrag={id:e.pointerId,kind:f.dragmode==='zoom'?'zoom':'pan',
          px:q.px,py:q.py,x0:x.range.slice(),y0:y.range.slice(),
          xl:x._length,yl:y._length};
        svg.setPointerCapture(e.pointerId);
        e.preventDefault();
      });
      svg.addEventListener('pointermove',e=>{
        if(!navDrag||navDrag.id!==e.pointerId)return;
        const q=point(e);if(!q)return;
        if(navDrag.kind==='pan'){
          const x0=navDrag.x0.map(numeric),y0=navDrag.y0.map(Number);
          const dx=(q.px-navDrag.px)*(x0[1]-x0[0])/navDrag.xl;
          const dy=(q.py-navDrag.py)*(y0[1]-y0[0])/navDrag.yl;
          Plotly.relayout(plot,{'xaxis.range':[new Date(x0[0]-dx).toISOString(),new Date(x0[1]-dx).toISOString()],
            'yaxis.range':[y0[0]+dy,y0[1]+dy]});
        }
        e.preventDefault();
      });
      svg.addEventListener('pointerup',e=>{
        if(!navDrag||navDrag.id!==e.pointerId)return;
        const q=point(e);
        if(navDrag.kind==='zoom'&&q&&Math.abs(q.px-navDrag.px)>8&&Math.abs(q.py-navDrag.py)>8){
          const x0=navDrag.x0.map(numeric),y0=navDrag.y0.map(Number);
          const xval=p=>x0[0]+p/navDrag.xl*(x0[1]-x0[0]);
          const yval=p=>y0[1]-p/navDrag.yl*(y0[1]-y0[0]);
          const a=[xval(navDrag.px),xval(q.px)].sort((a,b)=>a-b);
          const b=[yval(navDrag.py),yval(q.py)].sort((a,b)=>a-b);
          Plotly.relayout(plot,{'xaxis.range':a.map(v=>new Date(v).toISOString()),'yaxis.range':b});
        }
        navDrag=null;
      });
      svg.addEventListener('pointercancel',()=>{navDrag=null;});
      svg.addEventListener('pointerdown',e=>{if(!mode)return;const q=point(e);if(!q)return;e.preventDefault();e.stopPropagation();
        if(mode==='zone'){zoneStart=q;svg.setPointerCapture(e.pointerId);drawRays();}
        else if(mode==='add'){if(!Number.isFinite(q.t)||!Number.isFinite(q.p))return;if(rays.length>=100)rays.shift();rays.push({t:q.t,p:q.p});selected=rays.length-1;saveRays();drawRays();setMode('');}
        else{const x=plot._fullLayout.xaxis,y=plot._fullLayout.yaxis;let dist=12;selected=-1;selectedZone=-1;
          zonesDrawn.forEach((z,i)=>{const start=x.l2p(z.t);const upper=y.l2p(z.hi),lower=y.l2p(z.lo);if(q.px>=start-8&&q.py>=Math.min(upper,lower)-6&&q.py<=Math.max(upper,lower)+6)selectedZone=i;});
          rays.forEach((r,i)=>{const d=Math.abs(y.l2p(r.p)-q.py);if(q.px>=x.l2p(r.t)-8&&d<dist){selected=i;dist=d;}});
          moving=selected>=0||selectedZone>=0;if(moving)svg.setPointerCapture(e.pointerId);drawRays();}});
      svg.addEventListener('pointermove',e=>{const q=point(e);
        if(mode==='zone'&&zoneStart){drawRays();paintPreview(q);return;}
        if(!moving||!q)return;
        if(selectedZone>=0){const z=zonesDrawn[selectedZone],mid=(z.hi+z.lo)/2,delta=q.p-mid;z.hi+=delta;z.lo+=delta;saveZones();drawRays();}
        else if(selected>=0){rays[selected].p=q.p;saveRays();drawRays();}
      });
      svg.addEventListener('pointerup',e=>{if(mode==='zone'&&zoneStart){const q=point(e);if(q&&Math.abs(q.p-zoneStart.p)>1e-10){if(zonesDrawn.length>=100)zonesDrawn.shift();zonesDrawn.push({t:zoneStart.t,hi:Math.max(q.p,zoneStart.p),lo:Math.min(q.p,zoneStart.p)});selectedZone=zonesDrawn.length-1;selected=-1;saveZones();}zoneStart=null;setMode('');drawRays();}moving=false;});
      for(const ev of ['pointercancel','lostpointercapture'])svg.addEventListener(ev,()=>{moving=false;if(zoneStart){zoneStart=null;drawRays();}});
      window.addEventListener('storage',e=>{if(rayKey&&e.key===rayKey){loadRays();selected=-1;drawRays();}if(e.key===zoneKey){loadZones();selectedZone=-1;drawRays();}});
      loadRays();loadZones();
      function crosshair(){
        const hide=()=>{for(const el of [crossH,crossV,crossPrice])el.style.display='none'};
        plot.addEventListener('pointermove',e=>{
          const full=plot._fullLayout;if(!full||!full.xaxis||!full.yaxis)return hide();
          const bounds=plot.getBoundingClientRect(), px=e.clientX-bounds.left, py=e.clientY-bounds.top;
          const x=full.xaxis,y=full.yaxis;
          if(px<x._offset||px>x._offset+x._length||py<y._offset||py>y._offset+y._length)return hide();
          const priceValue=y.p2l(py-y._offset);
          if(!Number.isFinite(priceValue))return hide();
          const decimals=priceValue>=100?2:priceValue>=1?4:6;
          crossH.style.cssText=`display:block;left:${x._offset}px;top:${py}px;width:${x._length}px`;
          crossV.style.cssText=`display:block;left:${px}px;top:${y._offset}px;height:${y._length}px`;
          crossPrice.textContent=priceValue.toFixed(decimals);
          crossPrice.style.cssText=`display:block;left:${x._offset+x._length+2}px;top:${py}px`;
        });
        plot.addEventListener('pointerleave',hide);
      }
      function attach(el,axis){
        let state=null;
        el.addEventListener('pointerdown',e=>{
          if(e.button!==0&&e.pointerType==='mouse')return;
          const ax=plot._fullLayout[axis], r=ax.range;
          if(!r||r.length!==2)return;
          state={start:axis==='xaxis'?e.clientX:e.clientY,
                 lo:axis==='xaxis'?numeric(r[0]):Number(r[0]),
                 hi:axis==='xaxis'?numeric(r[1]):Number(r[1]),
                 length:ax._length, id:e.pointerId};
          el.setPointerCapture(e.pointerId);e.preventDefault();e.stopPropagation();
        });
        el.addEventListener('pointermove',e=>{
          if(!state||e.pointerId!==state.id)return;
          const pos=axis==='xaxis'?e.clientX:e.clientY;
          const delta=(pos-state.start)/Math.max(1,state.length);
          // Moving across the axis changes its range, not its center.
          const factor=Math.exp(clamp(delta*(axis==='xaxis'?-2.5:2.5),-2.8,2.8));
          const center=(state.lo+state.hi)/2;
          const half=(state.hi-state.lo)/2*factor;
          const convert=axis==='xaxis'?v=>new Date(v).toISOString():v=>v;
          Plotly.relayout(plot,{[axis+'.range']:[convert(center-half),convert(center+half)],
                               [axis+'.autorange']:false});
          e.preventDefault();e.stopPropagation();
        });
        for(const ev of ['pointerup','pointercancel','lostpointercapture'])
          el.addEventListener(ev,()=>{state=null});
      }
      Plotly.newPlot(plot,data.data,data.layout,cfg).then(()=>{
        zones();attach(price,'yaxis');attach(time,'xaxis');crosshair();drawRays();paintQuote();
        setMode('');
        Plotly.relayout(plot,{'dragmode':'pan'});
        plot.on('plotly_relayout',()=>{saveView();zones();drawRays();paintQuote();});
        plot.on('plotly_afterplot',()=>{drawRays();paintQuote();});
        window.addEventListener('resize',()=>Plotly.Plots.resize(plot).then(()=>{zones();drawRays();}));
      });
    }
    </script></body></html>"""
    html = html.replace("__DATA__", spec.replace("</", "<\\/")).replace("__CONFIG__", json.dumps(config)).replace("__RAY_KEY__", json.dumps(ray_key)).replace("__VIEW_KEY__", json.dumps(view_key)).replace("__LIVE_SYMBOL__", json.dumps(live_symbol))
    components.html(html, height=height, scrolling=False)
