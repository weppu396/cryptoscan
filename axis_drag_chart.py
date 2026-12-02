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
    ident = "chart_" + uuid.uuid4().hex
    height = int(fig.layout.height or 640) + 10
    config = dict(config or {})
    config.setdefault("responsive", True)
    config.setdefault("displaylogo", False)
    config.setdefault("scrollZoom", True)
    config.setdefault("displayModeBar", "hover")
    # Selection tools have no trading function in this read-only chart.
    removed = set(config.get("modeBarButtonsToRemove", []))
    removed.update(("lasso2d", "select2d"))
    config["modeBarButtonsToRemove"] = sorted(removed)
    config["modeBarButtons"] = [[button for button in group if button not in ("lasso2d", "select2d")] for group in config.get("modeBarButtons", [])] if config.get("modeBarButtons") else config.get("modeBarButtons")
    html = """<!doctype html><html><head><meta charset="utf-8">
    <style>html,body{margin:0;background:#0f1116;overflow:hidden}
    #root{width:100%;height:100%;position:relative}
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
    </style></head><body><div id="root"><div id="plot"></div>
    <div id="price-hit" class="axis-hit" aria-label="Drag to scale price"></div>
    <div id="time-hit" class="axis-hit" aria-label="Drag to scale time"></div><div id="cross-h"></div><div id="cross-v"></div><div id="cross-price"></div></div>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <script>
    const data=__DATA__, cfg=__CONFIG__;
    const plot=document.getElementById('plot'), price=document.getElementById('price-hit'),
          time=document.getElementById('time-hit');
    const root=document.getElementById('root');
    const crossH=document.getElementById('cross-h'),crossV=document.getElementById('cross-v'),crossPrice=document.getElementById('cross-price');
    if(!window.Plotly){root.innerHTML='<p style="color:#ffb4b4">Chart library could not load. Check internet connection.</p>';}
    else {
      const initial=JSON.parse(JSON.stringify(data.layout));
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
        zones();attach(price,'yaxis');attach(time,'xaxis');crosshair();
        plot.on('plotly_relayout',zones);
        window.addEventListener('resize',()=>Plotly.Plots.resize(plot).then(zones));
      });
    }
    </script></body></html>"""
    html = html.replace("__DATA__", spec.replace("</", "<\\/")).replace("__CONFIG__", json.dumps(config))
    components.html(html, height=height, scrolling=False)
