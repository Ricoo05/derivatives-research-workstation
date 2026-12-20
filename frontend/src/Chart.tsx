import {useEffect,useRef,useState} from 'react';
import plotUrl from 'plotly.js-dist-min/plotly.min.js?url';
export type Trace=Record<string,unknown>;
type Point={x:number;y:number;z?:number};
type PlotElement=HTMLDivElement & {on:(event:string,fn:(e:{points:Point[]})=>void)=>void;removeAllListeners:(event:string)=>void};
declare global {interface Window {Plotly:{react:(el:HTMLElement,data:Trace[],layout:Trace,config:Trace)=>Promise<void>;purge:(el:HTMLElement)=>void;Plots:{resize:(el:HTMLElement)=>Promise<void>}}}}
let loading:Promise<void>|undefined;
function library(){return loading??=new Promise<void>((resolve,reject)=>{const script=document.createElement('script');script.src=plotUrl;script.onload=()=>resolve();script.onerror=()=>reject(Error('Chart library failed to load'));document.head.append(script)})}
const axis={gridcolor:'#292b30',zerolinecolor:'#3b3e44',tickfont:{size:10,color:'#aab0bc'},automargin:true};
export const line=(x:number[],y:number[],name:string,color='#84a9ef'):Trace=>({x,y,name,type:'scatter',mode:'lines',line:{color,width:1.7}});
export function Chart({data,x='',y='',surface=false,onSelect,height=240,showLegend=false}:{data:Trace[];x?:string;y?:string;surface?:boolean;showLegend?:boolean;onSelect?:(p:Point)=>void;height?:number}){
 const ref=useRef<PlotElement>(null);const [error,setError]=useState('');
 useEffect(()=>{const el=ref.current!;let active=true;let observer:ResizeObserver|undefined;
 library().then(async()=>{if(!active)return;
 const layout={autosize:true,margin:{l:surface?8:44,r:15,t:10,b:surface?8:showLegend?55:35},paper_bgcolor:'#131418',plot_bgcolor:'#131418',font:{family:'Inter, sans-serif',size:10,color:'#b8becb'},showlegend:showLegend,legend:{orientation:'h',y:-.25},hovermode:surface?'closest':'x',
 xaxis:{...axis,title:{text:x,font:{size:10}}},yaxis:{...axis,title:{text:y,font:{size:10}}},scene:{xaxis:{...axis,title:{text:x||'Strike'}},yaxis:{...axis,title:{text:'Years'}},zaxis:{...axis,nticks:5,title:{text:'IV %'}},camera:{eye:height<300?{x:1.64,y:-1.75,z:1.11}:{x:1.34,y:-1.43,z:.91}},aspectratio:{x:1.35,y:1,z:.65}},uirevision:'derivws'};
 await window.Plotly.react(el,data,layout,{responsive:false,displaylogo:false,scrollZoom:false,modeBarButtonsToRemove:['lasso2d','select2d','sendDataToCloud']});
 if(!active)return;
 if(onSelect)el.on('plotly_click',e=>{if(e.points.length)onSelect(e.points[0])});
 const visible=()=>active&&el.isConnected&&el.getClientRects().length>0;
 observer=new ResizeObserver(()=>{
   if(visible())void window.Plotly.Plots.resize(el).catch(e=>{if(visible())setError(String(e))});
 });
 observer.observe(el);
 }).catch(e=>{if(active)setError(String(e))});return()=>{active=false;observer?.disconnect();if(window.Plotly){el.removeAllListeners?.('plotly_click');window.Plotly.purge(el)}}
 },[data,x,y,surface,onSelect,height,showLegend]);
 return <div role="group" aria-label={y||'Volatility figure'} style={{height,minWidth:0}} ref={ref}>{error}</div>
}
