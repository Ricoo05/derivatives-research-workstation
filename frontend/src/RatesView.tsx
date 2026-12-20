import React,{useEffect,useMemo,useRef,useState} from 'react';
import {Chart,line} from './Chart';
import {DataGrid,type GridColumn} from './DataGrid';
import {Panel} from './views';
import {MathSpecPanel,ratesMathSpec} from './MathPanel';
import {api,num,type BondRequest,type CapRequest,type CurveRequest,type CurveResult,type RateQuote,type RatesFrequency,type SwapRequest} from './types';

interface QuoteRow extends RateQuote{
 id:number;
}

const initialQuotes:QuoteRow[]=[
 {id:1,kind:'deposit',maturity:.25,rate:.042,frequency:4},
 {id:2,kind:'deposit',maturity:.5,rate:.043,frequency:4},
 {id:3,kind:'deposit',maturity:1,rate:.044,frequency:4},
 {id:4,kind:'swap',maturity:2,rate:.0455,frequency:2},
 {id:5,kind:'swap',maturity:5,rate:.0475,frequency:2},
 {id:6,kind:'swap',maturity:10,rate:.049,frequency:2},
];

const defaultBond:BondRequest={maturity:5,coupon:.045,frequency:2};
const defaultSwap:SwapRequest={maturity:5,fixed_rate:.046,frequency:2,notional:1000000,payer:true};
const defaultCap:CapRequest={maturity:3,strike:.045,vol:.25,model:'black',frequency:4,notional:1000000};
const frequencies:RatesFrequency[]=[1,2,4,12];

export function RatesView({
 inspector,
 wide,
 setWide,
 startSplitResize,
 onError,
 onBusy,
 instruments,
 analytics,
 capModels,
}:{
 inspector:boolean;
 wide:number;
 setWide:React.Dispatch<React.SetStateAction<number>>;
 startSplitResize:(x:number)=>void;
 onError:(msg:string)=>void;
 onBusy:(busy:boolean)=>void;
 instruments?:string[];
 analytics?:string[];
 capModels?:string[];
}){
 const [quotes,setQuotes]=useState<QuoteRow[]>(initialQuotes);
 const nextId=useRef(initialQuotes.length+1);
 const [useBond,setUseBond]=useState(true);
 const [bond,setBond]=useState<BondRequest>(defaultBond);
 const [useSwap,setUseSwap]=useState(true);
 const [swap,setSwap]=useState<SwapRequest>(defaultSwap);
 const [useCap,setUseCap]=useState(true);
 const [cap,setCap]=useState<CapRequest>(defaultCap);
 const [result,setResult]=useState<CurveResult|null>(null);
 const [running,setRunning]=useState(false);
 const abortRef=useRef<AbortController|null>(null);

 const allowedInstruments=(instruments&&instruments.length?instruments:['deposit','swap']) as RateQuote['kind'][];
 const allowedAnalytics=new Set(analytics&&analytics.length?analytics:['bond','swap','cap']);
 const allowedCapModels=(capModels&&capModels.length?capModels:['black','normal']) as CapRequest['model'][];

 async function submitCurve(overrideQuotes?:QuoteRow[]){
  abortRef.current?.abort();
  const controller=new AbortController();
  abortRef.current=controller;
  onError('');
  setRunning(true);
  onBusy(true);
  const srcQuotes=overrideQuotes??quotes;
  const payload:CurveRequest={
   quotes:srcQuotes.map(({kind,maturity,rate,frequency})=>({kind,maturity,rate,frequency})),
   ...(useBond&&allowedAnalytics.has('bond')?{bond}:{}),
   ...(useSwap&&allowedAnalytics.has('swap')?{swap}:{}),
   ...(useCap&&allowedAnalytics.has('cap')?{cap}:{}),
  };
  try{
   const res=await api<CurveResult>('rates/curve',payload,{signal:controller.signal});
   if(controller.signal.aborted)return;
   setResult(res);
  }catch(err){
   if(!controller.signal.aborted){
    setResult(null);
    onError(err instanceof Error?err.message:String(err));
   }
  }finally{
   if(abortRef.current===controller){
    abortRef.current=null;
    setRunning(false);
    onBusy(false);
   }
  }
 }

 useEffect(()=>{
  void submitCurve();
  return()=>abortRef.current?.abort();
 },[]);

 function updateQuote(id:number,patch:Partial<RateQuote>){
  setQuotes(prev=>prev.map(row=>row.id===id?{...row,...patch}:row));
 }

 function addQuote(){
  const maxMat=quotes.reduce((acc,q)=>Math.max(acc,Number.isFinite(q.maturity)?q.maturity:0),0);
  const nextMat=Math.min(50,Math.max(.25,Math.round((maxMat+1)*4)/4));
  const id=nextId.current++;
  setQuotes(prev=>[...prev,{id,kind:allowedInstruments.includes('swap')?'swap':allowedInstruments[0],maturity:nextMat,rate:.048,frequency:2}]);
 }

 function removeQuote(id:number){
  setQuotes(prev=>prev.length>1?prev.filter(row=>row.id!==id):prev);
 }

 const quoteColumns=useMemo<GridColumn<QuoteRow>[]>(()=>[
  {
   key:'kind',label:'Instrument',align:'left',width:116,
   value:r=>r.kind,
   render:(row,idx)=><select className="grid-select" aria-label={`Quote kind ${idx+1}`} value={row.kind}
    onChange={e=>updateQuote(row.id,{kind:e.target.value as RateQuote['kind']})}>
    {allowedInstruments.map(k=><option key={k} value={k}>{k}</option>)}
   </select>,
  },
  {
   key:'maturity',label:'Maturity (y)',width:110,decimals:2,
   value:r=>r.maturity,
   render:(row,idx)=><input className="grid-input" type="number" step="any" min="0.01" max="50"
    aria-label={`Quote maturity ${idx+1}`} value={Number.isFinite(row.maturity)?row.maturity:''}
    onChange={e=>updateQuote(row.id,{maturity:e.target.valueAsNumber})}/>,
  },
  {
   key:'rate',label:'Rate',width:116,decimals:5,
   value:r=>r.rate,
   render:(row,idx)=><input className="grid-input" type="number" step="any" min="-0.05" max="0.3"
    aria-label={`Quote rate ${idx+1}`} value={Number.isFinite(row.rate)?row.rate:''}
    onChange={e=>updateQuote(row.id,{rate:e.target.valueAsNumber})}/>,
  },
  {
   key:'frequency',label:'Freq / yr',width:92,decimals:0,
   value:r=>r.frequency,
   render:(row,idx)=><select className="grid-select" aria-label={`Quote frequency ${idx+1}`} value={row.frequency}
    onChange={e=>updateQuote(row.id,{frequency:Number(e.target.value) as RatesFrequency})}>
    {frequencies.map(f=><option key={f} value={f}>{f}</option>)}
   </select>,
  },
  {
   key:'action',label:'Action',align:'left',width:90,
   value:()=>'',
   render:(row,idx)=><button type="button" className="grid-btn" aria-label={`Remove quote ${idx+1}`}
    disabled={quotes.length<=1} onClick={()=>removeQuote(row.id)}>Remove</button>,
  },
 ],[quotes.length,allowedInstruments.join(',')]);

 return <div className="workspace" style={{'--inspector':inspector?wide+'px':'0px'} as React.CSSProperties}>
  <article>
   <div className="panels">
    <Panel title="Curve quotes" tag={`${quotes.length} quotes · log-linear P(t)`} wide>
     <DataGrid
      gridId="rates-quotes"
      caption="Editable deposit and swap quotes"
      rows={quotes}
      columns={quoteColumns}
      rowKey={r=>String(r.id)}
      rowLabel={(r,i)=>`${r.kind} ${r.maturity}y row ${i+1}`}
     />
     <div className="ext-bar">
      <button type="button" onClick={addQuote}>Add quote</button>
      <button type="button" className="primary" style={{width:'auto',marginTop:0}} disabled={running}
       onClick={()=>void submitCurve()}>{running?'Bootstrapping…':'Recalculate curve'}</button>
     </div>
    </Panel>

    {result&&<>
     <Panel title="Zero & simple forward curve" tag={`forward tenor ${num(result.grid.forward_tenor,3)}y`} wide>
      <Chart
       data={[
        line(result.grid.years,result.grid.zero.map(v=>v*100),'Zero rate (%)','#84a9ef'),
        line(result.grid.years,result.grid.forward.map(v=>v*100),`Simple ${num(result.grid.forward_tenor,3)}y forward (%)`,'#e3b46f'),
       ]}
       x="Maturity · years"
       y="Rate · %"
       height={240}
       showLegend={true}
      />
     </Panel>

     <Panel title="Bootstrap repricing check" tag="model vs quote" wide>
      <div className="scroll"><table><thead><tr>
       <th>Kind</th><th>Maturity (y)</th><th>Quote</th><th>Repriced</th><th>Abs diff (bp)</th>
      </tr></thead><tbody>
       {result.repricing.map((r,i)=><tr key={i}>
        <td>{r.kind}</td>
        <td>{num(r.maturity,2)}</td>
        <td>{num(r.quote,6)}</td>
        <td>{num(r.model,6)}</td>
        <td>{num(Math.abs(r.model-r.quote)*10000,8)}</td>
       </tr>)}
      </tbody></table></div>
     </Panel>

     {result.bond&&<Panel title="Fixed-rate bond analytics" tag={`coupon ${num(bond.coupon*100,2)}% · ${bond.maturity}y`}>
      <div className="scroll"><table><thead><tr>
       <th>Measure</th><th>Value</th>
      </tr></thead><tbody>
       <tr><td>Dirty / clean price (% par)</td><td>{num(result.bond.price,4)}</td></tr>
       <tr><td>Yield to maturity</td><td>{num(result.bond.ytm*100,4)}%</td></tr>
       <tr><td>Macaulay duration (y)</td><td>{num(result.bond.macaulay_duration,4)}</td></tr>
       <tr><td>Modified duration (y)</td><td>{num(result.bond.modified_duration,4)}</td></tr>
       <tr><td>Convexity</td><td>{num(result.bond.convexity,4)}</td></tr>
       <tr><td>Parallel DV01</td><td>{num(result.bond.dv01,4)}</td></tr>
      </tbody></table></div>
      <Chart
       data={[{
        type:'bar',
        name:'Bond key-rate DV01',
        x:result.bond.key_rate_dv01.map(k=>`${k.kind} ${k.maturity}y`),
        y:result.bond.key_rate_dv01.map(k=>k.dv01),
        marker:{color:'#84a9ef'},
       }]}
       x="Curve pillar"
       y="Bond KR-DV01"
       height={200}
      />
     </Panel>}

     {result.swap&&<Panel title="Interest rate swap analytics" tag={`${swap.payer?'Payer':'Receiver'} · ${swap.maturity}y`}>
      <div className="scroll"><table><thead><tr>
       <th>Measure</th><th>Value</th>
      </tr></thead><tbody>
       <tr><td>Swap NPV</td><td>{num(result.swap.value,2)}</td></tr>
       <tr><td>Par swap rate</td><td>{num(result.swap.par_rate*100,4)}%</td></tr>
       <tr><td>Notional</td><td>{num(swap.notional,0)}</td></tr>
      </tbody></table></div>
      <Chart
       data={[{
        type:'bar',
        name:'Swap key-rate DV01',
        x:result.swap.key_rate_dv01.map(k=>`${k.kind} ${k.maturity}y`),
        y:result.swap.key_rate_dv01.map(k=>k.dv01),
        marker:{color:'#81b99e'},
       }]}
       x="Curve pillar"
       y="Swap KR-DV01"
       height={200}
      />
     </Panel>}

     {result.cap&&<Panel title="Interest rate cap & floor" tag={result.cap.model==='black'?'Black-76':'Normal (Bachelier)'} wide>
      <div className="scroll"><table><thead><tr>
       <th>Cap NPV</th><th>Floor NPV</th><th>Cap − Floor</th><th>Model</th>
      </tr></thead><tbody>
       <tr>
        <td>{num(result.cap.cap,2)}</td>
        <td>{num(result.cap.floor,2)}</td>
        <td>{num(result.cap.cap-result.cap.floor,2)}</td>
        <td>{result.cap.model==='black'?'Black-76':'Normal'}</td>
       </tr>
      </tbody></table></div>
      <div className="scroll"><table><thead><tr>
       <th>Start (y)</th><th>End (y)</th><th>Forward rate</th><th>Caplet NPV</th>
      </tr></thead><tbody>
       {result.cap.caplets.map((c,i)=><tr key={i}>
        <td>{num(c.start,2)}</td>
        <td>{num(c.end,2)}</td>
        <td>{num(c.forward*100,4)}%</td>
        <td>{num(c.value,2)}</td>
       </tr>)}
      </tbody></table></div>
     </Panel>}

     <Panel title="Curve conventions and limitations" wide>
      <p className="ext-note">{result.limitations}</p>
     </Panel>
    </>}
    <MathSpecPanel spec={ratesMathSpec}/>
   </div>
  </article>

  {inspector&&<div
   role="separator"
   aria-orientation="vertical"
   aria-label="Resize inspector pane"
   aria-valuemin={210}
   aria-valuemax={420}
   aria-valuenow={wide}
   tabIndex={0}
   className="split-handle"
   title="Drag or press Left/Right arrow to resize inspector"
   onMouseDown={e=>{e.preventDefault();startSplitResize(e.clientX)}}
   onDoubleClick={()=>setWide(250)}
   onKeyDown={e=>{
    if(e.key==='ArrowLeft'){e.preventDefault();setWide(w=>Math.min(420,w+16))}
    else if(e.key==='ArrowRight'){e.preventDefault();setWide(w=>Math.max(210,w-16))}
    else if(e.key==='Home'){e.preventDefault();setWide(250)}
   }}
  />}

  {inspector&&<aside><div className="inspector-title">Rates inspector</div><form onSubmit={e=>{e.preventDefault();void submitCurve()}}>
   {allowedAnalytics.has('bond')&&<fieldset><legend>Bond analytics</legend>
    <label className="ext-check">Include bond<input type="checkbox" checked={useBond} onChange={e=>setUseBond(e.target.checked)}/></label>
    {useBond&&<>
     <label>Bond maturity (y)<input type="number" required min="0.25" max="50" step="any"
      value={Number.isFinite(bond.maturity)?bond.maturity:''}
      onChange={e=>setBond({...bond,maturity:e.target.valueAsNumber})}/></label>
     <label>Bond coupon<input type="number" required min="0" max="0.3" step="any"
      value={Number.isFinite(bond.coupon)?bond.coupon:''}
      onChange={e=>setBond({...bond,coupon:e.target.valueAsNumber})}/></label>
     <label>Bond frequency<select value={bond.frequency}
      onChange={e=>setBond({...bond,frequency:Number(e.target.value) as RatesFrequency})}>
      {frequencies.map(f=><option key={f} value={f}>{f}</option>)}
     </select></label>
    </>}
   </fieldset>}

   {allowedAnalytics.has('swap')&&<fieldset><legend>Swap analytics</legend>
    <label className="ext-check">Include swap<input type="checkbox" checked={useSwap} onChange={e=>setUseSwap(e.target.checked)}/></label>
    {useSwap&&<>
     <label>Swap maturity (y)<input type="number" required min="0.5" max="50" step="any"
      value={Number.isFinite(swap.maturity)?swap.maturity:''}
      onChange={e=>setSwap({...swap,maturity:e.target.valueAsNumber})}/></label>
     <label>Swap fixed rate<input type="number" required min="-0.05" max="0.3" step="any"
      value={Number.isFinite(swap.fixed_rate)?swap.fixed_rate:''}
      onChange={e=>setSwap({...swap,fixed_rate:e.target.valueAsNumber})}/></label>
     <label>Swap notional<input type="number" required min="1" step="any"
      value={Number.isFinite(swap.notional)?swap.notional:''}
      onChange={e=>setSwap({...swap,notional:e.target.valueAsNumber})}/></label>
     <label>Swap side<select value={swap.payer?'payer':'receiver'}
      onChange={e=>setSwap({...swap,payer:e.target.value==='payer'})}>
      <option value="payer">Payer</option><option value="receiver">Receiver</option>
     </select></label>
     <label>Swap frequency<select value={swap.frequency}
      onChange={e=>setSwap({...swap,frequency:Number(e.target.value) as RatesFrequency})}>
      {frequencies.map(f=><option key={f} value={f}>{f}</option>)}
     </select></label>
    </>}
   </fieldset>}

   {allowedAnalytics.has('cap')&&<fieldset><legend>Cap / floor analytics</legend>
    <label className="ext-check">Include cap<input type="checkbox" checked={useCap} onChange={e=>setUseCap(e.target.checked)}/></label>
    {useCap&&<>
     <label>Cap model<select value={cap.model}
      onChange={e=>setCap({...cap,model:e.target.value as CapRequest['model']})}>
      {allowedCapModels.map(m=><option key={m} value={m}>{m==='black'?'Black-76':'Normal'}</option>)}
     </select></label>
     <label>Cap maturity (y)<input type="number" required min="0.5" max="30" step="any"
      value={Number.isFinite(cap.maturity)?cap.maturity:''}
      onChange={e=>setCap({...cap,maturity:e.target.valueAsNumber})}/></label>
     <label>Cap strike<input type="number" required min="-0.05" max="0.3" step="any"
      value={Number.isFinite(cap.strike)?cap.strike:''}
      onChange={e=>setCap({...cap,strike:e.target.valueAsNumber})}/></label>
     <label>Cap volatility<input type="number" required min="0.0001" max="5" step="any"
      value={Number.isFinite(cap.vol)?cap.vol:''}
      onChange={e=>setCap({...cap,vol:e.target.valueAsNumber})}/></label>
     <label>Cap frequency<select value={cap.frequency}
      onChange={e=>setCap({...cap,frequency:Number(e.target.value) as RatesFrequency})}>
      {frequencies.map(f=><option key={f} value={f}>{f}</option>)}
     </select></label>
     <label>Cap notional<input type="number" required min="1" step="any"
      value={Number.isFinite(cap.notional)?cap.notional:''}
      onChange={e=>setCap({...cap,notional:e.target.valueAsNumber})}/></label>
    </>}
   </fieldset>}

   <button className="primary" type="submit" disabled={running}>{running?'Bootstrapping…':'Recalculate curve'}</button>
   <small>Edit curve quotes in the grid or adjust instruments above, then recalculate.</small>
  </form>
  <details><summary>Inspector width</summary><input aria-label="Inspector width" type="range" min="210" max="420" value={wide} onChange={e=>setWide(+e.target.value)}/></details>
  </aside>}
 </div>;
}
