import React,{useEffect,useRef,useState} from 'react';
import {Chart,line} from './Chart';
import {Panel} from './views';
import {MathSpecPanel,fxMathSpec} from './MathPanel';
import {api,num,type FXConvention,type FXRequest,type FXResult} from './types';

const conventionLabels:Record<FXConvention,string>={
 spot:'Spot',
 forward:'Forward',
 premium_adjusted_spot:'Premium-adjusted spot',
 premium_adjusted_forward:'Premium-adjusted forward',
};

const defaultConventions:FXConvention[]=['spot','forward','premium_adjusted_spot','premium_adjusted_forward'];

const initialRequest:FXRequest={
 spot:1.10,
 years:1.0,
 rate_domestic:.045,
 rate_foreign:.03,
 vol:.12,
 strike:1.12,
 call:true,
 convention:'spot',
};

interface DeltaCurveData{
 strikes:number[];
 spot:number[];
 forward:number[];
 premium_adjusted_spot:number[];
 premium_adjusted_forward:number[];
}

export function FXView({
 inspector,
 wide,
 setWide,
 startSplitResize,
 onError,
 onBusy,
 conventions,
}:{
 inspector:boolean;
 wide:number;
 setWide:React.Dispatch<React.SetStateAction<number>>;
 startSplitResize:(x:number)=>void;
 onError:(msg:string)=>void;
 onBusy:(busy:boolean)=>void;
 conventions?:string[];
}){
 const [req,setReq]=useState<FXRequest>(initialRequest);
 const [result,setResult]=useState<FXResult|null>(null);
 const [curve,setCurve]=useState<DeltaCurveData|null>(null);
 const [running,setRunning]=useState(false);
 const abortRef=useRef<AbortController|null>(null);

 const availableConventions=(conventions&&conventions.length?conventions:defaultConventions) as FXConvention[];

 async function runFX(override?:FXRequest){
  abortRef.current?.abort();
  const controller=new AbortController();
  abortRef.current=controller;
  const activeReq=override??req;
  onError('');
  setRunning(true);
  onBusy(true);
  try{
   const base=await api<FXResult>('fx/options',activeReq,{signal:controller.signal});
   if(controller.signal.aborted)return;
   setResult(base);

   // Sample delta-vs-strike directly from the backend endpoint (never reimplementing formulas in TS).
   const center=base.forward>0?base.forward:activeReq.spot;
   const multipliers=[0.78,0.84,0.9,0.95,1.0,1.05,1.1,1.16,1.22];
   const strikes=multipliers.map(m=>Number((center*m).toFixed(5)));
   const samples=await Promise.all(
    strikes.map(k=>api<FXResult>('fx/options',{...activeReq,strike:k},{signal:controller.signal})),
   );
   if(controller.signal.aborted)return;
   setCurve({
    strikes,
    spot:samples.map(s=>s.deltas.spot),
    forward:samples.map(s=>s.deltas.forward),
    premium_adjusted_spot:samples.map(s=>s.deltas.premium_adjusted_spot),
    premium_adjusted_forward:samples.map(s=>s.deltas.premium_adjusted_forward),
   });
  }catch(err){
   if(!controller.signal.aborted){
    setResult(null);
    setCurve(null);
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
  void runFX();
  return()=>abortRef.current?.abort();
 },[]);

 function renderDeltaStrikeCell(
  val:number|null,
  unavailable:Record<string,string>|undefined,
  keys:string[],
 ){
  if(val!==null&&Number.isFinite(val))return num(val,5);
  const reason=keys.map(k=>unavailable?.[k]).find(Boolean)
   ?? (unavailable?Object.values(unavailable)[0]:undefined);
  return reason?`Unavailable — ${reason}`:'Unavailable';
 }

 const strikeEntries=result?Object.entries(result.strikes_from_delta):[];

 return <div className="workspace" style={{'--inspector':inspector?wide+'px':'0px'} as React.CSSProperties}>
  <article>
   <div className="panels">
    {result&&<>
     <Panel title="Garman–Kohlhagen valuation & delta conventions" tag={`${req.call?'Call':'Put'} · ${result.price_units}`} wide>
      <div className="scroll"><table><thead><tr>
       <th>Metric / convention</th><th>Value</th><th>Notes</th>
      </tr></thead><tbody>
       <tr><td>Option price</td><td>{num(result.price,6)}</td><td>{result.price_units}</td></tr>
       <tr><td>Forward FX rate</td><td>{num(result.forward,6)}</td><td>S₀ · exp((r_d − r_f)·T)</td></tr>
       <tr><td>Selected delta ({conventionLabels[result.convention as FXConvention]??result.convention})</td><td>{num(result.delta,6)}</td><td>Active convention</td></tr>
      </tbody></table></div>
      <div className="scroll"><table><thead><tr>
       <th>Delta convention</th><th>Spot Δ</th><th>Forward Δ</th><th>PA Spot Δ</th><th>PA Forward Δ</th>
      </tr></thead><tbody>
       <tr>
        <td>Garman–Kohlhagen delta</td>
        <td>{num(result.deltas.spot,6)}</td>
        <td>{num(result.deltas.forward,6)}</td>
        <td>{num(result.deltas.premium_adjusted_spot,6)}</td>
        <td>{num(result.deltas.premium_adjusted_forward,6)}</td>
       </tr>
      </tbody></table></div>
     </Panel>

     <Panel title="Strikes from delta" tag="25Δ and 10Δ market pillars" wide>
      <div className="scroll"><table><thead><tr>
       <th>Convention</th><th>25Δ Call</th><th>25Δ Put</th><th>10Δ Call</th><th>10Δ Put</th>
      </tr></thead><tbody>
       {strikeEntries.map(([conv,entry])=><tr key={conv}>
        <td>{conventionLabels[conv as FXConvention]??conv}</td>
        <td>{renderDeltaStrikeCell(entry.call_25,entry.unavailable,['call_25','25d_call','25_call'])}</td>
        <td>{renderDeltaStrikeCell(entry.put_25,entry.unavailable,['put_25','25d_put','25_put'])}</td>
        <td>{renderDeltaStrikeCell(entry.call_10,entry.unavailable,['call_10','10d_call','10_call'])}</td>
        <td>{renderDeltaStrikeCell(entry.put_10,entry.unavailable,['put_10','10d_put','10_put'])}</td>
       </tr>)}
      </tbody></table></div>
      {strikeEntries.some(([,entry])=>entry.unavailable&&Object.keys(entry.unavailable).length>0)&&<p className="ext-note">
       {strikeEntries.flatMap(([conv,entry])=>Object.entries(entry.unavailable??{}).map(([pillar,reason])=>`${conventionLabels[conv as FXConvention]??conv} (${pillar}): ${reason}`)).join(' · ')}
      </p>}
     </Panel>

     <Panel title="At-the-money strikes" tag="forward vs delta-neutral">
      <div className="scroll"><table><thead><tr>
       <th>ATM convention</th><th>Strike</th>
      </tr></thead><tbody>
       <tr><td>ATM Forward</td><td>{num(result.atm.forward,6)}</td></tr>
       <tr><td>ATM Delta-neutral (DNS)</td><td>{num(result.atm.delta_neutral,6)}</td></tr>
       <tr><td>ATM Premium-adjusted DNS</td><td>{num(result.atm.delta_neutral_premium_adjusted,6)}</td></tr>
      </tbody></table></div>
     </Panel>

     <Panel title="Delta vs strike conventions" tag="sampled via /api/fx/options">
      {curve?<Chart
       data={[
        line(curve.strikes,curve.spot,'Spot Δ','#84a9ef'),
        line(curve.strikes,curve.forward,'Forward Δ','#81b99e'),
        line(curve.strikes,curve.premium_adjusted_spot,'PA Spot Δ','#e3b46f'),
        line(curve.strikes,curve.premium_adjusted_forward,'PA Forward Δ','#c994d6'),
       ]}
       x="Strike"
       y="Delta"
       height={235}
       showLegend={true}
      />:<p className="ext-note">Sampling delta curve…</p>}
     </Panel>

     <Panel title="FX conventions and limitations" wide>
      <p className="ext-note">{result.limitations}</p>
     </Panel>
    </>}
    {!result&&<p role="status">{running?'Computing FX analytics…':'No FX result available.'}</p>}
    <MathSpecPanel spec={fxMathSpec}/>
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

  {inspector&&<aside><div className="inspector-title">FX options inspector</div><form onSubmit={e=>{e.preventDefault();void runFX()}}>
   <label>Option type<select value={req.call?'call':'put'} onChange={e=>setReq({...req,call:e.target.value==='call'})}>
    <option value="call">Call</option><option value="put">Put</option>
   </select></label>
   <label>Delta convention<select value={req.convention} onChange={e=>setReq({...req,convention:e.target.value as FXConvention})}>
    {availableConventions.map(c=><option key={c} value={c}>{conventionLabels[c]??c}</option>)}
   </select></label>
   <label>Spot FX<input type="number" required min="0.0001" max="100000" step="any"
    value={Number.isFinite(req.spot)?req.spot:''} onChange={e=>setReq({...req,spot:e.target.valueAsNumber})}/></label>
   <label>Strike FX<input type="number" required min="0.0001" max="100000" step="any"
    value={Number.isFinite(req.strike)?req.strike:''} onChange={e=>setReq({...req,strike:e.target.valueAsNumber})}/></label>
   <label>Maturity (years)<input type="number" required min="0.001" max="30" step="any"
    value={Number.isFinite(req.years)?req.years:''} onChange={e=>setReq({...req,years:e.target.valueAsNumber})}/></label>
   <label>Domestic rate<input type="number" required min="-0.1" max="0.5" step="any"
    value={Number.isFinite(req.rate_domestic)?req.rate_domestic:''} onChange={e=>setReq({...req,rate_domestic:e.target.valueAsNumber})}/></label>
   <label>Foreign rate<input type="number" required min="-0.1" max="0.5" step="any"
    value={Number.isFinite(req.rate_foreign)?req.rate_foreign:''} onChange={e=>setReq({...req,rate_foreign:e.target.valueAsNumber})}/></label>
   <label>FX volatility<input type="number" required min="0.0001" max="3" step="any"
    value={Number.isFinite(req.vol)?req.vol:''} onChange={e=>setReq({...req,vol:e.target.valueAsNumber})}/></label>
   <button className="primary" type="submit" disabled={running}>{running?'Pricing…':'Price FX option'}</button>
   <small>Delta curve samples strikes via /api/fx/options without client-side approximations.</small>
  </form>
  <details><summary>Inspector width</summary><input aria-label="Inspector width" type="range" min="210" max="420" value={wide} onChange={e=>setWide(+e.target.value)}/></details>
  </aside>}
 </div>;
}
