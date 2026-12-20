import React,{useEffect,useMemo,useRef,useState} from 'react';
import {Chart,line} from './Chart';
import {DataGrid,type GridColumn} from './DataGrid';
import {Panel} from './views';
import {MathSpecPanel,creditMathSpec} from './MathPanel';
import {api,num,type CreditRequest,type CreditResult,type ExposureProfile,type RatesFrequency,type SpreadQuote} from './types';

interface SpreadRow extends SpreadQuote{
 id:number;
}

const initialSpreads:SpreadRow[]=[
 {id:1,maturity:1,spread:.006},
 {id:2,maturity:3,spread:.0095},
 {id:3,maturity:5,spread:.012},
 {id:4,maturity:7,spread:.014},
 {id:5,maturity:10,spread:.0155},
];

const defaultExposureCsv=`years,expected_exposure
0, 0
1, 12000
2, 18500
3, 15000
5, 9000
7, 4500
10, 0`;

const frequencies:RatesFrequency[]=[1,2,4,12];

function parseExposureCsv(raw:string):ExposureProfile{
 const rows=raw.split(/\r?\n/)
  .map((line,idx)=>({lineNum:idx+1,text:line.trim()}))
  .filter(row=>row.text.length>0);
 if(rows.length<2){
  throw Error('Exposure profile requires at least two time points.');
 }
 const candidateDelims=[',','\t',';'] as const;
 const detected=candidateDelims.filter(d=>rows[0].text.includes(d));
 if(detected.length!==1){
  throw Error(`Exposure line ${rows[0].lineNum} must use a single delimiter (comma, tab, or semicolon).`);
 }
 const delimiter=detected[0];
 const delimName=delimiter==='\t'?'tab':delimiter;
 const times:number[]=[];
 const expected_exposure:number[]=[];
 for(let i=0;i<rows.length;i++){
  const{lineNum,text}=rows[i];
  const otherDelims=candidateDelims.filter(d=>d!==delimiter&&text.includes(d));
  if(otherDelims.length>0){
   throw Error(`Exposure line ${lineNum} mixes delimiters or decimal commas; use "${delimName}" consistently with dot decimals.`);
  }
  const parts=text.split(delimiter).map(s=>s.trim());
  if(parts.length!==2||parts[0]===''||parts[1]===''){
   throw Error(`Exposure line ${lineNum} must contain exactly two "${delimName}"-separated fields.`);
  }
  const t=Number(parts[0]);
  const ee=Number(parts[1]);
  if(i===0&&(!Number.isFinite(t)||!Number.isFinite(ee))){
   continue; // header row
  }
  if(!Number.isFinite(t)||!Number.isFinite(ee)){
   throw Error(`Exposure line ${lineNum}: expected numeric years and expected_exposure.`);
  }
  if(t<0){
   throw Error(`Exposure line ${lineNum}: years must be nonnegative (${t}).`);
  }
  if(times.length>0&&t<=times[times.length-1]){
   throw Error(`Exposure line ${lineNum}: years (${t}) must be strictly increasing above ${times[times.length-1]}.`);
  }
  if(ee<0){
   throw Error(`Exposure line ${lineNum}: expected_exposure must be nonnegative (${ee}).`);
  }
  times.push(t);
  expected_exposure.push(ee);
 }
 if(times.length<2){
  throw Error('Exposure profile requires at least two time points.');
 }
 return{times,expected_exposure};
}

export function CreditView({
 inspector,
 wide,
 setWide,
 startSplitResize,
 onError,
 onBusy,
 analytics,
}:{
 inspector:boolean;
 wide:number;
 setWide:React.Dispatch<React.SetStateAction<number>>;
 startSplitResize:(x:number)=>void;
 onError:(msg:string)=>void;
 onBusy:(busy:boolean)=>void;
 analytics?:string[];
}){
 const [quotes,setQuotes]=useState<SpreadRow[]>(initialSpreads);
 const nextId=useRef(initialSpreads.length+1);
 const [rate,setRate]=useState(.04);
 const [recovery,setRecovery]=useState(.4);
 const [frequency,setFrequency]=useState<RatesFrequency>(4);
 const [includeCva,setIncludeCva]=useState(true);
 const [exposureCsv,setExposureCsv]=useState(defaultExposureCsv);
 const [result,setResult]=useState<CreditResult|null>(null);
 const [running,setRunning]=useState(false);
 const abortRef=useRef<AbortController|null>(null);

 const allowedAnalytics=new Set(analytics&&analytics.length?analytics:['hazard_bootstrap','cds','cva']);

 async function runCredit(){
  abortRef.current?.abort();
  const controller=new AbortController();
  abortRef.current=controller;
  onError('');
  let exposure:ExposureProfile|undefined;
  if(includeCva&&allowedAnalytics.has('cva')){
   try{
    exposure=parseExposureCsv(exposureCsv);
   }catch(err){
    setResult(null);
    onError(err instanceof Error?err.message:String(err));
    return;
   }
  }
  setRunning(true);
  onBusy(true);
  const payload:CreditRequest={
   rate,
   quotes:quotes.map(({maturity,spread})=>({maturity,spread})),
   recovery,
   frequency,
   ...(exposure?{exposure}:{}),
  };
  try{
   const res=await api<CreditResult>('credit/cds',payload,{signal:controller.signal});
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
  void runCredit();
  return()=>abortRef.current?.abort();
 },[]);

 function updateQuote(id:number,patch:Partial<SpreadQuote>){
  setQuotes(prev=>prev.map(row=>row.id===id?{...row,...patch}:row));
 }

 function addQuote(){
  const maxMat=quotes.reduce((acc,q)=>Math.max(acc,Number.isFinite(q.maturity)?q.maturity:0),0);
  const nextMat=Math.min(30,Math.max(.5,Math.round((maxMat+2)*2)/2));
  const id=nextId.current++;
  setQuotes(prev=>[...prev,{id,maturity:nextMat,spread:.0165}]);
 }

 function removeQuote(id:number){
  setQuotes(prev=>prev.length>1?prev.filter(row=>row.id!==id):prev);
 }

 const spreadColumns=useMemo<GridColumn<SpreadRow>[]>(()=>[
  {
   key:'maturity',label:'Maturity (y)',width:120,decimals:2,
   value:r=>r.maturity,
   render:(row,idx)=><input className="grid-input" type="number" step="any" min="0.1" max="30"
    aria-label={`CDS maturity ${idx+1}`} value={Number.isFinite(row.maturity)?row.maturity:''}
    onChange={e=>updateQuote(row.id,{maturity:e.target.valueAsNumber})}/>,
  },
  {
   key:'spread',label:'Par spread (decimal)',width:150,decimals:5,
   value:r=>r.spread,
   render:(row,idx)=><input className="grid-input" type="number" step="any" min="0.00001" max="0.5"
    aria-label={`CDS spread ${idx+1}`} value={Number.isFinite(row.spread)?row.spread:''}
    onChange={e=>updateQuote(row.id,{spread:e.target.valueAsNumber})}/>,
  },
  {
   key:'bps',label:'Spread (bp)',width:110,decimals:1,
   value:r=>Number.isFinite(r.spread)?r.spread*10000:null,
  },
  {
   key:'action',label:'Action',align:'left',width:90,
   value:()=>'',
   render:(row,idx)=><button type="button" className="grid-btn" aria-label={`Remove CDS quote ${idx+1}`}
    disabled={quotes.length<=1} onClick={()=>removeQuote(row.id)}>Remove</button>,
  },
 ],[quotes.length]);

 const hazardStep=useMemo(()=>{
  if(!result?.hazards.length)return{x:[] as number[],y:[] as number[]};
  const x:number[]=[];
  const y:number[]=[];
  let prev=0;
  for(const seg of result.hazards){
   x.push(prev,seg.until);
   y.push(seg.hazard*100,seg.hazard*100);
   prev=seg.until;
  }
  return{x,y};
 },[result]);

 return <div className="workspace" style={{'--inspector':inspector?wide+'px':'0px'} as React.CSSProperties}>
  <article>
   <div className="panels">
    <Panel title="CDS spread curve quotes" tag={`${quotes.length} pillars · R = ${num(recovery*100,1)}%`} wide>
     <DataGrid
      gridId="credit-spreads"
      caption="Editable CDS par spread quotes"
      rows={quotes}
      columns={spreadColumns}
      rowKey={r=>String(r.id)}
      rowLabel={(r,i)=>`${r.maturity}y CDS row ${i+1}`}
     />
     <div className="ext-bar">
      <button type="button" onClick={addQuote}>Add spread quote</button>
      <button type="button" className="primary" style={{width:'auto',marginTop:0}} disabled={running}
       onClick={()=>void runCredit()}>{running?'Bootstrapping…':'Run credit analytics'}</button>
     </div>
    </Panel>

    {result&&<>
     <Panel title="Piecewise-constant hazard curve" tag="bootstrapped λ(t)">
      <Chart
       data={[line(hazardStep.x,hazardStep.y,'Hazard rate (%)','#e3b46f')]}
       x="Maturity · years"
       y="Hazard rate · %"
       height={230}
      />
     </Panel>

     <Panel title="Survival probability curve" tag="Q(t) = exp(−∫ λ ds)">
      <Chart
       data={[line(result.survival.years,result.survival.probability.map(p=>p*100),'Survival probability (%)','#84a9ef')]}
       x="Maturity · years"
       y="Survival · %"
       height={230}
      />
     </Panel>

     <Panel title="CDS valuation legs & repricing" tag={`frequency ${frequency}× / yr`} wide>
      <div className="scroll"><table><thead><tr>
       <th>Maturity (y)</th><th>Quote (bp)</th><th>Protection leg</th><th>Risky annuity</th><th>Par spread (bp)</th><th>Abs diff (bp)</th>
      </tr></thead><tbody>
       {result.cds.map((row,i)=><tr key={i}>
        <td>{num(row.maturity,2)}</td>
        <td>{num(row.quote*10000,2)}</td>
        <td>{num(row.protection,6)}</td>
        <td>{num(row.risky_annuity,6)}</td>
        <td>{num(row.par_spread*10000,2)}</td>
        <td>{num(Math.abs(row.par_spread-row.quote)*10000,4)}</td>
       </tr>)}
      </tbody></table></div>
     </Panel>

     {result.cva&&<Panel title="Credit valuation adjustment (CVA)" tag={`Total CVA ${num(result.cva.cva,2)}`} wide>
      <div className="scroll"><table><thead><tr>
       <th>Interval</th><th>Segment CVA</th><th>Share of total (%)</th>
      </tr></thead><tbody>
       {result.cva.contributions.map((c,i)=><tr key={i}>
        <td>{`${num(c.start,2)}y – ${num(c.end,2)}y`}</td>
        <td>{num(c.cva,2)}</td>
        <td>{result.cva!.cva>0?num((c.cva/result.cva!.cva)*100,2):'0.00'}%</td>
       </tr>)}
      </tbody></table></div>
      <Chart
       data={[{
        type:'bar',
        name:'CVA contribution',
        x:result.cva.contributions.map(c=>`${num(c.start,1)}–${num(c.end,1)}y`),
        y:result.cva.contributions.map(c=>c.cva),
        marker:{color:'#84a9ef'},
       }]}
       x="Exposure interval"
       y="CVA contribution"
       height={210}
      />
      <p className="ext-note">Assumptions: {result.cva.assumptions}</p>
     </Panel>}

     <Panel title="Credit model conventions and limitations" wide>
      <p className="ext-note">{result.limitations}</p>
     </Panel>
    </>}
    <MathSpecPanel spec={creditMathSpec}/>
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

  {inspector&&<aside><div className="inspector-title">Credit inspector</div><form onSubmit={e=>{e.preventDefault();void runCredit()}}>
   <label>Risk-free rate<input type="number" required min="-0.05" max="0.3" step="any"
    value={Number.isFinite(rate)?rate:''} onChange={e=>setRate(e.target.valueAsNumber)}/></label>
   <label>Recovery rate<input type="number" required min="0.01" max="0.99" step="any"
    value={Number.isFinite(recovery)?recovery:''} onChange={e=>setRecovery(e.target.valueAsNumber)}/></label>
   <label>Premium frequency<select value={frequency} onChange={e=>setFrequency(Number(e.target.value) as RatesFrequency)}>
    {frequencies.map(f=><option key={f} value={f}>{f}</option>)}
   </select></label>

   {allowedAnalytics.has('cva')&&<fieldset><legend>CVA exposure profile</legend>
    <label className="ext-check">Compute CVA<input type="checkbox" checked={includeCva} onChange={e=>setIncludeCva(e.target.checked)}/></label>
    {includeCva&&<label style={{flexDirection:'column',alignItems:'stretch'}}>
     <span>Exposure CSV (years,expected_exposure)</span>
     <textarea className="ext-csv" aria-label="Exposure profile CSV" value={exposureCsv}
      onChange={e=>setExposureCsv(e.target.value)}/>
    </label>}
   </fieldset>}

   <button className="primary" type="submit" disabled={running}>{running?'Bootstrapping…':'Run credit analytics'}</button>
   <small>Edit CDS par spreads or paste an expected exposure CSV profile, then run.</small>
  </form>
  <details><summary>Inspector width</summary><input aria-label="Inspector width" type="range" min="210" max="420" value={wide} onChange={e=>setWide(+e.target.value)}/></details>
  </aside>}
 </div>;
}
