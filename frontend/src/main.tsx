import React,{useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {api,names,num,hestonSchemes,shouldUseJob,subscribeJob,TERMINAL_JOB_STATUSES,type CalibrationMethod,type CalibrationObjective,type HestonCalibrationSettings,type JobView,type MarketSnapshot,type MarketSnapshotSummary,type MCSensitivityMethod,type MCSensitivityPayoff,type MCSensitivitySettings,type ModelCatalog,type Module,type HestonInitial,type AmericanMonteCarlo,type Settings,type Result} from './types';
import {SobolInputs,sobolDefaults} from './SobolInputs';
import {MonitoringInputs} from './MonitoringInputs';
import {BasketInputs} from './BasketInputs';
import {MarketSnapshotPanel} from './MarketSnapshotPanel';
import {MathPanel} from './MathPanel';
import {ErrorBoundary} from './ErrorBoundary';
import {Views,Panel} from './views';
import {RatesView} from './RatesView';
import {FXView} from './FXView';
import {CreditView} from './CreditView';
import '@fontsource/inter/400.css';
import '@fontsource/inter/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import './style.css';

type Page=Module|'rates'|'fx'|'credit'|'experiments'|'benchmarks'|'methods';
const titles={...names,rates:'Rates & fixed income',fx:'FX options & deltas',credit:'Credit & CVA',experiments:'Research experiments',benchmarks:'Performance benchmarks',methods:'Mathematical documentation'};
const pageKeys=Object.keys(titles) as Page[];
const letters=['⌁','▥','▦','≋','Σ','◇','↘','⊞','∿','┤','⌃','⌒','⇄','⊘','▤','▥','§'];
const stressMatrixDefaults=[
 {name:'Equity selloff',spot_pct:-12,vol_points:8,rate_bps:-75},
 {name:'Rate repricing',spot_pct:-4,vol_points:3,rate_bps:125},
 {name:'Relief rally',spot_pct:9,vol_points:-3,rate_bps:50},
];
const stressFields=[
 {key:'spot_pct',label:'Spot move (%)',min:-99.99,max:100},
 {key:'vol_points',label:'Volatility move (points)',min:-100,max:100},
 {key:'rate_bps',label:'Rate move (bp)',min:-1500,max:1500},
] as const;
const assetNames=['SYN-A','SYN-B','SYN-C'];
const multiassetRiskDefaults:NonNullable<Settings['multiasset_risk']>={
 method:'sample',decay:.94,shrinkage:.1,positions:[
   {asset:0,strike:100,years:1,call:true,quantity:10},
   {asset:1,strike:88,years:.75,call:false,quantity:-6},
   {asset:2,strike:124,years:1.5,call:false,quantity:3},
 ],
};
const riskBacktestDefaults={window:126,observations:252,decay:.94};
const riskBacktestFields=[
 {key:'window',label:'Prior return window',min:60,max:252,step:1},
 {key:'observations',label:'Out-of-sample days',min:60,max:504,step:1},
 {key:'decay',label:'EWMA decay',min:.8,max:.999,step:'any'},
] as const;
const greekHedgeDefaults={
 near_strike_ratio:.99,far_strike_ratio:1.03,near_extension:.35,far_extension:1,
 stock_half_spread_bps:1,option_half_spread_bps:15,slippage_bps:2,option_limit:20,paths:4096,
};
const greekHedgeFields=[
 {key:'near_strike_ratio',label:'Near strike / liability strike',min:.5,max:1.5},
 {key:'far_strike_ratio',label:'Far strike / liability strike',min:.5,max:1.5},
 {key:'near_extension',label:'Near expiry extension (years)',min:.05,max:2},
 {key:'far_extension',label:'Far expiry extension (years)',min:.1,max:5},
 {key:'stock_half_spread_bps',label:'Stock half-spread (bp)',min:0,max:100},
 {key:'option_half_spread_bps',label:'Option half-spread (bp)',min:0,max:500},
 {key:'slippage_bps',label:'Slippage (bp)',min:0,max:100},
 {key:'option_limit',label:'Option units cap',min:.01,max:200},
 {key:'paths',label:'Study paths',min:128,max:4096},
] as const;
const hedgeComparisonDefaults={base_intervals:12,paths:8192};
const hedgeComparisonFields=[
 {key:'base_intervals',label:'Base rebalancing intervals',min:1,max:12},
 {key:'paths',label:'Comparison paths',min:128,max:16384},
] as const;
const sabrDefaults={beta:.5,initial_atm_scale:.24,initial_nu:.35,initial_rho:-.25};
const mcSensitivityDefaults:MCSensitivitySettings={method:'pathwise',payoff:'vanilla',paths:200000,bump:0.01};
const hestonCalibrationDefaults:HestonCalibrationSettings={objective:'price',method:'trf',starts:1,seed:0,holdout_every:0,max_evaluations:150};
const objectiveLabels:Record<CalibrationObjective,string>={price:'Price',vega:'Vega-weighted',implied_vol:'Implied vol'};
const methodLabels:Record<CalibrationMethod,string>={trf:'Trust region (TRF)',lm:'Levenberg–Marquardt',lbfgsb:'L-BFGS-B',nelder_mead:'Nelder–Mead'};
const sabrFields=[
 {key:'beta',label:'Fixed beta β',min:0,max:1},
 {key:'initial_atm_scale',label:'Initial ATM scale',min:.000001,max:5},
 {key:'initial_nu',label:'Initial vol of vol ν',min:0,max:5},
 {key:'initial_rho',label:'Initial correlation ρ',min:-.999,max:.999},
] as const;
type NumericKey={ [K in keyof Settings]-?:Settings[K] extends number?K:never }[keyof Settings];
const fields:Partial<Record<NumericKey,string>>={spot:'Spot (USD)',strike:'Strike (USD)',years:'Maturity (years)',rate:'Risk-free rate',dividend:'Dividend yield',vol:'BSM volatility',kappa:'Mean reversion κ',theta:'Long-run variance θ',xi:'Vol of vol ξ',rho:'Correlation ρ',v0:'Initial variance v₀',seed:'Random seed',steps:'Time steps',paths:'Pricing paths',confidence:'Confidence level',physical_vol:'Scenario volatility',days:'Horizon (days)',shock:'Spot shock',vol_shock:'Volatility shock',costs:'Costs (bp)'};
const common:NumericKey[]=['spot','strike','years','rate','dividend','vol'];
const hedgeComparisonControls:NumericKey[]=[...common,'costs','confidence','seed'];
const primaryWorkbenchFields:NumericKey[]=['spot','strike',...(['kappa','theta','xi','rho','v0'] as const)];
const hp:NumericKey[]=['kappa','theta','xi','rho','v0'];
const multiassetRiskControls:NumericKey[]=['rate','confidence','days','seed'];
const stressMatrixControls:NumericKey[]=['spot','rate','dividend','vol'];
const riskBacktestControls:NumericKey[]=['spot','rate','dividend','vol','physical_vol','confidence','seed'];
const greekHedgeControls:NumericKey[]=[...common.filter(key=>key!=='vol'),...hp,'steps','confidence','seed'];
const controls:Record<Module,NumericKey[]>={workbench:[...common,...hp,'seed','steps','paths'],pricing:[...common,'seed','paths'],calibration:hp,surface:['spot','rate','dividend',...hp],risk:['spot','rate','dividend','vol','physical_vol','confidence','days','seed'],scenario:['spot','vol','shock','vol_shock'],hedging:[...common,'physical_vol','steps','costs','seed'],basket:['strike','years','rate','paths','seed'],asian:[...common,'seed'],barrier:[...common,'paths','seed'],lookback:[...common,'paths','seed']};
const americanMonteCarloDefaults:AmericanMonteCarlo={steps:50,training_paths:32768,valuation_paths:65536};
const americanMonteCarloFields=[
 {key:'steps',label:'Exercise intervals',min:2,max:128},
 {key:'training_paths',label:'Training paths',min:1024,max:65536},
 {key:'valuation_paths',label:'Valuation paths',min:1024,max:1000000},
] as const;
const jumpFields=[
 {key:'jump_intensity',label:'Jumps per year',value:.6,min:0,max:50},
 {key:'mean_log_jump',label:'Mean log jump',value:-.12,min:-1.5,max:1.5},
 {key:'jump_vol',label:'Jump volatility',value:.25,min:0,max:1},
] as const;
function readLayout(){try{return JSON.parse(localStorage.getItem('derivws.layout.v1')||'{}')}catch{return {}}}
function exportJSON(bundle:Result){const url=URL.createObjectURL(new Blob([JSON.stringify(bundle,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='derivws-'+bundle.spec.module+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function App(){
 const [page,setPage]=useState<Page>(()=>pageKeys.includes(readLayout().page)?readLayout().page:'workbench');
 const [inspector,setInspector]=useState(()=>readLayout().inspector!==false);
 const [wide,setWide]=useState<number>(()=>{const w=Number(readLayout().width);return Number.isFinite(w)?Math.min(420,Math.max(210,w)):250});
 const [reducedMotion,setReducedMotion]=useState(()=>readLayout().reducedMotion===true);
 const [settings,setSettings]=useState<Settings>();const [bundle,setBundle]=useState<Result>();
 const [busy,setBusy]=useState(true);const [error,setError]=useState('');const [notice,setNotice]=useState('');
 const [palette,setPalette]=useState(false);const [query,setQuery]=useState('');
 const [paletteIdx,setPaletteIdx]=useState(0);
 const [history,setHistory]=useState<{id:string;module:Module;created:string}[]>([]);
 const [bench,setBench]=useState<{engine:string;rows:{workload:string;count:number;engine?:string;workers?:number;median_ms:number}[]}>();
 const [activeJob,setActiveJob]=useState<JobView|null>(null);
 const [health,setHealth]=useState<{engine:string;version:string;ok:boolean}>({engine:'Local research',version:'',ok:true});
 const [models,setModels]=useState<ModelCatalog|null>(null);
 const [snapshots,setSnapshots]=useState<MarketSnapshotSummary[]>([]);
 const [selectedSnapshotId,setSelectedSnapshotId]=useState<string|null>(null);
 const [selectedSnapshotDetail,setSelectedSnapshotDetail]=useState<MarketSnapshot|null>(null);
 const serial=useRef(0);
 const replay=useRef<Result|null>(null);
 const syncAbort=useRef<AbortController|null>(null);
 const jobUnsub=useRef<(()=>void)|null>(null);
 const activeJobRef=useRef<JobView|null>(null);
 const lastFocusRef=useRef<HTMLElement|null>(null);
 const paletteBtnRef=useRef<HTMLButtonElement>(null);
 activeJobRef.current=activeJob;
 const modulePage=page in names;
 const inspectorPage=modulePage||page==='rates'||page==='fx'||page==='credit';
 const americanPricing=page==='pricing' && settings?.exercise_style==='american';

 function cleanupInFlight(cancelJobRemote:boolean){
  if(syncAbort.current){
   syncAbort.current.abort();
   syncAbort.current=null;
  }
  if(jobUnsub.current){
   jobUnsub.current();
   jobUnsub.current=null;
  }
  const prevJob=activeJobRef.current;
  if(cancelJobRemote&&prevJob&&!TERMINAL_JOB_STATUSES.has(prevJob.status)){
   void api<JobView>('jobs/'+encodeURIComponent(prevJob.id),undefined,{method:'DELETE'}).catch(()=>{});
  }
  setActiveJob(null);
 }

 async function cancelCalculation(){
  const job=activeJobRef.current;
  if(job&&!TERMINAL_JOB_STATUSES.has(job.status)){
   setActiveJob({...job,status:'cancelling'});
   try{
    const updated=await api<JobView>('jobs/'+encodeURIComponent(job.id),undefined,{method:'DELETE'});
    if(TERMINAL_JOB_STATUSES.has(updated.status)){
     jobUnsub.current?.();
     jobUnsub.current=null;
     setActiveJob(null);
     setBusy(false);
     setNotice('Calculation cancelled');
    }else{
     setActiveJob(updated);
    }
   }catch(e){
    setError(String(e));
   }
   return;
  }
  if(syncAbort.current){
   serial.current++;
   syncAbort.current.abort();
   syncAbort.current=null;
   setBusy(false);
   setNotice('Calculation cancelled');
  }
 }

 async function compute(p:Module,s:Settings,snapshotOverride?:string|null){
 const saved=replay.current;
 replay.current=null;
 cleanupInFlight(true);
 const id=++serial.current;setBusy(true);setError('');setNotice('');
 const marketId=p==='calibration'&&!s.sabr_calibration?(snapshotOverride!==undefined?snapshotOverride:selectedSnapshotId):null;
 const effectiveSettings=p==='pricing'&&s.exercise_style==='american'&&s.mc_sensitivities?{...s,mc_sensitivities:null}:s;
 const runBody={module:p,settings:effectiveSettings,...(marketId?{market_snapshot_id:marketId}:{})};
 const useJob=!saved&&shouldUseJob(p,effectiveSettings);
 if(useJob){
  const controller=new AbortController();
  syncAbort.current=controller;
  try{
   const job=await api<JobView>('jobs',runBody,{signal:controller.signal});
   if(id!==serial.current)return;
   syncAbort.current=null;
   setActiveJob(job);
   const finishJob=(finalJob:JobView)=>{
    if(id!==serial.current)return;
    jobUnsub.current=null;
    setActiveJob(null);
    setBusy(false);
    if(finalJob.status==='succeeded'&&finalJob.payload){
     const b=finalJob.payload;
     setBundle(b);
     setSettings(current=>current===s?b.spec.settings:current);
     setHealth(h=>({...h,ok:true}));
    }else if(finalJob.status==='cancelled'){
     setNotice('Calculation cancelled');
    }else{
     setError(finalJob.error||'Calculation failed');
    }
   };
   if(TERMINAL_JOB_STATUSES.has(job.status)){
    finishJob(job);
    return;
   }
   jobUnsub.current=subscribeJob(
    job.id,
    updated=>{if(id===serial.current)setActiveJob(updated)},
    finishJob,
    message=>{
     if(id!==serial.current)return;
     jobUnsub.current=null;
     setActiveJob(null);
     setBusy(false);
     setError(message);
    },
   );
  }catch(e){
   if(controller.signal.aborted||id!==serial.current)return;
   setActiveJob(null);
   setError(String(e));
   setBusy(false);
  }
  return;
 }
 const controller=new AbortController();
 syncAbort.current=controller;
 try{const b=await api<Result>('run',runBody,{signal:controller.signal});if(id===serial.current){
   syncAbort.current=null;
   setBundle(b);
   setHealth(h=>({...h,ok:true}));
   setSettings(current=>current===s?b.spec.settings:current);
   if(saved){
     const same=JSON.stringify(saved.result)===JSON.stringify(b.result);
     setNotice('Replay · saved '+saved.version+' · current '+b.version+
       (same?' · Numerical output matches':' · Output differs from the saved run. The original remains stored.'));
   }
 }}
 catch(e){if(!controller.signal.aborted&&id===serial.current)setError(String(e))}
 finally{if(!controller.signal.aborted&&id===serial.current){syncAbort.current=null;setBusy(false)}}}
 useEffect(()=>{
  const controller=new AbortController();
  api<{engine:string;version:string}>('health',undefined,{signal:controller.signal})
   .then(h=>setHealth({engine:h.engine,version:h.version,ok:true}))
   .catch(()=>{if(!controller.signal.aborted)setHealth(h=>({...h,ok:false}))});
  api<ModelCatalog>('models',undefined,{signal:controller.signal})
   .then(m=>setModels(m))
   .catch(()=>{});
  api<MarketSnapshotSummary[]>('market-snapshots',undefined,{signal:controller.signal})
   .then(list=>setSnapshots(list))
   .catch(()=>{});
  api<{settings:Settings}>('snapshot',undefined,{signal:controller.signal})
   .then(d=>setSettings(d.settings))
   .catch(e=>{if(!controller.signal.aborted){setError(String(e));setBusy(false)}});
  return()=>{controller.abort();cleanupInFlight(false)};
 },[]);
 useEffect(()=>{
  if(!selectedSnapshotId){setSelectedSnapshotDetail(null);return}
  const controller=new AbortController();
  api<MarketSnapshot>('market-snapshots/'+encodeURIComponent(selectedSnapshotId),undefined,{signal:controller.signal})
   .then(detail=>{if(!controller.signal.aborted)setSelectedSnapshotDetail(detail)})
   .catch(e=>{if(!controller.signal.aborted)setError(String(e))});
  return()=>controller.abort();
 },[selectedSnapshotId]);
 const ready=!!settings;
 useEffect(()=>{if(!settings)return;setNotice('');setError('');
 if(modulePage){void compute(page as Module,settings);return}
 cleanupInFlight(true);
 const id=++serial.current;setBusy(true);
 const controller=new AbortController();
 syncAbort.current=controller;
 const request=page==='experiments'?api<typeof history>('experiments',undefined,{signal:controller.signal}).then(r=>{if(id===serial.current)setHistory(r)}):page==='benchmarks'?api<NonNullable<typeof bench>>('benchmarks',undefined,{signal:controller.signal}).then(r=>{if(id===serial.current)setBench(r)}):Promise.resolve();
 request.catch(e=>{if(!controller.signal.aborted&&id===serial.current)setError(String(e))}).finally(()=>{if(!controller.signal.aborted&&id===serial.current){syncAbort.current=null;setBusy(false)}})
 },[page,ready]);
 function saveLayout(nextPage=page,nextInspector=inspector,nextWide=wide,nextReduced=reducedMotion){
  try{
   localStorage.setItem('derivws.layout.v1',JSON.stringify({page:nextPage,inspector:nextInspector,width:nextWide,reducedMotion:nextReduced}));
   setNotice('Workspace layout saved');
  }catch{
   setError('Unable to persist workspace layout');
  }
 }
 function resetLayout(){
  setPage('workbench');
  setInspector(true);
  setWide(250);
  setReducedMotion(false);
  try{localStorage.removeItem('derivws.layout.v1')}catch{}
  setNotice('Workspace layout reset');
  closePalette();
 }
 function openPalette(){
  lastFocusRef.current=document.activeElement as HTMLElement|null;
  setPaletteIdx(0);
  setPalette(true);
 }
 function closePalette(){
  setPalette(false);
  window.setTimeout(()=>{
   const target=lastFocusRef.current??paletteBtnRef.current;
   target?.focus();
  },0);
 }
 function startSplitResize(startX:number){
  const initial=wide;
  const onMove=(e:MouseEvent)=>{
   const next=Math.min(420,Math.max(210,Math.round(initial+(startX-e.clientX))));
   setWide(next);
  };
  const onUp=()=>{
   window.removeEventListener('mousemove',onMove);
   window.removeEventListener('mouseup',onUp);
  };
  window.addEventListener('mousemove',onMove);
  window.addEventListener('mouseup',onUp);
 }
 useEffect(()=>{
  const listener=(e:KeyboardEvent)=>{
   if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){
    e.preventDefault();
    if(palette)closePalette();else openPalette();
    return;
   }
   if(e.key==='Escape'&&palette){
    e.preventDefault();
    closePalette();
    return;
   }
   const tag=(e.target as HTMLElement|null)?.tagName;
   if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT')return;
   if(e.altKey&&e.key.toLowerCase()==='i'){
    e.preventDefault();
    setInspector(v=>!v);
   }else if(e.altKey&&e.key.toLowerCase()==='s'){
    e.preventDefault();
    saveLayout();
   }
  };
  window.addEventListener('keydown',listener);
  return()=>window.removeEventListener('keydown',listener);
 },[palette,page,inspector,wide,reducedMotion]);
 const set=<K extends keyof Settings>(k:K,v:Settings[K])=>setSettings(s=>s?{...s,[k]:v}:s);
 const fft=page==='pricing'&&!americanPricing?settings?.fft:null;
 const mcSens=page==='pricing'&&!americanPricing?settings?.mc_sensitivities:null;
 const mertonWorkbench=page==='workbench'&&settings?.model==='Merton';
 const workbenchFields:NumericKey[]=mertonWorkbench?['spot','strike','vol']:primaryWorkbenchFields;
 const asian=page==='asian'?settings?.asian:null;
 const barrier=page==='barrier'?settings?.barrier:null;
 const lookback=page==='lookback'?settings?.lookback:null;
 const stressMatrix=page==='scenario'?settings?.stress_matrix:null;
 const multiassetRisk=page==='risk'?settings?.multiasset_risk:null;
 const riskBacktest=page==='risk'?settings?.risk_backtest:null;
 const greekHedge=page==='hedging'?settings?.greek_hedge:null;
 const hedgeComparison=page==='hedging'?settings?.hedge_comparison:null;
 const ssvi=page==='surface'?settings?.ssvi_quotes:null;
 const sabr=page==='calibration'?settings?.sabr_calibration:null;
 const hestonCal=page==='calibration'&&!sabr?(settings?.heston_calibration??hestonCalibrationDefaults):null;
 const americanMC=americanPricing?settings?.american_mc:null;
 const current=bundle?.spec.module===page?bundle:undefined;
 const snapshotId=current&&'snapshot' in current.result&&current.result.snapshot&&!(page==='calibration'&&!sabr&&!selectedSnapshotId)
   ?current.result.snapshot:settings?.snapshot??'SYN-EQ-01';
 const activeCalibrationSnapshot=page==='calibration'&&!sabr?selectedSnapshotDetail:null;
 const provenanceLabel=activeCalibrationSnapshot
   ?activeCalibrationSnapshot.provenance
   :(page==='calibration'&&!sabr)?'Synthetic simulation data':(current&&'provenance' in current.result&&current.result.provenance)?current.result.provenance:'Synthetic simulation data';
 const displaySnapshotId=activeCalibrationSnapshot?`${activeCalibrationSnapshot.symbol} · ${activeCalibrationSnapshot.id.slice(0,12)}`:snapshotId;
 const dirty=!!current && (JSON.stringify(settings)!==JSON.stringify(current.spec.settings)||(page==='calibration'&&!sabr&&(selectedSnapshotId??null)!==(current.spec.market_snapshot_id??null)));
 function nav(p:Page){setPage(p);setPalette(false);setQuery('')}
 async function save(){if(!current)return;try{const v=await api<{id:string}>('experiments',current.spec);setNotice('Saved experiment '+v.id.slice(0,8))}catch(e){setError(String(e))}}
 async function restore(uid:string){
   cleanupInFlight(true);
   const id=++serial.current;
   const controller=new AbortController();
   syncAbort.current=controller;
   try{
     const saved=await api<Result>('experiments/'+uid,undefined,{signal:controller.signal});
     if(id!==serial.current)return;
     syncAbort.current=null;
     replay.current=saved;
     setSelectedSnapshotId(saved.spec.market_snapshot_id??null);
     setSettings(saved.spec.settings.exercise_style==='american'&&saved.spec.settings.mc_sensitivities?{...saved.spec.settings,mc_sensitivities:null}:saved.spec.settings);
     setBundle(undefined);
     nav(saved.spec.module);
   }catch(e){if(!controller.signal.aborted&&id===serial.current)setError(String(e))}
 }
 const simulationModels=models?.simulation??['Heston','GBM','Merton'];
 const fftModels=models?.european_fft??['BSM','Heston','Merton'];
 const exerciseStyles=models?.exercise_styles??['european','american'];
 const calibrationModels=models?.calibration.map(item=>item.model)??['Heston','SABR'];
 const hestonCatalog=models?.calibration.find(item=>item.model==='Heston');
 const calibrationObjectives=(hestonCatalog?.objectives??['price','vega','implied_vol']) as CalibrationObjective[];
 const calibrationMethods=(hestonCatalog?.optimizers??['trf','lm','lbfgsb','nelder_mead']) as CalibrationMethod[];
 const ratesCatalog=models?.extensions?.find(item=>item.name==='rates');
 const fxCatalog=models?.extensions?.find(item=>item.name==='fx');
 const creditCatalog=models?.extensions?.find(item=>item.name==='credit');
 const activeExtNames=models?.extensions?new Set<string>(models.extensions.map(e=>e.name)):null;
 const visiblePages=pageKeys.filter(p=>!activeExtNames||(p!=='rates'&&p!=='fx'&&p!=='credit')||activeExtNames.has(p));
 const extMeta=page==='rates'?{label:'Rates & fixed income',endpoint:ratesCatalog?.endpoint??'/api/rates/curve'}
  :page==='fx'?{label:'FX options & deltas',endpoint:fxCatalog?.endpoint??'/api/fx/options'}
  :page==='credit'?{label:'Credit & CVA',endpoint:creditCatalog?.endpoint??'/api/credit/cds'}:null;
 const groups=visiblePages.filter(p=>titles[p].toLowerCase().includes(query.toLowerCase()));
 return <div className={page==='workbench'?'app terminal':'app'} data-reduced-motion={reducedMotion?'true':'false'}><a className="skip-link" href="#main-workspace">Skip to workspace</a><header className="command"><div className="brand"><i className="mark">∿</i> DERIVATIVES <b>WORKSTATION</b></div><span className="divider"/><div className="spacer"/><span className="context">{page==='workbench'?'RESEARCH / 01':titles[page]}</span><div className={busy?'job-pill running':'job-pill idle'} role="status" aria-live="polite"><span className={busy?'dot running':'dot'}/><span>{activeJob?`${names[activeJob.module]} · ${activeJob.status}`:busy?`${modulePage?names[page as Module]:titles[page]} · running`:'Ready'}</span>{busy&&<button type="button" className="cancel-btn" onClick={()=>void cancelCalculation()} disabled={activeJob?.status==='cancelling'} aria-label="Cancel calculation">{activeJob?.status==='cancelling'?'Cancelling…':'Cancel'}</button>}</div><button ref={paletteBtnRef} onClick={openPalette}>Find workspace <kbd>Ctrl K</kbd></button><button onClick={()=>saveLayout()}>Save layout</button></header>
 <div className="shell"><nav aria-label="Workspaces">{visiblePages.map(p=><button key={p} aria-label={titles[p]} title={titles[p]} aria-current={p===page?'page':undefined} onClick={()=>nav(p)}>{letters[pageKeys.indexOf(p)]}</button>)}</nav>
 <main id="main-workspace" tabIndex={-1}><div className="title"><h1>{titles[page]}</h1>{inspectorPage&&<button aria-expanded={inspector} onClick={()=>setInspector(!inspector)}>{inspector?'Hide':'Show'} inspector</button>}</div>
 <div className="metadata"><span className="dot"/> {extMeta?extMeta.label:provenanceLabel} <span>·</span> {extMeta?extMeta.endpoint:displaySnapshotId}{!extMeta&&(snapshotId.startsWith('SYN-SSVI-')?<><span>·</span> Forward moneyness</>:<><span>·</span> {activeCalibrationSnapshot?.currency??'USD'}</>)}</div>
 {error&&<div role="alert" className="error">{error}</div>}{notice&&<div role="status" className="notice">{notice}</div>}
 {page==='rates'&&<ErrorBoundary onReset={()=>setPage('workbench')}><RatesView
  inspector={inspector}
  wide={wide}
  setWide={setWide}
  startSplitResize={startSplitResize}
  onError={setError}
  onBusy={setBusy}
  instruments={ratesCatalog?.instruments}
  analytics={ratesCatalog?.analytics}
  capModels={ratesCatalog?.cap_models}
 /></ErrorBoundary>}
 {page==='fx'&&<ErrorBoundary onReset={()=>setPage('workbench')}><FXView
  inspector={inspector}
  wide={wide}
  setWide={setWide}
  startSplitResize={startSplitResize}
  onError={setError}
  onBusy={setBusy}
  conventions={fxCatalog?.conventions}
 /></ErrorBoundary>}
 {page==='credit'&&<ErrorBoundary onReset={()=>setPage('workbench')}><CreditView
  inspector={inspector}
  wide={wide}
  setWide={setWide}
  startSplitResize={startSplitResize}
  onError={setError}
  onBusy={setBusy}
  analytics={creditCatalog?.analytics}
 /></ErrorBoundary>}
 {modulePage&&<div className="workspace" style={{'--inspector':inspector?wide+'px':'0px'} as React.CSSProperties}><article>
 {page==='calibration'&&!sabr&&<div className="panels market-section"><Panel wide title="Market snapshot & CSV import" tag={selectedSnapshotDetail?selectedSnapshotDetail.provenance:'Synthetic simulation data'}>
  <MarketSnapshotPanel
   snapshots={snapshots}
   selectedId={selectedSnapshotId}
   selectedDetail={selectedSnapshotDetail}
   onSelect={id=>setSelectedSnapshotId(id)}
   onImported={created=>{
    setSnapshots(prev=>[created,...prev.filter(item=>item.id!==created.id)]);
    setSelectedSnapshotId(created.id);
    setSelectedSnapshotDetail(created);
   }}
   onNotice={msg=>setNotice(msg)}
   onError={msg=>setError(msg)}
  />
 </Panel></div>}
 {current&&<ErrorBoundary onReset={()=>setPage('workbench')}><div className="panels"><Views bundle={current}/><MathPanel module={current.spec.module} settings={current.spec.settings}/></div><div className="actions"><button onClick={save} disabled={busy||dirty}>Save experiment</button><button onClick={()=>exportJSON(current)}>Export result</button></div></ErrorBoundary>}
 {!current&&<p role="status">{busy?'Calculating research output…':'No result available.'}</p>}</article>
 {inspector&&settings&&<div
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
 {inspector&&settings&&<aside><div className="inspector-title">Model inspector</div><form onSubmit={e=>{e.preventDefault();void compute(page as Module,settings)}}>
 {page==='workbench'&&<label>Simulation model<select value={settings.model} onChange={e=>set('model',e.target.value as Settings['model'])}>{simulationModels.map(m=><option key={m} value={m}>{m}</option>)}</select></label>}
 {page==='workbench'&&settings.model==='Heston'&&<label>Heston scheme
   <select value={settings.heston_scheme??'full_truncation'}
     onChange={e=>set('heston_scheme',e.target.value==='qe_m'?'qe_m':'full_truncation')}>
     <option value="full_truncation">Full trunc.</option>
     <option value="qe_m">QE-M</option>
   </select>
 </label>}
 {page==='pricing'&&<label>Exercise style<select value={settings.exercise_style??'european'} onChange={e=>{
   const style=e.target.value==='american'?'american':'european';
   setSettings(current=>current?{...current,exercise_style:style,...(style==='american'?{mc_sensitivities:null}:{})}:current);
 }}>{exerciseStyles.map(style=><option key={style} value={style}>{style==='american'?'American':'European'}</option>)}</select></label>}
 {['workbench','pricing','hedging','basket','asian','barrier','lookback'].includes(page)&&<label>{page==='pricing'||page==='basket'||page==='asian'||page==='barrier'||page==='lookback'?'Option type':'European option'}<select value={settings.call?'Call':'Put'} onChange={e=>{
   const call=e.target.value==='Call';
   setSettings(current=>{
     if(!current||current.call===call)return current;
     if(!current.lookback)return {...current,call};
     return {...current,call,lookback:{...current.lookback,prior_extremum:null}};
   });
 }}><option>Call</option><option>Put</option></select></label>}
 {page==='scenario'&&<label>Scenario study<select value={stressMatrix?'matrix':'single'}
   onChange={e=>set('stress_matrix',e.target.value==='matrix'?stressMatrixDefaults:null)}>
   <option value="single">Single</option><option value="matrix">Matrix</option>
 </select></label>}
 {stressMatrix&&<fieldset><legend>Hypothetical scenarios</legend>
   {stressMatrix.map((row,index)=><div className="position" key={index}>
     <label>Scenario name<input required aria-label={'Scenario name '+(index+1)} maxLength={36}
       value={row.name} onChange={e=>set('stress_matrix',stressMatrix.map((v,i)=>i===index?{...v,name:e.target.value}:v))}/></label>
     {stressFields.map(({key,label,min,max})=><label key={key}>{label}<input required type="number" step="any"
       aria-label={label+' '+(index+1)} min={min} max={max} value={Number.isFinite(row[key])?row[key]:''}
       onChange={e=>set('stress_matrix',stressMatrix.map((v,i)=>i===index?{...v,[key]:e.target.valueAsNumber}:v))}/></label>)}
     <button type="button" disabled={stressMatrix.length===1}
       onClick={()=>set('stress_matrix',stressMatrix.filter((_,i)=>i!==index))}>Remove scenario</button>
   </div>)}
   <button type="button" disabled={stressMatrix.length===8} onClick={()=>{
     let suffix=stressMatrix.length+1;
     while(stressMatrix.some(row=>row.name.trim()==='Scenario '+suffix))suffix++;
     set('stress_matrix',[...stressMatrix,{name:'Scenario '+suffix,spot_pct:0,vol_points:0,rate_bps:0}]);
   }}>Add scenario</button>
 </fieldset>}
 {page==='risk'&&<label>Risk study<select value={multiassetRisk?'correlated':riskBacktest?'backtest':'snapshot'}
   onChange={e=>{
     const study=e.target.value;
     setSettings(current=>current?{...current,multiasset_risk:study==='correlated'?multiassetRiskDefaults:null,
       risk_backtest:study==='backtest'?riskBacktestDefaults:null}:current);
   }}>
   <option value="snapshot">Snapshot</option><option value="backtest">Backtest</option>
   <option value="correlated">Assets</option>
 </select></label>}
 {multiassetRisk&&<fieldset><legend>Covariance settings</legend>
   <label>Estimator<select value={multiassetRisk.method}
     onChange={e=>set('multiasset_risk',{...multiassetRisk,method:e.target.value==='ewma'?'ewma':'sample'})}>
     <option value="sample">Sample</option><option value="ewma">EWMA</option>
   </select></label>
   <label>Diagonal shrinkage<input required type="number" min="0" max="1" step="any"
     value={Number.isFinite(multiassetRisk.shrinkage)?multiassetRisk.shrinkage:''}
     onChange={e=>set('multiasset_risk',{...multiassetRisk,shrinkage:e.target.valueAsNumber})}/></label>
   {multiassetRisk.method==='ewma'&&<label>EWMA decay<input required type="number" min=".8" max=".999" step="any"
     value={Number.isFinite(multiassetRisk.decay)?multiassetRisk.decay:''}
     onChange={e=>set('multiasset_risk',{...multiassetRisk,decay:e.target.valueAsNumber})}/></label>}
 </fieldset>}
 {multiassetRisk&&<fieldset><legend>Multi-asset options</legend>
   {multiassetRisk.positions.map((position,i)=><div className="position" key={i}>
     <label>Underlying<select aria-label={'Risk underlying '+(i+1)} value={position.asset}
       onChange={e=>set('multiasset_risk',{...multiassetRisk,positions:multiassetRisk.positions.map((v,j)=>j===i?{...v,asset:+e.target.value}:v)})}>
       {assetNames.map((name,n)=><option key={name} value={n}>{name}</option>)}
     </select></label>
     <label>Option<select value={position.call?'Call':'Put'}
       onChange={e=>set('multiasset_risk',{...multiassetRisk,positions:multiassetRisk.positions.map((v,j)=>j===i?{...v,call:e.target.value==='Call'}:v)})}>
       <option>Call</option><option>Put</option>
     </select></label>
     {(['strike','years','quantity'] as const).map(key=><label key={key}>{key}<input required type="number" step="any"
       value={Number.isFinite(position[key])?position[key]:''}
       onChange={e=>set('multiasset_risk',{...multiassetRisk,positions:multiassetRisk.positions.map((v,j)=>j===i?{...v,[key]:e.target.valueAsNumber}:v)})}/>
     </label>)}
     <button type="button" disabled={multiassetRisk.positions.length===1} onClick={()=>set('multiasset_risk',
       {...multiassetRisk,positions:multiassetRisk.positions.filter((_,j)=>j!==i)})}>Remove option</button>
   </div>)}
   <button type="button" disabled={multiassetRisk.positions.length===30} onClick={()=>set('multiasset_risk',
     {...multiassetRisk,positions:[...multiassetRisk.positions,{asset:0,strike:100,years:1,call:true,quantity:1}]})}>Add option</button>
 </fieldset>}
 {riskBacktest&&<fieldset><legend>Walk-forward settings</legend>
   {riskBacktestFields.map(({key,label,min,max,step})=><label key={key}>{label}<input type="number" required
     min={min} max={max} step={step} value={Number.isFinite(riskBacktest[key])?riskBacktest[key]:''}
     onChange={e=>set('risk_backtest',{...riskBacktest,[key]:e.target.valueAsNumber})}/></label>)}
 </fieldset>}
 {page==='hedging'&&<label>Hedging study<select value={greekHedge?'greeks':hedgeComparison?'comparison':'standard'}
   onChange={e=>{
     const study=e.target.value;
     setSettings(current=>current?{...current,
       greek_hedge:study==='greeks'?greekHedgeDefaults:null,
       hedge_comparison:study==='comparison'?hedgeComparisonDefaults:null,
     }:current);
   }}>
   <option value="standard">GBM delta</option><option value="comparison">Paired delta</option>
   <option value="greeks">Options</option>
 </select></label>}
 {greekHedge&&<fieldset><legend>Option hedge execution</legend>
   {greekHedgeFields.map(({key,label,min,max})=><label key={key}>{label}<input type="number" required
     min={min} max={max} step={key==='paths'?'1':'any'} value={Number.isFinite(greekHedge[key])?greekHedge[key]:''}
     onChange={e=>set('greek_hedge',{...greekHedge,[key]:e.target.valueAsNumber})}/></label>)}
 </fieldset>}
 {hedgeComparison&&<fieldset><legend>Paired study</legend>
   {hedgeComparisonFields.map(({key,label,min,max})=><label key={key}>{label}<input type="number"
     required min={min} max={max} step="1" value={Number.isFinite(hedgeComparison[key])?hedgeComparison[key]:''}
     onChange={e=>set('hedge_comparison',{...hedgeComparison,[key]:e.target.valueAsNumber})}/></label>)}
   <small>Shared paths at base, 4× and 16× intervals.</small>
 </fieldset>}
 {page==='surface'&&<label>Surface model<select value={ssvi?'ssvi':'heston'}
   onChange={e=>set('ssvi_quotes',e.target.value==='ssvi'?'reference':null)}>
   <option value="heston">Heston</option><option value="ssvi">SSVI</option>
 </select></label>}
 {ssvi&&<label>Synthetic quote set<select value={ssvi}
   onChange={e=>set('ssvi_quotes',e.target.value==='distorted'?'distorted':'reference')}>
   <option value="reference">Reference</option><option value="distorted">Distorted</option>
 </select></label>}
 {page==='calibration'&&<label>Calibration model<select value={sabr?'sabr':'heston'}
   onChange={e=>set('sabr_calibration',e.target.value==='sabr'?sabrDefaults:null)}>
   {calibrationModels.map(m=><option key={m} value={m.toLowerCase()}>{m}</option>)}
 </select></label>}
 {hestonCal&&<fieldset><legend>Optimizer &amp; validation</legend>
   <label>Objective<select value={hestonCal.objective}
     onChange={e=>set('heston_calibration',{...hestonCal,objective:e.target.value as CalibrationObjective})}>
     {calibrationObjectives.map(obj=><option key={obj} value={obj}>{objectiveLabels[obj]??obj}</option>)}
   </select></label>
   <label>Optimizer<select value={hestonCal.method}
     onChange={e=>set('heston_calibration',{...hestonCal,method:e.target.value as CalibrationMethod})}>
     {calibrationMethods.map(m=><option key={m} value={m}>{methodLabels[m]??m}</option>)}
   </select></label>
   <label>Multi-start count<input type="number" required min="1" max="16" step="1"
     value={Number.isFinite(hestonCal.starts)?hestonCal.starts:''}
     onChange={e=>set('heston_calibration',{...hestonCal,starts:e.target.valueAsNumber})}/></label>
   <label>Start seed<input type="number" required min="0" max="2147483647" step="1"
     value={Number.isFinite(hestonCal.seed)?hestonCal.seed:''}
     onChange={e=>set('heston_calibration',{...hestonCal,seed:e.target.valueAsNumber})}/></label>
   <label>Holdout every<input type="number" required min="0" max="10" step="1"
     value={Number.isFinite(hestonCal.holdout_every)?hestonCal.holdout_every:''}
     onChange={e=>set('heston_calibration',{...hestonCal,holdout_every:e.target.valueAsNumber})}/></label>
   <label>Max evaluations<input type="number" required min="20" max="2000" step="1"
     value={Number.isFinite(hestonCal.max_evaluations)?hestonCal.max_evaluations:''}
     onChange={e=>set('heston_calibration',{...hestonCal,max_evaluations:e.target.valueAsNumber})}/></label>
   {(hestonCal.method==='lbfgsb'||hestonCal.method==='nelder_mead')&&hestonCal.max_evaluations<600&&<small>L-BFGS-B and Nelder–Mead typically require ≥ 600 evaluations.</small>}
 </fieldset>}
 {page==='calibration'&&!sabr&&<h3>Initial parameter guess</h3>}
 {sabr&&<fieldset><legend>SABR calibration inputs</legend>
   {sabrFields.map(({key,label,min,max})=><label key={key}>{label}<input
     type="number" required min={min} max={max} step="any"
     value={Number.isFinite(sabr[key])?sabr[key]:''}
     onChange={e=>set('sabr_calibration',{...sabr,[key]:e.target.valueAsNumber})}/></label>)}
   <small>Initial ATM scale is α divided by F raised to 1 − β.</small>
 </fieldset>}
 {(page==='workbench'?workbenchFields:americanPricing?common:stressMatrix?stressMatrixControls:multiassetRisk?multiassetRiskControls:riskBacktest?riskBacktestControls:greekHedge?greekHedgeControls:hedgeComparison?hedgeComparisonControls:(sabr||ssvi)?[]:controls[page as Module]).filter(k=>!(lookback?.strike_type==='floating'&&k==='strike')).map(k=>{
   const initial=page==='calibration'?settings.calibration_initial:null;
   const value=initial?initial[k as keyof HestonInitial]:settings[k];
   const label=(mertonWorkbench||hedgeComparison)&&k==='vol'?'Diffusion volatility':fields[k];
   return <label key={k}>{label}<input required aria-label={label} type="number" step="any"
     value={Number.isFinite(value)?value:''} onChange={e=>{
       if(initial)set('calibration_initial',{...initial,[k]:e.target.valueAsNumber});
       else set(k,e.target.valueAsNumber);
     }}/></label>
 })}
 {(page==='basket'||(page==='pricing'&&!americanPricing))&&<fieldset><legend>Randomized Sobol</legend>
   <label>Sobol comparison<select value={settings.sobol?'on':'off'}
     onChange={e=>set('sobol',e.target.value==='on'?sobolDefaults:null)}>
     <option value="off">Off</option><option value="on">On</option>
   </select></label>
   {settings.sobol&&<SobolInputs config={settings.sobol} onChange={value=>set('sobol',value)}/>}
 </fieldset>}
 {barrier&&<fieldset><legend>Barrier terms</legend>
   <label>Direction<select value={barrier.direction}
     onChange={e=>set('barrier',{...barrier,direction:e.target.value==='up'?'up':'down'})}>
     <option value="down">Lower</option><option value="up">Upper</option>
   </select></label>
   <label>Barrier level (USD)<input type="number" required min="0.000001" max="100000" step="any"
     value={Number.isFinite(barrier.level)?barrier.level:''}
     onChange={e=>set('barrier',{...barrier,level:e.target.valueAsNumber})}/></label>
   <MonitoringInputs config={barrier} onChange={value=>set('barrier',{...barrier,...value})}/>
   <small>Touching counts as a hit. Monitoring starts at inception.</small>
 </fieldset>}
 {lookback&&<fieldset><legend>Lookback terms</legend>
   <label>Strike type<select value={lookback.strike_type}
     onChange={e=>set('lookback',{...lookback,strike_type:e.target.value==='fixed'?'fixed':'floating',prior_extremum:null})}>
     <option value="floating">Floating</option><option value="fixed">Fixed</option>
   </select></label>
   <label>Prior {settings.call===(lookback.strike_type==='fixed')?'maximum':'minimum'} (USD)
     <input type="number" min="0.000001" max="100000" step="any" placeholder={String(settings.spot)}
       value={lookback.prior_extremum??''}
       onChange={e=>set('lookback',{...lookback,prior_extremum:e.target.value===''?null:e.target.valueAsNumber})}/>
   </label>
   <small>Leave blank to start from the current spot.</small>
   <MonitoringInputs config={lookback} onChange={value=>set('lookback',{...lookback,...value})}/>
 </fieldset>}
 {asian&&<>
     <fieldset><legend>Monitoring schedule</legend>
       <label>Fixing count<input type="number" required min="2" max="64" step="1"
         value={Number.isFinite(asian.fixings)?asian.fixings:''}
         onChange={e=>set('asian',{...asian,fixings:e.target.valueAsNumber})}/></label>
       <label>Brownian bridge<select value={asian.bridge?'on':'off'}
         onChange={e=>set('asian',{...asian,bridge:e.target.value==='on'})}>
         <option value="on">On</option><option value="off">Off</option>
       </select></label>
       <small>Evenly spaced from the first future fixing through maturity</small>
     </fieldset>
     <fieldset><legend>Randomized Sobol</legend>
       <SobolInputs config={asian.sobol} onChange={value=>set('asian',{...asian,sobol:value})}/>
     </fieldset>
 </>}
 {page==='basket'&&settings.basket&&<BasketInputs basket={settings.basket} onChange={value=>set('basket',value)}/>}
 {page==='pricing'&&!americanPricing&&<fieldset><legend>FFT strike comparison</legend>
   <label>FFT model<select value={fft?.model??'off'} onChange={e=>{
     const model=e.target.value;
     set('fft',model==='BSM'||model==='Heston'||model==='Merton'?{model,points:fft?.points??8192,damping:fft?.damping??1.5}:null);
   }}><option value="off">Off</option>{fftModels.map(m=><option key={m} value={m}>{m}</option>)}</select></label>
   {fft&&<>
     <label>FFT points<select value={fft.points} onChange={e=>set('fft',{...fft,points:+e.target.value})}>
       {[4096,8192,16384].map(n=><option key={n}>{n}</option>)}
     </select></label>
     <label>Damping<input type="number" required min=".2" max="4" step="any"
       value={Number.isFinite(fft.damping)?fft.damping:''}
       onChange={e=>set('fft',{...fft,damping:e.target.valueAsNumber})}/></label>
     {(fft.model==='Heston')&&hp.map(k=><label key={k}>{fields[k]}<input type="number" required step="any"
       value={Number.isFinite(settings[k])?settings[k]:''} onChange={e=>set(k,e.target.valueAsNumber)}/></label>)}
   </>}
 </fieldset>}
 {page==='pricing'&&!americanPricing&&<fieldset><legend>Monte Carlo Greeks</legend>
   <label>MC Greeks<select value={mcSens?'on':'off'} onChange={e=>set('mc_sensitivities',e.target.value==='on'?mcSensitivityDefaults:null)}>
     <option value="off">Off</option><option value="on">On</option>
   </select></label>
   {mcSens&&<>
     <label>Estimator method<select value={mcSens.method} onChange={e=>set('mc_sensitivities',{...mcSens,method:e.target.value as MCSensitivityMethod})}>
       <option value="pathwise">Pathwise</option>
       <option value="likelihood_ratio">Likelihood ratio</option>
       <option value="finite_difference">Finite difference</option>
     </select></label>
     <label>Payoff<select value={mcSens.payoff} onChange={e=>set('mc_sensitivities',{...mcSens,payoff:e.target.value as MCSensitivityPayoff})}>
       <option value="vanilla">Vanilla</option>
       <option value="digital">Digital</option>
     </select></label>
     <label>Sensitivity paths<input type="number" required min="1000" max="2000000" step="2"
       value={Number.isFinite(mcSens.paths)?mcSens.paths:''}
       onChange={e=>set('mc_sensitivities',{...mcSens,paths:e.target.valueAsNumber})}/></label>
     {mcSens.method==='finite_difference'&&<label>Relative bump<input type="number" required min="0.00001" max="0.2" step="any"
       value={Number.isFinite(mcSens.bump)?mcSens.bump:''}
       onChange={e=>set('mc_sensitivities',{...mcSens,bump:e.target.valueAsNumber})}/></label>}
   </>}
 </fieldset>}
 {(mertonWorkbench||fft?.model==='Merton'||hedgeComparison)&&<fieldset><legend>Merton jumps</legend>
   {jumpFields.map(({key,label,value,min,max})=><label key={key}>{label}<input type="number" required
     step="any" min={min} max={max} value={Number.isFinite(settings[key]??value)?(settings[key]??value):''}
     onChange={e=>set(key,e.target.valueAsNumber)}/></label>)}
 </fieldset>}
 {americanPricing&&<fieldset><legend>Monte Carlo comparison</legend>
   <label>Longstaff–Schwartz<select value={americanMC?'on':'off'}
    onChange={e=>set('american_mc',e.target.value==='on'?americanMonteCarloDefaults:null)}>
    <option value="off">Off</option><option value="on">On</option>
   </select></label>
   {americanMC&&<>
     {americanMonteCarloFields.map(({key,label,min,max})=><label key={key}>{label}<input
       type="number" required step="1" min={min} max={max}
       value={Number.isFinite(americanMC[key])?americanMC[key]:''}
       onChange={event=>set('american_mc',{...americanMC,[key]:event.target.valueAsNumber})}
     /></label>)}
     <label>Random seed<input required type="number" step="1" min="0" max="2147483647"
       value={Number.isFinite(settings.seed)?settings.seed:''} onChange={e=>set('seed',e.target.valueAsNumber)}/></label>
   </>}
 </fieldset>}
 {page==='workbench'&&<details className="simulation-settings" onInvalid={e=>{e.currentTarget.open=true}}><summary>Simulation settings</summary>
 {controls.workbench.filter(k=>!workbenchFields.includes(k)&&(!mertonWorkbench||!hp.includes(k))).map(k=><label key={k}>{fields[k]}<input
 aria-label={fields[k]} type="number" required step="any" value={Number.isFinite(settings[k])?settings[k]:''}
 onChange={e=>set(k,e.target.valueAsNumber)}/></label>)}
 </details>}
 {((page==='risk'&&!multiassetRisk)||page==='scenario')&&<fieldset><legend>Portfolio positions</legend>{settings.positions.map((p,i)=><div className="position" key={i}><select aria-label={'Option '+(i+1)} value={p.call?'Call':'Put'} onChange={e=>set('positions',settings.positions.map((v,j)=>j===i?{...v,call:e.target.value==='Call'}:v))}><option>Call</option><option>Put</option></select>{(['strike','years','quantity'] as const).map(k=><label key={k}>{k}<input required type="number" step="any" value={p[k]} onChange={e=>set('positions',settings.positions.map((v,j)=>j===i?{...v,[k]:e.target.valueAsNumber}:v))}/></label>)}<button type="button" disabled={settings.positions.length===1} onClick={()=>set('positions',settings.positions.filter((_,j)=>j!==i))}>Remove</button></div>)}<button type="button" onClick={()=>set('positions',[...settings.positions,{strike:105,years:1,call:true,quantity:1}])}>Add position</button></fieldset>}
 <button className="primary" disabled={busy}>{busy?'Calculating…':page==='calibration'?(sabr?'Fit SABR model':'Fit Heston model'):page==='workbench'?'Run simulation':ssvi?'Fit SSVI surface':stressMatrix?'Run scenario matrix':multiassetRisk?'Run multi-asset risk':riskBacktest?'Run VaR backtest':greekHedge?'Compare option hedges':hedgeComparison?'Compare hedges':'Run calculation'}</button><small>{dirty?'Inputs changed · run to update':page==='workbench'?(settings.model==='Heston'?hestonSchemes[settings.heston_scheme??'full_truncation']:mertonWorkbench?'Exact jump-diffusion transitions':'Exact GBM transitions'):'Rates and volatility in decimal units'}</small></form>
 <details><summary>Inspector width</summary><input aria-label="Inspector width" type="range" min="210" max="420" value={wide} onChange={e=>setWide(+e.target.value)}/></details></aside>}</div>}
 {page==='experiments'&&<Panel title="Saved experiments" tag="Local SQLite">{history.length?history.map(e=><div className="entry" key={e.id}><strong>{names[e.module]}</strong><code>{e.id.slice(0,8)}</code><span>{new Date(e.created).toLocaleString()}</span><button onClick={()=>restore(e.id)}>Reload and reproduce</button></div>):<p>No saved experiments yet. Run a calculation and choose Save experiment.</p>}</Panel>}
 {page==='benchmarks'&&bench&&<Panel title="Measured workloads" tag={bench.engine}>
   <div className="scroll"><table><thead><tr>
     <th>Workload</th><th>Engine</th><th>Worker setting</th><th>Size</th><th>Median runtime (ms)</th>
   </tr></thead><tbody>{bench.rows.map((r,i)=><tr key={i}>
     <td>{r.workload}</td><td>{r.engine??'—'}</td><td>{r.workers??'—'}</td><td>{r.count}</td><td>{num(r.median_ms,3)}</td>
   </tr>)}</tbody></table></div>
 </Panel>}
 {page==='methods'&&<Panel title="Methods and conventions"><div className="methods"><h3>Option valuation</h3><p>The pricing lab supports European and American exercise with flat continuously compounded rates and continuous dividend yield. Analytical, Monte Carlo and finite-difference prices compare methods for the European contract. American exercise uses backward Euler with policy iteration on a log-spot grid. The Longstaff–Schwartz comparison uses scheduled exercise and a separate simulation to value the fitted policy. Vega and rho measure a unit change, theta measures calendar time in years.</p><h3>Stochastic volatility</h3><p>Heston path simulation offers full-truncation Euler and the martingale-corrected quadratic-exponential scheme. The scheme applies to simulated paths and terminal distributions. Merton uses exact grid transitions with lognormal jumps and flat diffusion volatility. The surface uses characteristic-function inversion with Gauss–Legendre quadrature, checked at two integration resolutions. Finite-grid arbitrage diagnostics apply only to the sampled maturities and strikes.</p><h3>Risk and hedging</h3><p>Portfolio losses use full revaluation after physical Gaussian log-return shocks. Expected shortfall integrates the empirical quantile including fractional tail mass. Hedging simulates a short European option with a financed stock hedge, proportional costs and terminal liquidation.</p><a href="/docs" target="_blank">Open interactive API reference ↗</a></div></Panel>}
 </main></div><footer><span><i className={health.ok?(busy?'dot running':'dot'):'dot offline'}/> {health.ok?(busy?'Computing':bundle?bundle.engine:health.engine):'Disconnected'}</span><span>{activeJob?`Active: ${names[activeJob.module]} (${activeJob.status})`:busy?`Active: ${modulePage?names[page as Module]:titles[page]} (running)`:'Tasks: Idle'}</span><span>{current?(page==='pricing'&&current.spec.settings.exercise_style==='american'&&!current.spec.settings.american_mc?'':'Seed '+current.spec.settings.seed+'　·　')+num(current.seconds*1000,1)+' ms':''}</span><span>{page==='workbench'?'SYNTHETIC DATA':'Derivatives Research Workstation '+(bundle?.version??health.version)}</span></footer>
 {palette&&<dialog open aria-label="Command palette"><input autoFocus placeholder="Find a workspace…" value={query} onChange={e=>{setQuery(e.target.value);setPaletteIdx(0)}} onKeyDown={e=>{
   if(e.key==='ArrowDown'){e.preventDefault();setPaletteIdx(i=>Math.min(groups.length-1,i+1))}
   else if(e.key==='ArrowUp'){e.preventDefault();setPaletteIdx(i=>Math.max(0,i-1))}
   else if(e.key==='Enter'&&groups[paletteIdx]){nav(groups[paletteIdx]);closePalette()}
 }}/>{groups.map((p,idx)=><button key={p} className={idx===paletteIdx?'palette-active':undefined} onClick={()=>{nav(p);closePalette()}}>{titles[p]}</button>)}<div className="palette-actions"><button type="button" onClick={()=>setReducedMotion(v=>!v)}>{reducedMotion?'Disable':'Enable'} reduced motion</button><button type="button" onClick={resetLayout}>Reset layout</button><button type="button" onClick={closePalette}>Close</button></div></dialog>}</div>
}
createRoot(document.getElementById('root')!).render(<App/>);
