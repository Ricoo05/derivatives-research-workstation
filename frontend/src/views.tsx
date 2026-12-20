import {useEffect,useState,type ReactNode} from 'react';
import {Chart,line} from './Chart';
import {DataGrid,type GridColumn} from './DataGrid';
import {num,hestonSchemes,type Workbench,type BasketResult,type AsianResult,type BarrierResult,type LookbackResult,type SobolResult,type Pricing,type FFTComparison,type MCSensitivitiesResult,type AmericanPricing,type LSMEstimate,type Surface,type SSVIResult,type Calibration,type SABRCalibration,type Risk,type RiskBacktestResult,type BacktestMethod,type MultiAssetRiskResult,type StressMatrix,type Hedge,type HedgeComparison,type HedgeComparisonRun,type GreekHedgeStudy,type GreekHedgeStrategy,type Result} from './types';
export function Panel({title,tag,children,wide=false}:{title:string;tag?:string;children:ReactNode;wide?:boolean}){
 return <section className={'panel '+(wide?'wide':'')}><header><h2>{title}</h2><small>{tag}</small><button className="expand" title={'Expand '+title} aria-label={'Expand '+title} onClick={e=>{if(document.fullscreenElement)void document.exitFullscreen();else void e.currentTarget.closest('section')?.requestFullscreen()}}>⛶</button></header>{children}</section>
}
function Table({headers,rows}:{headers:string[];rows:(string|number)[][]}){return <div className="scroll"><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((row,i)=><tr key={i}>{row.map((cell,j)=><td key={j}>{typeof cell==='number'?num(cell):cell}</td>)}</tr>)}</tbody></table></div>}
function Curve({p}:{p:Pricing}){
 const n=p.convergence.map(v=>v.paths);
 const intervals=p.convergence.flatMap(v=>v.high===null||v.low===null?[]:[{paths:v.paths,high:v.high,low:v.low}]);
 const x=intervals.map(v=>v.paths);
 const traces=intervals.length?[
   {...line(x,intervals.map(v=>v.high),'Upper 95%','#6388ac'),mode:'lines+markers'},
   {...line(x,intervals.map(v=>v.low),'Lower 95%','#6388ac'),mode:'lines+markers',fill:'tonexty',fillcolor:'rgba(90,136,182,.18)'},
 ]:[];
 return <>
   <Chart data={[...traces,
     {...line(n,n.map(()=>p.analytical),'Analytical','#e3b46f'),mode:'lines+markers'},
     {...line(n,p.convergence.map(v=>v.value),'Monte Carlo','#80bcdf'),mode:'lines+markers'},
   ]} x="Paths" y="Option value · USD" height={210}/>
   {intervals.length<n.length&&<p role="status" className="interval-note">
     95% interval withheld {intervals.length?'at some path counts ':''}when fewer than 30 paying pairs are expected or sample variance is zero.
     {p.mc.low===null&&' A zero estimate does not establish a zero price.'}
   </p>}
 </>
}
function SurfacePlot({s,select,height=225,x}:{s:Pick<Surface,'strikes'|'tenors'|'vol'>;x?:string;select?:(t:number)=>void;height?:number}){return <Chart data={[{type:'surface',x:s.strikes,y:s.tenors,z:s.vol.map(row=>row.map(v=>v*100)),showscale:false,colorscale:[[0,'#445888'],[.45,'#538ba0'],[.8,'#75b794'],[1,'#c7cb84']],contours:{x:{show:true,color:'#35536b'},y:{show:true,color:'#35536b'}}}]} surface x={x} height={height} onSelect={select?p=>select(p.y):undefined}/>}
const hist=(x:number[],name:string)=>({type:'histogram',x,name,nbinsx:35,marker:{color:'#69a7aa',line:{color:'#151c24',width:1}}});
export function Views({bundle}:{bundle:Result}){
 const [tenor,setTenor]=useState(.5);const [variance,setVariance]=useState(false);
 const mod=bundle.spec.module,d=bundle.result;
 if(mod==='lookback')return <LookbackView result={d as LookbackResult}/>;
 if(mod==='barrier')return <BarrierView result={d as BarrierResult}/>;
 if(mod==='asian')return <AsianView result={d as AsianResult}/>;
 if(mod==='basket')return <BasketView result={d as BasketResult}/>;
 if(mod==='workbench'){
 const w=d as Workbench;const series=variance?w.variance:w.paths;const colors=['#8ea9e2','#5f9c9b','#a59cce','#c59f72','#71a7c5','#83b794'];
 const {spot,model}=bundle.spec.settings;
 const pathTitle={Heston:'Heston stochastic volatility',GBM:'Geometric Brownian motion',Merton:'Merton jump diffusion'}[model];
 const varianceTitle=model==='Merton'?'Diffusion variance':'Instantaneous variance';
 return <>
   <Panel title={pathTitle}
     tag={w.simulation_scheme==='exact'||model!=='Heston'?'Exact transitions':hestonSchemes[w.simulation_scheme??'full_truncation']} wide>
     <div className="plot-controls"><button aria-pressed={!variance} onClick={()=>setVariance(false)}>Normalized spot</button><button aria-pressed={variance} onClick={()=>setVariance(true)}>Variance</button></div>
     <Chart data={series.map((v,i)=>line(w.times,variance?v:v.map(s=>100*s/spot),'Path '+(i+1),colors[i%colors.length]))}
       x="Time · years" y={variance?varianceTitle:'Normalized spot'} height={252}/>
   </Panel>
   <Panel title="Volatility surface" tag="Heston"><SurfacePlot s={w.surface}/></Panel>
   <Panel title="MC convergence" tag={w.pricing.mc.low===null?'European BSM · CI unavailable':'European BSM · 95% CI'}><Curve p={w.pricing}/></Panel>
   <details className="workbench-detail">
     <summary>Terminal distribution and valuation</summary>
     <div className="panels">
       <Panel title="Terminal distribution"><Chart data={[hist(w.terminal,'Terminal spot')]} x="Terminal spot · USD" y="Frequency" height={195}/></Panel>
       <Panel title="European option valuation"><Methods p={w.pricing}/></Panel>
     </div>
   </details>
 </>
 }
 if(mod==='pricing'&&'exercise_style' in d&&d.exercise_style==='american') return <AmericanValuation p={d}/>;
 if(mod==='pricing'){const p=d as Pricing;return <><Panel title="European option valuation" tag="USD per option" wide><Methods p={p}/></Panel>{p.sobol&&<SobolPanel result={p.sobol} reference={p.analytical}/>} {p.fft&&<FFTStrip p={p.fft}/>}{p.mc_sensitivities&&<MCSensitivitiesPanel mc={p.mc_sensitivities}/>}<Panel title="Payoff and present value"><Chart data={[line(p.spots,p.curve,'Present value'),line(p.spots,p.payoff,'Expiry payoff','#81b99e')]} x="Spot · USD" y="Value · USD"/></Panel><Panel title="Monte Carlo convergence" tag={p.mc.low===null?'CI unavailable':'95% interval'}><Curve p={p}/></Panel><Panel title="Financial sensitivities" tag="per unit change" wide><Table headers={['Sensitivity','Value']} rows={Object.entries(p.greeks)}/></Panel></>}
 if(mod==='surface'&&'model' in d&&d.model==='SSVI')return <SSVIView fit={d}/>;
 if(mod==='surface'){const s=d as Surface;const i=Math.max(0,s.tenors.indexOf(tenor));return <><Panel title="Implied volatility surface" tag="Drag to rotate" wide><SurfacePlot s={s} select={setTenor} height={355}/></Panel><Panel title="Smile cross-section"><label className="inline">Maturity <select value={s.tenors[i]} onChange={e=>setTenor(+e.target.value)}>{s.tenors.map(t=><option key={t} value={t}>{t} years</option>)}</select></label><Chart data={[line(s.strikes,s.vol[i].map(v=>100*v),'Implied vol')]} x="Strike · USD" y="Implied volatility · %"/></Panel><Panel title="Discrete arbitrage diagnostics" tag="sampled grid"><Table headers={['Check','Violations']} rows={Object.entries(s.violations).map(([k,v])=>[k,v===null?'Insufficient overlap':String(v)])}/></Panel><Panel wide title="Volatility grid" tag="annualized %"><Table headers={['Years',...s.strikes.map(k=>num(k,1))]} rows={s.vol.map((v,j)=>[s.tenors[j],...v.map(x=>100*x)])}/></Panel></>}
 if(mod==='calibration'&&'model' in d&&d.model==='SABR')return <SABRCalibrationView fit={d}/>;
 if(mod==='calibration')return <HestonCalibrationView c={d as Calibration}/>;
 if(mod==='scenario'&&'model' in d&&d.model==='Stress matrix')return <StressMatrixView report={d}/>;
 if(mod==='risk'&&'model' in d&&d.model==='Multi-asset risk')return <MultiAssetRiskView report={d}/>;
 if(mod==='risk'&&'model' in d&&d.model==='VaR backtest')return <RiskBacktestView study={d}/>;
 if(mod==='hedging'&&'model' in d&&d.model==='Greek hedge comparison')
   return <GreekHedgeView key={bundle.seconds} study={d} rate={bundle.spec.settings.rate}/>;
 if(mod==='hedging'&&'model' in d&&d.model==='Merton hedge comparison')
   return <HedgeComparisonView key={bundle.seconds} study={d} rate={bundle.spec.settings.rate}/>;
 if(mod==='hedging'){const h=d as Hedge;const t=h.trace.map(v=>v[0]);return <><Panel wide title="Hedge cash account" tag="First simulated path"><Chart data={[line(t,h.trace.map(r=>r[1]),'Underlying'),line(t,h.trace.map(r=>r[4]),'Cash','#87b69a'),line(t,h.trace.map(r=>r[2]),'Option liability','#c6a371')]} x="Time · years" y="USD"/></Panel><Panel title="Hedging error distribution"><Chart data={[hist(h.errors,'Hedging error')]} x="Final hedging error · USD" y="Paths"/></Panel><Panel title="Replication diagnostics"><Table headers={['Measure','USD']} rows={[[ 'Mean error',h.mean],['RMS error',h.rms],['Mean cost',h.mean_cost],['95% loss',h.loss95]]}/></Panel></>}
 const b=d as Risk;
 type PortfolioRow={
  index:number;instrument:string;strike:number;years:number;quantity:number;
  value:number;delta:number;vega:number;stressed:number;pnl:number;
 };
 const portfolioRows:PortfolioRow[]=b.rows.map((r,i)=>({
  index:i,instrument:r.call?'Call':'Put',strike:r.strike,years:r.years,quantity:r.quantity,
  value:r.value,delta:r.delta,vega:r.vega,stressed:r.value+b.impact[i],pnl:b.impact[i],
 }));
 const portfolioColumns:GridColumn<PortfolioRow>[]=[
  {key:'instrument',label:'Instrument',align:'left',width:104,value:r=>r.instrument},
  {key:'strike',label:'Strike',width:92,value:r=>r.strike},
  {key:'years',label:'Years',width:84,value:r=>r.years},
  {key:'quantity',label:'Quantity',width:92,value:r=>r.quantity},
  {key:'value',label:'Base NPV',width:110,value:r=>r.value},
  ...(mod==='risk'?[
   {key:'delta',label:'Delta',width:96,value:(r:PortfolioRow)=>r.delta},
   {key:'vega',label:'Vega',width:102,value:(r:PortfolioRow)=>r.vega},
  ]:[
   {key:'stressed',label:'Stressed NPV',width:118,value:(r:PortfolioRow)=>r.stressed},
   {key:'pnl',label:'P&L',width:104,value:(r:PortfolioRow)=>r.pnl},
  ]),
 ];
 return <><Panel wide title={mod==='risk'?'Portfolio exposures':'Hypothetical stress revaluation'} tag="Single underlying · USD">
  <DataGrid
   key={mod}
   gridId={mod==='risk'?'portfolio-exposures':'stress-revaluation'}
   caption={mod==='risk'?'Portfolio exposures':'Hypothetical stress revaluation'}
   rows={portfolioRows}
   columns={portfolioColumns}
   rowKey={r=>`${r.index}-${r.instrument}-${r.strike}`}
   rowLabel={r=>`${r.instrument} ${r.strike} (${r.index+1})`}
   summaryMetric={mod==='risk'
    ?{label:'Selected NPV',compute:rows=>rows.reduce((s,r)=>s+r.value,0)}
    :{label:'Selected P&L',compute:rows=>rows.reduce((s,r)=>s+r.pnl,0)}}
  />
 </Panel><Panel title={mod==='risk'?'Portfolio loss distribution':'Instrument impact'}><Chart data={mod==='risk'?[hist(b.losses,'Revaluation loss')]:[{type:'bar',x:b.rows.map((r,i)=>(r.call?'Call ':'Put ')+(i+1)),y:b.impact,marker:{color:'#76aaba'}}]} x={mod==='risk'?'Loss · USD':'Instrument'} y={mod==='risk'?'Scenarios':'Stress P&L · USD'}/></Panel><Panel title={mod==='risk'?'Risk measures':'Scenario summary'}><Table headers={['Measure','USD']} rows={mod==='risk'?[[ 'Portfolio NPV',b.npv],['Full revaluation VaR',b.var],['Expected shortfall',b.es],['Delta-normal VaR',b.delta_normal_var]]:[['Base NPV',b.npv],['Stressed NPV',b.npv+b.scenario_pnl],['Full revaluation P&L',b.scenario_pnl],['Delta-gamma-vega P&L',b.approximation]]}/></Panel></>
}
function AmericanValuation({p}:{p:AmericanPricing}){
 return <>
   <Panel title="American option valuation" tag="USD per option" wide>
     <Table headers={['Measure','Value (USD)']} rows={[
       ['American PDE · backward Euler',p.value],
       ['European reference · Black–Scholes–Merton',p.european_reference],
       ['Immediate exercise',p.intrinsic],
       ['American PDE minus European reference',p.value-p.european_reference],
     ]}/>
   </Panel>
   {p.lsm&&<LongstaffSchwartz p={p.lsm}/>}
   <Panel title="Grid refinement" tag="Policy iteration" wide>
     <Table headers={['Log-spot intervals','Time steps','Price (USD)']} rows={p.grid_refinement.map(grid=>[
       String(grid.spatial_intervals),String(grid.time_steps),grid.value,
     ])}/>
     <p>The difference between grid prices measures sensitivity to grid size. A small negative difference versus the European reference can arise from discretization.</p>
   </Panel>
 </>
}
const exerciseMethods:Record<LSMEstimate['method'],string>={
 longstaff_schwartz:'Fitted policy · independent valuation',
 immediate_exercise:'Immediate exercise selected during training',
 analytical:'Analytical limit',
 deterministic:'Deterministic exercise schedule',
 expired:'Expiry payoff',
};
function LongstaffSchwartz({p}:{p:LSMEstimate}){
 const sampled=p.valuation_paths>0;
 const count=(n:number)=>num(n,0);
 return <Panel title="Longstaff–Schwartz comparison" tag="Scheduled exercise" wide>
   <Table headers={['Measure','Result']} rows={[
     ['Value (USD)',p.value],
     ['Method',exerciseMethods[p.method]],
     ['Exercise intervals',count(p.exercise_steps)],
     ['Training paths used',count(p.training_paths)],
     ['Independent valuation paths used',count(p.valuation_paths)],
     ...(sampled?[
       ['Holdout standard error (USD)',p.standard_error],
       ['Conditional 95% interval (USD)',p.confidence_interval?p.confidence_interval.map(v=>num(v)).join(' to '):'Unavailable for this sample'],
       ['Early exercise on valuation paths',num(100*p.early_exercise_fraction,1)+'%'],
     ]:[]),
   ]}/>
   <p>Exercise is allowed at time zero and at each equally spaced date through expiry. The PDE allows continuous exercise. The interval measures sampling error for the fitted policy.</p>
 </Panel>
}
function SobolPanel({result,reference,title='Randomized Sobol estimate'}:{
 result:SobolResult;reference?:number;title?:string
}){
 return <Panel title={title} tag="USD per option" wide>
   <Table headers={['Measure','Result']} rows={[
     ['Price',result.value],
     ...(reference===undefined?[]:[['Difference from analytical price',result.value-reference]]),
     ['Total Sobol paths',num(result.valuation_paths,0)],
     ...(result.valuation_paths>0?[
       ['Points per scramble',num(result.points_per_scramble,0)],
       ['Independent scrambles',num(result.replicate_values.length,0)],
       ['Standard error across scramble means',result.standard_error.toExponential(3)],
       [num(100*result.confidence_level,0)+'% Student t interval',
        result.confidence_interval?result.confidence_interval.map(x=>num(x,6)).join(' to '):'Unavailable for this sample'],
     ]:[]),
   ]}/>
 </Panel>
}
function MultiAssetRiskView({report}:{report:MultiAssetRiskResult}){
 const assets=report.assets.map(asset=>asset.name);
 return <>
   <Panel title="Multi-asset portfolio risk" tag={num(100*report.confidence,1)+'% · '+report.days+(report.days===1?' business day':' business days')} wide>
     <Table headers={['Measure','USD']} rows={[
       ['Portfolio NPV',report.value],['Full-revaluation VaR',report.var],['Expected shortfall',report.es],
       ['Delta-normal VaR',report.delta_normal_var],
     ]}/>
   </Panel>
   <Panel title="Portfolio loss distribution" tag={num(report.losses.length,0)+' common scenarios'}>
     <Chart data={[hist(report.losses,'Full revaluation')]} x="Loss · USD" y="Scenarios"/>
   </Panel>
   <Panel title="Estimated correlation" tag={num(report.observations,0)+' daily observations · rank '+report.rank}>
     <Table headers={['Underlying',...assets]}
       rows={report.correlation.map((row,i)=>[assets[i],...row.map(value=>value??'Unavailable')])}/>
     <Chart data={[{type:'heatmap',x:assets,y:assets,z:report.correlation,zmin:-1,zmax:1,
       colorscale:[[0,'#677bb5'],[.5,'#202831'],[1,'#77b39a']],showscale:false}]}
       x="Underlying" y="Underlying" height={180}/>
   </Panel>
   <Panel title="Expected-shortfall contributions" tag="USD" wide>
     <DataGrid
       gridId="multiasset-es-contributions"
       caption="Expected-shortfall contributions"
       rows={report.assets}
       columns={[
         {key:'name',label:'Underlying',align:'left',width:108,value:a=>a.name},
         {key:'value',label:'NPV',width:108,value:a=>a.value},
         {key:'gross_npv_share',label:'Gross NPV share (%)',width:152,value:a=>a.gross_npv_share===null?null:100*a.gross_npv_share},
         {key:'delta_dollars',label:'Dollar delta',width:118,value:a=>a.delta_dollars},
         {key:'component_es',label:'Component ES',width:124,value:a=>a.component_es},
         {key:'incremental_es',label:'Incremental ES',width:126,value:a=>a.incremental_es},
       ]}
       rowKey={a=>a.name}
       rowLabel={a=>a.name}
       summaryMetric={{label:'Selected Component ES',compute:rows=>rows.reduce((s,a)=>s+a.component_es,0)}}
     />
     <p>Component ES allocates the portfolio tail. Incremental ES measures how much portfolio ES changes if the underlying’s options are removed.</p>
   </Panel>
   <Panel title="Position risk contributions" tag="USD" wide>
     <DataGrid
       gridId="multiasset-position-risk"
       caption="Position risk contributions"
       rows={report.rows.map((r,index)=>({...r,index,underlying:assets[r.asset]}))}
       columns={[
         {key:'underlying',label:'Underlying',align:'left',width:106,value:r=>r.underlying},
         {key:'option',label:'Option',align:'left',width:84,value:r=>r.call?'Call':'Put'},
         {key:'strike',label:'Strike',width:92,value:r=>r.strike},
         {key:'years',label:'Tenor',width:84,value:r=>r.years},
         {key:'quantity',label:'Quantity',width:92,value:r=>r.quantity},
         {key:'value',label:'NPV',width:108,value:r=>r.value},
         {key:'component_es',label:'Component ES',width:124,value:r=>r.component_es},
         {key:'incremental_es',label:'Incremental ES',width:126,value:r=>r.incremental_es},
       ]}
       rowKey={r=>`${r.index}-${r.underlying}-${r.strike}`}
       rowLabel={r=>`${r.underlying} ${r.call?'Call':'Put'} ${r.strike}`}
       summaryMetric={{label:'Selected NPV',compute:rows=>rows.reduce((s,r)=>s+r.value,0)}}
     />
   </Panel>
 </>
}
function StressMatrixView({report}:{report:StressMatrix}){
 const [selected,setSelected]=useState(0);
 const index=Math.min(selected,report.scenarios.length-1);
 const scenario=report.scenarios[index];
 const factors=['Spot','Volatility','Rate'];
 return <>
   <Panel title="Hypothetical scenario comparison" tag="Full revaluation · USD" wide>
     <DataGrid
       gridId="stress-matrix-scenarios"
       caption="Hypothetical scenario comparison"
       rows={report.scenarios}
       columns={[
         {key:'name',label:'Scenario',align:'left',width:136,value:r=>r.name},
         {key:'spot',label:'Stressed spot',width:118,value:r=>r.spot},
         {key:'volatility',label:'Stressed vol (%)',width:130,value:r=>100*r.volatility},
         {key:'rate',label:'Stressed rate (%)',width:136,value:r=>100*r.rate},
         {key:'base_value',label:'Base NPV',width:104,value:()=>report.base_value},
         {key:'value',label:'Stressed NPV',width:116,value:r=>r.value},
         {key:'pnl',label:'P&L',width:102,value:r=>r.pnl},
         {key:'approximation',label:'Greek estimate',width:124,value:r=>r.approximation},
       ]}
       rowKey={(r,i)=>`${i}-${r.name}`}
       rowLabel={r=>r.name}
     />
   </Panel>
   <Panel title="Factor contributions" tag="Average over shock orders">
     <label className="inline">Scenario <select value={index} onChange={e=>setSelected(+e.target.value)}>
       {report.scenarios.map((row,i)=><option key={row.name} value={i}>{row.name}</option>)}
     </select></label>
     <Chart x="Shock factor" y="P&L contribution · USD" data={[{type:'bar',x:factors,
       y:scenario.factor_contribution,marker:{color:['#84a9ef','#e3b46f','#87b69a']}}]}/>
   </Panel>
   <Panel title="Scenario valuation" tag={scenario.name}>
     <Table headers={['Measure','USD']} rows={[
       ['Base NPV',report.base_value],['Stressed NPV',scenario.value],['Full revaluation P&L',scenario.pnl],
       ['Delta–gamma–vega–rho estimate',scenario.approximation],['Difference vs estimate',scenario.pnl-scenario.approximation],
     ]}/>
   </Panel>
   <Panel title="Instrument impact" tag={scenario.name+' · USD'} wide>
     <DataGrid
       gridId="stress-matrix-instruments"
       caption="Instrument impact"
       rows={report.base.map((row,i)=>({row,impact:scenario.instruments[i],index:i}))}
       columns={[
         {key:'position',label:'Position',align:'left',width:96,value:item=>item.row.call?'Call':'Put'},
         {key:'strike',label:'Strike',width:90,value:item=>item.row.strike},
         {key:'years',label:'Tenor',width:84,value:item=>item.row.years},
         {key:'quantity',label:'Quantity',width:92,value:item=>item.row.quantity},
         {key:'base_value',label:'Base NPV',width:108,value:item=>item.row.value},
         {key:'stressed_value',label:'Stressed NPV',width:118,value:item=>item.impact.value},
         {key:'pnl',label:'P&L',width:100,value:item=>item.impact.pnl},
         ...factors.map((factor,fi)=>({
           key:`factor_${fi}`,
           label:factor,
           width:98,
           value:(item:{impact:{factor_contribution:number[]}})=>item.impact.factor_contribution[fi],
         })),
       ]}
       rowKey={item=>`${item.index}-${item.row.strike}`}
       rowLabel={item=>`${item.row.call?'Call':'Put'} ${item.row.strike}`}
       summaryMetric={{label:'Selected P&L',compute:rows=>rows.reduce((s,item)=>s+item.impact.pnl,0)}}
     />
   </Panel>
 </>
}
const backtestMethods={
 historical:'Historical',delta_normal:'Delta-normal',delta_gamma:'Delta–gamma',monte_carlo:'Monte Carlo',
};
function RiskBacktestView({study}:{study:RiskBacktestResult}){
 const [method,setMethod]=useState<BacktestMethod>('monte_carlo');
 const estimate=study.methods[method];
 const {coverage}=estimate;
 const p=(value:{p_value:number}|null)=>value===null?'Unavailable':num(value.p_value,4);
 return <>
   <Panel title="Out-of-sample VaR backtest" tag={num(study.confidence*100,1)+'% one-day loss VaR'} wide>
     <label className="inline">Forecast method <select value={method} onChange={event=>setMethod(event.target.value as BacktestMethod)}>
       {(Object.keys(backtestMethods) as BacktestMethod[]).map(key=><option key={key} value={key}>{backtestMethods[key]}</option>)}
     </select></label>
     <Chart x="Synthetic return index" y="One-day loss · USD" showLegend height={290} data={[
       line(study.day_indices,study.losses,'Realized loss'),
       line(study.day_indices,estimate.var,'Forecast VaR','#e3b46f'),
       line(study.day_indices,estimate.es,'Forecast ES','#87b69a'),
       {type:'scatter',mode:'markers',name:'VaR exceptions',marker:{color:'#f48c92',size:6},
        x:coverage.exception_indices.map(i=>study.day_indices[i]),y:coverage.exception_indices.map(i=>study.losses[i])},
     ]}/>
   </Panel>
   <Panel title="Coverage diagnostics" tag={backtestMethods[method]}>
     <Table headers={['Measure','Result']} rows={[
       ['Test observations',num(coverage.observations,0)],['VaR exceptions',num(coverage.exceptions,0)],
       ['Expected exceptions',coverage.expected_exceptions],['Kupiec p-value',p(coverage.unconditional_coverage)],
       ['Christoffersen independence p-value',p(coverage.independence)],
       ['Conditional coverage p-value',p(coverage.conditional_coverage)],
     ]}/>
     <Table headers={['Transitions','To non-exception','To exception']} rows={[
       ['From non-exception',...coverage.transitions[0].map(value=>num(value,0))],
       ['From exception',...coverage.transitions[1].map(value=>num(value,0))],
     ]}/>
   </Panel>
   <Panel title="Forecast volatility" tag="Daily EWMA · synthetic return tape">
     <Chart x="Synthetic return index" y="Daily volatility · %" data={[
       line(study.day_indices,study.daily_volatility.map(v=>100*v),'EWMA'),
     ]}/>
     <p>Simulated high-volatility block from return {study.stress_start} through {study.stress_end-1}.</p>
   </Panel>
 </>
}
function ReplayControls({step,setStep,time,endpoint}:{step:number;setStep:(step:number)=>void;time:number;endpoint:number}){
 const [playing,setPlaying]=useState(false);
 useEffect(()=>{
   if(!playing)return;
   if(step===endpoint){setPlaying(false);return}
   const timer=window.setTimeout(()=>setStep(step+1),Math.max(100,1600/endpoint));
   return ()=>window.clearTimeout(timer);
 },[endpoint,playing,step,setStep]);
 return <div className="hedge-replay-controls">
   <button onClick={()=>{if(!playing&&step===endpoint)setStep(0);setPlaying(!playing)}}>
     {playing?'Pause replay':'Play replay'}
   </button>
   <label>Replay step <input type="range" min="0" max={endpoint} value={step}
     onChange={e=>{setPlaying(false);setStep(+e.target.value)}}/></label>
   <output aria-label="Replay progress">{step} / {endpoint} · {num(time,3)} years</output>
 </div>
}
function HedgeReplay({run,premium,rate}:{run:HedgeComparisonRun;premium:number;rate:number}){
 const [step,setStep]=useState(0);
 const endpoint=run.trace.length-1;
 const point=run.trace[step];
 const unhedgedCash=premium*Math.exp(rate*point.time);
 return <Panel title="Synchronized hedge replay" tag="First simulated path" wide>
   <ReplayControls step={step} setStep={setStep} time={point.time} endpoint={endpoint}/>
   <Table headers={['Market state','USD']} rows={[
     ['Spot',point.spot],[step===endpoint?'Settled option payoff':'Option liability',point.liability],
   ]}/>
   <Table headers={['Account','Merton delta','Black–Scholes delta','Unhedged']} rows={[
     ['Shares',...point.shares,0],['Cash (USD)',...point.cash,unhedgedCash],
     ['Cumulative fees (USD)',...point.fees,0],
     ['Mark-to-market P&L (USD)',...point.pnl,unhedgedCash-point.liability],
   ]}/>
 </Panel>
}
function HedgeComparisonView({study,rate}:{study:HedgeComparison;rate:number}){
 const [frequency,setFrequency]=useState(study.runs[1].steps);
 const run=study.runs.find(r=>r.steps===frequency)??study.runs[0];
 const interval=(values:[number,number])=>values.map(value=>num(value)).join(' to ');
 const steps=study.runs.map(r=>r.steps);
 return <>
   <Panel title="Paired hedge comparison" wide tag={num(study.paths,0)+' shared paths'}>
     <label className="inline">Rebalancing intervals <select value={run.steps} onChange={event=>setFrequency(+event.target.value)}>
       {steps.map(n=><option key={n} value={n}>{n}</option>)}
     </select></label>
     <Table headers={['Measure','Merton delta','Black–Scholes delta','Unhedged']}
       rows={([
         ['Net RMS error (USD)','rms'],['Before-fee RMS error (USD)','gross_rms'],
         ['Mean P&L (USD)','mean'],['Mean funded fees (USD)','mean_financed_cost'],
         [num(100*study.confidence,1)+'% loss VaR (USD)','loss_var'],
         [num(100*study.confidence,1)+'% loss ES (USD)','loss_es'],
       ] as const).map(([name,key])=>[name,run.matched[key],run.proxy[key],study.unhedged[key]])}/>
   </Panel>
   <Panel title="Rebalancing sensitivity">
     <Chart showLegend x="Rebalancing intervals" y="Net RMS error · USD" data={[
       line(steps,study.runs.map(r=>r.matched.rms),'Merton delta'),
       line(steps,study.runs.map(r=>r.proxy.rms),'Black–Scholes delta','#e3b46f'),
       line(steps,steps.map(()=>study.unhedged.rms),'Unhedged','#87b69a'),
     ]}/>
   </Panel>
   <Panel title="Paired differences" tag="Black–Scholes minus Merton">
     <Table headers={['Measure','Result']} rows={[
       ['Common opening premium (USD)',study.premium],['Black–Scholes volatility (%)',100*study.proxy_vol],
       ['Mean P&L difference (USD)',run.paired_pnl_gap.mean],
       ['P&L difference 95% interval (USD)',interval(run.paired_pnl_gap.confidence_interval)],
       ['Mean squared-error difference (USD²)',run.paired_squared_error_gap.mean],
       ['Squared-error difference 95% interval (USD²)',interval(run.paired_squared_error_gap.confidence_interval)],
     ]}/>
   </Panel>
   <HedgeReplay key={run.steps} run={run} premium={study.premium} rate={rate}/>
 </>
}
const greekStrategies:GreekHedgeStrategy[]=['delta','delta_gamma','delta_vega','delta_gamma_vega'];
const greekLabels=['Delta','Delta–gamma','Delta–vega','Delta–gamma–vega'];
const greekColors=['#84a9ef','#e3b46f','#87b69a','#b79bdc'];
function GreekHedgeReplay({study}:{study:GreekHedgeStudy}){
 const [step,setStep]=useState(0);
 const point=study.trace[step];
 const positions=(asset:number)=>point.positions.map(holdings=>holdings[asset]);
 return <Panel title="Synchronized option hedge accounts" tag="First simulated path" wide>
   <ReplayControls step={step} setStep={setStep} time={point.time} endpoint={study.steps}/>
   <Table headers={['Spot (USD)','Quote volatility (%)','Liability / payoff (USD)','Near call (USD)','Far call (USD)']}
     rows={[[point.spot,point.volatility*100,point.liability,...point.option_marks]]}/>
   <Table headers={['Account',...greekLabels]} rows={[
     ['Stock shares',...positions(0)],['Near call units',...positions(1)],['Far call units',...positions(2)],
     ['Cash (USD)',...point.cash],['Cumulative fees (USD)',...point.cumulative_cost],
     ['P&L (USD)',...point.pnl],['Residual delta',...point.delta],
     ['Residual gamma',...point.gamma],['Residual vega (USD per vol point)',...point.vega.map(v=>v/100)],
   ]}/>
 </Panel>
}
function GreekHedgeView({study,rate}:{study:GreekHedgeStudy;rate:number}){
 const strategies=greekStrategies.map(key=>study.strategies[key]);
 const accounts=[...strategies,study.unhedged];
 const times=study.trace.map(point=>point.time);
 const pnl=study.trace.map(point=>study.premium*Math.exp(rate*point.time)-point.liability);
 return <>
   <Panel title="Option hedge comparison" wide tag={num(study.paths,0)+' shared Heston QE-M paths'}>
     <Table headers={['Measure',...greekLabels,'Unhedged']} rows={[
       ['Net RMS error (USD)',...accounts.map(a=>a.rms)],
       ['Before-fee RMS error (USD)',...accounts.map(a=>a.gross_rms)],
       ['Mean P&L (USD)',...accounts.map(a=>a.mean)],
       [num(100*study.confidence,1)+'% loss VaR (USD)',...accounts.map(a=>a.loss_var)],
       [num(100*study.confidence,1)+'% loss ES (USD)',...accounts.map(a=>a.loss_es)],
       ['Mean funded fees (USD)',...accounts.map(a=>a.mean_financed_cost)],
       ['Squared-error difference vs delta (USD²)',...strategies.map(s=>s.paired_squared_error_vs_delta.mean),'—'],
     ]}/>
   </Panel>
   <Panel title="First-path hedge P&L" tag="Black–Scholes marks at simulated volatility">
     <Chart showLegend x="Maturity · years" y="P&L · USD" data={[
       ...greekLabels.map((label,index)=>line(times,study.trace.map(point=>point.pnl[index]),label,greekColors[index])),
       line(times,pnl,'Unhedged','#87909d'),
     ]}/>
   </Panel>
   <Panel title="Execution and hedge limits">
     <Table headers={['Strategy','Mean half-spread (USD)','Mean slippage (USD)','Limited rebalances']}
       rows={strategies.map((s,i)=>[greekLabels[i],s.mean_spread,s.mean_slippage,num(s.limited_rebalances,0)])}/>
     <Table headers={['Hedge instrument','Strike (USD)','Expiry (years)']}
       rows={study.hedge_options.map((option,index)=>[index===0?'Near call':'Far call',option.strike,option.years])}/>
   </Panel>
   <GreekHedgeReplay study={study}/>
 </>
}
function SSVIView({fit}:{fit:SSVIResult}){
 const [selected,setSelected]=useState(1);
 const row=Math.max(0,fit.plot_tenors.indexOf(selected));
 const maturity=fit.plot_tenors[row];
 const quoteRow=fit.tenors.indexOf(maturity);
 const percent=(vol:number)=>vol*100;
 const checks={
   calendar_violations:'Calendar crossings', monotonicity_violations:'Increasing call prices',
   convexity_violations:'Negative butterflies',lower_slope_violations:'Vertical spread bounds',
   call_bound_violations:'Call price bounds',
 };
 return <>
   <Panel wide title="SSVI implied volatility surface" tag="Drag to rotate">
     <SurfacePlot s={{strikes:fit.log_moneyness,tenors:fit.plot_tenors,vol:fit.plot_vol}}
       x="log(K / F)" height={350} select={setSelected}/>
   </Panel>
   <Panel title="SSVI smile cross-section" tag={quoteRow<0?'Interpolated maturity':'Quoted maturity'}>
     <label className="inline">Maturity <select value={maturity} onChange={e=>setSelected(+e.target.value)}>
       {fit.plot_tenors.map(t=><option key={t} value={t}>{t} {t===1?'year':'years'}</option>)}
     </select></label>
     <Chart showLegend x="Log-forward moneyness" y="Black implied volatility · %" data={[
       line(fit.log_moneyness,fit.plot_vol[row].map(percent),'SSVI fit'),
       ...(quoteRow<0?[]:[{type:'scatter',mode:'markers',name:'Synthetic quotes',x:fit.log_moneyness,
         y:fit.observed_volatilities[quoteRow].map(percent),marker:{size:7,color:'#e3b46f'}}]),
     ]}/>
   </Panel>
   <Panel title="Static-arbitrage diagnostics" tag="Sampled quote grid">
     <Table headers={['Check','Input quotes','SSVI fit']}
       rows={(Object.keys(checks) as (keyof typeof checks)[]).map(key=>[
         checks[key],String(fit.observed_checks[key]??'Unavailable'),String(fit.fitted_checks[key]??'Unavailable'),
       ])}/>
     <p>The fitted SSVI parameters and ATM interpolation enforce calendar and butterfly constraints through {fit.tenors.at(-1)} years.</p>
   </Panel>
   <Panel title="ATM total variance" tag="Quoted anchors">
     <Chart x="Maturity · years" y="Total variance"
       data={[line(fit.tenors,fit.surface.atm_total_variances,'ATM total variance')]}/>
   </Panel>
   <Panel title="SSVI fit diagnostics">
     <Table headers={['Measure','Result']} rows={[
       ['Wing scale η',fit.surface.eta],['Skew parameter ρ',fit.surface.rho],['Quote RMSE (bp)',fit.rmse*10000],
       ['Largest quote error (bp)',fit.max_error*10000],['Jacobian rank',fit.rank+' / 2'],
       ['Jacobian condition',fit.condition??'Rank deficient'],
     ]}/>
     {!fit.success&&<p>{fit.message}</p>}
   </Panel>
   <Panel wide title="SSVI quote residuals" tag="Fitted minus observed · bp">
     <Chart data={[{type:'heatmap',x:fit.log_moneyness,y:fit.tenors,
       z:fit.residuals.map(r=>r.map(v=>v*10000)),colorscale:[[0,'#6599e4'],[.5,'#242a35'],[1,'#e3b46f']],zmid:0}]}
       x="Log-forward moneyness" y="Maturity · years"/>
   </Panel>
 </>
}
function HestonCalibrationView({c}:{c:Calibration}){
 const labels=['Mean reversion κ','Long-run variance θ','Vol of vol ξ','Correlation ρ','Initial variance v₀'];
 const shortNames=c.parameter_names??['kappa','theta','xi','rho','v0'];
 const weak=new Set(c.weakly_identified??[]);
 const active=new Set(c.active_bounds??[]);
 const hasWarnings=weak.size>0||active.size>0;
 const tuple=(vals:number[])=>vals.map(v=>num(v,3)).join(', ');
 return <>
  <Panel wide title="Heston parameter fit" tag={(c.provenance?`${c.provenance} · ${c.symbol??c.snapshot??''} · `:'')+(c.success?'Solver converged':'Solver failed')}>
   {!c.success&&<div role="alert" className="cal-alert">Calibration did not converge cleanly: {c.message}</div>}
   {c.success&&<p>{c.message}</p>}
   {hasWarnings&&<p className="cal-warn">
    {weak.size>0&&<>Weakly identified: <code>{[...weak].join(', ')}</code>. </>}
    {active.size>0&&<>Active bounds: <code>{[...active].join(', ')}</code>.</>}
   </p>}
   <Table
    headers={['Parameter','Estimate','Std. error','Bounds','Status']}
    rows={labels.map((label,i)=>{
     const name=shortNames[i]??label;
     const se=c.standard_errors?.[i];
     const bounds=c.bounds?`[${num(c.bounds.lower[i],3)}, ${num(c.bounds.upper[i],3)}]`:'—';
     const statusFlags=[weak.has(name)?'Weakly identified':'',active.has(name)?'Active bound':''].filter(Boolean);
     return [label,c.parameters[i],se===null||se===undefined?'Unavailable':se.toExponential(3),bounds,statusFlags.join(' · ')||'Identified'];
    })}
   />
  </Panel>
  <Panel title="Price residuals" tag={`${c.objective??'price'} · in-sample ${c.rmse.toExponential(2)}${c.out_of_sample_rmse!=null?' · holdout '+c.out_of_sample_rmse.toExponential(2):''}`}>
   <Chart data={[{type:'heatmap',z:c.residuals,colorscale:[[0,'#6599e4'],[.5,'#242a35'],[1,'#e3b46f']],zmid:0}]} x="Strike index" y="Tenor index"/>
  </Panel>
  <Panel title="Fit diagnostics" tag={`${c.method??'trf'} · ${c.objective??'price'}`}>
   <Table headers={['Measure','Result']} rows={[
    ['In-sample price RMSE',c.rmse.toExponential(3)],
    ['Out-of-sample RMSE',c.out_of_sample_rmse!==null&&c.out_of_sample_rmse!==undefined?c.out_of_sample_rmse.toExponential(3):'No holdout'],
    ['Objective RMSE',c.objective_rmse!==undefined?c.objective_rmse.toExponential(3):'—'],
    ['Holdout quotes',String(c.holdout_count??0)],
    ['Optimizer',c.method??'trf'],
    ['Evaluations',String(c.evaluations)],
    ['Iterations',c.iterations!==null&&c.iterations!==undefined?String(c.iterations):'—'],
    ['Jacobian rank',c.rank===undefined?'Unavailable':String(c.rank)+' / 5'],
    ['Jacobian condition',c.condition??'Rank deficient'],
    ['Degrees of freedom',c.degrees_of_freedom!==undefined?String(c.degrees_of_freedom):'—'],
    ['Feller (2κθ − ξ²)',c.feller?`${num(c.feller.value,4)} · ${c.feller.satisfied?'Satisfied':'Violated'}`:'Unavailable'],
    ['Integration refinement (USD)',c.refinement_error?.toExponential(2)??'Unavailable'],
   ]}/>
  </Panel>
  {c.correlation&&<Panel wide title="Parameter correlation matrix" tag="Asymptotic Hessian inverse">
   <Table
    headers={['Parameter',...shortNames]}
    rows={c.correlation.map((row,i)=>[shortNames[i],...row.map(v=>v===null?'Unavailable':v)])}
   />
   <Chart data={[{type:'heatmap',x:shortNames,y:shortNames,z:c.correlation,zmin:-1,zmax:1,
    colorscale:[[0,'#677bb5'],[.5,'#202831'],[1,'#77b39a']],showscale:false}]}
    x="Parameter" y="Parameter" height={190}/>
  </Panel>}
  {c.starts&&c.starts.length>0&&<Panel wide title="Per-start comparison" tag={`${c.starts.length} ${c.starts.length===1?'start':'starts'}`}>
   <Table
    headers={['Start','Initial (κ, θ, ξ, ρ, v₀)','Fitted (κ, θ, ξ, ρ, v₀)','Cost','Evals','Status']}
    rows={c.starts.map((attempt,idx)=>[
     String(idx+1),tuple(attempt.start),tuple(attempt.parameters),attempt.cost.toExponential(3),
     String(attempt.evaluations),attempt.success?'Converged':'Failed · '+attempt.message,
    ])}
   />
  </Panel>}
 </>;
}
function SABRCalibrationView({fit}:{fit:SABRCalibration}){
 const labels={alpha:'Volatility scale α',beta:'Elasticity β (fixed)',nu:'Vol of vol ν',rho:'Correlation ρ'};
 const basisPoints=(vol:number)=>vol*10000;
 const percent=(vol:number)=>vol*100;
 return <>
   <Panel wide title="SABR implied volatility smile" tag="Lognormal · synthetic quotes">
     <Chart showLegend x="Strike · USD" y="Black implied volatility · %" data={[
       {type:'scatter',mode:'lines',name:'SABR fit',x:fit.strikes,y:fit.fitted_volatilities.map(percent),
        line:{color:'#84a9ef'}},
       {type:'scatter',mode:'markers',name:'Synthetic quotes',x:fit.strikes,y:fit.observed_volatilities.map(percent),
        marker:{color:'#e3b46f',size:7}},
     ]}/>
   </Panel>
   <Panel title="SABR parameter fit" tag={fit.success?'Solver converged':'Check fit diagnostics'}>
     <Table headers={['Parameter','Initial','Fitted']} rows={(Object.keys(labels) as (keyof typeof labels)[])
       .map(key=>[labels[key],fit.initial[key],fit.parameters[key]])}/>
     <Table headers={['Snapshot','Forward (USD)','Maturity (years)']}
       rows={[[fit.snapshot,fit.forward,fit.maturity]]}/>
   </Panel>
   <Panel title="SABR fit diagnostics">
     <Table headers={['Measure','Result']} rows={[
       ['Volatility RMSE (bp)',basisPoints(fit.rmse)],['Largest quote error (bp)',basisPoints(fit.max_error)],
       ['Jacobian rank',fit.rank+' / 3'],['Jacobian condition',fit.condition??'Rank deficient'],
       ['Evaluations',String(fit.evaluations)],['Active bounds',fit.active_bounds.join(', ')||'None'],
     ]}/>
     {!fit.success&&<p>{fit.message}</p>}
   </Panel>
   <Panel wide title="SABR quote residuals" tag="Fitted minus observed">
     <Chart data={[{type:'bar',x:fit.strikes,y:fit.residuals.map(basisPoints),
       marker:{color:fit.residuals.map(value=>value>=0?'#84a9ef':'#e3b46f')}}]}
       x="Strike · USD" y="Volatility residual · bp"/>
   </Panel>
 </>
}
function LookbackView({result}:{result:LookbackResult}){
 const {continuous,simulation:s,monitoring_times:dates}=result;
 const estimateLabel=dates?'Discrete Monte Carlo':'Continuous bridge Monte Carlo';
 return <>
   <Panel title="European lookback valuation" tag={result.strike_type==='fixed'?'Fixed strike · USD':'Floating strike · USD'} wide>
     <Table headers={['Method','Price (USD)']} rows={[
       ['Continuous reference',continuous],
       [estimateLabel,s.value],
       ...(dates?[['Continuous reference minus discrete estimate',continuous-s.value]]:[]),
     ]}/>
   </Panel>
   <Panel title="Lookback prices" tag="USD per option">
     <Chart data={[{type:'bar',x:['Continuous reference',estimateLabel],y:[continuous,s.value],
       marker:{color:['#e3b46f','#84a9ef']}}]} y="Option value · USD"/>
   </Panel>
   <Panel title="Extremum and sampling">
     <Table headers={['Measure','Result']} rows={[
       ['Extremum',result.extremum],
       ['Starting extremum (USD)',result.prior_extremum],
       ['Mean simulated extremum (USD)',s.mean_extremum],
       ['Monitoring',dates?'Discrete · '+dates.length+' future dates':'Continuous'],
       ...(dates?[['First future monitoring date (years)',dates[0]],['Final monitoring date (years)',dates[dates.length-1]]]:[]),
       ['Independent antithetic pairs',num(s.observations,0)],
       ['Standard error (USD)',s.standard_error],
       ['95% interval (USD)',s.confidence_interval?s.confidence_interval.map(value=>num(value,6)).join(' to '):'Unavailable for this sample'],
     ]}/>
   </Panel>
 </>
}
function BarrierView({result}:{result:BarrierResult}){
 const {continuous,simulation:s,monitoring_times:dates}=result;
 const discrete=s.monitoring==='discrete';
 const simulationLabel=discrete?'Discrete Monte Carlo':'Continuous bridge Monte Carlo';
 const interval=(leg:typeof s.knock_in)=>leg.confidence_interval
   ?leg.confidence_interval.map(value=>num(value,6)).join(' to '):'Unavailable for this sample';
 return <>
   <Panel title="European barrier valuation" tag="Zero rebate · USD" wide>
     <Table headers={['Contract','Continuous reference',simulationLabel]} rows={[
       ['Knock-out',continuous.knock_out,s.knock_out.value],
       ['Knock-in',continuous.knock_in,s.knock_in.value],
       ['Vanilla',continuous.vanilla,s.vanilla_estimate],
     ]}/>
   </Panel>
   <Panel title="Barrier prices" tag="USD per option">
     <Chart data={[
       {type:'bar',x:['Knock-out','Knock-in'],y:[continuous.knock_out,continuous.knock_in],
         name:'Continuous reference',marker:{color:'#e3b46f'}},
       {type:'bar',x:['Knock-out','Knock-in'],y:[s.knock_out.value,s.knock_in.value],
         name:simulationLabel,marker:{color:'#84a9ef'}},
     ]} y="Option value · USD" showLegend/>
     {discrete&&<p>Discrete knock-out minus continuous reference is {num(s.knock_out.value-continuous.knock_out)} USD.</p>}
   </Panel>
   <Panel title="Monitoring and sampling">
     <Table headers={['Measure','Result']} rows={[
       ['Monitoring',discrete?'Discrete · '+s.monitoring_dates+' future dates':'Continuous'],
       ...(dates?[['First future monitoring date (years)',dates[0]],['Final monitoring date (years)',dates[dates.length-1]]]:[]),
       ['Survival probability',num(100*s.survival_probability,2)+'%'],
       ['Independent antithetic pairs',num(s.observations,0)],
       ['Knock-out standard error (USD)',s.knock_out.standard_error],
       ['Knock-out 95% interval',interval(s.knock_out)],
       ['Knock-in standard error (USD)',s.knock_in.standard_error],
       ['Knock-in 95% interval',interval(s.knock_in)],
     ]}/>
   </Panel>
 </>
}
function AsianView({result}:{result:AsianResult}){
 const replicates=result.sobol.replicate_values;
 return <>
   <SobolPanel result={result.sobol} title="Arithmetic Asian valuation"/>
   {replicates.length>0&&<Panel title="Independent scramble estimates">
     <Chart data={[{...line(replicates.map((_,i)=>i+1),replicates,'Price'),mode:'markers'}]}
       x="Scramble" y="Option value · USD"/>
   </Panel>}
   <Panel title="Fixing schedule" tag="Equal weights">
     <Table headers={['Measure','Result']} rows={[
       ['Fixings',String(result.fixing_times.length)],
       ['First fixing (years)',result.fixing_times[0]],
       ['Last fixing (years)',result.fixing_times[result.fixing_times.length-1]],
       ['Gaussian path construction',result.bridge?'Brownian bridge':'Chronological increments'],
     ]}/>
   </Panel>
 </>
}
function BasketView({result}:{result:BasketResult}){
 const e=result.estimate;
 return <>
   <Panel title="Arithmetic basket valuation" tag="USD per basket" wide>
     <Table headers={['Measure','Result']} rows={[
       ['Arithmetic basket price',e.value],
       ['Geometric basket reference',e.geometric_reference],
       ['Estimation method',e.method==='monte_carlo'?'Antithetic Monte Carlo':e.method==='analytical'?'Single-asset formula':'Deterministic payoff'],
       ['Conditional 95% interval',e.confidence_interval?e.confidence_interval.map(x=>num(x)).join(' to '):'Unavailable for this sample'],
     ]}/>
   </Panel>
   {result.sobol&&<SobolPanel result={result.sobol}/>}
   <Panel title="Correlated asset paths" tag="One joint realization">
     <Chart data={result.spot_paths.map((p,i)=>line(result.times,p,'Asset '+(i+1),
       ['#84a9ef','#81b99e','#e3b46f','#baa0cf','#72c4cb','#cf9a8d'][i]))} x="Time · years" y="Normalized spot"/>
   </Panel>
   <Panel title="Simulation diagnostics">
     <Table headers={['Measure','Result']} rows={[
       ['Independent valuation observations',num(e.observations,0)],
       ['Pilot paths used',num(e.pilot_paths,0)],
       ['Correlation rank',num(result.correlation_rank,0)],
       ...(e.valuation_paths>0?[
         ['Unadjusted estimate (USD)',e.raw_value],
         ['Unadjusted standard error (USD)',e.raw_standard_error],
         ['Adjusted standard error (USD)',e.standard_error],
         ['Geometric control coefficient',e.control_coefficient],
       ]:[]),
     ]}/>
   </Panel>
 </>
}
function FFTStrip({p}:{p:FFTComparison}){
 const reference={Heston:'Gauss–Legendre',BSM:'Black–Scholes–Merton',Merton:'Poisson series'}[p.model];
 return <>
   <Panel title={p.model+' FFT strike comparison'} tag="Carr–Madan and reference" wide>
     <Chart data={[
       line(p.strikes,p.reference,reference,'#e3b46f'),
       line(p.strikes,p.prices,'FFT','#80bcdf'),
     ]} x="Strike · USD" y="Option value · USD"/>
   </Panel>
   <Panel title="FFT grid diagnostics" tag="Maximum differences · USD" wide>
     <Table headers={['Measure','USD']} rows={[
       ['FFT vs '+reference,p.max_reference_difference.toExponential(3)],
       ...(p.max_truncation_bound===undefined?[]:[['Poisson truncation bound',p.max_truncation_bound.toExponential(3)]]),
       ['Higher frequency cutoff and finer strike spacing',p.max_cutoff_difference.toExponential(3)],
       ['Wider log-strike period at fixed strike spacing',p.max_period_difference.toExponential(3)],
     ]}/>
     {p.jump_count_range&&<p>Poisson counts {p.jump_count_range[0]} to {p.jump_count_range[1]} retained.</p>}
     <Table headers={['Grid','FFT points','Frequency spacing']} rows={p.grids.map((grid,i)=>[
       ['Base','Higher cutoff','Wider period'][i],num(grid.points,0),String(grid.frequency_step),
     ])}/>
   </Panel>
 </>
}
function MCSensitivitiesPanel({mc}:{mc:MCSensitivitiesResult}){
 const measures=[
  ['price','Price'],
  ['delta','Delta'],
  ['gamma','Gamma'],
  ['vega','Vega'],
 ] as const;
 const methodName={pathwise:'Pathwise',likelihood_ratio:'Likelihood ratio',finite_difference:'CRN finite difference'}[mc.method];
 const precision=(value:number)=>value!==0&&Math.abs(value)<1e-4?value.toExponential(4):num(value,5);
 return <Panel title="Monte Carlo sensitivities" tag={`${methodName} · ${mc.payoff} · ${num(mc.paths,0)} paths`} wide>
  <Table
   headers={['Measure','Estimate ± SE','Closed-form reference','Difference','z-score']}
   rows={measures.map(([key,label])=>{
    const est=mc[key];
    const ref=mc.reference[key];
    if(!est){
     return [label,`Unavailable — ${mc.unavailable[key]??'Not defined for this estimator'}`,precision(ref),'—','—'];
    }
    const diff=est.value-ref;
    const z=est.standard_error>0?num(diff/est.standard_error,2):'—';
    return [label,`${precision(est.value)} ± ${est.standard_error.toExponential(2)}`,precision(ref),precision(diff),z];
   })}
  />
  <p>Seed {mc.seed} · antithetic {mc.antithetic?'on':'off'}{mc.bump!==undefined?` · bump ${mc.bump}`:''}.</p>
 </Panel>;
}
function Methods({p}:{p:Pricing}){
 const precision=(value:number)=>value!==0&&Math.abs(value)<.0001?value.toExponential(4):value;
 return <Table headers={['Pricing method','Value (USD)','Δ vs analytical']} rows={[[ 'Black–Scholes–Merton',precision(p.analytical),'—'],['Monte Carlo · antithetic',precision(p.mc.value),precision(p.mc.value-p.analytical)],['Crank–Nicolson · '+p.pde_grid.n+' × '+p.pde_grid.steps,precision(p.pde),precision(p.pde-p.analytical)]]}/>}
