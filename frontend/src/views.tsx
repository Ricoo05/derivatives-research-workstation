import {useState,type ReactNode} from 'react';
import {Chart,line} from './Chart';
import {num,hestonSchemes,type Workbench,type BasketResult,type AsianResult,type BarrierResult,type LookbackResult,type SobolResult,type Pricing,type FFTComparison,type AmericanPricing,type LSMEstimate,type Surface,type Calibration,type SABRCalibration,type Risk,type Hedge,type Result} from './types';
export function Panel({title,tag,children,wide=false}:{title:string;tag?:string;children:ReactNode;wide?:boolean}){
 return <section className={'panel '+(wide?'wide':'')}><header><h2>{title}</h2><small>{tag}</small><button className="expand" title={'Expand '+title} aria-label={'Expand '+title} onClick={e=>{if(document.fullscreenElement)void document.exitFullscreen();else void e.currentTarget.closest('section')?.requestFullscreen()}}>⛶</button></header>{children}</section>
}
function Table({headers,rows}:{headers:string[];rows:(string|number)[][]}){return <div className="scroll"><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((row,i)=><tr key={i}>{row.map((cell,j)=><td key={j}>{typeof cell==='number'?num(cell):cell}</td>)}</tr>)}</tbody></table></div>}
function Curve({p}:{p:Pricing}){const n=p.convergence.map(v=>v.paths);return <Chart data={[line(n,p.convergence.map(v=>v.high),'Upper 95%','#6388ac'),{...line(n,p.convergence.map(v=>v.low),'Lower 95%','#6388ac'),fill:'tonexty',fillcolor:'rgba(90,136,182,.18)'},line(n,n.map(()=>p.analytical),'Analytical','#e3b46f'),line(n,p.convergence.map(v=>v.value),'Monte Carlo','#80bcdf')]} x="Paths" y="Option value · USD" height={210}/>}
function SurfacePlot({s,select,height=225}:{s:Surface;select?:(t:number)=>void;height?:number}){return <Chart data={[{type:'surface',x:s.strikes,y:s.tenors,z:s.vol.map(row=>row.map(v=>v*100)),showscale:false,colorscale:[[0,'#445888'],[.45,'#538ba0'],[.8,'#75b794'],[1,'#c7cb84']],contours:{x:{show:true,color:'#35536b'},y:{show:true,color:'#35536b'}}}]} surface height={height} onSelect={select?p=>select(p.y):undefined}/>}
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
   <Panel title="MC convergence" tag="European BSM · 95% CI"><Curve p={w.pricing}/></Panel>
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
 if(mod==='pricing'){const p=d as Pricing;return <><Panel title="European option valuation" tag="USD per option" wide><Methods p={p}/></Panel>{p.sobol&&<SobolPanel result={p.sobol} reference={p.analytical}/>} {p.fft&&<FFTStrip p={p.fft}/>}<Panel title="Payoff and present value"><Chart data={[line(p.spots,p.curve,'Present value'),line(p.spots,p.payoff,'Expiry payoff','#81b99e')]} x="Spot · USD" y="Value · USD"/></Panel><Panel title="Monte Carlo convergence" tag="95% interval"><Curve p={p}/></Panel><Panel title="Financial sensitivities" tag="per unit change" wide><Table headers={['Sensitivity','Value']} rows={Object.entries(p.greeks)}/></Panel></>}
 if(mod==='surface'){const s=d as Surface;const i=Math.max(0,s.tenors.indexOf(tenor));return <><Panel title="Implied volatility surface" tag="Drag to rotate" wide><SurfacePlot s={s} select={setTenor} height={355}/></Panel><Panel title="Smile cross-section"><label className="inline">Maturity <select value={s.tenors[i]} onChange={e=>setTenor(+e.target.value)}>{s.tenors.map(t=><option key={t} value={t}>{t} years</option>)}</select></label><Chart data={[line(s.strikes,s.vol[i].map(v=>100*v),'Implied vol')]} x="Strike · USD" y="Implied volatility · %"/></Panel><Panel title="Discrete arbitrage diagnostics" tag="sampled grid"><Table headers={['Check','Violations']} rows={Object.entries(s.violations).map(([k,v])=>[k,v===null?'Insufficient overlap':String(v)])}/></Panel><Panel wide title="Volatility grid" tag="annualized %"><Table headers={['Years',...s.strikes.map(k=>num(k,1))]} rows={s.vol.map((v,j)=>[s.tenors[j],...v.map(x=>100*x)])}/></Panel></>}
 if(mod==='calibration'&&'model' in d&&d.model==='SABR')return <SABRCalibrationView fit={d}/>;
 if(mod==='calibration'){const c=d as Calibration;return <><Panel wide title="Heston parameter fit" tag={c.success?'Solver converged':'Solver failed'}><p>{c.message}</p><Table headers={['Parameter','Estimate']} rows={['Mean reversion κ','Long-run variance θ','Vol of vol ξ','Correlation ρ','Initial variance v₀'].map((n,i)=>[n,c.parameters[i]])}/></Panel><Panel title="Price residuals" tag="USD"><Chart data={[{type:'heatmap',z:c.residuals,colorscale:'RdBu'}]} x="Strike index" y="Tenor index"/></Panel><Panel title="Fit diagnostics"><Table headers={['Measure','Result']} rows={[[ 'Price RMSE',c.rmse.toExponential(3)],['Evaluations',String(c.evaluations)],['Jacobian rank',c.rank===undefined?'Unavailable':String(c.rank)+' / 5'],['Jacobian condition',c.condition??'Rank deficient'],['Integration refinement (USD)',c.refinement_error?.toExponential(2)??'Unavailable']]}/></Panel></>}
 if(mod==='hedging'){const h=d as Hedge;const t=h.trace.map(v=>v[0]);return <><Panel wide title="Hedge cash account" tag="First simulated path"><Chart data={[line(t,h.trace.map(r=>r[1]),'Underlying'),line(t,h.trace.map(r=>r[4]),'Cash','#87b69a'),line(t,h.trace.map(r=>r[2]),'Option liability','#c6a371')]} x="Time · years" y="USD"/></Panel><Panel title="Hedging error distribution"><Chart data={[hist(h.errors,'Hedging error')]} x="Final hedging error · USD" y="Paths"/></Panel><Panel title="Replication diagnostics"><Table headers={['Measure','USD']} rows={[[ 'Mean error',h.mean],['RMS error',h.rms],['Mean cost',h.mean_cost],['95% loss',h.loss95]]}/></Panel></>}
 const b=d as Risk;
 return <><Panel wide title={mod==='risk'?'Portfolio exposures':'Hypothetical stress revaluation'} tag="Single underlying · USD"><Table headers={['Instrument','Strike','Years','Quantity','Base NPV',...(mod==='risk'?['Delta','Vega']:['Stressed NPV','P&L'])]} rows={b.rows.map((r,i)=>[r.call?'Call':'Put',r.strike,r.years,r.quantity,r.value,...(mod==='risk'?[r.delta,r.vega]:[r.value+b.impact[i],b.impact[i]])])}/></Panel><Panel title={mod==='risk'?'Portfolio loss distribution':'Instrument impact'}><Chart data={mod==='risk'?[hist(b.losses,'Revaluation loss')]:[{type:'bar',x:b.rows.map((r,i)=>(r.call?'Call ':'Put ')+(i+1)),y:b.impact,marker:{color:'#76aaba'}}]} x={mod==='risk'?'Loss · USD':'Instrument'} y={mod==='risk'?'Scenarios':'Stress P&L · USD'}/></Panel><Panel title={mod==='risk'?'Risk measures':'Scenario summary'}><Table headers={['Measure','USD']} rows={mod==='risk'?[[ 'Portfolio NPV',b.npv],['Full revaluation VaR',b.var],['Expected shortfall',b.es],['Delta-normal VaR',b.delta_normal_var]]:[['Base NPV',b.npv],['Stressed NPV',b.npv+b.scenario_pnl],['Full revaluation P&L',b.scenario_pnl],['Delta-gamma-vega P&L',b.approximation]]}/></Panel></>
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
function Methods({p}:{p:Pricing}){return <Table headers={['Pricing method','Value (USD)','Δ vs analytical']} rows={[[ 'Black–Scholes–Merton',p.analytical,'—'],['Monte Carlo · antithetic',p.mc.value,p.mc.value-p.analytical],['Crank–Nicolson',p.pde,p.pde-p.analytical]]}/>}
