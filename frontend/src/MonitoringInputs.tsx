import type {PathMonitoring} from './types';

export function MonitoringInputs({config,onChange}:{config:PathMonitoring;onChange:(value:PathMonitoring)=>void}){
 return <>
   <label>Monitoring<select value={config.monitoring}
     onChange={e=>onChange({monitoring:e.target.value==='discrete'?'discrete':'continuous',dates:config.dates})}>
     <option value="continuous">Continuous</option><option value="discrete">Discrete</option>
   </select></label>
   {config.monitoring==='discrete'&&<label>Future monitoring dates<input
     type="number" required min="1" max="252" step="1"
     value={Number.isFinite(config.dates)?config.dates:''}
     onChange={e=>onChange({monitoring:config.monitoring,dates:e.target.valueAsNumber})}/>
   </label>}
 </>;
}
