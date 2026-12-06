import type {SobolSettings} from './types';

export const sobolDefaults:SobolSettings={points_per_scramble:4096,scrambles:16};

export function SobolInputs({config,onChange}:{config:SobolSettings;onChange:(settings:SobolSettings)=>void}){
 return <>
   <label>Points per scramble<select value={config.points_per_scramble}
     onChange={e=>onChange({...config,points_per_scramble:+e.target.value})}>
     {[256,512,1024,2048,4096,8192,16384].map(n=><option key={n}>{n}</option>)}
   </select></label>
   <label>Independent scrambles<input type="number" required step="1" min="8" max="32"
     value={Number.isFinite(config.scrambles)?config.scrambles:''}
     onChange={e=>onChange({...config,scrambles:e.target.valueAsNumber})}/></label>
 </>;
}
