import type {BasketSettings} from './types';

const fields=[
 {key:'spot',label:'Spot (USD)',min:1,max:10000},
 {key:'dividend',label:'Dividend yield',min:0,max:.2},
 {key:'vol',label:'Volatility',min:0,max:1},
 {key:'quantity',label:'Quantity',min:0,max:1000},
] as const;

export function BasketInputs({basket,onChange}:{basket:BasketSettings;onChange:(value:BasketSettings)=>void}){
 const {assets,correlation}=basket;
 function add(){
   onChange({
     assets:[...assets,{spot:100,dividend:.01,vol:.2,quantity:.25}],
     correlation:[...correlation.map(row=>[...row,0]),[...assets.map(()=>0),1]],
   });
 }
 function remove(index:number){
   onChange({
     assets:assets.filter((_,i)=>i!==index),
     correlation:correlation.filter((_,i)=>i!==index).map(row=>row.filter((_,i)=>i!==index)),
   });
 }
 function setCorrelation(i:number,j:number,value:number){
   onChange({...basket,correlation:correlation.map((row,r)=>row.map((cell,c)=>
     (r===i&&c===j)||(r===j&&c===i)?value:cell))});
 }
 return <>
   <fieldset><legend>Basket assets</legend>
     {assets.map((asset,i)=><div className="position" key={i}>
       <h3>Asset {i+1}</h3>
       {fields.map(({key,label,min,max})=><label key={key}>{label}<input
         aria-label={label+' for asset '+(i+1)} required type="number" step="any" min={min} max={max}
         value={Number.isFinite(asset[key])?asset[key]:''}
         onChange={event=>onChange({...basket,assets:assets.map((a,j)=>j===i?{...a,[key]:event.target.valueAsNumber}:a)})}
       /></label>)}
       <button type="button" disabled={assets.length===2} onClick={()=>remove(i)} aria-label={'Remove asset '+(i+1)}>Remove</button>
     </div>)}
     <button type="button" disabled={assets.length===6} onClick={add}>Add asset</button>
   </fieldset>
   <fieldset><legend>Pair correlations</legend>
     {correlation.flatMap((row,i)=>row.slice(i+1).map((value,offset)=>{
       const j=i+offset+1;
       return <label key={i+'-'+j}>Assets {i+1} and {j+1}<input aria-label={'Correlation '+(i+1)+' and '+(j+1)}
         required type="number" step="any" min="-1" max="1" value={Number.isFinite(value)?value:''}
         onChange={event=>setCorrelation(i,j,event.target.valueAsNumber)}/></label>;
     }))}
   </fieldset>
 </>;
}
