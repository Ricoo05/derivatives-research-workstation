import {useState} from 'react';
import {api,type MarketSnapshot,type MarketSnapshotSummary} from './types';

const SAMPLE_CSV=`years,strike,call_price
0.25,90,11.546594
0.25,100,4.548856
0.25,110,0.963903
0.50,90,13.068872
0.50,100,6.408655
0.50,110,2.262872
1.00,90,15.399632
1.00,100,9.074059
1.00,110,4.558921`;

export function MarketSnapshotPanel({
 snapshots,
 selectedId,
 selectedDetail,
 onSelect,
 onImported,
 onNotice,
 onError,
}:{
 snapshots:MarketSnapshotSummary[];
 selectedId:string|null;
 selectedDetail:MarketSnapshot|null;
 onSelect:(id:string|null)=>void;
 onImported:(snapshot:MarketSnapshot)=>void;
 onNotice:(message:string)=>void;
 onError:(message:string)=>void;
}){
 const [symbol,setSymbol]=useState('SYN-CSV');
 const [source,setSource]=useState('User CSV chain');
 const [asOf,setAsOf]=useState('2026-12-20T00:00:00Z');
 const [spot,setSpot]=useState('100');
 const [rate,setRate]=useState('0.035');
 const [dividend,setDividend]=useState('0.012');
 const [csvText,setCsvText]=useState(SAMPLE_CSV);
 const [importing,setImporting]=useState(false);
 const [exporting,setExporting]=useState(false);
 const [importOpen,setImportOpen]=useState(false);

 async function handleImport(e:React.FormEvent){
  e.preventDefault();
  setImporting(true);
  onError('');
  onNotice('');
  try{
   const created=await api<MarketSnapshot>('market-snapshots/import',{
    symbol:symbol.trim().toUpperCase(),
    source:source.trim(),
    as_of:asOf.trim(),
    currency:'USD',
    spot:Number(spot),
    rate:Number(rate),
    dividend:Number(dividend),
    csv:csvText,
   });
   onImported(created);
   setImportOpen(false);
   onNotice(`Imported snapshot ${created.symbol} (${created.id.slice(0,12)}) · ${created.provenance}`);
  }catch(err){
   onError(String(err));
  }finally{
   setImporting(false);
  }
 }

 async function handleFile(e:React.ChangeEvent<HTMLInputElement>){
  const file=e.target.files?.[0];
  if(!file)return;
  try{
   const text=await file.text();
   setCsvText(text);
  }catch(err){
   onError(String(err));
  }
 }

 async function exportParquet(){
  if(!selectedId)return;
  setExporting(true);
  onError('');
  try{
   const response=await fetch(`/api/market-snapshots/${encodeURIComponent(selectedId)}/parquet`);
   if(response.status===501){
    const payload=await response.json().catch(()=>({detail:'Parquet export requires pyarrow'}));
    onNotice(typeof payload.detail==='string'?payload.detail:'Parquet export requires pyarrow');
    return;
   }
   if(!response.ok){
    const payload=await response.json().catch(()=>({detail:response.statusText}));
    throw Error(typeof payload.detail==='string'?payload.detail:JSON.stringify(payload.detail));
   }
   const blob=await response.blob();
   const url=URL.createObjectURL(blob);
   const a=document.createElement('a');
   a.href=url;
   a.download=`${selectedId}.parquet`;
   a.click();
   setTimeout(()=>URL.revokeObjectURL(url),1000);
   onNotice(`Exported ${selectedId.slice(0,12)}.parquet`);
  }catch(err){
   onError(String(err));
  }finally{
   setExporting(false);
  }
 }

 return <div className="market-panel">
  <div className="market-row">
   <label>Market snapshot
    <select aria-label="Market snapshot" value={selectedId??''} onChange={e=>onSelect(e.target.value||null)}>
     <option value="">SYN-EQ-01 · Synthetic simulation data</option>
     {snapshots.map(snap=><option key={snap.id} value={snap.id}>
      {snap.symbol} · {snap.id.slice(0,12)} · {snap.provenance}
     </option>)}
    </select>
   </label>
   <button type="button" onClick={()=>setImportOpen(v=>!v)} aria-expanded={importOpen}>
    {importOpen?'Hide CSV import':'Import CSV chain'}
   </button>
   {selectedId&&<button type="button" onClick={()=>void exportParquet()} disabled={exporting}>
    {exporting?'Exporting…':'Export Parquet'}
   </button>}
  </div>
  {selectedDetail&&<div className="market-meta">
   <span>Provenance: <strong>{selectedDetail.provenance}</strong></span>
   <span>Symbol: <code>{selectedDetail.symbol}</code></span>
   <span>Source: {selectedDetail.source}</span>
   <span>Spot {selectedDetail.settings.spot} · Rate {selectedDetail.settings.rate} · Div {selectedDetail.settings.dividend}</span>
   <span>Grid {selectedDetail.chain.tenors.length} × {selectedDetail.chain.strikes.length}</span>
  </div>}
  {importOpen&&<form className="market-import-form" onSubmit={e=>void handleImport(e)}>
   <div className="market-import-grid">
    <label>Symbol<input required pattern="^[A-Z][A-Z0-9.-]{0,19}$" value={symbol} onChange={e=>setSymbol(e.target.value)}/></label>
    <label>Source<input required maxLength={120} value={source} onChange={e=>setSource(e.target.value)}/></label>
    <label>As of (UTC)<input required value={asOf} onChange={e=>setAsOf(e.target.value)}/></label>
    <label>Snapshot spot (USD)<input required type="number" step="any" min="1" max="10000" value={spot} onChange={e=>setSpot(e.target.value)}/></label>
    <label>Snapshot rate<input required type="number" step="any" min="-0.1" max="0.25" value={rate} onChange={e=>setRate(e.target.value)}/></label>
    <label>Snapshot dividend<input required type="number" step="any" min="0" max="0.2" value={dividend} onChange={e=>setDividend(e.target.value)}/></label>
   </div>
   <div className="market-csv-file">
    <label>Upload CSV file<input type="file" accept=".csv,text/csv" onChange={e=>void handleFile(e)}/></label>
   </div>
   <label className="market-csv-label">Call chain CSV (years,strike,call_price)
    <textarea rows={5} required value={csvText} onChange={e=>setCsvText(e.target.value)}/>
   </label>
   <div className="market-import-actions">
    <button type="submit" className="primary" disabled={importing}>{importing?'Importing…':'Import snapshot'}</button>
   </div>
  </form>}
 </div>;
}
