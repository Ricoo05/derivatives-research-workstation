import {useEffect,useId,useMemo,useRef,useState,type ReactNode} from 'react';
import {num} from './types';

export interface GridColumn<Row>{
 key:string;
 label:string;
 align?:'left'|'right';
 width?:number;
 decimals?:number;
 value:(row:Row,index:number)=>string|number|null|undefined;
 format?:(val:string|number|null|undefined,row:Row)=>string;
 render?:(row:Row,index:number)=>ReactNode;
}

export interface GridSummaryMetric<Row>{
 label:string;
 compute:(rows:Row[])=>number;
 decimals?:number;
}

interface GridPrefs{
 order:string[];
 hidden:string[];
 widths:Record<string,number>;
}

interface SortState{
 key:string;
 dir:'asc'|'desc';
}

const MIN_COL_WIDTH=64;
const MAX_COL_WIDTH=420;
const SELECT_COL_WIDTH=34;
const STORAGE_PREFIX='derivws.grid.v1.';

function readPrefs(gridId:string):Partial<GridPrefs>{
 try{
  const raw=localStorage.getItem(STORAGE_PREFIX+gridId);
  const saved:unknown=raw?JSON.parse(raw):null;
  return saved&&typeof saved==='object'&&!Array.isArray(saved)?saved as Partial<GridPrefs>:{};
 }catch{
  return {};
 }
}

function writePrefs(gridId:string,prefs:GridPrefs){
 try{
  localStorage.setItem(STORAGE_PREFIX+gridId,JSON.stringify(prefs));
 }catch{
  // Ignore storage unavailability in restricted browser contexts.
 }
}

function reconcileOrder(saved:unknown,defaults:string[]):string[]{
 if(!Array.isArray(saved))return defaults;
 const valid=[...new Set(saved.filter((k):k is string=>typeof k==='string'&&defaults.includes(k)))];
 const missing=defaults.filter(k=>!valid.includes(k));
 return [...valid,...missing];
}

function reconcileHidden(saved:unknown,order:string[]):string[]{
 if(!Array.isArray(saved))return [];
 const valid=[...new Set(saved.filter((k):k is string=>typeof k==='string'&&order.includes(k)))];
 return valid.length>=order.length?valid.slice(0,order.length-1):valid;
}

function reconcileWidths(saved:unknown,order:string[]):Record<string,number>{
 if(!saved||typeof saved!=='object')return {};
 const out:Record<string,number>={};
 for(const key of order){
  const w=(saved as Record<string,unknown>)[key];
  if(typeof w==='number'&&Number.isFinite(w)){
   out[key]=Math.min(MAX_COL_WIDTH,Math.max(MIN_COL_WIDTH,Math.round(w)));
  }
 }
 return out;
}

function csvCell(value:string|number|null|undefined):string{
 if(value===null||value===undefined)return '';
 if(typeof value==='number'){
  return Number.isFinite(value)?String(value):'';
 }
 const text=String(value);
 const trimmedStart=text.replace(/^[\s\u0000-\u001f]+/,'');
 const needsPrefix=/^[=+\-@\t\r\n]/.test(text)||/^[=+\-@]/.test(trimmedStart);
 const safe=needsPrefix?`'${text}`:text;
 return /[",\n\r]/.test(safe)?`"${safe.replace(/"/g,'""')}"`:safe;
}

function compareValues(a:string|number|null|undefined,b:string|number|null|undefined):number{
 const aEmpty=a===null||a===undefined||a==='';
 const bEmpty=b===null||b===undefined||b==='';
 if(aEmpty&&bEmpty)return 0;
 if(aEmpty)return 1;
 if(bEmpty)return -1;
 if(typeof a==='number'&&typeof b==='number'){
  if(Number.isNaN(a)&&Number.isNaN(b))return 0;
  if(Number.isNaN(a))return 1;
  if(Number.isNaN(b))return -1;
  return a-b;
 }
 return String(a).localeCompare(String(b),undefined,{numeric:true,sensitivity:'base'});
}

export function DataGrid<Row>({
 gridId,
 caption,
 rows,
 columns,
 rowKey,
 rowLabel,
 summaryMetric,
}:{
 gridId:string;
 caption:string;
 rows:Row[];
 columns:GridColumn<Row>[];
 rowKey?:(row:Row,index:number)=>string;
 rowLabel?:(row:Row,index:number)=>string;
 summaryMetric?:GridSummaryMetric<Row>;
}){
 const defaultOrder=useMemo(()=>columns.map(c=>c.key),[columns]);
 const columnMap=useMemo(()=>new Map(columns.map(c=>[c.key,c])),[columns]);

 const [order,setOrder]=useState<string[]>(()=>reconcileOrder(readPrefs(gridId).order,defaultOrder));
 const [hidden,setHidden]=useState<string[]>(()=>reconcileHidden(readPrefs(gridId).hidden,defaultOrder));
 const [widths,setWidths]=useState<Record<string,number>>(()=>reconcileWidths(readPrefs(gridId).widths,defaultOrder));
 const [sort,setSort]=useState<SortState|null>(null);
 const [filter,setFilter]=useState('');
 const [selected,setSelected]=useState<string[]>([]);
 const [colsOpen,setColsOpen]=useState(false);
 const [dragKey,setDragKey]=useState<string|null>(null);
 const [dropTarget,setDropTarget]=useState<string|null>(null);

 const popoverId=useId();
 const filterId=useId();
 const colsWrapRef=useRef<HTMLDivElement>(null);
 const colsBtnRef=useRef<HTMLButtonElement>(null);
 const selectAllRef=useRef<HTMLInputElement>(null);
 const endResize=useRef<(()=>void)|null>(null);

 useEffect(()=>()=>endResize.current?.(),[]);

 useEffect(()=>{
  setOrder(prev=>reconcileOrder(prev,defaultOrder));
  setHidden(prev=>reconcileHidden(prev,defaultOrder));
 },[defaultOrder]);

 useEffect(()=>{
  writePrefs(gridId,{order,hidden,widths});
 },[gridId,order,hidden,widths]);

 useEffect(()=>{
  if(!colsOpen)return;
  function onKey(e:KeyboardEvent){
   if(e.key==='Escape'){
    e.stopPropagation();
    setColsOpen(false);
    colsBtnRef.current?.focus();
   }
  }
  function onPointerDown(e:MouseEvent){
   if(colsWrapRef.current&&!colsWrapRef.current.contains(e.target as Node)){
    setColsOpen(false);
   }
  }
  window.addEventListener('keydown',onKey);
  window.addEventListener('mousedown',onPointerDown);
  return()=>{
   window.removeEventListener('keydown',onKey);
   window.removeEventListener('mousedown',onPointerDown);
  };
 },[colsOpen]);

 const indexedRows=useMemo(()=>rows.map((row,index)=>({
  row,
  index,
  id:rowKey?rowKey(row,index):String(index),
 })),[rows,rowKey]);

 useEffect(()=>{
  const valid=new Set(indexedRows.map(r=>r.id));
  setSelected(prev=>prev.filter(id=>valid.has(id)));
 },[indexedRows]);

 const visibleColumns=useMemo(
  ()=>order.filter(k=>!hidden.includes(k)).map(k=>columnMap.get(k)!).filter(Boolean),
  [order,hidden,columnMap],
 );

 const formatCell=(col:GridColumn<Row>,raw:string|number|null|undefined,row:Row):string=>{
  if(col.format)return col.format(raw,row);
  if(raw===null||raw===undefined)return '—';
  if(typeof raw==='number')return num(raw,col.decimals??4);
  return String(raw);
 };

 const filteredRows=useMemo(()=>{
  const q=filter.trim().toLowerCase();
  if(!q)return indexedRows;
  return indexedRows.filter(item=>columns.some(col=>{
   const raw=col.value(item.row,item.index);
   const display=formatCell(col,raw,item.row);
   return String(raw??'').toLowerCase().includes(q)||display.toLowerCase().includes(q);
  }));
 },[indexedRows,columns,filter]);

 const sortedRows=useMemo(()=>{
  if(!sort)return filteredRows;
  const col=columnMap.get(sort.key);
  if(!col)return filteredRows;
  const factor=sort.dir==='asc'?1:-1;
  return [...filteredRows].sort((a,b)=>{
   const cmp=compareValues(col.value(a.row,a.index),col.value(b.row,b.index));
   return cmp!==0?cmp*factor:a.index-b.index;
  });
 },[filteredRows,sort,columnMap]);

 const selectedSet=useMemo(()=>new Set(selected),[selected]);
 const visibleIds=useMemo(()=>sortedRows.map(r=>r.id),[sortedRows]);
 const visibleSelectedCount=useMemo(
  ()=>visibleIds.filter(id=>selectedSet.has(id)).length,
  [visibleIds,selectedSet],
 );
 const allVisibleSelected=visibleIds.length>0&&visibleSelectedCount===visibleIds.length;
 const someVisibleSelected=visibleSelectedCount>0&&!allVisibleSelected;

 useEffect(()=>{
  if(selectAllRef.current){
   selectAllRef.current.indeterminate=someVisibleSelected;
  }
 },[someVisibleSelected]);

 function toggleSort(key:string){
  setSort(prev=>{
   if(!prev||prev.key!==key)return {key,dir:'asc'};
   if(prev.dir==='asc')return {key,dir:'desc'};
   return null;
  });
 }

 function toggleVisible(key:string){
  setHidden(prev=>{
   if(prev.includes(key))return prev.filter(k=>k!==key);
   if(order.length-prev.length<=1)return prev;
   return [...prev,key];
  });
 }

 function moveColumn(key:string,delta:-1|1){
  setOrder(prev=>{
   const idx=prev.indexOf(key);
   const nextIdx=idx+delta;
   if(idx<0||nextIdx<0||nextIdx>=prev.length)return prev;
   const copy=[...prev];
   [copy[idx],copy[nextIdx]]=[copy[nextIdx],copy[idx]];
   return copy;
  });
 }

 function reorderColumn(fromKey:string,toKey:string){
  if(!fromKey||fromKey===toKey)return;
  setOrder(prev=>{
   const fromIdx=prev.indexOf(fromKey);
   const toIdx=prev.indexOf(toKey);
   if(fromIdx<0||toIdx<0)return prev;
   const copy=[...prev];
   const [moved]=copy.splice(fromIdx,1);
   copy.splice(toIdx,0,moved);
   return copy;
  });
 }

 function startResize(key:string,startX:number,thEl:HTMLElement|null){
  const initial=widths[key]??Math.round(thEl?.getBoundingClientRect().width||columnMap.get(key)?.width||112);
  endResize.current?.();
  const onMove=(e:MouseEvent)=>{
   const dx=e.clientX-startX;
   const next=Math.min(MAX_COL_WIDTH,Math.max(MIN_COL_WIDTH,Math.round(initial+dx)));
   setWidths(prev=>({...prev,[key]:next}));
  };
  const onUp=()=>{
   window.removeEventListener('mousemove',onMove);
   window.removeEventListener('mouseup',onUp);
   window.removeEventListener('blur',onUp);
   endResize.current=null;
  };
  endResize.current=onUp;
  window.addEventListener('mousemove',onMove);
  window.addEventListener('mouseup',onUp);
  window.addEventListener('blur',onUp);
 }

 function resizeByKey(key:string,delta:number){
  setWidths(prev=>{
   const base=prev[key]??columnMap.get(key)?.width??112;
   const next=Math.min(MAX_COL_WIDTH,Math.max(MIN_COL_WIDTH,base+delta));
   return {...prev,[key]:next};
  });
 }

 function resetColumnWidth(key:string){
  setWidths(prev=>{
   const copy={...prev};
   delete copy[key];
   return copy;
  });
 }

 function resetColumns(){
  setOrder(defaultOrder);
  setHidden([]);
  setWidths({});
 }

 function toggleRow(id:string){
  setSelected(prev=>prev.includes(id)?prev.filter(x=>x!==id):[...prev,id]);
 }

 function toggleAllVisible(){
  if(allVisibleSelected){
   const visibleSet=new Set(visibleIds);
   setSelected(prev=>prev.filter(id=>!visibleSet.has(id)));
  }else{
   setSelected(prev=>{
    const next=new Set(prev);
    for(const id of visibleIds)next.add(id);
    return [...next];
   });
  }
 }

 function exportCSV(){
  const header=visibleColumns.map(col=>csvCell(col.label)).join(',');
  const lines=sortedRows.map(item=>visibleColumns.map(col=>csvCell(col.value(item.row,item.index))).join(','));
  const csv=[header,...lines].join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');
  a.href=url;
  a.download=`derivws-${gridId}.csv`;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
 }

 const selectedRows=useMemo(
  ()=>indexedRows.filter(item=>selectedSet.has(item.id)).map(item=>item.row),
  [indexedRows,selectedSet],
 );

 const hasCustomWidths=visibleColumns.some(c=>widths[c.key]!==undefined);
 const totalFixedWidth=SELECT_COL_WIDTH+visibleColumns.reduce((acc,c)=>acc+(widths[c.key]??c.width??112),0);

 return <div className="grid-wrap">
  <div className="grid-toolbar">
   <label className="grid-filter" htmlFor={filterId}>
    <span className="sr-only">Filter {caption}</span>
    <input
     id={filterId}
     type="search"
     placeholder="Filter rows…"
     aria-label={'Filter '+caption}
     value={filter}
     onChange={e=>setFilter(e.target.value)}
    />
   </label>
   {filter&&<button type="button" className="grid-btn" onClick={()=>setFilter('')}>Clear filter</button>}
   <div className="grid-cols-wrap" ref={colsWrapRef}>
    <button
     ref={colsBtnRef}
     type="button"
     className="grid-btn"
     aria-expanded={colsOpen}
     aria-haspopup="true"
     aria-controls={popoverId}
     onClick={()=>setColsOpen(v=>!v)}
    >
     Columns ({visibleColumns.length}/{columns.length})
    </button>
    {colsOpen&&<div id={popoverId} className="grid-cols-popover" role="region" aria-label="Column visibility and order">
     <div className="grid-cols-head">
      <span>Columns</span>
      <button type="button" className="grid-link" onClick={resetColumns}>Reset</button>
     </div>
     <ul className="grid-cols-list">
      {order.map((key,idx)=>{
       const col=columnMap.get(key);
       if(!col)return null;
       const isVisible=!hidden.includes(key);
       const disableHide=isVisible&&visibleColumns.length<=1;
       return <li key={key}>
        <label>
         <input
          type="checkbox"
          checked={isVisible}
          disabled={disableHide}
          onChange={()=>toggleVisible(key)}
         />
         <span>{col.label}</span>
        </label>
        <div className="grid-cols-move">
         <button
          type="button"
          className="grid-icon-btn"
          aria-label={`Move ${col.label} left`}
          disabled={idx===0}
          onClick={()=>moveColumn(key,-1)}
         >←</button>
         <button
          type="button"
          className="grid-icon-btn"
          aria-label={`Move ${col.label} right`}
          disabled={idx===order.length-1}
          onClick={()=>moveColumn(key,1)}
         >→</button>
        </div>
       </li>;
      })}
     </ul>
    </div>}
   </div>
   <button type="button" className="grid-btn" onClick={exportCSV} disabled={sortedRows.length===0}>Export CSV</button>
   <div className="grid-status" role="status" aria-live="polite">
    <span>{sortedRows.length} / {rows.length} rows</span>
    {selected.length>0&&<>
     <span>· {selected.length} selected</span>
     {summaryMetric&&<span>· {summaryMetric.label}: {num(summaryMetric.compute(selectedRows),summaryMetric.decimals??4)}</span>}
     <button type="button" className="grid-link" onClick={()=>setSelected([])}>Clear selection</button>
    </>}
   </div>
  </div>
  <div className="scroll">
   <table
    aria-label={caption}
    className={hasCustomWidths?'data-grid data-grid-fixed':'data-grid'}
    style={hasCustomWidths?{width:`max(100%, ${totalFixedWidth}px)`}:undefined}
   >
    {hasCustomWidths&&<colgroup>
     <col style={{width:SELECT_COL_WIDTH}}/>
     {visibleColumns.map(col=><col key={col.key} style={{width:widths[col.key]??col.width??112}}/>)}
    </colgroup>}
    <thead>
     <tr>
      <th className="grid-select-col" scope="col">
       <input
        ref={selectAllRef}
        type="checkbox"
        aria-label={'Select all visible rows in '+caption}
        checked={allVisibleSelected}
        disabled={visibleIds.length===0}
        onChange={toggleAllVisible}
       />
      </th>
      {visibleColumns.map(col=>{
       const activeSort=sort?.key===col.key?sort.dir:null;
       const ariaSort=activeSort==='asc'?'ascending':activeSort==='desc'?'descending':'none';
       const alignClass=col.align==='left'?'col-left':'col-right';
       const colWidth=widths[col.key]??col.width??112;
       return <th
        key={col.key}
        scope="col"
        aria-sort={ariaSort}
        className={`${alignClass}${dropTarget===col.key?' col-drop-target':''}`}
        draggable
        onDragStart={e=>{
         if((e.target as HTMLElement).closest('.col-resize')){
          e.preventDefault();
          return;
         }
         setDragKey(col.key);
         e.dataTransfer.effectAllowed='move';
         e.dataTransfer.setData('text/plain',col.key);
        }}
        onDragOver={e=>{
         if(dragKey&&dragKey!==col.key){
          e.preventDefault();
          setDropTarget(col.key);
         }
        }}
        onDragLeave={()=>{if(dropTarget===col.key)setDropTarget(null)}}
        onDrop={e=>{
         e.preventDefault();
         const source=dragKey||e.dataTransfer.getData('text/plain');
         if(source)reorderColumn(source,col.key);
         setDragKey(null);
         setDropTarget(null);
        }}
        onDragEnd={()=>{setDragKey(null);setDropTarget(null)}}
       >
        <button
         type="button"
         className="grid-sort-btn"
         onClick={()=>toggleSort(col.key)}
         title={`Sort by ${col.label}`}
        >
         <span className="grid-col-label">{col.label}</span>
         <span className="grid-sort-ind" aria-hidden="true">
          {activeSort==='asc'?'▲':activeSort==='desc'?'▼':'⇅'}
         </span>
        </button>
        <span
         role="separator"
         aria-orientation="vertical"
         aria-label={`Resize ${col.label} column`}
         aria-valuemin={MIN_COL_WIDTH}
         aria-valuemax={MAX_COL_WIDTH}
         aria-valuenow={colWidth}
         tabIndex={0}
         className="col-resize"
         title={`Drag or press Left/Right arrow to resize ${col.label}`}
         onMouseDown={e=>{
          e.preventDefault();
          e.stopPropagation();
          startResize(col.key,e.clientX,e.currentTarget.closest('th'));
         }}
         onDoubleClick={e=>{
          e.preventDefault();
          e.stopPropagation();
          resetColumnWidth(col.key);
         }}
         onKeyDown={e=>{
          if(e.key==='ArrowLeft'){e.preventDefault();resizeByKey(col.key,-16)}
          else if(e.key==='ArrowRight'){e.preventDefault();resizeByKey(col.key,16)}
          else if(e.key==='Home'){e.preventDefault();resetColumnWidth(col.key)}
         }}
        />
       </th>;
      })}
     </tr>
    </thead>
    <tbody>
     {sortedRows.length===0&&<tr>
      <td colSpan={visibleColumns.length+1} className="grid-empty">No matching rows.</td>
     </tr>}
     {sortedRows.map(item=>{
      const isSelected=selectedSet.has(item.id);
      const label=rowLabel?rowLabel(item.row,item.index):`row ${item.index+1}`;
      return <tr
       key={item.id}
       aria-selected={isSelected}
       className={isSelected?'is-selected':undefined}
       onClick={e=>{
        if((e.target as HTMLElement).closest('input,select,button,a'))return;
        toggleRow(item.id);
       }}
      >
       <td className="grid-select-col">
        <input
         type="checkbox"
         aria-label={'Select '+label}
         checked={isSelected}
         onChange={()=>toggleRow(item.id)}
        />
       </td>
       {visibleColumns.map(col=>{
        const raw=col.value(item.row,item.index);
        const alignClass=col.align==='left'?'col-left':'col-right';
        return <td key={col.key} className={alignClass}>{col.render?col.render(item.row,item.index):formatCell(col,raw,item.row)}</td>;
       })}
      </tr>;
     })}
    </tbody>
   </table>
  </div>
 </div>;
}
