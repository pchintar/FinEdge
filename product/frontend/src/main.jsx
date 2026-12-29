import React,{useState,useEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';

async function api(path,options={}){
  const headers={'X-FinEdge-Local':'1',...options.headers};
  if(options.body && !(options.body instanceof FormData)) headers['Content-Type']='application/json';
  const r=await fetch('/api'+path,{...options,headers});
  const data=await r.json();
  if(!r.ok) throw Error(typeof data.detail==='string'?data.detail:'Please check your input.');
  return data;
}
const label=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const session=localStorage.getItem('finedge-session')||crypto.randomUUID();
localStorage.setItem('finedge-session',session);

function App(){
  const [view,setView]=useState('Chat'),[docs,setDocs]=useState([]),[selected,setSelected]=useState([]),[status,setStatus]=useState(null),
    [history,setHistory]=useState([]),[question,setQuestion]=useState(''),[busy,setBusy]=useState(false),[uploading,setUploading]=useState(false),[error,setError]=useState(''),
    [tables,setTables]=useState([]),[formulas,setFormulas]=useState({});
  const end=useRef(null),file=useRef(null);
  async function refresh(){
    const [d,t]=await Promise.all([api('/documents'),api('/tables')]);setDocs(d);setTables(t);
    setSelected(old=>old.filter(id=>d.some(x=>x.id===id)));
  }
  useEffect(()=>{
    refresh().catch(e=>setError(e.message));
    api('/history/'+session).then(setHistory).catch(e=>setError(e.message));
    api('/calculations').then(setFormulas).catch(e=>setError(e.message));
    const check=()=>api('/status').then(setStatus).catch(()=>setStatus(null));
    check();const timer=setInterval(check,10000);return()=>clearInterval(timer);
  },[]);
  useEffect(()=>{end.current?.scrollIntoView({behavior:'smooth'})},[history,busy]);
  async function upload(e){
    const files=[...e.target.files];e.target.value='';setError('');setUploading(true);
    try{for(const f of files){const body=new FormData();body.append('file',f);const r=await api('/documents',{method:'POST',body});setSelected(old=>[...new Set([...old,r.id])]);}await refresh();}
    catch(e){setError(e.message);await refresh().catch(()=>{});}finally{setUploading(false);}
  }
  async function remove(id){
    if(!confirm('Remove this document and its search index? Existing chat citations will remain until the chat is cleared.'))return;
    try{await api('/documents/'+id,{method:'DELETE'});await refresh();}catch(e){setError(e.message)}
  }
  async function send(e){
    e.preventDefault();const q=question.trim();if(!q||busy)return;setError('');setBusy(true);setQuestion('');
    setHistory(old=>[...old,{role:'user',content:q,sources:[]}]);
    try{const response=await api('/chat',{method:'POST',body:JSON.stringify({session,question:q,documents:selected})});setHistory(old=>[...old,response]);}
    catch(e){setError(e.message);setHistory(old=>old.slice(0,-1));setQuestion(q)}finally{setBusy(false)}
  }
  async function clear(){
    if(!confirm('Clear this conversation?'))return;
    try{await api('/history/'+session,{method:'DELETE'});setHistory([])}catch(e){setError(e.message)}
  }
  return <div className="shell">
    <aside><div className="brand"><span className="logo">F</span><div>FinEdge<small>LOCAL WORKSPACE</small></div></div>
      <nav>{['Chat','Calculator','Table analytics'].map(v=><button key={v} className={view===v?'active':''} onClick={()=>{setView(v);setError('')}}>{v}</button>)}</nav>
      <div className="document-head"><h3>Documents</h3><button className="tiny" disabled={uploading} onClick={()=>file.current.click()}>+ Add</button></div>
      <input ref={file} hidden multiple type="file" accept=".pdf,.xlsx,.csv" onChange={upload}/>
      {uploading&&<p className="muted">Indexing locally…</p>}
      {docs.length===0&&!uploading&&<div className="empty-doc">Upload a PDF, spreadsheet or CSV to search its contents.</div>}
      <div className="doc-list">{docs.map(d=><div className="doc" key={d.id}><label><input type="checkbox" checked={selected.includes(d.id)} onChange={e=>setSelected(old=>e.target.checked?[...old,d.id]:old.filter(x=>x!==d.id))}/><span><b>{d.name}</b><small>{d.chunks} excerpts</small></span></label><button className="remove" title="Remove document" aria-label={'Remove '+d.name} onClick={()=>remove(d.id)}>×</button></div>)}</div>
      <div className="privacy"><span className="dot"/> On-device workspace<br/><small>Files and chats stay on this computer.</small></div>
    </aside>
    <main><header><div><h1>{view}</h1><p>{view==='Chat'?'Ask about finance or search your selected documents.':view==='Calculator'?'Deterministic financial formulas, without model-generated arithmetic.':'Aggregate spreadsheet columns and inspect supporting rows.'}</p></div><div className="model"><span className={'dot '+(status?.model_ready?'online':'offline')}/>{status?.model_ready?'Dory2 connected':'Model offline'}<small>{status?.retrieval==='hybrid'?'Hybrid retrieval':'Keyword retrieval'} · {status?.context||4096} context</small></div></header>
    {error&&<div role="alert" className="error">{error}<button onClick={()=>setError('')}>×</button></div>}
    {view==='Chat'?<section className="chat"><div className="chatbar"><span>{selected.length?selected.length+' selected document(s)':'General financial knowledge'}</span><button className="subtle" disabled={busy} onClick={clear}>Clear chat</button></div>
      <div className="messages">{!history.length&&<div className="welcome"><span className="welcome-mark">F</span><h2>What would you like to explore?</h2><p>Ask a finance question, or select a document to retrieve evidence from your own data.</p><div className="suggestions">{(selected.length?['Summarize the key financial figures','What are the main risks described?']:['Explain free cash flow','How does working capital affect a business?']).map(s=><button key={s} onClick={()=>setQuestion(s)}>{s}</button>)}</div></div>}
      {history.map((m,i)=><article className={'message '+m.role} key={i}><div className="message-label">{m.role==='user'?'You':'FinEdge'}</div><div className="message-text">{m.content}</div>{m.sources?.length>0&&<div className="sources"><h4>Referenced excerpts</h4>{m.sources.map(s=><details key={s.label}><summary>[{s.label}] {s.document} · {s.location}</summary><p>{s.text}</p></details>)}</div>}</article>)}
      {busy&&<div className="thinking">Generating locally…</div>}<div ref={end}/></div>
      <form className="composer" onSubmit={send}><textarea aria-label="Question" placeholder="Ask FinEdge…" value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send(e)}}}/><button className="primary" disabled={busy||!question.trim()||!status?.model_ready}>Send</button></form>
      <p className="footnote">Verify important financial conclusions against original sources. FinEdge is not a financial advisor.</p>
    </section>:view==='Calculator'?<Calculator formulas={formulas} fail={setError}/>:<Analytics tables={tables} fail={setError}/>}
    </main>
  </div>
}
function Calculator({formulas,fail}){
  const [kind,setKind]=useState('gross_margin'),[values,setValues]=useState({}),[result,setResult]=useState(null),[busy,setBusy]=useState(false);
  const spec=formulas[kind];
  async function run(e){e.preventDefault();fail('');setBusy(true);setResult(null);try{setResult(await api('/calculate',{method:'POST',body:JSON.stringify({kind,values})}))}catch(e){fail(e.message)}finally{setBusy(false)}}
  return <div className="tool-grid"><form className="panel" onSubmit={run}><h2>Financial formula</h2><label>Calculation<select value={kind} onChange={e=>{setKind(e.target.value);setValues({});setResult(null)}}>{Object.keys(formulas).map(k=><option key={k} value={k}>{label(k)}</option>)}</select></label><p className="formula">{spec?.formula}</p>{spec?.inputs.map(k=><label key={k}>{label(k)}<input required inputMode="decimal" value={values[k]||''} onChange={e=>setValues(old=>({...old,[k]:e.target.value}))}/></label>)}<button className="primary" disabled={!spec||busy}>Calculate</button></form><div className="panel"><h2>Result</h2>{result?<><div className="result">{result.value}{result.unit&&' '+result.unit}</div><p className="formula">{result.formula}</p>{Object.entries(result.inputs).map(([k,v])=><div className="result-line" key={k}><span>{label(k)}</span><strong>{v}</strong></div>)}</>:<p className="muted">Enter values to compute a result.</p>}</div></div>
}
function Analytics({tables,fail}){
  const [tid,setTid]=useState(''),[column,setColumn]=useState(''),[group,setGroup]=useState(''),[op,setOp]=useState('sum'),[result,setResult]=useState(null),[busy,setBusy]=useState(false);
  const table=tables.find(t=>String(t.id)===tid);
  async function run(e){e.preventDefault();setBusy(true);setResult(null);fail('');try{setResult(await api('/analytics',{method:'POST',body:JSON.stringify({table_id:Number(tid),column,operation:op,group_by:group||null})}))}catch(e){fail(e.message)}finally{setBusy(false)}}
  const numeric=result?.results.every(r=>Number.isFinite(Number(r.value)));
  const max=numeric?Math.max(1,...result.results.map(r=>Math.abs(Number(r.value)))):1;
  return <div className="analytics"><form className="panel controls" onSubmit={run}><label>Table<select required value={tid} onChange={e=>{setTid(e.target.value);setColumn('');setGroup('');setResult(null)}}><option value="">Choose a table</option>{tables.map(t=><option key={t.id} value={t.id}>{t.document} / {t.name}</option>)}</select></label><label>Column<select required value={column} onChange={e=>setColumn(e.target.value)}><option value="">Choose column</option>{table?.headers.map(h=><option key={h}>{h}</option>)}</select></label><label>Operation<select value={op} onChange={e=>setOp(e.target.value)}>{['sum','mean','min','max','count'].map(x=><option key={x}>{x}</option>)}</select></label><label>Group by<select value={group} onChange={e=>setGroup(e.target.value)}><option value="">None</option>{table?.headers.map(h=><option key={h}>{h}</option>)}</select></label><button className="primary" disabled={busy||!column||!table}>Run analysis</button></form>
  {!tables.length?<div className="panel muted">Upload a CSV or XLSX with a header row to begin.</div>:result?<div className="panel"><h2>{label(result.operation)} · {result.column}</h2><p className="muted">{result.document} / {result.sheet} · {result.excluded_count} excluded cells</p>{result.excluded_count>0&&<p className="muted">Excluded row numbers: {result.excluded_rows.join(', ')}{result.excluded_count>result.excluded_rows.length?'…':''}</p>}
  {numeric&&result.results.length>1&&result.results.length<=30&&<div className="bars">{result.results.map(r=><div className="bar-row" key={r.group}><span>{r.group||'(blank)'}</span><div className="bar-track"><div className={Number(r.value)<0?'negative':''} style={{width:(Math.abs(Number(r.value))/max*100)+'%'}}/></div><strong>{r.value}</strong></div>)}</div>}
  <div className="table-wrap"><table><thead><tr><th>Group</th><th>Value</th><th>Included cells</th><th>Source rows</th></tr></thead><tbody>{result.results.map(r=><tr key={r.group}><td>{r.group||'(blank)'}</td><td>{r.value}</td><td>{r.count}</td><td><details><summary>View rows</summary>{r.rows.join(', ')}</details></td></tr>)}</tbody></table></div></div>:<div className="panel muted">Choose a table and run an analysis.</div>}</div>
}
createRoot(document.getElementById('root')).render(<App/>);
