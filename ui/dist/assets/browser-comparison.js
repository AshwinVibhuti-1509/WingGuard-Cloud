function median(a){const b=Array.from(a).sort((x,y)=>x-y),n=b.length;return n%2?b[n>>1]:(b[n/2-1]+b[n/2])/2;}
function mean(a){return a.reduce((x,y)=>x+y,0)/a.length;}
function stats(a){const n=a.length,m=n?mean(a):null;return {n,mean:m,sd:n>1?Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(n-1)):null};}
function fft(r,i,inverse=false){
 const n=r.length;for(let j=1,k=0;j<n;j++){let b=n>>1;for(;k&b;b>>=1)k^=b;k^=b;if(j<k){[r[j],r[k]]=[r[k],r[j]];[i[j],i[k]]=[i[k],i[j]];}}
 for(let l=2;l<=n;l*=2)for(let j=0;j<n;j+=l)for(let k=0;k<l/2;k++){let a=(inverse?2:-2)*Math.PI*k/l,c=Math.cos(a),s=Math.sin(a),p=j+k,q=p+l/2,u=r[q]*c-i[q]*s,v=r[q]*s+i[q]*c;r[q]=r[p]-u;i[q]=i[p]-v;r[p]+=u;i[p]+=v;}
 if(inverse)for(let j=0;j<n;j++){r[j]/=n;i[j]/=n;}
}
function exactSpectrum(seg,fs){
 const n=4*seg.length;let size=1;while(size<2*n-1)size*=2;
 const ar=new Float64Array(size),ai=new Float64Array(size),br=new Float64Array(size),bi=new Float64Array(size);
 const mu=mean(seg),m=Math.floor(seg.length/4);let gain=0;
 for(let j=0;j<n;j++){const a=Math.PI*(j*j%(2*n))/n,c=Math.cos(a),s=Math.sin(a);br[j]=c;bi[j]=s;if(j){br[size-j]=c;bi[size-j]=s;}if(j<seg.length){let w=m>1&&j>=seg.length-m?0.5*(1+Math.cos(Math.PI*(j-(seg.length-m))/(m-1))):1;gain+=w;ar[j]=(seg[j]-mu)*w*c;ai[j]=-(seg[j]-mu)*w*s;}}
 fft(ar,ai);fft(br,bi);for(let j=0;j<size;j++){const r=ar[j]*br[j]-ai[j]*bi[j],i=ar[j]*bi[j]+ai[j]*br[j];ar[j]=r;ai[j]=i;}fft(ar,ai,true);
 const out=[];for(let j=0;j<=n/2;j++){const f=j*fs/n;if(f>=3&&f<=Math.min(180,.45*fs))out.push([f,Math.hypot(ar[j],ai[j])*2/Math.max(gain,1)*.0039]);}return out;
}
function fields(s){return Object.fromEntries([...s.matchAll(/([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)/g)].map(m=>[m[1],m[2]]));}
function analyse(text){
 const fail=m=>{throw Error(m)};
 if(text.length>4e6)fail("File too large.");
 if(/^%PDF|^PK\x03\x04/.test(text)||/^# SIMULATION/im.test(text))fail("Not a genuine I2C transcript.");
 const lines=text.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
 const begins=lines.filter(x=>x.startsWith("BEGIN ")),ends=lines.filter(x=>x.startsWith("END "));
 if(begins.length!==1||ends.length!==1)fail("Exactly one complete BEGIN/END recording required.");
 if(lines.some(x=>/^(ERROR|ERR )/.test(x)))fail("DAQ reported errors.");
 const b=fields(begins[0]),e=fields(ends[0]),rate=Number(b.rate),seconds=Number(b.seconds),axis=b.axis;
 if(![25,50,100,200,400].includes(rate)||!Number.isInteger(seconds)||seconds<3||seconds>30||!["x","y","z"].includes(axis)||b.bus!=="i2c"||b.sensor!=="adxl345"||!["0x53","0x1D"].includes(b.addr)||b.bw_rate!==({25:"0x08",50:"0x09",100:"0x0A",200:"0x0B",400:"0x0C"})[rate]||b.data_format!=="0x0B"||b.power_ctl!=="0x08")fail("Unsupported or invalid I2C configuration.");
 const from=lines.indexOf(begins[0]),to=lines.indexOf(ends[0]);if(to<=from||lines[from+1]!=="time_us,accel_counts,ax_counts,ay_counts,az_counts")fail("Invalid sample header.");
 const rows=lines.slice(from+2,to).map(l=>{if(!/^\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+$/.test(l))fail("Malformed sample.");return l.split(",").map(Number);});
 if(rows.length!==rate*seconds||e.samples!==String(rows.length)||["lost","overrun","errors","stopped"].some(k=>e[k]!=="0"))fail("Incomplete or error-bearing capture.");
 if(rows.some((r,j)=>!r.every(Number.isSafeInteger)||r[0]<0||r[0]>4294967295||r.slice(1).some(x=>Math.abs(x)>4096)||r[1]!==r[2+["x","y","z"].indexOf(axis)]||(j&&r[0]<=rows[j-1][0])))fail("Invalid sample values or timestamps.");
 const t=rows.map(r=>(r[0]-rows[0][0])*1e-6),a=rows.map(r=>r[1]),n=a.length,fs=(n-1)/t[n-1],dt=t.slice(1).map((x,j)=>x-t[j]),step=median(dt);
 if(e.duration_us!==String(rows.at(-1)[0]-rows[0][0])||!Number.isFinite(Number(e.measured_hz))||Math.abs(Number(e.measured_hz)/fs-1)>.005)fail("END timing inconsistent.");
 const timing=fs>=10&&fs<=4000&&Math.abs(fs/rate-1)<=.10&&dt.every(d=>d<=1.5*step&&Math.abs(d-step)<=.25*step);
 const clipped=a.some(x=>Math.abs(x)>=4095),med=median(a),x=a.map(v=>v-med);
 const robust=v=>{const m=median(v);return 1.4826*median(v.map(y=>Math.abs(y-m)))+1e-9;};
 let noise=robust(x);const taps=[];let spec=[],candidate=null,ratio=0,response=null,transient=[];
 if(timing&&!clipped&&n>=128&&t.at(-1)>=1){
  const window=Math.max(20,Math.floor(.2*fs));
  if(n>=2*window){noise=Infinity;for(let j=0;j<=n-window;j+=Math.floor(window/2))noise=Math.min(noise,robust(x.slice(j,j+window)));}
  noise=Math.max(noise,1);const ns=Math.max(3,Math.floor(.015*fs)),nl=Math.max(10,Math.floor(.2*fs)),gap=Math.floor(.5*fs),energy=[0];for(const v of x)energy.push(energy.at(-1)+v*v);
  for(let j=nl;j<n-ns;j++)if(Math.abs(x[j])>=8*noise&&Math.sqrt(((energy[j+ns]-energy[j])/ns)/((energy[j]-energy[j-nl])/nl+noise*noise))>5&&(!taps.length||j-taps.at(-1)>gap))taps.push(j);
  if(taps.length){
   const tp=t[taps[0]],seg=a.slice(taps[0]+Math.floor(.010*fs),taps.length>1?taps[1]:n);
   if(seg.length>=Math.floor(.5*fs)){spec=exactSpectrum(seg,fs);if(spec.length>=5){let j=0;for(let k=1;k<spec.length;k++)if(spec[k][1]>spec[j][1])j=k;if(j>0&&j<spec.length-1&&spec[j][1]>0){const mags=spec.map(p=>p[1]/.0039);ratio=mags[j]/Math.max(median(mags),1e-12);const [y0,y1,y2]=mags.slice(j-1,j+2).map(v=>Math.log(v+1e-30)),den=y0-2*y1+y2;candidate=spec[j][0]+(den?0.5*(y0-y2)/den:0)*(spec[1][0]-spec[0][0]);}}}
   const baseline=[],resp=[];for(let j=0;j<n;j++){const g=a[j]*.0039;if(t[j]>=tp-.5&&t[j]<=tp-.05)baseline.push(g);if(t[j]>=tp&&t[j]<tp+.25)resp.push(g);}
   if(baseline.length>=10&&resp.length>=10){const b0=mean(baseline),background=Math.sqrt(mean(baseline.map(v=>(v-b0)**2))),dyn=resp.map(v=>v-b0),peak=Math.max(...dyn.map(Math.abs)),rms=Math.sqrt(mean(dyn.map(v=>v*v)));response={peak,rms,background,snr:background>0&&rms>0?20*Math.log10(rms/background):null,baselineComplete:t[0]<=tp-.5};for(let j=0;j<n;j++)if(t[j]>=tp-.5&&t[j]<=tp+.75)transient.push([t[j]-tp,a[j]*.0039-b0]);}
  }
 }
 return {samples:n,rate,axis,fs,timing,clipped,taps:taps.length,tapTime:taps.length?t[taps[0]]:null,candidate,ratio,accepted:!!(taps.length&&candidate!==null&&ratio>=6&&timing&&!clipped),response,spec,transient};
}
function compare(records){
 const group=g=>records.filter(r=>r.group===g&&r.data), r=group("Reference"),m=group("Modified");
 const accepted=x=>x.filter(r=>r.data.accepted),response=x=>x.filter(r=>r.data.response);
 const homogeneous=x=>new Set(x.map(r=>r.data.axis+"/"+r.data.rate)).size<=1;
 const f=[accepted(r),accepted(m)],a=[response(r),response(m)];
 const metric=(x,key)=>stats(x.map(r=>r.data.response[key]).filter(v=>v!==null));
 const freq=f.map(x=>stats(x.map(r=>r.data.candidate))), compatible=homogeneous(f.flat()), responseCompatible=homogeneous(a.flat());
 const responseStats=a.map(x=>Object.fromEntries(["peak","rms","background","snr"].map(k=>[k,metric(x,k)])));
 return {frequency:freq,frequencyAvailable:compatible&&freq.every(s=>s.n>=2),response:responseStats,responseCompatible,frequencyCompatible:compatible};
}

const $=id=>document.getElementById(id);let records=[],history=[],busy=false;
const fmt=(x,n=3)=>x===null||x===undefined?"—":Number(x).toFixed(n);
const msg=t=>$("status").textContent=t;
const table=(el,headers,rows)=>{el.replaceChildren();const head=el.createTHead(),tr=head.insertRow();for(const h of headers){const th=document.createElement("th");th.textContent=h;tr.append(th);}const body=el.createTBody();for(const r of rows){const t=body.insertRow();for(const v of r)t.insertCell().textContent=v;}};
async function add(text,name,group,source){
 if(records.length>=60)throw Error("Maximum 60 recordings per session.");
 let data=null,error=null;try{data=analyse(text);}catch(e){error=e.message;}
 let hash=null;if(data){const canonical=text.split(/\r?\n/).map(s=>s.trim()).filter(s=>/^\d+\s*,/.test(s)).map(s=>s.split(",").slice(0,2).map(Number).join(",")).join("\n");hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(canonical)))).map(x=>x.toString(16).padStart(2,"0")).join("");if(records.some(r=>r.hash===hash))throw Error("Duplicate recording ignored.");}
 records.push({name,group,source,data,error,hash});render();
}
async function action(fn){if(busy)return;busy=true;for(const el of document.querySelectorAll("button,input,select"))el.disabled=true;try{await fn();}catch(e){msg(e.message);}finally{busy=false;for(const el of document.querySelectorAll("button,input,select"))el.disabled=false;}}
async function init(){try{const res=await fetch("/api/r4/recordings");if(!res.ok)throw Error("Historical library unavailable");history=(await res.json()).recordings.filter(r=>["Reference","Modified"].includes(r.group));for(const r of history){const o=document.createElement("option");o.value=r.id;o.textContent=r.group+" · "+r.file;$("history").append(o);}msg("Ready. Import new raw TXT files or select recorded trials.");}catch(e){msg(e.message);}}
$("addHistory").onclick=()=>action(async()=>{const selected=Array.from($("history").selectedOptions).map(x=>x.value);await loadHistory(history.filter(x=>selected.includes(x.id)));});
$("all").onclick=()=>action(async()=>loadHistory(history));
async function loadHistory(list){let added=0;for(const r of list){if(records.length>=60)break;msg("Loading "+(added+1)+" / "+list.length);const res=await fetch("/api/r4/recording/raw?id="+encodeURIComponent(r.id));if(!res.ok)throw Error("Could not load "+r.file);try{await add(await res.text(),r.file,r.group,"Archived");added++;}catch(e){if(!e.message.includes("Duplicate"))throw e;}}msg(added+" archived recording(s) added.");}
$("import").onclick=()=>action(async()=>{const list=Array.from($("files").files);if(!list.length)throw Error("Select raw TXT recordings first.");let added=0,skipped=[];for(const f of list){try{if(!/\.(txt|log)$/i.test(f.name)||f.size>4e6)throw Error("Use a TXT/LOG transcript under 4 MB.");if(/^stationary/i.test(f.name))throw Error("Stationary-labelled file cannot be assigned to an excited group.");await add(await f.text(),f.name,$("group").value,"User-supplied");added++;}catch(e){skipped.push(f.name+": "+e.message);}}$("files").value="";msg(added+" imported. "+skipped.join(" | "));});
$("clear").onclick=()=>{if(!busy){records=[];render();msg("Session cleared. Original archive unchanged.");}};
function plot(canvas,kind){
 const ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height,l=75,r=w-24,t=25,b=h-48;ctx.fillStyle="#101b2b";ctx.fillRect(0,0,w,h);
 const entries=records.filter(x=>x.data&&x.data[kind].length), pts=entries.flatMap(x=>x.data[kind]);if(!pts.length){ctx.fillStyle="#b9cde1";ctx.font="16px system-ui";ctx.fillText("No eligible excited recordings",l,t+20);return;}
 const xmin=kind==="spec"?3:-.5,xmax=kind==="spec"?180:.75;let ymin=kind==="spec"?0:Infinity,ymax=-Infinity;for(const p of pts){if(kind!=="spec")ymin=Math.min(ymin,p[1]);ymax=Math.max(ymax,p[1]);}if(ymax<=ymin)ymax=ymin+.01;
 ctx.font="12px system-ui";ctx.fillStyle="#b9cde1";ctx.strokeStyle="#30465c";
 for(let j=0;j<=5;j++){let xx=l+(r-l)*j/5,yy=b-(b-t)*j/5;ctx.beginPath();ctx.moveTo(xx,t);ctx.lineTo(xx,b);ctx.moveTo(l,yy);ctx.lineTo(r,yy);ctx.stroke();ctx.fillText(fmt(xmin+(xmax-xmin)*j/5,2),xx-14,b+18);ctx.fillText(fmt(ymin+(ymax-ymin)*j/5,3),5,yy+4);}
 ctx.fillText(kind==="spec"?"Frequency (Hz)":"Time from first excitation (s)",w/2-65,h-10);ctx.fillText(kind==="spec"?"Amplitude (g)":"Dynamic acceleration (g)",l,14);
 for(const rec of entries){ctx.strokeStyle=rec.group==="Reference"?"#00d4f5":"#ff9500";ctx.globalAlpha=.65;ctx.lineWidth=1.2;ctx.beginPath();rec.data[kind].forEach(([x,y],i)=>{const px=l+(x-xmin)/(xmax-xmin)*(r-l),py=b-(y-ymin)/(ymax-ymin)*(b-t);i?ctx.lineTo(px,py):ctx.moveTo(px,py);});ctx.stroke();}ctx.globalAlpha=1;
}
function render(){
 const c=compare(records);
 table($("trials"),["Condition","Source / recording","Samples","Candidate (Hz)","Ratio","Frequency use","Response use"],records.map(r=>[r.group,r.source+" · "+r.name,r.data?.samples??"—",fmt(r.data?.candidate),fmt(r.data?.ratio,2),r.error??(r.data.accepted?"Accepted":!r.data.timing?"Timing rejected":r.data.clipped?"Clipped":r.data.taps?"Rejected / no distinct peak":"No excitation"),r.error??(r.data.response?"Used"+(r.data.response.baselineComplete?"":" · partial baseline"):"Not used")]));
 const labels={peak:"Peak dynamic acceleration (g)",rms:"RMS dynamic acceleration (g)",background:"Background RMS (g)",snr:"Response SNR (dB)"};
 table($("response"),["Metric","Reference n / mean ± SD","Modified n / mean ± SD","Modified − Reference (%)"],Object.entries(labels).map(([k,l])=>{const [a,b]=c.response.map(x=>x[k]);return [l,...[a,b].map(s=>s.n+" / "+fmt(s.mean,5)+" ± "+fmt(s.sd,5)),c.responseCompatible&&a.n&&b.n&&a.mean!==0&&k!=="snr"?fmt((b.mean-a.mean)/a.mean*100,2)+"%":"—"];}));
 table($("frequency"),["Group","Accepted n","Mean candidate (Hz)","Sample SD (Hz)"],c.frequency.map((s,i)=>[i?"Modified":"Reference",s.n,fmt(s.mean),fmt(s.sd)]));
 $("frequencyStatus").textContent=c.frequencyAvailable?"Both groups pass the minimum count. Descriptive candidate mean difference: "+fmt(c.frequency[1].mean-c.frequency[0].mean)+" Hz. Not a validated mode shift.":"Frequency comparison unavailable: requires at least 2 accepted peaks (ratio ≥ 6) per group and matching axis / nominal rate.";
 $("responseStatus").textContent=!c.responseCompatible?"Different axes or nominal rates: do not compare response groups.": "Descriptive response only. Tap strength was not measured; amplitude differences cannot be attributed exclusively to added mass.";
 plot($("transient"),"transient");plot($("spectra"),"spec");
}
$("export").onclick=()=>{const payload={edition:"Browser comparison preview",provenance:"Descriptive only; no calibrated force or damage claim",threshold:6,summary:compare(records),records:records.map(({data,...r})=>({...r,data:data?(({spec,transient,...d})=>d)(data):null}))};const blob=new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="WingGuard-browser-comparison.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
render();init();