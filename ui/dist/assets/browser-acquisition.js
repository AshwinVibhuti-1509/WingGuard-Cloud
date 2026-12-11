const rates={"25":"08","50":"09","100":"0A","200":"0B","400":"0C"};
function fields(s){return Object.fromEntries([...s.matchAll(/([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)/g)].map(m=>[m[1],m[2]]));}
function parseInfo(lines,rate,axis){
  const start=lines.lastIndexOf("# WingGuard I2C DAQ 2.0");
  if(start<0)return false;
  const a=lines.slice(start), has=x=>a.includes(x), reg=a.find(x=>x.startsWith("# registers ")), cfg=a.find(x=>x.startsWith("# rate_hz="));
  if(!reg||!cfg||!has("# config_ok=1")||!a.some(x=>/^# ADXL345 found \(id 0xE5\) on I2C addr 0x(?:53|1D)$/.test(x))||!a.some(x=>x.startsWith("# commands:"))||a.some(x=>/NOT found|^ERROR/.test(x)))return false;
  const f=fields(reg), c=fields(cfg), bw=rates[Number(c.rate_hz)];
  return !!bw&&(!rate||Number(c.rate_hz)===rate)&&(!axis||c.axis===axis)&&c.sensor==="adxl345"&&Number(c.g_per_count)===0.0039&&["x","y","z"].includes(c.axis)&&Object.entries({DEVID:"0xE5",BW_RATE:"0x"+bw,DATA_FORMAT:"0x0B",POWER_CTL:"0x08",FIFO_CTL:"0x00",INT_ENABLE:"0x80",INT_MAP:"0x00"}).every(([k,v])=>f[k]===v);
}
function parseCapture(lines,rate,axis,seconds){
  const fail=m=>{throw Error(m);};
  const i=lines.findIndex(x=>x.startsWith("BEGIN "));
  if(i<0||lines.slice(0,i).some(x=>/^ERROR/.test(x)))fail("Missing or rejected BEGIN.");
  const b=fields(lines[i]);
  if(b.rate!==String(rate)||b.seconds!==String(seconds)||b.axis!==axis||b.sensor!=="adxl345"||b.bus!=="i2c"||!["0x53","0x1D"].includes(b.addr)||b.bw_rate!=="0x"+rates[rate]||b.data_format!=="0x0B"||b.power_ctl!=="0x08")fail("Unexpected BEGIN configuration.");
  if(lines[i+1]!=="time_us,accel_counts,ax_counts,ay_counts,az_counts")fail("Missing sample header.");
  const rows=[];let end;
  for(const l of lines.slice(i+2)){
    if(l.startsWith("END ")){end=fields(l);break;}
    if(!/^\d+,-?\d+,-?\d+,-?\d+,-?\d+$/.test(l))fail("Unexpected sample or firmware error: "+l.slice(0,120));
    const a=l.split(",").map(Number);
    if(!a.every(Number.isSafeInteger)||a[0]<0||a[0]>30e6||(!rows.length&&a[0]!==0)||(rows.length&&a[0]<=rows.at(-1)[0])||a.slice(1).some(x=>x < -4096||x > 4095)||a[1]!==a[["x","y","z"].indexOf(axis)+2])fail("Invalid sample.");
    rows.push(a);if(rows.length>rate*seconds)fail("Too many rows.");
  }
  if(!end||rows.length!==rate*seconds||end.samples!==String(rows.length)||["lost","overrun","errors","stopped"].some(k=>end[k]!=="0"))fail("Incomplete or error-bearing capture; raw evidence retained.");
  const duration=rows.at(-1)[0]-rows[0][0], hz=(rows.length-1)*1e6/duration;
  if(end.duration_us!==String(duration)||!Number.isFinite(Number(end.measured_hz))||Math.abs(Number(end.measured_hz)-hz)>0.02||hz<rate*0.7||hz>rate*1.3)fail("Measured timing inconsistent.");
  return {rows,hz,end};
}
function spectrum(values,hz){
  // Descriptive full-record, mean-removed, Hann-windowed amplitude spectrum.
  let n=1;while(n<values.length)n*=2;
  const re=new Float64Array(n),im=new Float64Array(n);
  const mean=values.reduce((a,b)=>a+b,0)/values.length;let gain=0;
  for(let i=0;i<values.length;i++){let w=0.5-0.5*Math.cos(2*Math.PI*i/(values.length-1));re[i]=(values[i]-mean)*w;gain+=w;}
  for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;}}
  for(let len=2;len<=n;len*=2){for(let i=0;i<n;i+=len){for(let j=0;j<len/2;j++){let a=-2*Math.PI*j/len,c=Math.cos(a),s=Math.sin(a),k=i+j,m=k+len/2,u=re[m]*c-im[m]*s,v=re[m]*s+im[m]*c;re[m]=re[k]-u;im[m]=im[k]-v;re[k]+=u;im[k]+=v;}}}
  return Array.from({length:n/2+1},(_,i)=>[i*hz/n,Math.hypot(re[i],im[i])*(i===0||i===n/2?1:2)/gain]);
}

const $=id=>document.getElementById(id);
const delay=ms=>new Promise(r=>setTimeout(r,ms));
let port=null,reader=null,pump=null,lines=[],chunks=[],size=0,readError=null,busy=false,verified=false,used=false,recording=false,rowsSeen=0,result=null,stem="WingGuard-browser";
const supported=window.isSecureContext&&"serial" in navigator;
function status(t){$("status").textContent=t;}
function buttons(){
  $("connect").disabled=!supported||busy||!!port;
  $("check").disabled=busy||!port||used||!!readError;
  $("record").disabled=busy||!port||!verified||used||!!readError;
  $("disconnect").disabled=busy||!port;
  $("raw").disabled=busy||!size;
  $("csv").disabled=busy||!result;
  for(const id of ["rate","axis","seconds","condition"])$(id).disabled=busy||used;
}
async function receive(){
  const decoder=new TextDecoder();let pending="";
  try{
    while(true){
      const {value,done}=await reader.read();if(done)break;
      size+=value.byteLength;if(size>2*1024*1024)throw Error("Serial transcript size limit reached.");
      chunks.push(value.slice());pending+=decoder.decode(value,{stream:true});
      if(pending.length>100000)throw Error("Unterminated serial input.");
      let p;while((p=pending.indexOf("\n"))>=0){
        const line=pending.slice(0,p).replace(/\r$/,"").replace(/^[\u0000\u0080\uFFFD]+/,"").trim();pending=pending.slice(p+1);
        if(line){lines.push(line);if(recording&&/^\d+,-?\d+,-?\d+,-?\d+,-?\d+$/.test(line)){rowsSeen++;$("progress").value=rowsSeen;$("count").textContent=rowsSeen+" rows received (unvalidated)";}}
        if(lines.length>20000)throw Error("Too many serial lines.");
      }
    }
    if(port&&!busy){verified=false;status("Serial stream closed. Reconnect.");}
  }catch(e){readError=e;verified=false;status("Serial stream error: "+e.message);}
  finally{buttons();}
}
async function send(cmd){
  if(!port||readError||!port.writable)throw Error("Serial port unavailable.");
  if(!/^(i|rate (25|50|100|200|400)|axis [xyz]|r (3|8))$/.test(cmd))throw Error("Command not permitted.");
  const writer=port.writable.getWriter();
  try{await writer.write(new TextEncoder().encode(cmd+"\n"));}finally{writer.releaseLock();}
}
async function waitFor(from,match,ms){
  const until=performance.now()+ms;
  while(performance.now()<until){
    if(readError)throw readError;
    const a=lines.slice(from);const k=a.findIndex(match);
    if(k>=0)return a.slice(0,k+1);
    await delay(25);
  }
  throw Error("Timed out waiting for firmware reply.");
}
async function info(rate,axis){
  for(let attempt=1;attempt<=3;attempt++){
    status("Checking fresh sensor response ("+attempt+"/3)…");
    const from=lines.length;await send("i");
    try{
      const reply=await waitFor(from,x=>x.startsWith("# commands:"),1800);
      if(parseInfo(reply,rate,axis))return;
    }catch(e){if(readError)throw e;}
    await delay(350);
  }
  throw Error("Sensor identity or register validation failed. Do not record. Use local R5 diagnostics.");
}
async function ack(command,expected){
  const from=lines.length;await send(command);
  const a=await waitFor(from,x=>x===expected||x.startsWith("ERROR"),2500);
  if(a.at(-1)!==expected)throw Error(a.at(-1));
}
async function closePort(){
  verified=false;
  if(reader){try{await reader.cancel();}catch{}try{await pump;}catch{}try{reader.releaseLock();}catch{}reader=null;}
  if(port){try{await port.close();}catch{}port=null;}
}
async function action(fn){if(busy)return;busy=true;buttons();try{await fn();}catch(e){verified=false;status("Not complete: "+e.message);await closePort();}finally{busy=false;buttons();}}
$("connect").onclick=()=>action(async()=>{
  // Limit the chooser to the project's Silicon Labs CP210x bridge.
  port=await navigator.serial.requestPort({filters:[{usbVendorId:0x10c4}]});
  lines=[];chunks=[];size=0;readError=null;verified=false;used=false;result=null;rowsSeen=0;
  $("progress").value=0;$("count").textContent="No recording";$("summary").textContent="";for(const id of ["timePlot","fftPlot"])$(id).getContext("2d").clearRect(0,0,$(id).width,$(id).height);
  await port.open({baudRate:921600,bufferSize:65536,flowControl:"none"});
  reader=port.readable.getReader();pump=receive();
  await delay(1600);status("Port opened. Click Sensor check.");
});
$("check").onclick=()=>action(async()=>{await info();verified=true;status("Sensor verified · DEVID 0xE5 · config_ok=1.");});
$("disconnect").onclick=()=>action(async()=>{await closePort();status("Disconnected. Save the transcript before starting a new session.");});
$("record").onclick=()=>action(async()=>{
  const rate=Number($("rate").value),axis=$("axis").value,seconds=Number($("seconds").value),condition=$("condition").value;
  if(!verified||!rates[rate]||!["x","y","z"].includes(axis)||![3,8].includes(seconds)||!["Stationary","Reference","Modified"].includes(condition))throw Error("Invalid recording settings.");
  used=true;stem=condition+"_Browser_"+new Date().toISOString().replace(/[:.]/g,"-");
  await info();await ack("rate "+rate,"# rate="+rate);await ack("axis "+axis,"# axis="+axis);await info(rate,axis);
  rowsSeen=0;$("progress").max=rate*seconds;$("progress").value=0;recording=true;
  const from=lines.length;status("Recording passive acceleration…");
  try{
    await send("r "+seconds);
    const response=await waitFor(from,x=>x.startsWith("END ")||x.startsWith("ERROR"),(seconds+6)*1000);
    result=parseCapture(response,rate,axis,seconds);
    $("count").textContent=result.rows.length+" / "+rate*seconds+" validated rows";
    $("summary").textContent="COMPLETE · "+result.hz.toFixed(3)+" Hz measured · lost=0 · overrun=0 · errors=0 · END verified";
    draw($("timePlot"),result.rows.map(r=>[r[0]/1e6,r[1]*.0039]),"Time (s)","Acceleration (g)");
    draw($("fftPlot"),spectrum(result.rows.map(r=>r[1]*.0039),result.hz),"Frequency (Hz)","Amplitude (g)");
    status("Recording complete. Export TXT and CSV. Connect again for another recording.");
  }finally{recording=false;}
  await closePort();
});
function draw(canvas,points,xlabel,ylabel){
  const ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height,l=76,r=w-22,t=18,b=h-53;
  ctx.fillStyle="#101b2b";ctx.fillRect(0,0,w,h);
  const xmax=points.at(-1)[0]||1;let ymin=Math.min(...points.map(p=>p[1])),ymax=Math.max(...points.map(p=>p[1]));if(ymax===ymin){ymin-=.01;ymax+=.01;}
  ctx.font="12px system-ui";ctx.fillStyle="#c2d3e5";ctx.strokeStyle="#30465c";
  for(let j=0;j<=5;j++){const x=l+(r-l)*j/5,y=b-(b-t)*j/5;ctx.beginPath();ctx.moveTo(x,t);ctx.lineTo(x,b);ctx.moveTo(l,y);ctx.lineTo(r,y);ctx.stroke();ctx.fillText((xmax*j/5).toFixed(2),x-12,b+17);ctx.fillText((ymin+(ymax-ymin)*j/5).toPrecision(3),4,y+4);}
  ctx.fillText(xlabel,(l+r)/2-38,h-10);ctx.fillText(ylabel,l+4,13);
  ctx.strokeStyle="#00d4f5";ctx.lineWidth=1.3;ctx.beginPath();points.forEach(([x,y],i)=>{const px=l+x/xmax*(r-l),py=b-(y-ymin)/(ymax-ymin)*(b-t);i?ctx.lineTo(px,py):ctx.moveTo(px,py);});ctx.stroke();
}
function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$("raw").onclick=()=>download(new Blob(chunks,{type:"application/octet-stream"}),stem+".txt");
$("csv").onclick=()=>{if(result)download(new Blob(["time_us,accel_counts,ax_counts,ay_counts,az_counts\n",result.rows.map(r=>r.join(",")).join("\n"),"\n"],{type:"text/csv"}),stem+".csv");};
if(!supported)status("Web Serial unavailable. Use desktop Chrome or Edge over HTTPS, or download Local Studio.");
buttons();
