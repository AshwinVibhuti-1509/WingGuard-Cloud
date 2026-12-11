// UI restrictions only. Server independently rejects every write/hardware route.
(() => {
 const allowed=new Set(['overview','signal','frequency','comparison','library','evaluation','wing3d','spatial','modal','dynamics','frfmac']);
 const route=()=>{let id=location.hash.slice(1)||'overview';if(!allowed.has(id)){location.replace('/studio#overview');id='overview';}document.body.dataset.cloudPage=id;};
 window.addEventListener('hashchange',route); route();
})();
