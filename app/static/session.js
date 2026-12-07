const statusLabels = {queued: 'в очереди', running: 'выполняется', completed: 'завершён', failed: 'ошибка'};
let charts=[];
async function refresh(){
 const [sr,mr]=await Promise.all([fetch(`/api/sessions/${SESSION_ID}`),fetch(`/api/sessions/${SESSION_ID}/metrics?limit=240`)]); const s=await sr.json(),d=await mr.json();
 document.getElementById('sessionStatus').textContent=statusLabels[s.status]||s.status; document.getElementById('processedFrames').textContent=s.processed_frames;
 charts.forEach(c=>c.destroy()); charts=[]; const labels=d.map(x=>x.frame); const opt={responsive:true,animation:false,interaction:{mode:'index',intersect:false},scales:{x:{ticks:{maxTicksLimit:9}}}};
 charts.push(new Chart(document.getElementById('perfChart'),{type:'line',data:{labels,datasets:[{label:'FPS',data:d.map(x=>x.fps),pointRadius:0,borderWidth:1.5},{label:'Задержка, мс',data:d.map(x=>x.latency_ms),pointRadius:0,borderWidth:1.5}]},options:opt}));
 charts.push(new Chart(document.getElementById('qualityChart'),{type:'line',data:{labels,datasets:[{label:'PSNR, дБ',data:d.map(x=>x.psnr),pointRadius:0,borderWidth:1.5,yAxisID:'y'},{label:'SSIM',data:d.map(x=>x.ssim),pointRadius:0,borderWidth:1.5,yAxisID:'y1'}]},options:{...opt,scales:{x:{ticks:{maxTicksLimit:9}},y:{position:'left'},y1:{position:'right',min:0,max:1,grid:{drawOnChartArea:false}}}}}));
 charts.push(new Chart(document.getElementById('resourceChart'),{type:'line',data:{labels,datasets:[{label:'CPU, %',data:d.map(x=>x.cpu),pointRadius:0,borderWidth:1.5},{label:'GPU, %',data:d.map(x=>x.gpu),pointRadius:0,borderWidth:1.5}]},options:opt}));
 if(window.AUTO_REFRESH && ['queued','running'].includes(s.status)){setTimeout(()=>location.reload(),2500)}
} refresh();
