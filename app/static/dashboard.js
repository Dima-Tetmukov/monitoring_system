async function loadMetrics(){
 const res=await fetch(`/api/sessions/${window.SESSION_ID}/metrics?limit=180`); const d=await res.json();
 const labels=d.map(x=>x.frame);
 const base={responsive:true,animation:false,interaction:{mode:'index',intersect:false},scales:{x:{ticks:{maxTicksLimit:8}},y:{beginAtZero:false}}};
 new Chart(document.getElementById('perfChart'),{type:'line',data:{labels,datasets:[{label:'FPS',data:d.map(x=>x.fps),borderWidth:1.5,pointRadius:0},{label:'Задержка, мс',data:d.map(x=>x.latency_ms),borderWidth:1.5,pointRadius:0}]},options:base});
 new Chart(document.getElementById('qualityChart'),{type:'line',data:{labels,datasets:[{label:'PSNR, дБ',data:d.map(x=>x.psnr),borderWidth:1.5,pointRadius:0,yAxisID:'y'},{label:'SSIM',data:d.map(x=>x.ssim),borderWidth:1.5,pointRadius:0,yAxisID:'y1'}]},options:{...base,scales:{x:{ticks:{maxTicksLimit:8}},y:{position:'left'},y1:{position:'right',grid:{drawOnChartArea:false},min:0,max:1}}}});
} loadMetrics();
