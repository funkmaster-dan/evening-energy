const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let config={},state={},setup={},powerSensors=[],socSensors=[],energySensors=[],selected=[],currentTab='dashboard',formLoaded=false,socPlan='middle',datesEdited=false;
const titles={dashboard:['Overview',''],datasets:['Models',''],settings:['Settings','']};
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,d=1)=>v==null?'—':Number(v).toFixed(d);
const planName=k=>({none:'No export',low:'Conservative',middle:'Middle',high:'Optimistic'}[k]);

const hasScenarioRange=()=>Boolean(state.forecast?.ready&&state.forecast?.soc_projections?.[socPlan]?.outcomes);
const socLineKey=()=>'soc_point';
const socLineLabel=()=>'Median charge · '+planName(socPlan)+' plan';
const colors={load:'#d19d53',solar:'#73995a',soc:'#376c50',temperature:'#527fa5',actual:'#73995a',predicted:'#b59055'};
// Only show known explanations. Server exceptions can contain private configuration.
const explanations=[
 [/rejected the API token|401 Unauthorized/i,'Home Assistant rejected the token. Save a new access token in Settings, then test the connection.'],
 [/snapshot failed/i,'Couldn’t update live readings from Home Assistant. Trying again in 5 seconds.'],
 [/Window start and end must differ/,'Choose a different end time. A schedule can’t start and finish at the same time.'],
 [/panel bank/i,'Add at least one panel group. Each group needs a different ID.'],
 [/current job|job is running/,'Wait for the current update to finish, then try again.'],
 [/Connect to Home Assistant/,'Save your Home Assistant address and access token in Settings first.'],
 [/no recorded data|empty history/i,'No readings found for these dates. Check the sensors or choose different dates.'],
 [/unit override|per-entity units/,'When using multiple sensors, set Reading unit to Automatic.'],
 [/Unknown units/,'Check the unit in Home Assistant. For one sensor, you can choose its reading unit manually.'],
 [/dimension changed/,'This sensor switched between power and energy. Choose dates with one type of reading.'],
 [/non-overlapping|must be historical/,'Choose past dates. The test period must start after training ends.'],
 [/Consumption LightGBM/,'Open Models and update Home consumption for your current settings.'],
 [/Solar production model/,'Open Models and update solar production for your current settings.'],
 [/LightGBM needs/,'Choose 7 days of training readings and 4 days for testing. Testing needs 72 hours without gaps and earlier readings for context.'],
 [/measured solar training/,'Choose dates with solar readings, historical weather and a full day of daylight readings for testing.'],
 [/charge and discharge history|varying battery|battery validation/,'Choose dates with readings for both charging and discharging. Check the battery power and charge sensors.'],
 [/battery energy balance/,'Battery readings don’t match the expected energy use. Check the usable capacity and battery power sensor.'],
 [/sufficient dataset|training rows/,'There aren’t enough usable readings. Choose a longer period and prepare the readings again.'],
 [/cleaning policy|ERA5|inputs have changed|sensor mode/,'The readings need updating. Select Prepare readings again before training.'],
 [/existing candidate/,'Review the new model first. Select Use new model or Delete new model.'],
 [/quantile heads/,'The new model is missing part of its forecast range. Delete it and train again.'],
 [/Candidate predictions|candidate artifact|Cannot use this candidate|Delete this candidate/i,'This model can’t be used. Check the readings and settings, delete the new model and train again.'],
 [/Calibrate the battery|Battery efficiencies/,'Open Models and update Battery efficiency first.'],
 [/history start date/,'Choose a date to start collecting training readings.'],
 [/training history must include/,'Choose more days of battery history than test days.'],
 [/School calendar contained/,'No school term dates found. Check the calendar link in Advanced settings.'],
 [/weather|Open-Meteo/i,'Weather data is unavailable. Try updating the forecast again later.'],
 [/Generic hourly/,'The chart uses typical home usage. Update your models to calculate export.'],
 [/below the operating minimum/,'The battery is below your minimum charge. The forecast starts at its measured level.'],
 [/Monte Carlo/,'Use at least 500 simulations in Advanced settings for more consistent estimates.'],
 [/Battery SoC|within 15 minutes/,'Battery charge is missing or out of date. Check the charge sensor in Settings.'],
 [/Live HA/,'Some live readings are missing. The forecast still uses historical data.'],
 [/validation error/i,'Check the values and units you entered, then try again.']
];
function explain(value,fallback='Couldn’t finish this update. Check your settings and try again.'){
 return explanations.find(([pattern])=>pattern.test(value))?.[1]||fallback;
}
function showProblem(error){
 const box=$('#problem');
 box.hidden=false;
 box.querySelector('span').textContent=error.message;
 box.querySelector('small').textContent=error.info||'Please check your entries and try again.';
 box.querySelector('details').hidden=!error.info;
 box.dataset.route=error.route||'';box.dataset.method=error.method||'GET';
}
$('#problem button').onclick=()=>$('#problem').hidden=true;
async function api(url,options={}){
 const failure=(message,code)=>Object.assign(new Error(message),{
  route:url,method:options.method,info:`${localTime(Date.now())} · ${options.method||'GET'} /api${url.split('?')[0]} · ${code}`
 });
 let r,d;
 try{r=await fetch('/api'+url,{...options,headers:{'Content-Type':'application/json',...options.headers}});}
 catch(e){
  if(e.name==='AbortError')throw e;
  throw failure('Can’t reach the forecaster. Check your connection and try again.','Network error');
 }
 try{d=await r.json();}catch{throw failure('The forecaster returned an unreadable response. Try again.',`HTTP ${r.status} · Invalid response`);}
 if(!r.ok){
  const fallback=url==='/connect'||url.startsWith('/entities')?'Couldn’t connect to Home Assistant. Check the saved address and access token.':url==='/config'?'Check the settings you entered and try again.':undefined;
  const message=Array.isArray(d?.detail)?'Check the values you entered and try again.':explain(d?.detail,fallback);
  throw failure(message,`HTTP ${r.status}`);
 }
 if($('#problem').dataset.route===url && (options.method||'GET')===($('#problem').dataset.method||'GET'))$('#problem').hidden=true;
 return d;
}
function toast(t){$('#toast').textContent=t;$('#toast').classList.add('show');setTimeout(()=>$('#toast').classList.remove('show'),5500);}
const chartRegistry=new Map();let chartCounter=0,lastChartHover=null;
const chartTooltip=document.createElement('div');chartTooltip.id='chart-tooltip';chartTooltip.hidden=true;chartTooltip.setAttribute('role','tooltip');document.body.append(chartTooltip);
function interpolatePower(rows,end){
 if(!rows.length)return [];
 const endpoint={...rows.at(-1),time:end,hours:0};
 // Values belong to their full clock hour, including a partial first interval.
 const hourly=[...rows.filter((r,i)=>i===0||Math.floor(Date.parse(r.time)/3600000)!==Math.floor(Date.parse(rows[i-1].time)/3600000)).map(r=>({...r,time:new Date(Math.floor(Date.parse(r.time)/3600000)*3600000).toISOString()})),endpoint];
 const keys=['load_point','load_middle','load_low','load_high','solar_point','solar_middle','solar_low','solar_high','temperature_c'];
 let next=1;
 return [...rows,endpoint].map(row=>{
  const time=Date.parse(row.time);while(next<hourly.length-1&&Date.parse(hourly[next].time)<time)next++;
  const a=hourly[next-1],b=hourly[next],weight=(time-Date.parse(a.time))/(Date.parse(b.time)-Date.parse(a.time));
  return {...row,...Object.fromEntries(keys.map(key=>[key,a[key]==null||b[key]==null?null:a[key]+(b[key]-a[key])*weight]))};
 });
}
function chart(rows,series,{max=null,percent=false,band=null,hoursAxis=false,exportPeriods=false,windows=[],threshold=null,reserve=null,id=null,timeDomain=null,hover=null,yUnit='',forecastStart=null}={}){
 if(!rows?.length)return '<div class="empty">No data to chart yet.</div>';
 id=id||'plot-'+chartCounter++;
 const primary=series.filter(s=>s.axis!=='right'),rightSeries=series.filter(s=>s.axis==='right');
 const rightValues=rows.flatMap(v=>rightSeries.map(s=>v[s.key])).filter(v=>v!=null&&Number.isFinite(Number(v))).map(Number);
 const secondary=rightValues.length?{lowest:Math.floor(Math.min(...rightValues)/5)*5,highest:Math.ceil(Math.max(...rightValues)/5)*5}:null;
 if(secondary&&secondary.highest===secondary.lowest)secondary.highest+=5;
 const w=hover==='forecast'?Math.max(280,Math.round($('#dashboard').clientWidth-(innerWidth<=740?34:38))):900,baseHeight=hover==='forecast'?(innerWidth>=1400?260:230):245,l=(yUnit||hover==='forecast')?50:42,r=secondary?58:15,b=35;
 const highest=max??Math.max(.1,...rows.flatMap(v=>primary.flatMap(s=>[Number(v[s.key])||0,...(s.band?[Number(v[s.band[1]])||0]:[])])),...(band?rows.map(v=>Number(v[band[1]])||0):[]))*1.14;
 const lowest=percent?0:Math.min(0,...rows.flatMap(v=>primary.map(s=>Number(v[s.key])||0)))*1.1;
 const times=rows.map(v=>Date.parse(v.time));
 const start=timeDomain?Date.parse(timeDomain[0]):times[0],end=timeDomain?Date.parse(timeDomain[1]):times.at(-1);
 const useTime=Number.isFinite(start)&&end>start&&!hoursAxis;
 const timeX=t=>l+(t-start)*(w-l-r)/(end-start);
 const x=i=>useTime?timeX(times[i]):l+i*(w-l-r)/Math.max(1,rows.length-1);
 const eventX=i=>useTime?timeX(rows[i].interval_start??times[i]):x(i);
 // Stagger close labels and keep partial windows inside the chart edges.
 const lastX=[],windowLabels=windows.map(win=>{
  const centre=timeX((Date.parse(win.start)+Date.parse(win.end))/2);
  const anchor=Math.min(w-34,Math.max(34,centre));
  let lane=0;
  while(anchor-lastX[lane]<66)lane++;
  lastX[lane]=anchor;
  return {centre,anchor,lane,win};
 });
 const top=(forecastStart?26:12)+lastX.length*18,h=baseHeight+lastX.length*18;
 const y=v=>top+(h-top-b)*(1-((Number(v)||0)-lowest)/(highest-lowest));
 const rightY=v=>top+(h-top-b)*(1-(Number(v)-secondary.lowest)/(secondary.highest-secondary.lowest));
 chartRegistry.set(id,{rows,series,secondary,percent,hoursAxis,hover,start,end,useTime,w,h,l,r,top,b,highest,lowest});
 let out=`<div class="chart-wrap" data-chart-id="${id}"><svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${hover==='forecast'?(percent?'Battery charge forecast':'Consumption, solar and temperature forecast'):'Forecast chart'}">`;
 for(let i=0;i<=4;i++){let v=lowest+(highest-lowest)*i/4,yy=y(v);out+=`<line x1="${l}" x2="${w-r}" y1="${yy}" y2="${yy}"/><text x="${l-9}" y="${yy+3}" text-anchor="end">${v.toFixed(percent?0:1)}${percent?'%':yUnit?' '+esc(yUnit):''}</text>`;}
 if(secondary){for(let i=0;i<=4;i++){const v=secondary.lowest+(secondary.highest-secondary.lowest)*i/4;out+=`<text class="chart-right-tick" x="${w-r+9}" y="${rightY(v)+3}" text-anchor="start">${v.toFixed(1)}°C</text>`;}}
 if(forecastStart){const boundary=timeX(Date.parse(forecastStart));out+=`<rect class="chart-history-region" x="${l}" y="${top}" width="${Math.max(0,boundary-l)}" height="${h-top-b}" fill="#edf1ed" opacity=".65"/><line class="chart-forecast-start" x1="${boundary}" x2="${boundary}" y1="${top}" y2="${h-b}" style="stroke:#87998c;stroke-dasharray:3 4"/><text x="${l}" y="14">${boundary-l<104?'Past':'Past 24 hours'}</text><text x="${boundary+6}" y="14">Forecast →</text>`;}
 if(exportPeriods){for(let [key,color,height] of [['charging_window','#a9cce3',h-top-b],['peak_window','#f1ddb9',h-top-b],['battery_export_kw','#c28b3c',5]]){let first=null;for(let i=0;i<=rows.length;i++){let on=i<rows.length&&Number(rows[i][key])>0;if(on&&first===null)first=i;if(!on&&first!==null){let right=i<rows.length?eventX(i):w-r;out+=`<rect data-period="${key}" x="${eventX(first)}" y="${top}" width="${Math.max(1,right-eventX(first))}" height="${height}" fill="${color}" opacity="${height===5?'.9':'.25'}"/>`;first=null;}}}}
 for(const {centre,anchor,lane,win} of windowLabels){
  const labelY=top-9-lane*18;
  out+=`<g class="window-label"><title>${windowTime(win.start)} – ${windowTime(win.end)} · ${fmt(win.requested_export_kwh,2)} kWh</title>
   <path d="M${anchor},${labelY+3} L${centre},${top}" stroke="#bc8b45" fill="none"/>
   <text x="${anchor}" y="${labelY}" text-anchor="middle" style="font-weight:600;fill:#855614">${fmt(win.requested_export_kwh,2)} kWh</text></g>`;
 }
 if(threshold!=null)out+=`<line x1="${l}" x2="${w-r}" y1="${y(threshold)}" y2="${y(threshold)}" style="stroke:#b78a52;stroke-dasharray:5 4"/><text x="${w-r-4}" y="${y(threshold)-5}" text-anchor="end">Minimum ${threshold}%</text>`;
 if(reserve!=null)out+=`<line class="chart-reserve-line" x1="${l}" x2="${w-r}" y1="${y(reserve)}" y2="${y(reserve)}" style="stroke:#577a65;stroke-dasharray:7 4"/><text class="chart-reserve-label" x="${l+4}" y="${y(reserve)-5}" text-anchor="start">Reserve ${fmt(reserve,1)}%</text>`;
 for(let [range,color,key] of [[band,'#91b275',''],...series.filter(s=>s.band).map(s=>[s.band,s.color,s.key])]){if(!range)continue;let segment=[];const flush=()=>{if(segment.length){let pts=segment.map(i=>`${x(i)},${y(rows[i][range[0]])}`).concat([...segment].reverse().map(i=>`${x(i)},${y(rows[i][range[1]])}`)).join(' ');out+=`<polygon class="chart-band" data-series="${esc(key)}" points="${pts}" fill="${color}" opacity=".16"/>`;}segment=[];};rows.forEach((row,i)=>{if(range.every(k=>row[k]!=null&&Number.isFinite(Number(row[k]))))segment.push(i);else flush();});flush();}

 for(let s of series){const scale=s.axis==='right'?rightY:y;let segment=[];const flush=()=>{if(segment.length)out+=`<polyline class="chart-line" data-series="${esc(s.key)}" points="${segment.join(' ')}" fill="none" stroke="${s.color}" ${s.dash?`stroke-dasharray="${s.dash}"`:""} stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>`;segment=[];};rows.forEach((v,i)=>{if(v[s.key]!=null&&Number.isFinite(Number(v[s.key])))segment.push(`${x(i)},${scale(v[s.key])}`);else flush();});flush();}
 let count=Math.min(hover==='forecast'&&w<600?3:6,rows.length);
 for(let k=0;k<count;k++){let i=Math.round(k*(rows.length-1)/Math.max(1,count-1));let t=useTime?start+(end-start)*k/Math.max(1,count-1):times[i];let xx=useTime?timeX(t):x(i);let label=hoursAxis?rows[i].hours+'h':new Date(t).toLocaleString('en-AU',{timeZone:config.timezone,day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit',hour12:false});out+=`<text class="chart-time-tick" x="${xx}" y="${h-10}" text-anchor="${k===0?'start':k===count-1?'end':'middle'}">${hover==='forecast'&&w<600?`<tspan x="${xx}" dy="-8">${esc(label.split(', ')[0])}</tspan><tspan x="${xx}" dy="12">${esc(label.split(', ')[1]||'')}</tspan>`:esc(label)}</text>`;}
 return out+`<g class="chart-hover-layer" style="display:none"><line class="chart-cursor" y1="${top}" y2="${h-b}" style="stroke:#56765f;stroke-dasharray:4 3"/><g class="chart-hover-dots"></g></g></svg></div>`;
}
function nearestIndex(values,target){let left=0,right=values.length-1;while(left<right){let mid=Math.floor((left+right)/2);if(values[mid]<target)left=mid+1;else right=mid;}return left>0&&Math.abs(values[left-1]-target)<Math.abs(values[left]-target)?left-1:left;}
function hideChartHover(){chartTooltip.hidden=true;lastChartHover=null;$$('.chart-hover-layer').forEach(e=>e.style.display='none');}
function tooltipMetric(label,value,unit,lo=null,hi=null,rangeLabel=''){return `<div class="tooltip-metric"><span>${esc(label)}</span><strong>${fmt(value,2)} ${esc(unit)}</strong>${lo!=null&&hi!=null?`<small>${rangeLabel?esc(rangeLabel)+' · ':''}${fmt(lo,2)}–${fmt(hi,2)} ${esc(unit)}</small>`:''}</div>`;}
function drawChartHover(hoverState){
 let m=chartRegistry.get(hoverState.id),wrap=$(`[data-chart-id="${hoverState.id}"]`),svg=wrap?.querySelector('svg');if(!m||!svg)return hideChartHover();
 let point=svg.createSVGPoint();point.x=hoverState.clientX;point.y=hoverState.clientY;point=point.matrixTransform(svg.getScreenCTM().inverse());
 if(point.x<m.l||point.x>m.w-m.r||point.y<m.top||point.y>m.h-m.b)return hideChartHover();
 lastChartHover=hoverState;$$('.chart-hover-layer').forEach(e=>e.style.display='none');
 let time=m.start+(point.x-m.l)*(m.end-m.start)/(m.w-m.l-m.r),index,body,title;
 if(m.hover==='forecast'){
  let f=state.forecast,rows=f.forecast,p=(f.soc_projections?.[socPlan]?.forecast||rows);
  if(time<Date.parse(rows[0].time)){
   const history=f.actual_history||[];if(!history.length)return hideChartHover();
   const actual=history[nearestIndex(history.map(row=>Date.parse(row.time)),time)],batteryHistory=history.filter(row=>!row.power_only),battery=batteryHistory.length?batteryHistory[nearestIndex(batteryHistory.map(row=>Date.parse(row.time)),time)]:{};time=Date.parse(actual.time);
   title=new Date(time).toLocaleString('en-AU',{timeZone:config.timezone,weekday:'short',day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false});
   body=tooltipMetric('Measured home power',actual.load_provisional??actual.load_actual,'kW')+tooltipMetric('Actual solar production',actual.solar_provisional??actual.solar_actual,'kW')+tooltipMetric('Actual battery charge',battery.soc_actual,'%')+tooltipMetric('Temperature (Open-Meteo)',actual.temperature_actual,'°C')+`<div class="tooltip-note">Power: Home Assistant · interpolated hourly averages${actual.power_cutoff?'<br>Current-hour average through '+esc(new Date(actual.power_cutoff).toLocaleTimeString('en-AU',{timeZone:config.timezone,hour:'2-digit',minute:'2-digit',hour12:false})):''}<br>Battery: Home Assistant · 5-minute averages<br>Temperature: Open-Meteo recent-past model data</div>`;
  }else{
  let end=Date.parse(rows.at(-1).time)+rows.at(-1).hours*3600000;
  let boundaries=[...rows.map(r=>Date.parse(r.time)),end];index=nearestIndex(boundaries,time);time=boundaries[index];
  let powerRows=chartRegistry.get('forecast-power').rows,power=powerRows[nearestIndex(powerRows.map(row=>Date.parse(row.time)),time)],soc=index===0?{soc_scenario_low:f.live?.soc??state.live.soc,soc_scenario_high:f.live?.soc??state.live.soc,soc_point:f.live?.soc??state.live.soc}:p[index-1];
  let flow=p[Math.min(index,p.length-1)];
  title=new Date(time).toLocaleString('en-AU',{timeZone:config.timezone,weekday:'short',day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false});
  body=tooltipMetric(m.percent?'Average home power':'Home consumption',m.percent?flow.load_scenario_kw:(power.load_point??power.load_middle),'kW',m.percent?null:power.load_low,m.percent?null:power.load_high,'P10–P90')+tooltipMetric(m.percent?'Average solar power':'Solar generation',m.percent?flow.solar_scenario_kw:(power.solar_point??power.solar_middle),'kW',m.percent?null:power.solar_low,m.percent?null:power.solar_high,'P10–P90')+tooltipMetric('Temperature',power.temperature_c,'°C')+tooltipMetric(socLineLabel(),soc[socLineKey()],'%',soc.soc_scenario_low,soc.soc_scenario_high,'P10–P90')+tooltipMetric('Mean battery discharge',flow.battery_discharge_kw,'kW')+tooltipMetric('Mean grid export',flow.battery_export_kw,'kW')+tooltipMetric('Mean grid import',flow.grid_import_kw,'kW')+`<div class="tooltip-note">${esc(planName(socPlan))} plan · nearest forecast time</div>`;
  }
 }else{
  index=m.useTime?nearestIndex(m.rows.map(r=>Date.parse(r.time)),time):Math.round((point.x-m.l)*(m.rows.length-1)/(m.w-m.l-m.r));
  let row=m.rows[index];time=Date.parse(row.time);
  title=m.hoursAxis?row.hours+'-hour forecast':new Date(time).toLocaleString('en-AU',{timeZone:config.timezone,day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false});
  const labels={actual:'Actual',predicted:'Predicted',baseline:'Existing model',candidate:'New model',value:'Recorded value'};
  body=m.series.map(s=>tooltipMetric(s.label||labels[s.key]||s.key,row[s.key],m.percent?'%':s.unit||'')).join('');
  if(row.expected_readings!=null)body+=`<div class="tooltip-note">${row.available_readings} / ${row.expected_readings} prepared readings in this average</div>`;
 }
 for(let [id,meta] of chartRegistry){
  if(id!==hoverState.id&&!(m.hover==='forecast'&&meta.hover==='forecast'))continue;
  let layer=$(`[data-chart-id="${id}"] .chart-hover-layer`);if(!layer)continue;
  let i=meta.useTime?nearestIndex(meta.rows.map(r=>Date.parse(r.time)),time):index;
  let xx=meta.useTime?meta.l+(time-meta.start)*(meta.w-meta.l-meta.r)/(meta.end-meta.start):meta.l+i*(meta.w-meta.l-meta.r)/Math.max(1,meta.rows.length-1);
  layer.style.display='';let cursor=layer.querySelector('.chart-cursor');cursor.setAttribute('x1',xx);cursor.setAttribute('x2',xx);
  layer.querySelector('.chart-hover-dots').innerHTML=meta.series.map(s=>{const value=meta.rows[i][s.key];if(value==null||!Number.isFinite(Number(value)))return '';const scale=s.axis==='right'?meta.secondary:meta;let yy=meta.top+(meta.h-meta.top-meta.b)*(1-(Number(value)-scale.lowest)/(scale.highest-scale.lowest));return `<circle data-series="${esc(s.key)}" cx="${xx}" cy="${yy}" r="3.5" fill="${s.color}" stroke="white" stroke-width="1.5"/>`;}).join('');
 }
 chartTooltip.innerHTML=`<div class="tooltip-time">${esc(title)}</div>${body}`;chartTooltip.hidden=false;
 let rect=chartTooltip.getBoundingClientRect();chartTooltip.style.left=Math.max(8,Math.min(window.innerWidth-rect.width-8,hoverState.clientX+16))+'px';chartTooltip.style.top=Math.max(8,Math.min(window.innerHeight-rect.height-8,hoverState.clientY+14))+'px';
}
document.addEventListener('pointermove',e=>{let wrap=e.target.closest('.chart-wrap');if(wrap)drawChartHover({id:wrap.dataset.chartId,clientX:e.clientX,clientY:e.clientY});else if(lastChartHover)hideChartHover();});
document.addEventListener('pointerdown',e=>{if(e.pointerType==='touch'){let wrap=e.target.closest('.chart-wrap');if(wrap)drawChartHover({id:wrap.dataset.chartId,clientX:e.clientX,clientY:e.clientY});}});
window.addEventListener('resize',hideChartHover);window.addEventListener('scroll',hideChartHover,{passive:true});window.addEventListener('blur',hideChartHover);document.addEventListener('pointerleave',hideChartHover);

function legend(items){return `<div class="legend">${items.map(([label,color])=>`<span><i style="background:${color}"></i>${esc(label)}</span>`).join('')}</div>`;}
function jobLabel(label){if(label.startsWith('Calibrate ')){const id=label.slice('Calibrate '.length);return id==='solar-__combined'?'Training combined solar production':'Training: '+modelName(id);}return label;}
function jobsHTML(){return (state.jobs||[]).filter(j=>!j.model_results&&(j.status==='running'||j.status==='failed'&&Date.now()-new Date(j.finished_at)<600000)).map(j=>`<article class="panel job ${j.status==='failed'?'warning':''}"><strong>${esc(jobLabel(j.label))}</strong><p>${esc(j.status==='failed'?explain(j.message):j.message)}</p>${j.status==='running'?'<div class="progress-track"><span></span></div>':''}</article>`).join('');}
function forecastTotals(rows,horizon,metrics=[['Home use','load_point'],['Solar production','solar_point']]){
 const horizons=[];for(let hours=24;hours<horizon;hours+=24)horizons.push(hours);horizons.push(horizon);
 const start=Date.parse(rows[0]?.time);
 const total=(key,hours)=>rows.reduce((sum,row)=>{
  const duration=Math.max(0,Math.min(row.hours,hours-(Date.parse(row.time)-start)/3600000));
  return sum+row[key]*duration;
 },0);
 return `<div class="chart-summary forecast-totals"><table aria-label="Cumulative forecast energy totals"><thead><tr><th scope="col">Forecast totals</th>${horizons.map(hours=>`<th scope="col">${hours} h</th>`).join('')}</tr></thead><tbody>${metrics.map(([label,key])=>`<tr><th scope="row">${esc(label.split(' (')[0])}${label.includes(' (')?`<small>${esc(label.split(' (')[1].slice(0,-1))}</small>`:''}</th>${horizons.map(hours=>`<td>${rows.length?fmt(total(key,hours)):'—'} <span class="energy-unit">kWh</span></td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function batteryReview(){
 const review=state.battery_outcomes,rows=review?.records||[],metrics=review?.plans?.[socPlan]||{};
 const labels={schedule_success:'All targets and limits met',delivered:'Window target met',reserve_breached:'Below reserve',minimum_reached:'Minimum charge reached',unexpected_import:'Chance of unplanned grid use'};
 const percent=v=>fmt(v*100,1)+'%';
 const value=(r,k,unit)=>!(k in r)?'Pending':r[k]==null?'Missing':fmt(r[k],2)+unit;
 const time=t=>new Date(t).toLocaleString('en-AU',{timeZone:config.timezone,day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false});
 const rates=Object.entries(metrics).map(([k,m])=>`<tr><th>${labels[k]}</th><td>${m.samples}</td><td>${percent(m.predicted)}</td><td>${percent(m.observed)}</td></tr>`).join('');
 const history=rows.map(r=>{
  const p=r.plans[socPlan];
  return `<tr><th>${time(r.start)}<small>Forecast made ${time(r.issued)} · ends ${time(r.horizon_end)}</small></th><td>${fmt(p.target_kwh,2)}</td><td>${fmt(p.expected_kwh,2)}</td><td>${value(r,'export_kwh','')}${p.delivered==null?'':p.delivered?' · met':' · short'}</td><td>${value(r,'lowest_soc','%')} / ${fmt(r.reserve_soc,1)}%${r.reserve_breached?' · below':''}</td><td>${value(r,'unexpected_import_kwh','')}</td></tr>`;
 }).join('');
 return `<details id="battery-review" ${$('#battery-review')?.open?'open':''}><summary>Past exports and reserve levels · ${rows.length} window${rows.length===1?'':'s'}</summary>
 <p>Each window uses the last valid forecast issued before it opened. Battery export is estimated from measured power after home use. Reserve and extra imports cover the full forecast. The external controller may have followed a different plan.</p>
 ${rates?`<div class="forecast-totals"><table><thead><tr><th>${planName(socPlan)} plan</th><th>Windows</th><th>Mean forecast</th><th>Observed rate</th></tr></thead><tbody>${rates}</tbody></table></div>`:''}
 ${history?`<div class="forecast-totals"><table><thead><tr><th>Export window</th><th>Target (kWh)</th><th>Expected (kWh)</th><th>Estimated from readings (kWh)</th><th>Lowest / reserve</th><th>Extra import (kWh)</th></tr></thead><tbody>${history}</tbody></table></div><p>Rates exclude missing and pending readings. Only positive targets count toward delivery.</p>`:'<p>Waiting for a valid forecast just before an export window.</p>'}</details>`;
}
function batteryOutcomes(projection){
 const o=projection?.outcomes;
 if(!o||!state.forecast.ready)return '';
 const metrics=[['All targets and limits met',o.schedule_success_probability],['All exports without new or worse shortfalls',o.export_success_probability],['Below reserve',o.reserve_breach_probability],['Minimum charge reached',o.minimum_soc_probability],['Chance of unplanned grid use',o.unexpected_import_probability],['All exports delivered',o.export_delivery_probability]];
 const labels=metrics.filter(([,v])=>v!=null).map(([name,v])=>[name,fmt(100*v,1)+'%']);
 if(o.expected_soc_at_next_charge!=null)labels.push(['Average charge at start of grid charging',fmt(o.expected_soc_at_next_charge,1)+'%']);
 const windows=projection.export_windows||[];
 const targets=windows.map(win=>`<div class="diagnostic"><span>${windowTime(win.start)} · ${fmt(win.requested_export_kwh,2)} kWh</span><strong>${win.success_probability==null?'No export':fmt(100*win.success_probability)+'%'}</strong></div>`).join('');
 return `<div id="battery-outcomes">${targets?'<h3>Chance of success by window</h3>'+targets:''}<h3>Full forecast</h3>${labels.map(([name,v])=>`<div class="diagnostic"><span>${name}</span><strong>${v}</strong></div>`).join('')}</div>`;
}
function batteryForecastTotals(projection,horizon,currentWindow){
 const rows=(projection?.forecast||[]).map(row=>({...row,
  grid_import_charging_kw:row.charging_window?row.grid_import_kw:0,
  grid_import_outside_kw:row.charging_window?0:row.grid_import_kw
 }));
 return `<div class="battery-forecast-footer"><div class="chart-summary battery-export-total"><span>Expected export for the ${currentWindow?'current':'next'} window</span><strong>${fmt(projection?.modeled_export_kwh)} <span class="energy-unit">kWh</span></strong></div>${forecastTotals(rows,horizon,[['Expected export','battery_export_kw'],['Grid use (during charging windows)','grid_import_charging_kw'],['Grid use (outside charging windows)','grid_import_outside_kw']])}</div>`;
}
function dashboard(){let f=state.forecast||{},live=state.live||{},rows=f.forecast||[],planned=f.achievable_export_kwh||{},excess=f.excess_kwh||{},metricScenario=socPlan==='none'?'middle':socPlan,selectedSurplus=excess[metricScenario],selectedExport=socPlan==='none'?0:planned[metricScenario],peak=f.peak_active,projection=f.soc_projections?.[socPlan],socRows=projection?.forecast||rows,planLabel=planName(socPlan);const forecastStart=rows[0]?.time;
 const timeDomain=rows.length?[new Date(Date.parse(forecastStart)-24*3600000).toISOString(),new Date(Date.parse(rows.at(-1).time)+rows.at(-1).hours*3600000).toISOString()]:null;
 const actualRows=(f.actual_history||[]).filter(r=>Date.parse(r.time)>=Date.parse(timeDomain?.[0])&&Date.parse(r.time)<=Date.parse(forecastStart));
 const anchor={soc_actual:f.live?.soc??live.soc};
 const powerRows=rows.length?[...actualRows,...interpolatePower(rows,timeDomain[1])]:rows;
 const batteryRows=socRows.length?[...actualRows.filter(r=>!r.power_only),{time:forecastStart,...anchor,soc_scenario_low:anchor.soc_actual,soc_scenario_high:anchor.soc_actual,soc_point:anchor.soc_actual,peak_window:false,battery_export_kw:0},...socRows.map(r=>({...r,interval_start:Date.parse(r.time),time:new Date(Date.parse(r.time)+r.hours*3600000).toISOString()}))]:socRows;
 const horizon=f.horizon_hours||config.horizon_hours;
 const period=f.planned_export_window;
 const rate=projection?.export_windows?.[0]?.success_probability;
 const base=state.forecast?.soc_projections?.none?.outcomes;
 const baselineRisk=projection?.baseline_feasible===false&&base;


 const when=period?`${peak?'Current':'Next'} export window · ${peak?'Now':windowTime(period.start)} – ${windowTime(period.end)}`:'No export window in this forecast';
 const note=!f.ready?(!config.token_configured?'Connect to Home Assistant in Settings to get started.':f.warnings?.length?'Check the forecast warnings below.':'Waiting for the first forecast…')
  :!period?when:socPlan==='none'?'No export selected. See how much charge you could keep.'
  :baselineRisk?`${selectedExport===0?'No export is planned for this window. ':''}Even without export, ${fmt(100*(1-base.schedule_success_probability))}% of simulations dip below reserve or exceed grid limits within ${horizon} hours. See plan risks below.`
  :selectedExport===0?'No export is planned for this window.':'';
 const restorePlanFocus=document.activeElement?.id==='soc-export-plan';
 const open=new Set($$('#dashboard details[open]').map(el=>el.id));
 $('#dashboard').innerHTML=jobsHTML()+`
 <article class="export-card" id="achievable-export">
  <div class="export-top">
   <div><h2>Planned battery export</h2>
    <div class="amount">${fmt(f.ready&&period?selectedExport:null,2)} <span>kWh</span></div>
    ${f.ready&&period?`<div>${when}</div>`:''}
   </div>
   <div class="plan-info"><label>Export plan<select id="soc-export-plan">
    ${['low','middle','high','none'].map(v=>`<option value="${v}" ${socPlan===v?'selected':''}>${planName(v)}${v==='none'?'':' · '+({low:90,middle:50,high:10}[v])+'% target'}</option>`).join('')}
   </select></label>
   ${f.ready&&rate!=null?`<div>In <strong>${fmt(rate*100)}%</strong> of simulations, the battery met this window’s target without causing or worsening a shortfall.</div>`:''}
   </div>
  </div>
  ${note?`<p class="plan-note">${esc(note)}</p>`:''}
  <details id="plan-help"><summary>How this plan works</summary>
   <p>Conservative aims for success in 90% of simulations, Middle in 50% and Optimistic in 10%. A lower target can allow more export, with a higher risk of falling short.</p>
   <p>We apply the target separately to each window. Each simulation carries forward the charge left after earlier exports. We then check whether this window’s export can be delivered without causing or worsening a shortfall. If a shortfall is already expected, charge must recover to the level it would have reached without this export before the shortfall starts.</p>
   <p>The chance of meeting every target and limit across the whole forecast can be lower. See Plan risks and energy totals for that figure. Spare energy is what’s left after home use, minimum charge and reserve. Time, battery losses and power limits can reduce what reaches the grid. Your battery automation controls export. Changing this view only changes the forecast you see.</p>
  </details>
 </article>
 <div class="metrics">
  ${[['Battery charge',live.soc,'%',1],['Home power use',live.load_kw,'kW',2],['Solar power',live.solar_kw,'kW',2],['Spare energy'+(socPlan==='none'?' (Middle)':''),f.ready?selectedSurplus:null,'kWh',1]].map(([name,value,unit,d],index)=>`<div class="metric" ${index===3?'id="peak-surplus"':''}><div class="label">${name}</div><div class="value">${fmt(value,d)} <span class="unit">${unit}</span></div></div>`).join('')}
 </div>
 <article class="panel"><div class="chart-head"><h2>Battery charge forecast</h2><span class="badge">Next ${horizon} hours</span></div>
${legend([[socLineLabel(),colors.soc],[hasScenarioRange()?'Middle 80% of forecasts':'Range unavailable','#d9e5ca'],['Grid charging window','#a9cce3'],['Export window','#f1ddb9'],['Planned export','#c28b3c']])}
${chart(batteryRows,[{key:'soc_actual',color:colors.soc},{key:socLineKey(),color:colors.soc}],{max:100,percent:true,band:hasScenarioRange()?['soc_scenario_low','soc_scenario_high']:null,exportPeriods:true,windows:f.ready?(projection?.export_windows||[]):[],threshold:config.minimum_soc,reserve:config.reserve_kwh>0?Math.min(100,config.minimum_soc+100*config.reserve_kwh/config.battery_capacity_kwh):null,id:'forecast-soc',timeDomain,forecastStart,hover:'forecast'})}
<details id="risks"><summary>Plan risks and energy totals</summary>
 ${batteryOutcomes(projection)}
 ${f.ready?batteryForecastTotals(projection,horizon,peak):'<p>Waiting for a battery forecast.</p>'}
 </details>
 ${batteryReview()}
 </article>
 <article class="panel"><div class="chart-head"><h2>Energy forecast</h2><span class="badge">Next ${horizon} hours</span></div>
 ${legend([['Home power use',colors.load],['Solar production',colors.solar],['Temperature (°C)',colors.temperature]])}${chart(powerRows,[{key:'load_actual',color:colors.load},{key:'solar_actual',color:colors.solar},{key:'load_provisional',color:colors.load},{key:'solar_provisional',color:colors.solar},{key:'temperature_actual',color:colors.temperature,axis:'right',unit:'°C',dash:'5 4'},{key:'load_point',color:colors.load,band:['load_low','load_high']},{key:'solar_point',color:colors.solar,band:['solar_low','solar_high']},{key:'temperature_c',color:colors.temperature,axis:'right',unit:'°C',dash:'5 4'}],{id:'forecast-power',timeDomain,forecastStart,hover:'forecast',yUnit:'kW'})}
 <details id="energy-totals"><summary>Home and solar totals</summary>${forecastTotals(rows,horizon)}</details>
 </article>${(f.warnings||[]).map(w=>`<div class="info warning">${esc(explain(w,w))}</div>`).join('')}`;
 for(const el of $$('#dashboard details'))el.open=open.has(el.id);
 if(restorePlanFocus)$('#soc-export-plan').focus({preventScroll:true});
}
function windowTime(value){
 return new Date(value).toLocaleString('en-AU',{timeZone:config.timezone,day:'numeric',month:'short',hour:'numeric',minute:'2-digit'});
}
function solarTargets(){return config.solar_mode==='combined'?[{id:'__combined',name:'Combined production',entity:config.solar_ct_entity}]:config.banks;}
function modelName(id){if(id==='solar-__combined')return 'Solar · Combined production';if(id==='load')return 'Home consumption';if(id==='battery')return 'Battery efficiency';return 'Solar · '+(config.banks.find(b=>'solar-'+b.id===id)?.name||id);}
function selectedModelId(){return ($('#dataset-model').value||'load').replace(':','-');}
function batteryDetails(m){
 if(m.standby_kw==null)return [];
 const details=[`${m.charge_sessions} charge and ${m.discharge_sessions} discharge sessions · estimated standby loss ${fmt(m.standby_kw*1000,1)} W`];
 for(const [hours,w] of Object.entries(m.cumulative_validation)){
  details.push(w.samples?`${hours}h · ${w.samples} rolling windows · SoC MAE ${fmt(w.mae_soc_pp,2)} pp · bias ${fmt(w.bias_soc_pp,2)} pp`:`${hours}h · No complete validation windows`);
 }
 return [...details,...m.calibration_warnings.map(esc)];
}
function modelDetails(m){if(!m)return '';return [m.fitting_recipe?`Fitting history: ${m.fitting_recipe.recent_only?'recent monitor':'older and recent monitors'} · quiet targets ${m.fitting_recipe.exclude_quiet?'excluded from fitting':'included in fitting'}`:'',m.derivation_recipe?`Solar fitting: ${esc(m.derivation_recipe.replaceAll('_',' '))} · ${m.measured_training_rows??'—'} measured / ${m.derived_training_rows??'—'} derived targets`:'',m.inferred_capacity_kw!=null?`Effective panel capacity: ${fmt(m.inferred_capacity_kw,2)} kW`:'',m.charge_efficiency!=null?`Charge ${fmt(m.charge_efficiency*100)}% · discharge ${fmt(m.discharge_efficiency*100)}%`:'',...batteryDetails(m)].filter(Boolean).map(t=>`<div class="info">${t}</div>`).join('');}
function quantileValidationRows(model,baseline){
 const v=model.load_validation||model.forecast_validation,q=v?.quantile;
 const bv=baseline?.load_validation||baseline?.forecast_validation,b=bv?.quantile;
 if(!q)return [];
 const rows=[['Pinball P10',b?.pinball_low,q.pinball_low],['Pinball P50',b?.pinball_mid,q.pinball_mid],['Pinball P90',b?.pinball_high,q.pinball_high],['Coverage P10–P90',b?.coverage??b?.coverage_daylight,q.coverage??q.coverage_daylight],['Width (kW)',b?.width_kw??b?.width_daylight_kw,q.width_kw??q.width_daylight_kw]];
 for(const [key,label] of [['coverage_day','Day coverage'],['coverage_night','Night coverage'],['coverage_bright','Bright-hour coverage'],['width_bright_kw','Bright-hour width (kW)'],['zero_truncated_share','Zero lower-bound share'],['p90_bright_vs_capacity','Bright-hour P90 / capacity']])if(q[key]!=null)rows.push([label,b?.[key],q[key]]);
 for(const [key,label] of [['low','P10'],['middle','P50'],['high','P90']])if(q[key])rows.push([label+' strict CDF',b?.[key]?.cdf_strict,q[key].cdf_strict],[label+' inclusive CDF',b?.[key]?.cdf_inclusive,q[key].cdf_inclusive]);
 if(q.lower_tail!=null)rows.push(['Below P10',b?.lower_tail,q.lower_tail],['Above P90',b?.upper_tail,q.upper_tail]);
 return rows;
}
function quantileValidationDetails(m){
 const v=m.load_validation||m.forecast_validation,q=v?.quantile;if(!q)return '';
 return `<details><summary>Forecast range details</summary><p>The middle 80% range applies to each hour separately. Totals come from simulations of the full forecast.</p>${diagnosticValues({quantiles:q,lead_groups:v.lead_groups,day_night:v.day_night,brightness:v.brightness,seasonal:v.seasonal})}</details>`;
}
function solarValidationRows(model,baseline){
 const a=baseline?.forecast_validation,b=model.forecast_validation;if(!b)return [];
 const rows=[['Daytime MAE (kW)',a?.daytime?.mae,b.daytime?.mae],['Daytime RMSE (kW)',a?.daytime?.rmse,b.daytime?.rmse],['Daytime bias (kW)',a?.daytime?.bias_kw,b.daytime?.bias_kw],['Daytime R²',a?.daytime?.r2,b.daytime?.r2],['Daily energy MAE (kWh)',a?.daily?.energy_mae_kwh,b.daily?.energy_mae_kwh],['Daily energy bias (kWh)',a?.daily?.energy_bias_kwh,b.daily?.energy_bias_kwh],['Daily energy bias (%)',a?.daily?.energy_bias_pct,b.daily?.energy_bias_pct]];
 for(const h of [24,48,72]){rows.push([h+'h energy MAE (kWh)',a?.horizons?.[h]?.energy_mae_kwh,b.horizons?.[h]?.energy_mae_kwh],[h+'h energy bias (kWh)',a?.horizons?.[h]?.energy_bias_kwh,b.horizons?.[h]?.energy_bias_kwh]);}
 return rows.filter(([,a,b])=>a!=null||b!=null);
}
function solarValidationNote(m){
 const v=m.forecast_validation;if(!v)return '';
 const calibration=m.uncertainty_calibration,quantile=v.quantile||{},coverage=quantile.coverage??quantile.coverage_daylight;
 const status=calibration?.status==='residual-adjusted'?'The forecast range was adjusted using earlier test results':calibration?.status==='identity-selected'?'Earlier tests favoured the original forecast range':'There are too few independent readings to adjust the forecast range';
 const counts=`${v.unique_daylight_hours??'—'} distinct daylight hours · ${v.unique_target_hours??'—'} distinct total hours · ${v.daytime?.samples??quantile.samples??'—'} daylight forecast/target pairs`;
 return `<div class="info ${!calibration||calibration.status==='uncalibrated'?'warning':''}">${esc(status)}. ${coverage!=null?'Daylight readings inside the forecast range: '+fmt(100*coverage,1)+'% (target 80%). ':''}${calibration?.independently_selected?'Adjustment options were compared on later development history. ':'The calibration basis is described below. '}Future results may differ.</div>${m.history_warning?`<div class="info warning">${esc(m.history_warning)}</div>`:''}<p>${counts}. Repeated forecasts of an hour are not independent measurements.</p><p>${esc(v.chart_basis||'Legacy chart shows a limited validation segment. Retrain for a full-period chart.')}</p><details><summary>Solar test results</summary><div class="info">Validation replays archived ${esc(v.weather_model||config.weather_model)} forecasts issued at midnight, morning, midday and evening, allowing ${v.publication_buffer_hours??12} hours for weather-run publication. ${v.daily?.windows||0} complete daily totals; 24/48/72h windows: ${[24,48,72].map(h=>v.horizons?.[h]?.windows||0).join(' / ')}. Windows overlap. Positive bias means overprediction. Headline power errors use measured daylight; night zeros are reported separately.</div><p>Point forecast: ${m.point_method?.head==='mean'?'mean / energy model':'hourly median'}. Fitting weather: ${esc(m.weather_basis||'Historical relationship')}. ${esc(calibration?.note||'')}</p><div class="comparison-wrap"><table class="comparison"><thead><tr><th>Lead time</th><th>Daylight coverage</th><th>Above P90</th></tr></thead><tbody>${Object.entries(v.lead_groups||{}).map(([lead,g])=>`<tr><td>${esc(lead)}</td><td>${g.coverage==null?'—':fmt(g.coverage*100,1)+'%'}</td><td>${g.upper_tail==null?'—':fmt(g.upper_tail*100,1)+'%'}</td></tr>`).join('')}</tbody></table></div>${v.all_hours?`<p>All-hours MAE (includes nighttime zeros): ${fmt(v.all_hours.mae,3)} kW.</p>`:''}<details><summary>Selection and target counts</summary>${diagnosticValues({configuration:m.parameters,point_method:m.point_method,uncertainty_calibration:calibration,calibration:m.calibration,counts:m.target_counts_by_stage,configuration_search:m.configuration_search?.map(r=>({configuration:r.configuration,score:r.score,point_method:r.point_method})),weather_ablation:m.weather_ablation})}</details>${v.skipped?.length?`<p>${v.skipped.length} issue replays skipped because weather or measured targets were incomplete.</p>`:''}</details>`;
}
let autoTrainingFormLoaded=false;
let forecastWindow=null,windowTimer,windowRequest,windowRevision=0;
let historyEdited=false,startEdited=false;

function savedAutomaticTraining(id){
 return id==='battery'?config.battery_auto_train_enabled:config.forecast_auto_training?.[id];
}
const shortDate=value=>value?new Date(value.slice(0,10)+'T00:00:00').toLocaleDateString('en-AU',{day:'numeric',month:'short',year:'numeric'}):'—';
const localTime=value=>new Date(value).toLocaleString('en-AU',{timeZone:config.timezone,day:'numeric',month:'short',year:'numeric',hour:'numeric',minute:'2-digit'});
function showTrainingStatus(selector,info){
 const notes=[];
 if(info){
  if(info.message&&info.status!=='complete')notes.push(info.status==='failed'?explain(info.message):info.message);
  if(info.last_run)notes.push('Last trained '+localTime(info.last_run)+'.');
  if(info.next_run)notes.push('Next run '+localTime(info.next_run)+'.');
 }
 const status=$(selector),text=notes.join(' ');
 if(status.textContent!==text)status.textContent=text;
 status.hidden=!text;
 status.classList.toggle('warning',Boolean(info&&['failed','interrupted'].includes(info.status)));
}
function forecastTrainingOptions(fields,automatic){
 const mode=automatic?fields.forecast_auto_mode.value:'growing';
 const history=fields.forecast_auto_history_days,start=fields.forecast_auto_start_date;
 return {mode,cadence:fields.forecast_auto_cadence.value,entities:selected,combine:fields.combine.value,
         history_days:automatic&&mode==='rolling'&&historyEdited&&history.validity.valid?history.valueAsNumber:null,
         start_date:automatic&&mode==='growing'&&startEdited&&start.validity.valid?start.value:null};
}
function refreshTrainingWindow(){
 clearTimeout(windowTimer);
 windowRequest?.abort();
 const revision=++windowRevision,id=selectedModelId();
 forecastWindow=null;
 if(currentTab!=='datasets'||!id||id==='battery')return;
 const fields=$('#dataset-form').elements;
 if(!startEdited)fields.forecast_auto_start_date.value='';
 const options=forecastTrainingOptions(fields,fields.forecast_auto_enabled.checked);
 if(!options.entities.length){
  forecastWindow={reason:'Select sensors to estimate dates.'};
  renderAutoTraining();
  return;
 }
 renderAutoTraining();
 windowTimer=setTimeout(async()=>{
  windowRequest=new AbortController();
  try{
   const preview=await api('/training-window/'+encodeURIComponent(id),{
    method:'POST',body:JSON.stringify(options),signal:windowRequest.signal
   });
   if(revision!==windowRevision)return;
   if(!historyEdited)fields.forecast_auto_history_days.value=preview.suggested_history_days??'';
   if(!startEdited)fields.forecast_auto_start_date.value=preview.first_date??'';
   forecastWindow=preview;
  }catch(error){
   if(revision!==windowRevision)return;
   forecastWindow={reason:error.message==='Not Found'
    ? 'Restart the app to load training window estimates.'
    : 'Could not estimate dates. '+error.message};
  }
  renderAutoTraining();
 },300);
}
function renderAutoTraining(){
 const fields=$('#dataset-form').elements;
 const enabled=fields.battery_auto_train_enabled,history=fields.battery_auto_train_history_days;
 const validation=fields.battery_auto_train_validation_days,cadence=fields.battery_auto_train_cadence;
 if(!autoTrainingFormLoaded){
  enabled.checked=Boolean(config.battery_auto_train_enabled);
  history.value=config.battery_auto_train_history_days??9;
  validation.value=config.battery_auto_train_validation_days??2;
  cadence.value=config.battery_auto_train_cadence??'weekly';
  autoTrainingFormLoaded=true;
 }
 const batterySelected=$('#dataset-model').value==='battery';
 const id=selectedModelId(),saved=savedAutomaticTraining(id);
 const forecastEnabled=fields.forecast_auto_enabled,forecastMode=fields.forecast_auto_mode;
 const forecastSchedule=!batterySelected&&forecastEnabled.checked;
 const showSchedule=batterySelected?enabled.checked:forecastSchedule;
 const autoMode=showSchedule||Boolean(saved);
 enabled.disabled=!batterySelected;
 for(const field of [history,validation,cadence])field.disabled=!batterySelected||!showSchedule;
 validation.max=history.valueAsNumber-1;
 $('#battery-auto-training').hidden=!batterySelected;
 $('#battery-auto-options').hidden=!batterySelected||!showSchedule;
 $('#forecast-auto-training').hidden=batterySelected;
 $('#forecast-auto-options').hidden=!forecastSchedule;
 forecastEnabled.disabled=batterySelected;
 forecastMode.disabled=!forecastSchedule;
 fields.forecast_auto_cadence.disabled=!forecastSchedule;
 const rolling=forecastMode.value==='rolling';
 $('#rolling-history-field').hidden=!rolling;
 $('#growing-start-field').hidden=rolling;
 fields.forecast_auto_history_days.disabled=!forecastSchedule||!rolling;
 fields.forecast_auto_start_date.disabled=!forecastSchedule||rolling;
 const preview=$('#forecast-window-preview'),resolved=forecastWindow?.dates;
 if(forecastSchedule){
  let text=forecastWindow?.reason||'Checking sensor history…';
  if(resolved)text=`Training ${shortDate(resolved.train_start)} to ${shortDate(resolved.train_end)}. Testing ${shortDate(resolved.validation_start)} to ${shortDate(resolved.validation_end)} (${forecastWindow.validation_days} days).`;
  if(preview.textContent!==text)preview.textContent=text;
  preview.classList.toggle('warning',Boolean(forecastWindow?.reason));
 }
 $('#manual-date-fields').hidden=showSchedule;
 $$('#manual-date-fields input').forEach(field=>{
  field.disabled=showSchedule;
  field.required=!autoMode;
 });
 $('#manual-training-help').hidden=showSchedule;
 $('#battery-manual-help').hidden=!batterySelected;
 $('#forecast-training-help').hidden=batterySelected;
 $('#prepare-data-label').textContent=autoMode?'Save training settings':'Prepare readings';
 $('#prepare-data-button').disabled=Boolean(state.busy);
 applySuggestedDates();
 showTrainingStatus('#battery-auto-status',batterySelected&&showSchedule&&saved?state.battery_auto_training:null);
 showTrainingStatus('#forecast-auto-status',forecastSchedule&&saved?state.forecast_auto_training?.[id]:null);
}
$('#train-all').onclick=async function(){
 this.disabled=true;
 try{
  await api('/train-all',{method:'POST'});
  await refreshState();
 }catch(err){showProblem(err);this.disabled=false;}
};
function renderAllTraining(){
 const job=(state.jobs||[]).findLast(j=>j.model_results);
 const running=job?.status==='running';
 $('#train-all').disabled=Boolean(state.busy);
 $('#train-all').textContent=running?'Updating…':'Update all models';
 const panel=$('#train-all-results');
 if(!job){panel.innerHTML='';return;}
 const rows=Object.entries(job.model_results);
 const count=rows.filter(([,status])=>status==='Activated').length;
 const message=running||job.status==='failed'?(running?job.message:explain(job.message)):`${count} of ${rows.length} models updated · ${localTime(job.finished_at)}`;
 panel.innerHTML=`<div class="info ${!running&&count<rows.length?'warning':''}"><strong>${esc(message)}</strong>${running?'<div class="progress-track"><span></span></div>':''}
 ${rows.map(([id,status])=>`<div>${esc(modelName(id))} · ${esc(status.startsWith("Failed")?explain(status):status.replace("candidate awaiting review","new model waiting for review").replace("Activated","Updated"))}</div>`).join('')}</div>`;
}
let renderedModels='';
function showModelList(){
 const list=$('#model-list');
 const html=[...$('#dataset-model').options].map(option=>{
  const id=option.value.replace(':','-');
  const model=state.models?.find(m=>m.dataset_id===id);
  const pending=state.candidates?.some(m=>m.dataset_id===id);
  const auto=savedAutomaticTraining(id);
  const info=id==='battery'?state.battery_auto_training:state.forecast_auto_training?.[id];
  const failed=['failed','interrupted'].includes(info?.status);
  const status=pending?'Review new model':failed?'Update failed':model?'In use':'Set up';
  return `<div class="model-item"><div><strong>${esc(option.textContent)}</strong><small>${auto?'Automatic':'Manual'} updates${model?' · Last trained '+localTime(model.trained_at):''}</small></div>
    <span class="badge ${failed||pending||!model?'warn':''}">${status}</span>
    <button class="secondary" data-manage="${esc(option.value)}" aria-label="Manage ${esc(option.textContent)}">Manage</button></div>`;
 }).join('');
 if(renderedModels!==html){list.innerHTML=html;renderedModels=html;}
}
$('#model-list').onclick=e=>{
 const button=e.target.closest('[data-manage]');
 if(!button)return;
 $('#dataset-model').value=button.dataset.manage;
 $('#model-list').hidden=true;
 $('#model-editor').hidden=false;
 setDatasetDefaults();
 $('#close-editor').focus();
 $('#model-editor').scrollIntoView({block:'start'});
};
$('#close-editor').onclick=()=>{
 $('#model-editor').hidden=true;
 $('#model-list').hidden=false;
 window.scrollTo(0,0);
};
function diagnosticValues(data){
 if(data==null)return '—';
 if(typeof data!=='object')return esc(data);
 return Object.entries(data).map(([key,value])=>{
  const label=Array.isArray(data)?'Item '+(Number(key)+1):key.replaceAll('_',' ');
  return value&&typeof value==='object'
    ?`<details><summary>${esc(label)}</summary>${diagnosticValues(value)}</details>`
    :`<div class="diagnostic"><span>${esc(label)}</span><strong>${esc(value??'—')}</strong></div>`;
 }).join('')||'No readings';
}
function datasets(){
 showModelList();
 renderAllTraining();
 if($('#model-editor').hidden)return;
 renderAutoTraining();
 const id=selectedModelId(),d=(state.datasets||[]).find(x=>x.id===id),existing=(state.models||[]).find(x=>x.dataset_id===id),candidate=(state.candidates||[]).find(x=>x.dataset_id===id);
 const disabled=state.busy?'disabled':'',autoMode=savedAutomaticTraining(id);
 let html=jobsHTML()+`<article class="panel"><div class="eyebrow">${autoMode?'TRAINING DATA':'TRAIN NEW MODEL'}</div><h2>${autoMode?'Latest training data':d?'Data prepared':'Prepare readings first'}</h2>`;
 if(d)html+=`<div class="metric-grid"><div><small>Training readings</small><strong>${d.training_rows.toLocaleString()}</strong></div><div><small>Test readings</small><strong>${d.validation_rows.toLocaleString()}</strong></div><div><small>Coverage</small><strong>${d.coverage_pct}%</strong></div></div>${chart(d.preview,[{key:'value',color:colors.solar,label:d.preview_hours>1?'Average prepared value':'Prepared value',unit:['load','solar'].includes(d.kind)?'kW':''}])}${d.preview_hours>1?`<p>${d.preview_hours>=24?d.preview_hours/24+'-day':d.preview_hours+'-hour'} averages of prepared ${['load','solar'].includes(d.kind)?'power (kW)':'values'}. Missing readings are omitted from averages; fully missing periods appear as gaps.</p>`:''}<p>Prepared ${esc(localTime(d.created_at))}. Training: ${shortDate(d.request?.train_start)}–${shortDate(d.request?.train_end)}. Test dates: ${shortDate(d.request?.validation_start)}–${shortDate(d.request?.validation_end)}.</p><p>${d.sufficient?'Ready to train':esc(explain(d.readiness))}. ${d.kind==='solar'&&d.quality?Object.entries(d.quality.excluded_by_reason||{}).filter(([reason])=>!reason.startsWith('derived')&&reason!=='missing').reduce((n,[_,r])=>n+r.hours,0):d.filtered_outliers} invalid readings excluded. ${d.kind==='solar'?d.filled_hours+' estimated solar hours.':''}</p>${d.calendar?.missing_school_hours?`<div class="info warning">School-calendar coverage is missing for ${d.calendar.missing_school_hours} hours.</div>`:''}`;
 if(d?.availability?.excluded_leading_hours>0)html+=`<div class="info">${fmt(d.availability.excluded_leading_hours,1)} hours before recorded history excluded. ${d.availability.first_recorded_at?'Readings begin '+esc(new Date(d.availability.first_recorded_at).toLocaleString('en-AU',{timeZone:config.timezone}))+'.':'No readings are available in the selected period.'}</div>`;
 if(d?.quality)html+=`<details><summary>Data quality and history coverage</summary>${qualitySummary(d)}</details>`;
 if(autoMode){if(!d)html+='<p>History will appear after the first run prepares it.</p>';}
 else html+=`<p>${candidate?'Use or delete the new model before training again.':'The model learns from earlier readings. We test it on later readings so you can review the results before switching.'}</p><button class="primary train" data-id="${esc(id)}" ${!d?.sufficient||candidate||state.busy?'disabled':''}>Train new model →</button>`;
 html+=`</article><article class="panel"><div class="eyebrow">${autoMode?'RESULTS':'REVIEW'}</div><h2>${autoMode&&!candidate?id==='battery'?'Battery calibration':'Current model':'Model comparison'}</h2><p>${existing?'Current model trained '+esc(localTime(existing.trained_at))+'.':autoMode?'No current model yet.':'No current model yet. Use your first model to start forecasting.'}</p>${modelDetails(existing)}`;
 if(candidate){
  const baseline=candidate.comparison,pairedCandidate=baseline?.candidate_metrics?{...candidate,metrics:baseline.candidate_metrics,forecast_validation:candidate.kind==='solar'?baseline.candidate_validation:candidate.forecast_validation,load_validation:candidate.kind==='load'?baseline.candidate_validation:candidate.load_validation}:candidate,rows=[['MAE ('+(candidate.metric_unit||'kW')+')',baseline?.metrics?.mae,pairedCandidate.metrics?.mae],['RMSE',baseline?.metrics?.rmse,pairedCandidate.metrics?.rmse],['R²',baseline?.metrics?.r2,pairedCandidate.metrics?.r2]];
  for(const [h,w] of Object.entries(candidate.cumulative_validation||{})){
   const active=baseline?.cumulative_validation?.[h];
   if(w.samples)rows.push([h+'h energy MAE (kWh)',active?.mae_kwh,w.mae_kwh],[h+'h bias (kWh)',active?.bias_kwh,w.bias_kwh]);
  }
  rows.push(...solarValidationRows(pairedCandidate,baseline));
  if(candidate.load_validation){for(const h of [24,48,72]){rows.push([h+'h energy MAE (kWh)',baseline?.load_validation?.horizons?.[h]?.energy_mae_kwh,pairedCandidate.load_validation.horizons?.[h]?.energy_mae_kwh],[h+'h bias (kWh)',baseline?.load_validation?.horizons?.[h]?.energy_bias_kwh,pairedCandidate.load_validation.horizons?.[h]?.energy_bias_kwh],[h+'h underprediction (kWh)',baseline?.load_validation?.horizons?.[h]?.underprediction_kwh,pairedCandidate.load_validation.horizons?.[h]?.underprediction_kwh]);}rows.push(['Overnight energy MAE (kWh)',baseline?.load_validation?.overnight?.energy_mae_kwh,pairedCandidate.load_validation.overnight?.energy_mae_kwh],['Hourly bias (kW)',baseline?.metrics?.bias,pairedCandidate.metrics?.bias]);}
  rows.push(...quantileValidationRows(pairedCandidate,baseline));
  html+=`<p>New model trained ${esc(localTime(candidate.trained_at))}. Test dates: ${esc(new Date(candidate.validation_start).toLocaleDateString('en-AU',{timeZone:config.timezone}))}–${esc(new Date(Date.parse(candidate.validation_end)-1).toLocaleDateString('en-AU',{timeZone:config.timezone}))}.</p><p>${baseline?candidate.kind==='battery'?'Both models use the same five-minute validation intervals. Bias is predicted minus measured stored energy.':'The table compares identical issues after both models’ fitting cutoffs. Full testing for the new model is reported separately below. Lower MAE and RMSE are better; higher R² is better.':'No compatible paired comparison is available.'}</p><div class="comparison-wrap"><table class="comparison"><thead><tr><th>Test measure</th><th>Current</th><th>New</th></tr></thead><tbody>${rows.map(([label,a,b])=>`<tr><td>${esc(label)}</td><td>${fmt(a,3)}</td><td>${fmt(b,3)}</td></tr>`).join('')}</tbody></table></div>`;
  const baselineTimes=new Map((baseline?.chart||[]).map(p=>[p.time,p.predicted]));const points=(baseline?.candidate_chart||candidate.chart).map(p=>({...p,baseline:baselineTimes.get(p.time)}));
  html+=(candidate.comparison_note?`<div class="info">${esc(candidate.comparison_note)}</div>`:'')+solarValidationNote(candidate)+loadValidationNote(candidate)+quantileValidationDetails(candidate);
  html+=legend([['Actual',colors.actual],['New model',colors.predicted],...(baseline?[['Current model','#657d96']]:[])])+chart(points,[{key:'actual',color:colors.actual},{key:'predicted',color:colors.predicted},...(baseline?[{key:'baseline',color:'#657d96'}]:[])])+modelDetails(candidate)+`<p>${candidate.kind==='solar'?'Testing covers '+(candidate.forecast_validation?.unique_target_hours??'—')+' distinct target hours; forecast windows overlap.':candidate.validation_rows.toLocaleString()+' test readings.'} Use the new model to replace your current model, or delete it to keep the current model.</p><div class="model-actions"><button class="primary model-promote" data-id="${esc(id)}" ${disabled}>Use new model</button><button class="secondary model-delete" data-id="${esc(id)}" ${disabled}>Delete new model</button></div>`;
 }else if(existing){html+=`<p>${existing.kind==='solar'?'Average daytime forecast error (MAE)':'Average forecast error (MAE)'}: ${fmt(existing.forecast_validation?.daytime?.mae??existing.metrics?.mae,3)} ${esc(existing.metric_unit||'kW')}.</p>${solarValidationNote(existing)}${loadValidationNote(existing)}${existing.forecast_validation?`<div class="comparison-wrap"><table class="comparison"><thead><tr><th>Test measure</th><th>Current model</th></tr></thead><tbody>${solarValidationRows(existing).map(([label,_,value])=>`<tr><td>${esc(label)}</td><td>${fmt(value,3)}</td></tr>`).join('')}</tbody></table></div>`:''}${legend([['Actual',colors.actual],['Current model',colors.predicted]])}${chart(existing.chart,[{key:'actual',color:colors.actual},{key:'predicted',color:colors.predicted}])}`;}
 else if(!autoMode)html+='<p>Calibration results will appear here.</p>';
 if(!candidate&&(existing?.load_validation?.quantile||existing?.forecast_validation?.quantile))html+=`<details><summary>Forecast range accuracy</summary><div class="comparison-wrap"><table class="comparison"><thead><tr><th>Test measure</th><th>Current model</th></tr></thead><tbody>${quantileValidationRows(existing).map(([label,_,value])=>`<tr><td>${esc(label)}</td><td>${fmt(value,3)}</td></tr>`).join('')}</tbody></table></div>${quantileValidationDetails(existing)}</details>`;
 if(existing||candidate)html+=`<details><summary>Understanding accuracy</summary>
 <p>Average absolute error (MAE) tells you how far forecasts missed by on average. RMSE gives larger misses more weight. Lower is better for both.</p>
 <p>Bias shows whether forecasts tend to run high or low. R² measures how well predictions explain variation in readings. A perfect fit scores 1.</p>
 <p>The shaded range (P10–P90) covers the middle 80% of forecasts at each time. Range coverage shows how often readings fell inside it. Pinball loss scores each percentile. Lower is better for the same percentile and test readings.</p></details>`;
 if($('#dataset-results').contains(document.activeElement)&&document.activeElement.matches('input, select'))return;
 $('#dataset-results').innerHTML=html+'</article>';
}
function sensorOptions(value='',context='power'){let sensors=context==='soc'?socSensors:context==='energy'?energySensors:powerSensors;let options=sensors.map(s=>`<option value="${esc(s.id)}" ${s.id===value?'selected':''}>${esc(s.name)} (${esc(s.unit)})</option>`).join('');if(value&&!sensors.some(s=>s.id===value))options=`<option selected value="${esc(value)}">${esc(value)}</option>`+options;return options;}
function bankRow(bank){let div=document.createElement('div');div.className='repeat-row bank-row';div.dataset.id=bank.id;div.innerHTML=`<div class="repeat-head">Panel group<button type="button" class="remove">Remove</button></div><label>Name<input data-key="name" value="${esc(bank.name)}" required></label><label data-bank-sensor>Solar production sensor<select data-key="entity">${sensorOptions(bank.entity)}</select></label><label data-panel-count>Number of panels<input data-key="panel_count" type="number" min="1" step="1" value="${bank.panel_count||1}" required></label><div class="form-grid"><label>Direction (azimuth °)<input data-key="azimuth" type="number" min="0" max="360" value="${bank.azimuth}"></label><label>Tilt (°)<input data-key="tilt" type="number" min="0" max="90" value="${bank.tilt}"></label></div><p>Direction: N 0°, E 90°, S 180°, W 270°.</p>`;$('#banks').append(div);updateSolarMode();}
function updateSolarMode(){
 const combined=$('#solar-mode').value==='combined';
 $('#solar-mode-help').textContent=combined?'Uses the Solar output sensor selected under Live sensor data. Choose total AC solar production in W or kW, excluding battery discharge. Enter panel counts, direction and tilt for each bank. Counts assume comparable panels; one model learns total production.':'Use one bank per panel orientation. Select individual string sensors or their combined sensor without double counting. Panel capacity is estimated during training.';
 $$('.bank-row').forEach(row=>{for(const [selector,visible] of [['[data-bank-sensor]',!combined],['[data-panel-count]',combined]]){const label=row.querySelector(selector);label.hidden=!visible;label.querySelector('input,select').disabled=!visible;}});
}
function windowTimes(windows){return windows.map(w=>w.start+'–'+w.end).join(' · ')||'None';}
function windowRow(win,type='charging'){
 const charging=type==='charging',rateKey=charging?'charge_kw':'discharge_kw',limit=charging?config.battery_charge_limit_kw:config.battery_discharge_limit_kw,maximum=win[rateKey]==null||win[rateKey]>=limit,div=document.createElement('div');
 div.className='repeat-row schedule-window '+(charging?'window-row':'export-window-row');
 div.innerHTML=`<div class="repeat-head">${charging?'Charging':'Export'} window<button type="button" class="remove">Remove</button></div><div class="window-fields"><label>Starts<input data-key="start" type="time" value="${esc(win.start)}" required></label><label>Ends<input data-key="end" type="time" value="${esc(win.end)}" required></label>${charging?`<label>Import allowance (kWh)<input data-key="limit_kwh" type="number" min="0" step="any" value="${win.limit_kwh}" required></label>`:''}<div class="charge-rate"><span class="field-label">${charging?'Charge':'Discharge'} rate</span><label class="check"><input type="checkbox" data-inverter-maximum ${maximum?'checked':''}>Inverter maximum</label><label data-custom-rate ${maximum?'hidden':''}>Rate (kW)<input data-key="${rateKey}" type="number" min="0" step="any" value="${maximum?limit:win[rateKey]}" ${maximum?'disabled':''} required></label></div></div>`;
 $(charging?'#windows':'#export-windows').append(div);
}
function scheduleWindowData(row){
 const values=Object.fromEntries([...row.querySelectorAll('[data-key]')].map(el=>[el.dataset.key,el.type==='number'?Number(el.value):el.value]));
 if(row.querySelector('[data-inverter-maximum]')?.checked)values[row.classList.contains('window-row')?'charge_kw':'discharge_kw']=null;
 return values;
}
let homeMap=null,homeMarker=null;
function homeCoordinates(){const form=$('#settings-form');return [Number(form.elements.latitude.value),Number(form.elements.longitude.value)];}
function setHomeLocation(point){
 const position=point.wrap(),form=$('#settings-form');
 form.elements.latitude.value=position.lat.toFixed(6);form.elements.longitude.value=position.lng.toFixed(6);
 homeMarker.setLatLng(position);markSettings();
}
function showHomeMap(){
 if(!window.L){$('#home-location-map').hidden=true;$('#home-map-status').hidden=false;return;}
 if(!homeMap){
  homeMap=L.map('home-location-map',{scrollWheelZoom:false}).setView(homeCoordinates(),13);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'}).addTo(homeMap);
  homeMarker=L.marker(homeCoordinates(),{draggable:true,title:'Home location — drag to move',alt:'Home location'}).addTo(homeMap);
  homeMap.on('click',event=>setHomeLocation(event.latlng));
  homeMarker.on('dragend',()=>setHomeLocation(homeMarker.getLatLng()));
 }
 requestAnimationFrame(()=>homeMap.invalidateSize());
}
function syncHomeMap(){if(homeMap){const point=homeCoordinates();homeMarker.setLatLng(point);homeMap.setView(point,homeMap.getZoom());}}
for(const name of ['latitude','longitude'])$('#settings-form').elements[name].addEventListener('change',()=>{const form=$('#settings-form');if(form.elements.latitude.validity.valid&&form.elements.longitude.validity.valid)syncHomeMap();});
let dirty=false;
function markSettings(changed=true){
 dirty=changed;
 $('.save-bar>span').textContent=dirty?'Unsaved changes':'No unsaved changes';
 $('#apply-limits').disabled=dirty;
 $('#connect-ha').disabled=dirty;
 if(dirty)$('#connection-result').textContent='Save changes before testing the connection.';
}
$('#settings-form').addEventListener('input',()=>markSettings());
$('#settings-form').addEventListener('click',e=>{
 if(e.target.closest('.remove,#add-bank,#add-window,#add-export-window'))markSettings();
});
$('#settings-form').addEventListener('invalid',e=>{
 const group=e.target.closest('details.panel');
 if(group)group.open=true;
},true);
$('#group-1').ontoggle=e=>{if(e.target.open)showHomeMap();};
function fillSettings(){let form=$('#settings-form');for(let [k,v] of Object.entries(config)){let el=form.elements[k];if(!el)continue;if(el.type==='checkbox')el.checked=v;else if(el.tagName==='SELECT'&&el.dataset.context)el.innerHTML=sensorOptions(v,el.dataset.context);else el.value=v;}$('#banks').innerHTML='';config.banks.forEach(bankRow);$('#windows').innerHTML='';config.charging_windows.forEach(w=>windowRow(w));$('#export-windows').innerHTML='';config.export_windows.forEach(w=>windowRow(w,'export'));updateSolarMode();formLoaded=true;form.elements.ha_token.value='';syncHomeMap();let battery=state.models?.find(m=>m.dataset_id==='battery');$('#battery-efficiencies').innerHTML=battery?`<div class="info">Calibrated efficiencies: ${fmt(battery.charge_efficiency*100)}% charge / ${fmt(battery.discharge_efficiency*100)}% discharge.</div>`:'<div class="info">No battery calibration yet.</div>';$('#connection-result').textContent=config.token_configured?'Access token saved.':'Save your address and token before testing the connection.';}
function modelOptions(){let select=$('#dataset-model');let old=select.value;select.innerHTML='<option value="load">Home consumption</option>'+solarTargets().map(b=>`<option value="solar:${esc(b.id)}">Solar · ${esc(b.name)}</option>`).join('')+'<option value="battery">Battery efficiency</option>';if([...select.options].some(o=>o.value===old))select.value=old;}
function renderSetup(){
 let report=$('#setup-report');
 if(!setup.roles?.length){report.textContent=setup.message||'Save the connection to check sensors.';return;}
 const needsAttention=r=>r.status!=='historical_only'&&(!['ok','nighttime'].includes(r.status)||!r.history.rows);
 let problems=setup.roles.filter(needsAttention);
 let names={ok:'Available',missing:'Not found in Home Assistant',unavailable:'No live reading. Check the sensor in Home Assistant',wrong_unit:'Check the unit and choose a compatible sensor',invalid_value:'Choose a sensor that reports a number',historical_only:'History only · live availability not required',nighttime:'Nighttime · not reporting is normal'};
 report.classList.toggle('warning',problems.length>0);
 report.innerHTML=`<strong>${problems.length?`${problems.length} sensor selection${problems.length===1?' needs':'s need'} attention`:'Sensor checks passed'}</strong><details><summary>Sensor status and recorded history</summary><div class="setup-list">${setup.roles.map(r=>`<div class="setup-row ${needsAttention(r)?'problem':''}"><strong>${esc(r.label)}</strong><small>${esc(r.entity||'No sensor selected')} · ${esc(names[r.status]||r.status)}${r.value!=null&&!['historical_only','nighttime'].includes(r.status)?` · ${esc(r.value)} ${esc(r.unit)}`:''}</small><small>${r.history.rows?`${r.history.rows.toLocaleString()} recent ${r.history.period==='5minute'?'5-minute':'hourly'} readings · ${esc(r.history.first.slice(0,10))} to ${esc(r.history.last.slice(0,10))}`:'No recorded readings found in the last 30 days'}</small></div>`).join('')}</div></details>`;
}
function applySuggestedDates(){
 let suggestion=forecastWindow?.dates??forecastWindow??setup.suggestions?.[$('#dataset-model').value],hint=$('#date-suggestion');
 if($('#manual-date-fields').hidden)return;
 if(!suggestion){hint.classList.remove('warning');hint.textContent='Connect to Home Assistant for suggested dates.';return;}
 if(suggestion.reason){hint.textContent=suggestion.reason;hint.classList.add('warning');return;}
 hint.classList.remove('warning');
 hint.textContent=`Suggested dates: ${shortDate(suggestion.train_start)}–${shortDate(suggestion.train_end)} for training, ${shortDate(suggestion.validation_start)}–${shortDate(suggestion.validation_end)} for testing. You can edit these dates.`;
 if(!datesEdited){for(let key of ['train_start','train_end','validation_start','validation_end'])$('#dataset-form').elements[key].value=suggestion[key];}
}
async function loadSetup(){
 try{setup=await api('/setup');renderSetup();applySuggestedDates();}
 catch(error){$('#setup-report').textContent='Sensor check unavailable: '+error.message;}
}
function setDatasetDefaults(){
 const form=$('#dataset-form'),fields=form.elements,model=form.model.value,[kind,bankId]=model.split(':');
 const battery=kind==='battery',id=selectedModelId(),today=new Date();
 const ago=days=>{const date=new Date(today);date.setDate(date.getDate()-days);return date.toISOString().slice(0,10);};
 const previous=(state.datasets||[]).find(dataset=>dataset.id===id)?.request;
 const schedule=!battery&&savedAutomaticTraining(id);
 const options=schedule||previous||{};
 const fallback=kind==='load'?(config.historical_consumption_entities?.filter(Boolean)||[]):
  kind==='solar'?[solarTargets().find(bank=>bank.id===bankId)?.entity]:[config.battery_power_entity,config.battery_soc_entity];
 selected=[...(options.entities||(fallback.length?fallback:[config.consumption_entity]))].filter(Boolean);
 fields.interpolate_hours.value=options.interpolate_hours??1;
 fields.max_power_kw.value=options.max_power_kw??(kind==='solar'?config.solar_max_power_kw:config.load_max_power_kw);
 fields.unit.value=options.unit??'';
 fields.combine.value=options.combine??'splice';
 fields.train_start.value=previous?.train_start??ago(battery?9:30);
 fields.train_end.value=previous?.train_end??ago(battery?4:15);
 fields.validation_start.value=previous?.validation_start??ago(battery?3:14);
 fields.validation_end.value=previous?.validation_end??ago(1);
 datesEdited=Boolean(previous&&!previous.automatic_window);
 fields.forecast_auto_enabled.checked=Boolean(schedule);
 fields.forecast_auto_mode.value=schedule?.mode??'rolling';
 fields.forecast_auto_cadence.value=schedule?.cadence??'monthly';
 fields.forecast_auto_history_days.value=schedule?.history_days??'';
 fields.forecast_auto_start_date.value=schedule?.start_date??'';
 historyEdited=schedule?.history_days!=null;
 startEdited=schedule?.start_date!=null;
 const combinedSolar=kind==='solar'&&config.solar_mode==='combined';
 $('#solar-calibration-help').hidden=!combinedSolar;
 $('#solar-calibration-help').textContent=combinedSolar?'Train one model against measured total AC production. Each bank’s panel count weights its direction and tilt in the sunlight inputs. Each bank’s sunlight input is retained separately, while one shared model predicts total production; individual bank output is not measured. Changing the sensor, panel counts or layout requires preparing data and training again.':'';
 $('#quality-fields').hidden=battery;
 $('#solar-fill-label').hidden=kind!=='solar';
 $('#combine-label').hidden=battery;
 fields.combine.disabled=battery;
 fields.max_power_kw.disabled=battery;
 fields.interpolate_hours.disabled=kind!=='solar';
 $('#sensor-search').value='';
 renderSensors();
 refreshTrainingWindow();
 datasets();
}
function calibrationSensor(label,value,context,key){return `<label>${esc(label)}<select data-role="${esc(key)}" required><option value="">Choose a sensor</option>${sensorOptions(value,context)}</select></label>`;}
function renderCalibrationSensors(){
 const root=$('#calibration-sensors');
 root.innerHTML=`<div class="sensor-settings-grid">${calibrationSensor('Battery power (W or kW)',config.battery_power_entity,'power','battery_power_entity')}${calibrationSensor('Battery charge (%)',config.battery_soc_entity,'soc','battery_soc_entity')}</div>`;
}
async function saveCalibrationSensors(schedule={}){
 const root=$('#calibration-sensors'),value=key=>root.querySelector(`[data-role="${key}"]`).value;
 const update={...schedule,battery_power_entity:value('battery_power_entity'),battery_soc_entity:value('battery_soc_entity')};
 if(Object.entries(update).some(([key,v])=>v!==config[key])){config=await api('/config',{method:'PUT',body:JSON.stringify(update)});if(!dirty)fillSettings();}
 return [config.battery_power_entity,config.battery_soc_entity];
}
function renderSensors(){
 let kind=$('#dataset-model').value.split(':')[0],calibration=kind==='battery';
 $('#calibration-sensors').hidden=!calibration;$('#history-sensor-builder').hidden=calibration;$('#unit-override-label').hidden=calibration;
 if(calibration){$('#dataset-form').elements.unit.value='';renderCalibrationSensors(kind);return;}
 $('#calibration-sensors').innerHTML='';
 let search=$('#sensor-search').value.toLowerCase();
 const known=new Set(energySensors.map(sensor=>sensor.id));
 const list=[...energySensors,...selected.filter(id=>!known.has(id)).map(id=>({id,name:id,unit:''}))];
 $('#sensor-list').innerHTML=list.filter(s=>selected.includes(s.id)||!search||(s.id+' '+s.name).toLowerCase().includes(search)).sort((a,b)=>Number(selected.includes(b.id))-Number(selected.includes(a.id))).map(s=>`<label><input type="checkbox" value="${esc(s.id)}" ${selected.includes(s.id)?'checked':''}>${esc(s.name)}${s.unit?' · '+esc(s.unit):''}<small>${esc(s.id)}</small></label>`).join('');
 $('#selected-sensors').textContent=`${selected.length} selected · ${kind==='load'?'newest replacement takes priority':'panel output history'}`;
}
async function refreshState(){try{state=await api('/dashboard');let f=state.forecast;$('#status').textContent=state.busy?'Updating models':f?.ready?(f.weather_cached?'Using saved weather':'Forecast ready'):(config.token_configured?'Updating forecast':'Connect Home Assistant');$('#status').classList.toggle('warn',!f?.ready||f.weather_cached);let notice=state.error?explain(state.error):(f?.ready&&f.weather_cached?'Weather updates are unavailable. This forecast uses saved weather data.':'');$('#notice').hidden=!notice;$('#notice').className='info warning';$('#notice').textContent=notice;$('#updated').textContent=f?.updated_at?'Forecast updated '+localTime(f.updated_at):'Waiting for first forecast';const expanded=$$('#dataset-results details[open]').map(d=>[d.closest('.page')?.id,d.querySelector('summary')?.textContent]);chartCounter=0;if(currentTab==='dashboard'&&!(CSS.supports('selector(:open)')&&$('#soc-export-plan')?.matches(':open')))dashboard();datasets();$$('#dataset-results details').forEach(d=>{if(expanded.some(([page,label])=>page===d.closest('.page')?.id&&label===d.querySelector('summary')?.textContent))d.open=true;});if(lastChartHover)drawChartHover(lastChartHover);}catch(e){showProblem(e);}}
function tab(name){hideChartHover();currentTab=name;$('.header-actions').hidden=name!=='dashboard';window.scrollTo(0,0);$$('.page').forEach(p=>p.hidden=p.id!==name);$$('nav button').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));$('#page-title').textContent=titles[name][0];$('#page-subtitle').textContent=titles[name][1];if(name==='settings'){if(!formLoaded)fillSettings();if(!config.token_configured)$('#group-0').open=true;if($('#group-1').open)showHomeMap();}if(name==='dashboard')dashboard();if(name==='datasets')refreshTrainingWindow();history.replaceState(null,'','#'+name);}
$('.brand').onclick=e=>{e.preventDefault();tab('dashboard');};
$$('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.tab));$('#refresh').onclick=async()=>{let b=$('#refresh');b.disabled=true;b.textContent='Refreshing…';try{await api('/refresh',{method:'POST'});await refreshState();toast('Forecast refreshed.');}catch(e){showProblem(e);}finally{b.disabled=false;b.textContent='↻ Refresh forecast';}};
document.addEventListener('input',e=>{
 if(e.target.form?.id!=='dataset-form')return;
 const name=e.target.name;
 if(name==='battery_auto_train_enabled'||name==='battery_auto_train_history_days')renderAutoTraining();
 if(name==='forecast_auto_history_days')historyEdited=Boolean(e.target.value);
 if(name==='forecast_auto_start_date')startEdited=Boolean(e.target.value);
 if(['forecast_auto_enabled','forecast_auto_mode','forecast_auto_history_days','forecast_auto_start_date','combine'].includes(name))refreshTrainingWindow();
});
$('#dataset-model').onchange=setDatasetDefaults;
$$('#manual-date-fields input').forEach(input=>input.addEventListener('input',()=>{datesEdited=true;}));
$('#sensor-search').oninput=renderSensors;
$('#sensor-list').onchange=e=>{
 const id=e.target.value;
 selected=e.target.checked?[...new Set([...selected,id])]:selected.filter(entity=>entity!==id);
 $('#selected-sensors').textContent=selected.length+' selected';
 refreshTrainingWindow();
};
$('#dataset-form').onsubmit=async e=>{
 e.preventDefault();
 const fields=e.target.elements, model=fields.model.value;
 const [kind,bank_id]=model.split(':'),id=selectedModelId(),battery=kind==='battery';
 const enabled=battery?fields.battery_auto_train_enabled.checked:fields.forecast_auto_enabled.checked;
 try{
  if(enabled||savedAutomaticTraining(id)){
   if(battery){
    const schedule={battery_auto_train_enabled:enabled};
    if(enabled){
     schedule.battery_auto_train_history_days=fields.battery_auto_train_history_days.valueAsNumber;
     schedule.battery_auto_train_validation_days=fields.battery_auto_train_validation_days.valueAsNumber;
     schedule.battery_auto_train_cadence=fields.battery_auto_train_cadence.value;
    }
    await saveCalibrationSensors(schedule);
    autoTrainingFormLoaded=false;
   }else{
    const schedules={...config.forecast_auto_training};
    if(enabled){
     if(!selected.length){showProblem(new Error('Choose at least one sensor for automatic updates.'));return;}
     const options=forecastTrainingOptions(fields,true);
     if(options.mode==='rolling'&&!options.history_days)options.history_days=forecastWindow?.suggested_history_days??null;
     if(options.mode==='growing'&&!options.start_date){
      options.start_date=forecastWindow?.first_date;
      if(!options.start_date){showProblem(new Error('Choose a start date or wait for the suggested date.'));return;}
     }
     schedules[id]={...options,max_power_kw:fields.max_power_kw.valueAsNumber||null,
                    interpolate_hours:kind==='solar'?(fields.interpolate_hours.valueAsNumber||0):1,unit:fields.unit.value};
    }else delete schedules[id];
    config=await api('/config',{method:'PUT',body:JSON.stringify({forecast_auto_training:schedules})});
    historyEdited=schedules[id]?.history_days!=null;
    startEdited=schedules[id]?.start_date!=null;
   }
   renderAutoTraining();
   toast(enabled?'Training settings saved.':'Automatic training turned off.');
   await refreshState();
   return;
  }
  const dates=Object.fromEntries(['train_start','train_end','validation_start','validation_end'].map(key=>[key,fields[key].value]));
  const entities=battery?await saveCalibrationSensors():selected;
  const dataset={...dates,kind,bank_id,entities,combine:battery?'splice':fields.combine.value,
                 max_power_kw:battery?40:fields.max_power_kw.valueAsNumber||(kind==='solar'?config.solar_max_power_kw:config.load_max_power_kw),
                 interpolate_hours:kind==='solar'?(fields.interpolate_hours.valueAsNumber||0):1,
                 unit:fields.unit.value};
  await api('/datasets',{method:'POST',body:JSON.stringify(dataset)});
  toast('Preparing data. See progress beside this form.');
  await refreshState();
 }catch(err){showProblem(err);}
};
document.addEventListener('change',e=>{if(e.target.matches('[data-inverter-maximum]')){const manual=e.target.closest('.charge-rate').querySelector('[data-custom-rate]');manual.hidden=e.target.checked;manual.querySelector('input').disabled=e.target.checked;}if(e.target.id==='soc-export-plan'){socPlan=e.target.value;dashboard();$('#soc-export-plan').focus({preventScroll:true});}});
document.addEventListener('keydown',e=>{if(e.target.closest('[data-export-plan]')&&['Enter',' '].includes(e.key)){e.preventDefault();socPlan=e.target.closest('[data-export-plan]').dataset.exportPlan;dashboard();}});
document.addEventListener('click',async e=>{
 if(e.target.closest('[data-export-plan]')){socPlan=e.target.closest('[data-export-plan]').dataset.exportPlan;dashboard();return;}
 if(e.target.classList.contains('remove')){e.target.closest('.repeat-row').remove();return;}
 const button=e.target.closest('.train,.model-promote,.model-delete');if(!button)return;
 button.disabled=true;
 try{
  const id=encodeURIComponent(button.dataset.id);
  if(button.classList.contains('train'))await api('/train/'+id,{method:'POST'});
  else if(button.classList.contains('model-promote')){await api('/models/'+id+'/promote',{method:'POST'});toast('Now using the new model. Updating the forecast.');}
  else{await api('/models/'+id+'/candidate',{method:'DELETE'});toast('New model deleted.');}
  await refreshState();
 }catch(err){showProblem(err);button.disabled=false;}
});
$('#solar-mode').onchange=updateSolarMode;
$('#add-bank').onclick=()=>bankRow({id:'bank-'+Date.now(),name:'New panel group',entity:'',panel_count:1,azimuth:0,tilt:30});$('#add-window').onclick=()=>windowRow({start:'11:00',end:'14:00',limit_kwh:50,charge_kw:null});$('#add-export-window').onclick=()=>windowRow({start:'18:00',end:'21:00'},'export');
$('#connect-ha').onclick=async()=>{try{let r=await api('/connect',{method:'POST'});[powerSensors,socSensors,energySensors]=await Promise.all([api('/entities?context=power'),api('/entities?context=soc'),api('/entities?context=energy')]);fillSettings();await loadSetup();$('#connection-result').textContent=`Connected · ${r.entities} entities available`;toast('Home Assistant connected.');}catch(e){$('#connection-result').textContent=e.message;showProblem(e);}};
$('#apply-limits').onclick=async()=>{
 const model=state.models?.find(m=>m.dataset_id==='battery');
 if(model&&!confirm(`Save these limits now? Charge ${fmt(model.observed_charge_kw,2)} kW, discharge ${fmt(model.observed_discharge_kw,2)} kW.`))return;
 try{config=await api('/battery/apply-observed-limits',{method:'POST'});fillSettings();toast('Observed charge and discharge limits applied.');}catch(e){showProblem(e);}};
$('#settings-form').onsubmit=async e=>{e.preventDefault();let form=e.target,d={...config};for(let [k] of Object.entries(config)){let el=form.elements[k];if(!el)continue;if(el.type==='checkbox')d[k]=el.checked;else if(el.type==='number')d[k]=Number(el.value);else d[k]=el.value;}d.banks=$$('.bank-row').map(row=>({...config.banks.find(bank=>bank.id===row.dataset.id),id:row.dataset.id,...Object.fromEntries([...row.querySelectorAll('[data-key]')].map(el=>[el.dataset.key,el.type==='number'?Number(el.value):el.value]))}));d.charging_windows=$$('.window-row').map(scheduleWindowData);d.export_windows=$$('.export-window-row').map(scheduleWindowData);try{config=await api('/config',{method:'PUT',body:JSON.stringify(d)});markSettings(false);fillSettings();modelOptions();setDatasetDefaults();toast('Settings saved. Updating forecast.');await refreshState();await loadSetup();}catch(err){showProblem(err);}};
(async()=>{try{config=await api('/config');await refreshState();
 try{
  [powerSensors,socSensors,energySensors]=await Promise.all([api('/entities?context=power'),api('/entities?context=soc'),api('/entities?context=energy')]);
 }catch(e){showProblem(e);}
 fillSettings();modelOptions();setDatasetDefaults();let name=location.hash.slice(1);tab(name==='calibration'?'datasets':titles[name]?name:'dashboard');setInterval(refreshState,5000);await loadSetup();}catch(e){showProblem(e);}})();

function loadValidationNote(m){const v=m.load_validation;if(!v)return '';return `${m.history_warning?`<div class="info warning">${esc(m.history_warning)}</div>`:""}<details><summary>Home use test results</summary><div class="info"><strong>Test results</strong> · ${v.origins} origins / ${v.distinct_issue_days??'unknown'} issue days / ${v.unique_target_hours??'unknown'} unique target hours · complete 24/48/72h windows: ${[24,48,72].map(h=>v.horizons?.[h]?.samples||0).join(' / ')}. ${v.issued_weather_windows||0} issued-weather windows; ${v.historical_weather_windows||0} historical-weather proxies. ${esc(v.bias_direction||'Legacy metric: positive bias means underprediction.')}.  ${esc(v.note)}</div><p>Selected iterations: ${m.iteration_count??JSON.stringify(m.iterations)} · ${m.training_rows.toLocaleString()} fitted rows / ${m.unique_target_hours?.toLocaleString()} unique target hours.</p>${m.effective_training_target_start?`<p>Effective fitting targets: ${esc(m.effective_training_target_start)} to ${esc(m.effective_training_target_end)}.</p>`:''}<div class="comparison-wrap"><table class="comparison"><thead><tr><th>Season</th><th>MAE (kW)</th><th>Bias (kW)</th></tr></thead><tbody>${Object.entries(v.seasonal||{}).map(([s,r])=>`<tr><td>${esc(s)}</td><td>${fmt(r.mae_kw??r.mean_pinball,3)}</td><td>${fmt(r.bias_kw??r.point_bias_kw,3)}</td></tr>`).join('')}</tbody></table></div><details><summary>Overall, normal-use, quiet and return-day diagnostics</summary>${diagnosticValues(v.regimes||{})}</details><p>Point energy estimate: ${esc(pointMethodLabel(m.point_method))}. Weather: ${esc(m.weather_basis||'Legacy historical fitting / issued replay')}. ${esc(m.assessment_classification||'Historical diagnostic')}.</p>${m.history_baseline?`<p>Same-clock history baseline 24h energy MAE: ${fmt(m.history_baseline.horizons?.['24']?.energy_mae_kwh,3)} kWh. Selection uses internal chronological folds. Assessment is retrospective; fresh prospective evidence is pending.</p>`:''}<details><summary>Model parameters and feature importance</summary>${diagnosticValues({point_method:m.point_method,correction:m.correction,calibration:m.calibration,baseline:m.history_baseline,weather_basis:m.weather_basis,parameters:m.parameters,selection_windows:m.selection_windows,timings_seconds:m.timings_seconds,feature_importance:m.feature_importance})}</details></details>`;}
function qualitySummary(d){let q=d.quality;return `<article class="panel"><h2>Data quality</h2><p>${q.raw_hours} observed / ${q.expected_hours} expected hours · ${q.usable_hours} ${d.kind==='solar'?'training eligible':'usable for training'}. Missing energy is unknown.</p><p>${d.kind==='solar'?`${q.excluded_by_reason?.positive_solar_in_darkness?.hours||0} positive solar hours in darkness excluded. ${q.excluded_by_reason?.frozen_solar_run?.hours||0} stuck or prolonged-zero solar hours excluded. Missing fully dark hours may be derived as zero; quiet classification annotates consumption`:`${esc(q.background_status)}. ${(q.flat_runs||[]).filter(r=>['implausible_flat_load','frozen_power_run'].includes(r.reason)).length} implausible flat runs excluded`}; ${q.valid_plateaus?.length||0} operating plateaus retained.</p>${q.valid_plateaus?.some(r=>r.reason==='frozen_solar_review')?`<details><summary>Solar plateaus requiring review</summary><p>Constant daylight alone does not establish a fault. Missing or conflicting min/max evidence is retained for review.</p>${diagnosticValues(q.valid_plateaus.filter(r=>r.reason==='frozen_solar_review'))}</details>`:''}<div class="comparison-wrap"><table class="comparison"><thead><tr><th>Reason</th><th>Hours</th><th>Measured kWh</th></tr></thead><tbody>${Object.entries(q.excluded_by_reason||{}).map(([reason,r])=>`<tr><td>${esc(reason)}</td><td>${r.hours}</td><td>${fmt(r.measured_energy_kwh,2)}</td></tr>`).join('')}</tbody></table></div>${d.kind==='load'?`<details><summary>Low-use days and reference patterns</summary>${diagnosticValues({days:q.background_days,references:q.background_references})}</details>`:''}<details><summary>Raw and cleaned samples around exclusions</summary><div class="comparison-wrap"><table class="comparison"><thead><tr><th>Time</th><th>Raw kW</th><th>Clean kW</th><th>Reason</th></tr></thead><tbody>${(q.samples||[]).map(r=>`<tr><td>${esc(r.time)}</td><td>${fmt(r.raw,3)}</td><td>${fmt(r.cleaned,3)}</td><td>${esc(r.reason)}</td></tr>`).join('')}</tbody></table></div></details><p>${esc(q.evidence_limit)}</p><details><summary>Adjust a date range</summary><p>Corrections rebuild the dataset. Exclusions happen automatically; no correction is required.</p><label>Starts<input id="correction-start" type="datetime-local"></label><label>Ends (exclusive)<input id="correction-end" type="datetime-local"></label><label>Action<select id="correction-action"><option value="exclude">Exclude interval</option><option value="restore">Restore valid measurements</option></select></label><button class="secondary" type="button" data-correct="${esc(d.id)}">Apply correction and rebuild</button></details>${sourceCoverage(q)}${d.split_manifest?`<details><summary>Training and test dates</summary>${diagnosticValues(d.split_manifest)}</details>`:''}</article>`;}
document.addEventListener('click',async e=>{const button=e.target.closest('[data-correct]');if(!button)return;const d=state.datasets.find(d=>d.id===button.dataset.correct),start=$('#correction-start').value,end=$('#correction-end').value;if(!start||!end){showProblem(new Error('Enter a start and end time.'));return;}try{await api('/datasets',{method:'POST',body:JSON.stringify({...d.request,corrections:[...(d.request.corrections||[]),{start,end,action:$('#correction-action').value}]})});toast('Rebuilding with the optional correction.');await refreshState();}catch(e){showProblem(e);}});

function sourceCoverage(q){return `<h3>Recorded history coverage</h3><div class="comparison-wrap"><table class="comparison"><thead><tr><th>Split / source</th><th>First valid</th><th>Last valid</th><th>Measured hours</th></tr></thead><tbody>${(q.source_history?.sources||[]).flatMap(s=>Object.entries(s.splits).map(([split,c])=>`<tr><td>${esc(split)} · ${esc(s.entity)}<br><small>${esc(s.source_unit)} → ${esc(s.unit)} · ${esc(s.basis)}</small></td><td>${esc(c.first_valid||'No measurements')}</td><td>${esc(c.last_valid||'No measurements')}</td><td>${c.valid_hours}</td></tr>`)).join('')}</tbody></table></div>${(q.source_history?.transitions||[]).map(t=>`<p>Hardware transition: ${esc(t.from)} → ${esc(t.to)}. Last old reading ${esc(t.last_previous)}; first replacement ${esc(t.first_replacement)}; data gap ${fmt(t.gap_hours,1)} hours. No transfer multiplier inferred.</p>`).join('')}<details><summary>Measured daylight, derived targets and weather by split</summary>${diagnosticValues(q.split_coverage||{})}</details><p>Quiet/background is a regime annotation, not evidence of absence or an invalid measurement. Overall validation includes valid quiet and return days. Frozen-run totals are suspect recorded energy, not inferred generation.</p>`;}

function pointMethodLabel(method){const m=method||{head:"middle",baseline_weight:0},head=m.head==="mean"?"Mean-based estimate":"Quantile-based estimate";return m.baseline_weight===1?"Clock profile":m.baseline_weight===0.5?"Equal blend of "+head.toLowerCase()+" and clock profile":head;}

let dashboardResizeTimer;
window.addEventListener('resize',()=>{clearTimeout(dashboardResizeTimer);dashboardResizeTimer=setTimeout(()=>{if(currentTab==='dashboard')dashboard();},150);});
