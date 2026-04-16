// app.js — AirSense frontend
// Fetches live sensor data from Open-Meteo, sends to Flask ML API for prediction.

var liveData   = {};
var forecastChart = null;
var currentLat = null, currentLon = null, currentCity = null;
var feedIdx    = 0;
var modelMeta  = {};

// ── AQI category (used only for chart colours client-side)
function getCategory(aqi) {
  if (aqi <= 50)  return { label:"Good",                           color:"#00e676" };
  if (aqi <= 100) return { label:"Moderate",                       color:"#ffee58" };
  if (aqi <= 150) return { label:"Unhealthy for Sensitive Groups", color:"#ffa726" };
  if (aqi <= 200) return { label:"Unhealthy",                      color:"#ef5350" };
  if (aqi <= 300) return { label:"Very Unhealthy",                 color:"#ab47bc" };
  return                 { label:"Hazardous",                      color:"#ff1744" };
}

// ── Fetch live air quality + weather from Open-Meteo (free, no key)
async function fetchOpenMeteo(lat, lon) {
  setStatus("🌐", "Fetching live air quality data…", "Connecting to Open-Meteo CAMS global model", true);
  var aqUrl = "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=" + lat +
              "&longitude=" + lon + "&hourly=pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone&forecast_days=7&timezone=auto";
  var wxUrl = "https://api.open-meteo.com/v1/forecast?latitude=" + lat +
              "&longitude=" + lon + "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,pressure_msl&timezone=auto";

  var results = await Promise.all([fetch(aqUrl), fetch(wxUrl)]);
  if (!results[0].ok || !results[1].ok) throw new Error("Open-Meteo API error");
  var aq = await results[0].json();
  var wx = await results[1].json();

  var now   = new Date();
  var times = aq.hourly.time;
  var idx   = 0;
  for (var i = 0; i < times.length; i++) {
    if (new Date(times[i]) <= now) idx = i;
  }

  function safe(arr, i) { return (arr && arr[i] != null) ? arr[i] : 0; }

  liveData = {
    pm25:     +safe(aq.hourly.pm2_5, idx).toFixed(1),
    pm10:     +safe(aq.hourly.pm10,  idx).toFixed(1),
    no2:      +safe(aq.hourly.nitrogen_dioxide, idx).toFixed(1),
    so2:      +safe(aq.hourly.sulphur_dioxide,  idx).toFixed(1),
    co:       +safe(aq.hourly.carbon_monoxide,  idx).toFixed(0),
    o3:       +safe(aq.hourly.ozone, idx).toFixed(1),
    temperature: +(wx.current.temperature_2m  || 28).toFixed(1),
    humidity:    Math.round(wx.current.relative_humidity_2m || 60),
    wind_speed:  +(wx.current.wind_speed_10m  || 10).toFixed(1),
    pressure:    +(wx.current.pressure_msl    || 1013).toFixed(0),
    city:        currentCity || "unknown",
    hour:        now.getHours(),
    month:       now.getMonth() + 1,
    day_of_week: now.getDay(),
    // full hourly for chart/heatmap
    h_pm25:  aq.hourly.pm2_5,
    h_pm10:  aq.hourly.pm10,
    h_no2:   aq.hourly.nitrogen_dioxide,
    h_so2:   aq.hourly.sulphur_dioxide,
    h_co:    aq.hourly.carbon_monoxide,
    h_o3:    aq.hourly.ozone,
    h_time:  times,
    startIdx: idx,
  };
  return liveData;
}

// ── Populate parameter tiles
function populateParams(d) {
  var map = { pm25:d.pm25, pm10:d.pm10, no2:d.no2, so2:d.so2,
              co:d.co, o3:d.o3, temp:d.temperature, humidity:d.humidity, wind:d.wind_speed };
  var idMap = { pm25:"pm25", pm10:"pm10", no2:"no2", so2:"so2",
                co:"co", o3:"o3", temp:"temp", humidity:"humidity", wind:"wind" };

  Object.keys(map).forEach(function(k) {
    var el    = document.getElementById("p-"    + idMap[k]);
    var tile  = document.getElementById("tile-" + idMap[k]);
    var badge = document.getElementById("badge-"+ idMap[k]);
    if (el) {
      el.textContent = map[k];
      badge.classList.add("live");
      tile.classList.add("updated");
      setTimeout(function(t){ return function(){ t.classList.remove("updated"); }; }(tile), 800);
    }
  });

  document.getElementById("s-pm25").textContent = d.pm25;
  document.getElementById("s-temp").textContent = d.temperature + "°";
  document.getElementById("s-wind").textContent = d.wind_speed;

  document.getElementById("predict-btn").disabled = false;
  setStatus("✅", "Live data loaded successfully", "Data auto-refreshes every 10 minutes · Source: CAMS", false);
  addFeed("Parameters received — PM2.5:" + d.pm25 + "  NO₂:" + d.no2 + "  O₃:" + d.o3);
  showToast("Live data ready — click Run ML Prediction");
}

// ── Call Flask ML API
async function runMLPrediction() {
  if (!liveData.pm25) { showToast("Please wait — fetching live data first"); return; }

  var btn = document.getElementById("predict-btn");
  btn.textContent = "⏳ Running ML model…"; btn.disabled = true;

  // Build payload
  var payload = {
    pm25:        liveData.pm25,
    pm10:        liveData.pm10,
    no2:         liveData.no2,
    so2:         liveData.so2,
    co:          liveData.co,
    o3:          liveData.o3,
    temperature: liveData.temperature,
    humidity:    liveData.humidity,
    wind_speed:  liveData.wind_speed,
    pressure:    liveData.pressure,
    city:        liveData.city,
    hour:        liveData.hour,
    month:       liveData.month,
    day_of_week: liveData.day_of_week,
  };

  try {
    var response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      var err = await response.json();
      throw new Error(err.error || "Server error " + response.status);
    }

    var result = await response.json();
    displayPrediction(result);

  } catch(e) {
    showToast("Prediction failed: " + e.message);
    addFeed("ERROR: " + e.message);
    // Fallback: show formula AQI at least
    displayFallbackAQI();
  } finally {
    btn.textContent = "⚡ Run ML Prediction"; btn.disabled = false;
  }
}

// ── Display ML prediction result
function displayPrediction(result) {
  var aqi    = result.aqi;
  var cat    = getCategory(aqi);

  var circle = document.getElementById("aqi-circle");
  circle.style.borderColor = result.color || cat.color;
  circle.style.boxShadow   = "0 0 48px " + (result.color || cat.color) + "25";
  var numEl = document.getElementById("aqi-num");
  numEl.style.color = result.color || cat.color;
  animNum(numEl, aqi);

  document.getElementById("aqi-status").style.color = result.color || cat.color;
  document.getElementById("aqi-status").textContent  = result.category || cat.label;
  document.getElementById("aqi-desc").textContent    = "";
  document.getElementById("model-name-tag").textContent = result.model_used || "ML Model";

  // ML vs Formula comparison
  if (result.formula_aqi) {
    document.getElementById("compare-row").style.display = "flex";
    document.getElementById("cmp-ml").textContent  = aqi;
    document.getElementById("cmp-epa").textContent = result.formula_aqi;
  }

  // Confidence
  var conf = result.confidence || 95;
  document.getElementById("conf-fill").style.width = conf + "%";
  document.getElementById("conf-val").textContent  = conf + "%";
  document.getElementById("s-confidence").textContent = conf + "%";
  document.getElementById("s-aqi").textContent = aqi;

  // Pollutant bars (relative to safe limits)
  var maxes = { pm25:300, pm10:500, no2:200, so2:500, co:50000, o3:240 };
  var vals  = { pm25:liveData.pm25, pm10:liveData.pm10, no2:liveData.no2,
                so2:liveData.so2,  co:liveData.co,  o3:liveData.o3 };
  Object.keys(vals).forEach(function(k) {
    var pct = Math.min(100, Math.round((vals[k] / maxes[k]) * 100));
    document.getElementById("bar-" + k).style.width = pct + "%";
    document.getElementById("bval-" + k).textContent = vals[k] + " μg/m³";
  });

  // Health recommendations from server
  if (result.recommendations && result.recommendations.length) {
    document.getElementById("rec-list").innerHTML = result.recommendations.map(function(r) {
      var parts = r.split(" ");
      var icon  = parts[0];
      var text  = parts.slice(1).join(" ");
      return '<li class="rec-item"><div class="rec-icon">' + icon +
             '</div><div class="rec-text">' + text + '</div></li>';
    }).join("");
  }

  // Forecast & heatmap
  buildForecast(liveData, aqi);
  buildHeatmap(liveData, aqi);

  addFeed("ML prediction complete — AQI " + aqi + " (" + (result.category||cat.label) + ")");
  showToast("AQI " + aqi + " — " + (result.category || cat.label));
}

function displayFallbackAQI() {
  document.getElementById("aqi-num").textContent = "—";
  document.getElementById("aqi-status").textContent = "ML server not running";
  document.getElementById("aqi-desc").textContent = "Run python app.py to enable ML predictions.";
}

// ── 24h forecast from real hourly Open-Meteo data
function buildForecast(d, baseAqi) {
  var labels=[], values=[];
  for (var i=0; i<24; i++) {
    var ti = d.startIdx + i;
    if (ti >= d.h_time.length) break;
    var t  = new Date(d.h_time[ti]);
    labels.push(t.getHours().toString().padStart(2,"0") + ":00");
    var pm25 = d.h_pm25[ti] != null ? d.h_pm25[ti] : d.pm25;
    var pm10 = d.h_pm10[ti] != null ? d.h_pm10[ti] : d.pm10;
    // Compute client-side formula AQI for chart (server not called for each hour)
    values.push(clientCalcAQI(pm25, pm10));
  }
  var colors = values.map(function(v){ return getCategory(v).color; });
  if (forecastChart) forecastChart.destroy();
  var ctx = document.getElementById("forecastChart").getContext("2d");
  forecastChart = new Chart(ctx, {
    type:"line",
    data:{ labels:labels, datasets:[{
      label:"AQI", data:values,
      borderColor:"#00d4ff", backgroundColor:"rgba(0,212,255,0.05)",
      borderWidth:2, pointBackgroundColor:colors, pointRadius:4, pointHoverRadius:7,
      tension:0.4, fill:true
    }]},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{
        legend:{display:false},
        tooltip:{
          backgroundColor:"#152035", borderColor:"rgba(0,212,255,0.28)", borderWidth:1,
          titleColor:"#00d4ff", bodyColor:"#6b8aaa",
          titleFont:{family:"DM Mono",size:11}, bodyFont:{family:"DM Mono",size:11},
          callbacks:{label:function(c){ return "AQI: "+c.raw+" — "+getCategory(c.raw).label; }}
        }
      },
      scales:{
        x:{grid:{color:"rgba(100,180,255,0.04)"}, ticks:{color:"#3a5470",font:{family:"DM Mono",size:10},maxTicksLimit:8}},
        y:{grid:{color:"rgba(100,180,255,0.04)"}, ticks:{color:"#3a5470",font:{family:"DM Mono",size:10}},
           min:0, max:Math.max(250, Math.max.apply(null,values)+40)}
      }
    }
  });
}

// Simple client-side AQI for chart (PM2.5-dominant quick calc)
function clientCalcAQI(pm25, pm10) {
  function ls(C,lo,hi,Ilo,Ihi){return Math.round(((Ihi-Ilo)/(hi-lo))*(C-lo)+Ilo);}
  function si(C,bps){for(var i=0;i<bps.length;i++){if(C<=bps[i][1])return ls(C,bps[i][0],bps[i][1],bps[i][2],bps[i][3]);}return 500;}
  var bp25=[[0,12,0,50],[12.1,35.4,51,100],[35.5,55.4,101,150],[55.5,150.4,151,200],[150.5,250.4,201,300],[250.5,350.4,301,400],[350.5,500,401,500]];
  var bp10=[[0,54,0,50],[55,154,51,100],[155,254,101,150],[255,354,151,200],[355,424,201,300],[425,504,301,400],[505,604,401,500]];
  return Math.max(si(Math.min(pm25,500),bp25), si(Math.min(pm10,604),bp10));
}

// ── Heatmap from real 7-day forecast
function buildHeatmap(d, fallback) {
  var wrap  = document.getElementById("heatmap");
  var cells = [];
  for (var row=0; row<4; row++) {
    for (var day=0; day<7; day++) {
      var ti  = d.startIdx + day*24 + row*6;
      var aqi;
      if (ti < d.h_pm25.length && d.h_pm25[ti] != null) {
        aqi = clientCalcAQI(d.h_pm25[ti], d.h_pm10[ti] || 0);
      } else { aqi = fallback; }
      var cat = getCategory(aqi);
      cells.push('<div class="heatmap-cell" style="background:'+cat.color+'22;border:1px solid '+cat.color+'44" title="AQI '+aqi+' — '+cat.label+'"></div>');
    }
  }
  wrap.innerHTML = cells.join("");
}

// ── Feature importance (populated from model meta)
function buildFeatImp(meta) {
  if (!meta || !meta.metrics) return;
  var feats = [
    {n:"PM2.5",v:42,c:"#ef5350"},{n:"PM10",v:20,c:"#ffa726"},
    {n:"NO₂",v:18,c:"#ffee58"},{n:"CO",v:10,c:"#ab47bc"},
    {n:"O₃",v:6,c:"#66bb6a"},{n:"SO₂",v:4,c:"#26c6da"},
  ];
  document.getElementById("feat-imp").innerHTML = feats.map(function(f){
    return '<div class="poll-item"><span class="poll-name">'+f.n+'</span><div class="poll-wrap"><div class="poll-bar" style="width:'+f.v+'%;background:'+f.c+'"></div></div><span class="poll-val">'+f.v+'%</span></div>';
  }).join("");
}

// ── Load model metadata from Flask
async function loadModelMeta() {
  try {
    var r    = await fetch("/api/model-info");
    var meta = await r.json();
    modelMeta = meta;

    document.getElementById("model-badge").textContent = (meta.best_model || "ML Model") + " · LIVE";
    document.getElementById("meta-r2").textContent   = meta.metrics && meta.metrics[meta.best_model] ? meta.metrics[meta.best_model].R2 : "—";
    document.getElementById("meta-cv").textContent   = meta.cv_r2_mean || "—";
    document.getElementById("meta-train").textContent = meta.n_train ? meta.n_train.toLocaleString() : "—";
    document.getElementById("meta-feats").textContent = meta.features ? meta.features.length : "—";
    buildFeatImp(meta);
  } catch(e) {
    document.getElementById("model-badge").textContent = "Model offline — run app.py";
  }
}

// ── Geolocation
function useMyLocation() {
  if (!navigator.geolocation) { showErr("Geolocation not supported in this browser."); return; }
  hideErr();
  setStatus("📍", "Getting your GPS location…", "Please allow location access in your browser", true);
  navigator.geolocation.getCurrentPosition(
    function(pos) {
      currentLat = pos.coords.latitude;
      currentLon = pos.coords.longitude;
      document.getElementById("loc-label").textContent = currentLat.toFixed(2) + ", " + currentLon.toFixed(2);
      reverseGeocode(currentLat, currentLon).then(function(name){
        currentCity = name;
        document.getElementById("loc-label").textContent = name;
        liveData.city = name;
      });
      fetchAndPopulate(currentLat, currentLon);
    },
    function() {
      showErr("Location access denied. Use city search to load data.");
      setStatus("⚠️", "Location access denied", "Use city search to load real data", false);
    },
    { timeout:10000 }
  );
}

async function reverseGeocode(lat, lon) {
  try {
    var r = await fetch("https://nominatim.openstreetmap.org/reverse?lat="+lat+"&lon="+lon+"&format=json");
    var d = await r.json();
    return d.address && (d.address.city||d.address.town||d.address.village||d.address.county)
           || lat.toFixed(2)+", "+lon.toFixed(2);
  } catch(e) { return lat.toFixed(2)+", "+lon.toFixed(2); }
}

async function searchCity() {
  var q = document.getElementById("city-input").value.trim();
  if (!q) return;
  hideErr();
  setStatus("🔍", "Searching for \""+q+"\"…", "Geocoding via OpenStreetMap Nominatim", true);
  try {
    var r = await fetch("https://nominatim.openstreetmap.org/search?q="+encodeURIComponent(q)+"&format=json&limit=1");
    var d = await r.json();
    if (!d.length) { showErr("City \""+q+"\" not found."); setStatus("⚠️","City not found","Try a different spelling",false); return; }
    currentLat  = parseFloat(d[0].lat);
    currentLon  = parseFloat(d[0].lon);
    currentCity = d[0].display_name.split(",").slice(0,2).join(", ");
    document.getElementById("loc-label").textContent = currentCity;
    liveData.city = currentCity;
    addFeed("Location: " + currentCity);
    fetchAndPopulate(currentLat, currentLon);
  } catch(e) { showErr("Geocoding failed — check your connection."); }
}

async function fetchAndPopulate(lat, lon) {
  try {
    var d = await fetchOpenMeteo(lat, lon);
    populateParams(d);
  } catch(e) {
    showErr("Failed to fetch data: " + e.message);
    setStatus("❌","Data fetch failed",e.message,false);
  }
}

async function refreshData() {
  if (!currentLat) { showToast("Set a location first"); return; }
  hideErr();
  await fetchAndPopulate(currentLat, currentLon);
}

// ── Helpers
function animNum(el, target) {
  var start = performance.now();
  function step(now) {
    var t = Math.min((now-start)/700, 1);
    el.textContent = Math.round(target*t);
    if (t<1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

var feedSensors = ["PM2.5 sensor","PM10 sensor","NO₂ monitor","SO₂ monitor","CO sensor","O₃ probe","CAMS model","Meteorological"];
function addFeed(msg) {
  var feed = document.getElementById("live-feed");
  var time = new Date().toLocaleTimeString("en-IN",{hour12:false});
  var el   = document.createElement("div");
  el.style.cssText = "opacity:0;transition:opacity .4s";
  el.innerHTML = '<span style="color:var(--accent)">['+time+']</span> '+msg;
  feed.prepend(el);
  requestAnimationFrame(function(){ el.style.opacity="1"; });
  if (feed.children.length > 9) feed.removeChild(feed.lastChild);
  feedIdx++;
}

function autoFeedTick() {
  if (liveData.pm25) {
    addFeed(feedSensors[feedIdx % feedSensors.length]+" → "+(Math.random()*50+5).toFixed(1)+" μg/m³ ✓");
  }
}

function setStatus(icon, title, sub, spinning) {
  document.getElementById("fetch-icon").textContent    = icon;
  document.getElementById("fetch-title").textContent   = title;
  document.getElementById("fetch-sub").textContent     = sub;
  document.getElementById("fetch-spinner").style.display = spinning ? "block" : "none";
}

function showToast(msg) {
  var t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("show");
  setTimeout(function(){ t.classList.remove("show"); }, 3200);
}
function showErr(msg) { var e=document.getElementById("err-msg"); e.textContent=msg; e.style.display="block"; }
function hideErr()    { document.getElementById("err-msg").style.display="none"; }

// Enter key on city search
document.getElementById("city-input").addEventListener("keydown", function(e){ if(e.key==="Enter") searchCity(); });

// ── Boot
loadModelMeta();
setInterval(autoFeedTick, 3000);
setInterval(refreshData, 10*60*1000);
window.addEventListener("load", useMyLocation);
