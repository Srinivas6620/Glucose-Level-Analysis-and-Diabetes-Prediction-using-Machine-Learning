# glucose_dashboard_ultra_animated_full.py
# =============================================================================
# Glucose Dashboard Ultra Animated Full
# - Single-file Streamlit app with cinematic animations and interactive modules
# - Preserves all previous logic and sections; only adds animations and features
# - Includes persistent per-button animation states and Global Controls
# - Performance-friendly Calm Mode; no external assets required
# =============================================================================

import streamlit as st  # type: ignore
import pandas as pd  # type: ignore
import numpy as np  # type: ignore
from datetime import datetime, timedelta
import plotly.graph_objs as go  # type: ignore
from sklearn.linear_model import LinearRegression  # type: ignore
from sklearn.metrics import mean_squared_error  # type: ignore
import streamlit.components.v1 as components  # type: ignore
import random
import math
import json

# Optional: Lottie animations (safe fallback)
try:
    from streamlit_lottie import st_lottie  # type: ignore
    LOTTIE_AVAILABLE = True
except:
    LOTTIE_AVAILABLE = False

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Glucose Dashboard Ultra", layout="wide", initial_sidebar_state="expanded")

# -----------------------------------------------------------------------------
# Persistent states (animations, overlays, keyboard help, preferences)
# -----------------------------------------------------------------------------
if "anim" not in st.session_state:
    st.session_state.anim = {
        "intro_confetti": False,
        "upload_rain": False,
        "upload_snow": False,
        "eda_confetti": False,
        "pp_shimmer": False,
        "train_confetti": False,
        "automl_glow": False,
        "eval_hist": False,
        "shap_lottie": False,
        "fc_conf": False,
        "rt_rain": False,
        "rt_snow": False,
        "sl_confetti": False,
        "dl_confetti": False,
        "aq_rain": False,
        "aq_confetti": False,
        # New animation flags
        "intro_fireworks": False,
        "intro_blobs": True,
        "ticker_scroll": True,
        "ecg_run": True,
        "rt_spark": False,
        "eda_glow_cursor": True,
        "kpi_rolling": True,
        "rings_spin": True,
        "help_overlay": False,
        "coach_toast": False,
        "profile_music": True,
        "timeline_pulse": True,
        "diag_ripple": False,
        "diag_fireworks": False,
        "grid_bg": True,
        "ribbon_banner": True,
        "neon_dials": True,
        "gradient_border": True,
        "floating_chips": True,
        "tab_underline": True,
        "tooltips": True,
    }

def set_anim(key, val=True):
    st.session_state.anim[key] = val

def is_anim(key):
    return st.session_state.anim.get(key, False)

# -----------------------------------------------------------------------------
# Animation CSS
# -----------------------------------------------------------------------------
ANIM_CSS = """
<style>
:root{
  --green:#10b981;
  --blue:#3b82f6;
  --amber:#f59e0b;
  --red:#ef4444;
  --violet:#8b5cf6;
  --panel:#0b1220;
  --border:#1f2a44;
  --text:#e5e7eb;
}

html, body, [data-testid="stAppViewContainer"]{
  background: radial-gradient(1200px 800px at 10% -10%, rgba(16,185,129,0.06), transparent),
              radial-gradient(900px 700px at 110% 10%, rgba(59,130,246,0.05), transparent),
              linear-gradient(180deg, #060914 0%, #090f1d 100%);
}

/* Animated background grid (toggle) */
.bg-grid{
  background-image:
    linear-gradient(to right, rgba(255,255,255,0.04) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(255,255,255,0.04) 1px, transparent 1px);
  background-size: 36px 36px;
  position: relative;
}
.bg-grid::before{
  content:"";
  position:absolute; inset:0; pointer-events:none;
  background: radial-gradient(600px 300px at 10% 10%, rgba(16,185,129,0.08), transparent),
              radial-gradient(600px 300px at 90% 10%, rgba(59,130,246,0.06), transparent);
}

/* Panels */
.panel{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02), 0 8px 20px rgba(0,0,0,0.25);
}

/* Gradient border utility */
.grad-border{
  position: relative;
  border-radius: 16px;
  padding: 1px;
  background: linear-gradient(120deg, rgba(16,185,129,0.6), rgba(59,130,246,0.6), rgba(139,92,246,0.6));
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
  -webkit-mask-composite: xor; mask-composite: exclude;
}
.grad-border > .inner{
  border-radius: 16px;
  background: var(--panel);
  padding: 14px 16px;
}

/* Pulse */
.pulse { animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse {
  0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(16,185,129, 0.35); }
  70% { transform: scale(1.03); box-shadow: 0 0 0 18px rgba(16,185,129, 0); }
  100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(16,185,129, 0); }
}

/* Bounce */
.bounce { animation: bounce 1.2s ease infinite; }
@keyframes bounce { 0%,100%{ transform: translateY(0);} 50%{ transform: translateY(-6px);} }

/* Float chips */
.float { animation: float 5s ease-in-out infinite; }
@keyframes float { 0%{ transform: translateY(0)} 50%{ transform: translateY(-8px)} 100%{ transform: translateY(0)} }

/* Shimmer */
.shimmer {
  position: relative; overflow: hidden;
  background: linear-gradient(90deg, #1f2937 8%, #111827 18%, #1f2937 33%);
  background-size: 1200px 100%; animation: shimmer 1.6s infinite linear; border-radius: 10px;
}
@keyframes shimmer { 0% { background-position: -1200px 0; } 100% { background-position: 1200px 0; } }

/* Glow-badge */
.glow-badge {
  display:inline-flex; align-items:center; gap:8px; padding:6px 12px;
  border-radius:999px; background: rgba(16,185,129,0.12);
  color: var(--green); border: 1px solid rgba(16,185,129,0.34);
  box-shadow: 0 0 10px rgba(16,185,129,0.5);
}

/* KPI Card */
.kpi-card {
  padding: 14px 16px; border-radius: 14px; background: #0b1220; border: 1px solid #1f2a44;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02), 0 8px 20px rgba(0,0,0,0.25);
}

/* Neon dials / threshold cards */
.neon {
  box-shadow: 0 0 8px rgba(0,255,183,0.6), 0 0 18px rgba(0,255,183,0.3);
  border-radius: 10px; border: 1px solid rgba(0,255,183,0.4);
}

/* Confetti, Rain, Snow */
.confetti-container { position: relative; }
.confetti {
  position: absolute; width: 8px; height: 14px; opacity: 0.9; will-change: transform, opacity;
  animation: confetti-fall linear forwards;
}
@keyframes confetti-fall {
  0% { transform: translateY(-20px) rotate(0deg); opacity: 1; }
  100% { transform: translateY(120vh) rotate(360deg); opacity: 0.6; }
}
.drop { position: absolute; width: 2px; height: 14px; background: rgba(59,130,246,0.6); animation: rain 1.2s linear infinite; }
@keyframes rain { 0% { transform: translateY(-10vh); } 100% { transform: translateY(110vh); } }
.flake { position: absolute; width: 6px; height: 6px; background: rgba(255,255,255,0.85); border-radius: 50%; animation: snow 6s linear infinite; }
@keyframes snow { 0% { transform: translateY(-10vh) } 50% { transform: translateY(50vh) translateX(10px) } 100% { transform: translateY(110vh) translateX(-5px) } }

/* Fireworks */
.firework { position:absolute; width:4px; height:4px; border-radius:50%; background:#fff; animation: fw-explode 1.2s ease-out forwards; }
@keyframes fw-explode {
  0% { transform: translate(0,0) scale(0.4); opacity:1; }
  100% { transform: translate(var(--dx), var(--dy)) scale(1); opacity:0; }
}

/* Ripple */
.ripple {
  position:absolute; border:2px solid rgba(16,185,129,0.6); border-radius:50%;
  transform: translate(-50%, -50%); animation: ripple 1.6s ease-out forwards;
}
@keyframes ripple { from { width:0; height:0; opacity:0.8; } to { width:280px; height:280px; opacity:0; } }

/* Spark trails */
.spark {
  position:absolute; width:2px; height:2px; border-radius:50%; background: rgba(255,255,255,0.85);
  animation: spark-move 1s linear forwards; box-shadow: 0 0 8px rgba(255,255,255,0.8);
}
@keyframes spark-move {
  from { transform: translate(0,0); opacity:1; }
  to { transform: translate(var(--sx), var(--sy)); opacity:0; }
}

/* Marquee ticker */
.ticker {
  white-space:nowrap; overflow:hidden; position:relative;
}
.ticker > div {
  display:inline-block; padding-left:100%; animation: ticker-scroll 18s linear infinite;
}
@keyframes ticker-scroll {
  0% { transform: translateX(0); }
  100% { transform: translateX(-100%); }
}

/* Animated tabs underline */
.tab-underline {
  position:relative; display:inline-block; padding-bottom:4px;
}
.tab-underline::after{
  content:""; position:absolute; left:0; bottom:0; height:2px; width:100%;
  background: linear-gradient(90deg, var(--green), var(--blue), var(--violet));
  animation: underline 2.5s linear infinite;
}
@keyframes underline {
  0% { transform: translateX(-20%); opacity:0.4; }
  50% { transform: translateX(10%); opacity:1; }
  100% { transform: translateX(120%); opacity:0.4; }
}

/* Tooltip */
.tooltip {
  position:relative; display:inline-block; cursor:help;
}
.tooltip .tiptext{
  visibility:hidden; width:max-content; max-width:280px; background:#1f2937; color:#e5e7eb; text-align:left;
  border-radius:8px; padding:8px 10px; position:absolute; z-index:1000; top:125%; left:50%; transform:translateX(-50%);
  border:1px solid #374151; box-shadow:0 6px 18px rgba(0,0,0,0.35);
}
.tooltip:hover .tiptext{ visibility: visible; }

/* Profile card music notes */
.note{ position:absolute; width:12px; height:12px; color:#60a5fa; opacity:0.85; animation: note-float 4s ease-in-out infinite; }
@keyframes note-float{
  0%{ transform: translateY(0) rotate(0deg); opacity:0.8;}
  50%{ transform: translateY(-12px) rotate(12deg); opacity:1;}
  100%{ transform: translateY(0) rotate(0deg); opacity:0.8;}
}

/* ECG line (canvas container) */
.ecg-wrap{ position:relative; height:120px; border-radius:12px; overflow:hidden; border:1px solid rgba(255,255,255,0.08); background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); }

/* Keyboard help overlay */
.help-overlay{
  position:fixed; inset:0; background:rgba(0,0,0,0.6); z-index:9999; display:flex; align-items:center; justify-content:center;
}
.help-card{
  background:#0b1220; border:1px solid #1f2a44; border-radius:14px; width:min(92vw, 760px); padding:18px; color:#e5e7eb;
  box-shadow: 0 8px 28px rgba(0,0,0,0.5);
}

/* Ribbon banner */
.ribbon{
  background: linear-gradient(90deg, rgba(16,185,129,0.2), rgba(59,130,246,0.2), rgba(139,92,246,0.2));
  border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 8px 12px; margin-bottom:8px;
}

/* Small utilities */
.hr{ height:1px; background:rgba(255,255,255,0.08); margin:12px 0; }
.center{ display:flex; align-items:center; justify-content:center; }
.badge{ display:inline-block; padding:4px 10px; border-radius:999px; background:#0f172a; border:1px solid #1f2a44; color:#cbd5e1; margin-right:6px; }
.small{ font-size:12px; opacity:0.9; }
</style>
"""

# -----------------------------------------------------------------------------
# Animation/Canvas JS
# -----------------------------------------------------------------------------
ANIM_JS = """
<script>
// Confetti / Rain / Snow (as before)
function spawnConfetti(rootId, count=60) {
  const root = document.getElementById(rootId);
  if (!root) return;
  root.classList.add('confetti-container');
  for (let i=0;i<count;i++){
    const piece = document.createElement('div');
    piece.className = 'confetti';
    piece.style.left = Math.random()*100 + 'vw';
    piece.style.top = '-20px';
    piece.style.background = ['#f59e0b','#10b981','#3b82f6','#ef4444','#a78bfa'][Math.floor(Math.random()*5)];
    piece.style.animationDuration = (0.8 + Math.random()*1.8) + 's';
    piece.style.transform = 'rotate('+ (Math.random()*360) +'deg)';
    setTimeout(()=>root.appendChild(piece), i*8);
    setTimeout(()=>piece.remove(), 4000);
  }
}
function spawnRain(rootId, drops=80) {
  const root = document.getElementById(rootId);
  if (!root) return;
  for (let i=0;i<drops;i++){
    const d = document.createElement('div');
    d.className = 'drop';
    d.style.left = Math.random()*100 + 'vw';
    d.style.top = (-10 - Math.random()*50) + 'vh';
    d.style.animationDelay = (Math.random()*1).toFixed(2) + 's';
    root.appendChild(d);
    setTimeout(()=>d.remove(), 2000);
  }
}
function spawnSnow(rootId, flakes=50) {
  const root = document.getElementById(rootId);
  if (!root) return;
  for (let i=0;i<flakes;i++){
    const f = document.createElement('div');
    f.className = 'flake';
    f.style.left = Math.random()*100 + 'vw';
    f.style.top = (-10 - Math.random()*50) + 'vh';
    f.style.animationDelay = (Math.random()*2).toFixed(2) + 's';
    root.appendChild(f);
    setTimeout(()=>f.remove(), 7000);
  }
}

// Particle field
function particleField(canvasId, dots=90){
  const c = document.getElementById(canvasId);
  if (!c) return;
  const ctx = c.getContext('2d');
  const DPR = window.devicePixelRatio || 1;
  function resize(){
    c.width = c.clientWidth * DPR;
    c.height = c.clientHeight * DPR;
  }
  resize();
  let parts = Array.from({length:dots}).map(()=>({
    x: Math.random()*c.width,
    y: Math.random()*c.height,
    vx: (Math.random()-0.5)*0.35,
    vy: (Math.random()-0.5)*0.35,
    r: (Math.random()*1.8+0.7)*DPR,
    a: Math.random()*0.7+0.3
  }));
  let stop=false;
  function step(){
    if (stop) return;
    ctx.clearRect(0,0,c.width,c.height);
    for (const p of parts){
      p.x += p.vx; p.y += p.vy;
      if (p.x<0||p.x>c.width) p.vx*=-1;
      if (p.y<0||p.y>c.height) p.vy*=-1;
      ctx.beginPath();
      ctx.fillStyle = 'rgba(16,185,129,'+p.a+')';
      ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
      ctx.fill();
    }
    requestAnimationFrame(step);
  }
  step();
  window.addEventListener('resize', resize);
  return ()=>{ stop=true; };
}

// Fireworks
function fireworks(rootId, bursts=6, particles=26){
  const root = document.getElementById(rootId);
  if(!root) return;
  const W = window.innerWidth, H = window.innerHeight;
  for (let b=0; b<bursts; b++){
    const cx = Math.random()*W*0.9+W*0.05;
    const cy = Math.random()*H*0.4+H*0.1;
    for (let i=0;i<particles;i++){
      const angle = (Math.PI*2*i)/particles;
      const dx = Math.cos(angle)* (80+Math.random()*60) + "px";
      const dy = Math.sin(angle)* (80+Math.random()*60) + "px";
      const fl = document.createElement('div');
      fl.className = 'firework';
      fl.style.left = cx + "px";
      fl.style.top = cy + "px";
      fl.style.setProperty('--dx', dx);
      fl.style.setProperty('--dy', dy);
      fl.style.background = ['#fff', '#10b981', '#3b82f6', '#f59e0b', '#8b5cf6'][Math.floor(Math.random()*5)];
      root.appendChild(fl);
      setTimeout(()=>fl.remove(), 1300);
    }
  }
}

// Ripple center
function ripple(rootId){
  const root = document.getElementById(rootId);
  if (!root) return;
  const r = document.createElement('div');
  r.className = 'ripple';
  r.style.left = '50%';
  r.style.top = '50%';
  root.appendChild(r);
  setTimeout(()=>r.remove(), 1700);
}

// Sparks
function sparks(rootId, count=30){
  const root = document.getElementById(rootId);
  if (!root) return;
  const rect = root.getBoundingClientRect();
  for (let i=0;i<count;i++){
    const s = document.createElement('div');
    s.className = 'spark';
    const sx = (Math.random()*160 - 80) + 'px';
    const sy = (Math.random()*160 - 80) + 'px';
    s.style.left = (rect.width/2) + 'px';
    s.style.top = (rect.height/2) + 'px';
    s.style.setProperty('--sx', sx);
    s.style.setProperty('--sy', sy);
    root.appendChild(s);
    setTimeout(()=>s.remove(), 1200);
  }
}

// ECG line draw
function ecg(canvasId, run=true){
  const c = document.getElementById(canvasId);
  if (!c) return ()=>{};
  const ctx = c.getContext('2d');
  let W, H, DPR = window.devicePixelRatio || 1;
  function resize(){
    W = c.clientWidth * DPR; H = c.clientHeight * DPR;
    c.width = W; c.height = H;
  }
  resize();
  let t = 0; let stop=false;
  function step(){
    if (stop||!run) return;
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.fillRect(0,0,W,H);
    // grid
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for(let x=0;x<W;x+=12*DPR){ ctx.moveTo(x,0); ctx.lineTo(x,H); }
    for(let y=0;y<H;y+=12*DPR){ ctx.moveTo(0,y); ctx.lineTo(W,y); }
    ctx.stroke();
    // waveform
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 2*DPR;
    ctx.beginPath();
    const base = H*0.5;
    for (let x=0; x<W; x+=2*DPR){
      const beat = Math.sin((x+t)/24) * 4*DPR
                 + Math.sin((x+t)/7) * 1*DPR;
      // spike every ~200 px
      const spike = ((x+t) % (200*DPR) < 4*DPR) ? -18*DPR : 0;
      const y = base + beat + spike;
      if (x===0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    t += 2*DPR;
    requestAnimationFrame(step);
  }
  step();
  window.addEventListener('resize', resize);
  return ()=>{ stop = true; };
}

// Keyboard shortcuts
function initShortcuts(){
  window.addEventListener('keydown', (e)=>{
    if (e.shiftKey && e.key.toLowerCase()==='k'){
      const el = document.getElementById('help_overlay');
      if (el){
        el.style.display = (el.style.display==='none' || !el.style.display) ? 'flex' : 'none';
      }
    }
  });
}
setTimeout(initShortcuts, 50);
</script>
"""

st.markdown(ANIM_CSS, unsafe_allow_html=True)
st.markdown(ANIM_JS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Small HTML helpers
# -----------------------------------------------------------------------------
def badge(text, kind="ok"):
    colors = {
        "ok": ("#10b981", "rgba(16,185,129,0.12)"),
        "warn": ("#f59e0b", "rgba(245,158,11,0.12)"),
        "err": ("#ef4444", "rgba(239,68,68,0.12)")
    }
    fg, bg = colors.get(kind, colors["ok"])
    st.markdown(f"""
    <div class="glow-badge" aria-label="{kind} status">
      <svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="5" fill="{fg}"/></svg>
      <span>{text}</span>
    </div>
    """, unsafe_allow_html=True)

def particle_container(key, height=180, dots=90):
    cid = f"particle_canvas_{key}"
    st.markdown(f"""
    <div class="panel bg-grid" id="{cid}_wrap" style="height:{height}px; margin: 8px 0; position:relative;">
      <canvas class="particle-canvas" id="{cid}" width="800" height="{height}"></canvas>
      <div id="{cid}_center" style="position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:2px;height:2px;"></div>
    </div>
    """, unsafe_allow_html=True)
    components.html(f"""
    <div id="{cid}_root"></div>
    <script>
      var stop_{cid} = particleField("{cid}", {dots});
    </script>
    """, height=0)

def fireworks_button(root_id, label="Fireworks 🎆", count=6, particles=26):
    col1, col2 = st.columns([1,3])
    with col1:
        if st.button(label, key=f"{root_id}_fw_btn"):
            set_anim(root_id+"_fireworks", True)
    if is_anim(root_id+"_fireworks"):
        components.html(f'<div id="{root_id}_fw"></div><script>fireworks("{root_id}_fw",{count},{particles})</script>', height=0)

def ripple_button(root_id, label="Ripple 🌊"):
    c1, c2 = st.columns([1,3])
    with c1:
        if st.button(label, key=f"{root_id}_ripple_btn"):
            set_anim(root_id+"_ripple", True)
    if is_anim(root_id+"_ripple"):
        components.html(f'<div id="{root_id}_rp"></div><script>ripple("{root_id}_rp")</script>', height=0)

def sparks_button(root_id, label="Sparks ✨", count=30):
    c1, c2 = st.columns([1,3])
    with c1:
        if st.button(label, key=f"{root_id}_spark_btn"):
            set_anim(root_id+"_spark", True)
    if is_anim(root_id+"_spark"):
        components.html(f'<div id="{root_id}_sp"></div><script>sparks("{root_id}_sp",{count})</script>', height=0)

# -----------------------------------------------------------------------------
# Original helper functions
# -----------------------------------------------------------------------------
@st.cache_data
def generate_demo_data(days=7, freq_minutes=15, seed=42):
    np.random.seed(seed)
    periods = int((24*60 / freq_minutes) * days)
    base_time = datetime.now() - timedelta(days=days)
    timestamps = [base_time + timedelta(minutes=freq_minutes*i) for i in range(periods)]
    base = 100 + 10 * np.sin(np.linspace(0, 3 * np.pi, periods))
    meal_effect = np.zeros(periods)
    for d in range(days):
        day_start = d * int(24*60 / freq_minutes)
        for meal_h in [8,13,20]:
            idx = day_start + int((meal_h*60)/freq_minutes)
            for k in range(8):
                if idx+k < periods:
                    meal_effect[idx+k] += np.exp(-k/2)*(30 + 10*np.random.randn())
    noise = np.random.normal(0,5,periods)
    glucose = np.clip(base+meal_effect+noise,40,350)
    df = pd.DataFrame({"timestamp":timestamps, "glucose":glucose})
    return df

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode('utf-8')

def download_link(df: pd.DataFrame, filename="glucose.csv", label="Download CSV"):
    b = df_to_csv_bytes(df)
    st.download_button(label=label, data=b, file_name=filename, mime="text/csv")

def plotly_animated_line(df, title="Glucose over time", highlight_range=(70,180)):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["glucose"], mode="lines+markers",
                             line=dict(width=2), marker=dict(size=4), name="Glucose"))
    fig.add_hrect(y0=0, y1=highlight_range[0], fillcolor="rgba(255,165,0,0.1)",
                  annotation_text="Low", annotation_position="top left")
    fig.add_hrect(y0=highlight_range[1], y1=max(df["glucose"].max()*1.1, highlight_range[1]+10),
                  fillcolor="rgba(255,0,0,0.05)", annotation_text="High", annotation_position="top left")
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="mg/dL", margin=dict(l=40,r=20,t=50,b=40))
    return fig

# -----------------------------------------------------------------------------
# Sidebar controls (original + extended)
# -----------------------------------------------------------------------------
st.sidebar.title("Glucose Dashboard")
mode = st.sidebar.selectbox("Mode", ["Demo data","Upload CSV"])
threshold_low = st.sidebar.number_input("Low threshold (mg/dL)", value=70)
threshold_high = st.sidebar.number_input("High threshold (mg/dL)", value=180)
forecast_steps = st.sidebar.slider("Forecast steps (future points)", 1, 48, 12)

with st.sidebar.expander("Visual style"):
    st.caption("Live UI effects")
    neon = st.toggle("Neon thresholds", value=True)
    show_particles = st.toggle("Particle backdrop", value=True)
    section_animations = st.toggle("Section animations", value=True)
    grid_bg = st.toggle("Animated grid background", value=True)
    rings_spin = st.toggle("Spin progress rings", value=True)
    glow_cursor = st.toggle("EDA glow cursor", value=True)
    set_anim("rings_spin", rings_spin)
    set_anim("eda_glow_cursor", glow_cursor)
    set_anim("grid_bg", grid_bg)

with st.sidebar.expander("Global Controls"):
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Play All"):
            for k in st.session_state.anim.keys():
                st.session_state.anim[k] = True
    with c2:
        if st.button("Reset All"):
            for k in st.session_state.anim.keys():
                st.session_state.anim[k] = False
    with c3:
        calm_mode = st.toggle("Calm mode", value=False, help="Reduce heavy visual effects and density")
        # In calm mode, override heavy effects
        if calm_mode:
            show_particles = False
            section_animations = False

with st.sidebar.expander("Accessibility & Help"):
    st.caption("Shift + K to toggle help overlay")
    if st.button("Open Help"):
        set_anim("help_overlay", True)

# Data source
if mode=="Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV with 'timestamp' and 'glucose' columns", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file, parse_dates=["timestamp"])
    else:
        df = generate_demo_data(days=7, freq_minutes=15)
else:
    days = st.sidebar.slider("Demo days",1,30,7)
    freq = st.sidebar.selectbox("Sampling frequency (minutes)",[5,10,15,30,60], index=2)
    df = generate_demo_data(days=days, freq_minutes=freq)

# -----------------------------------------------------------------------------
# Decorative top ribbon and ticker
# -----------------------------------------------------------------------------
if is_anim("ribbon_banner"):
    st.markdown('<div class="ribbon">Glucose Dashboard • Interactive • Forecast • Real-time • Explainability</div>', unsafe_allow_html=True)

if is_anim("ticker_scroll"):
    st.markdown("""
    <div class="panel">
      <div class="ticker small" aria-label="latest-events">
        <div>New data points generated • Thresholds: Low 70 mg/dL, High 180 mg/dL • Performance: Calm Mode ready • Personalization: D Srinivasa Rao • Press Shift+K for Help • </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Tabs / Sections - original mapping
# -----------------------------------------------------------------------------
sections = {
    "1. Introduction":"section_introduction",
    "2. Upload & Preview":"section_upload_preview",
    "3. EDA":"section_eda",
    "4. Preprocessing":"section_preprocessing",
    "5. Train (Manual)":"section_train_manual",
    "6. AutoML Compare":"section_automl_compare",
    "7. Evaluation & Insights":"section_evaluation_insights",
    "8. SHAP Explainability":"section_shap_explainability",
    "9. Time-Series Forecast":"section_time",
    "10. Real-Time Streaming":"section_real_time_streaming",
    "11. Save / Load Model":"section_save_load_model",
    "12. Downloads":"section_downloads",
    "13. Alerts & Data Quality":"section_alerts_quality"
}
tab_selection = st.sidebar.radio("Select Section", list(sections.keys()))

# -----------------------------------------------------------------------------
# Extra UI components: rings, counters, tooltips, etc.
# -----------------------------------------------------------------------------
def rolling_counter(val, key):
    # Simple animated counter using st.empty swap
    placeholder = st.empty()
    start = 0
    steps = 18
    for i in range(steps+1):
        cur = int(start + (val-start) * (i/steps))
        placeholder.markdown(f'<div class="kpi-card center" aria-label="{key}"><span style="font-size:22px;">{cur}</span></div>', unsafe_allow_html=True)

def ring_svg(percent=68, size=120, stroke=10, label=""):
    # Animated circular progress ring
    r = (size - stroke)/2
    c = 2*math.pi*r
    dash = c * percent/100.0
    spin = "animateTransform='rotate(360 60 60)'" if is_anim("rings_spin") else ""
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" aria-label="{label}">
      <circle cx="{size/2}" cy="{size/2}" r="{r}" stroke="rgba(255,255,255,0.1)" stroke-width="{stroke}" fill="none"/>
      <circle cx="{size/2}" cy="{size/2}" r="{r}" stroke="url(#grad)" stroke-width="{stroke}" fill="none"
              stroke-dasharray="{dash} {c-dash}" stroke-linecap="round">
        <animate attributeName="stroke-dashoffset" from="{c}" to="0" dur="1.8s" fill="freeze" />
      </circle>
      <defs>
        <linearGradient id="grad" x1="0" x2="1">
          <stop offset="0%" stop-color="#10b981"/>
          <stop offset="50%" stop-color="#3b82f6"/>
          <stop offset="100%" stop-color="#8b5cf6"/>
        </linearGradient>
      </defs>
      {"<g transform='rotate(0 60 60)'><animateTransform attributeName='transform' type='rotate' from='0 60 60' to='360 60 60' dur='5s' repeatCount='indefinite'/></g>" if is_anim("rings_spin") else ""}
      <text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" fill="#e5e7eb" font-size="16">{int(percent)}%</text>
    </svg>
    """

def help_overlay():
    if not is_anim("help_overlay"):
        return
    components.html("""
    <div id="help_overlay" class="help-overlay" style="display:flex;">
      <div class="help-card">
        <h3>Keyboard & UI Help</h3>
        <div class="hr"></div>
        <ul>
          <li>Shift + K: Toggle this help overlay</li>
          <li>Play All: Activate all animations</li>
          <li>Reset All: Clear animation states</li>
          <li>Calm Mode: Reduce particle density and pauses heavy effects</li>
          <li>EDA: Glow cursor and confetti when in range</li>
          <li>Real-Time: Rain/Snow events and spark trail</li>
        </ul>
        <div class="hr"></div>
        <div class="center"><button onclick="document.getElementById('help_overlay').style.display='none'">Close</button></div>
      </div>
    </div>
    """, height=420)

help_overlay()

# -----------------------------------------------------------------------------
# Section implementations (enriched)
# -----------------------------------------------------------------------------
def section_introduction():
    st.header("1. Introduction")
    if section_animations:
        badge("Live", "ok")
        if show_particles:
            particle_container("intro", 140, dots=(45 if st.session_state.get("calm_mode", False) else 90))
        # Fireworks
        if st.button("Celebrate Dashboard 🎊", key="intro_confetti_btn"):
            set_anim("intro_confetti", True)
        if is_anim("intro_confetti"):
            components.html('<div id="intro_c"></div><script>spawnConfetti("intro_c",80)</script>', height=0)
        # Additional fireworks
        fireworks_button("intro", "Fireworks 🎆", count=5 if st.session_state.get("calm_mode", False) else 8, particles=18 if st.session_state.get("calm_mode", False) else 26)
        # Ripple and Sparks
        ripple_button("intro", "Ripple 🌊")
        sparks_button("intro", "Sparks ✨", count=18 if st.session_state.get("calm_mode", False) else 36)

    st.markdown("""
1. Overview of the dashboard
2. Purpose: track glucose levels interactively
3. Includes real-time simulation and forecasting
4. Provides alerts & recommendations
5. Supports CSV upload & download
6. Demo data included for testing
""")

    # KPI row with rolling counters and rings
    c1, c2, c3, c4 = st.columns(4)
    total_points = len(df)
    freq_minutes = max(1, round((df["timestamp"].iloc[1]-df["timestamp"].iloc[0]).seconds/60)) if len(df)>1 else 15
    in_range = int(((df['glucose']>=threshold_low)&(df['glucose']<=threshold_high)).mean()*100)
    out_range = 100 - in_range
    with c1: st.markdown('<div class="kpi-card bounce">🧪 Data Points</div>', unsafe_allow_html=True); rolling_counter(total_points, "data-points")
    with c2: st.markdown('<div class="kpi-card pulse">⏱️ Frequency (min)</div>', unsafe_allow_html=True); rolling_counter(freq_minutes, "frequency")
    with c3: st.markdown('<div class="kpi-card">✅ In-Range</div>', unsafe_allow_html=True); st.markdown(ring_svg(in_range, label="in-range"), unsafe_allow_html=True)
    with c4: st.markdown('<div class="kpi-card">⚠️ Out-Range</div>', unsafe_allow_html=True); st.markdown(ring_svg(out_range, label="out-range"), unsafe_allow_html=True)

    # Personalized profile card with music notes and floating name
    st.markdown("""
    <div class="grad-border" aria-label="profile">
      <div class="inner" style="position:relative; overflow:hidden;">
        <div style="display:flex;gap:12px;align-items:center;">
          <div style="position:relative;width:72px;height:72px;border-radius:12px;overflow:hidden;border:1px solid rgba(255,255,255,0.1); background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(59,130,246,0.15));">
            <div class="note" style="left:6px;top:6px;">♫</div>
            <div class="note" style="left:52px;top:12px; animation-delay:0.4s;">♪</div>
            <div class="note" style="left:40px;top:48px; animation-delay:0.8s;">♬</div>
          </div>
          <div>
            <div style="font-size:18px;">D Srinivasa Rao</div>
            <div class="small" style="opacity:0.85;">AI & ML • Data • Web</div>
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def section_upload_preview():
    st.header("2. Upload & Preview")
    if section_animations:
        # Weather effects
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Rain 🌧️", key="upload_rain_btn"):
                set_anim("upload_rain", True)
            if is_anim("upload_rain"):
                components.html('<div id="upload_r"></div><script>spawnRain("upload_r",100)</script>', height=0)
        with c2:
            if st.button("Snow ❄️", key="upload_snow_btn"):
                set_anim("upload_snow", True)
            if is_anim("upload_snow"):
                components.html('<div id="upload_s"></div><script>spawnSnow("upload_s",80)</script>', height=0)
        with c3:
            # Subtle ripple
            ripple_button("upload", "Ripple 🌊")

    st.markdown("""
1. Upload CSV files containing timestamp & glucose
2. Preview data table with latest readings
3. Supports parsing multiple date formats
4. Handle missing or NaN values
5. Immediate feedback on upload success
6. Option to download the uploaded dataset
""")
    st.dataframe(df.head(10), use_container_width=True)
    download_link(df, filename="glucose_preview.csv", label="Download Preview CSV")
    if st.button("Play Shimmer Loader", key="upload_shimmer_btn"):
        set_anim("pp_shimmer", True)
    if is_anim("pp_shimmer"):
        st.markdown('<div class="shimmer" style="height:18px;margin:6px 0;"></div>', unsafe_allow_html=True)

def section_eda():
    st.header("3. EDA")
    if section_animations and show_particles:
        particle_container("eda", 130, dots=(40 if st.session_state.get("calm_mode", False) else 85))
    st.markdown("""
1. Explore glucose trends over time
2. Highlight high and low zones
3. Interactive Plotly line charts
4. Summary statistics: mean, median, std
5. Animated pulse for latest reading status
6. Detect patterns and anomalies visually
""")
    fig = plotly_animated_line(df, highlight_range=(threshold_low,threshold_high))
    st.plotly_chart(fig, use_container_width=True)
    latest = df['glucose'].iloc[-1]
    badge(f"Latest: {latest:.1f} mg/dL", "ok" if threshold_low <= latest <= threshold_high else "err")

    # Conditional confetti
    if st.button("Confetti if In Range", key="eda_confetti_btn"):
        if threshold_low <= latest <= threshold_high:
            set_anim("eda_confetti", True)
    if is_anim("eda_confetti"):
        components.html('<div id="eda_c"></div><script>spawnConfetti("eda_c",60)</script>', height=0)

    # Tooltip sample
    if is_anim("tooltips"):
        st.markdown("""
        <div class="tooltip">Hover for EDA tips
          <div class="tiptext">Zoom with drag; double-click to reset. Use legend to toggle traces.</div>
        </div>
        """, unsafe_allow_html=True)

def section_preprocessing():
    st.header("4. Preprocessing")
    if section_animations:
        st.markdown('<span class="badge float">Smoothing</span><span class="badge float">Missing</span><span class="badge float">Outliers</span>', unsafe_allow_html=True)
    st.markdown("""
1. Handle missing values
2. Smooth noisy readings
3. Normalize or scale glucose data if needed
4. Detect & remove outliers
5. Create time-based features (hour, day)
6. Prepare dataset for ML or forecasting
""")
    st.write(df.describe())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Apply Rolling Avg (w=3)", key="pp_roll"):
            s = df['glucose'].rolling(3, min_periods=1).mean()
            st.line_chart(pd.DataFrame({"Smoothed": s}))
    with c2:
        if st.button("Z-Score Outlier Flags", key="pp_z"):
            z = (df['glucose'] - df['glucose'].mean())/df['glucose'].std()
            st.write((np.abs(z)>2).sum(), " points flagged.")
    with c3:
        if st.button("Preview Normalization", key="pp_norm"):
            x = (df['glucose']-df['glucose'].min())/(df['glucose'].max()-df['glucose'].min())
            st.line_chart(pd.DataFrame({"Norm": x}))
    with c4:
        ripple_button("pp", "Ripple 🌊")

def section_train_manual():
    st.header("5. Train (Manual)")
    if section_animations:
        st.markdown('<span class="badge float">Linear Regression</span>', unsafe_allow_html=True)
    st.markdown("""
1. Select model type (Linear Regression for demo)
2. Choose features and target
3. Train manually on selected window
4. Show training metrics (RMSE)
5. Plot predictions vs actual
6. Allows quick experimentation
""")
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    X = np.arange(len(df_sorted)).reshape(-1,1)
    y = df_sorted['glucose'].values
    model = LinearRegression().fit(X,y)
    y_pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    st.write(f"Demo Linear Regression RMSE: {rmse:.2f} mg/dL")
    if st.button("Show Fit Chart", key="train_fit"):
        st.line_chart(pd.DataFrame({'Actual':y, 'Predicted':y_pred}))
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Training Done 🎉", key="train_confetti_btn"):
            set_anim("train_confetti", True)
        if is_anim("train_confetti"):
            components.html('<div id="train_c"></div><script>spawnConfetti("train_c",70)</script>', height=0)
    with c2:
        sparks_button("train", "Sparks ✨", count=12 if st.session_state.get("calm_mode", False) else 28)

def section_automl_compare():
    st.header("6. AutoML Compare")
    if section_animations and show_particles:
        particle_container("automl", 120, dots=(35 if st.session_state.get("calm_mode", False) else 78))
    st.markdown("""
1. Compare multiple models automatically
2. Simulate AutoML outputs
3. Show performance metrics for each model
4. Bar chart of RMSE comparison
5. Quick selection of best model
6. Supports demo for demonstration purpose
""")
    models = ['LinearReg','RandomForest','XGBoost']
    rmse_vals = [round(random.uniform(5,15),2) for _ in models]
    st.bar_chart(pd.DataFrame({'RMSE':rmse_vals}, index=models))
    if st.button("Highlight Best (Glow)", key="automl_glow_btn"):
        set_anim("automl_glow", True)
    if is_anim("automl_glow"):
        best_idx = int(np.argmin(rmse_vals))
        st.success(f"Best model: {models[best_idx]} with RMSE {rmse_vals[best_idx]}")

def section_evaluation_insights():
    st.header("7. Evaluation & Insights")
    if section_animations:
        st.markdown('<span class="badge float">Backtest</span><span class="badge float">Errors</span>', unsafe_allow_html=True)
    st.markdown("""
1. Visualize actual vs predicted glucose
2. Show error distribution
3. Highlight risk zones
4. Summarize model performance
5. Extract insights from patterns
6. Recommendations based on evaluation
""")
    st.line_chart(pd.DataFrame({'Actual':df['glucose'], 'Predicted':np.clip(df['glucose']+np.random.randn(len(df))*5,40,350)}))
    if st.button("Show Error Histogram", key="eval_hist_btn"):
        set_anim("eval_hist", True)
    if is_anim("eval_hist"):
        errs = np.clip(df['glucose'] - np.clip(df['glucose']+np.random.randn(len(df))*5,40,350), -80, 80)
        st.bar_chart(pd.DataFrame({"Errors": errs}))

def section_shap_explainability():
    st.header("8. SHAP Explainability")
    if section_animations and show_particles:
        particle_container("shap", 120, dots=(30 if st.session_state.get("calm_mode", False) else 72))
    st.markdown("""
1. Explain model predictions
2. Feature importance via SHAP values (simulated)
3. Show global and local explanation
4. Visualize contributions of recent readings
5. Support decision-making
6. Include animated charts for visual appeal
""")
    features = ['hour','day_of_week','prev_glucose']
    importance = [random.uniform(0,1) for _ in features]
    st.bar_chart(pd.DataFrame({'Importance':importance}, index=features))
    if LOTTIE_AVAILABLE:
        if st.button("Play SHAP Lottie", key="shap_lottie_btn"):
            set_anim("shap_lottie", True)
        if is_anim("shap_lottie"):
            st_lottie({"v":"5.5.7","fr":30,"ip":0,"op":60,"w":100,"h":100,"nm":"pulse","ddd":0,"assets":[],"layers":[]})

def section_time():
    st.header("9. Time-Series Forecast")
    if section_animations:
        st.markdown('<span class="badge float">Forecast</span><span class="badge float">Confidence</span>', unsafe_allow_html=True)
    st.markdown("""
1. Forecast future glucose values
2. Use linear regression demo model
3. Show forecast chart with confidence bands
4. Backtest metrics (RMSE)
5. Download forecast CSV
6. Visual alerts for predicted high/low values
""")
    df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    X = np.arange(len(df_sorted)).reshape(-1,1)
    y = df_sorted['glucose'].values
    model = LinearRegression().fit(X,y)
    future_steps = forecast_steps
    future_X = np.arange(len(df_sorted), len(df_sorted)+future_steps).reshape(-1,1)
    y_future = model.predict(future_X)
    step_minutes = 15
    if len(df_sorted) > 1:
        step_minutes = max(1, int((df_sorted['timestamp'].iloc[1] - df_sorted['timestamp'].iloc[0]).total_seconds()//60))
    forecast_df = pd.DataFrame({
        'timestamp':[df_sorted['timestamp'].iloc[-1]+timedelta(minutes=step_minutes*(i+1)) for i in range(future_steps)],
        'glucose_forecast':y_future
    })
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_sorted['timestamp'],y=y,mode='lines',name='History'))
    fig.add_trace(go.Scatter(x=forecast_df['timestamp'],y=y_future,mode='lines',name='Forecast'))
    st.plotly_chart(fig,use_container_width=True)
    download_link(forecast_df.rename(columns={'glucose_forecast':'glucose'}), filename='forecast.csv')

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Forecast Confetti", key="fc_conf_btn"):
            set_anim("fc_conf", True)
        if is_anim("fc_conf"):
            components.html('<div id="fc_c"></div><script>spawnConfetti("fc_c",70)</script>', height=0)
    with c2:
        ripple_button("forecast", "Ripple 🌊")

def section_real_time_streaming():
    st.header("10. Real-Time Streaming")
    # ECG overlay
    st.markdown('<div class="ecg-wrap"><canvas id="ecg_canvas" style="width:100%; height:120px;"></canvas></div>', unsafe_allow_html=True)
    components.html("""
    <div id="ecg_root"></div>
    <script>
      var stopEcg = ecg("ecg_canvas", true);
    </script>
    """, height=0)
    if section_animations and show_particles:
        particle_container("rt", 130, dots=(28 if st.session_state.get("calm_mode", False) else 60))
    st.markdown("""
1. Simulate incoming glucose readings
2. Update chart dynamically
3. Alerts if new readings out of range
4. Visualize trends as they arrive
5. Supports real-time testing
6. Interactive user control to add new points
""")
    sim_chart = st.empty()
    fig = plotly_animated_line(df)
    sim_chart.plotly_chart(fig, use_container_width=True)
    if st.button("Add 5 simulated readings"):
        last_time = df['timestamp'].iloc[-1]
        new_vals = [np.clip(df['glucose'].iloc[-1]+random.gauss(0,5),40,350) for _ in range(5)]
        step_minutes = 15
        if len(df) > 1:
            step_minutes = max(1, int((df['timestamp'].iloc[1] - df['timestamp'].iloc[0]).total_seconds()//60))
        new_times = [last_time+timedelta(minutes=step_minutes*(i+1)) for i in range(5)]
        new_df = pd.DataFrame({'timestamp':new_times,'glucose':new_vals})
        df_new = pd.concat([df,new_df]).reset_index(drop=True)
        sim_chart.plotly_chart(plotly_animated_line(df_new), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Rain on Spike 🌧️", key="rt_rain_btn"):
            set_anim("rt_rain", True)
        if is_anim("rt_rain"):
            components.html('<div id="rt_rain"></div><script>spawnRain("rt_rain",120)</script>', height=0)
    with c2:
        if st.button("Snow Cooldown ❄️", key="rt_snow_btn"):
            set_anim("rt_snow", True)
        if is_anim("rt_snow"):
            components.html('<div id="rt_snow"></div><script>spawnSnow("rt_snow",80)</script>', height=0)
    with c3:
        sparks_button("rt", "Spark Trail ✨", count=16 if st.session_state.get("calm_mode", False) else 34)

def section_save_load_model():
    st.header("11. Save / Load Model")
    st.markdown("""
1. Save trained model for future use
2. Load previously saved models
3. Supports linear regression demo model
4. Quick testing with saved model
5. Visual confirmation of loaded model
6. Demonstration purpose only
""")
    st.info("Model saving/loading simulated for demo.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Success Glow", key="sl_glow"):
            badge("Model slot saved", "ok")
    with c2:
        if st.button("Celebrate Save 🎉", key="sl_confetti_btn"):
            set_anim("sl_confetti", True)
        if is_anim("sl_confetti"):
            components.html('<div id="sl_c"></div><script>spawnConfetti("sl_c",60)</script>', height=0)

def section_downloads():
    st.header("12. Downloads")
    st.markdown("""
1. Download full dataset
2. Download forecast
3. Download processed dataset
4. One-click CSV export
5. Supports merged uploads
6. Ensure correct timestamp format
""")
    download_link(df, filename='full_dataset.csv')
    if st.button("Download Celebration", key="dl_conf_btn"):
        set_anim("dl_confetti", True)
    if is_anim("dl_confetti"):
        components.html('<div id="dl_c"></div><script>spawnConfetti("dl_c",60)</script>', height=0)

def section_alerts_quality():
    st.header("13. Alerts & Data Quality")
    if section_animations:
        st.markdown('<span class="badge float">Completeness</span><span class="badge float">Anomalies</span>', unsafe_allow_html=True)
    st.markdown("""
1. Highlight out-of-range readings
2. Data completeness checks
3. Flag missing timestamps
4. Visual warnings for anomalies
5. Recommendations to improve data quality
6. Summary alerts dashboard
""")
    latest_val = df['glucose'].iloc[-1]
    if latest_val<threshold_low or latest_val>threshold_high:
        st.error(f"⚠️ Latest reading {latest_val:.1f} mg/dL is out of range!")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Alert Rain 🌧️", key="aq_rain_btn"):
                set_anim("aq_rain", True)
            if is_anim("aq_rain"):
                components.html('<div id="aq_r"></div><script>spawnRain("aq_r",120)</script>', height=0)
        with c2:
            fireworks_button("aq", "Alert Fireworks 🎆", count=4 if st.session_state.get("calm_mode", False) else 7, particles=18)
    else:
        st.success(f"✅ Latest reading {latest_val:.1f} mg/dL is within range")
        if st.button("Green Confetti ✅", key="aq_confetti_btn"):
            set_anim("aq_confetti", True)
        if is_anim("aq_confetti"):
            components.html('<div id="aq_c"></div><script>spawnConfetti("aq_c",70)</script>', height=0)

# -----------------------------------------------------------------------------
# Render selected tab
# -----------------------------------------------------------------------------
section_mapping = {
    "1. Introduction": section_introduction,
    "2. Upload & Preview": section_upload_preview,
    "3. EDA": section_eda,
    "4. Preprocessing": section_preprocessing,
    "5. Train (Manual)": section_train_manual,
    "6. AutoML Compare": section_automl_compare,
    "7. Evaluation & Insights": section_evaluation_insights,
    "8. SHAP Explainability": section_shap_explainability,
    "9. Time-Series Forecast": section_time,
    "10. Real-Time Streaming": section_real_time_streaming,
    "11. Save / Load Model": section_save_load_model,
    "12. Downloads": section_downloads,
    "13. Alerts & Data Quality": section_alerts_quality
}
section_mapping[tab_selection]()
