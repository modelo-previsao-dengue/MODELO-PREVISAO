"""
DengueCast — Previsão de notificações de dengue (modelo realista do TCC 2)
"""
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import modelo_realista as mr  # noqa: E402

DATA = ROOT / "data" / "model_ready_v4"
CACHE_DIR = Path(__file__).resolve().parent / "data"
REG_DIR = ROOT / "models" / "regression_v4"
MAP_PATH = ROOT / "data" / "model_ready_v3" / "municipio_mesorregiao.csv"
GEO_PATH = ROOT / "data" / "geojson" / "mesorregioes.geojson"

RISK = dict(mr.RISCO)
RISK_CLR = {"Baixo": "#22c55e", "Moderado": "#eab308", "Alto": "#f97316", "Muito alto": "#ef4444"}
RISK_ORDER = ["Baixo", "Moderado", "Alto", "Muito alto"]
TESTE = "Previsões 2024–2026"
TODOS = "Todos (inclui ajuste no treino)"
UF = {
    11:"RO",12:"AC",13:"AM",14:"RR",15:"PA",16:"AP",17:"TO",
    21:"MA",22:"PI",23:"CE",24:"RN",25:"PB",26:"PE",27:"AL",
    28:"SE",29:"BA",31:"MG",32:"ES",33:"RJ",35:"SP",
    41:"PR",42:"SC",43:"RS",50:"MS",51:"MT",52:"GO",53:"DF",
}

st.set_page_config(page_title="DengueCast", page_icon="🦟", layout="wide",
                    initial_sidebar_state="expanded")

# ╔══════════════════════════════════════════════════════════╗
# ║                   DESIGN SYSTEM                         ║
# ╚══════════════════════════════════════════════════════════╝

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;0,9..40,800;1,9..40,400&display=swap');

:root {
  --font: 'DM Sans', -apple-system, sans-serif;
  --bg: #f5f6f8;
  --card: #ffffff;
  --border: #e4e7ec;
  --border-light: #f2f4f7;
  --text: #101828;
  --muted: #98a2b3;
  --sub: #667085;
  --ink: #344054;
  --primary: #5046e5;
  --primary-hover: #4338ca;
  --primary-soft: #eef2ff;
  --primary-muted: #818cf8;
  --surface: #f9fafb;
  --success: #22c55e;
  --success-soft: #f0fdf4;
  --warning: #eab308;
  --warning-soft: #fefce8;
  --danger: #ef4444;
  --danger-soft: #fef2f2;
  --orange: #f97316;
  --orange-soft: #fff7ed;
  --sp-1: .25rem;
  --sp-2: .5rem;
  --sp-3: .75rem;
  --sp-4: 1rem;
  --sp-5: 1.25rem;
  --sp-6: 1.5rem;
  --sp-8: 2rem;
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 14px;
  --radius-xl: 18px;
  --shadow-sm: 0 1px 2px rgba(16,24,40,.05);
  --shadow-md: 0 4px 16px rgba(16,24,40,.06);
  --shadow-lg: 0 8px 32px rgba(16,24,40,.08);
  --shadow-xl: 0 12px 48px rgba(16,24,40,.10);
  --transition: all .2s ease;
}

/* ─ Base ─ */
html, body, [class*="css"], .stApp {
  font-family: var(--font) !important;
  background: var(--bg) !important;
  color: var(--text) !important;
  font-size: 15px !important;
}
#MainMenu, footer { visibility: hidden !important; height: 0 !important }
header[data-testid="stHeader"] {
  background: transparent !important; border: none !important;
  box-shadow: none !important;
}
[data-testid="stHeader"] [data-testid="stStatusWidget"],
[data-testid="stHeader"] .stDeployButton,
.stDeployButton, [data-testid="stAppDeployButton"],
button[kind="header"], .stAppDeployButton {
  display: none !important; visibility: hidden !important;
  width: 0 !important; height: 0 !important; overflow: hidden !important;
}
.block-container {
  padding: 1rem 2.5rem 3rem !important;
  max-width: 1440px;
}

/* ─ Typography ─ */
.stMarkdown p {
  font-size: .92rem !important; line-height: 1.65 !important;
}
.dc-h1 {
  font-size: 1.3rem; font-weight: 800; color: var(--text);
  letter-spacing: -.03em; line-height: 1.2; margin: 0;
}
.dc-h1 span { color: var(--primary); }
.dc-tagline {
  font-size: .72rem; color: var(--muted); font-weight: 500;
  letter-spacing: -.01em;
}
.dc-intro {
  font-size: .92rem; color: var(--sub); line-height: 1.7;
  max-width: 680px; margin-bottom: var(--sp-4);
}
.dc-intro b { color: var(--ink); }
.dc-subtle {
  font-size: .82rem; color: var(--muted); line-height: 1.55;
  margin-bottom: var(--sp-2); max-width: 680px;
}

/* ─ Section Header ─ */
.sec-header {
  font-size: .78rem; font-weight: 800; text-transform: uppercase;
  letter-spacing: .06em; color: var(--sub); margin: var(--sp-6) 0 var(--sp-2);
  display: flex; align-items: center; gap: var(--sp-2);
}
.sec-header::before {
  content: ''; width: 18px; height: 3px;
  background: var(--primary); border-radius: 2px; flex-shrink: 0;
}

/* ─ Cards ─ */
.dc-card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius-lg); padding: var(--sp-5) var(--sp-6);
  box-shadow: var(--shadow-sm); margin-bottom: var(--sp-3);
  transition: var(--transition);
}
.dc-card:hover {
  box-shadow: var(--shadow-md);
}
.dc-card-title {
  font-size: .72rem; font-weight: 800; text-transform: uppercase;
  letter-spacing: .06em; color: var(--muted); margin-bottom: var(--sp-3);
  display: flex; align-items: center; gap: .4rem;
}
.dc-card-title::before {
  content: ''; width: 12px; height: 2px;
  background: var(--primary); border-radius: 1px;
}

/* ─ Chart / DataFrame card wrappers (CSS-only) ─ */
[data-testid="stPlotlyChart"] {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius-lg); padding: .6rem .8rem .2rem;
  box-shadow: var(--shadow-sm); margin-bottom: var(--sp-3);
  transition: var(--transition);
}
[data-testid="stPlotlyChart"]:hover {
  box-shadow: var(--shadow-md);
}
[data-testid="stDataFrame"] {
  background: var(--card); padding: var(--sp-2);
  margin-bottom: var(--sp-3);
}
/* remove card from map (already transparent bg) */
[data-testid="stPlotlyChart"]:has(.choroplethmapbox) {
  border: none; box-shadow: none; padding: 0;
  background: transparent;
}
[data-testid="stPlotlyChart"]:has(.choroplethmapbox):hover {
  box-shadow: none;
}

/* ─ KPI Cards ─ */
.kpi-card {
  border-radius: var(--radius-lg); padding: 1.15rem 1.3rem;
  position: relative; overflow: hidden;
  transition: var(--transition); cursor: default;
}
.kpi-card:hover {
  transform: scale(1.01); box-shadow: var(--shadow-md);
}
.kpi-accent { position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: var(--radius-lg) var(--radius-lg) 0 0; }
.kpi-value { font-size: 2.2rem; font-weight: 800; letter-spacing: -.04em; line-height: 1; }
.kpi-label { font-size: .62rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: var(--sub); margin-top: .35rem; }

/* ─ Header ─ */
.dc-header {
  display: flex; align-items: center; gap: var(--sp-4);
  padding-bottom: var(--sp-4); margin-bottom: var(--sp-2);
  border-bottom: 1px solid var(--border-light);
}
.dc-header-brand {
  display: flex; align-items: center; gap: var(--sp-3);
}
.dc-header-badge {
  font-size: .65rem; font-weight: 600; color: var(--primary);
  background: var(--primary-soft); padding: .2rem .6rem;
  border-radius: var(--radius-sm); border: 1px solid #c7d2fe;
  white-space: nowrap;
}

/* ─ Sidebar ─ */
section[data-testid="stSidebar"] {
  background: #fafaf9 !important;
  border-right: none !important;
}
section[data-testid="stSidebar"] hr {
  border: none !important; height: 1px !important;
  background: #e7e5e4 !important; margin: var(--sp-3) 0 !important;
}
.sb-section-label {
  font-size: .6rem; font-weight: 800; text-transform: uppercase;
  letter-spacing: .08em; color: #a8a29e; margin-bottom: var(--sp-2);
  display: flex; align-items: center; gap: .35rem;
}
section[data-testid="stSidebar"] .stSelectbox label {
  font-size: .7rem !important; font-weight: 600 !important;
  text-transform: uppercase !important; letter-spacing: .06em !important;
  color: #78716c !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
  font-size: .85rem !important;
  border: 1.5px solid #e7e5e4 !important; background: #fff !important;
  border-radius: 10px !important; color: #1c1917 !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div:hover {
  border-color: #a8a29e !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 0 0 0 3px rgba(80,70,229,.1) !important;
}
section[data-testid="stSidebar"] .stCaption p {
  font-size: .72rem !important; color: #a8a29e !important;
  font-style: italic !important;
}
.sb-stat {
  background: rgba(255,255,255,.85); backdrop-filter: blur(8px);
  border: 1px solid rgba(231,229,228,.7); border-radius: 10px;
  padding: .5rem .55rem; text-align: center;
  position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(28,25,23,.04);
  transition: var(--transition);
}
.sb-stat:hover { box-shadow: 0 2px 8px rgba(28,25,23,.08); }
.sb-stat-bar { position: absolute; top: 0; left: 0; right: 0; height: 2px; }
.sb-stat-value { font-size: 1rem; font-weight: 800; color: #1c1917; letter-spacing: -.02em; }
.sb-stat-label { font-size: .58rem; font-weight: 600; color: #a8a29e; margin-top: .05rem; text-transform: uppercase; letter-spacing: .04em; }
.sb-footer {
  font-size: .62rem; color: #d6d3d1; font-weight: 500;
  text-align: center; padding: var(--sp-4) 0 var(--sp-2);
  border-top: 1px solid #e7e5e4; margin-top: var(--sp-4);
  letter-spacing: .02em;
}

/* ─ Region cards ─ */
.region-header {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius-lg); padding: 1.1rem 1.4rem;
  margin-bottom: var(--sp-4); display: flex;
  align-items: center; gap: .8rem; flex-wrap: wrap;
  box-shadow: var(--shadow-sm);
}
.region-name { font-size: 1.08rem; font-weight: 800; color: var(--text); letter-spacing: -.02em; }
.region-period { font-size: .72rem; color: var(--muted); font-weight: 500; }
.risk-badge {
  padding: .2rem .6rem; border-radius: 6px; font-size: .65rem;
  font-weight: 700; display: inline-flex; align-items: center;
}
.region-metric-card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius-md); padding: var(--sp-4) var(--sp-5);
  text-align: center; box-shadow: var(--shadow-sm);
  transition: var(--transition);
}
.region-metric-card:hover { box-shadow: var(--shadow-md); transform: translateY(-1px); }
.region-metric-value { font-size: 1.4rem; font-weight: 800; color: var(--text); letter-spacing: -.03em; }
.region-metric-label { font-size: .62rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin-top: .2rem; }
.region-metric-accent { font-size: 1.4rem; font-weight: 800; color: var(--primary); letter-spacing: -.03em; }

/* ─ Explore card ─ */
.explore-card {
  background: linear-gradient(135deg, var(--primary-soft), #f5f3ff);
  border: 1px solid #c7d2fe; border-radius: var(--radius-lg);
  padding: var(--sp-6) 1.8rem; margin: var(--sp-4) 0;
}
.explore-title { font-size: 1rem; font-weight: 700; color: #1e1b4b; margin-bottom: .3rem; }
.explore-desc { font-size: .88rem; color: var(--sub); margin-bottom: 0; }

/* ─ Risk mini-card ─ */
.risk-mini {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius-md); padding: .8rem 1rem;
  margin-bottom: var(--sp-2); box-shadow: var(--shadow-sm);
  transition: var(--transition);
}
.risk-mini:hover { box-shadow: var(--shadow-md); transform: translateY(-1px); }
.risk-mini-name { font-size: .85rem; font-weight: 700; color: var(--text); margin-bottom: .3rem; }
.risk-mini-meta { font-size: .78rem; color: var(--muted); }

/* ─ Sobre (About) ─ */
.about-hero {
  background: linear-gradient(135deg, #1e1b4b 0%, #312e81 40%, #4338ca 100%);
  border-radius: var(--radius-xl); padding: 2.2rem 2.5rem;
  margin-bottom: var(--sp-6); position: relative; overflow: hidden;
}
.about-hero::after {
  content: ''; position: absolute; top: -40%; right: -10%;
  width: 300px; height: 300px;
  background: radial-gradient(circle, rgba(255,255,255,.06) 0%, transparent 70%);
  border-radius: 50%;
}
.about-hero-title { font-size: 1.6rem; font-weight: 800; color: #fff; letter-spacing: -.04em; margin-bottom: .5rem; line-height: 1.2; }
.about-hero-desc { font-size: .86rem; color: rgba(255,255,255,.75); max-width: 560px; line-height: 1.7; }
.about-hero-desc b { color: #c7d2fe; }
.about-stats { display: flex; gap: .7rem; margin-top: 1.3rem; flex-wrap: wrap; }
.about-stat {
  background: rgba(255,255,255,.1); backdrop-filter: blur(8px);
  border: 1px solid rgba(255,255,255,.12); border-radius: var(--radius-md);
  padding: .7rem 1rem; text-align: center; flex: 1; min-width: 80px;
}
.about-stat-n { font-size: 1.2rem; font-weight: 800; color: #fff; letter-spacing: -.02em; }
.about-stat-l { font-size: .52rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: rgba(255,255,255,.5); margin-top: .1rem; }

.about-grid { display: grid; grid-template-columns: 1fr 1fr; gap: var(--sp-4); margin-bottom: var(--sp-4); }
.about-grid .dc-card.full { grid-column: 1 / -1; }

.pipe { display: flex; align-items: center; gap: .3rem; flex-wrap: wrap; margin: .6rem 0; }
.pipe-step { padding: .35rem .7rem; border-radius: var(--radius-sm); font-size: .7rem; font-weight: 700; color: var(--sub); background: var(--border-light); }
.pipe-step.ml { background: var(--primary-soft); color: var(--primary-hover); }
.pipe-arrow { color: #d0d5dd; font-size: .75rem; }
.about-hl {
  background: linear-gradient(135deg, var(--primary-soft), #e8defb);
  border-radius: var(--radius-md); padding: .9rem 1.2rem;
  margin: .7rem 0; border-left: 1px solid var(--primary);
}
.about-hl p { color: #3730a3; font-weight: 600; font-size: .82rem; margin: 0; }
.about-tbl { width: 100%; border-collapse: collapse; font-size: .78rem; }
.about-tbl th {
  text-align: left; font-size: .58rem; font-weight: 800;
  text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
  padding: .45rem .6rem; border-bottom: 2px solid var(--border);
}
.about-tbl td { padding: .45rem .6rem; border-bottom: 1px solid var(--border-light); color: var(--sub); }
.about-tbl tr:hover td { background: var(--surface); }
.about-tbl .bld { font-weight: 700; color: var(--text); }
.about-badge { display: inline-flex; padding: .15rem .45rem; border-radius: 5px; font-size: .62rem; font-weight: 700; margin: 0 .1rem; }
.about-badge.muitoalto { background: var(--danger-soft); color: #dc2626; border: 1px solid #fecaca; }
.about-badge.alto { background: var(--orange-soft); color: #ea580c; border: 1px solid #fed7aa; }
.about-badge.moderado { background: var(--warning-soft); color: #a16207; border: 1px solid #fef08a; }
.about-badge.baixo { background: var(--success-soft); color: #16a34a; border: 1px solid #bbf7d0; }
.about-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; margin: .6rem 0; }
.about-mc {
  text-align: center; padding: .6rem; background: var(--surface);
  border-radius: 10px; border: 1px solid var(--border-light);
}
.about-mc-v { font-size: 1rem; font-weight: 800; color: var(--primary); }
.about-mc-k { font-size: .52rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-top: .1rem; }
.about-vl { list-style: none; padding: 0; margin: .5rem 0; }
.about-vl li {
  padding: .45rem 0; border-bottom: 1px solid var(--border-light);
  font-size: .82rem; color: var(--sub); display: flex;
  align-items: flex-start; gap: .5rem;
}
.about-vl li::before { content: '✓'; color: var(--primary); font-weight: 800; font-size: .7rem; margin-top: .1rem; }
.about-chip {
  background: var(--border-light); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: .4rem .8rem;
  font-size: .72rem; font-weight: 700; color: var(--ink);
  display: inline-flex;
}
.maplibregl-ctrl-bottom-left, .maplibregl-ctrl-bottom-right { display: none !important; }
.about-warn {
  background: #fffbeb; border: 1px solid #fde68a;
  border-radius: var(--radius-md); padding: .8rem 1.1rem;
}
.about-warn ul { padding-left: 1rem; margin: 0; }
.about-warn li { color: #344054; font-size: .8rem; margin-bottom: .25rem; }
.about-credits {
  background: linear-gradient(135deg, #fafafe, var(--primary-soft));
  border: 1px solid #c7d2fe; border-radius: var(--radius-lg);
  padding: 1.4rem 1.5rem;
}
.about-author-name { font-size: .95rem; font-weight: 800; color: #1e1b4b; margin-bottom: .15rem; }
.about-author-role { font-size: .78rem; color: var(--primary-hover); font-weight: 600; }

/* ─ Divider ─ */
.dc-divider {
  border: none; height: 1px; background: var(--border-light);
  margin: var(--sp-4) 0;
}

/* ─ Expander ─ */
.stExpander {
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-lg) !important;
  box-shadow: var(--shadow-sm) !important;
  background: var(--card) !important;
  margin-bottom: var(--sp-3) !important;
}
.stExpander:hover { box-shadow: var(--shadow-md) !important; }
.stExpander [data-testid="stExpanderToggleIcon"] { color: var(--primary) !important; }
details[data-testid="stExpander"] summary {
  font-weight: 700 !important; font-size: .82rem !important;
  color: var(--ink) !important; letter-spacing: -.01em !important;
}
details[data-testid="stExpander"] summary:hover { color: var(--primary) !important; }
details[data-testid="stExpander"] summary span[data-testid="stMarkdownContainer"] p {
  font-weight: 700 !important; font-size: .82rem !important;
}

/* ─ Metrics ─ */
[data-testid="stMetricValue"] {
  font-size: 1.15rem !important; font-weight: 700 !important; color: var(--text) !important;
}
[data-testid="stMetricLabel"] {
  font-size: .72rem !important; font-weight: 700 !important;
  text-transform: uppercase !important; letter-spacing: .04em !important;
  color: var(--muted) !important;
}

/* ─ Tabs ─ */
.stTabs [data-baseweb="tab-list"],
.stTabs [role="tablist"] {
  gap: .4rem !important; background: var(--surface) !important;
  border-bottom: none !important; padding: .4rem !important;
  border-radius: var(--radius-md) !important;
}
.stTabs [data-baseweb="tab-list"]::before,
.stTabs [data-baseweb="tab-list"]::after,
.stTabs [role="tablist"]::before,
.stTabs [role="tablist"]::after { display: none !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-testid="stTabHighlight"] { display: none !important; height: 0 !important; }
.stTabs [data-baseweb="tab-border"],
.stTabs [data-testid="stTabBorder"] { display: none !important; height: 0 !important; }
.stTabs { border-bottom: none !important; }
.stTabs > div { border-bottom: none !important; box-shadow: none !important; }
.stTabs [role="tablist"]::after { display: none !important; }
.stTabs hr, .stTabs > div > hr { display: none !important; }
.stTabs [data-baseweb="tab"],
.stTabs [role="tab"],
.stTabs button[role="tab"] {
  border-radius: 9px !important; font-weight: 600 !important; font-size: .88rem !important;
  padding: .55rem 1.3rem !important; color: var(--sub) !important;
  border: none !important; background: transparent !important;
  letter-spacing: -.01em !important; transition: var(--transition) !important;
}
.stTabs [data-baseweb="tab"]:hover,
.stTabs [role="tab"]:hover,
.stTabs button[role="tab"]:hover {
  color: var(--ink) !important; background: rgba(80,70,229,.06) !important;
}
.stTabs [aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] {
  color: #fff !important; background: var(--primary) !important;
  font-weight: 700 !important; box-shadow: 0 2px 8px rgba(80,70,229,.25) !important;
  border-radius: 9px !important;
}

/* ─ Components ─ */
.stSelectbox > div > div {
  border-radius: 10px !important; border-color: var(--border) !important;
  font-size: .82rem !important;
}
[data-testid="stDataFrame"] {
  border-radius: var(--radius-lg) !important; overflow: hidden;
  box-shadow: var(--shadow-sm) !important; border: 1px solid var(--border) !important;
}

/* ─ Plotly ─ */
.js-plotly-plot .plotly .modebar { display: none !important }

/* ─ Download button ─ */
.stDownloadButton > button {
  background: var(--primary) !important; color: #fff !important;
  border: none !important; border-radius: 10px !important;
  font-weight: 700 !important; font-size: .76rem !important;
  padding: .55rem 1.3rem !important; letter-spacing: -.01em !important;
  box-shadow: 0 2px 8px rgba(80,70,229,.25) !important;
  transition: all .15s !important;
}
.stDownloadButton > button:hover {
  background: var(--primary-hover) !important;
  box-shadow: 0 4px 16px rgba(80,70,229,.35) !important;
  transform: translateY(-1px) !important;
}

/* ─ Slider ─ */
.stSlider [data-baseweb="slider"] div[role="slider"] {
  background: var(--primary) !important;
}

/* ─ Risk filter pills ─ */
div[data-testid="stRadio"] > div { gap: 0 !important }
div[data-testid="stRadio"] [role="radiogroup"] {
  gap: .3rem !important; background: var(--border-light); padding: .25rem .3rem;
  border-radius: 10px; display: inline-flex !important;
}
div[data-testid="stRadio"] label {
  font-size: .72rem !important; font-weight: 600 !important;
  padding: .35rem .85rem !important; border-radius: var(--radius-sm) !important;
  color: var(--sub) !important; cursor: pointer !important;
  transition: all .15s !important; white-space: nowrap !important;
}
div[data-testid="stRadio"] label[data-checked="true"],
div[data-testid="stRadio"] label:has(input:checked) {
  background: #fff !important; color: var(--text) !important;
  box-shadow: 0 1px 4px rgba(16,24,40,.08) !important; font-weight: 700 !important;
}
div[data-testid="stRadio"] label input,
div[data-testid="stRadio"] label [data-testid="stMarkdownContainer"] input,
div[data-testid="stRadio"] [role="radiogroup"] input[type="radio"],
div[data-testid="stRadio"] label > div:first-child {
  display: none !important; width: 0 !important; height: 0 !important;
  opacity: 0 !important; position: absolute !important;
}
div[data-testid="stRadio"] label p { margin: 0 !important }
div[data-testid="stRadio"] > label:first-child { display: none !important }

/* ─ Animations ─ */
@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(12px) }
  to { opacity: 1; transform: translateY(0) }
}
.kpi-card,
[data-testid="stMetric"],
[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"],
.dc-card {
  animation: fadeInUp .4s ease both;
}
.stColumns:first-of-type [data-testid="column"]:nth-child(1) .kpi-card { animation-delay: 0s }
.stColumns:first-of-type [data-testid="column"]:nth-child(2) .kpi-card { animation-delay: .06s }
.stColumns:first-of-type [data-testid="column"]:nth-child(3) .kpi-card { animation-delay: .12s }
.stColumns:first-of-type [data-testid="column"]:nth-child(4) .kpi-card { animation-delay: .18s }
[data-testid="stPlotlyChart"] { animation-delay: .25s }
.dc-card { animation-delay: .15s }

/* ─ Browser surfaces ─ */
::selection { background: rgba(80,70,229,.15); color: var(--text); }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
html { scrollbar-color: var(--border) transparent; scrollbar-width: thin; }

/* ─ Responsive ─ */
@media (max-width: 768px) {
  .block-container { padding: 1rem 1rem 2rem !important; }
  .about-grid { grid-template-columns: 1fr !important; }
  .about-hero { padding: 1.5rem 1.2rem; }
  .about-stats { gap: .4rem; }
  .about-stat { min-width: 60px; padding: .5rem .6rem; }
  .about-stat-n { font-size: 1rem; }
  .dc-header { flex-direction: column; align-items: flex-start; gap: .5rem; }
  .kpi-value { font-size: 1.6rem; }
  .region-header { flex-direction: column; align-items: flex-start; }
  .explore-card { padding: var(--sp-4) 1.2rem; }
  .pipe { gap: .2rem; }
  .pipe-step { font-size: .6rem; padding: .25rem .5rem; }
}
</style>""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════╗
# ║                    COMPONENTS                           ║
# ╚══════════════════════════════════════════════════════════╝

PLOTLY_FONT = "DM Sans, -apple-system, sans-serif"


def fmt_int(x):
    """Número inteiro no formato brasileiro (16.029)."""
    return f"{float(x):,.0f}".replace(",", ".")


def fmt_dec(x, casas=3):
    """Decimal no formato brasileiro (0,906)."""
    return f"{float(x):.{casas}f}".replace(".", ",")

_RISK_BG = {"Muito alto": "var(--danger-soft)", "Alto": "var(--orange-soft)",
            "Moderado": "var(--warning-soft)", "Baixo": "var(--success-soft)"}
_RISK_FG = {"Muito alto": "#dc2626", "Alto": "#ea580c", "Moderado": "#a16207", "Baixo": "#16a34a"}
_RISK_BORDER = {"Muito alto": "#fecaca", "Alto": "#fed7aa", "Moderado": "#fef08a", "Baixo": "#bbf7d0"}


def plo(h=380, **kw):
    d = dict(
        separators=",.",
        height=h, template="plotly_white",
        font=dict(family=PLOTLY_FONT, size=13, color="#667085"),
        margin=dict(l=48, r=16, t=32, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12, family=PLOTLY_FONT)),
    )
    d.update(kw)
    return d


def sec(title):
    st.markdown(f'<p class="sec-header">{title}</p>', unsafe_allow_html=True)


def kpi_row(items):
    accent_map = {"#ef4444": "var(--danger-soft)", "#f97316": "var(--orange-soft)",
                  "#eab308": "var(--warning-soft)", "#22c55e": "var(--success-soft)"}
    cols = st.columns(len(items))
    for col, (val, label, color) in zip(cols, items):
        bg = accent_map.get(color, "var(--surface)")
        col.markdown(
            f'<div class="kpi-card" style="background:{bg};border:1px solid {color}22">'
            f'<div class="kpi-accent" style="background:{color}"></div>'
            f'<div class="kpi-value" style="color:{color}">{fmt_int(val)}</div>'
            f'<div class="kpi-label">{label}</div></div>',
            unsafe_allow_html=True)


def card_title(title):
    st.markdown(f'<div class="dc-card-title">{title}</div>', unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════╗
# ║                     DATA LOADING                        ║
# ╚══════════════════════════════════════════════════════════╝

@st.cache_data
def load_meso_names():
    if MAP_PATH.exists():
        df = pd.read_csv(MAP_PATH).drop_duplicates("cod_mesorregiao")
        return df.set_index("cod_mesorregiao")[["nome_mesorregiao", "uf_sigla"]].to_dict("index")
    return {}

@st.cache_data
def load_geojson():
    if GEO_PATH.exists():
        with open(GEO_PATH) as f:
            return json.load(f)
    return None

@st.cache_data(show_spinner="Gerando previsões do modelo realista...")
def load_predictions():
    """Previsões do modelo realista (variante B, 203 atributos) para todas as semanas.

    Com os splits locais, calcula na hora (mesmo código da API e dos testes de paridade);
    sem eles, lê o cache gerado por scripts/gerar_cache_painel.py.
    """
    if (mr.SPLITS / "train.parquet").exists():
        p = mr.previsoes_completas().copy()
    else:
        cache = CACHE_DIR / "predictions_realista.parquet"
        if not cache.exists():
            return None
        p = pd.read_parquet(cache)
    p["uf_code"] = p["cod_mesorregiao"] // 100
    p["uf"] = p["uf_code"].map(UF)
    p["split"] = p["conjunto"].map({"treino": "train", "validação": "val", "teste": "test"})
    p["pred_label"] = p["pred_risco"].map(RISK)
    p["real_label"] = p["real_risco"].map(RISK)
    p["persistencia"] = p["notificacoes"]
    p["pct_limiar"] = np.where(p["p90"] > 0, np.minimum(p["pred_notif"] / p["p90"] * 100, 100), np.nan)  # teto de 100%: acima disso já é "muito alto"
    p["periodo"] = p["ano"].astype(str) + "-S" + p["semana_epidemiologica"].astype(str).str.zfill(2)
    return p

@st.cache_data
def load_reports():
    reps = {}
    for key, fn in [("reg","46_regression_v4_report.json"),("wf","47_walkforward_v4_report.json"),
                    ("alertas","61_classificacao_completa_report.json")]:
        p = DATA / fn
        if p.exists():
            with open(p) as f: reps[key] = json.load(f)
    reps["shap"] = mr.shap_top10()
    return reps

def mn(cod, names):
    info = names.get(cod, {})
    nm = info.get("nome_mesorregiao", "")
    uf = info.get("uf_sigla", "")
    return f"{nm} ({uf})" if nm else str(cod)


# ╔══════════════════════════════════════════════════════════╗
# ║                     PDF EXPORT                          ║
# ╚══════════════════════════════════════════════════════════╝

def make_pdf(counts, high_df, names, sel_ano, sel_uf):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_fill_color(80, 70, 229)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.set_y(6)
    pdf.cell(0, 10, "DengueCast - Relatório de Alertas", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(0, 5, f"Gerado: {datetime.now().strftime('%d/%m/%Y %H:%M')} | Modelo realista (203 atributos) | Periodo: {sel_ano.replace('–','-')} | UF: {sel_uf}",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(34)
    pdf.set_text_color(16, 24, 40)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Resumo", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for label, (r, g, b) in [("Muito alto",(239,68,68)),("Alto",(249,115,22)),("Moderado",(234,179,8)),("Baixo",(34,197,94))]:
        pdf.set_fill_color(r, g, b)
        pdf.rect(pdf.get_x(), pdf.get_y()+1.5, 3, 3, "F")
        pdf.set_x(pdf.get_x()+6)
        pdf.cell(0, 6, f"{label}: {counts.get(label,0)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    if not high_df.empty:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Top 20 Mesorregiões em Alerta", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 7)
        pdf.set_fill_color(241, 245, 249)
        ws = [65, 14, 26, 22, 22]
        for h, w in zip(["Mesorregião","UF","Previsão","Risco","% do limiar"], ws):
            pdf.cell(w, 6, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 7)
        for _, row in high_df.head(20).iterrows():
            nm = mn(row["cod_mesorregiao"], names)
            if len(nm) > 32: nm = nm[:30]+".."
            pdf.cell(ws[0], 5, nm, border=1)
            pdf.cell(ws[1], 5, str(row["uf"]), border=1, align="C")
            pdf.cell(ws[2], 5, f"{row['pred_notif']:,.0f}".replace(",", "."), border=1, align="R")
            pdf.cell(ws[3], 5, str(row["pred_label"]), border=1, align="C")
            pdf.cell(ws[4], 5, f"{row['pct_limiar']:.0f}%", border=1, align="C")
            pdf.ln()
    buf = io.BytesIO()
    pdf.cell(0, 6, "% do limiar = previsão dividida pelo limiar de Muito alto (P90 histórico da mesorregião, 2001-2022).", new_x="LMARGIN", new_y="NEXT")
    pdf.output(buf)
    return buf.getvalue()


# ╔══════════════════════════════════════════════════════════╗
# ║                        MAIN                             ║
# ╚══════════════════════════════════════════════════════════╝

def main():
    names = load_meso_names()
    geojson = load_geojson()
    reports = load_reports()

    _logo_dir = Path(__file__).resolve().parent
    _logo_full = str(_logo_dir / "logo_full.png")
    _logo_icon = str(_logo_dir / "logo_icon.png")
    st.logo(_logo_full, icon_image=_logo_icon, size="medium")

    # ── Sidebar ──
    preds = load_predictions()
    if preds is None:
        st.error("Dados do modelo realista não encontrados (splits ou cache).")
        return

    with st.sidebar:
        st.markdown('<div class="sb-section-label">Modelo</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sb-stat"><div class="sb-stat-bar" style="background:linear-gradient(90deg,#5046e5,#818cf8)"></div>'
            '<div class="sb-stat-value" style="font-size:.86rem">Modelo realista</div>'
            '<div class="sb-stat-label">Série longa 2001–2022 · 203 atributos<br>'
            'R² log 0,889 em 2024–2026 (fora do treino)</div></div>',
            unsafe_allow_html=True)
        st.caption("O mesmo modelo apresentado no TCC. Risco pela regressão com limiares "
                   "P50, P75 e P90 de cada mesorregião (F1 macro 0,722).")
        st.markdown("---")
        st.markdown('<div class="sb-section-label">Filtros</div>', unsafe_allow_html=True)
        anos = sorted(preds["ano"].unique())
        sel_ano = st.selectbox("Período", [TESTE] + [str(a) for a in anos if a >= 2023] + [TODOS], index=0,
                               help="2024 a 2026: previsões do modelo para semanas que ele não viu no treino (período avaliado no TCC). "
                                    "Anos de treino mostram apenas o ajuste do modelo.")
        ufs = sorted(preds["uf"].dropna().unique())
        sel_uf = st.selectbox("UF", ["Todos"] + list(ufs))

    if sel_ano == TESTE:
        view = preds[preds["conjunto"] == "teste"].copy()
    elif sel_ano == TODOS:
        view = preds.copy()
    else:
        view = preds[preds["ano"] == int(sel_ano)].copy()
    if sel_uf != "Todos":
        view = view[view["uf"] == sel_uf]

    with st.sidebar:
        st.markdown(
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:.4rem;margin-top:.5rem">'
            f'<div class="sb-stat"><div class="sb-stat-bar" style="background:linear-gradient(90deg,#5046e5,#818cf8)"></div>'
            f'<div class="sb-stat-value">{fmt_int(len(view))}</div>'
            f'<div class="sb-stat-label">Previsões no filtro</div></div>'
            f'<div class="sb-stat"><div class="sb-stat-bar" style="background:linear-gradient(90deg,#818cf8,#a78bfa)"></div>'
            f'<div class="sb-stat-value">137</div>'
            f'<div class="sb-stat-label">Mesorregiões</div></div>'
            f'</div>',
            unsafe_allow_html=True)
        st.markdown('<div class="sb-footer">TCC 2 &middot; Engenharia de Software &middot; UnB &middot; 2026</div>',
                    unsafe_allow_html=True)

    # ── Header ──
    st.markdown(
        f'<div class="dc-header">'
        f'<div class="dc-header-brand">'
        f'<div><div class="dc-h1">Dengue<span>Cast</span></div>'
        f'<div class="dc-tagline">Previsão de notificações de dengue 4 semanas à frente</div></div>'
        f'</div>'
        f'<div class="dc-header-badge">Modelo realista &middot; {sel_ano}</div>'
        f'</div>',
        unsafe_allow_html=True)
    if sel_ano == TODOS or (sel_ano.isdigit() and int(sel_ano) < 2024):
        st.info("Este período inclui anos de treino ou validação: ali o gráfico mostra o ajuste do modelo, "
                "não previsão. As previsões avaliadas no TCC são as de 2024 a 2026.")

    t1, t2, t3, t4 = st.tabs(["Painel", "Regiões", "Análise", "Sobre"])

    # ════════════════════════════════════════════════════════════
    # TAB 1 — PAINEL (Alertas)
    # ════════════════════════════════════════════════════════════
    with t1:
        latest = view.sort_values(["ano","semana_epidemiologica"]).groupby("cod_mesorregiao").last().reset_index()
        _l = view.sort_values(["ano","semana_epidemiologica"]).iloc[-1]
        st.caption(f"Níveis de risco previstos para a última semana com dados: "
                   f"{int(_l['ano'])}, semana {int(_l['semana_epidemiologica'])} (previsão para 4 semanas à frente).")
        counts = {r: int((latest["pred_risco"]==i).sum()) for i, r in RISK.items()}

        kpi_row([
            (counts["Muito alto"], "Muito alto", "#ef4444"),
            (counts["Alto"], "Alto", "#f97316"),
            (counts["Moderado"], "Moderado", "#eab308"),
            (counts["Baixo"], "Baixo", "#22c55e"),
        ])

        st.markdown('<div style="height:.5rem"></div>', unsafe_allow_html=True)
        risk_filter = st.radio(
            "Filtro de risco", ["Todos", "Muito alto", "Alto", "Moderado", "Baixo"],
            horizontal=True, label_visibility="collapsed", key="risk_filter")

        risk_id_map = {"Muito alto": 3, "Alto": 2, "Moderado": 1, "Baixo": 0}
        if risk_filter != "Todos":
            latest = latest[latest["pred_risco"] == risk_id_map[risk_filter]]

        if geojson:
            sec("Mapa de risco por mesorregião")
            map_df = latest[["cod_mesorregiao","pred_risco","pred_label","pred_notif","pct_limiar","uf"]].copy()
            map_df["cod_str"] = map_df["cod_mesorregiao"].astype(str)
            map_df["nome"] = map_df["cod_mesorregiao"].apply(lambda c: mn(c, names))
            map_df["pct_limiar"] = map_df["pct_limiar"].round(0)

            fig_map = px.choropleth_map(
                map_df, geojson=geojson,
                locations="cod_str", featureidkey="properties.codarea",
                color="pred_risco",
                color_continuous_scale=[[0,"#16a34a"],[0.33,"#eab308"],[0.66,"#ea580c"],[1,"#dc2626"]],
                range_color=[0, 3],
                map_style="white-bg",
                zoom=3.2, center={"lat": -14.5, "lon": -53},
                opacity=0.88,
                hover_name="nome",
                hover_data={"cod_str": False, "pred_risco": False,
                            "pred_label": True, "pred_notif": ":.0f",
                            "pct_limiar": True, "uf": True},
                labels={"pred_label": "Risco", "pred_notif": "Previsão (4 semanas)",
                        "pct_limiar": "Previsto / limiar de muito alto (%)", "uf": "UF"},
            )
            fig_map.update_traces(marker_line_width=0.5, marker_line_color="#ffffff")
            fig_map.update_layout(
                height=540,
                margin=dict(l=0, r=0, t=0, b=0),
                separators=",.",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family=PLOTLY_FONT, size=11),
                dragmode=False,
                coloraxis_colorbar=dict(
                    title=dict(text="Risco", font=dict(size=11)),
                    tickvals=[0,1,2,3],
                    ticktext=["Baixo","Moderado","Alto","Muito alto"],
                    tickfont=dict(size=11),
                    ticklabelposition="outside right", ticks="outside", ticklen=4,
                    len=.45, thickness=12, x=1.0, xpad=14,
                    outlinewidth=0,
                ),
            )
            st.plotly_chart(fig_map, use_container_width=True,
                            config={"scrollZoom": False, "doubleClick": False,
                                    "displayModeBar": False})

        sec("Risco médio por UF")
        col_chart, col_table = st.columns([1, 1])

        with col_chart:
            uf_risk = latest.groupby("uf")["pred_risco"].mean().sort_values(ascending=True).reset_index()
            uf_risk.columns = ["uf", "risco"]
            fig_uf = go.Figure(go.Bar(
                y=uf_risk["uf"], x=uf_risk["risco"], orientation="h",
                marker=dict(
                    color=uf_risk["risco"],
                    colorscale=[[0,"#16a34a"],[.33,"#eab308"],[.66,"#ea580c"],[1,"#dc2626"]],
                    cmin=0, cmax=3),
                hovertemplate="<b>%{y}</b><br>Risco médio: %{x:.2f}<extra></extra>",
            ))
            fig_uf.update_layout(**plo(h=520,
                                       xaxis=dict(range=[0,3.3], showgrid=False, title="",
                                                  tickvals=[0,1,2,3],
                                                  ticktext=["Baixo","Moderado","Alto","Muito alto"],
                                                  tickfont=dict(size=10)),
                                       yaxis=dict(title="", tickfont=dict(size=10))))
            st.plotly_chart(fig_uf, use_container_width=True)

        with col_table:
            high = latest[latest["pred_risco"]>=2].nlargest(20, "pred_notif").copy()
            if high.empty:
                st.info("Nenhum alerta Alto ou Muito alto no período selecionado.")
            else:
                card_title("Top alertas")
                tbl = high[["cod_mesorregiao","uf","pred_notif","pred_label","pct_limiar"]].copy()
                tbl["Mesorregião"] = tbl["cod_mesorregiao"].apply(lambda c: mn(c, names))
                tbl["Prev"] = tbl["pred_notif"].round(0).astype(int)
                tbl["Risco"] = tbl["pred_label"]
                tbl["Limiar%"] = tbl["pct_limiar"].clip(upper=100).round(0)
                show = tbl[["Mesorregião","Prev","Risco","Limiar%"]]
                st.dataframe(show, use_container_width=True, hide_index=True,
                             height=min(520, 36*len(show)+38),
                             column_config={
                                 "Limiar%": st.column_config.ProgressColumn(
                                     "% do limiar", min_value=0, max_value=100, format="%.0f%%",
                                     help="Previsão dividida pelo limiar de muito alto (P90 da mesorregião no treino). 100% = barra cheia: a previsão já atingiu o nível Muito alto."),
                                 "Prev": st.column_config.NumberColumn("Previsão", format="%d"),
                             })

        c_dl, _ = st.columns([1, 3])
        with c_dl:
            st.download_button("Exportar relatório PDF",
                               data=make_pdf(counts, high, names, sel_ano, sel_uf),
                               file_name=f"denguecast_{datetime.now().strftime('%Y%m%d')}.pdf",
                               mime="application/pdf")

        sec("Evolução semanal de alertas")
        wk = view.groupby(["ano","semana_epidemiologica"]).agg(
            muito_alto=("pred_risco", lambda x: (x==3).sum()),
            alto=("pred_risco", lambda x: (x==2).sum()),
        ).reset_index()
        wk["per"] = wk["ano"].astype(str)+"-S"+wk["semana_epidemiologica"].astype(str).str.zfill(2)
        fig_evo = go.Figure()
        fig_evo.add_trace(go.Scatter(
            x=wk["per"], y=wk["muito_alto"], name="Muito alto",
            line=dict(color="#dc2626", width=2.5),
            fill="tozeroy", fillcolor="rgba(220,38,38,.04)",
            hovertemplate="<b>%{x}</b><br>Muito alto: %{y} mesorregiões<extra></extra>"))
        fig_evo.add_trace(go.Scatter(
            x=wk["per"], y=wk["alto"], name="Alto",
            line=dict(color="#ea580c", width=1.5, dash="dot"),
            hovertemplate="<b>%{x}</b><br>Alto: %{y} mesorregiões<extra></extra>"))
        fig_evo.update_layout(**plo(h=280,
                                     xaxis=dict(showgrid=False, title="", nticks=12,
                                                tickangle=-45, tickfont=dict(size=10)),
                                     yaxis=dict(gridcolor="#f2f4f7", gridwidth=1, title=f"Mesorregiões (de {view['cod_mesorregiao'].nunique()})"),
                                     legend=dict(orientation="h", y=1.1, x=0)))
        st.caption(f"Quantas das {view['cod_mesorregiao'].nunique()} mesorregiões estavam em cada nível de risco, semana a semana. O pico no início de 2024 é a epidemia.")
        st.plotly_chart(fig_evo, use_container_width=True)

    # ════════════════════════════════════════════════════════════
    # TAB 2 — REGIOES
    # ════════════════════════════════════════════════════════════
    with t2:
        _lr = view.sort_values(["ano","semana_epidemiologica"]).iloc[-1]
        _ult = f"{int(_lr['ano'])}, semana {int(_lr['semana_epidemiologica'])}"
        mesos = sorted(view["cod_mesorregiao"].unique())
        opts = {m: mn(m, names) for m in mesos}
        sel_meso = st.selectbox("Buscar mesorregião", mesos,
                                format_func=lambda x: opts[x], key="meso",
                                index=None, placeholder="Digite ou selecione uma mesorregião...")
        if sel_meso is None:
            _latest_r = view.sort_values(["ano","semana_epidemiologica"]).groupby("cod_mesorregiao").last().reset_index()
            _top_risk = _latest_r.nlargest(8, "pred_risco").head(8)
            st.markdown(
                '<div class="explore-card">'
                '<p class="explore-title">Explore uma mesorregião</p>'
                '<p class="explore-desc">'
                'Selecione uma das 137 mesorregiões no campo acima para ver previsões detalhadas, '
                'série temporal e faixas de risco por semana epidemiológica.</p>'
                '</div>',
                unsafe_allow_html=True)
            sec(f"Maior risco previsto na última semana com dados ({_ult})")
            _cols = st.columns(4)
            for i, (_, row) in enumerate(_top_risk.iterrows()):
                _rl = row["pred_label"]
                _nm = mn(row["cod_mesorregiao"], names)
                _cols[i % 4].markdown(
                    f'<div class="risk-mini">'
                    f'<p class="risk-mini-name">{_nm}</p>'
                    f'<span class="risk-badge" style="background:{_RISK_BG[_rl]};color:{_RISK_FG[_rl]};'
                    f'border:1px solid {_RISK_BORDER[_rl]};font-size:.72rem;padding:.15rem .5rem">{_rl}</span>'
                    f'&nbsp;<span class="risk-mini-meta">{row["pct_limiar"]:.0f}% do limiar de muito alto</span></div>',
                    unsafe_allow_html=True)

        if sel_meso is not None:
            df_m = view[view["cod_mesorregiao"]==sel_meso].sort_values(
                ["ano","semana_epidemiologica"]).copy()
            last = df_m.iloc[-1]
            rl = last["pred_label"]

            st.markdown(
                f'<div class="region-header">'
                f'<span class="region-name">{opts[sel_meso]}</span>'
                f'<span class="region-period">{int(last["ano"])}-S{int(last["semana_epidemiologica"]):02d}</span>'
                f'<span class="risk-badge" style="background:{_RISK_BG[rl]};color:{_RISK_FG[rl]};'
                f'border:1px solid {_RISK_BORDER[rl]}">{rl}</span></div>',
                unsafe_allow_html=True)

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.markdown(
                    f'<div class="region-metric-card">'
                    f'<div class="region-metric-value">{fmt_int(last["notificacoes"])}</div>'
                    f'<div class="region-metric-label">Notificações na semana</div></div>',
                    unsafe_allow_html=True)
            with mc2:
                st.markdown(
                    f'<div class="region-metric-card">'
                    f'<div class="region-metric-accent">{fmt_int(last["pred_notif"])}</div>'
                    f'<div class="region-metric-label">Previsão 4 semanas</div></div>',
                    unsafe_allow_html=True)
            with mc3:
                st.markdown(
                    f'<div class="region-metric-card">'
                    f'<div class="region-metric-value" style="color:{_RISK_FG[rl]}">{rl}</div>'
                    f'<div class="region-metric-label">Nível de risco</div></div>',
                    unsafe_allow_html=True)
            with mc4:
                pct_lim = float(last["pct_limiar"])
                bar_color = "#ef4444" if pct_lim >= 100 else "#f97316" if pct_lim > 75 else "#eab308" if pct_lim > 50 else "#22c55e"
                st.markdown(
                    f'<div class="region-metric-card">'
                    f'<div class="region-metric-value">{pct_lim:.0f}%</div>'
                    f'<div style="background:#f2f4f7;border-radius:4px;height:4px;margin-top:.4rem;overflow:hidden">'
                    f'<div style="background:{bar_color};height:100%;width:{min(pct_lim, 100):.0f}%;'
                    f'border-radius:4px;transition:width .3s ease"></div></div>'
                    f'<div class="region-metric-label">Previsto / limiar de muito alto</div></div>',
                    unsafe_allow_html=True)

            sec("Série temporal")
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=df_m["periodo"], y=df_m["notificacoes_t4"], name="Real (t+4)",
                line=dict(color="#5046e5", width=2.5),
                hovertemplate="<b>%{x}</b><br>Real: %{y:,.0f} notificações<extra></extra>"))
            fig_ts.add_trace(go.Scatter(
                x=df_m["periodo"], y=df_m["pred_notif"], name="Previsto (t+4)",
                line=dict(color="#dc2626", width=2, dash="dash"),
                hovertemplate="<b>%{x}</b><br>Previsto: %{y:,.0f} notificações<extra></extra>"))
            fig_ts.add_trace(go.Scatter(
                x=df_m["periodo"], y=df_m["persistencia"], name="Persistência (valor da semana t)",
                line=dict(color="#98a2b3", width=1.5, dash="dot"),
                hovertemplate="<b>%{x}</b><br>Persistência: %{y:,.0f} notificações<extra></extra>"))
            _tr = df_m[df_m["conjunto"] != "teste"]["periodo"]
            if len(_tr):
                fig_ts.add_vrect(x0=_tr.iloc[0], x1=_tr.iloc[-1], fillcolor="#e4e7ec", opacity=.35,
                                 line_width=0, annotation_text="treino/validação (ajuste, não é previsão)",
                                 annotation_position="top left", annotation_font_size=10)
            fig_ts.update_layout(**plo(h=340,
                                        xaxis=dict(showgrid=False, title="", nticks=12,
                                                   tickangle=-45, tickfont=dict(size=10)),
                                        yaxis=dict(gridcolor="#f2f4f7", title="")))
            st.plotly_chart(fig_ts, use_container_width=True)

            sec("Previsão e faixas de risco")
            st.markdown('<p class="dc-subtle">Faixas pelos percentis 50, 75 e 90 das notificações desta '
                        'mesorregião no treino (2001–2022). Acima do P90 = Muito alto.</p>',
                        unsafe_allow_html=True)
            _l = df_m.iloc[0]
            _top = max(float(df_m["pred_notif"].max()), float(df_m[mr.ALVO].max()), float(_l["p90"])) * 1.5
            fig_p = go.Figure()
            for y0, y1, cor in [(0.5, _l["p50"], "rgba(34,197,94,.14)"), (_l["p50"], _l["p75"], "rgba(234,179,8,.16)"),
                                (_l["p75"], _l["p90"], "rgba(249,115,22,.16)"), (_l["p90"], _top, "rgba(239,68,68,.12)")]:
                if float(y1) > float(y0):
                    fig_p.add_hrect(y0=max(float(y0), 0.5), y1=float(y1), fillcolor=cor, line_width=0)
            fig_p.add_trace(go.Scatter(
                x=df_m["periodo"], y=df_m["pred_notif"].clip(lower=0.5), name="Previsto (4 semanas)",
                line=dict(color="#1f4e79", width=2),
                hovertemplate="<b>%{x}</b><br>Previsto: %{y:,.0f}<extra></extra>"))
            fig_p.update_layout(**plo(h=260,
                                       yaxis=dict(type="log", range=[np.log10(0.5), np.log10(_top)],
                                                  gridcolor="#f2f4f7", title="notificações (escala log)"),
                                       xaxis=dict(showgrid=False, title="", nticks=12,
                                                  tickangle=-45, tickfont=dict(size=10))))
            st.plotly_chart(fig_p, use_container_width=True)

            from sklearn.metrics import r2_score, mean_absolute_error
            act = df_m["notificacoes_t4"].values
            pred = df_m["pred_notif"].values
            mk = ~np.isnan(act) & ~np.isnan(pred) & (act>=0)
            if mk.sum() > 5:
                sec("Desempenho do modelo nesta região")
                r2_val = r2_score(np.log1p(act[mk]), np.log1p(pred[mk]))
                mae_val = mean_absolute_error(act[mk], pred[mk])
                acc_val = (df_m['pred_risco'].values==df_m['real_risco'].values).mean()
                mm1, mm2, mm3 = st.columns(3)
                with mm1:
                    st.markdown(
                        f'<div class="region-metric-card">'
                        f'<div class="region-metric-accent">{fmt_dec(r2_val)}</div>'
                        f'<div class="region-metric-label">R² log</div></div>',
                        unsafe_allow_html=True)
                with mm2:
                    st.markdown(
                        f'<div class="region-metric-card">'
                        f'<div class="region-metric-value">{fmt_int(mae_val)}</div>'
                        f'<div class="region-metric-label">Erro médio (notificações)</div></div>',
                        unsafe_allow_html=True)
                with mm3:
                    st.markdown(
                        f'<div class="region-metric-card">'
                        f'<div class="region-metric-accent">{acc_val:.0%}</div>'
                        f'<div class="region-metric-label">Acerto no risco</div></div>',
                        unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # TAB 3 — ANALISE (Temporal + Modelo merged)
    # ════════════════════════════════════════════════════════════
    with t3:
        st.markdown(
            '<p class="dc-intro">'
            'Desempenho do modelo: previsões vs dados reais e métricas de qualidade.</p>',
            unsafe_allow_html=True)

        # ── Previsão vs Realidade ──
        sec("Previsão vs Realidade")
        st.markdown(
            '<p class="dc-subtle">'
            'Cada ponto é uma mesorregião em uma semana. Quanto mais perto da linha tracejada, mais precisa a previsão. Escala log.</p>',
            unsafe_allow_html=True)
        samp = view.sample(min(5000, len(view)), random_state=42)
        samp["log_real"] = np.log1p(samp["notificacoes_t4"])
        samp["log_pred"] = np.log1p(samp["pred_notif"])
        _risk_order = RISK_ORDER
        samp["pred_label"] = pd.Categorical(samp["pred_label"], categories=_risk_order, ordered=True)
        fig_sc = px.scatter(
            samp.sort_values("pred_label"), x="log_real", y="log_pred",
            color="pred_label", color_discrete_map=RISK_CLR, opacity=.3,
            category_orders={"pred_label": _risk_order},
            labels={"log_real":"Notificações reais (log)","log_pred":"Previsão do modelo (log)","pred_label":"Risco"})
        fig_sc.update_traces(marker=dict(size=5))
        mx = max(samp["log_real"].quantile(.99), samp["log_pred"].quantile(.99))
        fig_sc.add_trace(go.Scatter(
            x=[0,mx], y=[0,mx], mode="lines",
            line=dict(color="#d0d5dd", dash="dash", width=1.5), showlegend=False))
        fig_sc.update_layout(**plo(h=380,
                                    xaxis=dict(gridcolor="#f2f4f7"),
                                    yaxis=dict(gridcolor="#f2f4f7")))
        st.plotly_chart(fig_sc, use_container_width=True)

        # ── Evolução Nacional ──
        sec("Total de notificações no Brasil por semana")
        st.markdown(
            '<p class="dc-subtle">'
            'Soma de todas as mesorregiões por semana. Sólida = real, tracejada vermelha = previsto, '
            'pontilhada cinza = persistência (repete a semana t).</p>',
            unsafe_allow_html=True)
        wk_agg = view.groupby("periodo").agg(
            real=("notificacoes_t4","sum"),
            prev=("pred_notif","sum"),
            pers=("persistencia","sum")).reset_index().sort_values("periodo")
        fig_nat = go.Figure()
        fig_nat.add_trace(go.Scatter(
            x=wk_agg["periodo"], y=wk_agg["real"], name="Real",
            line=dict(color="#5046e5", width=2.5),
            hovertemplate="<b>%{x}</b><br>Real: %{y:,.0f}<extra></extra>"))
        fig_nat.add_trace(go.Scatter(
            x=wk_agg["periodo"], y=wk_agg["prev"], name="Previsto",
            line=dict(color="#dc2626", width=2, dash="dash"),
            hovertemplate="<b>%{x}</b><br>Previsto: %{y:,.0f}<extra></extra>"))
        fig_nat.add_trace(go.Scatter(
            x=wk_agg["periodo"], y=wk_agg["pers"], name="Persistência",
            line=dict(color="#98a2b3", width=1.5, dash="dot"),
            hovertemplate="<b>%{x}</b><br>Persistência: %{y:,.0f}<extra></extra>"))
        fig_nat.update_layout(**plo(h=280,
                                     xaxis=dict(showgrid=False, title="", nticks=12,
                                                tickangle=-45, tickfont=dict(size=10)),
                                     yaxis=dict(gridcolor="#f2f4f7", title="")))
        st.plotly_chart(fig_nat, use_container_width=True)

        # ── Desempenho por Ano ──
        sec("Qualidade da previsão por ano")
        st.markdown(
            '<p class="dc-subtle">'
            'R² log por ano. 2024 a 2026 é o período avaliado no TCC (previsão fora do treino); anos anteriores mostram só o ajuste.</p>',
            unsafe_allow_html=True)
        from sklearn.metrics import r2_score
        yr_stats = []
        for yr in sorted(view["ano"].unique()):
            sub_df = view[view["ano"]==yr]
            a2 = sub_df["notificacoes_t4"].values
            p2 = sub_df["pred_notif"].values
            mk2 = ~np.isnan(a2) & (a2>=0)
            if mk2.sum()>10:
                yr_stats.append({
                    "Ano": yr,
                    "R2": round(r2_score(np.log1p(a2[mk2]), np.log1p(p2[mk2])), 4),
                    "split": sub_df["split"].iloc[0],
                })
        if yr_stats:
            df_yr = pd.DataFrame(yr_stats)
            _split_labels = {"train":"Treino (ajuste)","val":"Validação","test":"Período avaliado"}
            df_yr["Tipo"] = df_yr["split"].map(_split_labels)
            fig_yr = px.bar(df_yr, x="Ano", y="R2", color="Tipo",
                            color_discrete_map={"Treino (ajuste)":"#818cf8","Validação":"#fbbf24","Período avaliado":"#5046e5"},
                            labels={"R2":"Qualidade da previsão"},
                            text=df_yr["R2"].apply(lambda v: f"{v:.2f}".replace(".", ",")))
            fig_yr.update_traces(
                textposition="outside",
                textfont=dict(size=11, family=PLOTLY_FONT, color="#344054"),
                width=0.7)
            fig_yr.update_layout(**plo(h=340,
                                       xaxis=dict(showgrid=False, title="", dtick=1,
                                                  tickfont=dict(size=10)),
                                       yaxis=dict(gridcolor="#f2f4f7", title="R² log",
                                                  range=[0, 1.08]),
                                       bargap=0.15))
            st.plotly_chart(fig_yr, use_container_width=True)

        # ── Separador visual ──
        st.markdown('<hr class="dc-divider">', unsafe_allow_html=True)

        # ── Métricas do Modelo (teste 2024–2026, calculadas nas previsoes) ──
        from sklearn.metrics import mean_absolute_error, f1_score
        _t = preds[preds["conjunto"] == "teste"]
        _r2log = r2_score(np.log1p(_t["notificacoes_t4"]), np.log1p(_t["pred_notif"]))
        _r2 = r2_score(_t["notificacoes_t4"], _t["pred_notif"])
        _mae = mean_absolute_error(_t["notificacoes_t4"], _t["pred_notif"])
        _f1 = f1_score(_t["real_risco"], _t["pred_risco"], average="macro")
        sec("Métricas do modelo realista em 2024–2026")
        mk1, mk2, mk3, mk4 = st.columns(4)
        for col, val, lab in [(mk1, f"{_r2log:.3f}".replace(".", ","), "R² log"),
                              (mk2, f"{_r2:.3f}".replace(".", ","), "R² (escala original)"),
                              (mk3, f"{_mae:,.0f}".replace(",", "."), "MAE (notificações)"),
                              (mk4, f"{_f1:.3f}".replace(".", ","), "F1 macro dos alertas")]:
            col.markdown(
                f'<div class="region-metric-card">'
                f'<div class="region-metric-accent">{val}</div>'
                f'<div class="region-metric-label">{lab}</div></div>',
                unsafe_allow_html=True)
        st.caption("Os mesmos valores das Tabelas 6 e 11 do TCC (R² log 0,889; R² 0,395; MAE 250; F1 0,722).")

        # ── Comparativo de Variantes ──
        reg = reports.get("reg", {})
        sec("Comparação das variantes (266 atributos)")
        cv, cc = st.columns(2)
        with cv:
            if reg:
                bars = []
                for v in ["A","B","C"]:
                    k = f"{v}_inmet_enriquecido"
                    if k in reg.get("modelos",{}):
                        mm = reg["modelos"][k]
                        bars.append({"Var":f"Var {v}","R2":mm["R2_log"],
                                     "lo":mm["R2_log_CI95_lo"],"hi":mm["R2_log_CI95_hi"]})
                if bars:
                    _vn = {"Var A": "A · treino curto<br>(2019–2022)",
                           "Var B": "B · treino longo<br>(2001–2022) ★",
                           "Var C": "C · longo com peso<br>nos anos recentes"}
                    clr = {"Var A": "#9ca3af", "Var B": "#4338ca", "Var C": "#0d9488"}
                    fig_v = go.Figure()
                    for b in bars:
                        fig_v.add_trace(go.Bar(
                            y=[_vn[b["Var"]]], x=[b["R2"]], orientation="h",
                            error_x=dict(type="data", symmetric=False,
                                         array=[b["hi"]-b["R2"]],
                                         arrayminus=[b["R2"]-b["lo"]],
                                         color="#374151", thickness=1.5, width=6),
                            marker_color=clr[b["Var"]], name=b["Var"],
                            hovertemplate=("<b>%{y}</b><br>R² log: %{x:.3f}"
                                           f"<br>IC 95%: {b['lo']:.3f}–{b['hi']:.3f}<extra></extra>")))
                    fig_v.update_layout(**plo(h=300, showlegend=False,
                                              xaxis=dict(range=[0.80, 0.92], gridcolor="#f2f4f7",
                                                         title="R² log (maior = melhor)"),
                                              yaxis=dict(showgrid=False, title="", autorange="reversed")))
                    for b in bars:
                        fig_v.add_annotation(x=0.806, y=_vn[b["Var"]], xanchor="left", showarrow=False,
                                             text=f"<b>{b['R2']:.3f}</b>".replace(".", ","),
                                             font=dict(size=15, color="#ffffff", family=PLOTLY_FONT))
                    st.plotly_chart(fig_v, use_container_width=True)
                    st.caption("★ variante do modelo principal. Linha preta = intervalo de confiança de 95%. "
                               "O eixo começa em 0,80 para destacar a diferença.")
        with cc:
            al = reports.get("alertas", {}).get("classificacao", {})
            if al:
                _nomes = {"regressao_realista": "Regressão + limiares (painel)",
                          "persistencia": "Persistência + limiares",
                          "classificador_xgb_B": "Classificador XGBoost dedicado",
                          "climatologia": "Climatologia + limiares"}
                rows = [{"Método": _nomes.get(k, k),
                         "F1 macro": f"{v['F1_macro']:.3f}".replace(".", ","),
                         "F1 muito alto": f"{v['F1_por_classe']['surto']:.3f}".replace(".", ",")}
                        for k, v in sorted(al.items(), key=lambda kv: -kv[1]["F1_macro"])]
                card_title("Alertas de risco: comparação de métodos (2024–2026)")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ── Walk-Forward + SHAP (dentro de expander) ──
        with st.expander("Validação Walk-Forward e importância de variáveis", expanded=False):
            wf = reports.get("wf")
            if wf and "modelos" in wf:
                sec("Validação Walk-Forward (variantes, 266 atributos)")
                st.markdown(
                    '<p class="dc-subtle">'
                    'Simulação de uso real: o modelo é treinado com dados até um ano e testado no seguinte, '
                    'avançando progressivamente.</p>',
                    unsafe_allow_html=True)
                wfr = []
                for v in ["A","B","C"]:
                    k = f"{v}_inmet_enriquecido"
                    if k in wf["modelos"]:
                        for i, fold in enumerate(wf["modelos"][k].get("folds",[]),1):
                            yr = fold["test_years"][0] if "test_years" in fold else "?"
                            wfr.append({"Variante":f"Var {v}","Ano avaliado":str(yr),"Qualidade":fold["R2_log"]})
                if wfr:
                    _wn = {"Var A": "A · treino curto", "Var B": "B · treino longo ★", "Var C": "C · longo com peso"}
                    _wc = {"Var A": "#9ca3af", "Var B": "#4338ca", "Var C": "#0d9488"}
                    fig_wf = go.Figure()
                    for v in ["Var A", "Var B", "Var C"]:
                        d = [r for r in wfr if r["Variante"] == v]
                        fig_wf.add_trace(go.Bar(
                            x=[r["Ano avaliado"] for r in d], y=[r["Qualidade"] for r in d],
                            name=_wn[v], marker_color=_wc[v],
                            text=[f"{r['Qualidade']:.2f}".replace(".", ",") for r in d],
                            textposition="outside", textfont=dict(size=10, family=PLOTLY_FONT),
                            hovertemplate="<b>%{x}</b><br>R² log: %{y:.3f}<extra>" + _wn[v] + "</extra>"))
                    fig_wf.update_layout(**plo(h=320, barmode="group", bargap=0.25,
                                               legend=dict(orientation="h", y=1.12, x=0),
                                               xaxis=dict(showgrid=False, title="Ano avaliado"),
                                               yaxis=dict(gridcolor="#f2f4f7", title="R² log", range=[0.5, 1.0])))
                    st.plotly_chart(fig_wf, use_container_width=True)

            shap_df = reports.get("shap")
            if shap_df is not None:
                shap_col = "shap_mean_abs"
                sec("Importância das variáveis (SHAP) — modelo realista")
                st.markdown(
                    '<p class="dc-subtle">'
                    'Quais dados mais influenciam a previsão do modelo? '
                    'Barras maiores indicam variáveis com maior peso na decisão.</p>',
                    unsafe_allow_html=True)
                _feat_names = {
                    "notificacoes": "Notificações da semana atual",
                    "notificacoes_lag_1w": "Notificações (1 sem. atrás)",
                    "notificacoes_lag_2w": "Notificações (2 sem. atrás)",
                    "notificacoes_lag_3w": "Notificações (3 sem. atrás)",
                    "notificacoes_lag_4w": "Notificações (4 sem. atrás)",
                    "notificacoes_lag_6w": "Notificações (6 sem. atrás)",
                    "notificacoes_lag_8w": "Notificações (8 sem. atrás)",
                    "notificacoes_diff_1w": "Variação semanal de casos",
                    "notificacoes_pct_change_1w": "Variação % semanal",
                    "notificacoes_media_movel_2_4w": "Média móvel 2-4 sem.",
                    "notificacoes_media_movel_4_8w": "Média móvel 4-8 sem.",
                    "week_of_year_cos": "Sazonalidade (cosseno)",
                    "week_of_year_sin": "Sazonalidade (seno)",
                    "qt_confirmados_prováveis": "Casos confirmados/prováveis",
                    "prop_confirmado_provavel": "Proporção confirmados",
                    "atraso_notificacao_medio_dias": "Atraso médio notificação",
                    "prop_raca_parda": "Proporção raça parda",
                    "prop_criterio_lab": "Proporção critério laboratorial",
                }
                n = len(shap_df)
                top_n = shap_df.nlargest(n, shap_col).copy()
                top_n["nome"] = top_n["feature"].map(lambda f: _feat_names.get(f, f.replace("_"," ").title()))
                fig_sh = px.bar(top_n, x=shap_col, y="nome", orientation="h",
                                color=shap_col,
                                color_continuous_scale=["#e0e7ff","#5046e5"])
                fig_sh.update_traces(
                    hovertemplate="<b>%{y}</b><br>SHAP: %{x:.3f}<extra></extra>")
                fig_sh.update_layout(**plo(h=max(260, n*22),
                                           yaxis=dict(autorange="reversed", title=""),
                                           xaxis=dict(title="Importância (SHAP)", gridcolor="#f2f4f7"),
                                           coloraxis_showscale=False))
                st.plotly_chart(fig_sh, use_container_width=True)

    # ════════════════════════════════════════════════════════════
    # TAB 4 — SOBRE (Native Streamlit)
    # ════════════════════════════════════════════════════════════
    with t4:
        # Hero
        st.markdown(
            '<div class="about-hero">'
            '<div class="about-hero-title">DengueCast</div>'
            '<p class="about-hero-desc">Previsão de notificações de dengue desenvolvida no '
            '<b>TCC de Engenharia de Software</b> da Universidade de Brasília (UnB). '
            'Previsões de notificações e nível de risco <b>4 semanas à frente</b> nas '
            '<b>137 mesorregiões</b> brasileiras, com dados reais do SINAN e do INMET.</p>'
            '<div class="about-stats">'
            '<div class="about-stat"><div class="about-stat-n">188.512</div><div class="about-stat-l">Mesorregião-semanas</div></div>'
            '<div class="about-stat"><div class="about-stat-n">2000–2026</div><div class="about-stat-l">Cobertura</div></div>'
            '<div class="about-stat"><div class="about-stat-n">137</div><div class="about-stat-l">Mesorregiões</div></div>'
            '<div class="about-stat"><div class="about-stat-n">203</div><div class="about-stat-l">Atributos (realista)</div></div>'
            '</div></div>',
            unsafe_allow_html=True)

        st.markdown(
            '<div class="about-grid">'
            '<div class="dc-card full">'
            '<div class="dc-card-title">Pipeline de Dados</div>'
            '<div class="pipe">'
            '<span class="pipe-step">SINAN</span><span class="pipe-arrow">→</span>'
            '<span class="pipe-step">Auditoria</span><span class="pipe-arrow">→</span>'
            '<span class="pipe-step">INMET</span><span class="pipe-arrow">→</span>'
            '<span class="pipe-step">Mesorregiões</span><span class="pipe-arrow">→</span>'
            '<span class="pipe-step">Atributos</span><span class="pipe-arrow">→</span>'
            '<span class="pipe-step ml">XGBoost realista</span>'
            '</div>'
            '<p style="font-size:.82rem;color:var(--sub);line-height:1.6">'
            'Atributos: contagem da semana, defasagens de 1 a 8 semanas, médias móveis, sazonalidade cíclica e '
            'clima do INMET com defasagens biológicas e anomalias. Sem os 61 atributos do SINAN que dependem '
            'da consolidação da ficha.</p>'
            '</div>'

            '<div class="dc-card">'
            '<div class="dc-card-title">Resultado principal (2024–2026)</div>'
            '<table class="about-tbl">'
            '<tr><th>Modelo</th><th>R² log</th><th>R²</th><th>MAE</th></tr>'
            '<tr><td class="bld">XGBoost realista</td><td class="bld">0,889</td><td class="bld">0,395</td><td class="bld">250</td></tr>'
            '<tr><td>Ridge autorregressivo</td><td>0,862</td><td>0,788</td><td>200</td></tr>'
            '<tr><td>Persistência</td><td>0,818</td><td>0,668</td><td>292</td></tr>'
            '<tr><td>Climatologia</td><td>0,431</td><td>0,093</td><td>459</td></tr>'
            '</table>'
            '<p style="font-size:.74rem;color:var(--muted);margin-top:.4rem">Vence a persistência em 129 das 137 '
            'mesorregiões (MASE mediana 0,75). Diebold-Mariano: p &lt; 0,001.</p></div>'

            '<div class="dc-card">'
            '<div class="dc-card-title">Variantes de treino (266 atributos)</div>'
            '<table class="about-tbl">'
            '<tr><th>Variante</th><th>Treino</th><th>R² log</th></tr>'
            '<tr><td>A</td><td>2019–2022</td><td>0,874</td></tr>'
            '<tr><td class="bld">B</td><td class="bld">2001–2022</td><td class="bld">0,890</td></tr>'
            '<tr><td>C</td><td>2001–2022 com peso</td><td>0,888</td></tr>'
            '</table>'
            '<p style="font-size:.74rem;color:var(--muted);margin-top:.4rem">Série longa supera a curta em +0,015.</p></div>'

            '<div class="dc-card">'
            '<div class="dc-card-title">Alertas de risco</div>'
            '<p style="margin-bottom:.5rem;font-size:.82rem;color:var(--sub)">4 níveis pelos percentis 50, 75 e 90 de cada mesorregião no treino:</p>'
            '<div style="display:flex;gap:.3rem;margin-bottom:.7rem">'
            '<span class="about-badge baixo">Baixo</span>'
            '<span class="about-badge moderado">Moderado</span>'
            '<span class="about-badge alto">Alto</span>'
            '<span class="about-badge muitoalto">Muito alto</span>'
            '</div>'
            '<div class="about-metrics">'
            '<div class="about-mc"><div class="about-mc-v">0,722</div><div class="about-mc-k">F1 regressão + limiares</div></div>'
            '<div class="about-mc"><div class="about-mc-v">0,650</div><div class="about-mc-k">F1 persistência</div></div>'
            '<div class="about-mc"><div class="about-mc-v">0,456</div><div class="about-mc-k">F1 classificador</div></div>'
            '</div>'
            '<p style="font-size:.72rem;color:var(--muted);margin-top:.3rem">"Muito alto" é relativo ao histórico da mesorregião, '
            'não usa o canal endêmico da vigilância.</p>'
            '</div>'

            '<div class="dc-card">'
            '<div class="dc-card-title">Validação</div>'
            '<ul class="about-vl">'
            '<li><b>Divisão temporal</b> — treino 2001–2022, validação 2023, avaliação 2024–2026</li>'
            '<li><b>Walk-forward</b> — 36 modelos em 4 janelas</li>'
            '<li><b>Bootstrap em blocos</b> — 5.000 reamostragens de mesorregião × ano</li>'
            '<li><b>Diebold-Mariano</b> — com correção de Newey-West (h = 4)</li>'
            '</ul></div>'

            '<div class="dc-card">'
            '<div class="dc-card-title">Stack tecnológico</div>'
            '<div style="display:flex;gap:.5rem;flex-wrap:wrap;margin:.5rem 0">'
            '<span class="about-chip">XGBoost</span>'
            '<span class="about-chip">Python</span>'
            '<span class="about-chip">Streamlit</span>'
            '<span class="about-chip">FastAPI</span>'
            '<span class="about-chip">Plotly</span>'
            '<span class="about-chip">Pandas</span>'
            '<span class="about-chip">SHAP</span>'
            '</div>'
            '<p style="margin-top:.6rem;font-size:.82rem;color:var(--sub)">'
            'Dados: <b style="color:var(--ink)">SINAN</b> (notificações) e '
            '<b style="color:var(--ink)">INMET</b> (cerca de 700 estações automáticas).</p>'
            '</div>'

            '<div class="dc-card full">'
            '<div class="dc-card-title">Notas metodológicas</div>'
            '<div class="about-warn"><ul>'
            '<li>2026 tem 12 semanas avaliadas; os registros mais recentes do SINAN ainda passam por consolidação</li>'
            '<li>A epidemia de 2024 foi maior que qualquer ano do treino: o momento foi acompanhado, a magnitude ficou abaixo</li>'
            '<li>A avaliação do painel com usuários da vigilância epidemiológica é o próximo passo</li>'
            '</ul></div></div>'

            '<div class="about-credits full" style="grid-column:1/-1">'
            '<div class="dc-card-title">Autores</div>'
            '<div style="display:flex;gap:1.5rem;align-items:center;flex-wrap:wrap">'
            '<div style="flex:1;min-width:200px">'
            '<p class="about-author-name">Pedro Lucas Figueiredo Santana</p>'
            '<p class="about-author-role">Engenharia de Software — UnB</p></div>'
            '<div style="flex:1;min-width:200px">'
            '<p class="about-author-name">Thiago Ribeiro Freitas</p>'
            '<p class="about-author-role">Engenharia de Software — UnB</p></div>'
            '</div>'
            '<p style="margin-top:.8rem;font-size:.76rem;color:var(--sub)">'
            'Trabalho de Conclusão de Curso — Faculdade de Ciências e Tecnologias em Engenharia, '
            'Universidade de Brasília, 2026. Orientador: Prof. Dr. Fabiano Araujo Soares.</p>'
            '</div>'
            '</div>',
            unsafe_allow_html=True)


if __name__ == "__main__":
    main()
