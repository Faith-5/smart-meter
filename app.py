"""
Low-Complexity Models for Smart Electricity Consumption Prediction
FUTA Final Year Project — John
Streamlit Web Application
"""

import streamlit as st
import json
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import datetime
import joblib
from dotenv import load_dotenv

# Import the custom preprocessor for Live Predictor
from preprocess import prepare_live_features

# Load environment variables (for Groq API key)
load_dotenv()

# Optional Groq for AI Chatbot
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartMeter Akure · FUTA FYP",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (Cool Dark Aesthetic) ─────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Orbitron:wght@500;700;900&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #E5E7EB; background: #020617; }
  .stApp, .block-container { background: transparent !important; }
  .css-18e3th9 { padding-top: 1.8rem !important; }

  /* ── main page header ── */
  .page-header {
    background: linear-gradient(135deg, #041619 0%, #061b24 100%);
    border: 1px solid rgba(16, 185, 129, 0.22);
    border-top: 4px solid #10B981;
    border-radius: 18px;
    padding: 2rem 2.4rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 14px 40px rgba(16, 185, 129, 0.12);
    position: relative;
    overflow: hidden;
  }
  .page-header::before {
    content: '';
    position: absolute;
    top: 1.6rem;
    right: 2.4rem;
    width: 84px;
    height: 84px;
    border-radius: 22px;
    background: rgba(16, 185, 129, 0.15);
    filter: blur(12px);
  }
  .page-header h1 {
    font-family: 'Orbitron', sans-serif;
    font-weight: 900;
    font-size: 2rem;
    color: #D1FAE5;
    margin: 0 0 0.35rem 0;
    letter-spacing: 0.04em;
    line-height: 1.05;
    text-transform: uppercase;
  }
  .page-header p {
    color: #94A3B8;
    font-size: 0.98rem;
    margin: 0;
    max-width: 760px;
  }

  /* ── logo helper ── */
  .sidebar-logo {
    display: block;
    margin: 0 auto 0.9rem auto;
    border-radius: 18px;
    width: 110px;
    object-fit: contain;
  }
  .sidebar-brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #D1FAE5;
    letter-spacing: 0.16em;
    margin-top: 0.35rem;
  }
  .sidebar-subtitle {
    font-size: 0.78rem;
    color: #94A3B8;
  }

  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #030b10 0%, #04161f 100%) !important;
    color: #D1FAE5 !important;
  }
  section[data-testid="stSidebar"] hr {
    border-color: rgba(16, 185, 129, 0.28) !important;
  }
  section[data-testid="stSidebar"] .css-1lcbmhc, section[data-testid="stSidebar"] .css-1v0mbdj {
    background-color: transparent !important;
  }
  section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea, section[data-testid="stSidebar"] select, section[data-testid="stSidebar"] button,
  section[data-testid="stSidebar"] div, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] p {
    color: #D1FAE5 !important;
  }
  section[data-testid="stSidebar"] button, section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] select, section[data-testid="stSidebar"] textarea {
    background: rgba(10, 25, 35, 0.88) !important;
    border-color: rgba(16, 185, 129, 0.22) !important;
  }

  /* ── cards and panels ── */
  .metric-card {
    background: rgba(5, 14, 23, 0.95);
    border: 1px solid rgba(16, 185, 129, 0.16);
    border-radius: 16px;
    padding: 1.4rem 1.4rem;
    text-align: center;
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.06);
  }
  .metric-card:hover { border-color: #22c55e; box-shadow: 0 18px 32px rgba(16, 185, 129, 0.18); transform: translateY(-3px); }
  .metric-card .value {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.95rem;
    font-weight: 800;
    color: #A7F3D0;
    line-height: 1.05;
  }
  .metric-card .label {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.45rem;
  }
  .metric-card .sub { font-size: 0.78rem; color: #A7F3D0; margin-top: 0.2rem; }

  /* ── section title ── */
  .section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.06rem;
    font-weight: 700;
    color: #D1FAE5;
    margin: 0.5rem 0 1rem 0;
    padding-left: 0.8rem;
    border-left: 4px solid #10B981;
  }

  /* ── finding item ── */
  .finding {
    background: rgba(5, 14, 23, 0.96);
    border: 1px solid rgba(16, 185, 129, 0.14);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
    display: flex;
    gap: 0.9rem;
    align-items: flex-start;
    box-shadow: 0 12px 24px rgba(16, 185, 129, 0.08);
  }
  .finding .num {
    font-family: 'Orbitron', sans-serif;
    color: #10B981;
    background: rgba(16, 185, 129, 0.1);
    padding: 0.22rem 0.6rem;
    border-radius: 8px;
    font-weight: 700;
    font-size: 0.82rem;
    flex-shrink: 0;
  }
  .finding p { margin: 0; color: #E5E7EB; font-size: 0.92rem; line-height: 1.65; }

  /* ── info box ── */
  .info-box {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.08), rgba(5, 14, 23, 0.95));
    border-left: 3px solid #10B981;
    border-radius: 0 16px 16px 0;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 25px rgba(16, 185, 129, 0.08);
  }
  .info-box p { margin: 0; color: #D1FAE5; font-size: 0.92rem; line-height: 1.65; }

  .dialog-box {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.09), rgba(5, 14, 23, 0.96));
    border: 1px solid rgba(16, 185, 129, 0.28);
    border-radius: 18px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.12);
    animation: pulseGlow 6s ease-in-out infinite;
  }
  .dialog-box p { margin: 0; color: #D1FAE5; font-size: 0.93rem; line-height: 1.65; }
  @keyframes pulseGlow { 0%, 100% { box-shadow: 0 0 18px rgba(16, 185, 129, 0.08); } 50% { box-shadow: 0 0 28px rgba(16, 185, 129, 0.18); } }

  /* ── model rank cards ── */
  .model-rank-card {
    background: rgba(5, 14, 23, 0.95);
    border: 1px solid rgba(16, 185, 129, 0.14);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 8px 18px rgba(16, 185, 129, 0.08);
  }
  .model-rank-card.top { border-color: #10B981; background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(5, 14, 23, 0.94)); }
  .model-rank-card .model-name {
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    color: #D1FAE5;
  }
  .model-rank-card.top .model-name { color: #A7F3D0; }

  /* ── badge colors per model ── */
  .badge {
    display: inline-block;
    border-radius: 14px;
    padding: 0.25rem 0.75rem;
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
  }
  .badge-ma     { background: rgba(16, 185, 129, 0.12); color: #D9F99D; border:1px solid rgba(16, 185, 129, 0.28); }
  .badge-lr     { background: rgba(52, 211, 153, 0.12); color: #A7F3D0; border:1px solid rgba(52, 211, 153, 0.28); }
  .badge-arima  { background: rgba(16, 185, 129, 0.1); color: #A7F3D0; border:1px solid rgba(16, 185, 129, 0.2); }
  .badge-rf     { background: rgba(16, 185, 129, 0.18); color: #D1FAE5; border:1px solid rgba(16, 185, 129, 0.35); }
  .badge-lstm   { background: rgba(16, 185, 129, 0.08); color: #D1FAE5; border:1px solid rgba(16, 185, 129, 0.22); }

  /* ── plotly background transparent ── */
  .js-plotly-plot .plotly { background: transparent !important; }

  /* hide default elements */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Plotly theme defaults (Cool Mode) ────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#D1FAE5", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
)
X_AXIS_LAYOUT = dict(gridcolor="rgba(16, 185, 129, 0.12)", linecolor="#2F4F4F", tickcolor="#A7F3D0")
Y_AXIS_LAYOUT = dict(gridcolor="rgba(16, 185, 129, 0.12)", linecolor="#2F4F4F", tickcolor="#A7F3D0")

MODEL_COLORS = {
    "Moving Average": "#3B82F6", "Linear Regression": "#EF4444", 
    "ARIMA": "#8B5CF6", "Random Forest": "#10B981", "LSTM": "#F59E0B", "Actual": "#94A3B8"
}
POLAR_COLORS = {
    "Moving Average":    "rgba(59, 130, 246, 0.2)",
    "Linear Regression": "rgba(239, 68, 68, 0.2)",
    "ARIMA":             "rgba(139, 92, 246, 0.2)",
    "Random Forest":     "rgba(16, 185, 129, 0.2)",
    "LSTM":              "rgba(245, 158, 11, 0.2)",
}

# ── Data loader ────────────────────────────────────────────────────────────────
BASE = "webapp_outputs"

@st.cache_data
def load_json(path, default):
    p = f"{BASE}/{path}"
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return default

@st.cache_data
def load_csv(path, date_col=None):
    p = f"{BASE}/{path}"
    if os.path.exists(p):
        return pd.read_csv(p, parse_dates=[date_col] if date_col else False, index_col=0 if "heatmap" in path else None)
    return None

metrics = load_json("metrics/all_metrics.json", {
    "Moving Average":    {"MAE":1.4498,"RMSE":1.7202,"R2":-0.0047,"Model_KB":0.0,"Overall_Rank":5},
    "Linear Regression": {"MAE":0.6069,"RMSE":0.8226,"R2":0.7702,"Model_KB":0.9,"Overall_Rank":2},
    "ARIMA":             {"MAE":0.1646,"RMSE":0.2125,"R2":-0.0177,"Model_KB":1850.7,"Overall_Rank":3},
    "Random Forest":     {"MAE":0.4217,"RMSE":0.5546,"R2":0.8956,"Model_KB":48115.7,"Overall_Rank":1},
    "LSTM":              {"MAE":0.6696,"RMSE":0.9940,"R2":0.6638,"Model_KB":459.8,"Overall_Rank":4},
})
summary    = load_json("data/summary_stats.json", {"mean_power":2.30,"normal_pct":91.7,"loadshed_pct":5.2,"blackout_pct":3.0})
grid_cnt   = load_json("data/grid_status_counts.json", {"Normal":13759,"Load Shedding":786,"Blackout":455})
adf        = load_json("data/adf_test.json", {"ADF Statistic":-20.29,"p-value":0.0,"Critical 1%":-3.43,"Critical 5%":-2.86})

hourly_df  = load_csv("data/hourly_stats.csv")
pred_df    = load_csv("data/test_predictions.csv", date_col="datetime")
daily_df   = load_csv("data/daily_aggregated.csv", date_col="Datetime")
grid_imp   = load_csv("data/grid_prediction_impact.csv")
hm_dow     = load_csv("data/heatmap_dow.csv")
fi_df      = load_csv("data/feature_importances.csv")
lstm_hist  = load_csv("data/lstm_history.csv")

MODEL_NAMES =["Moving Average","Linear Regression","ARIMA","Random Forest","LSTM"]

@st.cache_resource
def load_ml_model(model_name):
    try:
        path = f"{BASE}/models/{model_name}"
        if os.path.exists(path):
            return joblib.load(path)
    except Exception:
        pass
    return None

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("logo.jpeg", width=110)
    st.markdown("""
    <div style="text-align: center; padding: 0.25rem 0 1rem 0; border-bottom: 1px solid rgba(16, 185, 129, 0.2); margin-bottom: 1.2rem;">
      <div class="sidebar-brand">SMARTMETER AKURE</div>
      <div class="sidebar-subtitle">FUTA Final Year Project</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",["Overview", "Data Explorer", "Model Results", "Model Comparison", "Mobile Deployment", "Live Predictor", "AI Assistant", "Key Findings"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:rgba(16, 185, 129, 0.32);margin:1.2rem 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:"Inter",sans-serif; font-size:0.75rem; color:#D1FAE5; padding:0 0.5rem; line-height:1.8;'>
      <div>📍 Akure, Nigeria</div>
      <div>📅 Jan 2024 – Sep 2025</div>
      <div>📊 15,000 hourly readings</div>
      <div>🏫 FUTA · John</div>
    </div>
    """, unsafe_allow_html=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: OVERVIEW                                           ║
# ╚═══════════════════════════════════════════════════════════╝
if page == "Overview":
    st.markdown("""
    <div class="page-header">
      <h1>Low-Complexity Smart Grid Intelligence</h1>
      <p>Akure smart meter forecasting with a slick green and black aesthetic.</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    col1, col2, col3, col4, col5 = st.columns(5)
    cards =[
        ("15,000", "Readings", "Jan '24 – Sep '25"),
        (f"{summary.get('mean_power',2.30):.2f} kWh", "Mean Power", "Per reading"),
        (f"{summary.get('normal_pct',91.7):.1f}%", "Grid Normal", "Stable supply"),
        (f"{summary.get('loadshed_pct',5.2):.1f}%", "Load Shedding", "Grid issue"),
        (f"{summary.get('blackout_pct',3.0):.1f}%", "Blackout Rate", "Grid failure"),
    ]
    for col, (val, lbl, sub) in zip([col1,col2,col3,col4,col5], cards):
        with col:
            st.markdown(f'<div class="metric-card"><div class="value">{val}</div><div class="label">{lbl}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown('<div class="section-title">Model Performance at a Glance</div>', unsafe_allow_html=True)
        names, maes, r2s, sizes, colors = [], [], [], [],[]
        for nm in MODEL_NAMES:
            m = metrics[nm]
            names.append(nm)
            maes.append(m["MAE"])
            r2s.append(m["R2"])
            sizes.append(max(m.get("Model_KB", 1), 1))
            colors.append(MODEL_COLORS[nm])

        fig = go.Figure()
        for i, nm in enumerate(names):
            fig.add_trace(go.Scatter(
                x=[maes[i]], y=[r2s[i]], mode="markers+text", name=nm, text=[nm], textposition="top center",
                textfont=dict(size=10, color=colors[i]),
                marker=dict(size=max(12, min(60, np.log1p(sizes[i]) * 8)), color=colors[i], opacity=0.85, line=dict(width=1.5, color="#FFFFFF")),
                hovertemplate=f"<b>{nm}</b><br>MAE: {maes[i]:.4f}<br>R²: {r2s[i]:.4f}<br>Size: {sizes[i]:.0f} KB<extra></extra>",
            ))
        fig.update_layout(**PLOT_LAYOUT, title=dict(text="MAE vs R² · bubble size ∝ model storage", font=dict(size=12, color="#64748B"), x=0), xaxis_title="MAE (lower is better)", yaxis_title="R² Score (higher is better)", height=320, showlegend=False)
        fig.update_xaxes(**X_AXIS_LAYOUT)
        fig.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Project Scope</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
          <p>This project evaluates <strong>five low-complexity forecasting algorithms</strong> on locally collected Nigerian smart meter data from Akure, identifying the best candidate for <strong>mobile deployment</strong> under resource-constrained conditions.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Winner Summary</div>', unsafe_allow_html=True)
        recs =[
            ("🏆", "Best Overall Accuracy", "Linear Regression", "badge-lr"),
            ("📱", "Best Mobile Deploy",    "Linear Regression", "badge-lr"),
            ("📊", "Best Baseline",         "Moving Average",    "badge-ma"),
            ("🔬", "Best for Research",     "LSTM",              "badge-lstm"),
        ]
        for icon, label, model, cls in recs:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.5rem; background:rgba(5, 14, 23, 0.96); padding:0.5rem 1rem; border-radius:12px; border:1px solid rgba(16, 185, 129, 0.16);">
              <span style="font-size:1.1rem">{icon}</span>
              <span style="color:#D1FAE5;font-size:0.85rem;font-weight:500;flex:1">{label}</span>
              <span class="badge {cls}">{model}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_x, col_y = st.columns([1, 2])

    with col_x:
        st.markdown('<div class="section-title">Grid Status Distribution</div>', unsafe_allow_html=True)
        clrs =["#10B981","#F59E0B","#EF4444"]
        fig2 = go.Figure(go.Pie(
            labels=list(grid_cnt.keys()), values=list(grid_cnt.values()), hole=0.6,
            marker=dict(colors=clrs, line=dict(color="#FFFFFF", width=2)), textinfo="percent+label", textfont=dict(size=10, color="#D1FAE5"),
            hovertemplate="<b>%{label}</b><br>%{value:,} readings (%{percent})<extra></extra>",
        ))
        fig2.update_layout(**PLOT_LAYOUT, height=260, showlegend=False, annotations=[dict(text="Grid<br>Status", x=0.5, y=0.5, font=dict(size=11, color="#64748B"), showarrow=False)])
        st.plotly_chart(fig2, use_container_width=True)

    with col_y:
        st.markdown('<div class="section-title">Daily Average Consumption Trend</div>', unsafe_allow_html=True)
        if daily_df is not None:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=daily_df["Datetime"], y=daily_df["mean"], fill="tozeroy", fillcolor="rgba(59, 130, 246, 0.1)", line=dict(color="#3B82F6", width=1.5), name="Daily Mean", hovertemplate="%{x|%b %d, %Y}<br>%{y:.3f} kWh<extra></extra>",
            ))
            fig3.update_layout(**PLOT_LAYOUT, height=260, showlegend=False, yaxis_title="kWh", xaxis_title="")
            fig3.update_xaxes(**X_AXIS_LAYOUT)
            fig3.update_yaxes(**Y_AXIS_LAYOUT)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.markdown('<div class="dialog-box"><p>Run the notebook to generate <strong>daily_aggregated.csv</strong> and unlock the live consumption trend.</p></div>', unsafe_allow_html=True)

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: DATA EXPLORER                                      ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Data Explorer":
    st.markdown("""
    <div class="page-header">
      <h1>🔍 Data Explorer</h1>
      <p>Exploratory analysis of the Akure smart meter dataset — 15,000 hourly readings, Jan 2024 – Sep 2025</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Hourly Patterns", "🌡️ Heatmap", "⚡ Grid Analysis", "📐 Statistics"])

    with tab1:
        st.markdown('<div class="section-title">Average Consumption by Hour of Day</div>', unsafe_allow_html=True)
        if hourly_df is not None:
            fig = go.Figure()
            if "mean" in hourly_df.columns:
                hr = hourly_df["Hour"] if "Hour" in hourly_df.columns else hourly_df.index
                fig.add_trace(go.Scatter(
                    x=hr, y=hourly_df["mean"], fill="tozeroy", fillcolor="rgba(59, 130, 246, 0.1)", line=dict(color="#3B82F6", width=2.5), name="Mean kWh",
                ))
                if "std" in hourly_df.columns:
                    upper, lower = hourly_df["mean"] + hourly_df["std"], hourly_df["mean"] - hourly_df["std"]
                    fig.add_trace(go.Scatter(x=list(hr)+list(hr)[::-1], y=list(upper)+list(lower)[::-1], fill="toself", fillcolor="rgba(59, 130, 246, 0.05)", line=dict(width=0), name="±1 std", showlegend=False))
            
            fig.update_layout(**PLOT_LAYOUT, xaxis_title="Hour of Day", yaxis_title="Power (kWh)", height=340)
            fig.update_xaxes(**X_AXIS_LAYOUT, tickvals=list(range(0,24,2)))
            fig.update_yaxes(**Y_AXIS_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="finding"><div class="num">01</div><p>Consumption follows a <strong>trimodal daily pattern</strong>: trough at 02:00–05:00, morning rise 06:00–08:00, midday dip, then evening peak at 18:00–21:00.</p></div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="finding"><div class="num">02</div><p>The evening peak is the highest-consumption window, driven by household cooking, lighting, and electronics use — consistent with Nigerian residential patterns.</p></div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="section-title">Consumption Heatmap — Day of Week × Hour</div>', unsafe_allow_html=True)
        if hm_dow is not None:
            try:
                fig = go.Figure(go.Heatmap(
                    z=hm_dow.values.astype(float), x=list(hm_dow.columns), y=list(hm_dow.index),
                    colorscale=[[0,"#F8FAFC"],[0.3,"#DBEAFE"],[0.6,"#3B82F6"],[1,"#1D4ED8"]],
                    hovertemplate="Hour %{x}:00 · %{y}<br>%{z:.3f} kWh<extra></extra>", colorbar=dict(tickfont=dict(color="#64748B"), title=dict(text="kWh",font=dict(color="#64748B"))),
                ))
                fig.update_layout(**PLOT_LAYOUT, height=350, xaxis_title="Hour of Day", yaxis_title="")
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.markdown('<div class="dialog-box"><p>Heatmap format mismatch — refresh the data or re-run preprocessing to restore the chart.</p></div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-title">Grid Status Analysis</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            clrs =["#10B981","#F59E0B","#EF4444"]
            total = sum(grid_cnt.values())
            fig = go.Figure(go.Bar(
                x=list(grid_cnt.keys()), y=list(grid_cnt.values()), marker=dict(color=clrs, line=dict(color="#FFFFFF", width=1)),
                text=[f"{v/total*100:.1f}%" for v in grid_cnt.values()], textposition="outside", textfont=dict(color="#D1FAE5", size=11), hovertemplate="%{x}<br>%{y:,} readings (%{text})<extra></extra>",
            ))
            fig.update_layout(**PLOT_LAYOUT, height=300, yaxis_title="Count", title=dict(text="Readings per Grid Status", font=dict(size=12,color="#64748B"),x=0))
            fig.update_xaxes(**X_AXIS_LAYOUT)
            fig.update_yaxes(**Y_AXIS_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            if grid_imp is not None:
                st.markdown('<div class="section-title" style="margin-top:0">Prediction Error by Grid Condition</div>', unsafe_allow_html=True)
                fig2 = go.Figure(go.Bar(
                    x=grid_imp.iloc[:,0] if len(grid_imp.columns)>0 else [], y=grid_imp["MAE"] if "MAE" in grid_imp.columns else [], marker_color=["#10B981","#F59E0B","#EF4444"], hovertemplate="%{x}<br>MAE: %{y:.4f}<extra></extra>",
                ))
                fig2.update_layout(**PLOT_LAYOUT, height=300, yaxis_title="MAE", title=dict(text="Random Forest MAE by Grid Status", font=dict(size=12,color="#64748B"),x=0))
                fig2.update_xaxes(**X_AXIS_LAYOUT)
                fig2.update_yaxes(**Y_AXIS_LAYOUT)
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.markdown('<div class="info-box"><p>Grid instability (load shedding + blackouts) introduces structural breaks that significantly inflate prediction error — a unique challenge for Nigerian deployments.</p></div>', unsafe_allow_html=True)

    with tab4:
        st.markdown('<div class="section-title">Stationarity Test — Augmented Dickey-Fuller</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            for k, v in[("ADF Statistic", f"{adf.get('ADF Statistic',-20.29):.4f}"), ("p-value", f"{adf.get('p-value',0.0):.6f}"), ("Critical 1%", f"{adf.get('Critical 1%',-3.43):.4f}"), ("Critical 5%", f"{adf.get('Critical 5%',-2.86):.4f}")]:
                st.markdown(f'<div style="display:flex;justify-content:space-between;padding:0.45rem 0.7rem;border-bottom:1px solid rgba(167, 243, 208, 0.18);"><span style="color:#94A3B8;font-family:\'Inter\',sans-serif;font-size:0.8rem">{k}</span><span style="color:#D1FAE5;font-family:\'Inter\',sans-serif;font-size:0.8rem;font-weight:600;">{v}</span></div>', unsafe_allow_html=True)
        with col2:
            verdict = "✅ STATIONARY" if adf.get("p-value",0) < 0.05 else "⚠️ NON-STATIONARY"
            color = "#10B981" if "✅" in verdict else "#F59E0B"
            st.markdown(f'<div style="background:linear-gradient(180deg, rgba(16, 185, 129, 0.08), rgba(5, 14, 23, 0.96));border:1px solid rgba(16, 185, 129, 0.24);border-radius:14px;padding:1.5rem;text-align:center;margin-top:1rem;"><div style="font-family:\'Orbitron\',sans-serif;font-size:1.4rem;font-weight:800;color:{color}">{verdict}</div><div style="color:#D1FAE5;font-size:0.82rem;margin-top:0.5rem">p-value = {adf.get("p-value",0.0):.6f} (threshold: 0.05)</div></div>', unsafe_allow_html=True)

        st.markdown("<br><div class='section-title'>Descriptive Statistics — Power_kWh</div>", unsafe_allow_html=True)
        stats = {"Count": "15,000", "Mean": "2.3014 kWh", "Std": "1.7207 kWh", "Min": "0.0000 kWh", "25%": "0.7920 kWh", "Median": "2.0510 kWh", "75%": "3.5242 kWh", "Max": "6.4210 kWh"}
        cols = st.columns(4)
        for i, (k,v) in enumerate(stats.items()):
            cols[i % 4].markdown(f'<div class="metric-card" style="margin-bottom:0.6rem"><div class="value" style="font-size:1.2rem">{v}</div><div class="label">{k}</div></div>', unsafe_allow_html=True)

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: MODEL RESULTS                                      ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Model Results":
    st.markdown("""
    <div class="page-header">
      <h1>🧠 Model Results</h1>
      <p>Per-model deep dive — predictions vs actuals, learning curves, and evaluation metrics</p>
    </div>
    """, unsafe_allow_html=True)

    model_choice = st.selectbox("Select Model", MODEL_NAMES, format_func=lambda x: f"{'🥇' if x=='Linear Regression' else '📈'} {x}")

    m = metrics[model_choice]
    c1, c2, c3, c4 = st.columns(4)
    for col, (k, v, sub) in zip([c1,c2,c3,c4], [("MAE", f"{m['MAE']:.4f}", "Mean Abs. Error"), ("RMSE", f"{m['RMSE']:.4f}", "Root Mean Sq. Error"), ("R²", f"{m['R2']:.4f}", "Coefficient of Det."), ("Size", f"{m['Model_KB']:.1f} KB", "Serialized model")]):
        col.markdown(f'<div class="metric-card"><div class="value">{v}</div><div class="label">{k}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if pred_df is not None:
        col_map = {"Moving Average":"moving_average", "Linear Regression":"linear_regression", "ARIMA":"arima", "Random Forest":"random_forest", "LSTM":"lstm"}
        pred_col = col_map.get(model_choice)
        sample = pred_df.dropna(subset=["actual"] + ([pred_col] if pred_col in pred_df.columns else[])).head(500)

        st.markdown(f'<div class="section-title">{model_choice} — Predictions vs Actual (first 500 test points)</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sample["datetime"], y=sample["actual"], line=dict(color=MODEL_COLORS["Actual"], width=1.5), name="Actual", opacity=0.7, hovertemplate="%{x|%b %d %H:%M}<br>Actual: %{y:.3f} kWh<extra></extra>"))
        if pred_col and pred_col in sample.columns:
            fig.add_trace(go.Scatter(x=sample["datetime"], y=sample[pred_col], line=dict(color=MODEL_COLORS[model_choice], width=2), name=model_choice, hovertemplate="%{x|%b %d %H:%M}<br>Pred: %{y:.3f} kWh<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, height=360, yaxis_title="Power (kWh)")
        fig.update_xaxes(**X_AXIS_LAYOUT)
        fig.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        if pred_col and pred_col in pred_df.columns:
            resid = (pred_df["actual"] - pred_df[pred_col]).dropna().head(500)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=list(range(len(resid))), y=resid, fill="tozeroy", fillcolor="rgba(239, 68, 68, 0.1)", line=dict(color=MODEL_COLORS[model_choice], width=1), name="Residual", hovertemplate="t=%{x}<br>Residual: %{y:.4f}<extra></extra>"))
            fig2.add_hline(y=0, line=dict(color="#64748B", dash="dash", width=1.5))
            fig2.update_layout(**PLOT_LAYOUT, height=200, yaxis_title="Residual (kWh)", title=dict(text="Prediction Residuals", font=dict(size=12,color="#64748B"),x=0))
            fig2.update_xaxes(**X_AXIS_LAYOUT)
            fig2.update_yaxes(**Y_AXIS_LAYOUT)
            st.plotly_chart(fig2, use_container_width=True)

    if model_choice == "LSTM" and lstm_hist is not None:
        st.markdown('<div class="section-title">LSTM Training History</div>', unsafe_allow_html=True)
        fig3 = make_subplots(rows=1, cols=2, subplot_titles=["Loss (Huber)", "MAE"])
        if "loss" in lstm_hist.columns: fig3.add_trace(go.Scatter(x=lstm_hist.index+1, y=lstm_hist["loss"], line=dict(color="#F59E0B",width=2), name="Train Loss"), row=1, col=1)
        if "val_loss" in lstm_hist.columns: fig3.add_trace(go.Scatter(x=lstm_hist.index+1, y=lstm_hist["val_loss"], line=dict(color="#D97706",width=1.5,dash="dash"), name="Val Loss"), row=1, col=1)
        if "mae" in lstm_hist.columns: fig3.add_trace(go.Scatter(x=lstm_hist.index+1, y=lstm_hist["mae"], line=dict(color="#3B82F6",width=2), name="Train MAE"), row=1, col=2)
        if "val_mae" in lstm_hist.columns: fig3.add_trace(go.Scatter(x=lstm_hist.index+1, y=lstm_hist["val_mae"], line=dict(color="#1D4ED8",width=1.5,dash="dash"), name="Val MAE"), row=1, col=2)
        fig3.update_layout(**PLOT_LAYOUT, height=280, xaxis_title="Epoch", xaxis2_title="Epoch")
        fig3.update_xaxes(**X_AXIS_LAYOUT)
        fig3.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)

    if model_choice in ("Random Forest", "Linear Regression") and fi_df is not None:
        st.markdown(f'<div class="section-title">Feature Importance — {model_choice}</div>', unsafe_allow_html=True)
        col = "rf_importance" if model_choice == "Random Forest" else "lr_coef"
        if col in fi_df.columns:
            top = fi_df.nlargest(12, col)
            fig4 = go.Figure(go.Bar(x=top[col], y=top["feature"], orientation="h", marker=dict(color=MODEL_COLORS[model_choice], opacity=0.85), hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>"))
            fig4.update_layout(**PLOT_LAYOUT, height=320, xaxis_title="Importance")
            fig4.update_xaxes(**X_AXIS_LAYOUT)
            fig4.update_yaxes(**Y_AXIS_LAYOUT, categoryorder="total ascending")
            st.plotly_chart(fig4, use_container_width=True)

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: MODEL COMPARISON                                   ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Model Comparison":
    st.markdown("""
    <div class="page-header">
      <h1>📊 Model Comparison</h1>
      <p>Head-to-head evaluation across MAE, RMSE, R², and model storage size</p>
    </div>
    """, unsafe_allow_html=True)

    maes, rmses, r2s, clrs = [metrics[n]["MAE"] for n in MODEL_NAMES], [metrics[n]["RMSE"] for n in MODEL_NAMES], [metrics[n]["R2"] for n in MODEL_NAMES],[MODEL_COLORS[n] for n in MODEL_NAMES]

    tab1, tab2, tab3 = st.tabs(["📉 Error Metrics", "📐 R² & Ranking", "📦 Size vs Accuracy"])

    with tab1:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean Absolute Error (MAE)", "Root Mean Squared Error (RMSE)"])
        fig.add_trace(go.Bar(x=MODEL_NAMES, y=maes, marker=dict(color=clrs, opacity=0.9), text=[f"{v:.4f}" for v in maes], textposition="outside", textfont=dict(size=10,color="#D1FAE5"), hovertemplate="%{x}<br>MAE: %{y:.4f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Bar(x=MODEL_NAMES, y=rmses, marker=dict(color=clrs, opacity=0.9), text=[f"{v:.4f}" for v in rmses], textposition="outside", textfont=dict(size=10,color="#D1FAE5"), hovertemplate="%{x}<br>RMSE: %{y:.4f}<extra></extra>"), row=1, col=2)
        fig.update_layout(**PLOT_LAYOUT, height=360, showlegend=False)
        fig.update_xaxes(**X_AXIS_LAYOUT, tickangle=-20)
        fig.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="info-box"><p><strong>ARIMA</strong> achieves the lowest raw MAE and RMSE, but has a negative R² indicating it fails to capture variance structure beyond local auto-correlation. Its large serialized size also makes it unsuitable for mobile.</p></div>', unsafe_allow_html=True)

    with tab2:
        fig2 = go.Figure(go.Bar(x=MODEL_NAMES, y=r2s, marker=dict(color=[("#10B981" if v>0.8 else "#F59E0B" if v>0.5 else "#EF4444") for v in r2s], opacity=0.9), text=[f"{v:.4f}" for v in r2s], textposition="outside", textfont=dict(size=11,color="#D1FAE5"), hovertemplate="%{x}<br>R²: %{y:.4f}<extra></extra>"))
        fig2.add_hline(y=0, line=dict(color="#94A3B8", dash="dash", width=1))
        fig2.add_hline(y=0.8, line=dict(color="#10B981", dash="dot", width=1.5), annotation_text="R²=0.8 threshold", annotation_position="right", annotation_font=dict(color="#10B981", size=10))
        fig2.update_layout(**PLOT_LAYOUT, height=340, yaxis_title="R² Score", title=dict(text="R² Score by Model (positive = variance explained)", font=dict(size=12,color="#64748B"),x=0))
        fig2.update_xaxes(**X_AXIS_LAYOUT)
        fig2.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<div class="section-title">Overall Rankings</div>', unsafe_allow_html=True)
        ranks = sorted([(n, metrics[n].get("Overall_Rank",99)) for n in MODEL_NAMES], key=lambda x: x[1])
        for i, (nm, rk) in enumerate(ranks):
            m = metrics[nm]
            st.markdown(f'<div class="model-rank-card {"top" if i==0 else ""}"><div style="display:flex;justify-content:space-between;align-items:center"><div><span style="font-size:1.1rem">{"🥇🥈🥉4️⃣5️⃣"[i]}</span><span class="model-name" style="margin-left:0.5rem">{nm}</span></div><div style="text-align:right"><span style="color:#64748B;font-family:\'DM Mono\',monospace;font-size:0.75rem">MAE {m["MAE"]:.4f} · R² {m["R2"]:.4f} · {m["Model_KB"]:.0f} KB</span></div></div></div>', unsafe_allow_html=True)

    with tab3:
        fig3 = go.Figure()
        for nm in MODEL_NAMES:
            m = metrics[nm]
            fig3.add_trace(go.Scatter(x=[m["Model_KB"]], y=[m["MAE"]], mode="markers+text", name=nm, text=[nm], textposition="top center", textfont=dict(size=10, color=MODEL_COLORS[nm]), marker=dict(size=18, color=MODEL_COLORS[nm], symbol="circle", line=dict(width=1.5, color="#FFFFFF")), hovertemplate=f"<b>{nm}</b><br>Size: %{{x:.0f}} KB<br>MAE: %{{y:.4f}}<extra></extra>"))
        fig3.update_layout(**PLOT_LAYOUT, height=380, yaxis_title="MAE (lower is better)", showlegend=False, title=dict(text="Storage Size vs Prediction Error (ideal: bottom-left)", font=dict(size=12,color="#64748B"),x=0))
        fig3.update_xaxes(**X_AXIS_LAYOUT, type="log", title="Model Size (KB) — log scale")
        fig3.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: MOBILE DEPLOYMENT                                  ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Mobile Deployment":
    st.markdown("""
    <div class="page-header">
      <h1>📱 Mobile Deployment Analysis</h1>
      <p>Evaluating model suitability for resource-constrained Nigerian mobile environments</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="info-box"><p>Mobile deployment in Nigeria requires balancing prediction accuracy with model size and inference speed. Smartphones typical of mid-range consumers have limited storage. This analysis scores each model across accuracy, compactness, and practical deployability.</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-title">Mobile Scoring Breakdown</div>', unsafe_allow_html=True)
        categories =["Accuracy","Compactness","R² Quality","Overall"]
        radar_data = {"Moving Average":[1,5,1,3], "Linear Regression":[4,5,4,5], "ARIMA":[3,3,1,2], "Random Forest":[5,1,5,2], "LSTM":[3,4,3,3]}
        fig = go.Figure()
        for nm, vals in radar_data.items():
            fig.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=categories+[categories[0]], fill="toself", fillcolor=POLAR_COLORS[nm], line=dict(color=MODEL_COLORS[nm], width=1.8), name=nm, hovertemplate=f"<b>{nm}</b><br>%{{theta}}: %{{r}}/5<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0,5], tickfont=dict(color="#A7F3D0",size=9), gridcolor="#2F4F4F", linecolor="#2F4F4F"), angularaxis=dict(tickfont=dict(color="#A7F3D0",size=10), linecolor="#2F4F4F", gridcolor="#2F4F4F")), height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Size Comparison</div>', unsafe_allow_html=True)
        fig2 = go.Figure(go.Bar(x=[metrics[n]["Model_KB"] for n in MODEL_NAMES], y=MODEL_NAMES, orientation="h", marker=dict(color=[MODEL_COLORS[n] for n in MODEL_NAMES], opacity=0.85), text=[f"{metrics[n]['Model_KB']:.0f} KB" for n in MODEL_NAMES], textposition="outside", textfont=dict(size=10,color="#D1FAE5"), hovertemplate="%{y}<br>%{x:.0f} KB<extra></extra>"))
        fig2.update_layout(**PLOT_LAYOUT, height=280, showlegend=False)
        fig2.update_xaxes(**X_AXIS_LAYOUT, type="log", title="Size (KB) — log scale")
        fig2.update_yaxes(**Y_AXIS_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<div style="background:rgba(5, 14, 23, 0.96);border:1px solid rgba(16, 185, 129, 0.24);border-radius:14px;padding:1.4rem;margin-top:0.5rem;box-shadow:0 12px 28px rgba(16, 185, 129, 0.08)">\n          <div style="font-family:\'Orbitron\',sans-serif;font-weight:700;color:#D1FAE5;margin-bottom:0.7rem">📱 Deployment Verdict</div>\n          <div style="margin-bottom:0.4rem"><span class="badge badge-lr">Linear Regression</span> <span style="color:#A7F3D0;font-size:0.8rem;font-weight:600"> ← Recommended</span></div>\n          <div style="color:#94A3B8;font-size:0.8rem;margin-top:0.5rem;line-height:1.6">0.9 KB serialized · no runtime deps · fast inference · R²=0.77 · interpretable coefficients</div>\n        </div>', unsafe_allow_html=True)

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: LIVE PREDICTOR                                     ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Live Predictor":
    st.markdown("""
    <div class="page-header">
      <h1>🔮 Live Predictor</h1>
      <p>Test the deployed Linear Regression model with dynamic inputs.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1])
    
    with c1:
        st.markdown('<div class="section-title">Input Parameters</div>', unsafe_allow_html=True)
        
        with st.container(border=True):
            date_col, time_col = st.columns(2)
            pred_date = date_col.date_input("Date", datetime.date.today())
            pred_time = time_col.time_input("Time", datetime.time(19, 0)) # Default to peak
            
            grid_col, volt_col = st.columns(2)
            grid_status = grid_col.selectbox("Grid Status",["Normal", "Load Shedding", "Blackout"])
            voltage = volt_col.number_input("Voltage (V)", value=220.0)

        st.markdown("<p style='font-weight:600; color:#D1FAE5; margin-top:1rem;'>Historical Lags (kWh)</p>", unsafe_allow_html=True)
        with st.container(border=True):
            r1, r2, r3, r4 = st.columns(4)
            l1 = r1.number_input("1h ago", value=1.5, step=0.1)
            l2 = r2.number_input("2h ago", value=1.4, step=0.1)
            l3 = r3.number_input("3h ago", value=1.3, step=0.1)
            l6 = r4.number_input("6h ago", value=1.0, step=0.1)
            
            r5, r6, r7, r8 = st.columns(4)
            l12 = r5.number_input("12h ago", value=2.5, step=0.1)
            l24 = r6.number_input("Yesterday", value=3.5, step=0.1)
            l48 = r7.number_input("2 days ago", value=3.2, step=0.1)
            l168 = r8.number_input("Last week", value=3.6, step=0.1)

        predict_btn = st.button("Generate Prediction", type="primary", use_container_width=True)

    with c2:
        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        
        if predict_btn:
            # Package Lags
            lags_dict = {
                '1h': l1, '2h': l2, '3h': l3, '6h': l6,
                '12h': l12, '24h': l24, '48h': l48, '168h': l168
            }
            
            # Load assets
            lr_model = load_ml_model("linear_regression.pkl")
            scaler_X = load_ml_model("scaler_X.pkl")
            scaler_y = load_ml_model("scaler_y.pkl")
            
            if not lr_model:
                st.error("Linear Regression model (`linear_regression.pkl`) not found in `webapp_outputs/models/`.")
            else:
                try:
                    # 1. Preprocess inputs using our dedicated file
                    input_df = prepare_live_features(pred_date, pred_time, grid_status, voltage, lags_dict)
                    
                    # 2. Scale features if scaler exists
                    if scaler_X:
                        # Some versions of scikit-learn throw warnings if feature names don't match perfectly,
                        # but input_df columns match our preprocess.py FEATURE_COLS
                        input_ready = scaler_X.transform(input_df)
                    else:
                        input_ready = input_df
                        
                    # 3. Predict
                    pred_raw = lr_model.predict(input_ready)
                    
                    # 4. Inverse transform if y-scaler exists
                    if scaler_y:
                        pred_actual = scaler_y.inverse_transform(pred_raw.reshape(-1, 1))[0][0]
                    else:
                        pred_actual = pred_raw[0]
                        
                    pred_actual = max(0, pred_actual) # Cap negative values
                    
                    st.markdown('<div class="dialog-box"><p><strong>Feature mapping and prediction successful!</strong></p></div>', unsafe_allow_html=True)
                    st.markdown(f"""
                    <div style="background: linear-gradient(180deg, rgba(16, 185, 129, 0.12), rgba(3, 9, 15, 0.98)); border:1px solid rgba(16, 185, 129, 0.24); border-radius:18px; padding:2.2rem 1rem; text-align:center; box-shadow:0 15px 36px rgba(16, 185, 129, 0.16)">
                      <div style="color:#A7F3D0; font-family:'Orbitron',sans-serif; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.12em;">Predicted Consumption</div>
                      <div style="font-family:'Orbitron',sans-serif; font-size:3.6rem; font-weight:900; color:#D1FAE5; margin:0.5rem 0; line-height:1">{pred_actual:.3f} <span style="font-size:1.4rem; color:#94A3B8">kWh</span></div>
                      <div style="color:#94A3B8; font-size:0.9rem;">Model: Linear Regression</div>
                    </div>""", unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"**Error during prediction:** {e}")
        else:
            st.info("Adjust the parameters on the left and click **Generate Prediction**.")

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: AI ASSISTANT                                       ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "AI Assistant":
    st.markdown("""
    <div class="page-header">
      <h1>🤖 AI Project Assistant</h1>
      <p>Powered by Groq Llama 3 — Ask questions about this Final Year Project, methodologies, or smart grid technology.</p>
    </div>
    """, unsafe_allow_html=True)

    if not GROQ_AVAILABLE:
        st.error("The `groq` library is not installed. Please run `pip install groq` to enable.")
    else:
        # Fetch from environment
        api_key = os.getenv("GROQ_API_KEY")
        
        if not api_key:
            st.warning("⚠️ `GROQ_API_KEY` not found in `.env` file. Please create a `.env` file in your root directory with your key.")
            api_key = st.text_input("Temporary Groq API Key Input:", type="password", help="Enter a temporary key here if you don't have a .env file yet.")
            
        if api_key:
            client = Groq(api_key=api_key)
            
            # Init chat
            if "messages" not in st.session_state:
                st.session_state.messages =[
                    {"role": "system", "content": "You are an academic AI assistant answering questions about John's Final Year Project at the Federal University of Technology Akure (FUTA). The project evaluates low-complexity models (Linear Regression, Random Forest, Moving Average, ARIMA, LSTM) for predicting electricity consumption in Nigeria, a country with load shedding. Linear regression won due to tiny size (0.9 KB) and good accuracy. Keep answers academic, concise, and professional."}
                ]

            for msg in st.session_state.messages:
                if msg["role"] != "system":
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            if prompt := st.chat_input("Ask about the models, grid challenges, or findings..."):
                st.chat_message("user").markdown(prompt)
                st.session_state.messages.append({"role": "user", "content": prompt})

                with st.chat_message("assistant"):
                    ph = st.empty()
                    try:
                        resp = client.chat.completions.create(
                            model="llama-3.1-8b-instant", 
                            messages=st.session_state.messages,
                        )
                        result = resp.choices[0].message.content
                        ph.markdown(result)
                        st.session_state.messages.append({"role": "assistant", "content": result})
                    except Exception as e:
                        st.error(f"Error connecting to Groq API: {e}")

# ╔═══════════════════════════════════════════════════════════╗
# ║  PAGE: KEY FINDINGS                                       ║
# ╚═══════════════════════════════════════════════════════════╝
elif page == "Key Findings":
    st.markdown("""
    <div class="page-header">
      <h1>📋 Key Findings & Conclusions</h1>
      <p>Academic summary — research contributions, model conclusions, and recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Research Findings</div>', unsafe_allow_html=True)
        findings =[
            ("01", "Electricity consumption in Akure follows a <strong>trimodal daily pattern</strong>: deep trough at 02:00–05:00, morning activity peak, midday dip, then the dominant evening peak at 18:00–21:00."),
            ("02", "Nigerian <strong>grid instability</strong> (Load Shedding + Blackouts ≈ 8.3% of readings) introduces structural breaks that significantly inflate model prediction error."),
            ("03", "<strong>Lag features</strong> — particularly Lag_24h (yesterday) and Lag_168h (last week) — are the strongest predictors, reflecting strong diurnal and weekly seasonality."),
            ("04", "<strong>Linear Regression</strong> achieves the best overall rank (R²=0.77, MAE=0.61), outperforming the more complex LSTM (R²=0.66) and being near-zero in storage (0.9 KB)."),
            ("05", "Weekend consumption is measurably <strong>lower than weekday</strong>, suggesting a mix of residential and commercial occupancy patterns."),
        ]
        for num, text in findings:
            st.markdown(f'<div class="finding"><div class="num">{num}</div><p>{text}</p></div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-title">Model Conclusions</div>', unsafe_allow_html=True)
        conclusions =[
            ("Moving Average", "badge-ma", "Useful as an interpretable baseline. Negative R² confirms it cannot model variance structure; only captures level."),
            ("Linear Regression", "badge-lr", "Best balance of accuracy and simplicity. Strong R²=0.77, smallest deployable size (0.9 KB), fast inference."),
            ("ARIMA", "badge-arima", "Lowest raw MAE/RMSE but negative R² reveals it is fitting local autocorrelation without capturing variance. Non-deployable on mobile."),
            ("Random Forest", "badge-rf", "Highest R²=0.90 and strong MAE=0.42. Best accuracy overall. However, 48 MB serialized size rules it out for direct mobile deployment."),
            ("LSTM", "badge-lstm", "Deep learning benchmark. R²=0.66 — underperforms simpler models on this dataset. Requires TFLite conversion for mobile."),
        ]
        for nm, cls, text in conclusions:
            st.markdown(f'<div class="model-rank-card"><span class="badge {cls}">{nm}</span><p style="color:#D1FAE5;font-size:0.83rem;margin-top:0.5rem;line-height:1.55">{text}</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Final Recommendations</div>', unsafe_allow_html=True)
    col_a, col_b, col_c, col_d = st.columns(4)
    recs =[
        ("🏆", "#B45309", "Best Overall Accuracy", "Linear Regression", "R²=0.77, MAE=0.61"),
        ("📱", "#2563EB", "Best Mobile Deploy", "Linear Regression", "0.9 KB, no deps, fast"),
        ("📊", "#1D4ED8", "Best Baseline", "Moving Average", "Interpretable, zero-cost"),
        ("🔬", "#EA580C", "Best for Research", "LSTM", "Deep learning benchmark"),
    ]
    for col, (icon, color, label, model, note) in zip([col_a,col_b,col_c,col_d], recs):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="text-align:left">
              <div style="font-size:1.5rem">{icon}</div>
              <div style="font-family:'Inter',sans-serif;font-size:0.65rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;margin-top:0.5rem">{label}</div>
              <div style="font-family:'Orbitron',sans-serif;font-size:1rem;font-weight:700;color:{color};margin-top:0.2rem">{model}</div>
              <div style="font-size:0.75rem;color:#D1FAE5;margin-top:0.2rem">{note}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background:linear-gradient(180deg, rgba(5, 14, 23, 0.94), rgba(2, 8, 12, 0.98));border:1px solid rgba(16, 185, 129, 0.22);border-radius:16px;padding:1.8rem 2rem;text-align:center;box-shadow:0 14px 32px rgba(16, 185, 129, 0.10)">
      <div style="font-family:'Orbitron',sans-serif;font-size:1.1rem;font-weight:700;color:#D1FAE5;margin-bottom:0.5rem">
        Low-Complexity Models for Smart Electricity Consumption Prediction Using Smart Meter Data
      </div>
      <div style="color:#A7F3D0;font-size:0.85rem">
        Federal University of Technology Akure (FUTA) · Final Year Project · John · Akure, Nigeria
      </div>
      <div style="color:#94A3B8;font-family:'Inter',sans-serif;font-size:0.72rem;margin-top:0.7rem">
        Dataset: Jan 2024 – Sep 2025 · 15,000 readings · 5 models evaluated · Best: Linear Regression
      </div>
    </div>
    """, unsafe_allow_html=True)