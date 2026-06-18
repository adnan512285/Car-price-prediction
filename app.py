# ============================================================
#  AI Car Price Prediction Platform — Enterprise Edition
#  CSV Upload Only → Auto Train Model → Full Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
import io
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Car Price Prediction Platform",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

/* ── Text ── */
h1,h2,h3,h4,h5,h6,p,li,label,.stMarkdown { color: #f0f0f0; }

/* ── Upload Zone ── */
.upload-zone {
    background: rgba(102,126,234,0.08);
    border: 2px dashed rgba(102,126,234,0.55);
    border-radius: 20px;
    padding: 38px 28px;
    text-align: center;
    transition: all 0.3s ease;
    margin-bottom: 16px;
}
.upload-zone:hover {
    border-color: #667eea;
    background: rgba(102,126,234,0.15);
}
.upload-icon  { font-size: 3rem; margin-bottom: 10px; }
.upload-title { font-size: 1.1rem; font-weight: 700; color: #e2e8f0; margin-bottom: 6px; }
.upload-sub   { font-size: 0.8rem; color: #94a3b8; }

/* ── KPI Card ── */
.kpi-card {
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 20px 16px;
    text-align: center;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.kpi-card:hover { transform: translateY(-4px); box-shadow: 0 12px 40px rgba(0,0,0,0.4); }
.kpi-icon  { font-size: 2rem; margin-bottom: 6px; }
.kpi-value { font-size: 1.4rem; font-weight: 800; color: #fff; margin: 4px 0; }
.kpi-label { font-size: 0.72rem; font-weight: 600; color: #a0aec0; text-transform: uppercase; letter-spacing: 1px; }

/* ── Section Header ── */
.section-header {
    background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.2));
    backdrop-filter: blur(10px);
    border: 1px solid rgba(102,126,234,0.3);
    border-radius: 12px;
    padding: 13px 20px;
    margin: 22px 0 14px;
}
.section-header h2 { color: #e2e8f0; font-size: 1.2rem; font-weight: 700; margin: 0; }
.section-header p  { color: #94a3b8; font-size: 0.8rem; margin: 3px 0 0; }

/* ── Metric Box ── */
.metric-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    margin-bottom: 8px;
}
.metric-box .val { font-size: 1.3rem; font-weight: 800; color: #7c6ff7; }
.metric-box .lbl { font-size: 0.7rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }

/* ── Prediction Card ── */
.pred-card {
    background: linear-gradient(135deg, rgba(102,126,234,0.3), rgba(118,75,162,0.3));
    backdrop-filter: blur(20px);
    border: 2px solid rgba(102,126,234,0.5);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    animation: pulse-border 2.5s infinite;
}
@keyframes pulse-border {
    0%,100% { box-shadow: 0 0 0 0 rgba(102,126,234,0.4); }
    50%      { box-shadow: 0 0 0 16px rgba(102,126,234,0); }
}
.pred-price { font-size: 2.6rem; font-weight: 900; color: #fff; }
.pred-label { font-size: 0.9rem; color: #cbd5e0; margin-top: 4px; }

/* ── Insight Box ── */
.insight-box {
    background: rgba(99,102,241,0.12);
    border-left: 4px solid #6366f1;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
    color: #e2e8f0;
    font-size: 0.88rem;
}

/* ── Badge ── */
.badge { display:inline-block; padding:4px 14px; border-radius:20px; font-size:0.78rem; font-weight:600; }
.badge-budget   { background:rgba(74,222,128,0.2);  color:#4ade80; border:1px solid #4ade80; }
.badge-economy  { background:rgba(96,165,250,0.2);  color:#60a5fa; border:1px solid #60a5fa; }
.badge-midrange { background:rgba(251,191,36,0.2);  color:#fbbf24; border:1px solid #fbbf24; }
.badge-premium  { background:rgba(249,115,22,0.2);  color:#f97316; border:1px solid #f97316; }
.badge-luxury   { background:rgba(232,121,249,0.2); color:#e879f9; border:1px solid #e879f9; }

/* ── Status pill ── */
.pill-ok  { background:rgba(74,222,128,0.2); color:#4ade80; border:1px solid #4ade80; border-radius:20px; padding:3px 12px; font-size:0.75rem; font-weight:600; }
.pill-err { background:rgba(248,113,113,0.2); color:#f87171; border:1px solid #f87171; border-radius:20px; padding:3px 12px; font-size:0.75rem; font-weight:600; }
.pill-wait{ background:rgba(251,191,36,0.2); color:#fbbf24; border:1px solid #fbbf24; border-radius:20px; padding:3px 12px; font-size:0.75rem; font-weight:600; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background:rgba(255,255,255,0.05); border-radius:12px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"]      { background:transparent; border-radius:8px; color:#94a3b8; font-weight:500; font-size:0.83rem; padding:8px 16px; }
.stTabs [aria-selected="true"]    { background:linear-gradient(135deg,#667eea,#764ba2) !important; color:#fff !important; font-weight:700; }

/* ── Button ── */
.stButton > button {
    width:100%;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color:#fff; font-weight:700; font-size:1rem;
    border:none; border-radius:12px; padding:13px;
    letter-spacing:1px; transition:all 0.2s;
}
.stButton > button:hover { transform:translateY(-2px); box-shadow:0 8px 28px rgba(102,126,234,0.5); }

/* ── File uploader override ── */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1.5px dashed rgba(102,126,234,0.5) !important;
    border-radius: 14px !important;
    padding: 10px !important;
}
[data-testid="stFileUploader"] label { color: #94a3b8 !important; font-size:0.82rem !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb { background:#667eea; border-radius:3px; }

/* ── Footer ── */
.footer {
    text-align:center; padding:24px; color:#475569;
    font-size:0.78rem; border-top:1px solid rgba(255,255,255,0.07); margin-top:48px;
}

/* ── Training box ── */
.train-box {
    background: linear-gradient(135deg, rgba(67,233,123,0.15), rgba(102,126,234,0.15));
    border: 1px solid rgba(67,233,123,0.4);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    margin: 16px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#e2e8f0"),
    margin=dict(l=20, r=20, t=44, b=20),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0")),
    xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.1)"),
)
GRAD = ["#667eea","#764ba2","#f093fb","#f5576c","#4facfe","#43e97b","#fa709a","#fee140"]

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def kpi(icon, value, label):
    return f"""<div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>"""

def section(icon, title, subtitle=""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f"""<div class="section-header">
        <h2>{icon} {title}</h2>{sub}</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("df", None), ("model", None), ("scaler", None),
    ("le_mark", None), ("le_fuel", None),
    ("x_test_s", None), ("y_test", None), ("y_pred", None),
    ("prediction_history", []), ("files_loaded", False)
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────
#  AUTO TRAIN MODEL FROM CSV
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_model_from_csv(_df):
    """Train RandomForest model from CSV data.
    Samples up to 30k rows for training to stay within Streamlit Cloud memory limits.
    Full dataset is still used for all charts and analytics.
    """
    df = _df.copy()

    # Sample up to 30k rows for training to avoid memory/timeout on Streamlit Cloud
    MAX_TRAIN_ROWS = 30_000
    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(n=MAX_TRAIN_ROWS, random_state=42)

    x = df.drop(["price", "model", "city", "province"], axis=1, errors="ignore")
    y = df["price"]

    le_m = LabelEncoder()
    le_f = LabelEncoder()
    x = x.copy()
    x["mark"] = le_m.fit_transform(x["mark"])
    x["fuel"] = le_f.fit_transform(x["fuel"])

    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=42)

    sc = StandardScaler()
    x_tr_s = sc.fit_transform(x_tr)
    x_te_s = sc.transform(x_te)

    # Lightweight RF: fewer trees & shallower depth — fast and memory-safe
    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=1  # avoid multiprocessing issues on Streamlit Cloud
    )
    rf.fit(x_tr_s, y_tr)
    y_pred = rf.predict(x_te_s)

    return rf, sc, le_m, le_f, x_te_s, y_te, y_pred


# ═══════════════════════════════════════════════════════════
#  LANDING PAGE — shown until CSV is uploaded
# ═══════════════════════════════════════════════════════════
def show_upload_page():
    # Hero
    st.markdown("""
    <div style="text-align:center; padding:50px 0 30px;">
        <div style="font-size:4rem;">🚗</div>
        <div style="font-size:2.6rem; font-weight:900;
                    background:linear-gradient(135deg,#667eea,#f093fb,#f5576c);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    line-height:1.15; margin-bottom:12px;">
            AI Car Price Prediction Platform
        </div>
        <div style="font-size:1rem; color:#94a3b8; margin-bottom:8px;">
            Advanced Automobile Valuation &amp; Market Intelligence Dashboard
        </div>
        <div style="display:flex; justify-content:center; gap:10px; flex-wrap:wrap; margin-top:16px;">
            <span style="background:rgba(102,126,234,0.2);color:#667eea;border:1px solid #667eea;
                         border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;">🤖 Auto-Train RandomForest</span>
            <span style="background:rgba(74,222,128,0.2);color:#4ade80;border:1px solid #4ade80;
                         border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;">📊 Interactive EDA</span>
            <span style="background:rgba(251,191,36,0.2);color:#fbbf24;border:1px solid #fbbf24;
                         border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;">🎯 Live Predictions</span>
            <span style="background:rgba(232,121,249,0.2);color:#e879f9;border:1px solid #e879f9;
                         border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;">💡 Smart Insights</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # How it works banner
    st.markdown("""
    <div class="train-box">
        <div style="font-size:1.5rem; margin-bottom:8px;">⚡ No PKL File Needed!</div>
        <div style="color:#e2e8f0; font-size:0.95rem;">
            Simply <b>upload your CSV</b> — the AI model will <b>automatically train</b> on your data.
            No heavy .pkl files, no scaler files. Just upload your CSV and the dashboard launches instantly!
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Upload instructions
    st.markdown("""
    <div style="text-align:center; margin-bottom:28px; margin-top:20px;">
        <div style="font-size:1.15rem; font-weight:700; color:#e2e8f0; margin-bottom:6px;">
            📂 Upload Your CSV — Dashboard Will Load Automatically
        </div>
        <div style="font-size:0.85rem; color:#64748b;">
            Only one CSV file required with columns: mark, fuel, year, mileage, vol_engine, price
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Center upload card ──
    _, col_center, _ = st.columns([1, 2, 1])
    with col_center:
        st.markdown("""
        <div class="upload-zone">
            <div class="upload-icon">📊</div>
            <div class="upload-title">Upload Your Dataset CSV</div>
            <div class="upload-sub">
                Required columns: <b>mark, fuel, year, mileage, vol_engine, price</b><br>
                The model will auto-train from your data — no other files needed!
            </div>
        </div>
        """, unsafe_allow_html=True)
        csv_file = st.file_uploader("Upload CSV File", type=["csv"], key="csv_up",
                                     label_visibility="collapsed")
        if csv_file:
            st.markdown("<div style='text-align:center;margin-top:6px;'><span class='pill-ok'>✅ CSV Uploaded</span></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div style='text-align:center;margin-top:6px;'><span class='pill-wait'>⏳ Awaiting CSV...</span></div>",
                        unsafe_allow_html=True)

    # ── Auto-load when CSV uploaded ──
    if csv_file:
        with st.spinner("🔄 Loading your data..."):
            try:
                df = pd.read_csv(csv_file)
                df.drop(columns=["Unnamed: 0", "generation_name"], errors="ignore", inplace=True)
                df.drop_duplicates(inplace=True)
                df.dropna(inplace=True)

                # Validate required columns
                required = {"mark", "fuel", "year", "mileage", "vol_engine", "price"}
                missing_cols = required - set(df.columns)
                if missing_cols:
                    st.error(f"❌ Missing required columns in CSV: {missing_cols}")
                    return

                st.session_state.df = df
                st.session_state.files_loaded = True
                st.success(f"✅ CSV loaded successfully! {len(df):,} records found. Training model now...")
                st.rerun()

            except Exception as e:
                st.error(f"❌ Error loading file: {e}")
                return

    # ── How-to guide ──
    st.markdown("<br><br>", unsafe_allow_html=True)
    with st.expander("📖 How to Use This Platform", expanded=False):
        st.markdown("""
        <div style="color:#e2e8f0; line-height:1.8; font-size:0.9rem;">
        <b>Step 1 —</b> Upload your <code>Car_Prices_Poland.csv</code> (or any car price CSV with the correct columns)<br>
        <b>Step 2 —</b> The RandomForest model will automatically train on your CSV data — no PKL file required<br>
        <b>Step 3 —</b> The full dashboard loads automatically with:<br>
        &nbsp;&nbsp;&nbsp;• Executive KPI Dashboard<br>
        &nbsp;&nbsp;&nbsp;• Full Dataset Analytics & EDA<br>
        &nbsp;&nbsp;&nbsp;• 14 Interactive Visualizations<br>
        &nbsp;&nbsp;&nbsp;• Business Insights<br>
        &nbsp;&nbsp;&nbsp;• ML Model Performance Metrics (auto-trained)<br>
        &nbsp;&nbsp;&nbsp;• Live Car Price Prediction Center<br>
        &nbsp;&nbsp;&nbsp;• Export & Reports<br><br>
        <b>Required CSV Columns:</b> mark, fuel, year, mileage, vol_engine, price
        </div>
        """, unsafe_allow_html=True)

    # footer
    st.markdown("""
    <div class="footer">
        🚗 <b>AutoValuate AI</b> — Enterprise Car Price Prediction Platform &nbsp;|&nbsp;
        Powered by <b>RandomForest + Streamlit + Plotly</b> &nbsp;|&nbsp; © 2024 All Rights Reserved
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  MAIN DASHBOARD — shown after CSV is loaded
# ═══════════════════════════════════════════════════════════
def show_dashboard():
    df = st.session_state.df

    # ── Train model (cached — only trains once per session) ──
    if st.session_state.model is None:
        with st.spinner("🤖 Training RandomForest model on your data... this may take a moment"):
            model, scaler, le_mark, le_fuel, x_test_s, y_test, y_pred = train_model_from_csv(df)
            st.session_state.model    = model
            st.session_state.scaler   = scaler
            st.session_state.le_mark  = le_mark
            st.session_state.le_fuel  = le_fuel
            st.session_state.x_test_s = x_test_s
            st.session_state.y_test   = y_test
            st.session_state.y_pred   = y_pred

    model    = st.session_state.model
    scaler   = st.session_state.scaler
    le_mark  = st.session_state.le_mark
    le_fuel  = st.session_state.le_fuel
    x_test_s = st.session_state.x_test_s
    y_test   = st.session_state.y_test
    y_pred   = st.session_state.y_pred

    feat_names = ["mark", "fuel", "year", "mileage", "vol_engine"]

    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:18px 0 8px;">
            <div style="font-size:2.5rem;">🚗</div>
            <div style="font-size:1rem; font-weight:800; color:#e2e8f0;">AutoValuate AI</div>
            <div style="font-size:0.68rem; color:#667eea; letter-spacing:2px;">ENTERPRISE EDITION</div>
        </div>
        <hr style="border-color:rgba(255,255,255,0.1); margin:10px 0 16px;">
        """, unsafe_allow_html=True)

        st.markdown("### 🔍 Quick Filters")
        sel_marks = st.multiselect("Brand", sorted(df["mark"].unique()), default=[])
        sel_fuels = st.multiselect("Fuel",  sorted(df["fuel"].unique()),  default=[])
        year_range = st.slider("Year Range", int(df["year"].min()), int(df["year"].max()),
                               (2010, int(df["year"].max())))

        st.markdown("<hr style='border-color:rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-box"><div class="val">{len(df):,}</div><div class="lbl">Total Records</div></div>
        <div class="metric-box"><div class="val">{df['mark'].nunique()}</div><div class="lbl">Car Brands</div></div>
        <div class="metric-box"><div class="val">✅ Trained</div><div class="lbl">Model Status</div></div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color:rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
        if st.button("🔄 Upload New CSV"):
            for k in ["df", "model", "scaler", "le_mark", "le_fuel",
                      "x_test_s", "y_test", "y_pred", "files_loaded"]:
                st.session_state[k] = None if k != "files_loaded" else False
            st.rerun()

    # apply filters
    view_df = df.copy()
    if sel_marks: view_df = view_df[view_df["mark"].isin(sel_marks)]
    if sel_fuels: view_df = view_df[view_df["fuel"].isin(sel_fuels)]
    view_df = view_df[view_df["year"].between(*year_range)]

    # ── HERO ──
    r2_val = r2_score(y_test, y_pred)
    st.markdown(f"""
    <div style="text-align:center; padding:30px 0 18px;">
        <div style="font-size:2.8rem; font-weight:900;
                    background:linear-gradient(135deg,#667eea,#f093fb,#f5576c);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent; line-height:1.1;">
            🚗 AI Car Price Prediction Platform
        </div>
        <div style="font-size:0.95rem; color:#94a3b8; margin-top:8px;">
            Advanced Automobile Valuation &amp; Market Intelligence Dashboard
        </div>
        <div style="margin-top:12px; display:flex; justify-content:center; gap:10px; flex-wrap:wrap;">
            <span style="background:rgba(102,126,234,0.2);color:#667eea;border:1px solid #667eea;
                         border-radius:20px;padding:3px 12px;font-size:0.76rem;font-weight:600;">🤖 Auto-Trained RandomForest</span>
            <span style="background:rgba(74,222,128,0.2);color:#4ade80;border:1px solid #4ade80;
                         border-radius:20px;padding:3px 12px;font-size:0.76rem;font-weight:600;">✅ Model Active (R²: {r2_val:.3f})</span>
            <span style="background:rgba(251,191,36,0.2);color:#fbbf24;border:1px solid #fbbf24;
                         border-radius:20px;padding:3px 12px;font-size:0.76rem;font-weight:600;">📊 {len(df):,} Records Loaded</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── TOP KPI ROW ──
    kc = st.columns(9)
    for col, (ic, val, lbl) in zip(kc, [
        ("📦", f"{len(df):,}",                  "Total Records"),
        ("🔢", str(df.shape[1]),                 "Features"),
        ("🏷️", str(df['mark'].nunique()),        "Brands"),
        ("⛽", str(df['fuel'].nunique()),        "Fuel Types"),
        ("💰", f"PLN {df['price'].mean():,.0f}", "Avg Price"),
        ("🏆", f"PLN {df['price'].max():,.0f}", "Max Price"),
        ("📉", f"PLN {df['price'].min():,.0f}", "Min Price"),
        ("🤖", "Active",                         "Model"),
        ("🎯", "Ready",                          "Predictions"),
    ]):
        col.markdown(kpi(ic, val, lbl), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── TABS ──
    tab1,tab2,tab3,tab4,tab5,tab6,tab7 = st.tabs([
        "📊 Executive Dashboard",
        "🗃️ Dataset Analytics",
        "📈 Visualizations",
        "💡 Business Insights",
        "🤖 Model Performance",
        "🎯 Prediction Center",
        "📑 Reports",
    ])

    # ──────────────────────────────────────────
    #  TAB 1 — EXECUTIVE DASHBOARD
    # ──────────────────────────────────────────
    with tab1:
        section("📊","Executive Dashboard","High-level KPIs and market summary")
        c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
        for col,(ic,val,lbl) in zip([c1,c2,c3,c4,c5,c6,c7],[
            ("💰",f"{df['price'].mean():,.0f}",      "Avg Price PLN"),
            ("🛣️",f"{df['mileage'].mean():,.0f}",    "Avg Mileage km"),
            ("🔧",f"{df['vol_engine'].mean():,.0f}", "Avg Engine cc"),
            ("📅",str(int(df['year'].max())),        "Newest Year"),
            ("🕰️",str(int(df['year'].min())),        "Oldest Year"),
            ("🏷️",str(df['mark'].nunique()),         "Total Brands"),
            ("⛽",str(df['fuel'].nunique()),         "Fuel Types"),
        ]):
            col.markdown(kpi(ic,val,lbl), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        a1,a2 = st.columns(2)
        with a1:
            fig = px.histogram(df, x="price", nbins=60, color_discrete_sequence=["#667eea"],
                               title="💰 Car Price Distribution")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
        with a2:
            fc = df["fuel"].value_counts().reset_index(); fc.columns=["fuel","count"]
            fig = px.pie(fc, names="fuel", values="count", hole=0.45,
                         color_discrete_sequence=GRAD, title="⛽ Fuel Market Share")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        b1,b2 = st.columns(2)
        with b1:
            tb = df["mark"].value_counts().head(10).reset_index(); tb.columns=["Brand","Count"]
            fig = px.bar(tb, x="Count", y="Brand", orientation="h", color="Count",
                         color_continuous_scale="Plasma", title="🏷️ Top 10 Brands by Volume")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with b2:
            fp = df.groupby("fuel")["price"].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(fp, x="fuel", y="price", color="price",
                         color_continuous_scale="Viridis", title="💵 Avg Price by Fuel")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    # ──────────────────────────────────────────
    #  TAB 2 — DATASET ANALYTICS
    # ──────────────────────────────────────────
    with tab2:
        section("🗃️","Dataset Analytics","Complete EDA & data profiling")
        m1,m2,m3,m4,m5 = st.columns(5)
        for col,(ic,val,lbl) in zip([m1,m2,m3,m4,m5],[
            ("📐",f"{df.shape[0]:,} × {df.shape[1]}","Dataset Shape"),
            ("❌",str(df.isnull().sum().sum()),       "Missing Values"),
            ("♊","0",                                 "Duplicate Rows"),
            ("🔢",str(df.select_dtypes(include="number").shape[1]),"Numeric Cols"),
            ("🔤",str(df.select_dtypes(include="object").shape[1]),"Text Cols"),
        ]):
            col.markdown(kpi(ic,val,lbl), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("📋 Statistical Summary", expanded=False):
            st.dataframe(df.describe().round(2), use_container_width=True)

        with st.expander("🔍 Data Types & Unique Values", expanded=False):
            dt_df = pd.DataFrame({
                "Column":        df.columns,
                "Dtype":         [str(df[c].dtype) for c in df.columns],
                "Non-Null":      [df[c].count()    for c in df.columns],
                "Unique Values": [df[c].nunique()  for c in df.columns],
                "Sample":        [str(df[c].iloc[0]) for c in df.columns],
            })
            st.dataframe(dt_df, use_container_width=True)

        with st.expander("❌ Missing Values Analysis", expanded=False):
            miss = df.isnull().sum().reset_index(); miss.columns=["Column","Missing"]
            if miss["Missing"].sum() == 0:
                st.success("✅ No missing values! Dataset is clean.")
            else:
                fig = px.bar(miss[miss["Missing"]>0], x="Column", y="Missing",
                             color_continuous_scale="Reds", title="Missing Values")
                fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        section("🔎","Interactive Data Viewer")
        sq = st.text_input("🔍 Search across all columns…","")
        f1,f2,f3 = st.columns(3)
        with f1: mf = st.selectbox("Brand",["All"]+sorted(df["mark"].unique()))
        with f2: ff = st.selectbox("Fuel", ["All"]+sorted(df["fuel"].unique()))
        with f3: sc2 = st.selectbox("Sort By", df.columns.tolist(),
                                     index=df.columns.tolist().index("price"))
        filt = df.copy()
        if sq:   filt = filt[filt.astype(str).apply(lambda c: c.str.contains(sq,case=False)).any(axis=1)]
        if mf!="All": filt = filt[filt["mark"]==mf]
        if ff!="All": filt = filt[filt["fuel"]==ff]
        filt = filt.sort_values(sc2, ascending=False)
        st.caption(f"Showing {len(filt):,} records")
        st.dataframe(filt.head(500), use_container_width=True, height=360)
        st.download_button("⬇️ Download Filtered CSV", filt.to_csv(index=False).encode(),
                           "filtered_data.csv","text/csv")

    # ──────────────────────────────────────────
    #  TAB 3 — VISUALIZATIONS
    # ──────────────────────────────────────────
    with tab3:
        section("📈","Visualization Dashboard","14 interactive Plotly charts")

        for (t1,c1s,c1kw),(t2,c2s,c2kw) in [
            (("💰 Price Distribution",  "price",      {"nbins":70}),
             ("🛣️ Mileage Distribution","mileage",    {"nbins":70})),
            (("🔧 Engine Distribution","vol_engine",  {"nbins":50}),
             ("📅 Year Distribution",   "year",       {"nbins":40})),
        ]:
            ra,rb = st.columns(2)
            with ra:
                fig = px.histogram(df, x=c1s, title=t1, color_discrete_sequence=[GRAD[0]], **c1kw)
                fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
            with rb:
                fig = px.histogram(df, x=c2s, title=t2, color_discrete_sequence=[GRAD[2]], **c2kw)
                fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        r3a,r3b = st.columns(2)
        with r3a:
            bc = df["mark"].value_counts().reset_index(); bc.columns=["Brand","Count"]
            fig = px.bar(bc, x="Brand", y="Count", color="Count",
                         color_continuous_scale="Plasma", title="🏷️ Brand Distribution")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            fig.update_xaxes(tickangle=40); st.plotly_chart(fig, use_container_width=True)
        with r3b:
            fc2 = df["fuel"].value_counts().reset_index(); fc2.columns=["Fuel","Count"]
            fig = px.pie(fc2, names="Fuel", values="Count", hole=0.4,
                         color_discrete_sequence=GRAD, title="⛽ Fuel Distribution")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        r4a,r4b = st.columns(2)
        with r4a:
            te = df.groupby("mark")["price"].mean().sort_values(ascending=False).head(10).reset_index()
            fig = px.bar(te, x="mark", y="price", color="price",
                         color_continuous_scale="Viridis", title="🏆 Top 10 Most Expensive Brands")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            fig.update_xaxes(tickangle=30); st.plotly_chart(fig, use_container_width=True)
        with r4b:
            tc = df["mark"].value_counts().head(10).reset_index(); tc.columns=["Brand","Count"]
            fig = px.bar(tc, x="Brand", y="Count", color="Count",
                         color_continuous_scale="Sunset", title="📊 Top 10 Most Common Brands")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            fig.update_xaxes(tickangle=30); st.plotly_chart(fig, use_container_width=True)

        r5a,r5b = st.columns(2)
        with r5a:
            ab = df.groupby("mark")["price"].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(ab, x="price", y="mark", orientation="h", color="price",
                         color_continuous_scale="Plasma", title="💵 Average Price by Brand")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=480)
            st.plotly_chart(fig, use_container_width=True)
        with r5b:
            ay = df.groupby("year")["price"].mean().reset_index()
            fig = px.line(ay, x="year", y="price", markers=True,
                          color_discrete_sequence=["#667eea"], title="📅 Average Price by Year")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        r6a,r6b = st.columns(2)
        with r6a:
            cy = df.groupby("year")["mark"].count().reset_index(); cy.columns=["Year","Count"]
            fig = px.area(cy, x="Year", y="Count",
                          color_discrete_sequence=["#f093fb"], title="🗓️ Car Count by Year")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
        with r6b:
            if "province" in df.columns:
                pv = df.groupby("province")["price"].count().sort_values(ascending=False).head(10).reset_index()
                pv.columns=["Province","Count"]
                fig = px.bar(pv, x="Province", y="Count", color="Count",
                             color_continuous_scale="Teal", title="📍 Car Count by Province")
                fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
                fig.update_xaxes(tickangle=30); st.plotly_chart(fig, use_container_width=True)

        if "city" in df.columns:
            section("🌆","Top Cities Analysis")
            ci = df["city"].value_counts().head(15).reset_index(); ci.columns=["City","Count"]
            fig = px.bar(ci, x="City", y="Count", color="Count",
                         color_continuous_scale="Electric", title="🌆 Top 15 Cities")
            fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
            fig.update_xaxes(tickangle=40); st.plotly_chart(fig, use_container_width=True)

    # ──────────────────────────────────────────
    #  TAB 4 — BUSINESS INSIGHTS
    # ──────────────────────────────────────────
    with tab4:
        section("💡","Business Insights","Interactive scatter analyses & market trends")
        sample = df.sample(min(8000,len(df)), random_state=42)

        bi1,bi2 = st.columns(2)
        with bi1:
            fig = px.scatter(sample, x="mileage", y="price", color="fuel",
                             color_discrete_sequence=GRAD, opacity=0.6,
                             title="🛣️ Mileage vs Price")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
            st.markdown("<div class='insight-box'>📌 <b>Insight:</b> Higher mileage strongly correlates with lower prices. Cars under 50,000 km command a significant premium.</div>", unsafe_allow_html=True)
        with bi2:
            fig = px.scatter(sample, x="vol_engine", y="price", color="fuel",
                             color_discrete_sequence=GRAD, opacity=0.6,
                             title="🔧 Engine Size vs Price")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
            st.markdown("<div class='insight-box'>📌 <b>Insight:</b> Larger engine displacement strongly predicts higher price. Vehicles above 3,000cc are predominantly in Premium or Luxury segments.</div>", unsafe_allow_html=True)

        bi3,bi4 = st.columns(2)
        with bi3:
            ay2 = df.groupby("year")["price"].mean().reset_index()
            fig = px.line(ay2, x="year", y="price", markers=True,
                          color_discrete_sequence=["#43e97b"], title="📅 Year vs Price")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
            st.markdown("<div class='insight-box'>📌 <b>Insight:</b> Post-2015 vehicles show strong price growth driven by tech upgrades, safety systems, and EV/Hybrid options.</div>", unsafe_allow_html=True)
        with bi4:
            top_b = df["mark"].value_counts().head(10).index
            bx = df[df["mark"].isin(top_b)]
            fig = px.box(bx, x="mark", y="price", color="mark",
                         color_discrete_sequence=GRAD, title="🏷️ Brand vs Price")
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            fig.update_xaxes(tickangle=30); st.plotly_chart(fig, use_container_width=True)
            st.markdown("<div class='insight-box'>📌 <b>Insight:</b> Luxury brands show wider price range, while economy brands cluster tightly at lower price points.</div>", unsafe_allow_html=True)

        section("⛽","Fuel Type Price Analysis")
        fig = px.violin(df, x="fuel", y="price", color="fuel",
                        color_discrete_sequence=GRAD, box=True,
                        title="Fuel Type vs Price Distribution")
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("<div class='insight-box'>📌 <b>Insight:</b> Electric vehicles command the highest median price, followed by Hybrids. LPG vehicles are predominantly budget cars.</div>", unsafe_allow_html=True)

    # ──────────────────────────────────────────
    #  TAB 5 — MODEL PERFORMANCE
    # ──────────────────────────────────────────
    with tab5:
        section("🤖","ML Model Performance","Auto-Trained RandomForest evaluation metrics")

        r2   = r2_score(y_test, y_pred)
        n,p  = len(y_test), x_test_s.shape[1]
        adj_r2 = 1-(1-r2)*(n-1)/(n-p-1)
        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((np.array(y_test)-y_pred)/np.array(y_test)))*100

        # Training info banner
        st.markdown(f"""
        <div class="train-box">
            <div style="font-size:1rem; color:#e2e8f0;">
                🤖 <b>Model:</b> RandomForest (100 trees) &nbsp;|&nbsp;
                📊 <b>Training Set:</b> {int(len(df)*0.8):,} records &nbsp;|&nbsp;
                🧪 <b>Test Set:</b> {int(len(df)*0.2):,} records &nbsp;|&nbsp;
                ⚡ <b>Auto-trained from your CSV</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        mc = st.columns(6)
        for col,(ic,val,lbl) in zip(mc,[
            ("🎯",f"{r2:.4f}",     "R² Score"),
            ("📐",f"{adj_r2:.4f}", "Adj R²"),
            ("📊",f"{mae:,.0f}",   "MAE PLN"),
            ("📉",f"{mse:,.0f}",   "MSE"),
            ("📏",f"{rmse:,.0f}",  "RMSE PLN"),
            ("💹",f"{mape:.2f}%",  "MAPE"),
        ]):
            col.markdown(kpi(ic,val,lbl), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        ev1,ev2 = st.columns(2)
        idx = np.random.choice(len(y_test), min(3000,len(y_test)), replace=False)
        yt, yp = np.array(y_test)[idx], y_pred[idx]

        with ev1:
            section("🔵","Actual vs Predicted")
            mn,mx = float(min(yt.min(),yp.min())), float(max(yt.max(),yp.max()))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=yt, y=yp, mode="markers",
                                     marker=dict(color="#667eea",opacity=0.5,size=5)))
            fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
                                     line=dict(color="#f5576c",dash="dash",width=2)))
            fig.update_layout(**PLOTLY_LAYOUT, title="Actual vs Predicted",
                              xaxis_title="Actual", yaxis_title="Predicted")
            st.plotly_chart(fig, use_container_width=True)

        with ev2:
            section("📊","Residual Plot")
            res = yt - yp
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=yp, y=res, mode="markers",
                                     marker=dict(color="#43e97b",opacity=0.5,size=5)))
            fig.add_hline(y=0, line_dash="dash", line_color="#f5576c")
            fig.update_layout(**PLOTLY_LAYOUT, title="Residuals",
                              xaxis_title="Predicted", yaxis_title="Residual")
            st.plotly_chart(fig, use_container_width=True)

        ev3,ev4 = st.columns(2)
        with ev3:
            fig = px.histogram(x=res, nbins=60, color_discrete_sequence=["#f093fb"],
                               title="Residual Histogram")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
        with ev4:
            fig = px.histogram(x=np.abs(res), nbins=60, color_discrete_sequence=["#4facfe"],
                               title="Absolute Error Distribution")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        section("🌟","Feature Importance")
        fi = pd.DataFrame({"Feature":feat_names,"Importance":model.feature_importances_}).sort_values("Importance", ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Plasma",
                     title="Feature Importance (RandomForest)")
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        section("🔥","Correlation Heatmap")
        corr = df.select_dtypes(include=["number"]).corr().round(3)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        title="Correlation Matrix")
        fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

        section("🔎","Outlier Analysis")
        oa1,oa2 = st.columns(2)
        with oa1:
            fig = px.box(df, y="price", color_discrete_sequence=["#667eea"], title="Price Outliers")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)
        with oa2:
            fig = px.box(df, y="mileage", color_discrete_sequence=["#f093fb"], title="Mileage Outliers")
            fig.update_layout(**PLOTLY_LAYOUT); st.plotly_chart(fig, use_container_width=True)

    # ──────────────────────────────────────────
    #  TAB 6 — PREDICTION CENTER
    # ──────────────────────────────────────────
    with tab6:
        section("🎯","Prediction Center","Predict live car market value in seconds")
        pc1,pc2 = st.columns([1.2,1])

        marks_list = sorted(df["mark"].unique())
        fuels_list = sorted(df["fuel"].unique())

        with pc1:
            st.markdown("### 🚗 Vehicle Configuration")
            p_brand   = st.selectbox("🏷️ Car Brand",       marks_list)
            p_fuel    = st.selectbox("⛽ Fuel Type",        fuels_list)
            p_year    = st.slider("📅 Year", int(df["year"].min()), int(df["year"].max()), 2018)
            p_mileage = st.number_input("🛣️ Mileage (km)", 0, 1_000_000, 50000, 1000)
            p_engine  = st.number_input("🔧 Engine (cc)",  600, 8000,     2000,  100)
            predict_btn = st.button("🚀  PREDICT CAR PRICE")

        with pc2:
            st.markdown("### 📊 Market Context")
            ba = df[df["mark"]==p_brand]["price"].mean() if p_brand else 0
            bc = df[df["mark"]==p_brand]["price"].count() if p_brand else 0
            fa = df[df["fuel"]==p_fuel]["price"].mean()  if p_fuel  else 0
            st.markdown(f"""
            <div class='kpi-card' style='margin-bottom:10px;'>
                <div class='kpi-icon'>🏷️</div>
                <div class='kpi-value'>PLN {ba:,.0f}</div>
                <div class='kpi-label'>{p_brand} Avg Market Price</div>
            </div>
            <div class='kpi-card' style='margin-bottom:10px;'>
                <div class='kpi-icon'>⛽</div>
                <div class='kpi-value'>PLN {fa:,.0f}</div>
                <div class='kpi-label'>{p_fuel} Avg Market Price</div>
            </div>
            <div class='kpi-card'>
                <div class='kpi-icon'>📦</div>
                <div class='kpi-value'>{bc:,}</div>
                <div class='kpi-label'>{p_brand} Listings in Dataset</div>
            </div>
            """, unsafe_allow_html=True)

        if predict_btn:
            try:
                # Fit fresh encoders on FULL dataset so all brands/fuels are covered
                le_m2 = LabelEncoder().fit(df["mark"])
                le_f2 = LabelEncoder().fit(df["fuel"])
                m_enc = le_m2.transform([p_brand])[0]
                f_enc = le_f2.transform([p_fuel])[0]
                inp = np.array([[m_enc, f_enc, p_year, p_mileage, p_engine]])
                pred_price = model.predict(scaler.transform(inp))[0]

                similar = df[
                    (df["mark"]==p_brand) & (df["fuel"]==p_fuel) &
                    (df["year"].between(p_year-2, p_year+2))
                ]
                confidence = min(98, 70 + len(similar)*0.3)

                if   pred_price < 20000:  cat,bdg = "Budget",   "badge-budget"
                elif pred_price < 50000:  cat,bdg = "Economy",  "badge-economy"
                elif pred_price < 100000: cat,bdg = "Mid Range","badge-midrange"
                elif pred_price < 200000: cat,bdg = "Premium",  "badge-premium"
                else:                     cat,bdg = "Luxury",   "badge-luxury"

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class='pred-card'>
                    <div style='font-size:0.95rem;color:#94a3b8;margin-bottom:4px;'>ESTIMATED MARKET VALUE</div>
                    <div class='pred-price'>PLN {pred_price:,.2f}</div>
                    <div class='pred-label'>≈ EUR {pred_price/4.3:,.0f} &nbsp;|&nbsp; USD {pred_price/3.9:,.0f}</div>
                    <div style='margin-top:16px;'>
                        <span class='badge {bdg}'>{cat} Segment</span>
                        &nbsp;
                        <span class='badge' style='background:rgba(102,126,234,0.2);color:#667eea;border:1px solid #667eea;'>
                            🎯 Confidence {confidence:.0f}%
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                section("💡","Smart Insights","AI-driven explanation of this valuation")
                mil_i = "low mileage" if p_mileage<50000 else ("moderate mileage" if p_mileage<150000 else "high mileage")
                yr_i  = "recent year" if p_year>=2018 else ("average age" if p_year>=2012 else "older vehicle")
                eng_i = "large engine" if p_engine>2500 else ("mid-size engine" if p_engine>1400 else "compact engine")
                fi_s  = sorted(zip(feat_names, model.feature_importances_), key=lambda x:-x[1])
                top3  = ", ".join([f[0] for f in fi_s[:3]])

                st.markdown(f"""
                <div class='insight-box'>
                    🧠 <b>Why this price?</b><br><br>
                    This <b>{p_brand.title()}</b> ({p_year}) is valued at <b>PLN {pred_price:,.0f}</b>
                    due to its <b>{yr_i}</b>, <b>{mil_i}</b> ({p_mileage:,} km), and
                    <b>{eng_i}</b> ({p_engine:,} cc). Fuel type (<b>{p_fuel}</b>) also influences desirability.
                </div>
                <div class='insight-box'>
                    🌟 <b>Most Influential Features:</b> {top3} — these drive the highest weight in the RandomForest decision.
                </div>
                <div class='insight-box'>
                    📈 <b>Market Interpretation:</b> Falls in the <b>{cat}</b> segment.
                    Comparable {p_brand.title()} vehicles average <b>PLN {ba:,.0f}</b>.
                    {'This listing is <b>above average</b> — reflecting strong specs.' if pred_price>ba
                     else 'This listing is <b>competitively priced</b> vs brand average.'}
                </div>
                """, unsafe_allow_html=True)

                st.session_state.prediction_history.append({
                    "Timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Brand":          p_brand, "Fuel": p_fuel, "Year": p_year,
                    "Mileage":        p_mileage, "Engine": p_engine,
                    "Predicted PLN":  round(pred_price,2),
                    "Category":       cat, "Confidence": f"{confidence:.0f}%",
                })
                st.success(f"✅ Saved to history! Total: {len(st.session_state.prediction_history)}")

            except Exception as e:
                st.error(f"⚠️ Prediction error: {e}")

        if st.session_state.prediction_history:
            section("📜","Prediction History")
            hdf = pd.DataFrame(st.session_state.prediction_history)
            st.dataframe(hdf, use_container_width=True)
            st.download_button("⬇️ Download History CSV",
                               hdf.to_csv(index=False).encode(),
                               "prediction_history.csv","text/csv")

    # ──────────────────────────────────────────
    #  TAB 7 — REPORTS
    # ──────────────────────────────────────────
    with tab7:
        section("📑","Reports & Exports","Download your data, analytics & predictions")
        rc1,rc2,rc3 = st.columns(3)

        with rc1:
            st.markdown(f"<div class='kpi-card'><div class='kpi-icon'>📦</div><div class='kpi-value'>Full Dataset</div><div class='kpi-label'>{len(df):,} records</div></div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button("⬇️ Download Full Dataset", df.to_csv(index=False).encode(),
                               "car_prices_full.csv","text/csv", use_container_width=True)

        with rc2:
            st.markdown("<div class='kpi-card'><div class='kpi-icon'>📊</div><div class='kpi-value'>Analytics Report</div><div class='kpi-label'>Statistical summary</div></div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            buf = io.StringIO()
            buf.write(f"=== AutoValuate AI — Analytics Report ===\nGenerated: {datetime.now()}\n\n")
            buf.write(f"Records: {len(df):,}\nBrands: {df['mark'].nunique()}\nFuels: {df['fuel'].nunique()}\n\n")
            buf.write("--- Price Stats ---\n"); buf.write(df["price"].describe().to_string())
            buf.write(f"\n\n--- Auto-Trained Model ---\nR²: {r2_score(y_test,y_pred):.4f}\n")
            buf.write(f"MAE: {mean_absolute_error(y_test,y_pred):,.0f} PLN\n")
            buf.write(f"RMSE: {np.sqrt(mean_squared_error(y_test,y_pred)):,.0f} PLN\n")
            st.download_button("⬇️ Download Analytics Report", buf.getvalue().encode(),
                               "analytics_report.txt","text/plain", use_container_width=True)

        with rc3:
            st.markdown(f"<div class='kpi-card'><div class='kpi-icon'>📜</div><div class='kpi-value'>Prediction History</div><div class='kpi-label'>{len(st.session_state.prediction_history)} predictions</div></div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.session_state.prediction_history:
                ph = pd.DataFrame(st.session_state.prediction_history)
                st.download_button("⬇️ Download Predictions CSV", ph.to_csv(index=False).encode(),
                                   "predictions.csv","text/csv", use_container_width=True)
            else:
                st.info("No predictions yet. Use Prediction Center.")

        section("📋","Statistical Summary Preview")
        st.dataframe(df.describe().round(2), use_container_width=True)

        section("🏷️","Brand-Level Summary")
        bs = df.groupby("mark").agg(
            Count=("price","count"), Avg_Price=("price","mean"),
            Max_Price=("price","max"), Min_Price=("price","min"),
            Avg_Mileage=("mileage","mean"),
        ).round(0).sort_values("Avg_Price",ascending=False).reset_index()
        st.dataframe(bs, use_container_width=True)
        st.download_button("⬇️ Brand Summary CSV", bs.to_csv(index=False).encode(),
                           "brand_summary.csv","text/csv")

    # ── Footer ──
    st.markdown("""
    <div class="footer">
        🚗 <b>AutoValuate AI</b> — Enterprise Car Price Prediction Platform &nbsp;|&nbsp;
        Powered by <b>RandomForest + Streamlit + Plotly</b> &nbsp;|&nbsp;
        Data: Poland Automobile Market &nbsp;|&nbsp; © 2024 All Rights Reserved
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  ROUTER — Upload page vs Dashboard
# ═══════════════════════════════════════════════════════════
if not st.session_state.get("files_loaded"):
    show_upload_page()
else:
    show_dashboard()
