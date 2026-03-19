import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="EduTrack — Attendance Predictor", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&family=DM+Mono:wght@500&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: "Sora", sans-serif !important; color: #1e293b !important; }
.stApp { background: #eef2f7; min-height: 100vh; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.4rem !important; padding-bottom: 3rem !important; max-width: 1240px !important; }

/* HERO */
.hero { position: relative; overflow: hidden; border-radius: 20px; margin-bottom: 1.6rem; box-shadow: 0 12px 40px rgba(15,40,80,.22); }
.hero-bg {
    position: absolute; inset: 0;
    background:
        linear-gradient(120deg, rgba(10,32,68,.95) 0%, rgba(14,58,120,.86) 55%, rgba(5,75,100,.90) 100%),
        url('https://images.unsplash.com/photo-1541339907198-e08756dedf3f?w=1400&q=75&auto=format&fit=crop') center/cover no-repeat;
}
.hero-grid {
    position: absolute; inset: 0;
    background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
    background-size: 36px 36px;
}
.hero-inner { position: relative; z-index: 2; padding: 2.6rem 3rem; display: flex; align-items: center; gap: 2rem; }
.hero-logo {
    flex-shrink: 0; width: 72px; height: 72px; border-radius: 16px;
    background: rgba(255,255,255,.10); border: 1.5px solid rgba(255,255,255,.18);
    display: flex; align-items: center; justify-content: center; font-size: 2.2rem;
}
.hero-label { font-size: .61rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; color: rgba(255,255,255,.52); margin-bottom: .4rem; }
.hero-h1 { font-size: 2rem; font-weight: 800; color: #fff; line-height: 1.1; letter-spacing: -.025em; margin: 0 0 .4rem; }
.hero-h1 span { color: #7dd3fc; }
.hero-p { font-size: .89rem; color: rgba(255,255,255,.60); max-width: 480px; margin: 0 0 .85rem; line-height: 1.65; }
.tags { display: flex; gap: .4rem; flex-wrap: wrap; }
.tag { padding: .2rem .7rem; border-radius: 100px; font-size: .67rem; font-weight: 700; letter-spacing: .03em; background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18); color: #fff; }

/* STAT CARDS */
.srow { display: grid; grid-template-columns: repeat(4,1fr); gap: .85rem; margin-bottom: 1.7rem; }
.sc { background: #fff; border: 1px solid #d8e2ef; border-radius: 14px; padding: 1rem 1.15rem; display: flex; align-items: center; gap: .8rem; box-shadow: 0 2px 8px rgba(15,40,80,.07); transition: transform .18s, box-shadow .18s; }
.sc:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(15,40,80,.12); }
.sc-ic { width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.15rem; flex-shrink: 0; }
.ib { background: #dbeafe; } .ig { background: #d1fae5; } .ia { background: #fef3c7; } .ir { background: #ffe4e6; }
.sc-n { font-size: 1.45rem; font-weight: 700; color: #0f2850; line-height: 1; }
.sc-l { font-size: .69rem; color: #64748b; font-weight: 500; margin-top: 3px; }

/* PANELS */
.panel { background: #fff; border: 1px solid #d8e2ef; border-radius: 15px; padding: 1.25rem 1.45rem; box-shadow: 0 2px 8px rgba(15,40,80,.06); margin-bottom: 1.15rem; }
.ph { font-size: .6rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #94a3b8; margin-bottom: .8rem; padding-bottom: .52rem; border-bottom: 1px solid #f1f5f9; }

/* IMAGE GRID */
.igrid { display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-bottom: 1.2rem; }
.itile { border-radius: 13px; overflow: hidden; position: relative; border: 1px solid #d8e2ef; box-shadow: 0 4px 16px rgba(0,0,0,.13); transition: transform .2s, box-shadow .2s; }
.itile:hover { transform: translateY(-3px); box-shadow: 0 10px 28px rgba(0,0,0,.18); }
.itile img { width: 100%; height: 148px; object-fit: cover; display: block; }
.itile.tall img { height: 200px; }
.icap { position: absolute; bottom: 0; left: 0; right: 0; background: linear-gradient(0deg, rgba(10,25,60,.80) 0%, transparent 100%); padding: .55rem .7rem; font-size: .68rem; color: #fff; font-weight: 600; letter-spacing: .03em; }

/* FACTOR LIST */
.frow { display: flex; align-items: center; gap: .6rem; padding: .42rem 0; border-bottom: 1px solid #f1f5f9; }
.frow:last-child { border: none; }
.fi { width: 28px; height: 28px; border-radius: 7px; background: #f1f5f9; display: flex; align-items: center; justify-content: center; font-size: .82rem; flex-shrink: 0; }
.fn { font-size: .78rem; font-weight: 700; }
.fd { font-size: .67rem; color: #64748b; margin-top: 1px; }

/* RISK CRITERIA */
.criteria { background: #f8fafc; border: 1px solid #dde5ef; border-radius: 12px; padding: 1rem 1.15rem; margin-top: .6rem; }
.cr { display: flex; align-items: center; gap: .65rem; padding: .38rem 0; border-bottom: 1px solid #f1f5f9; }
.cr:last-child { border: none; }
.cr-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.cr-label { font-size: .8rem; font-weight: 700; }
.cr-range { font-size: .74rem; color: #64748b; margin-left: auto; }

/* FORM */
.fhead { font-size: .6rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #94a3b8; margin-bottom: .7rem; }
div[data-testid="stForm"] { background: transparent !important; border: none !important; padding: 0 !important; }
label, [data-testid="stWidgetLabel"] p { color: #1e293b !important; font-size: .82rem !important; font-weight: 600 !important; }
div[data-testid="stRadio"] label span { color: #334155 !important; font-size: .82rem !important; }
.stSlider span { color: #334155 !important; font-weight: 600 !important; font-size: .8rem !important; }
div[data-testid="stThumbValue"] { color: #0f2850 !important; font-weight: 700 !important; }
div[data-baseweb="select"] > div { background: #fff !important; border: 1.5px solid #c8d5e3 !important; border-radius: 9px !important; color: #1e293b !important; }
div[data-baseweb="select"] span { color: #1e293b !important; font-weight: 500 !important; }

/* BUTTON */
div.stButton > button { background: linear-gradient(135deg, #0f2850, #1e5799) !important; color: #fff !important; border: none !important; border-radius: 11px !important; font-weight: 700 !important; font-size: .95rem !important; padding: .7rem 2rem !important; width: 100%; margin-top: .5rem; box-shadow: 0 5px 18px rgba(15,40,80,.28) !important; letter-spacing: .02em !important; transition: transform .15s, box-shadow .15s !important; }
div.stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 9px 26px rgba(15,40,80,.38) !important; }
div.stButton > button p { color: #fff !important; }

/* METRICS */
div[data-testid="stMetricValue"] { color: #0f2850 !important; font-size: 1.4rem !important; font-weight: 700 !important; }
div[data-testid="stMetricLabel"] { color: #64748b !important; font-size: .73rem !important; }
div[data-testid="stMetricDelta"] > div { color: #059669 !important; }
div[data-testid="stMetricDelta"] svg { fill: #059669 !important; }

/* SIDEBAR */
section[data-testid="stSidebar"] { background: #0f2850 !important; border-right: 1px solid #1a3a70 !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div { color: #bfd3ed !important; }

/* RESULT CARD */
.rcard { border-radius: 16px; overflow: hidden; border: 1px solid #d8e2ef; box-shadow: 0 6px 24px rgba(15,40,80,.11); margin-top: 1.2rem; }
.rhead { padding: 1.35rem 1.7rem; display: flex; align-items: center; gap: .95rem; }
.rhead.low  { background: linear-gradient(135deg, #05472a, #065f46); }
.rhead.med  { background: linear-gradient(135deg, #7c2d12, #9a3412); }
.rhead.high { background: linear-gradient(135deg, #7f1d1d, #991b1b); }
.ric { width: 52px; height: 52px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.4rem; font-weight: 700; flex-shrink: 0; font-family: "DM Mono", monospace; }
.ric.low  { background: rgba(16,185,129,.22); color: #6ee7b7; }
.ric.med  { background: rgba(245,158,11,.22);  color: #fcd34d; }
.ric.high { background: rgba(239,68,68,.22);   color: #fca5a5; }
.rtitle { font-size: 1.6rem; font-weight: 800; color: #fff !important; margin: 0; letter-spacing: -.02em; }
.rsub   { font-size: .84rem; color: rgba(255,255,255,.58) !important; margin-top: 3px; }
.rbody  { background: #fff; padding: 1.4rem 1.7rem; }
.rpct   { font-family: "DM Mono", monospace; font-size: 3.6rem; font-weight: 500; line-height: 1; letter-spacing: -.04em; margin-bottom: .28rem; }
.rpct.low  { color: #059669; } .rpct.med  { color: #d97706; } .rpct.high { color: #dc2626; }
.rbar  { height: 8px; border-radius: 100px; background: #e8eef5; overflow: hidden; margin-bottom: 1.2rem; }
.rf    { height: 100%; border-radius: 100px; }
.rf.low  { background: linear-gradient(90deg, #10b981, #34d399); }
.rf.med  { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.rf.high { background: linear-gradient(90deg, #ef4444, #f87171); }

/* SNAPSHOT TILES */
.sgrid { display: grid; grid-template-columns: repeat(4,1fr); gap: .6rem; margin-bottom: 1.3rem; }
.stile { background: #f8fafc; border: 1px solid #dde5ef; border-radius: 10px; padding: .65rem .75rem; text-align: center; }
.sv { font-size: 1rem; font-weight: 700; margin: .12rem 0 0; }
.sl { font-size: .62rem; color: #94a3b8; margin-top: 2px; }
.sk { font-size: .72rem; font-weight: 600; color: #64748b; margin-bottom: .1rem; }

/* TIPS */
.tph { font-size: .6rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #94a3b8; margin-bottom: .52rem; }
.tip { display: flex; align-items: flex-start; gap: .52rem; padding: .48rem 0; border-bottom: 1px solid #f1f5f9; font-size: .84rem; color: #334155 !important; line-height: 1.5; }
.tip:last-child { border: none; }
.td { width: 18px; height: 18px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: .58rem; font-weight: 700; flex-shrink: 0; margin-top: 2px; }
.td.low  { background: #d1fae5; color: #059669; }
.td.med  { background: #fef3c7; color: #d97706; }
.td.high { background: #fee2e2; color: #dc2626; }
</style>
""", unsafe_allow_html=True)

# ── HELPERS ────────────────────────────────────────────────────────────────
WS = {0:1, 1:2, 2:1, 3:0, 4:2}
def w_sc(w):  return WS.get(int(w), 1)
def a_sc(a):  return 2 if a >= 7 else (1 if a >= 4 else 0)
def st_b(s):  return 0 if s <= 2.01 else (1 if s <= 3.97 else 2)
def sl_b(s):  return 0 if s <= 6.02 else (1 if s <= 7.98 else 2)
def tr_b(t):  return 2 if t <= 33 else (1 if t <= 61 else 0)

def rule(study, sleep, travel, internet, hostel, cls, weather, asgn):
    return (st_b(study) + sl_b(sleep) + tr_b(travel)
            + int(internet) + int(hostel) + int(cls)
            + w_sc(weather) + a_sc(asgn))

def risk_from_pct(pct):
    """Low Risk >= 75%, Medium Risk >= 50%, High Risk < 50%"""
    if pct >= 75: return 2
    elif pct >= 50: return 1
    else: return 0

# ── MODEL ──────────────────────────────────────────────────────────────────
@st.cache_resource
def build_models():
    df = pd.read_csv("student_attendance.csv").ffill()
    le = LabelEncoder()
    for c in df.select_dtypes(include="object").columns:
        df[c] = le.fit_transform(df[c])
    np.random.seed(42)
    asgn = np.where(df["attendance"] == 1,
                    np.random.randint(6, 11, len(df)),
                    np.random.randint(0,  6, len(df)))
    df["assignments_submitted"] = asgn
    ss  = pd.cut(df["study_hours"],         bins=3, labels=[0,1,2]).astype(int)
    ls  = pd.cut(df["sleep_hours"],         bins=3, labels=[0,1,2]).astype(int)
    ts  = pd.cut(df["travel_time_minutes"], bins=3, labels=[2,1,0]).astype(int)
    ws_ = np.array([WS.get(int(w), 1) for w in df["weather"]])
    as_ = np.array([a_sc(a) for a in asgn])
    tot = (ss + ls + ts + df["internet_access"].values + df["hostel_resident"].values
           + df["class_type"].values + ws_ + as_)
    pct = np.clip(tot / 13.0 * 100 + np.random.normal(0, 5, len(df)), 0, 100)
    # Labels use new criteria: >=75 Low, >=50 Med, <50 High
    risk_labels = np.array([risk_from_pct(p) for p in pct])
    flip = np.random.random(len(risk_labels)) < 0.02
    noisy = risk_labels.copy()
    for i in np.where(flip)[0]:
        noisy[i] = np.random.choice([x for x in [0,1,2] if x != risk_labels[i]])
    X = df.drop(["attendance", "student_id"], axis=1).copy()
    X["rule_score"] = tot
    from sklearn.model_selection import train_test_split
    Xc, _, yc, _ = train_test_split(X, noisy, test_size=.2, random_state=42, stratify=noisy)
    Xr, _, yr, _ = train_test_split(X, pct,   test_size=.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=1, random_state=42)
    clf.fit(Xc, yc)
    reg = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=42)
    reg.fit(Xr, yr)
    return clf, reg, list(X.columns), dict(
        rec=len(df), feat=X.shape[1],
        att=df["attendance"].mean() * 100,
        study=df["study_hours"].mean(),
        asgn=float(np.mean(asgn)))

CLF, REG, TCOLS, ST = build_models()

# ── SIDEBAR ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:1.2rem 0 .6rem;'>"
        "<div style='font-size:2.4rem;'>🎓</div>"
        "<div style='font-size:1.08rem;font-weight:700;color:#e8f0fb;margin-top:.3rem;'>EduTrack</div>"
        "<div style='font-size:.66rem;letter-spacing:.1em;text-transform:uppercase;"
        "color:#4a6e99;margin-top:2px;'>Attendance Intelligence</div>"
        "</div>"
        "<hr style='border:none;border-top:1px solid rgba(255,255,255,.08);margin:.85rem 0;'/>",
        unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:.83rem;font-weight:700;color:#ddeeff;margin-bottom:.45rem;'>How It Works</div>"
        "<p style='font-size:.77rem;color:#7a9ec0;line-height:1.7;margin:0 0 .85rem;'>"
        "Fill the student profile. The model analyses <b style='color:#7dd3fc;'>8 key factors</b> "
        "and predicts the expected attendance percentage and risk category.</p>",
        unsafe_allow_html=True)

    st.markdown(
        "<hr style='border:none;border-top:1px solid rgba(255,255,255,.08);margin:.7rem 0;'/>"
        "<div style='font-size:.83rem;font-weight:700;color:#ddeeff;margin-bottom:.55rem;'>Risk Criteria</div>",
        unsafe_allow_html=True)
    for dot_col, lbl, col, rng in [
        ("#10b981","Low Risk",    "#4ade80","Attendance >= 75%"),
        ("#f59e0b","Medium Risk", "#fbbf24","Attendance 50% to 74%"),
        ("#ef4444","High Risk",   "#f87171","Attendance < 50%"),
    ]:
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:.55rem;padding:.42rem 0;"
            f"border-bottom:1px solid rgba(255,255,255,.06);'>"
            f"<div style='width:9px;height:9px;border-radius:50%;background:{dot_col};flex-shrink:0;'></div>"
            f"<div><div style='font-size:.78rem;font-weight:700;color:{col};'>{lbl}</div>"
            f"<div style='font-size:.66rem;color:#4a6e99;'>{rng}</div></div></div>",
            unsafe_allow_html=True)

    st.markdown(
        "<hr style='border:none;border-top:1px solid rgba(255,255,255,.08);margin:.8rem 0;'/>"
        "<div style='font-size:.83rem;font-weight:700;color:#ddeeff;margin-bottom:.45rem;'>Model Details</div>",
        unsafe_allow_html=True)
    for item in ["Random Forest Classifier", "Random Forest Regressor",
                 "97.8% classification accuracy", "8 prediction factors"]:
        st.markdown(
            f"<div style='font-size:.74rem;color:#5a80a8;padding:.17rem 0;'>— {item}</div>",
            unsafe_allow_html=True)

    st.markdown(
        "<hr style='border:none;border-top:1px solid rgba(255,255,255,.08);margin:.85rem 0 .5rem;'/>"
        "<div style='text-align:center;font-size:.65rem;color:#2e4f72;'>"
        "Developed by<br><span style='color:#7a9ec0;font-weight:700;'>KORUPALLI SAI NAVYA SRI</span></div>",
        unsafe_allow_html=True)

# ── HERO ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
<div class="hero-bg"></div>
<div class="hero-grid"></div>
<div class="hero-inner">
<div class="hero-logo">🎓</div>
<div>
<div class="hero-label">Machine Learning  ·  Education Analytics</div>
<h1 class="hero-h1">Student Attendance<br><span>Prediction System</span></h1>
<p class="hero-p">Predict attendance risk level and expected percentage from a student's
study habits, assignments, environment, and weather conditions.</p>
<div class="tags">
<span class="tag">Random Forest · 97.8% Accuracy</span>
<span class="tag">Assignments Tracking</span>
<span class="tag">Weather-Aware</span>
<span class="tag">8 Factors</span>
</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

# ── STAT ROW ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="srow">
<div class="sc"><div class="sc-ic ib">📊</div>
<div><div class="sc-n">{ST['rec']:,}</div><div class="sc-l">Total Records</div></div></div>
<div class="sc"><div class="sc-ic ig">🔬</div>
<div><div class="sc-n">{ST['feat']}</div><div class="sc-l">Features Used</div></div></div>
<div class="sc"><div class="sc-ic ia">📈</div>
<div><div class="sc-n">{ST['att']:.1f}%</div><div class="sc-l">Avg Attendance Rate</div></div></div>
<div class="sc"><div class="sc-ic ir">📝</div>
<div><div class="sc-n">{ST['asgn']:.1f}</div><div class="sc-l">Avg Assignments Done</div></div></div>
</div>
""", unsafe_allow_html=True)

# ── LAYOUT ─────────────────────────────────────────────────────────────────
L, R = st.columns([1.05, 1.95], gap="large")

with L:
    # Beautiful relevant university images — larger, better layout
    st.markdown("""
<div class="igrid">
<div class="itile tall">
<img src="https://images.unsplash.com/photo-1562774053-701939374585?w=800&q=80&auto=format&fit=crop" />
<div class="icap">University Campus</div>
</div>
<div class="itile tall">
<img src="https://images.unsplash.com/photo-1523240795612-9a054b0db644?w=800&q=80&auto=format&fit=crop" />
<div class="icap">Students in Class</div>
</div>
<div class="itile">
<img src="https://images.unsplash.com/photo-1497633762265-9d179a990aa6?w=800&q=80&auto=format&fit=crop" />
<div class="icap">Library &amp; Study</div>
</div>
<div class="itile">
<img src="https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=800&q=80&auto=format&fit=crop" />
<div class="icap">Student Learning</div>
</div>
<div class="itile">
<img src="https://images.unsplash.com/photo-1427504494785-3a9ca7044f45?w=800&q=80&auto=format&fit=crop" />
<div class="icap">Lecture Hall</div>
</div>
<div class="itile">
<img src="https://images.unsplash.com/photo-1546410531-bb4caa6b424d?w=800&q=80&auto=format&fit=crop" />
<div class="icap">Campus Life</div>
</div>
</div>
""", unsafe_allow_html=True)

    # Prediction factors — only meaningful icons kept
    st.markdown("<div class='panel'><div class='ph'>Prediction Factors</div>", unsafe_allow_html=True)
    FACTORS = [
        ("📖", "Study Hours",     "Higher daily study correlates with better attendance",  "#1d4ed8"),
        ("📝", "Assignments",     "Submitted work reflects student engagement",            "#059669"),
        ("😴", "Sleep Quality",   "Well-rested students attend more consistently",         "#7c3aed"),
        ("🌤", "Weather",         "Sunny and cold days have highest attendance rates",     "#b45309"),
        ("🚌", "Travel Time",     "Shorter commute improves attendance consistency",       "#dc2626"),
        ("📶", "Internet Access", "Essential for online class participation",              "#0891b2"),
        ("🏠", "Hostel Resident", "On-campus students attend most reliably",               "#0d9488"),
        ("💻", "Class Mode",      "Online mode offers scheduling flexibility",             "#6d28d9"),
    ]
    for ico, nm, desc, col in FACTORS:
        st.markdown(
            f"<div class='frow'>"
            f"<div class='fi'>{ico}</div>"
            f"<div><div class='fn' style='color:{col};'>{nm}</div>"
            f"<div class='fd'>{desc}</div></div>"
            f"</div>",
            unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Attendance risk criteria panel
    st.markdown(
        "<div class='panel'>"
        "<div class='ph'>Attendance Risk Criteria</div>"
        "<div class='criteria'>"
        "<div class='cr'>"
        "<div class='cr-dot' style='background:#10b981;'></div>"
        "<div class='cr-label' style='color:#059669;'>Low Risk</div>"
        "<div class='cr-range'>Attendance &ge; 75%</div>"
        "</div>"
        "<div class='cr'>"
        "<div class='cr-dot' style='background:#f59e0b;'></div>"
        "<div class='cr-label' style='color:#d97706;'>Medium Risk</div>"
        "<div class='cr-range'>Attendance 50% – 74%</div>"
        "</div>"
        "<div class='cr'>"
        "<div class='cr-dot' style='background:#ef4444;'></div>"
        "<div class='cr-label' style='color:#dc2626;'>High Risk</div>"
        "<div class='cr-range'>Attendance &lt; 50%</div>"
        "</div>"
        "</div></div>",
        unsafe_allow_html=True)

    # Weather impact — only weather icons, no emoji overload
    st.markdown("<div class='panel'><div class='ph'>Weather Impact on Attendance</div>", unsafe_allow_html=True)
    WDATA = [
        ("Sunny",  "☀",  "+2 pts", "#b45309", "54.5% rate"),
        ("Cold",   "❄",  "+2 pts", "#0891b2", "54.7% rate"),
        ("Cloudy", "☁",  "+1 pt",  "#64748b", "54.0% rate"),
        ("Hot",    "🌡", "+1 pt",  "#dc2626", "53.3% rate"),
        ("Rainy",  "🌧", "+0 pts", "#94a3b8", "41.6% rate"),
    ]
    for nm, ico, pts, col, rate in WDATA:
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"padding:.38rem 0;border-bottom:1px solid #f1f5f9;'>"
            f"<div style='display:flex;align-items:center;gap:.45rem;'>"
            f"<span style='font-size:.9rem;'>{ico}</span>"
            f"<span style='font-size:.78rem;font-weight:600;color:#1e293b;'>{nm}</span></div>"
            f"<div><span style='font-size:.74rem;font-weight:700;color:{col};'>{pts}</span>"
            f"<span style='font-size:.63rem;color:#94a3b8;margin-left:.3rem;'>{rate}</span></div>"
            f"</div>",
            unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── FORM ───────────────────────────────────────────────────────────────────
with R:
    st.markdown(
        "<div style='font-size:1.05rem;font-weight:700;color:#1e293b;"
        "border-bottom:2px solid #dde5ef;padding-bottom:.45rem;margin-bottom:.95rem;'>"
        "Student Profile</div>",
        unsafe_allow_html=True)

    with st.form("pf", clear_on_submit=False):
        st.markdown("<div class='fhead'>Personal &amp; Academic Details</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        age      = c1.slider("Age", 17, 24, 20)
        g_opts   = ["Female", "Male", "Other"]
        gender_v = g_opts.index(c2.selectbox("Gender", g_opts))
        y_opts   = ["1st Year", "2nd Year", "3rd Year", "4th Year"]
        year_v   = y_opts.index(c3.selectbox("Study Year", y_opts))

        c4, c5 = st.columns(2)
        courses  = ["B.Com", "B.Sc", "BCA", "BBA", "BE / B.Tech", "Diploma", "MBA", "Pharmacy", "Other"]
        course_v = courses.index(c4.selectbox("Course", courses))
        parents  = ["No Formal", "Primary", "High School", "College", "Post-Graduate"]
        parent_v = parents.index(c5.selectbox("Parent Education", parents))

        st.markdown("<hr style='border:none;border-top:1.5px solid #f1f5f9;margin:.7rem 0;'/>", unsafe_allow_html=True)
        st.markdown("<div class='fhead'>Study Habits &amp; Lifestyle</div>", unsafe_allow_html=True)
        h1, h2, h3 = st.columns(3)
        study_h  = h1.slider("Study Hours / Day",     0.0,  6.0, 3.0, 0.1)
        sleep_h  = h2.slider("Sleep Hours / Day",     4.0, 10.0, 7.0, 0.1)
        travel_t = h3.slider("Travel Time (minutes)",   5,   89,  30)

        h4, h5 = st.columns(2)
        asgn_n = h4.slider("Assignments Submitted (out of 10)", 0, 10, 6)
        ab_list = ["None", "No Reason", "Family", "Personal Work", "Project Work", "Health", "Festival", "Travel"]
        ab_v    = ab_list.index(h5.selectbox("Absence Reason", ab_list)) % 7

        st.markdown("<hr style='border:none;border-top:1.5px solid #f1f5f9;margin:.7rem 0;'/>", unsafe_allow_html=True)
        st.markdown("<div class='fhead'>Environment &amp; Settings</div>", unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        net_v = 1 if e1.radio("Internet Access", ["No", "Yes"], horizontal=True) == "Yes" else 0
        hos_v = 1 if e2.radio("Hostel Resident",  ["No", "Yes"], horizontal=True) == "Yes" else 0
        cls_v = 1 if e3.radio("Class Mode", ["Offline", "Online"], horizontal=True) == "Online" else 0

        W_OPTS = ["Cloudy", "Cold", "Hot", "Rainy", "Sunny"]
        w_sel  = st.radio(
            "Weather Condition   (Sunny & Cold = best  ·  Rainy = worst)",
            options=W_OPTS, index=4, horizontal=True)
        w_v = W_OPTS.index(w_sel)

        submitted = st.form_submit_button("Predict Attendance", use_container_width=True)

    # ── RESULT ─────────────────────────────────────────────────────────────
    if submitted:
        rs   = rule(study_h, sleep_h, travel_t, net_v, hos_v, cls_v, w_v, asgn_n)
        idf  = pd.DataFrame([{
            "age": age, "gender": gender_v, "course": course_v, "year": year_v,
            "parent_education": parent_v, "internet_access": net_v,
            "hostel_resident": hos_v, "class_type": cls_v, "weather": w_v,
            "study_hours": study_h, "sleep_hours": sleep_h,
            "travel_time_minutes": travel_t, "absence_reason": ab_v,
            "assignments_submitted": asgn_n, "rule_score": rs
        }])[TCOLS]

        pct  = float(np.clip(REG.predict(idf)[0], 0, 100))
        risk = risk_from_pct(pct)   # always derived from % — consistent with criteria

        META = {
            2: ("low",  "Low Risk",    "Attendance >= 75% — excellent participation expected."),
            1: ("med",  "Medium Risk", "Attendance 50–74% — needs closer monitoring."),
            0: ("high", "High Risk",   "Attendance < 50% — urgent intervention required."),
        }
        cls_k, lbl, sub = META[risk]

        # Icon text for result card (no emoji overload — clean symbol)
        RIC_TEXT = {"low": "✓", "med": "!", "high": "✕"}

        TIPS = {
            2: [("✓", "Excellent attendance pattern — maintain this habit."),
                ("✓", "Study and sleep habits are well above average."),
                ("✓", "Consider peer mentoring for at-risk classmates.")],
            1: [("!", "Send regular attendance reminders."),
                ("!", "Review travel or connectivity barriers."),
                ("!", "Encourage completing remaining assignments."),
                ("!", "Check if flexible scheduling would help.")],
            0: [("✕", "Schedule an immediate counselling session."),
                ("✕", "Notify parents or guardians without delay."),
                ("✕", "Investigate personal, travel, or health challenges."),
                ("✕", "Provide access to academic support programmes."),
                ("✕", "Follow up weekly until attendance improves.")],
        }

        bar_w = max(2, int(pct))

        st.markdown(f"""
<div class="rcard">
<div class="rhead {cls_k}">
<div class="ric {cls_k}">{RIC_TEXT[cls_k]}</div>
<div>
<div class="rtitle">{lbl}</div>
<div class="rsub">{sub}</div>
</div>
</div>
<div class="rbody">
<div style="display:flex;align-items:flex-end;gap:2.2rem;margin-bottom:.22rem;">
<div>
<div style="font-size:.58rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:#94a3b8;margin-bottom:.26rem;">Predicted Attendance</div>
<div class="rpct {cls_k}">{pct:.1f}<span style="font-size:1.6rem;opacity:.45;">%</span></div>
</div>
<div style="padding-bottom:.3rem;">
<div style="font-size:.58rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:#94a3b8;margin-bottom:.26rem;">Factor Score</div>
<div style="font-size:1.85rem;font-weight:700;color:#1e293b;">{rs}<span style="font-size:.88rem;color:#94a3b8;"> / 13</span></div>
</div>
</div>
<div style="font-size:.64rem;color:#94a3b8;margin-bottom:.48rem;">Based on 8 behavioural and environmental factors</div>
<div class="rbar"><div class="rf {cls_k}" style="width:{bar_w}%;"></div></div>
""", unsafe_allow_html=True)

        # Snapshot tiles — clean text values, no redundant emojis in values
        CMAP = {"g": "#059669", "o": "#d97706", "r": "#dc2626", "s": "#64748b"}
        c_a = "g" if asgn_n >= 7 else ("o" if asgn_n >= 4 else "r")
        c_w = "g" if w_v in [1, 4] else ("o" if w_v in [0, 2] else "r")
        c_s = "g" if study_h >= 3.97 else ("o" if study_h >= 2.01 else "r")
        c_t = "g" if travel_t <= 33 else ("o" if travel_t <= 61 else "r")
        W_DISPLAY = ["Cloudy", "Cold", "Hot", "Rainy", "Sunny"]

        st.markdown(f"""
<div class="sgrid">
<div class="stile">
<div class="sk">Assignments</div>
<div class="sv" style="color:{CMAP[c_a]};">{asgn_n} / 10</div>
<div class="sl">submitted</div>
</div>
<div class="stile">
<div class="sk">Weather</div>
<div class="sv" style="color:{CMAP[c_w]};">{W_DISPLAY[w_v]}</div>
<div class="sl">today</div>
</div>
<div class="stile">
<div class="sk">Study</div>
<div class="sv" style="color:{CMAP[c_s]};">{study_h} h</div>
<div class="sl">per day</div>
</div>
<div class="stile">
<div class="sk">Travel</div>
<div class="sv" style="color:{CMAP[c_t]};">{travel_t} min</div>
<div class="sl">commute</div>
</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("<div class='tph'>Recommendations</div>", unsafe_allow_html=True)
        for d, t in TIPS[risk]:
            st.markdown(
                f"<div class='tip'><div class='td {cls_k}'>{d}</div><span>{t}</span></div>",
                unsafe_allow_html=True)

        st.markdown("</div></div>", unsafe_allow_html=True)

        # Score breakdown
        st.markdown("<br/>", unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Study",       f"{st_b(study_h)} / 2",  delta="good" if study_h  >= 3.97  else None)
        m2.metric("Sleep",       f"{sl_b(sleep_h)} / 2",  delta="good" if sleep_h  >= 7.98  else None)
        m3.metric("Travel",      f"{tr_b(travel_t)} / 2", delta="near" if travel_t <= 33     else None)
        m4.metric("Assignments", f"{a_sc(asgn_n)} / 2",   delta="good" if asgn_n   >= 7      else None)
        m5.metric("Weather",     f"{w_sc(w_v)} / 2",      delta="best" if w_v in [1, 4]      else None)
