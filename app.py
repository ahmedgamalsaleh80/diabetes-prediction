"""
app.py
------
Streamlit GUI for the Diabetes Prediction System.

Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import sys
import os

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Background */
    .stApp {
        background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 50%, #0f1117 100%);
        color: #e8ecf4;
    }

    /* Title styling */
    h1 {
        font-family: 'Syne', sans-serif !important;
        font-weight: 800 !important;
        letter-spacing: -1px !important;
    }
    h2, h3 {
        font-family: 'Syne', sans-serif !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b2e 0%, #1e2540 100%);
        border-right: 1px solid #2d3654;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2540, #252d4a);
        border: 1px solid #2d3654;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 500;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }
    .metric-value {
        font-family: 'Syne', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #ccd6f6;
    }

    /* Result card — diabetic */
    .result-diabetic {
        background: linear-gradient(135deg, #2d1a1a, #3d1f1f);
        border: 2px solid #e74c3c;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    /* Result card — healthy */
    .result-healthy {
        background: linear-gradient(135deg, #1a2d1a, #1f3d1f);
        border: 2px solid #2ecc71;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .result-title {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .result-subtitle {
        font-size: 0.9rem;
        color: #8892b0;
    }

    /* Risk badges */
    .badge-low    { background:#1a3d2b; color:#2ecc71; border:1px solid #2ecc71; border-radius:20px; padding:4px 16px; font-weight:600; display:inline-block; }
    .badge-medium { background:#3d3a1a; color:#f39c12; border:1px solid #f39c12; border-radius:20px; padding:4px 16px; font-weight:600; display:inline-block; }
    .badge-high   { background:#3d1a1a; color:#e74c3c; border:1px solid #e74c3c; border-radius:20px; padding:4px 16px; font-weight:600; display:inline-block; }

    /* Outlier warning */
    .outlier-warn {
        background: linear-gradient(135deg, #3d2d1a, #4a341a);
        border: 1px solid #f39c12;
        border-radius: 10px;
        padding: 14px 20px;
        color: #f39c12;
        font-weight: 500;
    }
    .outlier-ok {
        background: linear-gradient(135deg, #1a2d2d, #1a3535);
        border: 1px solid #1abc9c;
        border-radius: 10px;
        padding: 14px 20px;
        color: #1abc9c;
        font-weight: 500;
    }

    /* Feature bar */
    .feat-bar-container { margin: 6px 0; }
    .feat-bar-label { font-size: 0.8rem; color: #8892b0; margin-bottom: 3px; }
    .feat-bar-track { background: #1e2540; border-radius: 4px; height: 8px; }
    .feat-bar-fill-pos { background: linear-gradient(90deg, #e74c3c, #e17055); border-radius: 4px; height: 8px; }
    .feat-bar-fill-neg { background: linear-gradient(90deg, #2ecc71, #00b894); border-radius: 4px; height: 8px; }

    /* Slider labels */
    .stSlider label { color: #a8b2d8 !important; font-weight: 500; }

    /* Number input */
    .stNumberInput label { color: #a8b2d8 !important; font-weight: 500; }

    /* Divider */
    hr { border-color: #2d3654 !important; margin: 20px 0 !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 14px 32px !important;
        width: 100% !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102,126,234,0.4) !important;
    }

    /* Info boxes */
    .info-box {
        background: #1e2540;
        border-left: 3px solid #667eea;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.85rem;
        color: #a8b2d8;
    }
</style>
""", unsafe_allow_html=True)


# ── Model Initialization (cached) ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Train and cache the model (runs only once per session)."""
    from model import DiabetesModel
    m = DiabetesModel()
    metrics = m.train("data/diabetes.csv")
    return m, metrics


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
        <div style='font-size:3rem;'>🩺</div>
        <div style='font-family:Syne,sans-serif; font-size:1.1rem; font-weight:700; color:#ccd6f6;'>
            DiabPredict
        </div>
        <div style='font-size:0.75rem; color:#8892b0; margin-top:4px;'>
            ML System — Academic Project
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("#### 🧠 ML Pipeline")
    components = [
        ("🔧", "Preprocessing", "Z-score + Mean Imputation"),
        ("📍", "K-Means", "Risk Clustering (k=3)"),
        ("🔍", "DBSCAN", "Outlier Detection"),
        ("⚡", "Linear SVM", "Hinge Loss + Gradient Descent"),
    ]
    for icon, name, desc in components:
        st.markdown(f"""
        <div class='info-box'>
            <strong>{icon} {name}</strong><br>{desc}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 Model Status")
    with st.spinner("Training model..."):
        model, metrics = load_model()

    for metric, val in metrics.items():
        if metric not in ("TP", "TN", "FP", "FN"):
            color = "#2ecc71" if val > 0.7 else "#f39c12" if val > 0.5 else "#e74c3c"
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; padding:6px 0;
                        border-bottom:1px solid #2d3654;'>
                <span style='color:#8892b0; font-size:0.85rem;'>{metric}</span>
                <span style='color:{color}; font-weight:600; font-size:0.85rem;'>{val:.2%}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style='margin-top:12px; font-size:0.75rem; color:#636e8a; text-align:center;'>
        TP={metrics['TP']} · TN={metrics['TN']} · FP={metrics['FP']} · FN={metrics['FN']}
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ──────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='margin-bottom:4px;'>🩺 Diabetes Prediction System</h1>
<p style='color:#8892b0; font-size:0.95rem; margin-bottom:30px;'>
    Enter patient medical data below. The system uses a <strong>Linear SVM</strong> trained from scratch,
    with <strong>K-Means</strong> risk clustering and <strong>DBSCAN</strong> anomaly detection.
</p>
""", unsafe_allow_html=True)

# ── Input Form ────────────────────────────────────────────────────────────────
st.markdown("### 📋 Patient Medical Data")

col1, col2, col3, col4 = st.columns(4)

with col1:
    pregnancies = st.number_input(
        "Pregnancies", min_value=0, max_value=20, value=3,
        help="Number of times pregnant"
    )
    glucose = st.number_input(
        "Glucose (mg/dL)", min_value=0, max_value=300, value=120,
        help="Plasma glucose concentration (2-hour oral glucose tolerance test)"
    )

with col2:
    blood_pressure = st.number_input(
        "Blood Pressure (mmHg)", min_value=0, max_value=200, value=70,
        help="Diastolic blood pressure"
    )
    skin_thickness = st.number_input(
        "Skin Thickness (mm)", min_value=0, max_value=100, value=20,
        help="Triceps skin fold thickness"
    )

with col3:
    insulin = st.number_input(
        "Insulin (μU/mL)", min_value=0, max_value=1000, value=80,
        help="2-hour serum insulin"
    )
    bmi = st.number_input(
        "BMI (kg/m²)", min_value=0.0, max_value=70.0, value=28.0, step=0.1,
        help="Body mass index"
    )

with col4:
    dpf = st.number_input(
        "Diabetes Pedigree", min_value=0.0, max_value=3.0, value=0.5, step=0.001,
        help="Diabetes Pedigree Function (genetic risk score)"
    )
    age = st.number_input(
        "Age (years)", min_value=1, max_value=120, value=35,
        help="Patient age"
    )

st.markdown("---")

# ── Predict Button ─────────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("🔬 Run Prediction")

# ── Results ───────────────────────────────────────────────────────────────────
if predict_clicked:
    feature_values = [
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, age
    ]

    with st.spinner("Analyzing patient data..."):
        result = model.predict(feature_values)

    st.markdown("---")
    st.markdown("### 🎯 Prediction Results")

    # ── Main result card ──────────────────────────────────────────────────
    res_col, risk_col, out_col = st.columns([2, 1.5, 1.5])

    with res_col:
        is_diabetic = result["prediction"] == 1
        card_class = "result-diabetic" if is_diabetic else "result-healthy"
        icon = "⚠️" if is_diabetic else "✅"
        color = "#e74c3c" if is_diabetic else "#2ecc71"
        label = result["label"].upper()

        st.markdown(f"""
        <div class='{card_class}'>
            <div style='font-size:2.5rem; margin-bottom:8px;'>{icon}</div>
            <div class='result-title' style='color:{color};'>{label}</div>
            <div class='result-subtitle'>
                SVM Decision Score: {result['confidence']:+.3f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with risk_col:
        risk = result["risk_level"]
        badge_class = {
            "Low Risk": "badge-low",
            "Medium Risk": "badge-medium",
            "High Risk": "badge-high"
        }.get(risk, "badge-medium")
        risk_icon = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}.get(risk, "🟡")

        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>K-Means Risk Level</div>
            <div style='font-size:2rem; margin:10px 0;'>{risk_icon}</div>
            <div><span class='{badge_class}'>{risk}</span></div>
            <div style='font-size:0.75rem; color:#636e8a; margin-top:10px;'>
                Cluster-based patient grouping
            </div>
        </div>
        """, unsafe_allow_html=True)

    with out_col:
        is_out = result["is_outlier"]
        out_icon = "⚠️" if is_out else "✔️"
        out_text = "Outlier Detected" if is_out else "Normal Record"
        out_desc = "Abnormal medical values" if is_out else "Within expected range"
        out_class = "outlier-warn" if is_out else "outlier-ok"

        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>DBSCAN Detection</div>
            <div style='font-size:2rem; margin:10px 0;'>{out_icon}</div>
            <div class='{out_class}'>{out_text}</div>
            <div style='font-size:0.75rem; color:#636e8a; margin-top:10px;'>
                {out_desc}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Feature Importance ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Feature Analysis")
    feat_col, exp_col = st.columns([2, 1])

    with feat_col:
        st.markdown("**SVM Feature Weights** *(how each feature contributes to prediction)*")
        importance = model.get_feature_importance()
        max_abs = max(abs(v) for v in importance.values()) + 1e-10
        feature_labels = {
            "Pregnancies": "🤰 Pregnancies",
            "Glucose": "🍬 Glucose",
            "BloodPressure": "💉 Blood Pressure",
            "SkinThickness": "🏃 Skin Thickness",
            "Insulin": "💊 Insulin",
            "BMI": "⚖️ BMI",
            "DiabetesPedigreeFunction": "🧬 Diabetes Pedigree",
            "Age": "🎂 Age"
        }

        for feat, weight in sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True):
            bar_width = int(abs(weight) / max_abs * 100)
            fill_class = "feat-bar-fill-pos" if weight > 0 else "feat-bar-fill-neg"
            direction = "↑ increases risk" if weight > 0 else "↓ decreases risk"
            label = feature_labels.get(feat, feat)
            user_val = feature_values[list(importance.keys()).index(feat)]

            st.markdown(f"""
            <div class='feat-bar-container'>
                <div style='display:flex; justify-content:space-between;'>
                    <div class='feat-bar-label'>{label}</div>
                    <div style='font-size:0.75rem; color:#636e8a;'>
                        {direction} · w={weight:+.4f} · val={user_val}
                    </div>
                </div>
                <div class='feat-bar-track'>
                    <div class='{fill_class}' style='width:{bar_width}%;'></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with exp_col:
        st.markdown("**How it works**")
        st.markdown(f"""
        <div class='info-box'>
            <strong>⚡ Linear SVM</strong><br>
            Learns a hyperplane separating diabetic from non-diabetic patients.
            Decision = sign(w·x + b)<br><br>
            Score: <code>{result['confidence']:+.4f}</code><br>
            {'Above 0 → Diabetic' if result['confidence'] > 0 else 'Below 0 → Non-Diabetic'}
        </div>
        <div class='info-box' style='margin-top:10px;'>
            <strong>📍 K-Means Cluster</strong><br>
            Groups patients by medical similarity.
            3 centroids learned from training data.
            <br><br>Risk: <strong>{result['risk_level']}</strong>
        </div>
        <div class='info-box' style='margin-top:10px;'>
            <strong>🔍 DBSCAN</strong><br>
            Checks if this record is in a dense region
            (eps=2.0, min_samples=5).
            <br><br>Status: <strong>{'⚠️ Outlier' if result['is_outlier'] else '✔️ Normal'}</strong>
        </div>
        """, unsafe_allow_html=True)

    # ── Summary line ──────────────────────────────────────────────────────
    st.markdown("---")
    out_str = "⚠️ Abnormal record detected" if result["is_outlier"] else "✔️ Normal record"
    st.markdown(f"""
    <div style='background:#1e2540; border-radius:10px; padding:16px 22px;
                border:1px solid #2d3654; font-size:0.9rem; color:#a8b2d8;'>
        <strong style='color:#ccd6f6;'>📋 Summary:</strong>
        Patient is predicted to be <strong style='color:{"#e74c3c" if is_diabetic else "#2ecc71"};'>
        {result['label']}</strong>
        with <strong>{result['risk_level']}</strong> (K-Means clustering).
        {out_str} (DBSCAN).
        SVM confidence score: <code>{result['confidence']:+.4f}</code>
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Landing state ──────────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding:60px 20px; color:#636e8a;'>
        <div style='font-size:4rem; margin-bottom:16px;'>🔬</div>
        <div style='font-family:Syne,sans-serif; font-size:1.2rem; color:#8892b0; font-weight:600;'>
            Enter patient data and click "Run Prediction"
        </div>
        <div style='font-size:0.85rem; margin-top:8px; max-width:500px; margin-left:auto; margin-right:auto;'>
            This system uses a Linear SVM trained with hinge loss, K-Means for risk clustering,
            and DBSCAN for outlier detection — all implemented from scratch with NumPy.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:30px; color:#636e8a; font-size:0.75rem; border-top:1px solid #2d3654; margin-top:40px;'>
    🎓 Academic ML Project · NumPy-only implementation · Linear SVM + K-Means + DBSCAN
</div>
""", unsafe_allow_html=True)
