# app.py - ChainGuard Streamlit App (Cleaned + Fully Fixed)
import streamlit as st
import pandas as pd
import numpy as np
import pickle, joblib, os, hashlib, hmac
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# -------------------------
# Config / Paths
# -------------------------
st.set_page_config(page_title="ChainGuard · CyberShield", page_icon="🛡️", layout="wide")
MODEL_PKL = "chainguard_model.pkl"
SCALER_PKL = "scaler.pkl"
IMPUTER_JOBLIB = "iterative_imputer.joblib"
ISO_JOBLIB = "iso_model.joblib"
SAMPLE_CSV_PATH = "/mnt/data/hello.csv"

# -------------------------
# CSS (SAFE CYBERPUNK)
# -------------------------
st.markdown("""
<style>
body { background: linear-gradient(135deg,#050014 0%, #0b0224 100%); color: #cfefff; }
.header { padding:16px; border-radius:8px; background: rgba(14,10,30,0.6); border:1px solid rgba(158,240,255,0.06); }
.holo { background: linear-gradient(135deg, rgba(158,240,255,0.02), rgba(255,0,255,0.01)); padding:12px; border-radius:10px; border:1px solid rgba(158,240,255,0.06); }
.metric-card { padding:12px; border-radius:8px; background: rgba(10,6,30,0.6); border:1px solid rgba(158,240,255,0.04); }
.risk-badge { padding:6px 10px; border-radius:8px; font-weight:700; text-align:center; }
.critical { background: linear-gradient(135deg,#ff416c,#ff4b2b); color:white; }
.high { background: linear-gradient(135deg,#ffb75e,#ed8f03); color:#111; }
.medium { background: linear-gradient(135deg,#ffd89b,#19547b); color:white; }
.low { background: linear-gradient(135deg,#9be15d,#00e3ae); color:#111; }
.normal { background: rgba(255,255,255,0.03); color:#cfefff; border:1px solid rgba(158,240,255,0.03); }
.section-header { font-size:22px; font-weight:700; margin-top:10px; }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Utility functions
# -------------------------
def load_saved_model(pkl_path="chainguard_model.pkl"):
    """Loads model, scaler, and feature list from the single pickle bundle."""
    if not os.path.exists(pkl_path):
        return None, None, None

    with open(pkl_path, "rb") as f:
        saved = pickle.load(f)

    # Extract components from dict
    model = saved.get("model")
    scaler = saved.get("scaler")
    feature_cols = saved.get("feature_columns")

    # Safety: fallback if feature columns missing
    if not feature_cols:
        feature_cols = [f"feature_{i}" for i in range(1, 166)]

    return model, scaler, feature_cols

    if not os.path.exists(pkl_path):
        return None, None, None

    with open(pkl_path, "rb") as f:
        saved = pickle.load(f)

    model = saved.get("model") or saved
    scaler = saved.get("scaler") or (joblib.load(SCALER_PKL) if os.path.exists(SCALER_PKL) else None)

    feature_cols = saved.get("feature_columns") or [f"feature_{i}" for i in range(1,166)]

    if feature_cols and feature_cols[0] in ("txId", "time_step"):
        feature_cols = [c for c in feature_cols if c.startswith("feature_")]

    return model, scaler, feature_cols


def load_imputer(path="iterative_imputer.joblib"):
    if os.path.exists(path):
        return joblib.load(path)
    else:
        st.error("Imputer not found. Predictions will be inaccurate.")
        return None


def hmac_hash_val(x, secret=b"chainguard_secret"):
    try:
        return hashlib.sha256(hmac.new(secret, str(x).encode(), hashlib.sha256).hexdigest().encode()).hexdigest()[:16]
    except:
        return str(x)


def risk_score_from_prob(p):
    score = (np.log10(p + 1e-6) + 6) * 20
    return float(min(100, max(0, score)))


def alert_from_score(score):
    if score >= 80: return ("CRITICAL", "critical")
    if score >= 60: return ("HIGH", "high")
    if score >= 40: return ("MEDIUM", "medium")
    if score >= 20: return ("LOW", "low")
    return ("NORMAL", "normal")


# -------------------------
# Load artifacts
# -------------------------
model, scaler, feature_cols = load_saved_model()
imputer = load_imputer()
iso_model = joblib.load(ISO_JOBLIB) if os.path.exists(ISO_JOBLIB) else None


# -------------------------
# CSV LOADER (FIXED)
# -------------------------
def load_uploaded_csv(uploaded):
    if uploaded is None:
        st.error("Upload a CSV first.")
        st.stop()

    try:
        df = pd.read_csv(uploaded, header=None)
    except:
        df = pd.read_csv(uploaded)

    # Case 1: txId + time_step + features
    if df.shape[1] == len(feature_cols) + 2:
        df.columns = ["txId", "time_step"] + feature_cols
        return df

    # Case 2: only features
    if df.shape[1] == len(feature_cols):
        df.columns = feature_cols
        df.insert(0, "txId", ["—"] * len(df))
        df.insert(1, "time_step", ["—"] * len(df))
        return df

    st.error(f"Expected {len(feature_cols)} or {len(feature_cols)+2} columns, got {df.shape[1]}")
    st.stop()


# -------------------------
# Impute + Predict Helper
# -------------------------
def impute_and_predict(df_feats):
    missing = [c for c in feature_cols if c not in df_feats.columns]
    for c in missing:
        df_feats[c] = np.nan

    df_feats = df_feats[feature_cols].astype(float)

    if imputer:
        df_feats = pd.DataFrame(imputer.transform(df_feats), columns=feature_cols)

    if scaler:
        Xs = scaler.transform(df_feats)
    else:
        Xs = df_feats.values

    if model:
        prob = model.predict_proba(Xs)[:, 1]
        pred = model.predict(Xs)
    else:
        prob = np.zeros(len(df_feats))
        pred = np.zeros(len(df_feats))

    if iso_model:
        iso = iso_model.predict(Xs)
    else:
        iso = np.ones(len(df_feats))

    return prob, pred, iso


# -------------------------
# HEADER
# -------------------------
st.markdown(
    f"<div class='header'><h1>⚡ ChainGuard · CyberShield</h1>"
    f"<div style='font-size:13px;color:#9ef0ff'>AI-Powered DeFi Transaction Fraud Detection</div></div>",
    unsafe_allow_html=True
)

status = "ONLINE" if model else "OFFLINE"
st.markdown(
    f"<div class='holo'><b>Model Status:</b> {status} &nbsp;&nbsp;"
    f"Imputer: {'loaded' if imputer else 'missing'}</div>",
    unsafe_allow_html=True
)

st.markdown("---")


# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.title("ChainGuard Controls")
obfuscate = st.sidebar.checkbox("Obfuscate IDs", value=True)
mode = st.sidebar.radio("Mode", ["Single Transaction", "Batch Predict", "Visualize History"])
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])


# ================================================================
# MODE 1 — SINGLE TRANSACTION
# ================================================================
if mode == "Single Transaction":

    st.subheader("🔍 Single Transaction Analyzer")

    c1, c2, c3 = st.columns(3)
    with c1:
        v = st.number_input("Value transferred", value=0.0)
        gas_used = st.number_input("Gas used", value=21000)
        gas_price = st.number_input("Gas price", value=50.0)
    with c2:
        sender = st.number_input("Sender score", value=70.0)
        receiver = st.number_input("Receiver score", value=60.0)
        calls = st.number_input("Contract calls", value=0)
    with c3:
        is_contract = st.selectbox("Smart Contract?", [0,1])
        txid = st.text_input("Transaction ID")
        ts = st.number_input("Time Step", value=0)

    if st.button("Analyze Transaction"):
        fv = pd.DataFrame(columns=feature_cols, index=[0])
        fv.iloc[0,0:7] = [v, gas_used, gas_price, sender, receiver, calls, is_contract]

        prob, pred, iso = impute_and_predict(fv)

        score = risk_score_from_prob(prob[0])
        alert, key = alert_from_score(score)

        st.markdown("<div class='holo'>", unsafe_allow_html=True)
        st.write("**Fraud Probability:**", round(prob[0], 4))
        st.write("**Risk Score:**", f"{score:.1f}/100")
        st.write("**Class:**", "FRAUD" if pred[0]==1 else "NORMAL")
        st.write("**Unsupervised anomaly:**", "YES" if iso[0]==-1 else "NO")
        st.markdown(f"<div class='risk-badge {key}'>{alert}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.stop()


# ================================================================
# MODE 2 & 3 — BATCH + VISUALIZATION
# ================================================================
df = load_uploaded_csv(uploaded)

if mode in ["Batch Predict", "Visualize History"]:

    st.subheader("📊 Batch Dataset Preview")
    st.write(f"Rows: {len(df)}")
    st.dataframe(df.head(), use_container_width=True)

    # Obfuscate only metadata
    if obfuscate:
        df["txId"] = df["txId"].apply(hmac_hash_val)
        df["time_step"] = df["time_step"].apply(hmac_hash_val)

    # Extract features
    X = df[feature_cols]

    # Predict
    prob, pred, iso = impute_and_predict(X)

    df["fraud_probability"] = prob
    df["prediction"] = pred
    df["risk_score"] = df["fraud_probability"].apply(risk_score_from_prob)
    df["alert"] = df["risk_score"].apply(lambda s: alert_from_score(s)[0])
    df["unsupervised_anomaly"] = (iso == -1).astype(int)

    # -------------------------
    # SUMMARY CARDS
    # -------------------------
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", len(df))
    c2.metric("Avg Risk", f"{df['risk_score'].mean():.2f}")
    c3.metric("Max Risk", f"{df['risk_score'].max():.2f}")

    # -------------------------
    # TOP 10 RISKIEST
    # -------------------------
    st.markdown("### 🎯 Top 10 Highest Risk Transactions")
    top10 = df.nlargest(10, "risk_score")
    st.dataframe(top10[["txId","time_step","fraud_probability","risk_score","prediction","alert"]])

    st.download_button("Download Top 10", top10.to_csv(index=False),
                       file_name="top10_riskiest.csv", mime="text/csv")

    # -------------------------
    # GRAPHS
    # -------------------------
    viz1, viz2 = st.columns(2)

    with viz1:
        fig = px.histogram(df, x="risk_score", nbins=40)
        st.plotly_chart(fig, use_container_width=True)

    with viz2:
        counts = df["prediction"].value_counts().rename(index={0:"Normal",1:"Fraud"})
        fig2 = px.pie(names=counts.index, values=counts.values, hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)


# -------------------------
# FOOTER
# -------------------------
st.markdown("---")
st.markdown("<div style='text-align:center;opacity:0.6'>ChainGuard · CyberShield</div>", unsafe_allow_html=True)
