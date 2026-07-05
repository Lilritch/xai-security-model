"""Streamlit interface for flow analysis and model explanations."""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="XAI IDS Dashboard",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Explainable AI — Intrusion Detection System")
st.caption(
    "Submit network traffic → get prediction + SHAP + LIME explanations. "
    "Built on UNSW-NB15 dataset schema."
)

st.sidebar.header("Network Traffic Sample")
st.sidebar.markdown("Adjust values to simulate different traffic patterns.")

proto   = st.sidebar.selectbox("Protocol",  ["tcp", "udp", "icmp", "ospf"])
service = st.sidebar.selectbox("Service",   ["http", "ftp", "ssh", "dns", "smtp", "-"])
state   = st.sidebar.selectbox("State",     ["FIN", "INT", "CON", "REQ", "RST"])
dur     = st.sidebar.slider("Duration (s)", 0.0001, 3600.0, 1.0, step=0.1)
spkts   = st.sidebar.slider("Source Packets",       0, 10000, 10)
dpkts   = st.sidebar.slider("Dest Packets",         0, 10000, 10)
sbytes  = st.sidebar.slider("Source Bytes",         0, 5000000, 5000)
dbytes  = st.sidebar.slider("Dest Bytes",           0, 5000000, 5000)
rate    = st.sidebar.slider("Packet Rate",          0.0, 100000.0, 10.0)
sloss   = st.sidebar.slider("Source Packet Loss",   0, 500, 0)

st.sidebar.markdown("---")
col_a, col_b = st.sidebar.columns(2)

with col_a:
    if st.button("🔴 DoS Attack", help="Load a DoS attack example"):
        st.session_state["preset"] = "dos"

with col_b:
    if st.button("🟢 Normal", help="Load a normal traffic example"):
        st.session_state["preset"] = "normal"


payload = {
    "dur": dur, "proto": proto, "service": service, "state": state,
    "spkts": spkts, "dpkts": dpkts, "sbytes": sbytes, "dbytes": dbytes,
    "rate": rate, "sttl": 64, "dttl": 64, "sload": float(sbytes * 8),
    "dload": float(dbytes * 8), "sloss": sloss, "dloss": 0,
    "sinpkt": 0.1, "dinpkt": 0.1, "sjit": 0.01, "djit": 0.01,
    "swin": 255, "dwin": 255, "stcpb": 12345, "dtcpb": 67890,
    "tcprtt": 0.05, "synack": 0.02, "ackdat": 0.03,
    "smean": sbytes // max(spkts, 1), "dmean": dbytes // max(dpkts, 1),
    "trans_depth": 1, "response_body_len": dbytes,
    "ct_srv_src": 5, "ct_dst_ltm": 5, "ct_src_dport_ltm": 3,
    "ct_dst_sport_ltm": 3, "ct_dst_src_ltm": 5, "is_ftp_login": 0,
    "ct_ftp_cmd": 0, "ct_flw_http_mthd": 1, "ct_src_ltm": 5,
    "ct_srv_dst": 5, "is_sm_ips_ports": 0, "save_plots": False,
}

if st.session_state.get("preset") == "dos":
    payload.update({
        "proto": "icmp", "service": "-", "state": "INT",
        "spkts": 5000, "dpkts": 0, "sbytes": 2000000, "dbytes": 0,
        "rate": 95000.0, "sload": 1e9, "dload": 0,
        "sloss": 200, "dloss": 0, "sinpkt": 0.0001, "dinpkt": 0,
        "swin": 0, "dwin": 0,
    })
elif st.session_state.get("preset") == "normal":
    payload.update({
        "proto": "tcp", "service": "http", "state": "FIN",
        "spkts": 10, "dpkts": 10, "sbytes": 5000, "dbytes": 5000,
        "rate": 10.0, "sloss": 0,
    })


if st.button("🔍 Analyse Traffic", type="primary"):
    with st.spinner("Running model + SHAP + LIME explanations..."):
        try:
            resp = requests.post(f"{API_BASE}/predict", json=payload, timeout=60)
            if resp.status_code == 200:
                st.session_state["result"] = resp.json()
            else:
                st.error(f"API error {resp.status_code}: {resp.text}")
        except Exception as e:
            st.error(f"Cannot connect to API. Is it running? Error: {e}")

col1, col2 = st.columns(2)
with col1:
    if st.button("⚡ Load DoS Attack Example"):
        with st.spinner("Loading..."):
            try:
                resp = requests.get(f"{API_BASE}/predict/attack-example", timeout=60)
                if resp.status_code == 200:
                    st.session_state["result"] = resp.json()
            except Exception as e:
                st.error(str(e))
with col2:
    if st.button("✅ Load Normal Traffic Example"):
        with st.spinner("Loading..."):
            try:
                resp = requests.get(f"{API_BASE}/predict/normal-example", timeout=60)
                if resp.status_code == 200:
                    st.session_state["result"] = resp.json()
            except Exception as e:
                st.error(str(e))


if "result" not in st.session_state:
    st.info("Submit a traffic sample above to see predictions and explanations.")
    st.stop()

result = st.session_state["result"]
pred   = result["prediction"]
label  = result["label"]
conf   = result["confidence"]
probs  = result["probabilities"]

color = "#e74c3c" if pred == 1 else "#2ecc71"
st.markdown(f"""
<div style='background:{color}22; border-left:5px solid {color};
     padding:16px 20px; border-radius:8px; margin: 12px 0;'>
  <span style='font-size:28px; font-weight:700; color:{color};'>
    {"🚨 ATTACK DETECTED" if pred == 1 else "✅ NORMAL TRAFFIC"}
  </span>
  &nbsp;&nbsp;
  <span style='font-size:18px; color:#ccc;'>Confidence: {conf:.1%}</span>
</div>
""", unsafe_allow_html=True)

gauge_col1, gauge_col2 = st.columns(2)
with gauge_col1:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probs["Attack"] * 100,
        title={"text": "Attack Probability (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": "#e74c3c"},
            "steps": [
                {"range": [0,  40],  "color": "#2ecc71"},
                {"range": [40, 70],  "color": "#f1c40f"},
                {"range": [70, 100], "color": "#e74c3c"},
            ],
            "threshold": {"value": 50, "line": {"color": "white", "width": 2}},
        },
    ))
    fig_gauge.update_layout(height=250)
    st.plotly_chart(fig_gauge, use_container_width=True)

st.divider()

st.subheader("📊 SHAP Explanation — Why did the model predict this?")
st.caption("SHAP values show each feature's contribution. Positive = pushes toward Attack, Negative = toward Normal.")

shap_data = result["shap"]["top_contributions"]
if shap_data:
    shap_df = pd.DataFrame(shap_data)
    shap_df["color"] = shap_df["shap_value"].apply(
        lambda v: "#e74c3c" if v > 0 else "#2ecc71"
    )
    fig_shap = px.bar(
        shap_df,
        x="shap_value",
        y="display_name",
        orientation="h",
        color="direction",
        color_discrete_map={
            "↑ toward Attack": "#e74c3c",
            "↓ toward Normal": "#2ecc71",
        },
        title="Top Feature Contributions (SHAP)",
        labels={"shap_value": "SHAP Value", "display_name": "Feature"},
    )
    fig_shap.add_vline(x=0, line_color="white", line_width=1)
    fig_shap.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
    st.plotly_chart(fig_shap, use_container_width=True)

st.divider()

st.subheader("🔬 LIME Explanation — Conditional Rules")
st.caption("LIME builds a simple local model around this prediction and identifies the key conditions that triggered it.")

lime_data = result["lime"]["contributions"]
if lime_data:
    lime_df = pd.DataFrame(lime_data)
    fig_lime = px.bar(
        lime_df,
        x="weight",
        y="condition",
        orientation="h",
        color="direction",
        color_discrete_map={
            "↑ toward Attack": "#e74c3c",
            "↓ toward Normal": "#2ecc71",
        },
        title="LIME Local Explanation — Conditions that triggered this alert",
        labels={"weight": "LIME Weight", "condition": "Condition"},
    )
    fig_lime.add_vline(x=0, line_color="white", line_width=1)
    fig_lime.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
    st.plotly_chart(fig_lime, use_container_width=True)

    lime_proba = result["lime"]["local_pred_proba"]
    st.caption(
        f"LIME local model probabilities — Normal: {lime_proba['Normal']:.1%} | "
        f"Attack: {lime_proba['Attack']:.1%}"
    )

st.divider()

st.subheader("💬 Analyst Summary — Plain English")
st.text(result["explanation"])
