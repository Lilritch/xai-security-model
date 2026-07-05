"""FastAPI service for intrusion detection and local explanations."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="XAI Intrusion Detection System API",
    description=(
        "Predicts whether network traffic is normal or an attack, "
        "and explains WHY using SHAP and LIME."
    ),
    version="1.0.0",
)

_predictor = None


@app.on_event("startup")
def startup():
    global _predictor
    model_path = os.getenv("MODEL_PATH", "models/xai_ids_model.joblib")
    if Path(model_path).exists():
        from src.predict import predict_and_explain
        _predictor = predict_and_explain
        print("Model loaded successfully.")
    else:
        print(f"[WARNING] No model found at {model_path}. Run: python -m src.train")


class TrafficSample(BaseModel):
    dur:          float = 1.0
    proto:        str   = "tcp"
    service:      str   = "http"
    state:        str   = "FIN"
    spkts:        int   = 10
    dpkts:        int   = 10
    sbytes:       int   = 5000
    dbytes:       int   = 5000
    rate:         float = 10.0
    sttl:         int   = 64
    dttl:         int   = 64
    sload:        float = 10000.0
    dload:        float = 10000.0
    sloss:        int   = 0
    dloss:        int   = 0
    sinpkt:       float = 0.1
    dinpkt:       float = 0.1
    sjit:         float = 0.01
    djit:         float = 0.01
    swin:         int   = 255
    dwin:         int   = 255
    stcpb:        int   = 12345
    dtcpb:        int   = 67890
    tcprtt:       float = 0.05
    synack:       float = 0.02
    ackdat:       float = 0.03
    smean:        int   = 500
    dmean:        int   = 500
    trans_depth:  int   = 1
    response_body_len: int = 1000
    ct_srv_src:   int   = 5
    ct_dst_ltm:   int   = 5
    ct_src_dport_ltm: int = 3
    ct_dst_sport_ltm: int = 3
    ct_dst_src_ltm:   int = 5
    is_ftp_login: int   = 0
    ct_ftp_cmd:   int   = 0
    ct_flw_http_mthd: int = 1
    ct_src_ltm:   int   = 5
    ct_srv_dst:   int   = 5
    is_sm_ips_ports: int = 0
    save_plots:   bool  = False


@app.get("/", tags=["Health"])
def root():
    return {
        "status":       "running",
        "model_loaded": _predictor is not None,
        "endpoints":    ["/predict", "/predict/attack-example", "/predict/normal-example"],
    }


@app.post("/predict", tags=["Prediction"])
def predict(sample: TrafficSample):
    """Classify one network flow and return its local explanations."""
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train.py first.")

    sample_dict = sample.model_dump(exclude={"save_plots"})
    result = _predictor(sample_dict, save_plots=sample.save_plots)
    return result


@app.get("/predict/attack-example", tags=["Examples"])
def attack_example():
    """Submit a pre-built DoS attack example."""
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    dos_sample = TrafficSample(
        dur=0.001, proto="icmp", service="-", state="INT",
        spkts=5000, dpkts=0, sbytes=2000000, dbytes=0,
        rate=95000.0, sttl=64, dttl=0, sload=1e9, dload=0,
        sloss=200, dloss=0, sinpkt=0.0001, dinpkt=0,
        sjit=0.0, djit=0.0, swin=0, dwin=0,
    )
    return predict(dos_sample)


@app.get("/predict/normal-example", tags=["Examples"])
def normal_example():
    """Submit a pre-built normal traffic example."""
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return predict(TrafficSample())
