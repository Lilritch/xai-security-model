"""Feature preparation shared by training and inference."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLS = ["proto", "service", "state"]

FEATURE_COLS = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "dwin", "stcpb", "dtcpb", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
    "proto_enc", "service_enc", "state_enc",
]

FEATURE_DISPLAY_NAMES = {
    "dur":            "Connection Duration (s)",
    "spkts":          "Source Packets",
    "dpkts":          "Destination Packets",
    "sbytes":         "Source Bytes",
    "dbytes":         "Destination Bytes",
    "rate":           "Packet Rate",
    "sttl":           "Source TTL",
    "dttl":           "Destination TTL",
    "sload":          "Source Load (bps)",
    "dload":          "Destination Load (bps)",
    "sloss":          "Source Packet Loss",
    "dloss":          "Destination Packet Loss",
    "sinpkt":         "Source Inter-Packet Time",
    "dinpkt":         "Destination Inter-Packet Time",
    "sjit":           "Source Jitter",
    "djit":           "Destination Jitter",
    "swin":           "Source TCP Window Size",
    "dwin":           "Destination TCP Window Size",
    "stcpb":          "Source TCP Base Sequence",
    "dtcpb":          "Destination TCP Base Sequence",
    "tcprtt":         "TCP Round-Trip Time",
    "synack":         "SYN-ACK Time",
    "ackdat":         "ACK-Data Time",
    "smean":          "Source Mean Packet Size",
    "dmean":          "Destination Mean Packet Size",
    "trans_depth":    "Transaction Depth",
    "response_body_len": "Response Body Length",
    "ct_srv_src":     "Connections: Same Srv/Src",
    "ct_dst_ltm":     "Connections: Same Dst (last 100)",
    "ct_src_dport_ltm": "Connections: Same Src/DPort",
    "ct_dst_sport_ltm": "Connections: Same Dst/SPort",
    "ct_dst_src_ltm": "Connections: Same Dst/Src",
    "is_ftp_login":   "FTP Login",
    "ct_ftp_cmd":     "FTP Commands Count",
    "ct_flw_http_mthd": "HTTP Method Count",
    "ct_src_ltm":     "Connections: Same Src (last 100)",
    "ct_srv_dst":     "Connections: Same Srv/Dst",
    "is_sm_ips_ports": "Same IP+Port",
    "proto_enc":      "Protocol (encoded)",
    "service_enc":    "Service (encoded)",
    "state_enc":      "State (encoded)",
}

ATTACK_LABELS = {
    0: "Normal",
    1: "DoS",
    2: "Reconnaissance",
    3: "Backdoor",
    4: "Exploits",
    5: "Fuzzers",
    6: "Generic",
}

BINARY_LABEL_MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}


def encode_categoricals(df: pd.DataFrame, encoders: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.
    If encoders dict provided, use existing encoders (for inference).
    Returns (encoded_df, encoders_dict).
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        enc_col = f"{col}_enc"
        if col not in encoders:
            le = LabelEncoder()
            df[enc_col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[enc_col] = df[col].astype(str).map(
                lambda x, le=le: le.transform([x])[0]
                if x in le.classes_ else -1
            )

    return df, encoders


def prepare_features(
    df: pd.DataFrame,
    encoders: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """
    Full feature preparation pipeline.

    Returns:
        X: feature DataFrame
        y_binary: 0=Normal, 1=Attack
        y_multiclass: 0-6 attack category
        encoders: fitted label encoders
    """
    df, encoders = encode_categoricals(df, encoders)

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    X = df[FEATURE_COLS].copy()
    X = X.fillna(0)

    y_multiclass = df["label"].astype(int) if "label" in df.columns else None
    y_binary     = y_multiclass.map(BINARY_LABEL_MAP) if y_multiclass is not None else None

    return X, y_binary, y_multiclass, encoders


def sample_to_features(sample: dict, encoders: dict) -> pd.DataFrame:
    """
    Convert a single traffic sample dict to a feature DataFrame row.
    Used at inference time in the API.
    """
    df = pd.DataFrame([sample])

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "tcp"

    df, _ = encode_categoricals(df, encoders)

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    return df[FEATURE_COLS].fillna(0)
