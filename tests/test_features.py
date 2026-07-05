"""test_features.py — Unit tests for feature engineering"""
import pytest
import pandas as pd
from src.feature_engineering import (
    encode_categoricals, prepare_features,
    FEATURE_COLS, CATEGORICAL_COLS,
)


SAMPLE_DF = pd.DataFrame([{
    "dur": 1.0, "proto": "tcp", "service": "http", "state": "FIN",
    "spkts": 10, "dpkts": 10, "sbytes": 5000, "dbytes": 5000,
    "rate": 10.0, "sttl": 64, "dttl": 64, "sload": 10000.0, "dload": 10000.0,
    "sloss": 0, "dloss": 0, "sinpkt": 0.1, "dinpkt": 0.1,
    "sjit": 0.01, "djit": 0.01, "swin": 255, "dwin": 255,
    "stcpb": 12345, "dtcpb": 67890, "tcprtt": 0.05, "synack": 0.02,
    "ackdat": 0.03, "smean": 500, "dmean": 500, "trans_depth": 1,
    "response_body_len": 1000, "ct_srv_src": 5, "ct_dst_ltm": 5,
    "ct_src_dport_ltm": 3, "ct_dst_sport_ltm": 3, "ct_dst_src_ltm": 5,
    "is_ftp_login": 0, "ct_ftp_cmd": 0, "ct_flw_http_mthd": 1,
    "ct_src_ltm": 5, "ct_srv_dst": 5, "is_sm_ips_ports": 0,
    "label": 0, "attack_cat": "Normal",
}])


class TestEncoding:
    def test_categorical_encoding(self):
        df, encoders = encode_categoricals(SAMPLE_DF.copy())
        for col in CATEGORICAL_COLS:
            assert f"{col}_enc" in df.columns
        assert len(encoders) == len(CATEGORICAL_COLS)

    def test_encoder_reuse(self):
        _, encoders = encode_categoricals(SAMPLE_DF.copy())
        df2, _ = encode_categoricals(SAMPLE_DF.copy(), encoders=encoders)
        assert "proto_enc" in df2.columns


class TestPrepareFeatures:
    def test_returns_correct_columns(self):
        X, y_bin, y_multi, encoders = prepare_features(SAMPLE_DF.copy())
        assert list(X.columns) == FEATURE_COLS

    def test_binary_label_normal(self):
        X, y_bin, y_multi, _ = prepare_features(SAMPLE_DF.copy())
        assert y_bin.iloc[0] == 0

    def test_binary_label_attack(self):
        df = SAMPLE_DF.copy()
        df["label"] = 1
        df["attack_cat"] = "DoS"
        _, y_bin, _, _ = prepare_features(df)
        assert y_bin.iloc[0] == 1

    def test_no_nulls_in_features(self):
        X, _, _, _ = prepare_features(SAMPLE_DF.copy())
        assert X.isnull().sum().sum() == 0