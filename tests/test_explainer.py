"""test_explainer.py — Unit tests for the XAI explanation engine"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch


class TestAnalystExplanation:
    def test_attack_explanation(self):
        from src.explainer import generate_analyst_explanation

        shap_result = {
            "top_contributions": [
                {"display_name": "Packet Rate", "shap_value": 0.5,
                 "direction": "↑ toward Attack", "value": 95000.0},
                {"display_name": "Source Bytes", "shap_value": 0.3,
                 "direction": "↑ toward Attack", "value": 2000000},
            ]
        }
        lime_result = {
            "contributions": [
                {"condition": "rate > 1000", "weight": 0.4, "direction": "↑ toward Attack"},
            ]
        }
        sample = {"rate": 95000, "spkts": 5000, "dbytes": 0}

        result = generate_analyst_explanation(1, 0.95, shap_result, lime_result, sample)

        assert "ATTACK" in result
        assert "95.0%" in result
        assert "SHAP" in result
        assert "LIME" in result
        assert "RECOMMENDED ACTION" in result

    def test_normal_explanation(self):
        from src.explainer import generate_analyst_explanation

        shap_result = {
            "top_contributions": [
                {"display_name": "Duration", "shap_value": -0.1,
                 "direction": "↓ toward Normal", "value": 1.0},
            ]
        }
        lime_result = {
            "contributions": [
                {"condition": "rate <= 100", "weight": -0.2, "direction": "↓ toward Normal"},
            ]
        }
        sample = {"rate": 10, "spkts": 5, "dbytes": 1000}

        result = generate_analyst_explanation(0, 0.98, shap_result, lime_result, sample)

        assert "NORMAL" in result
        assert "No action required" in result

    def test_dos_indicator(self):
        from src.explainer import generate_analyst_explanation

        shap_result = {"top_contributions": []}
        lime_result = {"contributions": []}
        sample = {"rate": 95000, "spkts": 300, "dbytes": 0}

        result = generate_analyst_explanation(1, 0.99, shap_result, lime_result, sample)
        assert "DoS" in result or "flood" in result