"""Single-flow prediction and explanation pipeline."""

import os
import joblib
from dotenv import load_dotenv

from src.feature_engineering import sample_to_features
from src.explainer import (
    build_shap_explainer, build_lime_explainer,
    get_local_shap, get_local_lime,
    generate_analyst_explanation,
)

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/xai_ids_model.joblib")

_BUNDLE       = None
_SHAP_EXP     = None
_LIME_EXP     = None


def _load_bundle():
    global _BUNDLE, _SHAP_EXP, _LIME_EXP
    if _BUNDLE is None:
        _BUNDLE   = joblib.load(MODEL_PATH)
        _SHAP_EXP = build_shap_explainer(_BUNDLE["model"], _BUNDLE["background"])
        _LIME_EXP = build_lime_explainer(_BUNDLE["background"], _BUNDLE["feature_names"])
    return _BUNDLE, _SHAP_EXP, _LIME_EXP


def predict_and_explain(sample: dict, save_plots: bool = False) -> dict:
    """
    Run prediction + SHAP + LIME explanation for a single traffic sample.

    Returns:
        prediction:     0=Normal, 1=Attack
        confidence:     probability of predicted class
        shap_result:    local SHAP contributions
        lime_result:    local LIME contributions
        explanation:    plain-English analyst summary
    """
    bundle, shap_exp, lime_exp = _load_bundle()

    model        = bundle["model"]
    encoders     = bundle["encoders"]
    feature_names = bundle["feature_names"]

    X = sample_to_features(sample, encoders)

    pred_proba  = model.predict_proba(X)[0]
    prediction  = int(model.predict(X)[0])
    confidence  = float(pred_proba[prediction])

    shap_result = get_local_shap(shap_exp, X, feature_names, prediction, save_plot=save_plots)

    lime_result = get_local_lime(lime_exp, model, X, save_plot=save_plots)

    explanation = generate_analyst_explanation(
        prediction, confidence, shap_result, lime_result, sample
    )

    return {
        "prediction":    prediction,
        "label":         "Attack" if prediction == 1 else "Normal",
        "confidence":    round(confidence, 4),
        "probabilities": {
            "Normal": round(float(pred_proba[0]), 4),
            "Attack": round(float(pred_proba[1]), 4),
        },
        "shap":        shap_result,
        "lime":        lime_result,
        "explanation": explanation,
    }
