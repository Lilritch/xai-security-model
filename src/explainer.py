"""SHAP and LIME explanations for model-level and flow-level analysis."""

import os
import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

LIME_SAMPLES = int(os.getenv("LIME_NUM_SAMPLES", 1000))
PLOTS_DIR    = "plots"


def build_shap_explainer(model, background: pd.DataFrame) -> shap.Explainer:
    """
    Build a SHAP TreeExplainer for the XGBoost model.
    Uses background data to compute expected (baseline) values.
    """
    explainer = shap.TreeExplainer(model, background)
    return explainer


def get_global_shap(
    explainer: shap.Explainer,
    X: pd.DataFrame,
    feature_names: dict,
    save_plot: bool = True,
) -> dict:
    """
    Compute global SHAP values and return top feature importances.

    Returns:
        feature_importance: list of {feature, display_name, mean_abs_shap} sorted descending
        shap_values: raw SHAP values array
    """
    shap_values = explainer(X)

    # Mean absolute SHAP per feature (global importance)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    importance = sorted(
        [
            {
                "feature":      col,
                "display_name": feature_names.get(col, col),
                "mean_abs_shap": round(float(v), 6),
            }
            for col, v in zip(X.columns, mean_abs)
        ],
        key=lambda x: -x["mean_abs_shap"],
    )

    if save_plot:
        Path(PLOTS_DIR).mkdir(exist_ok=True)
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X,
            feature_names=[feature_names.get(c, c) for c in X.columns],
            show=False,
            max_display=20,
        )
        path = f"{PLOTS_DIR}/shap_summary.png"
        plt.savefig(path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"SHAP summary plot saved → {path}")

    return {
        "feature_importance": importance[:20],
        "shap_values":        shap_values,
    }


def get_local_shap(
    explainer: shap.Explainer,
    sample: pd.DataFrame,
    feature_names: dict,
    prediction: int,
    save_plot: bool = True,
) -> dict:
    """
    Compute local SHAP explanation for a single sample.

    Returns the top features pushing the prediction toward 'Attack' or 'Normal',
    with their SHAP values and direction.
    """
    shap_values = explainer(sample)
    sv = shap_values.values[0]   # shape: (n_features,)

    contributions = sorted(
        [
            {
                "feature":      col,
                "display_name": feature_names.get(col, col),
                "value":        round(float(sample[col].iloc[0]), 4),
                "shap_value":   round(float(sv_val), 6),
                "direction":    "↑ toward Attack" if sv_val > 0 else "↓ toward Normal",
            }
            for col, sv_val in zip(sample.columns, sv)
        ],
        key=lambda x: -abs(x["shap_value"]),
    )

    if save_plot:
        Path(PLOTS_DIR).mkdir(exist_ok=True)
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[0], show=False, max_display=15)
        path = f"{PLOTS_DIR}/shap_local.png"
        plt.savefig(path, bbox_inches="tight", dpi=150)
        plt.close()

    return {
        "top_contributions": contributions[:10],
        "base_value":        round(float(shap_values.base_values[0]), 6),
        "prediction_value":  round(float(shap_values.values[0].sum()), 6),
    }


def build_lime_explainer(
    X_train: pd.DataFrame,
    feature_names: dict,
) -> lime.lime_tabular.LimeTabularExplainer:
    """
    Build a LIME tabular explainer trained on the training data distribution.
    """
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=[feature_names.get(c, c) for c in X_train.columns],
        class_names=["Normal", "Attack"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    return explainer


def get_local_lime(
    lime_explainer: lime.lime_tabular.LimeTabularExplainer,
    model,
    sample: pd.DataFrame,
    num_samples: int = LIME_SAMPLES,
    save_plot: bool = True,
) -> dict:
    """
    Compute LIME local explanation for a single sample.

    Returns the top features and their LIME weights for the predicted class.
    """
    explanation = lime_explainer.explain_instance(
        data_row=sample.values[0],
        predict_fn=model.predict_proba,
        num_features=15,
        num_samples=num_samples,
    )

    # Get contributions for the "Attack" class (index 1)
    lime_weights = explanation.as_list(label=1)

    contributions = [
        {
            "condition":  cond,
            "weight":     round(float(weight), 6),
            "direction":  "↑ toward Attack" if weight > 0 else "↓ toward Normal",
        }
        for cond, weight in lime_weights
    ]

    if save_plot:
        Path(PLOTS_DIR).mkdir(exist_ok=True)
        fig = explanation.as_pyplot_figure(label=1)
        fig.suptitle("LIME Local Explanation — Attack Class", fontsize=13)
        path = f"{PLOTS_DIR}/lime_local.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close()

    return {
        "contributions": contributions,
        "local_pred_proba": dict(zip(
            ["Normal", "Attack"],
            [round(float(p), 4) for p in explanation.predict_proba],
        )),
        "intercept": round(float(explanation.intercept[1]), 6),
    }


def generate_analyst_explanation(
    prediction: int,
    confidence: float,
    shap_result: dict,
    lime_result: dict,
    sample_values: dict,
) -> str:
    """
    Generate a plain-English explanation for SOC analysts.
    Translates model internals into actionable language.
    """
    verdict = "ATTACK" if prediction == 1 else "NORMAL"
    top3_shap = shap_result["top_contributions"][:3]
    top3_lime = lime_result["contributions"][:3]

    shap_summary = ", ".join(
        f"{f['display_name']} ({f['direction'].split()[0]})"
        for f in top3_shap
        if abs(f["shap_value"]) > 0.001
    )

    lime_summary = " | ".join(
        f"{c['condition']}"
        for c in top3_lime
        if abs(c["weight"]) > 0.001
    )

    explanation = (
        f"🔍 PREDICTION: {verdict} (confidence: {confidence:.1%})\n\n"
        f"📊 WHY THE MODEL FLAGGED THIS (SHAP — global perspective):\n"
        f"  The top contributing features were: {shap_summary or 'no dominant features'}.\n\n"
        f"🔬 WHAT SPECIFICALLY TRIGGERED THIS (LIME — local perspective):\n"
        f"  Key conditions: {lime_summary or 'see full breakdown below'}.\n\n"
    )

    if prediction == 1:
        # Add traffic-based context
        rate = sample_values.get("rate", 0)
        spkts = sample_values.get("spkts", 0)
        dbytes = sample_values.get("dbytes", 0)

        if rate > 1000:
            explanation += f"⚠️  ANALYST NOTE: Extremely high packet rate ({rate:.0f} pkt/s) — consistent with DoS/flood attack.\n"
        if spkts > 200:
            explanation += f"⚠️  ANALYST NOTE: Unusually high source packet count ({spkts}) — possible scan or flood.\n"
        if dbytes == 0 and spkts > 5:
            explanation += "⚠️  ANALYST NOTE: Zero bytes received from destination — possible port scan (no response from target).\n"

    explanation += (
        "\n💡 RECOMMENDED ACTION: "
        + ("Investigate and consider blocking source IP. Check SIEM for related alerts."
           if prediction == 1
           else "Traffic appears normal. No action required.")
    )

    return explanation
