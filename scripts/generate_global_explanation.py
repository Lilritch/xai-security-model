"""Generate a global SHAP summary from a trained model bundle."""

import argparse
import os

import joblib
from dotenv import load_dotenv

from src.explainer import build_shap_explainer, get_global_shap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    load_dotenv()
    model_path = os.getenv("MODEL_PATH", "models/xai_ids_model.joblib")
    bundle = joblib.load(model_path)
    sample_count = min(args.samples, len(bundle["X_test"]))
    evaluation_sample = bundle["X_test"].sample(sample_count, random_state=42)
    explainer = build_shap_explainer(bundle["model"], bundle["background"])
    get_global_shap(
        explainer,
        evaluation_sample,
        bundle["feature_names"],
        save_plot=True,
    )


if __name__ == "__main__":
    main()
