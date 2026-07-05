"""Train and persist the intrusion-detection model bundle."""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

from data.generate_data import generate
from src.feature_engineering import prepare_features, FEATURE_COLS, FEATURE_DISPLAY_NAMES

load_dotenv()
console = Console()

MODEL_PATH    = os.getenv("MODEL_PATH", "models/xai_ids_model.joblib")
DATA_PATH     = os.getenv("DATA_PATH", "data/sample_traffic.csv")
BG_SAMPLES    = int(os.getenv("SHAP_BACKGROUND_SAMPLES", 100))


def train():
    console.print("[bold cyan]Step 1: Preparing dataset...[/bold cyan]")
    if not Path(DATA_PATH).exists():
        console.print("[yellow]No dataset found. Generating synthetic UNSW-NB15 data...[/yellow]")
        generate(output_path=DATA_PATH)

    df = pd.read_csv(DATA_PATH)
    console.print(f"Loaded {len(df):,} samples.")

    console.print("[bold cyan]Step 2: Preparing features...[/bold cyan]")
    X, y_binary, y_multi, encoders = prepare_features(df)
    console.print(f"Feature matrix: {X.shape} | Classes: {y_binary.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    console.print("[bold cyan]Step 3: Training XGBoost classifier...[/bold cyan]")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

    console.print("[bold cyan]Step 4: Evaluating...[/bold cyan]")
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    table = Table(title=f"Model Evaluation (Accuracy: {acc:.4f})")
    table.add_column("Metric",    style="cyan")
    table.add_column("Normal",    style="green")
    table.add_column("Attack",    style="red")

    report = classification_report(y_test, y_pred, output_dict=True)
    for metric in ["precision", "recall", "f1-score"]:
        table.add_row(
            metric.capitalize(),
            f"{report['0'][metric]:.3f}",
            f"{report['1'][metric]:.3f}",
        )
    console.print(table)

    background = X_train.sample(n=min(BG_SAMPLES, len(X_train)), random_state=42)

    Path("models").mkdir(exist_ok=True)
    bundle = {
        "model":       model,
        "encoders":    encoders,
        "feature_cols": FEATURE_COLS,
        "feature_names": FEATURE_DISPLAY_NAMES,
        "background":  background,
        "X_test":      X_test,
        "y_test":      y_test,
    }
    joblib.dump(bundle, MODEL_PATH)
    console.print(f"[bold green]Model bundle saved → {MODEL_PATH}[/bold green]")


if __name__ == "__main__":
    train()
