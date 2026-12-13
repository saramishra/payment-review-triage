import argparse
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from evaluation import evaluate
from models import fit_keras, fit_lightgbm, fit_logistic, predict
from transactions import (
    DAY, DAY_SECONDS, SIX_HOURS, TARGET, TIME,
    chronological_splits, fit_preprocessing, read_transactions, transform,
)


ROOT = Path(__file__).resolve().parent


def train(source, output, budget, epochs, seed, dataset):
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new run directory.")
    is_ulb = dataset == "ulb"
    frame = read_transactions(source, labeled=True, layout="ulb" if is_ulb else "ieee")
    splits = chronological_splits(frame, min_windows=5 if is_ulb else 10)
    schema = fit_preprocessing(splits["train"])
    inputs = {name: transform(frame, schema) for name, frame in splits.items()}
    labels = {name: frame[TARGET].to_numpy(dtype="int32") for name, frame in splits.items()}
    positive_count = labels["train"].sum()
    positive_weight = float(((len(labels["train"]) - positive_count) / positive_count) ** 0.5)
    logistic = fit_logistic(inputs["train"][1], labels["train"], positive_weight) if is_ulb else None
    models = {
        "lightgbm": fit_lightgbm(inputs["train"][0], labels["train"], inputs["validation"][0],
                                 labels["validation"], schema["categories"], positive_weight, seed),
        "keras": fit_keras(inputs["train"][1], labels["train"], inputs["validation"][1],
                           labels["validation"], schema, positive_weight, seed, epochs),
    }
    metrics = {}
    curves = []
    for split in ("validation", "test"):
        metrics[split] = {}
        predictions = {name: predict(name, model, inputs[split]) for name, model in models.items()}
        if logistic is not None:
            predictions["logistic"] = logistic.decision_function(inputs[split][1]["numeric"])
            predictions["fifo"] = -splits[split][TIME].to_numpy()
        for name, scores in predictions.items():
            summary, curve = evaluate(splits[split], scores, budget)
            metrics[split][name] = summary
            curves.append(curve.assign(model=name, split=split))
    validation = metrics["validation"]
    selected = max(models, key=lambda name: (validation[name]["recall_at_budget"],
                                             validation[name]["average_precision"]))
    report = {
        "schema_version": 1, "dataset": dataset, "seed": seed, "daily_budget": budget,
        "review_window_seconds": SIX_HOURS if is_ulb else DAY_SECONDS,
        "max_keras_epochs": epochs, "selected_model": selected,
        "positive_class_weight": positive_weight,
        "windows": {name: {"first_day": int(frame[DAY].min()), "last_day": int(frame[DAY].max()),
                           "transactions": len(frame), "fraud": int(frame[TARGET].sum())}
                    for name, frame in splits.items()},
        "metrics": metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".staging-{uuid4().hex}"
    staging.mkdir()
    try:
        models["lightgbm"].save_model(str(staging / "lightgbm.txt"))
        (staging / "keras.json").write_text(models["keras"].to_json(), encoding="utf-8")
        models["keras"].save_weights(staging / "keras.weights.h5")
        (staging / "preprocessing.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
        (staging / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        pd.concat(curves, ignore_index=True).to_csv(staging / "review_curves.csv", index=False)
        staging.rename(output)
    finally:
        if staging.exists():
            for artifact in staging.iterdir():
                artifact.unlink()
            staging.rmdir()
    period = "six-hour window" if is_ulb else "day"
    print(f"Validation selected {selected}. Test results at {budget} reviews/{period}:")
    for name, result in metrics["test"].items():
        print(f"  {name}: {result['fraud_caught']}/{result['fraud_total']} frauds caught, "
              f"precision {result['precision_at_budget']:.1%}, recall {result['recall_at_budget']:.1%}, "
              f"AP {result['average_precision']:.3f}")
    print(f"Saved run to {output}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate both fraud ranking models.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Path to a labeled train_transaction.csv")
    source.add_argument("--ulb", type=Path, help="Path to the public ULB/Worldline creditcard.csv")
    parser.add_argument("--output", type=Path, help="New directory for models and evaluation reports")
    parser.add_argument("--daily-budget", "--review-budget", dest="budget", type=int,
                        help="Reviews per window. Defaults to 25 for ULB and 100 otherwise.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    budget = args.budget if args.budget is not None else (25 if args.ulb else 100)
    if min(budget, args.epochs) < 1 or not 0 <= args.seed < 2**31:
        parser.error("Budget and epochs must be positive, and seed must be between 0 and 2^31 - 1.")
    dataset = "ulb" if args.ulb else "uploaded labeled CSV"
    run_name = "ulb" if args.ulb else "ieee"
    output = args.output or ROOT / "runs" / run_name
    data = args.ulb or args.data
    try:
        train(data, output.resolve(), budget, args.epochs, args.seed, dataset)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
