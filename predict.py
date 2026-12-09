"""Load the saved pipeline and predict for new records supplied as JSON."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict heart disease class for new input data.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="JSON array containing one or more records.")
    group.add_argument("--input-file", help="Path to a JSON file containing a record or array of records.")
    parser.add_argument("--model", default="models/heart_disease_model.joblib", help="Path to saved joblib model.")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError("Trained model not found. Run `python src/train.py` first.")

    raw = args.input if args.input is not None else Path(args.input_file).read_text(encoding="utf-8")
    records = json.loads(raw)
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        raise ValueError("Input must be a JSON object or a non-empty array of objects.")

    model = joblib.load(model_path)
    frame = pd.DataFrame(records)
    expected = list(model.feature_names_in_)
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    frame = frame[expected]
    predictions = model.predict(frame)
    output = []
    probabilities = model.predict_proba(frame) if hasattr(model, "predict_proba") else None
    classes = list(model.named_steps["classifier"].classes_)

    for index, prediction in enumerate(predictions):
        result = {"prediction": int(prediction) if str(prediction).isdigit() else str(prediction)}
        if probabilities is not None:
            result["class_probabilities"] = {
                str(label): round(float(prob), 4)
                for label, prob in zip(classes, probabilities[index])
            }
        output.append(result)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
