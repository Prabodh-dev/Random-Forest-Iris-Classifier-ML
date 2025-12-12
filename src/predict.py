import os
import argparse
import joblib
import numpy as np


def load_bundle():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "iris_rf.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first: python -m src.train"
        )

    return joblib.load(model_path)


def main():
    parser = argparse.ArgumentParser(description="Iris classifier using Random Forest")
    parser.add_argument("--sl", type=float, required=True, help="Sepal length (cm)")
    parser.add_argument("--sw", type=float, required=True, help="Sepal width (cm)")
    parser.add_argument("--pl", type=float, required=True, help="Petal length (cm)")
    parser.add_argument("--pw", type=float, required=True, help="Petal width (cm)")
    args = parser.parse_args()

    bundle = load_bundle()
    model = bundle["model"]
    target_names = bundle["target_names"]

    X = np.array([[args.sl, args.sw, args.pl, args.pw]])
    pred_class = model.predict(X)[0]
    pred_proba = model.predict_proba(X)[0]

    print("Predicted Class:", target_names[pred_class])
    print("Probabilities:")
    for name, p in zip(target_names, pred_proba):
        print(f" - {name}: {p:.4f}")


if __name__ == "__main__":
    main()
