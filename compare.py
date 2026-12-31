"""Recalculate the reported run and build a standalone comparison."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def metrics(tn, fp, fn, tp):
    if any(type(n) is not int or n < 0 for n in (tn, fp, fn, tp)):
        raise ValueError("Counts must be nonnegative integers")
    if not (tn + fp and tp + fn):
        raise ValueError("Both classes are required")
    return {
        "Accuracy": (tn + tp) / (tn + fp + fn + tp),
        "Malignant recall": tp / (tp + fn),
        "Benign recall": tn / (tn + fp),
        "Malignant F1": 2 * tp / (2 * tp + fp + fn),
    }


def main():
    data = json.loads((ROOT / "results.json").read_text())
    for name, counts in data.items():
        row = metrics(**counts)
        print(name, " | ".join(f"{k} {v:.2%}" for k, v in row.items()))
    template = (ROOT / "docs/template.html").read_text(encoding="utf8")
    (ROOT / "comparison.html").write_text(
        template.replace("/*COUNTS*/{}", json.dumps(data)), encoding="utf8")


if __name__ == "__main__":
    main()
