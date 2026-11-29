"""Evaluate the serving champion on a fixed benchmark and dated live snapshots.

This is an external evaluation utility, not a training stage. Live snapshots are
expected to have been collected on different dates and retained by the operator.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from phishshield.api.predictor import PhishPredictor
from phishshield.config import ROOT
from phishshield.evaluation.metrics import classification_metrics
from phishshield.registry import model_registry

DATE_IN_NAME = re.compile(r"(\d{4})(\d{2})(\d{2})")


def _snapshot_dates(frame: pd.DataFrame, path: Path) -> list[str]:
    if "collected_at" in frame:
        dates = pd.to_datetime(frame["collected_at"], utc=True, errors="coerce").dropna()
        if not dates.empty:
            return sorted(dates.dt.strftime("%Y-%m-%d").unique().tolist())
    match = DATE_IN_NAME.search(path.name)
    if match:
        try:
            return [date(int(match[1]), int(match[2]), int(match[3])).isoformat()]
        except ValueError:
            pass
    return []


def _metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    raw = classification_metrics(y, probabilities, threshold)
    return {key: float(value) if np.isfinite(value) else None for key, value in raw.items()}


def evaluate_file(path: Path, predictor: PhishPredictor) -> tuple[dict, list[str]]:
    frame = pd.read_csv(path)
    missing = {"url", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    frame = frame.dropna(subset=["url", "label"]).copy()
    if frame.empty:
        raise ValueError(f"{path}: contains no labeled URL rows")
    labels = pd.to_numeric(frame["label"], errors="raise").astype(int).to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{path}: labels must be 0 (legitimate) or 1 (phishing)")

    urls = frame["url"].astype(str).tolist()
    predictions = predictor.predict(urls)
    probabilities = np.array([p["phishing_probability"] for p in predictions], dtype=float)
    predicted = probabilities >= predictor.threshold
    mistakes = [
        {"url": url, "expected": "phishing" if y else "legitimate",
         "predicted": "phishing" if pred else "legitimate", "phishing_probability": float(prob)}
        for url, y, pred, prob in zip(urls, labels, predicted, probabilities)
        if bool(y) != bool(pred)
    ]
    return ({"file": str(path), "rows": len(frame), "threshold": predictor.threshold,
             "metrics": _metrics(labels, probabilities, predictor.threshold),
             "errors": mistakes}, _snapshot_dates(frame, path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Model directory; defaults to the local registry champion")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "data/benchmarks/urls.csv")
    parser.add_argument("--snapshots-dir", type=Path, default=ROOT / "data/live",
                        help="Directory containing retained, labeled live_YYYYMMDD.csv snapshots")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/external_evaluation.json")
    args = parser.parse_args()

    model_dir = args.model or model_registry.champion_dir()
    if model_dir is None or not Path(model_dir).exists():
        parser.error("No model directory found; pull the DVC champion or pass --model")
    predictor = PhishPredictor(model_dir)

    benchmark, _ = evaluate_file(args.benchmark, predictor)
    snapshots = []
    dates: set[str] = set()
    if args.snapshots_dir.exists():
        for path in sorted(args.snapshots_dir.glob("live_*.csv")):
            result, snapshot_dates = evaluate_file(path, predictor)
            snapshots.append(result)
            dates.update(snapshot_dates)

    ordered_dates = sorted(dates)
    report = {
        "model_version": predictor.version,
        "model_dir": str(model_dir),
        "benchmark": benchmark,
        "live_snapshots": snapshots,
        "temporal_coverage": {
            "distinct_dates": ordered_dates,
            "snapshot_count": len(snapshots),
            "chronological_comparison_available": len(ordered_dates) >= 2,
            "note": ("Multiple collection dates are available; compare per-snapshot metrics."
                     if len(ordered_dates) >= 2 else
                     "Collect and retain labeled snapshots on at least two different dates before claiming a temporal evaluation."),
        },
        "interpretation": (
            "The benchmark contains manually verified common legitimate domains and controlled synthetic phishing examples. "
            "It is a regression check, not a representative estimate of real-world performance."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Model: {predictor.version}")
    print(f"Benchmark: {benchmark['metrics']}")
    print(f"Benchmark errors: {len(benchmark['errors'])}")
    print(f"Dated live snapshots: {len(snapshots)} across {len(ordered_dates)} date(s)")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
