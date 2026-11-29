# External and time-based model evaluation

The normal DVC train, validation, and test split is stratified and random. Its metrics are useful for an in-distribution benchmark, but they do not establish how the champion performs on URLs collected later. The controlled stream in the drift reports is simulated and must be reported separately.

## Run the external benchmark

Pull the model artifacts, install the project dependencies, then run:

```powershell
dvc pull models/registry train_hybrid featurize
python -m phishshield.evaluation.evaluate_external
```

The command scores `data/benchmarks/urls.csv` and writes `reports/external_evaluation.json`. This small regression benchmark includes the reported `github.com` false positive, other manually verified common legitimate domains, and controlled synthetic phishing examples. It is not large or representative enough to claim real-world accuracy.

## Add reviewed training examples

Append rows to `data/curated/training_urls.csv` with `url,label` columns (`0` = legitimate, `1` = phishing). Add only URLs whose labels have been reviewed; use multiple different URLs and sources rather than copying only the evaluation examples. Keep benchmark URLs out of the training file. The DVC `ingest` stage merges this file into the source data and rejects conflicting labels. Then rerun the complete DVC pipeline on a GPU environment, review the new model's metrics, and run the external evaluator before promoting it. The web UI feedback button records feedback but does not automatically retrain the model.

## Build a chronological evaluation set

Run the GitHub Actions **Drift Monitor** on multiple dates. For each completed run, open its run page and download the `drift-report` artifact; extract its `data/live/live_YYYYMMDD.csv` file. Place the CSVs from at least two different dates together in `data/live/`, then rerun the command. The report gives metrics and misclassified URLs per snapshot and states how many collection dates were found. A single day's snapshot is not a temporal evaluation.

OpenPhish and Tranco labels are feed-derived weak labels: URLs absent from a phishing feed are not guaranteed safe, and feed coverage changes over time. Keep their results separate from the manually reviewed benchmark. For a stronger claim, manually verify a held-out sample from each date and record its source and label.

## Retrain and compare

Use reviewed false positives and false negatives as labeled examples for model improvement. After retraining, rerun the external benchmark and chronological evaluation, compare false-positive rate, false-negative rate, precision, recall, and calibration, and only then promote the candidate. Do not add a blanket trusted-domain bypass: phishing links can use legitimate hosting and subdomains.
