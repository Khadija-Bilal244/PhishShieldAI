"""DVC stage `ingest`: download the dataset from its source and write data/raw/urls.csv."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from phishshield.config import RAW_DIR, REPORTS_DIR, ROOT, ensure_dirs, load_params, set_seed
from phishshield.utils.common import get_logger, save_json

log = get_logger("ingest")
ZIP_PATH = RAW_DIR / "phiusiil.zip"
CSV_PATH = RAW_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"


def download(url: str, dest: Path) -> None:
    import requests

    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=300, headers={"User-Agent": "phishshield-ai-ingest"}) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_phiusiil(url: str) -> tuple[pd.DataFrame, str]:
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH, low_memory=False), sha256(CSV_PATH)
    if not ZIP_PATH.exists():
        download(url, ZIP_PATH)
    digest = sha256(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(io.BytesIO(z.read(name)), low_memory=False)
    return df, digest


def to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in raw.columns}
    if "url" not in cols or "label" not in cols:
        raise ValueError(f"Unexpected PhiUSIIL columns: {list(raw.columns)[:10]} ...")
    return pd.DataFrame({
        "url": raw[cols["url"]].astype(str).str.strip(),
        "label": 1 - pd.to_numeric(raw[cols["label"]], errors="coerce"),
        "source": "phiusiil",
    })


def stratified_subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if not n or len(df) <= n:
        return df
    frac = n / len(df)
    return (df.groupby("label", group_keys=False)
              .apply(lambda g: g.sample(frac=frac, random_state=seed))
              .sample(frac=1.0, random_state=seed)
              .reset_index(drop=True))


def add_curated_examples(df: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, int]:
    """Append manually reviewed training examples; reject label conflicts."""
    if not path.exists():
        return df, 0
    curated = pd.read_csv(path)
    missing = {"url", "label"} - set(curated.columns)
    if missing:
        raise ValueError(f"Curated training file {path} is missing columns: {sorted(missing)}")
    if curated.empty:
        return df, 0
    curated = curated.dropna(subset=["url", "label"]).copy()
    curated["url"] = curated["url"].astype(str).str.strip()
    curated["label"] = pd.to_numeric(curated["label"], errors="raise").astype(int)
    if not curated["label"].isin([0, 1]).all():
        raise ValueError(f"Curated training labels in {path} must be 0 (legitimate) or 1 (phishing)")
    if curated["url"].eq("").any() or curated["url"].duplicated().any():
        raise ValueError(f"Curated training URLs in {path} must be nonempty and unique")

    known = df.drop_duplicates("url").set_index("url")["label"]
    overlap = curated[curated["url"].isin(known.index)]
    conflicts = overlap[overlap.apply(lambda row: int(known[row["url"]]) != int(row["label"]), axis=1)]
    if not conflicts.empty:
        examples = conflicts["url"].head(5).tolist()
        raise ValueError(f"Curated labels conflict with benchmark labels for URLs: {examples}")
    curated = curated[~curated["url"].isin(known.index)].copy()
    curated["source"] = "curated"
    columns = ["url", "label", "source"]
    return pd.concat([df[columns], curated[columns]], ignore_index=True), len(curated)


def main() -> None:
    params = load_params()
    ensure_dirs()
    set_seed(params["seed"])
    d = params["data"]
    if d["source"] == "sample":
        from phishshield.data.make_sample import generate

        df = generate(d["sample_size"], d["n_periods"], params["seed"])[["url", "label", "source"]]
        digest = "synthetic"
    else:
        raw, digest = read_phiusiil(d["url"])
        log.info("Downloaded %d rows, SHA-256 %s", len(raw), digest[:16])
        df = to_schema(raw)
        df = stratified_subsample(df.dropna(subset=["label"]), d["max_rows"], params["seed"])
        df["label"] = df["label"].astype(int)
    curated_path = ROOT / d.get("curated_path", "data/curated/training_urls.csv")
    df, curated_rows = add_curated_examples(df, curated_path)
    out = RAW_DIR / "urls.csv"
    df.to_csv(out, index=False)
    save_json({"source": d["source"], "source_url": d.get("url"), "sha256": digest, "rows": len(df),
               "curated_rows_added": curated_rows,
               "phishing_ratio": round(float(df["label"].mean()), 4),
               "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
              REPORTS_DIR / "ingest.json")
    log.info("Wrote %d URLs (%.1f%% phishing) -> %s", len(df), 100 * df["label"].mean(), out)


if __name__ == "__main__":
    main()
