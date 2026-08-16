"""Create the committed 1,500-row stratified sample used by CI and as a
fallback for graders without access to the local DVC remote.

Usage: python scripts/make_sample.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_csv(ROOT / "data" / "churn.csv")
    sample = (
        df.groupby("Exited", group_keys=False)
        .apply(lambda g: g.sample(frac=1500 / len(df), random_state=42))
        .sort_values("RowNumber")
        .reset_index(drop=True)
    )
    out = ROOT / "data" / "sample" / "churn_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    print(f"Wrote {len(sample)} rows to {out}")
    print(sample["Exited"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
