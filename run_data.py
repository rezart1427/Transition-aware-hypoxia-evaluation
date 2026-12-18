"""Build data/hourly.csv.gz and data/daily.csv.gz from the raw buoy files."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from src import data as D


def main():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    hourly, report = D.build_hourly()
    hourly.to_csv(C.DATA_DIR / "hourly.csv.gz")
    report.to_csv(C.DATA_DIR / "preprocessing_report.csv")
    daily = D.build_daily(hourly)
    daily.to_csv(C.DATA_DIR / "daily.csv.gz")

    lines = [report.to_string(), ""]
    for res, df in [("hourly", hourly), ("daily", daily)]:
        lines.append(f"{res}: {len(df)} rows, {df.index.min()} to {df.index.max()}")
        for y in sorted(set(df.index.year)):
            m = df.index.year == y
            lines.append(f"  {y}: rows={m.sum()}, filled targets={int(df.loc[m, 'target_filled'].sum())}")
    nan = hourly.isna().sum()
    lines.append("hourly columns with NaN: " + str(nan[nan > 0].to_dict()))
    nan = daily.isna().sum()
    lines.append("daily columns with NaN: " + str(nan[nan > 0].to_dict()))
    (C.DATA_DIR / "summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
