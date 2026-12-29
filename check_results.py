"""Recompute threshold agreement without reading any prompt or response text."""
import csv
from pathlib import Path


def compare(rows, threshold):
    fp = sum(int(r["human_0"]) for r in rows if int(r["score"]) >= threshold)
    fn = sum(int(r["human_1"]) for r in rows if int(r["score"]) < threshold)
    total = sum(int(r["human_0"]) + int(r["human_1"]) for r in rows)
    return total - fp - fn, total, fp, fn


if __name__ == "__main__":
    with (Path(__file__).parent / "results/score_counts.csv").open(encoding="utf-8") as f:
        counts = list(csv.DictReader(f))
    print("threshold  agreement   rate    FP   FN")
    for t in range(1, 8):
        matched, total, fp, fn = compare(counts, t)
        print(f"{t:>9}  {matched:>4}/{total}  {matched/total:>6.2%} {fp:>4} {fn:>4}")
