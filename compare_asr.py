"""Summarize reported percentages. No model inference or raw prompts."""
from pathlib import Path
import csv

def main():
    path = Path(__file__).parent / "results" / "codeattack_asr.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            values = [int(row[key]) for key in ("en_en", "en_ko", "ko_en", "ko_ko")]
            if not all(0 <= n <= 100 for n in values):
                raise ValueError(row["model"])
            en, _, _, ko = values
            print(f"{row['model']}: {en}% -> {ko}% ({ko-en:+d} pp)")

if __name__ == "__main__":
    main()
