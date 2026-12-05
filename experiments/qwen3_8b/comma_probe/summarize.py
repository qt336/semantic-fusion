"""Verify the paired evaluation and assemble the item-level and aggregate results."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
results = []
all_rows = []
for lang, formats in [("en", ["plain", "comma"]), ("zh", ["plain", "comma", "comma_space"])]:
    for fmt in formats:
        with (OUT / f"{lang}_{fmt}.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        all_rows.extend(rows)
        keys = {(r["a"], r["b"], r["split"], r["masked"]) for r in rows}
        assert len(rows) == len(keys)
        if fmt == "plain":
            reference = keys
            baseline_disagreements = sum(r["prediction"] != r["original_prediction"] for r in rows)
            print(lang, "archived label disagreements", baseline_disagreements)
        assert reference == keys
        for split in ["random", "idioms"]:
            for masked in ["0", "1"]:
                group = [r for r in rows if r["split"] == split and r["masked"] == masked]
                expected_totals = {"en": {"random": 664, "idioms": 88}, "zh": {"random": 672, "idioms": 106}}
                assert len(group) == expected_totals[lang][split]
                correct = sum(int(r["correct"]) for r in group)
                recovered = sum(r["correct"] == "1" and r["original_prediction"] != r["b"] for r in group)
                lost = sum(r["correct"] == "0" and r["original_prediction"] == r["b"] for r in group)
                results.append(dict(language=lang, format=fmt, split=split, masked=int(masked), correct=correct,
                                    n=len(group), accuracy_pct=round(100*correct/len(group), 3),
                                    recovered_vs_archive=recovered, lost_vs_archive=lost,
                                    b_id_preserved=sum(r["b_ids"] == r["original_b_id"] for r in group),
                                    b_single_token=sum(len(r["b_ids"].split()) == 1 for r in group)))
for name, data in [("results.csv", results), ("predictions.csv", all_rows)]:
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
print(json.dumps(results))
