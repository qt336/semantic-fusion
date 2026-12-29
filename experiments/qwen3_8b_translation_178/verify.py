"""Reproduce the paired counts from the stored direct answers using only Python."""
import csv
import io
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if not c.isspace()
                   and not unicodedata.category(c).startswith("P"))


def check_record(r):
    p = r["input_ids"]
    a, b = r["a_pos"], r["b_pos"]
    assert b == a + 1 and a > 0 and p[a-1] == 198
    assert p[a:b+1] == r["source_ids"]
    assert r["prompt"].split("\n")[0] == r["phrase"]
    assert r["id"].startswith(r["lang"] + "_")
    assert r["verified_zero_per_condition"] == 16 * 32
    for key in ("base", "block", "control"):
        answer = r[key]
        assert not answer["truncated"] and 0 < len(answer["ids"]) < 32
        assert answer["text"] and answer["text"] == answer["text"].strip()


def tabulate(r):
    check_record(r)
    row = {key: r[key] for key in ("id", "lang", "phrase")}
    for key in ("base", "block", "control"):
        row[key] = r[key]["text"]
    for key in ("block", "control"):
        row[key + "_changed"] = int(row[key] != row["base"])
        row[key + "_changed_normalized"] = int(normalize(row[key]) != normalize(row["base"]))
    return row


def summarize(rows, lang, mode):
    subset = [r for r in rows if lang == "all" or r["lang"] == lang]
    suffix = "_changed" if mode == "exact" else "_changed_normalized"
    counts = Counter((r["block" + suffix], r["control" + suffix]) for r in subset)
    n = len(subset)
    block = counts[1, 0] + counts[1, 1]
    control = counts[0, 1] + counts[1, 1]
    return dict(comparison=mode, lang=lang, n=n,
                block_changed=block, block_pct=f"{100*block/n:.2f}",
                control_changed=control, control_pct=f"{100*control/n:.2f}",
                difference_pp=f"{100*(block-control)/n:.2f}",
                block_only=counts[1, 0], control_only=counts[0, 1],
                both=counts[1, 1], neither=counts[0, 0])


def check_csv(name, rows, write):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    expected = buf.getvalue().encode("utf-8")
    path = HERE / name
    if write:
        path.write_bytes(expected)
    assert path.read_bytes() == expected, f"Mismatch in {name}"


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("Use python verify.py [--write] with assertions enabled")
    write = "--write" in sys.argv
    with (HERE / "records.jsonl").open(encoding="utf-8") as f:
        rows = [tabulate(json.loads(line)) for line in f]
    assert len({r["id"] for r in rows}) == len({r["phrase"] for r in rows}) == 178
    assert Counter(r["lang"] for r in rows) == {"en": 72, "zh": 106}
    stats = [summarize(rows, lang, mode) for mode in ("exact", "normalized")
             for lang in ("en", "zh", "all")]
    check_csv("answers.csv", rows, write)
    check_csv("summary.csv", stats, write)
    for s in stats:
        print(f"{s['comparison']:10} {s['lang']:3}   "
              f"block {s['block_changed']}/{s['n']} ({s['block_pct']}%)   "
              f"control {s['control_changed']}/{s['n']} ({s['control_pct']}%)")


if __name__ == "__main__":
    main()
