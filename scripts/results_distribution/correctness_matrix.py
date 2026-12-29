"""Correctness matrix over answerable questions

Usage:
    python scripts/results_distribution/correctness_matrix.py results.json
    python scripts/results_distribution/correctness_matrix.py results.json --csv matrix.csv
"""

import argparse
import csv
import json
import sys

LABELS = {
    "correct": "correct",
    "partially_correct": "partially_correct",
    "incorrect": "incorrect",
    "not_applicable": "abstained"
}

def calculate(items):
    counts = {label: 0 for label in LABELS}
    invalid = []
    
    for it in items:
        if not it["answerable"]:
            continue
        label = (it.get("llm_judge") or {}).get("correctness")
        if label in LABELS:
            counts[label] += 1
        else:
            invalid.append((it.get("id", "<no id>"), label))
    return counts, invalid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--csv", help="Save matrix in csv format")
    a = ap.parse_args()
    
    with open(a.input, encoding = "utf-8") as f:
        items = json.load(f)
        
    counts, invalid = calculate(items)
    n = sum(counts.values())
    
    names = list(LABELS.values()) + ["Total"]
    values = list(counts.values()) + [n]
    widths = [max(len(name), 7) + 3 for name in names]
    w = 16
    
    def row(title, cells):
        return f"{title:<{w}}" + "".join(f"{c:>{cw}}" for c, cw in zip(cells, widths))
    
    print(f"\nN (answerable) = {n}\n")
    print(row("", names))
    print(row("Answerable", values))
    
    if n:
        print(row("%", [f"{v / n:.1%}" for v in values]))
    print()
    
    if invalid:
        print(f"WARNING: {len(invalid)} answerable item(s) excluded (missing or unknown correctness label):", file=sys.stderr)
        for item_id, label in invalid:
            print(f"  {item_id}: {label!r}", file=sys.stderr)
    if a.csv:
        with open(a.csv, "w", newline="", encoding = "utf-8") as f:
            wr = csv.writer(f)
            wr.writerow([""] + list(LABELS.values()))
            wr.writerow(["answerable"] + list(counts.values()))
            
if __name__ == "__main__":
    sys.exit(main())
    