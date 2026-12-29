"""Context sufficiency matrix

Usage:
    python scripts/context_sufficiency_matrix.py results.json
    python scripts/context_sufficiency_matrix.py results.json --csv matrix.csv
"""

import argparse
import csv
import json
import sys

COLUMNS = ["sufficient", "partially_sufficient", "insufficient"]

CORRECTNESS = {
    "correct": "correct",
    "partially_correct": "partially_correct",
    "incorrect": "incorrect",
    "not_applicable": "abstained"
}

def calculate(items):
    answerable = {name: dict.fromkeys(COLUMNS, 0) for name in CORRECTNESS.values()}
    not_answerable = dict.fromkeys(COLUMNS, 0)
    invalid = []
    
    for it in items:
        item_id = it.get("id", "<no_id>")
        judge = it.get("llm_judge") or {}
        context = judge.get("context_sufficiency")
        
        if context not in COLUMNS:
            invalid.append((item_id, "context_sufficiency", context))
            continue
        
        if not it["answerable"]:
            not_answerable[context] += 1
            continue
            
        correctness = judge.get("correctness")
        if correctness not in CORRECTNESS:
            invalid.append((item_id, "correctness", correctness))
            continue
        answerable[CORRECTNESS[correctness]][context] += 1
    return answerable, not_answerable, invalid

def add(rows):
    return {c: sum(r[c] for r in rows) for c in COLUMNS}

def with_total(row):
    values = [row[c] for c in COLUMNS]
    return values + [sum(values)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--csv", help="Save matrix in csv format")
    a = ap.parse_args()
    
    with open(a.input, encoding="utf-8") as f:
        items = json.load(f)
        
    answerable, not_answerable, invalid = calculate(items)
    answerable_total = add(answerable.values())
    total = add([answerable_total, not_answerable])
    
    names = COLUMNS + ["Total"]
    widths = [max(len(name), 7) + 3 for name in names]
    w = 22
    
    def line(title, cells):
        print(f"{title:<{w}}" + "".join(f"{c:>{cw}}" for c, cw in zip(cells, widths)))
    
    print(f"\nN = {sum(total.values())}\n")
    line("", names)
    line("Answerable", with_total(answerable_total))
    
    for name, row in answerable.items():
        line(f"  {name}", with_total(row))
        
    line("Not answerable", with_total(not_answerable))
    line("Total", with_total(total))
    print()
    
    if invalid:
        print(f"WARNING: {len(invalid)} item(s) excluded (missing or unknown label):", file=sys.stderr)
        for item_id, field, value in invalid:
            print(f"  {item_id}: {field} = {value!r}", file=sys.stderr)
    
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["answerability", "correctness"] + names)
            for name, row in answerable.items():
                wr.writerow(["answerable", name] + with_total(row))
            wr.writerow(["not_answerable", ""] + with_total(not_answerable))
            
if __name__ == "__main__":
    sys.exit(main())
