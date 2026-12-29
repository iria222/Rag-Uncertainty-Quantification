"""Judge distribution matrix

Usage:
    python scripts/results_distribution/judge_distribution_matrix.py results.json -d {context_sufficiency|faithfulness}
    python scripts/results_distribution/judge_distribution_matrix.py results.json -d {context_sufficiency|faithfulness} --csv matrix.csv
"""

import argparse
import csv
import json
import sys

DIMENSIONS = {
    "context_sufficiency": {
        "sufficient": "sufficient",
        "partially_sufficient": "partially_sufficient",
        "insufficient": "insufficient"
    },
    "faithfulness": {
        "supported": "supported",
        "partially_supported": "partially_supported",
        "unsupported": "unsupported",
        "not_applicable": "abstained"
    }
}

CORRECTNESS = {
    "correct": "correct",
    "partially_correct": "partially_correct",
    "incorrect": "incorrect",
    "not_applicable": "abstained"
}

def calculate(items, dimension):
    columns = list(DIMENSIONS[dimension])
    answerable = {name: dict.fromkeys(columns, 0) for name in CORRECTNESS.values()}
    not_answerable = dict.fromkeys(columns, 0)
    invalid = []
    
    for it in items:
        item_id = it.get("id", "<no_id>")
        judge = it.get("llm_judge") or {}
        label = judge.get(dimension)
        
        if label not in columns:
            invalid.append((item_id, dimension, label))
            continue
        
        if not it["answerable"]:
            not_answerable[label] += 1
            continue
            
        correctness = judge.get("correctness")
        if correctness not in CORRECTNESS:
            invalid.append((item_id, "correctness", correctness))
            continue
        answerable[CORRECTNESS[correctness]][label] += 1
    return answerable, not_answerable, invalid

def add(rows):
    rows = list(rows)
    return {c: sum(r[c] for r in rows) for c in rows[0]}

def with_total(row):
    values = list(row.values())
    return values + [sum(values)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-d", "--dimension", required=True, choices=DIMENSIONS)
    ap.add_argument("--csv", help="Save matrix in csv format")
    a = ap.parse_args()
    
    with open(a.input, encoding="utf-8") as f:
        items = json.load(f)
        
    answerable, not_answerable, invalid = calculate(items, a.dimension)
    answerable_total = add(answerable.values())
    total = add([answerable_total, not_answerable])
    
    names = list(DIMENSIONS[a.dimension].values()) + ["Total"]
    widths = [max(len(name), 7) + 3 for name in names]
    w = 22
    
    def line(title, cells):
        print(f"{title:<{w}}" + "".join(f"{c:>{cw}}" for c, cw in zip(cells, widths)))
    
    print(f"\nDimension: {a.dimension}\nN = {sum(total.values())}\n")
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
