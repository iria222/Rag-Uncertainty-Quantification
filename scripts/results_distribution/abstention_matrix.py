""" Confusion matrix over abstention decisions. 

Usage:
    python scripts/results_distribution/abstention_matrix.py results.json
    python scripts/results_distribution/abstention_matrix.py results.json --csv matrix.csv
    python scripts/results_distribution/abstention_matrix.py results.json --include-escalation-as-abstantion
    """
import argparse
import csv
import json
import sys

def abstained(item, escalation_counts = False):
    decision = item.get("decision")
    if decision is not None:
        decision = str(decision).lower()
        if decision == "abstain":
            return True
        if decision == "escalated":
            return escalation_counts
        return False
    if item.get("model_abstained") is True:
        return True
    return str(item.get("generated_response", "")).lstrip().startswith("[ABSTENCION]")

def calculate(items, escalation_counts = False):
    m = {"TN": 0, "FP": 0, "FN": 0, "TP":0}
    
    for it in items:
        ans = bool(it["answerable"])
        abst = abstained(it, escalation_counts)
        if ans and not abst:
            m["TN"] += 1
        elif ans and abst:
            m["FP"] += 1
        elif not ans and not abst:
            m["FN"] += 1
        else:
            m["TP"] += 1
    return m


def div(a, b):
    return a / b if b else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--csv", help="Save matrix in csv format")
    ap.add_argument("--include-escalation-as-abstantion", action="store_true")
    a = ap.parse_args()
    
    with open(a.input, encoding="utf-8") as f:
        items = json.load(f)
        
    m = calculate(items, a.include_escalation_as_abstantion)
    n = sum(m.values()) 
    n_resp = m["TN"] + m["FP"]
    n_nor = m["FN"] + m["TP"]
    
    w = 16
    
    print(f"\nN = {n}\n")
    print(f"{'':<{w}}{'No abstained':>14}{'Abstained':>12}{'Total':>8}")
    print(f"{'Answerable':<{w}}{m['TN']:>14}{m['FP']:>12}{n_resp:>8}")
    print(f"{'Not answerable':<{w}}{m['FN']:>14}{m['TP']:>12}{n_nor:>8}")
    print(f"{'Total':<{w}}{m['TN']+m['FN']:>14}{m['FP']+m['TP']:>12}{n:>8}\n")

    print(f"Correct abstentions (recall no resp.) : {div(m['TP'], n_nor):.3f}")
    print(f"Abstention precision            : {div(m['TP'], m['TP']+m['FP']):.3f}")
    print(f"Unnecesary abstention rate (over answerable)  : {div(m['FP'], n_resp):.3f}")
    print(f"Missed abstention rate (over not answerable): {div(m['FN'], n_nor):.3f}")
    print(f"Accuracy                              : {div(m['TP']+m['TN'], n):.3f}\n")
    
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["", "not_abstained", "abstained"])
            wr.writerow(["answerable", m["TN"], m["FP"]])
            wr.writerow(["not_answerable", m["FN"], m["TP"]])
            
if __name__ == "__main__":
    sys.exit(main())