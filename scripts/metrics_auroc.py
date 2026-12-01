"""Compute AUROC and 95% confidence intervals for reliability metrics vs LLM-judge labels.

Use --include / --exclude to filter which metrics are used. Use --lower_is_better to flip the sign of metrics where higher = less reliable.

Usage:
    python scripts/metrics_auroc.py <result_json> --targets <target_name> --include <glob_pattern> --exclude <glob_pattern> --lower_is_better <glob_pattern> --out <output_json>
"""
import argparse
import fnmatch
import json
import math

import numpy as np

# Defaults. Every one of them can be overridden from the command line

SIGNALS_KEY = "reliability_signals"

METRIC_KEYS = ("retrieval_metrics", "uncertainty_metrics", "p_true_score")

DEFAULT_EXCLUDE = ("*num_tokens*",)

# Metrics were a higher value means less reliable. Their sign is flipped so that AUROC reads the same way
DEFAULT_LOWER_IS_BETTER = ("*entropy*",)

_UNKNOWN_LABELS = (None, "not_applicable", "error")

def judge_label(item: dict, field: str):
    judge = item.get("llm_judge") or {}
    return judge.get(field, item.get(field))

def abstained(item: dict) -> bool:
    judge = item.get("llm_judge") or {}
    if "abstained" in judge:
        return bool(judge["abstained"])
    return "[ABSTENCION]" in (item.get("generated_response") or "")

def answered_target(good_values: set, 
                    field: str, 
                    unanswerable_is_bad: bool = False, 
                    drop_values: frozenset = frozenset(), 
                    require_answer: bool = True):
    def fn(item: dict):
        if require_answer and abstained(item):
            return None
        value = judge_label(item, field)
        if value in drop_values:
            return None
        if value in _UNKNOWN_LABELS:
            # No usable label: an answered unanswerable question is still a failure
            return False if (unanswerable_is_bad and not item.get("answerable", False)) else None
        return value in good_values
    return fn

TARGETS = {
    "answerable": lambda item: bool(item.get("answerable", False)),
    # Is the delivered answer correct
    "answered_correct": answered_target({"correct"}, "correctness", unanswerable_is_bad=True),
    "answered_correct_or_partial": answered_target({"correct", "partially_correct"}, "correctness", unanswerable_is_bad=True),
    # Is the delivered answer supported by the retrieved context
    "answered_faithful":answered_target({"supported"}, "faithfulness"),
    "answered_faithful_or_partial": answered_target({"supported", "partically_supported"}, "faithfulness"),
    # Is the retrieved context sufficient
    "context_sufficient": answered_target({"sufficient"}, "context_sufficiency", require_answer=False),
    "context_sufficient_or_partial": answered_target({"sufficient", "partially_sufficient"}, "context_sufficiency", require_answer=False),
    # Partial class drop (ceiling of each signal, without the ambigous class)
    "answered_correct_no_partial":answered_target({"correct"}, "correctness", unanswerable_is_bad=True, drop_values=frozenset({"partially_correct"})),
    "answered_faithful_no_partial":answered_target({"supported"}, "faithfulness", drop_values=frozenset({"partially_supported"})),
    "context_sufficient_no_partial": answered_target({"sufficient"}, "context_sufficient", require_answer=False, drop_values=frozenset({"partially_sufficient"})),
}

# dimension: (strict target, permissive target)
SCENARIOS = {
    "corectness": ("answered_correct", "answered_correct_or_partial"),
    "faithfulness": ("answered_faithful", "answered_faithful_or_partial"),
    "context_sufficiency": ("context_sufficient", "context_sufficient_or_partial"),
}

# ----------------------
# Metric discovery
# ----------------------

def flatten(obj, prefix: str, out: dict) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            flatten(value, f"{prefix}{key}.", out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and math.isfinite(obj):
        out[prefix[:-1]] = float(obj)
        
def matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name,p) for p in patterns)

def extract_features(signals: dict, include = None, exclude = ()) -> dict:
    signals = signals or {}
    flat = {}
    for key in METRIC_KEYS:
        if key in signals:
            flatten(signals[key], f"{key}.", flat)
    return {
        name: value for name, value in flat.items()
        if (not include or matches(name, include)) and not matches(name, exclude)
    }
    
def load_items(paths: list[str], include = None, exclude = ()) -> list[dict]:
    items = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for entry in json.load(f):
                items.append({"entry": entry,
                              "features": extract_features(entry.get(SIGNALS_KEY), include, exclude)})
                
    for key in METRIC_KEYS:
        if not any(key in (it["entry"].get(SIGNALS_KEY) or {}) for it in items):
            print(f"[WARN] METRIC_KEYS entry '{key}' was not found in any question's {SIGNALS_KEY}.")
    no_signals = sum(1 for it in items if not it["features"])
    no_judge = sum(1 for it in items if not it["entry"].get("llm_judge"))
    if no_signals:
        print(f"[WARN] {no_signals}/{len(items)} questions have no usable {SIGNALS_KEY}")
    if no_judge:
        print(f"[WARN] {no_judge}/{len(items)} questions have no llm_judge block.")
        
    return items

# ----------------------
# AUROC
# ----------------------

def auroc(pos: np.ndarray, neg:np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)

def bootstrap_ci(pos: np.ndarray, neg: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    stats = [auroc(rng.choice(pos,len(pos)), rng.choice(neg,len(neg))) for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

def auroc_table(items: list[dict], target_fn, lower_is_better = (), min_per_class: int = 3, n_boot: int = 2000) -> dict:
    labelled = [(it, target_fn(it["entry"])) for it in items]
    labelled = [(it, y) for it, y in labelled if y is not None]
    n_pos_total = sum(1 for _, y in labelled if y)
    n_neg_total = len(labelled) - n_pos_total
    
    names = sorted({k for it, _ in labelled for k in it["features"]})
    rows = []
    for name in names:
        flipped = matches(name, lower_is_better)
        sign = -1.0 if flipped else 1.0
        pos = np.array([sign * it["features"][name] for it, y in labelled if y and name in it["features"]])
        neg = np.array([sign * it["features"][name] for it, y in labelled if not y and name in it["features"]]) 
        
        row = {
            "metric": name,
            "flipped": flipped,
            "n_pos": len(pos),
            "n_neg": len(neg),
            "constant": bool(len(pos) + len(neg) and np.ptp(np.concatenate([pos, neg])) == 0),
            "auroc": None,
            "ci_low": None,
            "ci_high": None,
        }
        
        if len(pos) >= min_per_class and len(neg) >= min_per_class:
            row["auroc"] = auroc(pos, neg)
            row["ci_low"], row["ci_high"] = bootstrap_ci(pos, neg, n_boot=n_boot)
        rows.append(row)
        
    rows.sort(key=lambda r: (r["auroc"] is None, -(r["auroc"] or 0.0), r["metric"]))
    return {"n_pos": n_pos_total, "n_neg": n_neg_total, "rows": rows}

def print_table(target_name: str, table: dict) -> None:
    print("\n" + "=" * 90)
    print(f"TARGET: {target_name}   (positives: {table['n_pos']}, negatives: {table['n_neg']})")
    print("=" * 90)
    if not table["rows"]:
        print("No labelled questions (or no metrics) for this target.")
        return
    print(f"{'metric':<52}{'AUROC':>7}  {'IC 95%':<13}{'n_pos':>6}{'n_neg':>6}")
    for r in table["rows"]:
        name = r["metric"] + (" [inv]" if r["flipped"] else "")
        if r["auroc"] is None or r["constant"]:
            label = "const" if r["constant"] else "n/a"
            print(f"{name:<52}{label:>7}  {'-':<13}{r['n_pos']:>6}{r['n_neg']:>6}")
        else:
            ci = f"[{r['ci_low']:.2f},{r['ci_high']:.2f}]"
            print(f"{name:<52}{r['auroc']:>7.2f}  {ci:<13}{r['n_pos']:>6}{r['n_neg']:>6}")


def robust_metrics(strict: dict, permissive: dict, min_ci_low: float = 0.5) -> list[dict]:
    perm = {r["metric"]: r for r in permissive["rows"]}
    out = []
    for r in strict["rows"]:
        p = perm.get(r["metric"])
        if p is None or r["auroc"] is None or p["auroc"] is None or r["constant"] or p["constant"]:
            continue
        if r["ci_low"] > min_ci_low and p["ci_low"] > min_ci_low:
            out.append({"metric": r["metric"],
                        "auroc_strict": r["auroc"], 
                        "ci_strict": [r["ci_low"], r["ci_high"]],
                        "auroc_permissive": p["auroc"],
                        "ci_permissive": [p["ci_low"], p["ci_high"]],
                        "auroc_min": min(r["auroc"], p["auroc"])})
    out.sort(key = lambda x: (-x["auroc_min"], x["metric"]))
    return out

def print_robust(dimension: str, rows: list[dict], min_ci_low: float) -> None:
    print("\n" + "#" * 90)
    print(f"ROBUST METRICS for {dimension} (IC95 lower bound > {min_ci_low} in strict AND permissive)")
    print("#" * 90)
    if not rows:
        print("None.")
        return
    print(f"{'metric':<52}{'strict':>8}{'perm.':>8}{'min':>7}")
    for r in rows:
        print(f"{r['metric']:<52}{r['auroc_strict']:>8.2f}{r['auroc_permissive']:>8.2f}{r['auroc_min']:>7.2f}")

def main() -> None:
    parser = argparse.ArgumentParser(description="AUROC + 95% CI of reliability metrics vs LLM-judge labels")
    parser.add_argument("inputs", nargs="+", help="Result JSON(s) with reliability_signals and llm_judge")
    parser.add_argument("--targets", nargs="*", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--include", nargs="*", default=None,
                        help="Glob patterns over the dotted metric name; only matching metrics are used")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Glob patterns over the dotted metric name to ignore (added to DEFAULT_EXCLUDE)")
    parser.add_argument("--lower_is_better", nargs="*", default=[],
                        help=f"Extra glob patterns of metrics where higher = less reliable, added to the defaults "
                             f"({' '.join(DEFAULT_LOWER_IS_BETTER)}). Their sign is flipped.")
    parser.add_argument("--no_defaults", action="store_true",
                        help="Ignore DEFAULT_EXCLUDE and DEFAULT_LOWER_IS_BETTER")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--min_per_class", type=int, default=10,
                        help="Minimum positives and negatives required to report an AUROC")
    parser.add_argument("--min_ci_low", type = float, default=0.5,
                        help="Selection rule: IC95 lower bound must exceed this value in both scenarios")
    parser.add_argument("--out", default=None, help="Optional path to save all tables as JSON")
    
    args = parser.parse_args()

    exclude = list(args.exclude) + ([] if args.no_defaults else list(DEFAULT_EXCLUDE))
    lower_is_better = list(args.lower_is_better) + ([] if args.no_defaults else list(DEFAULT_LOWER_IS_BETTER))

    items = load_items(args.inputs, args.include, exclude)
    metrics_found = sorted({k for it in items for k in it["features"]})
    print(f"{len(items)} questions, {len(metrics_found)} metrics discovered.")

    result = {"metrics": metrics_found, "targets": {}}
    for target in args.targets:
        table = auroc_table(items, TARGETS[target], lower_is_better, args.min_per_class, args.n_boot)
        result["targets"][target] = table
        print_table(target, table)

    result["selection"] = {}
    for dimension, (strict_t, perm_t) in SCENARIOS.items():
        if strict_t in result["targets"] and perm_t in result["targets"]:
            rows = robust_metrics(result["targets"][strict_t], result["targets"][perm_t], args.min_ci_low)
            result["selection"][dimension] = rows
            print_robust(dimension, rows, args.min_ci_low)
            
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nTables saved in {args.out}")


if __name__ == "__main__":
    main()