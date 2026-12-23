"""Risk-coverage curves for the two threshold politic"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence
import matplotlib.pyplot as plt
from matplotlib import cm, colors

import numpy as np
import pandas as pd

DEFAULT_RETRIEVAL_SIGNAL = "rerank_max_score"
DEFAULT_GENERATION_SIGNAL = "p_true_score"

# Goal coverage: "answerable_coverage" | "coverage"
COVERAGE_COL = "answerable_coverage"
COVERAGE_LABELS = {"answerable_coverage": "Coverage of answerable questions",
                   "coverage": "Global coverage"}

ANSWERABLE_PATH = "answerable"

N_THRESHOLDS = 25
GRID_MODE = "quantile"

EXPLICIT_GRIDS: dict[str, Sequence[float]] = {} # Optional

RISK_TARGETS = (0.05, 0.1, 0.2)

MODEL_ABSTAINED_PATHS = ("model_abstained", "llm_judge.abstained")
CORRECTNESS_PATHS = ("llm_judge.correctness",)

CORRECT_VALUES = {"correct"}
PARTIAL_VALUES = {"partially_correct"}
INCORRECT_VALUES = {"incorrect"}

NOT_APPLICABLE_VALUES = {"not_applicable"}

SUFFICIENCY_PATHS = ("llm_judge.context_sufficiency",)
SUFFICIENT_VALUES = {"sufficient"}
PARTIAL_SUFFICIENT_VALUES = {"partially_sufficient"}
INSUFFICIENT_VALUES = {"insufficient"}

def get_path(obj: dict, path:str, default = None):
    cur = obj
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur

def get_first_path(obj: dict, paths: Sequence[str], default = None):
    for p in paths:
        v = get_path(obj, p)
        if v is not None:
            return v
    return default

def detect_path(records:list[dict], paths: Sequence[str]) -> str | None:
    for p in paths:
        if any(get_path(r, p) is not None for r in records):
            return p
    return None



@dataclass
class Signal:
    name: str
    fn: Callable[[list[dict]], np.ndarray]
    higher_is_better: bool = True
    
    def values(self, records:list[dict]) -> np.ndarray:
        return np.asarray(self.fn(records), dtype=float)
    
    def accepts(self, values: np.ndarray, t: float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            ok = values >= t if self.higher_is_better else values <=t
        return ok & ~np.isnan(values)
    
    def make_grid(self, values: np.ndarray, n: int, mode: str) -> np.ndarray:
        if self.name in EXPLICIT_GRIDS:
            return np.unique(np.asarray(EXPLICIT_GRIDS[self.name], dtype=float))
        v = values[~np.isnan(values)]
        if mode == "quantile":
            grid = np.quantile(v, np.linspace(0,1,n))
        elif mode == "linspace":
            grid = np.linspace(v.min(), v.max(), n)
        else:
            raise ValueError(f"grid_mode unknown: {mode}")
        return np.unique(grid)
    
    
    
def field_signal(name: str, path: str, higher_is_better: bool = True) -> Signal:
    """Signal took from input JSON"""
    def fn(records):
        out = []
        for r in records:
            v = get_path(r, path)
            out.append(float(v) if isinstance(v, (int, float)) else np.nan)
        return np.array(out)
    return Signal(name, fn, higher_is_better)

def composite_signal(name: str, parts: Sequence[Signal], weights: Sequence[float] | None = None, normalize: str = "zscore") -> Signal:
    """Lineal combination of multiple signals"""
    w = np.ones(len(parts)) if weights is None else np.asarray(weights, float)
    
    def fn(records):
        cols = []
        for p in parts:
            v = p.values(records)
            v = v if p.higher_is_better else -v
            if normalize == "zscore":
                v = (v - np.nanmean(v)) / (np.nanstd(v) or 1.0)
            elif normalize == "minmax":
                rng = np.nanmax(v) - np.nanmin(v)
                v = (v - np.nanmin(v)) / (rng or 1.0)
            elif normalize != "none":
                raise ValueError(f"normalize desconocido: {normalize}")
            cols.append(v)
        return np.sum(np.stack(cols) * w[:,None], axis = 0)
    
    return Signal(name, fn, higher_is_better=True)


def build_signals() -> dict[str, Signal]:
    """Build and return the dictionary of reliability signals"""
    signals: dict[str, Signal] = {}
    
    # Retrieval
    for stage in ("retrieval", "rerank"):
        for metric in ("max_score", "score_gap", "std", "lsmv"):
            name = f"{stage}_{metric}"
            path = f"reliability_signals.retrieval_metrics.{stage}.{metric}"
            
            signals[name] = field_signal(name = name,path = path,higher_is_better = True)
            
    # Generation
    for metric in ("mean_token_entropy", "max_token_entropy", "p90_entropy"):
        signals[metric] = field_signal(name = metric, path= f"reliability_signals.uncertainty_metrics.{metric}", higher_is_better=False)
        
    signals["p_true_score"] = field_signal(name = "p_true_score", path=f"reliability_signals.p_true_score", higher_is_better=True)
    
    # Example of composite signal
    # signals["gen_p90_ptrue"] = composite_signal(name = "gen_p90_ptrue", 
    #       parts = [signals["p90_entropy"], 
    #       signals["p_true_score"]], 
    #       weights = [1.0,1.0])
    
    return signals

def load_records(path: str | Path, labels_path: str | Path | None = None) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if labels_path:
        raw = json.loads(Path(labels_path).read_text(encoding = "utf-8"))
        if isinstance(raw, dict):
            by_id = raw
        else:
            by_id = {item["id"]: get_first_path(item, CORRECTNESS_PATHS, item.get("label")) for item in raw}
        for r in records:
            if r["id"] in by_id:
                r["_label_raw"] = by_id[r["id"]]
    return records

def norm(x) -> str:
    return str(x).strip().lower().replace(" ", "_").replace("-","_")

def extract_correct(records: list[dict], partial_as_correct: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    strict: partial = incorrect
    permissive: partial = correct
    """
    out, na, missing = [], [], []
    for r in records:
        raw = r["_label_raw"] if "_label_raw" in r else get_first_path(r, CORRECTNESS_PATHS)
        k = None if raw is None else norm(raw)
        is_na = k in NOT_APPLICABLE_VALUES
        if raw is None:
            missing.append(r["id"])
        na.append(is_na)
        if k in CORRECT_VALUES:
            out.append(True)
        elif k in PARTIAL_VALUES:
            out.append(partial_as_correct)
        elif k in INCORRECT_VALUES or is_na or raw is None:
            out.append(False)
        else:
            raise ValueError(f"Unknown correctness label {raw!r} in {r["id"]}")
        
    if missing:
        raise ValueError(f"Missing correctness labels in {len(missing)} / {len(records)} registers")
    return np.array(out, dtype=bool), np.array(na, dtype=bool)

def extract_sufficient(records: list[dict], partial_as_sufficient: bool) -> np.ndarray:
    """
    strict: partially_sufficient = insufficient
    permissive: partially_sufficient = sufficient
    """
    out, missing = [], []
    for r in records:
        raw = get_first_path(r, SUFFICIENCY_PATHS)
        k = None if raw is None else norm(raw)
        if k in SUFFICIENT_VALUES:
            out.append(True)
        elif k in PARTIAL_SUFFICIENT_VALUES:
            out.append(partial_as_sufficient)
        elif k in INSUFFICIENT_VALUES:
            out.append(False)
        elif raw is None:
            missing.append(r["id"])
            out.append(False)
        else:
            raise ValueError(f"Unknown sufficiency label {raw!r} in {r["id"]}")
    
    if missing:
        raise ValueError(f"Missing sufficiency labels in {len(missing)} / {len(records)} registers")
    return np.array(out, dtype=bool)

def extract_answerable(records: list[dict]) -> np.ndarray:
    vals = [get_path(r, ANSWERABLE_PATH) for r in records]
    bad = [r["id"] for r, v in zip(records, vals) if not isinstance(v, bool)]
    if bad:
        raise ValueError(f"'{ANSWERABLE_PATH}' missing or not boolean in {len(bad)} registers")
    return np.array(vals, dtype=bool)

def extract_model_abstained(records:list[dict]) -> np.ndarray:
    path = detect_path(records, MODEL_ABSTAINED_PATHS)
    if path is None:
        print(f"[WARNING] No model abstention was found in {MODEL_ABSTAINED_PATHS}")
        return np.zeros(len(records), dtype=bool)
    return np.array([bool(get_path(r, path, False)) for r in records])


def evaluate_grid(records: list[dict],
                  sig_r: Signal,
                  sig_g: Signal,
                  correct: np.ndarray,
                  model_abs: np.ndarray,
                  n_threshold: int,
                  grid_mode: str,
                  sufficient: np.ndarray,
                  answerable:np.ndarray) -> pd.DataFrame:
    
    N = len(records)
    r_vals, g_vals = sig_r.values(records), sig_g.values(records)
    t_r = sig_r.make_grid(r_vals, n_threshold, grid_mode)
    t_g = sig_g.make_grid(g_vals, n_threshold, grid_mode)
    
    acc_r = np.stack([sig_r.accepts(r_vals, t) for t in t_r])
    acc_g = np.stack([sig_g.accepts(g_vals, t) for t in t_g])
        
    pass_r = acc_r[:, None, :]
    pass_g = acc_g[None, :, :]
    ma = model_abs[None, None, :]
    answered = pass_r & pass_g & ~ma
    wrong = answered & ~correct[None, None, :]
    
    n_ans = answered.sum(2)
    n_wrong = wrong.sum(2)
    able = answerable[None, None, :]
    n_able, n_unable = int(answerable.sum()), int((~answerable).sum())
    n_able_ans = (answered & able).sum(2)
    n_unable_abst = (~answered & ~able).sum(2)
    n_pass_r = acc_r.sum(1).astype(int)
    n_insuf = (acc_r & ~sufficient[None, :]).sum(1).astype(int)
    rows = []
    
    for i, tr in enumerate(t_r):
        for j, tg in enumerate(t_g):
            a, w = int(n_ans[i,j]), int(n_wrong[i,j])
            rows.append(dict(
                i_r = i, i_g = j, t_retrieval = tr, t_generation = tg,
                n_total = N, n_answered = a, n_wrong = w,
                coverage = a / N,
                n_answerable = n_able, n_unanswerable = n_unable,
                n_answerable_answered = int(n_able_ans[i,j]),
                n_unanswerable_abstained = int(n_unable_abst[i,j]),
                answerable_coverage = n_able_ans[i,j] / n_able if n_able else np.nan,
                unanswerable_recall = n_unable_abst[i,j] / n_unable if n_unable else np.nan,
                risk = w / a if a else np.nan,
                generalized_risk = w / N,
                n_pass_retrieval = n_pass_r[i], n_insufficient = n_insuf[i],
                cov_retrieval = n_pass_r[i] / N,
                risk_retrieval = n_insuf[i] / n_pass_r[i] if n_pass_r[i] else np.nan,
                abst_retrieval = int((~acc_r[i]).sum()),
                abst_model = int((acc_r[i] & model_abs).sum()),
                abst_generation = int((acc_r[i] & ~model_abs & ~acc_g[j]).sum()),
            ))
    out = pd.DataFrame(rows)
    
    total = out["n_answered"] + out["abst_retrieval"] + out["abst_model"] + out["abst_generation"]
    if not (total == N).all():
        raise RuntimeError("Inconsistency: answered + abstention != total answered")
    return out

def pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Maximize coverage, minimize risk"""
    d = df.dropna(subset = ["risk"]).sort_values([COVERAGE_COL, "risk"], ascending=[False, True])
    keep, best = [], np.inf
    for idx, row in d.iterrows():
        if row["risk"] < best:
            keep.append(idx)
            best = row["risk"]
    return d.loc[keep].sort_values(COVERAGE_COL).reset_index(drop = True)

def best_at_risk(df: pd.DataFrame, alpha: float, max_risk_retrieval: float | None = None) -> pd.Series | None:
    """
    Max coverage with generation risk <= alpha and retrieval risk <= cap.
    If tie: minimize risk, maximize unanswerable_recall
    """
    
    cap = alpha if max_risk_retrieval is None else max_risk_retrieval
    ok = df[(df["n_answered"] > 0) & (df["risk"] <= alpha) & (df["risk_retrieval"] <= cap)]
    if ok.empty:
        return None
    return ok.sort_values([COVERAGE_COL, "risk", "unanswerable_recall"], ascending = [False, True, False]).iloc[0]

def decide_questions(records: list[dict], sig_r: Signal, sig_g:Signal, t_r: float, t_g:float, model_abs: np.ndarray) -> pd.DataFrame:
    """Decision for each question given a (T_R, T_G) pair"""
    r_vals, g_vals = sig_r.values(records), sig_g.values(records)
    pass_r, pass_g = sig_r.accepts(r_vals, t_r), sig_g.accepts(g_vals, t_g)
    source = np.full(len(records), "", dtype=object)
    source[~pass_r] = "retrieval"
    source[pass_r & model_abs] = "model"
    source[pass_r & ~model_abs & ~pass_g] = "generation"
    
    return pd.DataFrame(dict(
        id = [r["id"] for r in records],
        decision = np.where(source == "", "answer", "abstain"),
        abstention_source = source,
        model_abstained = model_abs, passes_retrieval = pass_r, passes_generation = pass_g,
        retrieval_value = r_vals, generation_value = g_vals
    ))
    
def build_decision_table(records, sig_r, sig_g, points, model_abs, correct, sufficient) -> pd.DataFrame:
    extras = pd.DataFrame(dict(
        answerable = [r.get("answerable") for r in records],
        correctness = [r["_label_raw"] if "_label_raw" in r else get_first_path(r, CORRECTNESS_PATHS) for r in records],
        context_sufficiency = [get_first_path(r, SUFFICIENCY_PATHS) for r in records],
        is_correct = correct, is_sufficient = sufficient
    ))
    tables = []
    for label, t_r, t_g, row in points:
        t = decide_questions(records, sig_r, sig_g, t_r, t_g, model_abs)
        if row is not None:
            cnt = t["abstention_source"].value_counts()
            ok = ((t["decision"] == "answer").sum() == row["n_answered"]
                  and cnt.get("retrieval", 0) == row["abst_retrieval"]
                  and cnt.get("model", 0) == row["abst_model"]
                  and cnt.get("generation", 0) == row["abst_generation"])
            if not ok:
                raise RuntimeError(f"Decision table does not match the grid in {label}")
        t = pd.concat([t, extras], axis = 1)
        t.insert(0, "point", label)
        t.insert(1, "t_retrieval", t_r)
        t.insert(2, "t_generation", t_g)
        tables.append(t)
    return pd.concat(tables, ignore_index = True) if tables else pd.DataFrame()




def plot_curves(df, frontier, bests, sig_r, sig_g, curve_by, title, out):
    
    by_col = "i_r" if curve_by == "generation" else "i_g"
    color_sig = sig_r if curve_by == "generation" else sig_g
    sweep_sig = sig_g if curve_by == "generation" else sig_r
    cvals = "t_retrieval" if curve_by == "generation" else "t_generation"
    cnorm = colors.Normalize(df[cvals].min(), df[cvals].max())
    cmap = cm.viridis
    
    fig, ax = plt.subplots(figsize = (8.5, 6))
    for _, g in df.groupby(by_col):
        g = g.dropna(subset=["risk"]).sort_values(COVERAGE_COL)
        if g.empty:
            continue
        ax.plot(g[COVERAGE_COL], g["risk"], "-o", ms = 3, lw = 1, alpha = 0.7, color = cmap(cnorm(g[cvals].iloc[0])))
        
    ax.plot(frontier[COVERAGE_COL], frontier["risk"], "-o", color = "red", lw = 2, ms = 4, label = "Pareto frontier (all combinations)")
    
    for alpha, row in bests.items():
        if row is None:
            continue
        ax.plot(row[COVERAGE_COL], row["risk"], "*", ms = 15, mec = "k", mfc = "gold", zorder = 5)
        ax.annotate(f"alpha <= {alpha:g}\nT_R={row["t_retrieval"]:.3g}, T_G = {row["t_generation"]:.3g}",
                    (row[COVERAGE_COL], row["risk"]), textcoords="offset points", xytext = (6,8), fontsize = 7)
    sm = cm.ScalarMappable(norm = cnorm, cmap=cmap)
    cb = fig.colorbar(sm, ax = ax)
    cb.set_label(f"Threshold: {color_sig.name}")
    ax.set_xlabel(COVERAGE_LABELS[COVERAGE_COL])
    ax.set_ylabel("Risk")
    ax.set_title(f"{title}\nCada curva barre {sweep_sig.name}", fontsize = 10)
    ax.set_xlim(0,1.02)
    ax.set_ylim(bottom = 0)
    ax.grid(alpha = 0.3)
    ax.legend(loc= "upper left", fontsize = 8)
    fig.tight_layout()
    fig.savefig(out, dpi = 150)
    plt.close(fig)
    
def plot_retrieval_curve(df, sig_r, title, out):
    r = df.drop_duplicates("i_r").dropna(subset = ["risk_retrieval"]).sort_values("cov_retrieval")
    fig, ax = plt.subplots(figsize=(6.5,4.5))
    ax.plot(r["cov_retrieval"], r["risk_retrieval"], "-o", ms = 4)
    ax.set_xlabel("Retrieval coverage")
    ax.set_ylabel("Retrieval risk")
    ax.set_title(f"{title}\nT_R over {sig_r.name} vs context_sufficiency", fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(bottom=0)
    ax.grid(alpha = 0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    
def plot_heatmaps(df, sig_r, sig_g, title, out):
    t_r = np.sort(df["t_retrieval"].unique())
    t_g = np.sort(df["t_generation"].unique())
    cov = df.pivot(index = "t_retrieval", columns = "t_generation", values = COVERAGE_COL).loc[t_r, t_g]
    risk = df.pivot(index = "t_retrieval", columns = "t_generation", values = "risk").loc[t_r, t_g]
    
    fig, axes = plt.subplots(1, 2, figsize = (13, 5.5))
    for ax, mat, name in zip(axes, (cov, risk), (COVERAGE_LABELS[COVERAGE_COL], "Risk")):
        im = ax.imshow(mat.values, origin = "lower", aspect = "auto", cmap = "viridis")
        fig.colorbar(im, ax = ax)
        step_x, step_y = max(1, len(t_g) // 8), max(1, len(t_r) // 8)
        ax.set_xticks(range(0, len(t_g), step_x))
        ax.set_xticklabels([f"{v:.3g}" for v in t_g[::step_x]], rotation = 45)
        ax.set_yticks(range(0,len(t_r), step_y))
        ax.set_yticklabels([f"{v:.3g}" for v in t_r[::step_y]])
        ax.set_xlabel(f"T_G ({sig_g.name})")
        ax.set_ylabel(f"T_R ({sig_r.name})")
        ax.set_title(name)
        
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi = 150)
    plt.close(fig)
    


def print_data_summary(records, sig_r, sig_g):
    labels = Counter(norm(r["_label_raw"] if "_label_raw" in r else get_first_path(r, CORRECTNESS_PATHS))
                     for r in records)
    ma = extract_model_abstained(records)
    print(f"Registers: {len(records)}  |  labels: {dict(labels)}")
    print(f"Model abstentions: {int(ma.sum())}")
    for role, sig in (("retrieval", sig_r), ("generation", sig_g)):
        v = sig.values(records)
        nan_ma = int((np.isnan(v) & ma).sum())
        nan_other = int((np.isnan(v) & ~ma).sum())
        print(f"Signal {role} '{sig.name}': range [{np.nanmin(v):.4g}, {np.nanmax(v):.4g}], "
              f"NaN in abstentions = {nan_ma}, NaN in answered={nan_other}"
              + (" <-- REVIEW" if nan_other else ""))
        

def run_scenario(records, scenario, sig_r, sig_g, args, outdir: Path):
    correct, na = extract_correct(records, partial_as_correct=(scenario == "permissive"))
    model_abs = np.zeros(len(records), bool) if args.ignore_model_abstention else extract_model_abstained(records) 
       
    if (na & ~model_abs).any():
        print(f"[WARNING] {(na & ~model_abs).sum()} answers with not_applicable label but without model abstention "
              f": they are treated as abstention")
    
    model_abs = model_abs | na
    
    sufficient = extract_sufficient(records, partial_as_sufficient=(scenario == "permissive"))
    answerable = extract_answerable(records)
    
    df = evaluate_grid(records, sig_r, sig_g, correct, model_abs, args.n_thresholds, args.grid_mode, sufficient, answerable)
    cap = args.max_retrieval_risk
    par_df = df if cap is None else df[df["risk_retrieval"] <= cap]
    frontier = pareto_frontier(par_df)
    bests = {a: best_at_risk(df, a, cap) for a in args.risk_targets}
    
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir/"grid.csv", index=False)
    
    # Retrieval curve. Doesn't depend on T_G
    df.drop_duplicates("i_r")[["t_retrieval", "n_pass_retrieval", "n_insufficient", "cov_retrieval", "risk_retrieval"]].to_csv(
        outdir / "retrieval_curve.csv", index = False
    )
    frontier.to_csv(outdir / "pareto_frontier.csv", index=False)
    best_df = pd.DataFrame([dict(risk_target = a, **r.to_dict()) for a, r in bests.items() if r is not None])
    best_df.to_csv(outdir / "best_points.csv", index=False)
    
    # Decision table per question
    points = [(f"risk<={a:g}", r["t_retrieval"], r["t_generation"], r) for a, r in bests.items() if r is not None]
    if args.point:
        points.append(("custom", args.point[0], args.point[1], None))
    decisions = build_decision_table(records, sig_r, sig_g, points, model_abs, correct, sufficient)
    decisions.to_csv(outdir / "decisions.csv", index = False)
    
    title = f"Risk-coverage [{scenario}] - R={sig_r.name} - G={sig_g.name} (N={len(records)})"
    plot_curves(df, frontier, bests, sig_r, sig_g, args.curve_by, title, outdir / "risk_coverage_curves.png")
    plot_heatmaps(df, sig_r, sig_g, title, outdir / "heatmaps.png")
    plot_retrieval_curve(df, sig_r, title, outdir / "retrieval_curve.png")
    
    print(f"\n=== Scenario {scenario.upper()} === ({outdir})")
    print(f"Evaluated combinations: {len(df)} | points in pareto frontier: {len(frontier)}")
    print(f"Without retrieval threshold: {int((~sufficient).sum())}/{len(sufficient)} insufficient contexts "
          f"(base retrieval risk {(~sufficient).mean():.3f})")
    answered_by_model = ~model_abs
    
    print(f"Without thresholds (all that corresponds to the model): {int((~correct & answered_by_model).sum())} mistakes "
          f"in {int(answered_by_model.sum())} responses")
    n_total = len(records)
    
    print(f"Answerable questions: {int(answerable.sum())} | not answerable: {int((~answerable).sum())}")
    print(f"Model abstentions: {int(model_abs.sum())}/{n_total} -> maximum possible coverage "
          f"{answered_by_model.sum() / n_total:.3f} (already reduce coverage)")
    
    
    def breakdown(n_ans, a_r, a_m, a_g):
        return (f"answered={n_ans} | abstentions={n_total - n_ans}: "
                f"retrieval={a_r}, model={a_m}, generation={a_g}")
        
    for a, r in bests.items():
        if r is None:
            print(f" risk <= {a:.2f}: there is no combinations that accomplishes this")
        else:
            print(f" risk <= {a:.2f}: T_R={r["t_retrieval"]:.4g}  T_G={r["t_generation"]:.4g}  "
                  f"cov_answerable={r["answerable_coverage"]:.2f}  recall_no_answerable={r["unanswerable_recall"]:.2f}  "
                  f"(global coverage={r["coverage"]:.2f}; {int(r["n_answered"])} answered, {int(r["n_wrong"])} mistakes)")
            print("      " + breakdown(int(r["n_answered"]), int(r["abst_retrieval"]),
                                       int(r["abst_model"]), int(r["abst_generation"])))
    
    if args.point:
        t = decisions[decisions["point"] == "custom"]
        c_ = t["abstention_source"].value_counts()
        n_ans = int((t["decision"] == "answer").sum())
        ans = t["decision"] == "answer"
        able_t = t["answerable"].astype(bool)
        print(f"  manual point: T_R={args.point[0]:.4g}  T_G={args.point[1]:.4g}  "
              f"cov_answerable={(ans & able_t).sum() / max(able_t.sum(), 1):.2f}  "
              f"global coverage={n_ans / n_total:.2f} risk(correction)="
              f"{(~t.loc[ans, "is_correct"]).mean() if n_ans else float("nan"):.3f}")
        print("      " + breakdown(n_ans, int(c_.get("retrieval", 0)), int(c_.get("model", 0)),
                                   int(c_.get("generation", 0))))
    print(f"Decision table per question: {outdir / "decisions.csv"}")
    return df

def main():
    global COVERAGE_COL
    p = argparse.ArgumentParser(description = __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="JSON with the generation and evaluation results")
    p.add_argument("--labels", help="JSON with correctness labels (id -> label)")
    p.add_argument("--outdir", default="risk_coverage_out")
    p.add_argument("--retrieval-signal", default=DEFAULT_RETRIEVAL_SIGNAL)
    p.add_argument("--generation-signal", default=DEFAULT_GENERATION_SIGNAL)
    p.add_argument("--retrieval-lower-is-better", action="store_true", help="Inverts retrieval signal direction")
    p.add_argument("--generation-higher-is-better", action="store_true", help="Inverts generation signal direction")
    p.add_argument("--scenarios", nargs="+", default=["strict", "permissive"], choices=["strict", "permissive"])
    p.add_argument("--n-thresholds", type=int, default=N_THRESHOLDS)
    p.add_argument("--grid-mode", default=GRID_MODE, choices=["quantile", "linspace"])
    p.add_argument("--curve-by", default="generation", choices=["generation", "retrieval"], 
                   help="generation: curve by T_R; retrieval: curve by T_G")
    p.add_argument("--risk-targets", nargs="+", type=float, default=list(RISK_TARGETS))
    p.add_argument("--max-retrieval-risk", type=float, default=None,help="Maximum retrieval risk. By default, same as alpha")
    p.add_argument("--coverage-metric", default=COVERAGE_COL, choices=list(COVERAGE_LABELS), 
                   help="Coverage used in frontier, curves and selection (by default answerable_coverage)")
    p.add_argument("--point", nargs=2, type=float, metavar=("T_R", "T_G"), help="manual threshold pair")
    p.add_argument("--ignore-model-abstention", action="store_true", help="Don't treat model_abstained = True as abstention")
    p.add_argument("--list-signals", action="store_true")
    
    args = p.parse_args()
    COVERAGE_COL = args.coverage_metric
    signals = build_signals()
    
    if args.list_signals:
        for n, s in signals.items():
            print(f"{n:24s} {"higher" if s.higher_is_better else "lower"} is better")
        return
    if not args.input:
        p.error("Input file is missing")
        
    sig_r, sig_g = signals[args.retrieval_signal], signals[args.generation_signal]
    if args.retrieval_lower_is_better:
        sig_r = replace(sig_r, higher_is_better = False)
    if args.generation_higher_is_better:
        sig_g = replace(sig_g, higher_is_better = True)
        
    records = load_records(args.input, args.labels)
    print_data_summary(records, sig_r, sig_g)
    for scenario in args.scenarios:
        run_scenario(records, scenario, sig_r, sig_g, args, Path(args.outdir) / scenario)
        
        
if __name__ == "__main__":
    main()
    
    
    
            