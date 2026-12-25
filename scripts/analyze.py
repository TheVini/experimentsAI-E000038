"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/accuracy.png.
Confirmatory family (Holm over 2, two-sided Welch, TOST margin +-1.0 pp), treatment minus baseline, test accuracy in pp:
  wht_lr - wht      (does adding a rank-1 term to the Walsh-Hadamard head help?)
  wht_lr - lowrank  (at about matched parameters: 2944 vs 3200 head parameters)
Rule: Holm-significant and |diff| >= 1.0 pp -> difference; TOST significant -> equivalent; otherwise inconclusive.
Exploratory (uncorrected): every arm against dense, lowrank - wht, wht_lr - monarch, tuning summary, seconds per run, divergence."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGIN, ALPHA = 1.0, 0.05
PAIRS = [("wht_lr", "wht"), ("wht_lr", "lowrank")]
EXPLORATORY = [("wht", "dense"), ("lowrank", "dense"), ("wht_lr", "dense"), ("monarch", "dense"), ("lowrank", "wht"), ("wht_lr", "monarch")]


def load(arm, key="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    pt = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"diff_pp": float(diff), "ci95": [float(diff - tc * se), float(diff + tc * se)], "df": float(df), "p_raw": float(p), "cohens_d": float(diff / sp), "p_tost": float(pt)}


def main():
    arms = sorted({p.name.split("_seed")[0] for p in (RES / "final").glob("*_seed*.json")}, key=["dense", "wht", "lowrank", "wht_lr", "monarch"].index)
    acc = {a: load(a) for a in arms}
    out = {"margin_pp": MARGIN, "arms": {}, "comparisons": {}, "exploratory": {}, "tuning": {}}
    lines = ["| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials), diverged |", "|---|---|---|---|---|---|---|"]
    for a, x in acc.items():
        n = len(x); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        t = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{a}_trial*.json")]
        out["tuning"][a] = {"trials": len(t), "best_val": max(v["acc"] for v in t), "median_val": float(np.median([v["acc"] for v in t])), "diverged": int(sum(v["diverged"] for v in t))}
        out["arms"][a] = {"n": n, "mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [float(x.mean() - h), float(x.mean() + h)], "train_seconds_mean": float(load(a, "train_seconds").mean()), "diverged": int(load(a, "diverged").sum())}
        tu = out["tuning"][a]
        lines.append(f"| {a} | {n} | {x.mean():.2f} ± {x.std(ddof=1):.2f} | [{x.mean() - h:.2f}, {x.mean() + h:.2f}] | {out['arms'][a]['train_seconds_mean']:.0f} | {out['arms'][a]['diverged']} | {tu['best_val']:.2f} / {tu['median_val']:.2f}, {tu['diverged']} |")
    comps = [f"{t}_vs_{b}" for t, b in PAIRS]
    res = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in PAIRS}
    adj = holm(np.array([res[c]["p_raw"] for c in comps]))
    lines += ["", f"Confirmatory: treatment minus baseline (accuracy points; Welch; Holm over {len(comps)}; TOST margin ±{MARGIN} pp)", "",
              "| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |", "|---|---|---|---|---|---|---|---|"]
    for c, p in zip(comps, adj):
        r = res[c]; r["p_holm"] = float(p)
        r["verdict"] = "difference" if (p < ALPHA and abs(r["diff_pp"]) >= MARGIN) else ("equivalent" if r["p_tost"] < ALPHA else "inconclusive")
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | {p:.4f} | {r['p_tost']:.4f} | {r['verdict']} |")
    out["comparisons"] = res
    expl = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in EXPLORATORY}
    out["exploratory"] = expl
    lines += ["", "Exploratory comparisons (uncorrected)", "", "| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) |", "|---|---|---|---|---|---|"]
    for c, r in expl.items():
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | {r['p_tost']:.4f} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot([acc[a] for a in acc], tick_labels=list(acc))
    ax.set_ylabel("CIFAR-10 test accuracy (%)")
    fig.tight_layout(); fig.savefig(RES / "accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
