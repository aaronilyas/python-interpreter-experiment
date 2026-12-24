#!/usr/bin/env python3
"""Compare runs: ratios vs CPython GIL, per-axis scores, Pareto check, floors, CV.

    python analysis/compare.py results/full/*.json --json results/baselines.json --csv results/BENCHMARKS.csv
"""
import argparse
import csv
import json
from pathlib import Path

from common import AXES, BASE, axis_ci, axis_scores, detectable, dominates, fmt, geomean, load, noise_floor, ratio, scored


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", default=BASE)
    ap.add_argument("--axis-floor", type=float, default=0.80, help="flag an axis score below this ratio")
    ap.add_argument("--metric-floor", type=float, default=0.50, help="flag any single scored metric below this ratio")
    ap.add_argument("--max-cv", type=float, default=0.05)
    ap.add_argument("--repeat", default=str(Path(__file__).resolve().parent.parent / "results/repeat/cp315.json"), help="second run of the baseline; sets the noise floor")
    ap.add_argument("--json")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rs = load(a.runs)
    if a.baseline not in rs:
        raise SystemExit(f"baseline {a.baseline} missing from the given runs")
    base = rs[a.baseline]
    names = [a.baseline] + [n for n in rs if n != a.baseline]
    ax = {n: axis_scores(rs[n], base) for n in names}
    ci = {n: axis_ci(rs[n], base) for n in names}
    floor, aa = noise_floor(a.repeat, base)
    ok = [n for n in names if rs[n]["gate"] and rs[n]["gate"]["passed"] and None not in ax[n].values()]     # eligible: gate PASS and no DNF
    out = {"baseline": a.baseline, "mode": base["mode"], "seed": base["seed"], "integrity_sha256": base["integrity_sha256"], "env": base["env"],
           "noise_floor": floor, "aa_repeat_axis_scores": aa, "floors": {"axis": a.axis_floor, "metric": a.metric_floor}, "runtimes": {}}
    for n in names:
        r = rs[n]
        sc = scored(base)
        ratios = {f"{b}.{m}": ratio(r, base, b, m) for _, b, m in sc}
        guards = {f"{b}.{m}": ratio(r, base, b, m) for b, x in base["benchmarks"].items() for m in x.get("guard", ())}
        gate = r["gate"]
        dnf = [k for k, v in ax[n].items() if v is None]
        out["runtimes"][n] = {
            "label": r["runtime"]["label"], "family": r["runtime"]["family"], "version": r["runtime"]["build"]["version"],
            "gate_passed": gate and gate["passed"], "gate_blocking": gate and gate["blocking"],
            "axis_scores": ax[n], "axis_ci95": ci[n], "detectable_axes": [] if n == a.baseline else [k for k in ax[n] if detectable(ax[n][k], ci[n][k], floor)], "did_not_finish": dnf,
            "composite_geomean": None if dnf else geomean(list(ax[n].values())), "worst_axis": min(ax[n], key=lambda k: ax[n][k] or 0),
            "dominated_by": [o for o in names if o != n and dominates(ax[o], ax[n], floor)],
            "dominated_by_compatible": [o for o in ok if o != n and dominates(ax[o], ax[n], floor)] if n in ok else None,
            "axis_floor_violations": [k for k, v in ax[n].items() if v is None or v < a.axis_floor],
            "metric_floor_violations": [k for k, v in {**ratios, **guards}.items() if v is None or v < a.metric_floor],
            "ratios": ratios, "elapsed_s": r["elapsed_s"], "benchmarks": r["benchmarks"]}

    print(f"\nmode={base['mode']} seed={base['seed']} baseline={a.baseline}; ratios > 1 are better\n")
    head = ["runtime", "gate", *(k[:14] for k in ax[a.baseline]), "composite", "front(perf)", "front(gate-passing)"]
    rows = []
    for n in names:
        q = out["runtimes"][n]
        rows.append([n, {True: "PASS", False: "FAIL", None: "-"}[q["gate_passed"]], *(fmt(v) for v in ax[n].values()), fmt(q["composite_geomean"]),
                     "yes" if not q["dominated_by"] else "no: " + ",".join(q["dominated_by"][:2]),
                     "ineligible" if n not in ok else "yes" if not q["dominated_by_compatible"] else "no: " + ",".join(q["dominated_by_compatible"][:2])])
    w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  ".join(str(c).ljust(k) for c, k in zip(r, w)))
    print(f"\nnoise floor {floor:.1%} " + ("(largest axis drift between two runs of the baseline: " + ", ".join(f"{k}={v:.3f}" for k, v in aa.items()) + ")" if aa else "(default; no matching repeat run)"))
    print("95% CI of the axis scores; * = beyond the noise floor and CI excludes 1.00")
    for n in names[1:]:
        print(f"  {n:15s}" + "  ".join(f"{k[:11]}=" + ("DNF" if v is None else f"[{v[0]:.2f},{v[1]:.2f}]" + ("*" if k in out["runtimes"][n]["detectable_axes"] else "")) for k, v in ci[n].items()))
    print("\nscaling        " + "".join(f"{h:>13s}" for h in ("T1 docs/s", "TN docs/s", "efficiency")) + "   (preproc | contended)")
    for n in names:
        cells = []
        for kind in ("preproc", "contended"):
            ks = sorted((k for k in rs[n]["benchmarks"] if k.startswith(f"par_{kind}_t")), key=lambda k: int(k.rsplit("t", 1)[1]))
            if ks and all(rs[n]["benchmarks"][k]["status"] == "OK" for k in ks):
                m1, mn = rs[n]["benchmarks"][ks[0]]["metrics"], rs[n]["benchmarks"][ks[-1]]["metrics"]
                cells.append(f"{m1['docs_per_s']['median']:13.0f}{mn['docs_per_s']['median']:13.0f}{mn['efficiency']['median']:13.2f}")
        print(f"{n:15s}" + "  |".join(cells))
    print(f"\nfloors: axis < {a.axis_floor}, metric < {a.metric_floor}")
    for n in names[1:]:
        q = out["runtimes"][n]
        if q["axis_floor_violations"]:
            print(f"  {n}: " + ", ".join(f"{k}={fmt(ax[n][k])}" for k in q["axis_floor_violations"]))
    print(f"\nrepeatability: scored metrics with CV > {a.max_cv:.0%}")
    total = noisy = 0
    for n in names:
        bad = []
        for _, b, m in scored(base):
            x = rs[n]["benchmarks"].get(b, {}).get("metrics", {}).get(m)
            if x and x["cv"] is not None:
                total += 1
                if x["cv"] > a.max_cv:
                    noisy += 1
                    bad.append(f"{b}.{m} {x['cv']:.0%}")
        out["runtimes"][n]["noisy_metrics"] = bad
        env = sum(x.get("noisy_env_procs", 0) for x in rs[n]["benchmarks"].values())
        if bad or env:
            print(f"  {n}: {', '.join(bad) or '-'}" + (f"   ({env} processes above the interference limit)" if env else ""))
    print(f"  -> {total - noisy}/{total} within limit")
    out["repeatability"] = {"max_cv": a.max_cv, "metrics": total, "noisy": noisy}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["runtime", "axis", "benchmark", "metric", "scored", "status", "median", "ci95_low", "ci95_high", "cv", "procs", "ratio_vs_" + a.baseline, "reason"])
            for n in names:
                for b, x in rs[n]["benchmarks"].items():
                    if x["status"] != "OK":
                        c.writerow([n, x["axis"], b, "", "", x["status"], "", "", "", "", "", "", x["reason"]])
                        continue
                    for m, v in x["metrics"].items():
                        q = ratio(rs[n], base, b, m)
                        c.writerow([n, x["axis"], b, m, int(m in x["scored"]), "OK", f"{v['median']:.6g}", f"{v['ci95'][0]:.6g}", f"{v['ci95'][1]:.6g}",
                                    "" if v["cv"] is None else v["cv"], x["procs"], "" if q is None else f"{q:.4f}", ""])


if __name__ == "__main__":
    main()
