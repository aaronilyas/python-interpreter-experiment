#!/usr/bin/env python3
"""Write results/ORTHOGONALITY_REPORT.md.  Every number in it is read from the
result files at generation time; only the wording is fixed.

    python analysis/report.py

The wording was written for the results generated on this machine.  After new
runs, reread the prose: the numbers update, the sentences around them do not.
"""
import json
import re
from pathlib import Path

from common import axis_scores, load, ratio
from harness.stats import spearman

R = Path(__file__).resolve().parent.parent / "results"
J = lambda p: json.loads((R / p).read_text())  # noqa: E731
B, O, L = J("baselines.json"), J("orthogonality.json"), J("memory_ladder.json")
ORDER = [n for n in "cp315 cp314 cp315-jit cp315-lazy cp315-mimalloc cp315-nogc cp315t cp315t-gil pypy pypy-nojit graalpy".split() if n in B["runtimes"]]
MAIN = ["cp315", "cp314", "cp315t", "pypy", "graalpy"]
rs = load([R / f"full/{n}.json" for n in ORDER])
qs = load([R / f"quick/{n}.json" for n in ORDER])
base = rs["cp315"]
rt = B["runtimes"]
AX = list(rt["cp315"]["axis_scores"])


def m(n, b, k, spec=".0f"):
    x = rs[n]["benchmarks"].get(b, {})
    return format(x["metrics"][k]["median"], spec) if x.get("status") == "OK" else x.get("status", "not run")


def x(n, b, k, spec=".2f"):
    v = ratio(rs[n], base, b, k)
    return "DNF" if v is None else format(v, spec) + "×"


def cnt(n, b, k):
    v = sorted(p[k] for p in rs[n]["benchmarks"][b]["processes"] if p.get(k) is not None)
    return v[len(v) // 2]


def ax(n, a, spec=".2f"):
    v = rt[n]["axis_scores"][a]
    return "DNF" if v is None else format(v, spec)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def absrow(label, b, k, spec=".0f", names=MAIN):
    return [label] + [m(n, b, k, spec) for n in names]


def rho(b1, m1, b2, m2):
    return spearman([ratio(rs[n], base, b1, m1) for n in ORDER], [ratio(rs[n], base, b2, m2) for n in ORDER])


def floors():
    rows = []
    for n in ORDER[1:]:
        q = rt[n]
        mv = [f"`{k}` " + ("DNF" if q["ratios"].get(k, 0) is None else f"{q['ratios'][k]:.2f}" if k in q["ratios"] else "(guard)") for k in q["metric_floor_violations"]]
        if q["axis_floor_violations"] or mv:
            rows.append([f"`{n}`", ", ".join(f"`{a}` {ax(n, a)}" for a in q["axis_floor_violations"]) or "–", ", ".join(mv) or "–"])
    return table(["Runtime", f"Axis score below {B['floors']['axis']:.2f}", f"Single metric below {B['floors']['metric']:.2f}"], rows)


floor, aa = B["noise_floor"], B["aa_repeat_axis_scores"]
star = lambda n, a: ax(n, a) + ("" if n == "cp315" or a not in rt[n]["detectable_axes"] or ax(n, a) == "DNF" else " \\*")  # noqa: E731
scores = table(["Runtime", "Gate 0", *(f"`{a}`" for a in AX), "Composite", "Front: all", "Front: gate-passing"],
               [[f"`{n}`", "PASS" if rt[n]["gate_passed"] else "**FAIL**", *(star(n, a) for a in AX),
                 "DNF" if rt[n]["composite_geomean"] is None else f"{rt[n]['composite_geomean']:.2f}",
                 "yes" if not rt[n]["dominated_by"] else "no",
                 "–" if rt[n]["dominated_by_compatible"] is None else "yes" if not rt[n]["dominated_by_compatible"] else "no (" + ", ".join(f"`{d}`" for d in rt[n]["dominated_by_compatible"]) + ")"] for n in ORDER])
runtimes = table(["Name", "Runtime", "Build"], [[f"`{n}`", rs[n]["runtime"]["label"], "`" + rs[n]["runtime"]["build"]["version"].replace("\n", " ") + "`"] for n in ORDER])
absolute = table(["Metric", *(f"`{n}`" for n in MAIN)], [
    absrow("FFI dispatch, ns per native call", "ffi_dispatch", "ns_per_call"),
    absrow("Scheduler step p50, µs", "sched_step", "p50_us"),
    absrow("Scheduler step p99, µs", "sched_step", "p99_us"),
    absrow("Autograd pass p50, µs", "autograd_dag", "p50_us"),
    absrow("SSE streaming, tokens/s", "sse_stream", "rate_steady"),
    absrow("SSE inter-token p99, µs", "sse_stream", "itl_p99_us"),
    absrow("HTTP RPC, requests/s", "http_rpc", "rate_steady"),
    absrow("IPC fan-out p50, µs", "ipc_fanout", "p50_us"),
    absrow("Heap churn, peak RSS MB", "mem_churn", "rss_peak_mb"),
    absrow("Heap churn, bytes per live object", "mem_churn", "bytes_per_live"),
    absrow("Heap churn, slowest-1% step mean, µs", "mem_churn", "tail1pct_us"),
    absrow("Heap churn, p99.9 step, µs", "mem_churn", "p999_us"),
    absrow("Slowdown at 144 MB", "mem_constrained", "slowdown", ".2f"),
    absrow("Cold import to first answer, ms", "cold_import", "boot_ms"),
    absrow("First five iterations, µs each", "warmup_curve", "first5_us"),
])
scale = table(["Runtime", "Private tables: T₁ docs/s", "T₄ docs/s", "Efficiency", "Shared tables: T₁ docs/s", "T₄ docs/s", "Efficiency"],
              [[f"`{n}`"] + [m(n, f"par_{k}_t{t}", q, s) for k in ("preproc", "contended") for t, q, s in ((1, "docs_per_s", ".0f"), (4, "docs_per_s", ".0f"), (4, "efficiency", ".2f"))] for n in ORDER])
eco = table(["Real library workload", *(f"`{n}`" for n in MAIN)], [
    absrow("NumPy, µs", "eco_numpy", "mean_us"), absrow("PyTorch CPU, µs", "eco_torch_cpu", "mean_us"), absrow("PyTorch CUDA, µs", "eco_torch_cuda", "mean_us"),
    absrow("aiohttp SSE, tokens/s", "eco_aiohttp_sse", "rate_steady"), absrow("uvicorn SSE, tokens/s", "eco_uvicorn_sse", "rate_steady"),
    absrow("msgspec RPC, requests/s", "eco_msgspec_rpc", "rate_steady"), absrow("pyzmq IPC p50, µs", "eco_zmq_ipc", "p50_us")])


def ladder():
    lims = [k for k in next(iter(L["limits_mb_0_is_unlimited"].values()))]
    rows = []
    for n, v in L["limits_mb_0_is_unlimited"].items():
        b0 = v["0"]["mean_us"]
        rows.append([f"`{n}`"] + [("OOM" if v[k]["failed"] == "oom" else v[k]["failed"]) if "failed" in v[k] else f"{v[k]['mean_us'] / b0:.2f}×" for k in lims])
    return table(["Runtime", *("none" if k == "0" else k for k in lims)], rows)


def matrix(view, kind):
    q = O["views"][view][kind]
    ks = list(q)
    ab = [chr(65 + i) for i in range(len(ks))]
    return table(["", *ab], [[f"{ab[i]} `{a}`"] + [(f"**{q[a][b]:.2f}**" if abs(q[a][b]) > O["threshold"] and a != b else f"{q[a][b]:.2f}") if j <= i else "" for j, b in enumerate(ks)] for i, a in enumerate(ks)])


def pairs(view):
    rows = []
    v = O["views"][view]
    for kind, hs in (("axis", v["high_axis_pairs"]), ("", v["high_pairs"])):
        for h in sorted(hs, key=lambda h: (h.get("same_axis", False), -abs(h["r"]))):
            s = h["separation"]
            rows.append([f"`{h['a']}` ~ `{h['b']}`" + (" (axes)" if kind else " (same axis)" if h["same_axis"] else ""), f"{h['r']:+.2f}", f"[{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]",
                         s["kind"], f"{s['switch']}: {s['effect_a']:.2f}× vs {s['effect_b']:.2f}×"])
    return table(["Pair", "r", "95% CI", "Told apart?", "Best one-switch experiment (effect on first vs second)"], rows)


def quickrows():
    rows = []
    for n in ORDER:
        q, f = axis_scores(qs[n], qs["cp315"]), rt[n]["axis_scores"]
        d = [(abs(q[a] / f[a] - 1), a) for a in AX if q[a] and f[a]]
        w = max(d) if n != "cp315" else None
        dnf = [a for a in AX if q[a] is None]
        rows.append([f"`{n}`", f"{qs[n]['elapsed_s']:.0f} s", "PASS" if qs[n]["gate"]["passed"] else "FAIL", "PASS" if rt[n]["gate_passed"] else "FAIL",
                     "–" if w is None else f"{w[0]:.0%} (`{w[1]}`)", ", ".join(f"`{a}`" for a in dnf) or "–"])
    return table(["Runtime", "Quick run time", "Gate, quick", "Gate, full", "Largest axis difference from full mode", "DNF in quick mode"], rows)


def gate_rows():
    rows = []
    for n in ORDER:
        g = rs[n]["gate"]
        if g["passed"]:
            continue
        for mod, v in g["semantics"].items():
            for t, f in v["failures"].items():
                if f["tier"] == "language":
                    rows.append([f"`{n}`", f"semantics: `{t}`", f["reason"]])
        for k, v in g["abi"].items():
            if f"abi:{k}" in g["blocking"]:
                rows.append([f"`{n}`", f"C-API: {k}", v.get("reason") or "; ".join(f"`{t}`: {f['reason']}" for t, f in v["failures"].items())])
        for k, v in g["libraries"].items():
            if v["status"] != "PASS":
                rows.append([f"`{n}`", f"library: {k}", v["reason"]])
    # error texts contain the absolute path of the checkout they were recorded in
    clean = lambda s: re.sub(r"(?:~|/)[^\s:()`']*?/(?=\.(?:envs|build|cache)/)", "<root>/", s).replace("|", "\\|").replace("\n", " ")[:330]  # noqa: E731
    return table(["Runtime", "Failed check", "Exact reason"], [[a, b, clean(c)] for a, b, c in rows if a != "`pypy-nojit`"])


va, ve = O["views"]["all"], O["views"]["engines"]
nb, na = len(va["benchmarks"]), len(va["axes"])
rep = B["repeatability"]
noisy99 = sum("p99" in s.split()[0] for n in ORDER for s in rt[n]["noisy_metrics"])
q_over = [f"`{n}` ({qs[n]['elapsed_s']:.0f} s)" for n in ORDER if qs[n]["elapsed_s"] > 60]
unres = [h for h in va["high_pairs"] if h["separation"]["kind"] == "none"]
sized = [h for h in va["high_pairs"] if h["separation"]["kind"] == "size only"]
jaxis = lambda n: ", ".join(f"`{a}` {ax(n, a)}" for a in rt[n]["detectable_axes"]) or "none"  # noqa: E731
env = B["env"]

doc = f"""# Baselines and orthogonality report

Every number below was measured on this machine and is inserted from the files in
`results/` by `analysis/report.py`. Ratios compare with CPython 3.15 with the GIL
(`cp315` = 1.00), and higher is always better.

## Summary

1. **No public runtime wins on all six axes, and the two alternative engines fail Gate 0.**
   PyPy and GraalPy cannot load every library the gate requires, and both fail C-API tests.
2. **PyPy** is the fastest runtime for pure-Python scheduling ({x('pypy', 'sched_step', 'p50_us')} at p50) and pays for it at the C boundary
   ({x('pypy', 'ffi_dispatch', 'mean_us')} on FFI dispatch) and at start-up ({ax('pypy', 'cold_warmup')} on `cold_warmup`). Its scheduler p99 is no better than CPython's ({x('pypy', 'sched_step', 'p99_us')}).
3. **Free-threaded CPython** is the only runtime that scales: {x('cp315t', 'par_preproc_t4', 'mean_us')} with four threads on private data, but only
   {x('cp315t', 'par_contended_t4', 'mean_us')} on shared data. It costs {m('cp315t', 'mem_churn', 'rss_peak_mb')} MB instead of {m('cp315', 'mem_churn', 'rss_peak_mb')} MB, and its slowest 1% of heap-churn steps average {float(m('cp315t', 'mem_churn', 'tail1pct_us')) / 1000:.0f} ms instead of {float(m('cp315', 'mem_churn', 'tail1pct_us')) / 1000:.0f} ms.
4. **The CPython 3.15 JIT** speeds up the scheduler step by {x('cp315-jit', 'sched_step', 'p50_us')} at p50. Its best axis score, {ax('cp315-jit', 'dl_control', '.3f')} on `dl_control`, only just clears the noise floor of {1 + floor:.3f}.
5. **The axes are distinct, with one weak spot.** Over all {va['n']} configurations, no axis pair exceeds |r| = {O['threshold']} and {len(va['high_pairs'])} of {nb * (nb - 1) // 2} benchmark pairs do.
   {'One of them, ' + ' and '.join(f"`{h['a']}` ~ `{h['b']}`" for h in unres) + ', could not be told apart by any configuration I have.' if len(unres) == 1 else f'{len(unres)} of them could not be told apart by any configuration I have.'}
   With only five distinct engines the evidence is much thinner (section 4).
6. **Differences below about {floor:.0%} on an axis score are not real.** Two full runs of the same binary differ by that much.

## 1. Setup

{env['cpu']['model']}, {env['cpu']['physical_cores']} cores / {env['cpu']['logical_cpus']} threads, {env['memory']['total_mb'] / 1024:.1f} GB RAM, kernel {env['os']['kernel']}, {env['gpu']['nvidia_smi'].split(',')[0]}. Full details are in
`env_manifest.json`. Seed {B['seed']}, full mode, harness hash `{B['integrity_sha256'][:16]}`.

{runtimes}

`cp315` and its `-jit`, `-lazy`, `-mimalloc` and `-nogc` rows are one binary with a different switch. They
serve as controlled experiments: a benchmark that ignores a switch it should react to is broken.

Limits of this machine:

{chr(10).join('- ' + s for s in env['limitations'])}
- The desktop session was in use during the runs. Processes disturbed by more than 5% foreign CPU time were rerun.

## 2. Baseline results

An asterisk marks a score that is beyond the noise floor and whose 95% CI excludes 1.00.

{scores}

The marks on `cp314` and `cp315-jit` are borderline: their scores pass the noise floor by about half a percent or less. So the statements
that `cp315` is dominated by `cp315-jit`, and `cp314` by `cp315`, could change with another run.

"Front: all" ignores the gate. "Front: gate-passing" compares only runtimes that pass Gate 0 and finish everything.
The composite is for orientation only and is not a fitness value.

{absolute}

### Hard floors

Runtimes that are not listed break no floor.

{floors()}

### Thread scaling

Efficiency is T₁ / (4·T₄). It is reported and never scored, because a slow single thread improves it.

{scale}

With a GIL, four threads are slightly *slower* than one, so efficiency sits near 0.25. PyPy loses more from
contention than CPython does.

### Smaller memory limits

Mean step time in a cgroup of the given size (MB), relative to no limit. One process per cell, so treat this as a map and not as a score.

{ladder()}

### Real libraries (reported, not scored)

{eco}

## 3. Where each runtime fails

### Gate 0 failures

`pypy-nojit` has the same failures as `pypy` and is left out.

{gate_rows()}

Only the current release of each library was tried, plus whatever patched version GraalPy's package index offers. An older
NumPy might build on PyPy; that was not tested.
Free-threaded CPython cannot load an `abi3` binary, by design. It loads the `abi3t` one, so it passes.

### Bottlenecks

- **CPython with GIL.** Parallelism: four threads deliver {m('cp315', 'par_preproc_t4', 'docs_per_s')} docs/s against {m('cp315', 'par_preproc_t1', 'docs_per_s')} on one. A full cycle collection over
  200k live objects shows up as a p99.9 step of {float(m('cp315', 'mem_churn', 'p999_us')) / 1000:.0f} ms. Turning the collector off cuts that to {float(m('cp315-nogc', 'mem_churn', 'p999_us')) / 1000:.1f} ms, and then
  memory peaks at {m('cp315-nogc', 'mem_churn', 'rss_peak_mb')} MB and the 144 MB run is killed.
  In `http_rpc` the default allocator takes {cnt('cp315', 'http_rpc', 'page_faults'):,} page faults, mimalloc {cnt('cp315-mimalloc', 'http_rpc', 'page_faults'):,}, and mimalloc serves {x('cp315-mimalloc', 'http_rpc', 'rate_steady')} the requests.
- **CPython free-threaded.** {x('cp315t-gil', 'sched_step', 'p50_us')} on the scheduler p50 even with the GIL switched back on, so the cost comes from the build and not from
  threads. {m('cp315t', 'mem_churn', 'bytes_per_live')} bytes per live object against {m('cp315', 'mem_churn', 'bytes_per_live')}. Long collections are more frequent: the slowest-1% mean is {float(m('cp315t', 'mem_churn', 'tail1pct_us')) / float(m('cp315', 'mem_churn', 'tail1pct_us')):.1f} times CPython's while p99.9 is about the same.
  Shared data limits scaling to {m('cp315t', 'par_contended_t4', 'efficiency', '.2f')} efficiency, against {m('cp315t', 'par_preproc_t4', 'efficiency', '.2f')} on private data.
- **CPython JIT.** {cnt('cp315-jit', 'sched_step', 'instructions') / cnt('cp315', 'sched_step', 'instructions'):.2f}× the instructions on `sched_step`, but `autograd_dag` ({x('cp315-jit', 'autograd_dag', 'p50_us')}) and `sse_stream` ({x('cp315-jit', 'sse_stream', 'rate_steady')}) do not benefit.
- **Lazy imports.** {x('cp315-lazy', 'cold_import', 'boot_ms')} on `cold_import`, paid back at first use ({x('cp315-lazy', 'warmup_curve', 'first5_us')} on the first five iterations), and `import torch` breaks.
- **PyPy.** {m('pypy', 'ffi_dispatch', 'ns_per_call')} ns per native call against {m('cp315', 'ffi_dispatch', 'ns_per_call')}. Compilation makes the first iterations slow ({x('pypy', 'warmup_curve', 'first5_us')}) and keeps tails long: inter-token p99 is {x('pypy', 'sse_stream', 'itl_p99_us')} although
  throughput is {x('pypy', 'sse_stream', 'rate_steady')}. Its collector is the best here: p99.9 is {float(m('pypy', 'mem_churn', 'p999_us')) / 1000:.1f} ms and a live object takes {m('pypy', 'mem_churn', 'bytes_per_live')} bytes, at {float(m('pypy', 'mem_churn', 'rss_peak_mb')) / float(m('cp315', 'mem_churn', 'rss_peak_mb')):.1f}× the peak RSS.
- **GraalPy.** The weakest baseline outside pure computation: {m('graalpy', 'ffi_dispatch', 'ns_per_call')} ns per native call, {float(m('graalpy', 'cold_import', 'boot_ms')) / 1000:.1f} s to the first answer, {m('graalpy', 'mem_churn', 'rss_peak_mb')} MB peak RSS,
  and {m('graalpy', 'mem_constrained', 'slowdown', '.1f')}× slower at 144 MB. Its scheduler p50 beats CPython ({x('graalpy', 'sched_step', 'p50_us')}), its p99 does not ({x('graalpy', 'sched_step', 'p99_us')}).

**The open niche:** no runtime combines CPython's FFI cost and start-up time with PyPy's scheduling speed, and none combines
free-threaded scaling on *shared* data with short collection pauses.

## 4. Orthogonality

Spearman rank correlation over runtimes. A benchmark's value is the geometric mean of its scored ratios, and a DNF ranks last.
Rank correlation can only show that two benchmarks *order these runtimes* alike. It cannot show that they measure the same thing.
So each pair above {O['threshold']} is also checked against the one-switch experiments: does any single change move one benchmark and not the other?

- `one moves`: one benchmark moves beyond the benchmark-level noise floor ({O['benchmark_noise_floor']:.0%}); the other does not, or moves the other way.
- `size only`: both move the same way by clearly different amounts. This is weaker evidence.
- `none`: no switch tells them apart.

### All {va['n']} configurations

{matrix('all', 'axes')}

{matrix('all', 'benchmarks')}

{len(va['high_axis_pairs'])} of {na * (na - 1) // 2} axis pairs and {len(va['high_pairs'])} of {nb * (nb - 1) // 2} benchmark pairs are above {O['threshold']}. The mean |r| across axes is {va['mean_abs_cross_axis_r']:.2f}.

{pairs('all')}

### One configuration per engine (n = {ve['n']})

The configurations above are not independent: most are CPython variants. Using only `{'`, `'.join(O['engines'])}`:

{matrix('engines', 'axes')}

{len(ve['high_axis_pairs'])} of {na * (na - 1) // 2} axis pairs and {len(ve['high_pairs'])} of {nb * (nb - 1) // 2} benchmark pairs are above the threshold. For five *unrelated* rankings, {ve['null_rate']:.1%} of pairs would be,
which is {ve['null_rate'] * na * (na - 1) / 2:.1f} axis pairs and {ve['null_rate'] * nb * (nb - 1) / 2:.1f} benchmark pairs. The benchmark count is about twice that, so some of the overlap is real: runtimes without
CPython's object layout lose on the C boundary, on I/O glue and at start-up all at once.

{pairs('engines')}

### What was done about each overlap

| Item | Decision | Reason |
|---|---|---|
| `warm_import` | **Pruned** from scoring, still reported | Ranks runtimes like `cold_import`: r = {rho('warm_import', 'boot_ms', 'cold_import', 'boot_ms'):.2f} |
| `par_contended_t1` | **Pruned** from scoring, still reported | The same work as `par_preproc_t1` on one thread: r = {rho('par_contended_t1', 'mean_us', 'par_preproc_t1', 'mean_us'):.2f} |
| `par_preproc`, `par_contended` | **Redesigned** | One uses thread-private tables, the other shared ones, so they now separate raw parallelism from contention |
| Thread scaling | **Redesigned** | T₁ and T₄ now use the same CPU set; before, SMT siblings distorted T₁ |
| `mem_constrained` | **Redesigned** | Scored as slowdown against the runtime's own unlimited run; raw time only repeated CPU speed |
| `mem_churn` pauses | **Redesigned** | The slowest-1% mean was added, because p99.9 alone hid how often pauses occur |
| `ipc_fanout` ~ `cold_import`, `sse_stream` ~ `cold_import` | **Kept**, justified | PyPy's JIT speeds up the first of each pair and slows down `cold_import`; lazy imports move only `cold_import` |
| `sse_stream` ~ `ipc_fanout` | **Kept**, weaker case | Same axis, so no axis is counted twice. Told apart by size only |
| `ffi_dispatch` ~ `warmup_curve` | **Kept**, not resolved | See below |
| `dl_control` ~ `mem_gc` (five engines) | **Kept**, justified | The correlation is {va['axes']['dl_control']['mem_gc']:.2f} over all configurations; the free-threaded build and disabling the GC move them differently |
| `dl_ffi` ~ `cold_warmup` (five engines) | **Kept**, justified with caution | {va['axes']['dl_ffi']['cold_warmup']:.2f} over all configurations, the highest axis correlation; the evidence is one PyPy switch |

**The unresolved pair.** `ffi_dispatch` times native calls after warm-up, and `warmup_curve` times pure-Python code before warm-up. The code
paths differ, but the runtimes rank almost the same on both, and no switch I have separates them. The justification is
therefore the mechanism and not data. Rerun the audit once a candidate improves only one of the two; if they still move together, prune one.

## 5. How far to trust the numbers

**Repeatability.** {rep['metrics'] - rep['noisy']} of {rep['metrics']} scored metrics have a CV of at most {rep['max_cv']:.0%}. Of the {rep['noisy']} that do not, {noisy99} are p99 or p99.9 latencies. They are listed per runtime in
`baselines.json` under `noisy_metrics`.

**Noise floor.** A second full run of `cp315`, made after all the others, gave these axis scores against the first run. All should be 1.00:

{table([f"`{a}`" for a in aa], [[f"{v:.3f}" for v in aa.values()]])}

The confidence intervals inside a run miss this drift. The largest change, {floor:.1%}, is therefore used as the smallest difference that counts, both for the asterisks
and for Pareto dominance. It rests on one repeat, so the true floor could be higher. Scores beyond it, by variant: {'; '.join(f'`{n}`: {jaxis(n)}' for n in ('cp314', 'cp315-jit', 'cp315-lazy', 'cp315-mimalloc'))}.

**Quick mode** is for the inner loop only. The target was about 60 s per runtime.

{quickrows()}

{'Over the target: ' + ', '.join(q_over) + '.' if q_over else 'All runtimes meet the target.'} Quick mode skips the library gate and the real-library workloads, so a runtime can pass its
gate there and still fail in full mode. One to three processes per benchmark are also few: in quick mode, only differences well above 15% mean something
for CPython builds, and the JIT engines (PyPy, GraalPy) probably have not fully warmed up. Always confirm with full mode.

**Not covered**

- One machine, four cores, one NUMA node. Scaling beyond four threads is unknown.
- `cold_import` uses a warm page cache, because dropping it needs root.
- Code running as the same user can tamper with the harness. `SPEC.md` section 4 describes the isolation an autonomous loop needs.
- PyPy implements Python 3.12, GraalPy 3.13, CPython 3.14 and 3.15. The workloads use only syntax that all of them support.
"""
(R / "ORTHOGONALITY_REPORT.md").write_text(doc)
print(f"wrote {R / 'ORTHOGONALITY_REPORT.md'}: {len(doc.split())} words")
