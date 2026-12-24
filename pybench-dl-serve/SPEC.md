# pybench-dl-serve: specification

A fitness oracle for Python interpreters whose job is to host deep-learning
frameworks and LLM inference servers. It answers three questions about a
candidate interpreter, in this order:

1. **Is it still Python?** Hard Gate 0, pass/fail, never traded against speed.
2. **Where is it on the Pareto front?** Six axes that pull against each other.
3. **Did it regress anywhere?** Per-axis and per-metric floors.

No interpreter is designed or built here. This is only the measuring instrument.

## 1. How a measurement works

```
 host python (run_bench.py)          never the interpreter under test
   │ seed → config, challenges, perturbed workload sources, golden digests
   ▼
 pbdrv (C, pinned to its own core)   owns the clock, PMU counters, RSS sampling
   │  fd 3: config, then challenge k
   ▼
 interpreter under test (pinned)     worker.py → workload.step(challenge) → 32-byte digest
   │  fd 4: digest k
   ▼
 pbdrv stamps digest k and only then releases challenge k+1
```

One iteration is one challenge/response round trip. The time is
`t(digest received) − t(challenge sent)` on the driver's `CLOCK_MONOTONIC`.
For server workloads the challenge loop is replaced by `loadgen`, an epoll client
in C on other cores, which computes every expected token stream and checksum itself.

This maps directly onto the domain: the scheduler's challenge *is* the batch of
sampled token ids coming back from the GPU, so step N+1 truly depends on data
that does not exist until step N has been answered.

## 2. The axes

Ratios are always against CPython 3.15 GIL = 1.0, oriented so that > 1 is better.
An axis score is the geometric mean over its benchmarks of the geometric mean of
that benchmark's scored metrics.

| Axis | Benchmark | What runs | Scored metrics |
|---|---|---|---|
| `dl_ffi` | `ffi_dispatch` | 2,880 native ops per iteration: tensor handles, scalar boxing, kwargs, shape tuples, in-flight pinning ring | mean |
| | `ffi_buffer` | DLPack-style capsule hand-off, strided views, PEP 3118 `memoryview`, casts | mean |
| | `ffi_dispatch_stable` | `ffi_dispatch` built for `abi3` (GIL) or `abi3t` (free-threaded) | reported |
| `dl_control` | `sched_step` | continuous-batching `step()`: up to 1,024 running requests, chunked prefill, priority/FCFS, preemption | p50, p99 |
| | `kv_radix` | radix-tree prefix match, split, block allocation, LRU eviction | p50, p99 |
| | `autograd_dag` | build a DAG of closures, weakrefs and descriptors, then the topological reverse pass | p50, p99 |
| `net_serve` | `sse_stream` | stdlib asyncio HTTP server, 256 clients, one JSON SSE event per token, TCP | tokens/s, inter-token p99 |
| | `http_rpc` | HTTP parsing, JSON + schema validation, binary frames, 1/16 invalid requests, Unix socket | requests/s, p99 |
| | `ipc_fanout` | API process → engine → 2 workers over sockets, pipes and shared-memory rings | p50, p99 |
| | `sse_stream_2k` | `sse_stream` with 2,048 clients (full mode) | reported |
| `parallel_scale` | `par_preproc_t{1..N}` | BPE + grammar masks + collation, all tables thread-private | T₁ and T_N time |
| | `par_contended_t{1..N}` | the same work on shared tables, prefix cache, metrics registry and object pool | T_N time |
| `mem_gc` | `mem_churn` | 200k live objects plus continuous cyclic garbage and old→young writes | peak RSS, steady RSS, bytes/live object, p99.9, slowest-1% mean |
| | `mem_constrained` | the same in a 144 MB cgroup without swap | slowdown vs `mem_churn`, clamped at 1 (OOM = did not finish) |
| `cold_warmup` | `cold_import` | process start + import of 250 generated modules without `.pyc` | time to first verified answer |
| | `warmup_curve` | templating, detokenising and FSM-guided decoding from a cold start | first 5 iterations, first 100 iterations |
| | `warm_import` | `cold_import` with `.pyc` files | reported |

Every lockstep benchmark also records p50/p95/p99/p99.9/max, slowest-1% mean,
RSS, CPU time and hardware counters, whether or not they are scored.
Scaling efficiency `T₁/(N·T_N)` is reported next to the absolute times but never
scored, because a slow single thread would improve it.
`eco_*` benchmarks (NumPy, PyTorch CPU and CUDA, msgspec, aiohttp, uvicorn,
pyzmq) are reported and not scored, because most runtimes cannot load them all.

### Why the axes compete

| Optimisation | Helps | Costs |
|---|---|---|
| Tracing/method JIT with several tiers | `dl_control` p50, T₁ | `cold_warmup`, p99 (compile and deopt pauses), code-cache RSS |
| Moving, compact-header GC | bytes/object, allocation rate | `dl_ffi`: C needs stable addresses, so handles, pinning or copies |
| Removing the GIL | `par_*_tN` | atomic refcounts slow T₁ and `dl_ffi`; stop-the-world cycles raise p99.9 |
| Immortal/deferred refcounts | `par_contended` | memory is retained: `mem_gc` RSS and the 144 MB run |
| Turning the cycle GC off or down | p99.9, `dl_control` | `mem_constrained` ends in OOM |
| Generational nurseries, arenas | churn, `net_serve` | peak RSS, constrained slowdown |
| Lazy imports, snapshots | `cold_import` | first-use latency (`warmup_curve`), semantics gate |
| Inline caches on the C boundary | `dl_ffi` | bytes/object, warm-up |

### Mapping to real systems

| Real component | Benchmark |
|---|---|
| PyTorch/NumPy eager dispatch (`THPVariable`, `args_kwargs` parsing, CUDA stream pinning) | `ffi_dispatch` |
| `__dlpack__`, `np.frombuffer`, pinned host staging buffers | `ffi_buffer` |
| vLLM/SGLang `Scheduler.schedule()` between two GPU steps | `sched_step` |
| SGLang RadixAttention, vLLM prefix caching | `kv_radix` |
| Define-by-run autograd and graph capture | `autograd_dag` |
| OpenAI-compatible API server streaming | `sse_stream`, `http_rpc` |
| API server ↔ engine core ↔ worker processes | `ipc_fanout` |
| Free-threaded data loaders and tokeniser pools | `par_*` |
| Long-lived KV metadata plus per-token garbage | `mem_*` |
| Autoscaled or serverless workers | `cold_import`, `warmup_curve` |

## 3. Hard Gate 0

`gate.passed` is true only if all of these hold:

- **Exact results.** Every digest of every iteration of every process equals the
  golden digest, or the load generator verified every response. A crash, a
  time-out or a wrong answer fails the gate. An OOM kill in the memory-limited run
  is a performance failure (DNF), not a compatibility failure.
- **Language semantics.** 94 blocking tests in `compat/semantics`: frames and tracebacks,
  descriptors/metaclasses/MRO, inline-cache invalidation after warm-up, re-entrant
  `__eq__`/`__hash__`, int boundaries at 2³⁰…2¹²⁸ inside hot loops, float repr,
  buffers, weakrefs, generators, contextvars, cancellation, signals and threads.
  Seven more tagged `impl_detail` (refcounts, immediate finalisation, …) are
  reported but do not block, since the language reference leaves them open.
- **C-API and ABI.** The extension must build from source and pass
  `compat/abi_tests.py` for the full API and for the stable ABI. It must also load a
  *binary* built once against CPython's headers: `abi3` for GIL builds, `abi3t` for
  free-threaded builds.
- **Libraries** (full mode). NumPy, pydantic, msgspec, aiohttp, httpx, uvicorn,
  pyzmq, msgpack, uvloop, psutil, cryptography and PyTorch import and pass a smoke
  test. Failures carry the exact install, import or run-time error.

A runtime that fails the gate is still measured, so that its speed can be studied,
but it can never enter the gate-passing Pareto front.

## 4. Anti-gaming invariants

| Attack | Defence |
|---|---|
| Lie about time | The interpreter's clock is never read. All timing is in `pbdrv`/`loadgen`. |
| Precompute, batch or reorder work | Challenge k+1 is withheld until digest k has arrived. |
| Hide GC or compilation between iterations | There is no think time: a pause after digest k delays digest k+1. |
| Skip or constant-fold work | Digests cover state that accumulates over the whole run; native ops fold every argument into a fingerprint in C. |
| Hard-code answers | Inputs derive from `--seed`; `--seed random` gives an unseen stream. Golden digests come from a separate trusted process. |
| Recognise the benchmark | Function and local names, line numbers, constants and paths are rewritten per seed (`harness/perturb.py`). |
| Coalesce stream tokens | `clumped_frac` counts events that arrive together; the token text is verified byte for byte. |
| Win one axis by wrecking another | Axis floors, metric floors, DNF, and no single scalar without them. |
| Look memory-efficient by being slow without a limit | `mem_churn` mean time is a guard metric: unscored, but subject to the metric floor. |
| Look scalable by being slow on one thread | T₁ and T_N are scored as absolute times, on an identical CPU set. |
| Edit the harness | Results carry a SHA-256 over all measuring code. `compare.py` refuses to mix versions and flags mid-run edits. |

`python -m harness.selftest` performs these attacks for real (constant digests,
replayed digests, early answers, skipped native calls, dropped tokens, skipped
validation, a 100× slow clock) and fails if any of them succeeds.

**Not defended:** code running as the same user can still tamper with files, the
driver or cached golden digests. An autonomous loop should run candidates as a
different user or in a container, keep this directory read-only, and compare
`integrity_sha256` with a value stored outside the candidate's reach.

## 5. Statistics and hygiene

- Independent processes are the unit of replication: 10 per scored benchmark in full mode
  (5 for reported ones and `mem_constrained`), 1–3 in quick mode. Hash seed and ASLR vary per process, and full mode
  alternates between two input streams.
- Reported value: the median over processes, with a bootstrap 95% CI and CV.
  `CV > 5%` is flagged, not hidden.
- Full mode is stratified: the two input streams do slightly different work, so
  `analysis/` takes the median per stream, combines them geometrically, and computes CV and
  bootstrap CIs within streams. Raw per-process values stay in the result files; the CV
  printed live by `run_bench.py` pools both streams.
- The interpreter owns whole physical cores, including SMT siblings, so JIT and GC
  threads have room; their CPU time is recorded. Driver and load generator use a
  different core. Thread-scaling runs use one logical CPU per core and the same set
  for every thread count.
- **Interference gate:** CPU time used by unrelated processes on the pinned cores is
  measured for each process. Above 5% the process is rerun (up to 3 times in full mode), and the
  least-disturbed attempt is kept and marked if still above. The decision never looks at the
  benchmark result.
- **Noise floor.** Confidence intervals within a run miss drift between runs. A second full
  run of the baseline (`results/repeat/`) gives the largest axis-score change between two
  runs of the same binary. Smaller differences count neither as wins nor towards
  Pareto dominance. Without a matching repeat, `compare.py` assumes 8%, and 15% in
  quick mode.
- The first 30% of iterations are excluded from steady-state statistics, except in
  `cold_warmup`, which exists to measure them.
- Hardware counters are user-space only at `perf_event_paranoid=2`, read directly
  with `perf_event_open`, so the `perf` binary is not required.
- "Cold" means a new process without `.pyc` files. The page cache stays warm, because
  dropping it needs root.

## 6. Reading the results

`analysis/compare.py` prints per-axis ratios, both Pareto fronts (all runtimes, and
only those that pass the gate and finish everything), floor violations and
repeatability. The composite geometric mean is shown for orientation only. A candidate
is an improvement when it **passes the gate, breaks no floor, is not dominated, and beats
the baseline beyond the noise floor on at least one axis**.

`analysis/orthogonality.py` computes the Spearman matrix over runtimes. Pairs above
|r| = 0.85 must be justified, redesigned or demoted to "reported". Each such pair is checked against
one-switch experiments (JIT on/off, lazy imports, GC off, mimalloc, GIL on/off) to see
whether any single change moves one benchmark and not the other. The outcome is in
`results/ORTHOGONALITY_REPORT.md`.
