# Baselines and orthogonality report

Every number below was measured on this machine and is inserted from the files in
`results/` by `analysis/report.py`. Ratios compare with CPython 3.15 with the GIL
(`cp315` = 1.00), and higher is always better.

## Summary

1. **No public runtime wins on all six axes, and the two alternative engines fail Gate 0.**
   PyPy and GraalPy cannot load every library the gate requires, and both fail C-API tests.
2. **PyPy** is the fastest runtime for pure-Python scheduling (5.25× at p50) and pays for it at the C boundary
   (0.10× on FFI dispatch) and at start-up (0.40 on `cold_warmup`). Its scheduler p99 is no better than CPython's (0.94×).
3. **Free-threaded CPython** is the only runtime that scales: 3.17× with four threads on private data, but only
   1.19× on shared data. It costs 143 MB instead of 107 MB, and its slowest 1% of heap-churn steps average 38 ms instead of 7 ms.
4. **The CPython 3.15 JIT** speeds up the scheduler step by 1.25× at p50. Its best axis score, 1.081 on `dl_control`, only just clears the noise floor of 1.077.
5. **The axes are distinct, with one weak spot.** Over all 11 configurations, no axis pair exceeds |r| = 0.85 and 4 of 105 benchmark pairs do.
   One of them, `ffi_dispatch` ~ `warmup_curve`, could not be told apart by any configuration I have.
   With only five distinct engines the evidence is much thinner (section 4).
6. **Differences below about 8% on an axis score are not real.** Two full runs of the same binary differ by that much.

## 1. Setup

Intel(R) Core(TM) i7-7700K CPU @ 4.20GHz, 4 cores / 8 threads, 15.6 GB RAM, kernel 7.3.10-5-omarchy, NVIDIA GeForce GTX 1080. Full details are in
`env_manifest.json`. Seed 20260101, full mode, harness hash `e179686a5bf28ae8`.

| Name | Runtime | Build |
|---|---|---|
| `cp315` | CPython 3.15.3 (GIL) | `3.15.3 (main, Dec 15 2026, 20:44:05) [Clang 23.1.3 ]` |
| `cp314` | CPython 3.14.11 (GIL) | `3.14.11 (main, Dec 15 2026, 20:42:21) [Clang 23.1.3 ]` |
| `cp315-jit` | CPython 3.15.3 + experimental JIT | `3.15.3 (main, Dec 15 2026, 20:44:05) [Clang 23.1.3 ]` |
| `cp315-lazy` | CPython 3.15.3 -X lazy_imports=all | `3.15.3 (main, Dec 15 2026, 20:44:05) [Clang 23.1.3 ]` |
| `cp315-mimalloc` | CPython 3.15.3, PYTHONMALLOC=mimalloc | `3.15.3 (main, Dec 15 2026, 20:44:05) [Clang 23.1.3 ]` |
| `cp315-nogc` | CPython 3.15.3, cycle GC disabled | `3.15.3 (main, Dec 15 2026, 20:44:05) [Clang 23.1.3 ]` |
| `cp315t` | CPython 3.15.3t (free-threaded) | `3.15.3 free-threading build (main, Dec 15 2026, 20:43:09) [Clang 23.1.3 ]` |
| `cp315t-gil` | CPython 3.15.3t, -X gil=1 | `3.15.3 free-threading build (main, Dec 15 2026, 20:43:09) [Clang 23.1.3 ]` |
| `pypy` | PyPy 8.1.1 (3.12) | `3.12.15 (332f95ac5277, Dec 03 2026, 09:59:46) [PyPy 8.1.1 with GCC 14.2.1 20250110 (Red Hat 14.2.1-11)]` |
| `pypy-nojit` | PyPy 8.1.1 --jit off | `3.12.15 (332f95ac5277, Dec 03 2026, 09:59:46) [PyPy 8.1.1 with GCC 14.2.1 20250110 (Red Hat 14.2.1-11)]` |
| `graalpy` | GraalPy 25.6.5 (3.13, Oracle GraalVM) | `3.13.14 (Thu Nov 19 17:52:44 UTC 2026) [Graal, Oracle GraalVM, Java 25.0.5.1 (amd64)]` |

`cp315` and its `-jit`, `-lazy`, `-mimalloc` and `-nogc` rows are one binary with a different switch. They
serve as controlled experiments: a benchmark that ignores a switch it should react to is broken.

Limits of this machine:

- `perf` binary not installed: counters are read with perf_event_open(2) directly in native/pbdrv.c
- perf_event_paranoid=2: user-space-only hardware counters (kernel time is still in sys CPU time)
- RLIMIT_RTPRIO=0: chrt/SCHED_FIFO unavailable, runs use SCHED_OTHER with CPU pinning and an interference gate
- cpufreq governor is 'powersave' and cannot be changed without root: effective GHz is recorded per run from cycles/ref_cycles
- cgroup cpuset controller not delegated: other processes cannot be excluded from benchmark cores, only detected
- The desktop session was in use during the runs. Processes disturbed by more than 5% foreign CPU time were rerun.

## 2. Baseline results

An asterisk marks a score that is beyond the noise floor and whose 95% CI excludes 1.00.

| Runtime | Gate 0 | `dl_ffi` | `dl_control` | `net_serve` | `parallel_scale` | `mem_gc` | `cold_warmup` | Composite | Front: all | Front: gate-passing |
|---|---|---|---|---|---|---|---|---|---|---|
| `cp315` | PASS | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | no | no (`cp315-jit`) |
| `cp314` | PASS | 1.03 | 0.93 \* | 0.93 \* | 0.99 | 0.99 | 0.92 \* | 0.96 | no | no (`cp315`, `cp315-jit`, `cp315-mimalloc`) |
| `cp315-jit` | PASS | 1.06 | 1.08 \* | 0.97 | 1.05 | 0.99 | 0.98 | 1.02 | yes | yes |
| `cp315-lazy` | **FAIL** | 0.98 | 0.98 | 0.99 | 1.00 | 1.00 | 1.19 \* | 1.02 | yes | – |
| `cp315-mimalloc` | PASS | 1.00 | 0.95 | 1.07 | 0.99 | 0.97 | 1.00 | 1.00 | yes | yes |
| `cp315-nogc` | PASS | 1.00 | 1.02 | 0.99 | 1.00 | DNF | 1.00 | DNF | no | – |
| `cp315t` | PASS | 0.93 \* | 0.89 \* | 1.01 | 1.50 \* | 0.79 \* | 0.92 \* | 0.98 | yes | yes |
| `cp315t-gil` | PASS | 0.91 \* | 0.91 \* | 1.01 | 0.87 \* | 0.79 \* | 0.84 \* | 0.89 | no | no (`cp315`, `cp315-jit`, `cp315-mimalloc`, `cp315t`) |
| `pypy` | **FAIL** | 0.15 \* | 1.59 \* | 0.86 \* | 1.14 \* | 1.66 \* | 0.40 \* | 0.73 | yes | – |
| `pypy-nojit` | **FAIL** | 0.10 \* | 0.22 \* | 0.38 \* | 0.21 \* | 1.27 \* | 0.37 \* | 0.30 | no | – |
| `graalpy` | **FAIL** | 0.06 \* | 0.82 \* | 0.26 \* | 0.55 \* | 0.25 \* | 0.11 \* | 0.24 | no | – |

The marks on `cp314` and `cp315-jit` are borderline: their scores pass the noise floor by about half a percent or less. So the statements
that `cp315` is dominated by `cp315-jit`, and `cp314` by `cp315`, could change with another run.

"Front: all" ignores the gate. "Front: gate-passing" compares only runtimes that pass Gate 0 and finish everything.
The composite is for orientation only and is not a fitness value.

| Metric | `cp315` | `cp314` | `cp315t` | `pypy` | `graalpy` |
|---|---|---|---|---|---|
| FFI dispatch, ns per native call | 106 | 107 | 124 | 1102 | 2493 |
| Scheduler step p50, µs | 566 | 609 | 626 | 108 | 336 |
| Scheduler step p99, µs | 776 | 779 | 1032 | 824 | 1381 |
| Autograd pass p50, µs | 3485 | 3556 | 3699 | 1005 | 2191 |
| SSE streaming, tokens/s | 60165 | 56009 | 58838 | 67715 | 31472 |
| SSE inter-token p99, µs | 4519 | 5380 | 4829 | 10154 | 13391 |
| HTTP RPC, requests/s | 21790 | 20119 | 25634 | 28631 | 4700 |
| IPC fan-out p50, µs | 783 | 802 | 848 | 778 | 3371 |
| Heap churn, peak RSS MB | 107 | 106 | 143 | 165 | 379 |
| Heap churn, bytes per live object | 430 | 431 | 525 | 302 | 630 |
| Heap churn, slowest-1% step mean, µs | 7087 | 7203 | 38239 | 808 | 20007 |
| Heap churn, p99.9 step, µs | 44228 | 44144 | 39856 | 1484 | 22050 |
| Slowdown at 144 MB | 1.00 | 1.01 | 1.01 | 1.00 | 8.38 |
| Cold import to first answer, ms | 450 | 488 | 497 | 863 | 3311 |
| First five iterations, µs each | 1108 | 1194 | 1199 | 5849 | 23856 |

### Hard floors

Runtimes that are not listed break no floor.

| Runtime | Axis score below 0.80 | Single metric below 0.50 |
|---|---|---|
| `cp315-nogc` | `mem_gc` DNF | `mem_churn.rss_peak_mb` 0.11, `mem_churn.rss_steady_mb` 0.11, `mem_constrained.slowdown` DNF |
| `cp315t` | `mem_gc` 0.79 | `mem_churn.tail1pct_us` 0.19 |
| `cp315t-gil` | `mem_gc` 0.79 | `mem_churn.tail1pct_us` 0.18 |
| `pypy` | `dl_ffi` 0.15, `cold_warmup` 0.40 | `ffi_dispatch.mean_us` 0.10, `ffi_buffer.mean_us` 0.23, `sse_stream.itl_p99_us` 0.45, `warmup_curve.first5_us` 0.19 |
| `pypy-nojit` | `dl_ffi` 0.10, `dl_control` 0.22, `net_serve` 0.38, `parallel_scale` 0.21, `cold_warmup` 0.37 | `ffi_dispatch.mean_us` 0.07, `ffi_buffer.mean_us` 0.14, `sched_step.p50_us` 0.26, `sched_step.p99_us` 0.22, `kv_radix.p50_us` 0.18, `kv_radix.p99_us` 0.17, `autograd_dag.p50_us` 0.23, `autograd_dag.p99_us` 0.24, `sse_stream.rate_steady` 0.30, `sse_stream.itl_p99_us` 0.23, `http_rpc.rate_steady` 0.37, `http_rpc.lat_p99_us` 0.35, `par_preproc_t1.mean_us` 0.30, `par_preproc_t4.mean_us` 0.29, `par_contended_t4.mean_us` 0.10, `warmup_curve.first5_us` 0.23, `warmup_curve.cum100_ms` 0.23 |
| `graalpy` | `dl_ffi` 0.06, `net_serve` 0.26, `parallel_scale` 0.55, `mem_gc` 0.25, `cold_warmup` 0.11 | `ffi_dispatch.mean_us` 0.04, `ffi_buffer.mean_us` 0.09, `kv_radix.p99_us` 0.32, `sse_stream.itl_p99_us` 0.34, `http_rpc.rate_steady` 0.22, `http_rpc.lat_p99_us` 0.19, `ipc_fanout.p50_us` 0.23, `ipc_fanout.p99_us` 0.17, `par_contended_t4.mean_us` 0.26, `mem_churn.rss_peak_mb` 0.28, `mem_churn.rss_steady_mb` 0.29, `mem_churn.tail1pct_us` 0.35, `mem_constrained.slowdown` 0.12, `cold_import.boot_ms` 0.14, `warmup_curve.first5_us` 0.05, `warmup_curve.cum100_ms` 0.15 |

### Thread scaling

Efficiency is T₁ / (4·T₄). It is reported and never scored, because a slow single thread improves it.

| Runtime | Private tables: T₁ docs/s | T₄ docs/s | Efficiency | Shared tables: T₁ docs/s | T₄ docs/s | Efficiency |
|---|---|---|---|---|---|---|
| `cp315` | 2199 | 2111 | 0.24 | 2820 | 2633 | 0.23 |
| `cp314` | 2221 | 2096 | 0.24 | 2667 | 2575 | 0.24 |
| `cp315-jit` | 2310 | 2174 | 0.24 | 2872 | 2802 | 0.24 |
| `cp315-lazy` | 2190 | 2094 | 0.24 | 2812 | 2677 | 0.24 |
| `cp315-mimalloc` | 2217 | 2087 | 0.24 | 2759 | 2601 | 0.24 |
| `cp315-nogc` | 2207 | 2082 | 0.24 | 2807 | 2684 | 0.24 |
| `cp315t` | 1964 | 6688 | 0.85 | 2167 | 3125 | 0.36 |
| `cp315t-gil` | 2024 | 1883 | 0.23 | 2237 | 2107 | 0.23 |
| `pypy` | 3953 | 2910 | 0.19 | 4053 | 1556 | 0.09 |
| `pypy-nojit` | 667 | 607 | 0.22 | 813 | 268 | 0.08 |
| `graalpy` | 1733 | 1717 | 0.25 | 1668 | 678 | 0.10 |

With a GIL, four threads are slightly *slower* than one, so efficiency sits near 0.25. PyPy loses more from
contention than CPython does.

### Smaller memory limits

Mean step time in a cgroup of the given size (MB), relative to no limit. One process per cell, so treat this as a map and not as a score.

| Runtime | none | 512 | 384 | 320 | 256 | 224 | 192 | 176 | 160 | 144 | 128 | 112 | 96 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `cp315` | 1.00× | 0.99× | 0.99× | 1.00× | 1.00× | 1.00× | 0.99× | 0.99× | 0.99× | 0.98× | 0.98× | 0.99× | 0.98× | OOM |
| `cp315-nogc` | 1.00× | 0.98× | 0.98× | OOM | OOM | OOM | OOM | OOM | OOM | OOM | OOM | OOM | OOM | OOM |
| `cp315t` | 1.00× | 1.00× | 0.97× | 0.97× | 0.98× | 0.98× | 0.97× | 0.97× | 0.96× | 0.96× | 0.97× | OOM | OOM | OOM |
| `pypy` | 1.00× | 0.99× | 0.99× | 0.98× | 0.98× | 0.96× | 0.98× | 0.96× | 0.97× | 0.98× | 0.97× | 0.97× | OOM | OOM |
| `graalpy` | 1.00× | 0.87× | 1.10× | 1.07× | 1.07× | 1.10× | 1.14× | 1.24× | 5.90× | 6.64× | OOM | OOM | OOM | OOM |

### Real libraries (reported, not scored)

| Real library workload | `cp315` | `cp314` | `cp315t` | `pypy` | `graalpy` |
|---|---|---|---|---|---|
| NumPy, µs | 1137 | 1188 | 1093 | UNSUPPORTED | 9254 |
| PyTorch CPU, µs | 2055 | 1970 | 1878 | UNSUPPORTED | UNSUPPORTED |
| PyTorch CUDA, µs | 5441 | 5348 | 5342 | UNSUPPORTED | UNSUPPORTED |
| aiohttp SSE, tokens/s | 51439 | 47480 | 46412 | 36493 | 16406 |
| uvicorn SSE, tokens/s | 39191 | 37181 | 37152 | 45406 | 18704 |
| msgspec RPC, requests/s | 32488 | 31072 | 46897 | UNSUPPORTED | UNSUPPORTED |
| pyzmq IPC p50, µs | 831 | 816 | 740 | 1353 | 3111 |

## 3. Where each runtime fails

### Gate 0 failures

`pypy-nojit` has the same failures as `pypy` and is left out.

| Runtime | Failed check | Exact reason |
|---|---|---|
| `cp315-lazy` | library: torch | ImportError: cannot import name 'is_custom_class' from partially initialized module 'torch._library.opaque_object' (most likely due to a circular import) (<root>/.envs/cp315/lib/python3.15/site-packages/torch/_library/opaque_object.py) (line 77) |
| `pypy` | C-API: source:full | `check_strided_on_builtin_exporters`: BufferError: Existing exports of data: object cannot be re-sized (line 55); `gc_traverse_through_native_ring`: AssertionError:  (line 65) |
| `pypy` | C-API: source:abi3 | `check_strided_on_builtin_exporters`: BufferError: Existing exports of data: object cannot be re-sized (line 55); `gc_traverse_through_native_ring`: AssertionError:  (line 65) |
| `pypy` | C-API: binary:abi3(built for CPython 3.12+) | exit 1: ImportError: <root>/.build/xabi/pypy312-pp81-x86_64-linux-gnu-abi3-b12a894b6e68d440/_pbext_abi3.abi3.so: undefined symbol: PyCriticalSection_End |
| `pypy` | library: numpy | ../numpy/_core/src/common/pythoncapi-compat/pythoncapi_compat.h:150:29: error: static declaration of ‘PyFrame_GetCode’ follows non-static declaration |
| `pypy` | library: msgspec | src/msgspec/_core.c:275:22: error: ‘PyLongObject’ has no member named ‘long_value’ |
| `pypy` | library: uvloop | uvloop/includes/compat.h:75:12: error: implicit declaration of function ‘PyContext_CopyCurrent’; did you mean ‘Context_CopyCurrent’? [-Wimplicit-function-declaration] |
| `pypy` | library: torch | ERROR: No matching distribution found for torch==2.14.1+cu126 |
| `graalpy` | semantics: `signal_interrupts_hot_loop` | exit 1: com.oracle.truffle.api.frame.FrameSlotTypeException: Frame slot kind Long expected, but got Illegal at frame slot index 0. |
| `graalpy` | semantics: `float_edge` | AssertionError:  (line 51) |
| `graalpy` | semantics: `str_methods` | AssertionError:  (line 79) |
| `graalpy` | semantics: `memoryview` | AssertionError: <class 'BufferError'> not raised (line 94) |
| `graalpy` | semantics: `buffer_from_python_class` | TypeError: memoryview: a bytes-like object is required, not 'B' (line 108) |
| `graalpy` | C-API: source:full | `buffer_protocol`: IndexError: invalid buffer access (line 40) |
| `graalpy` | C-API: source:abi3 | `buffer_protocol`: IndexError: invalid buffer access (line 40) |
| `graalpy` | C-API: binary:abi3(built for CPython 3.12+) | exit 1: ImportError: cannot load <root>/.build/xabi/graalpy253-313-native-x86_64-linux-abi3-b12a894b6e68d440/_pbext_abi3.so: <root>/.build/xabi/graalpy253-313-native-x86_64-linux-abi3-b12a894b6e68d440/_pbext_abi3.so: undefined symbol: _Py_NoneStruct |
| `graalpy` | library: msgspec | AttributeError: module 'abc' has no attribute '_abc_init' (line 27) |
| `graalpy` | library: cryptography | error: failed to run custom build command for `cryptography-cffi v0.51.1 (<root>/.envs/tmp/pip-install-fx1afutx/cryptography_33e7b370712c4aa89b4b3b9676314348/src/rust/cryptography-cffi)` |
| `graalpy` | library: torch | ERROR: No matching distribution found for torch==2.14.1+cu126 |

Only the current release of each library was tried, plus whatever patched version GraalPy's package index offers. An older
NumPy might build on PyPy; that was not tested.
Free-threaded CPython cannot load an `abi3` binary, by design. It loads the `abi3t` one, so it passes.

### Bottlenecks

- **CPython with GIL.** Parallelism: four threads deliver 2111 docs/s against 2199 on one. A full cycle collection over
  200k live objects shows up as a p99.9 step of 44 ms. Turning the collector off cuts that to 0.9 ms, and then
  memory peaks at 977 MB and the 144 MB run is killed.
  In `http_rpc` the default allocator takes 64,653 page faults, mimalloc 347, and mimalloc serves 1.27× the requests.
- **CPython free-threaded.** 0.90× on the scheduler p50 even with the GIL switched back on, so the cost comes from the build and not from
  threads. 525 bytes per live object against 430. Long collections are more frequent: the slowest-1% mean is 5.4 times CPython's while p99.9 is about the same.
  Shared data limits scaling to 0.36 efficiency, against 0.85 on private data.
- **CPython JIT.** 0.77× the instructions on `sched_step`, but `autograd_dag` (1.01×) and `sse_stream` (0.97×) do not benefit.
- **Lazy imports.** 1.62× on `cold_import`, paid back at first use (0.78× on the first five iterations), and `import torch` breaks.
- **PyPy.** 1102 ns per native call against 106. Compilation makes the first iterations slow (0.19×) and keeps tails long: inter-token p99 is 0.45× although
  throughput is 1.13×. Its collector is the best here: p99.9 is 1.5 ms and a live object takes 302 bytes, at 1.5× the peak RSS.
- **GraalPy.** The weakest baseline outside pure computation: 2493 ns per native call, 3.3 s to the first answer, 379 MB peak RSS,
  and 8.4× slower at 144 MB. Its scheduler p50 beats CPython (1.69×), its p99 does not (0.56×).

**The open niche:** no runtime combines CPython's FFI cost and start-up time with PyPy's scheduling speed, and none combines
free-threaded scaling on *shared* data with short collection pauses.

## 4. Orthogonality

Spearman rank correlation over runtimes. A benchmark's value is the geometric mean of its scored ratios, and a DNF ranks last.
Rank correlation can only show that two benchmarks *order these runtimes* alike. It cannot show that they measure the same thing.
So each pair above 0.85 is also checked against the one-switch experiments: does any single change move one benchmark and not the other?

- `one moves`: one benchmark moves beyond the benchmark-level noise floor (16%); the other does not, or moves the other way.
- `size only`: both move the same way by clearly different amounts. This is weaker evidence.
- `none`: no switch tells them apart.

### All 11 configurations

|  | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| A `dl_ffi` | 1.00 |  |  |  |  |  |
| B `dl_control` | 0.52 | 1.00 |  |  |  |  |
| C `net_serve` | 0.38 | 0.10 | 1.00 |  |  |  |
| D `parallel_scale` | 0.33 | 0.66 | 0.26 | 1.00 |  |  |
| E `mem_gc` | 0.03 | 0.23 | -0.26 | 0.06 | 1.00 |  |
| F `cold_warmup` | 0.73 | 0.50 | 0.60 | 0.34 | 0.06 | 1.00 |

|  | A | B | C | D | E | F | G | H | I | J | K | L | M | N | O |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A `ffi_dispatch` | 1.00 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B `ffi_buffer` | 0.84 | 1.00 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C `sched_step` | 0.33 | 0.16 | 1.00 |  |  |  |  |  |  |  |  |  |  |  |  |
| D `kv_radix` | 0.57 | 0.32 | 0.57 | 1.00 |  |  |  |  |  |  |  |  |  |  |  |
| E `autograd_dag` | 0.19 | -0.06 | 0.76 | 0.57 | 1.00 |  |  |  |  |  |  |  |  |  |  |
| F `sse_stream` | 0.72 | 0.56 | 0.10 | 0.56 | 0.16 | 1.00 |  |  |  |  |  |  |  |  |  |
| G `http_rpc` | 0.44 | 0.43 | -0.14 | 0.33 | -0.22 | 0.72 | 1.00 |  |  |  |  |  |  |  |  |
| H `ipc_fanout` | 0.77 | 0.57 | 0.04 | 0.56 | 0.19 | **0.87** | 0.45 | 1.00 |  |  |  |  |  |  |  |
| I `par_preproc_t1` | 0.57 | 0.60 | 0.73 | 0.70 | 0.50 | 0.32 | 0.17 | 0.36 | 1.00 |  |  |  |  |  |  |
| J `par_preproc_t4` | 0.43 | 0.45 | 0.43 | 0.66 | 0.26 | 0.29 | 0.31 | 0.18 | 0.57 | 1.00 |  |  |  |  |  |
| K `par_contended_t4` | 0.72 | 0.66 | -0.01 | 0.56 | 0.10 | 0.67 | 0.55 | 0.64 | 0.26 | 0.61 | 1.00 |  |  |  |  |
| L `mem_churn` | 0.20 | 0.04 | 0.23 | 0.29 | 0.28 | -0.11 | -0.31 | 0.12 | 0.41 | 0.16 | -0.13 | 1.00 |  |  |  |
| M `mem_constrained` | 0.17 | -0.03 | 0.34 | 0.71 | 0.13 | 0.30 | 0.29 | 0.26 | 0.38 | 0.61 | 0.20 | 0.12 | 1.00 |  |  |
| N `cold_import` | 0.74 | 0.62 | -0.08 | 0.47 | 0.08 | **0.87** | 0.45 | **0.97** | 0.28 | 0.14 | 0.67 | 0.08 | 0.15 | 1.00 |  |
| O `warmup_curve` | **0.85** | 0.74 | 0.16 | 0.42 | 0.10 | 0.84 | 0.73 | 0.69 | 0.41 | 0.38 | 0.67 | 0.07 | 0.08 | 0.69 | 1.00 |

0 of 15 axis pairs and 4 of 105 benchmark pairs are above 0.85. The mean |r| across axes is 0.38.

| Pair | r | 95% CI | Told apart? | Best one-switch experiment (effect on first vs second) |
|---|---|---|---|---|
| `ipc_fanout` ~ `cold_import` | +0.97 | [0.85, 1.00] | one moves | JIT (PyPy): 1.65× vs 0.87× |
| `sse_stream` ~ `cold_import` | +0.87 | [0.59, 0.98] | one moves | JIT (PyPy): 2.68× vs 0.87× |
| `ffi_dispatch` ~ `warmup_curve` | +0.85 | [0.43, 0.99] | none | lazy imports: 0.97× vs 0.87× |
| `sse_stream` ~ `ipc_fanout` (same axis) | +0.87 | [0.53, 0.97] | size only | JIT (PyPy): 2.68× vs 1.65× |

### One configuration per engine (n = 5)

The configurations above are not independent: most are CPython variants. Using only `cp314`, `cp315`, `cp315t`, `pypy`, `graalpy`:

|  | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| A `dl_ffi` | 1.00 |  |  |  |  |  |
| B `dl_control` | 0.30 | 1.00 |  |  |  |  |
| C `net_serve` | 0.60 | 0.10 | 1.00 |  |  |  |
| D `parallel_scale` | 0.10 | 0.40 | 0.70 | 1.00 |  |  |
| E `mem_gc` | 0.30 | **1.00** | 0.10 | 0.40 | 1.00 |  |
| F `cold_warmup` | **0.90** | 0.40 | 0.70 | 0.20 | 0.40 | 1.00 |

2 of 15 axis pairs and 19 of 105 benchmark pairs are above the threshold. For five *unrelated* rankings, 8.3% of pairs would be,
which is 1.2 axis pairs and 8.8 benchmark pairs. The benchmark count is about twice that, so some of the overlap is real: runtimes without
CPython's object layout lose on the C boundary, on I/O glue and at start-up all at once.

| Pair | r | 95% CI | Told apart? | Best one-switch experiment (effect on first vs second) |
|---|---|---|---|---|
| `dl_control` ~ `mem_gc` (axes) | +1.00 | [1.00, 1.00] | one moves | free-threaded build: 0.91× vs 0.79× |
| `dl_ffi` ~ `cold_warmup` (axes) | +0.90 | [0.11, 1.00] | one moves | JIT (PyPy): 1.47× vs 1.09× |
| `ffi_dispatch` ~ `ipc_fanout` | +1.00 | [1.00, 1.00] | size only | JIT (PyPy): 1.29× vs 1.65× |
| `ffi_dispatch` ~ `cold_import` | +1.00 | [1.00, 1.00] | one moves | lazy imports: 0.97× vs 1.62× |
| `kv_radix` ~ `mem_constrained` | +1.00 | [1.00, 1.00] | one moves | JIT (PyPy): 5.86× vs 1.03× |
| `sse_stream` ~ `warmup_curve` | +1.00 | [1.00, 1.00] | size only | JIT (PyPy): 2.68× vs 1.36× |
| `ipc_fanout` ~ `cold_import` | +1.00 | [1.00, 1.00] | one moves | JIT (PyPy): 1.65× vs 0.87× |
| `ffi_dispatch` ~ `sse_stream` | +0.90 | [0.11, 1.00] | size only | JIT (PyPy): 1.29× vs 2.68× |
| `ffi_dispatch` ~ `warmup_curve` | +0.90 | [0.11, 1.00] | none | lazy imports: 0.97× vs 0.87× |
| `kv_radix` ~ `mem_churn` | +0.90 | [0.11, 1.00] | one moves | free-threaded build: 0.88× vs 0.62× |
| `sse_stream` ~ `par_contended_t4` | +0.90 | [0.11, 1.00] | one moves | GIL removed: 1.02× vs 1.48× |
| `sse_stream` ~ `cold_import` | +0.90 | [0.11, 1.00] | one moves | JIT (PyPy): 2.68× vs 0.87× |
| `http_rpc` ~ `par_preproc_t4` | +0.90 | [0.11, 1.00] | one moves | GIL removed: 0.98× vs 3.55× |
| `http_rpc` ~ `par_contended_t4` | +0.90 | [0.11, 1.00] | one moves | GIL removed: 0.98× vs 1.48× |
| `ipc_fanout` ~ `warmup_curve` | +0.90 | [0.11, 1.00] | one moves | lazy imports: 1.03× vs 0.87× |
| `par_preproc_t1` ~ `mem_churn` | +0.90 | [0.11, 1.00] | one moves | free-threaded build: 0.92× vs 0.62× |
| `par_contended_t4` ~ `warmup_curve` | +0.90 | [0.11, 1.00] | one moves | GIL removed: 1.48× vs 1.03× |
| `sched_step` ~ `autograd_dag` (same axis) | +0.90 | [0.11, 1.00] | one moves | cycle GC off: 0.95× vs 1.13× |
| `sse_stream` ~ `ipc_fanout` (same axis) | +0.90 | [0.11, 1.00] | size only | JIT (PyPy): 2.68× vs 1.65× |
| `mem_churn` ~ `mem_constrained` (same axis) | +0.90 | [0.11, 1.00] | one moves | JIT (PyPy): 1.65× vs 1.03× |
| `cold_import` ~ `warmup_curve` (same axis) | +0.90 | [0.11, 1.00] | one moves | lazy imports: 1.62× vs 0.87× |

### What was done about each overlap

| Item | Decision | Reason |
|---|---|---|
| `warm_import` | **Pruned** from scoring, still reported | Ranks runtimes like `cold_import`: r = 0.99 |
| `par_contended_t1` | **Pruned** from scoring, still reported | The same work as `par_preproc_t1` on one thread: r = 0.83 |
| `par_preproc`, `par_contended` | **Redesigned** | One uses thread-private tables, the other shared ones, so they now separate raw parallelism from contention |
| Thread scaling | **Redesigned** | T₁ and T₄ now use the same CPU set; before, SMT siblings distorted T₁ |
| `mem_constrained` | **Redesigned** | Scored as slowdown against the runtime's own unlimited run; raw time only repeated CPU speed |
| `mem_churn` pauses | **Redesigned** | The slowest-1% mean was added, because p99.9 alone hid how often pauses occur |
| `ipc_fanout` ~ `cold_import`, `sse_stream` ~ `cold_import` | **Kept**, justified | PyPy's JIT speeds up the first of each pair and slows down `cold_import`; lazy imports move only `cold_import` |
| `sse_stream` ~ `ipc_fanout` | **Kept**, weaker case | Same axis, so no axis is counted twice. Told apart by size only |
| `ffi_dispatch` ~ `warmup_curve` | **Kept**, not resolved | See below |
| `dl_control` ~ `mem_gc` (five engines) | **Kept**, justified | The correlation is 0.23 over all configurations; the free-threaded build and disabling the GC move them differently |
| `dl_ffi` ~ `cold_warmup` (five engines) | **Kept**, justified with caution | 0.73 over all configurations, the highest axis correlation; the evidence is one PyPy switch |

**The unresolved pair.** `ffi_dispatch` times native calls after warm-up, and `warmup_curve` times pure-Python code before warm-up. The code
paths differ, but the runtimes rank almost the same on both, and no switch I have separates them. The justification is
therefore the mechanism and not data. Rerun the audit once a candidate improves only one of the two; if they still move together, prune one.

## 5. How far to trust the numbers

**Repeatability.** 214 of 285 scored metrics have a CV of at most 5%. Of the 71 that do not, 53 are p99 or p99.9 latencies. They are listed per runtime in
`baselines.json` under `noisy_metrics`.

**Noise floor.** A second full run of `cp315`, made after all the others, gave these axis scores against the first run. All should be 1.00:

| `dl_ffi` | `dl_control` | `net_serve` | `parallel_scale` | `mem_gc` | `cold_warmup` |
|---|---|---|---|---|---|
| 1.063 | 0.945 | 0.928 | 0.958 | 0.987 | 0.974 |

The confidence intervals inside a run miss this drift. The largest change, 7.7%, is therefore used as the smallest difference that counts, both for the asterisks
and for Pareto dominance. It rests on one repeat, so the true floor could be higher. Scores beyond it, by variant: `cp314`: `dl_control` 0.93, `net_serve` 0.93, `cold_warmup` 0.92; `cp315-jit`: `dl_control` 1.08; `cp315-lazy`: `cold_warmup` 1.19; `cp315-mimalloc`: none.

**Quick mode** is for the inner loop only. The target was about 60 s per runtime.

| Runtime | Quick run time | Gate, quick | Gate, full | Largest axis difference from full mode | DNF in quick mode |
|---|---|---|---|---|---|
| `cp315` | 31 s | PASS | PASS | – | – |
| `cp314` | 30 s | PASS | PASS | 14% (`net_serve`) | – |
| `cp315-jit` | 31 s | PASS | PASS | 8% (`net_serve`) | – |
| `cp315-lazy` | 28 s | PASS | FAIL | 10% (`dl_control`) | – |
| `cp315-mimalloc` | 30 s | PASS | PASS | 12% (`dl_control`) | – |
| `cp315-nogc` | 27 s | PASS | PASS | 9% (`dl_control`) | `mem_gc` |
| `cp315t` | 31 s | PASS | PASS | 4% (`dl_control`) | – |
| `cp315t-gil` | 34 s | PASS | PASS | 10% (`dl_control`) | – |
| `pypy` | 34 s | FAIL | FAIL | 24% (`net_serve`) | – |
| `pypy-nojit` | 67 s | FAIL | FAIL | 19% (`mem_gc`) | – |
| `graalpy` | 90 s | FAIL | FAIL | 27% (`parallel_scale`) | – |

Over the target: `pypy-nojit` (67 s), `graalpy` (90 s). Quick mode skips the library gate and the real-library workloads, so a runtime can pass its
gate there and still fail in full mode. One to three processes per benchmark are also few: in quick mode, only differences well above 15% mean something
for CPython builds, and the JIT engines (PyPy, GraalPy) probably have not fully warmed up. Always confirm with full mode.

**Not covered**

- One machine, four cores, one NUMA node. Scaling beyond four threads is unknown.
- `cold_import` uses a warm page cache, because dropping it needs root.
- Code running as the same user can tamper with the harness. `SPEC.md` section 4 describes the isolation an autonomous loop needs.
- PyPy implements Python 3.12, GraalPy 3.13, CPython 3.14 and 3.15. The workloads use only syntax that all of them support.
