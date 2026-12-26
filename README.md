# pybench-dl-serve

A benchmark and verification harness for Python interpreters that host
deep-learning frameworks and LLM inference servers. It scores a runtime on six
competing axes behind a hard compatibility gate.

- [SPEC.md](SPEC.md): what is measured, why, and how cheating is prevented
- [results/ORTHOGONALITY_REPORT.md](results/ORTHOGONALITY_REPORT.md): baseline results and the overlap audit
- `results/baselines.json`, `results/BENCHMARKS.csv`: the same data for machines

## Test an interpreter

```sh
# inner loop, about a minute
python3 run_bench.py --interpreter /path/to/python --mode quick --output /tmp/new.json

# phase gate: 6-25 minutes, runs the full compatibility gate and real libraries
python3 run_bench.py --interpreter /path/to/python --mode full --output /tmp/new.json

# compare with the recorded baselines (same mode only)
python3 analysis/compare.py results/full/*.json /tmp/new.json      # results/quick/*.json for quick runs
```

`--interpreter` also takes a name from `harness/runtimes.json`. Useful flags:

| Flag | Effect |
|---|---|
| `--iarg=-X --iarg=gil=1`, `--ienv K=V` | interpreter arguments and environment |
| `--suite dl_ffi,mem_gc`, `--bench sched_step` | run part of the suite |
| `--gate-only`, `--strict` | only the gate; stop when the gate fails |
| `--seed random` | an unseen input stream, to catch overfitting |

A candidate is better only if it **passes the gate, breaks no floor and is not
dominated**. Differences inside the noise floor that `compare.py` prints do not count.

## Set up

Needs Linux, gcc, a host `python3`, and `systemd-run --user` for the memory-limited
benchmark. No root.

```sh
# downloads runtimes and libraries into .envs (about 20 GB)
for n in cp315 cp315t cp314 pypy graalpy; do python3 harness/provision.py --only $n; done
python3 -m harness.selftest --output results/selftest.json
sh harness/run_baselines.sh                        # about 2.5 h, regenerates the raw results
```

Interpreters are pinned by checksum. Libraries are not, apart from PyTorch: pip takes
the current release. The versions used for the recorded baselines are in
`results/provision.*.json`.

Then rebuild the summaries:

```sh
python3 analysis/compare.py results/full/*.json --json results/baselines.json --csv results/BENCHMARKS.csv
python3 analysis/orthogonality.py results/full/*.json --json results/orthogonality.json
python3 analysis/report.py
```

## Rules for automated loops

1. **Do not edit `harness/`, `workloads/` or `compat/`** while optimising. Their hash is
   stored in every result, and `compare.py` refuses to mix versions. After any edit,
   all baselines have to be rerun. `analysis/` is not hashed.
2. Run candidates as another user or in a container, with this directory read-only.
3. Confirm every quick-mode win in full mode. Quick mode skips the library gate.
4. Leave the machine idle. The harness detects other processes but cannot remove them.

## `xla1080` Multi-Runtime Integration Benchmark (`analysis/`)

[`analysis/bench_xla1080_runtimes.py`](analysis/bench_xla1080_runtimes.py) is an unhashed
integration script (leaving `harness/`, `workloads/`, and `compat/` untouched) that benchmarks
the [`xla1080`](../XLA-and-Deep-Learning-Library-for-1080-Python) PyO3 extension across the
Gate-0-passing CPython runtimes in `.envs/` (`cp314`, `cp315`, `cp315-jit`, `cp315-mimalloc`,
and `cp315t`; `pypy` and `graalpy` are skipped after failing Gate 0).

It runs each runtime **serially** (one GPU process at a time) and enforces an adoption gate vs
`cp314` (`> 8%` speedup on host-bound tokenization/collation or training pipeline, `<= 0.5 MiB`
CUDA VRAM delta, and `< 64 MiB` extra host `VmHWM` RSS):

```sh
python3 analysis/bench_xla1080_runtimes.py --wheel-dir /path/to/xla1080_wheels --out /tmp/xla1080_runtimes.json
```

### Recorded GTX 1080 (`sm_61`, 8 GiB VRAM) Results (`134.1M` `AdamW8Bit` + `AdamW8BitCpuOffload`)

| Runtime | GIL | 134M `train_step` (wall−gpu) | 4-Thread Host Tokenization | CUDA VRAM Δ vs `cp314` | Peak `VmHWM` (Δ vs `cp314`) | Adoption Gate |
|---|---|---:|---:|---:|---:|---|
| `cp314` | ON | `283.68 ms` (`7.1 µs`) | `62.46 b/s` (`16.0 ms/b`) | `0.00 MiB` (`820.00 MiB`) | `702.0 MiB` (`+0.0 MiB`) | Baseline |
| `cp315` | ON | `284.02 ms` (`8.0 µs`) | `68.47 b/s` (`+9.6%`) | `+0.19 MiB` | `701.4 MiB` (`-0.6 MiB`) | PASS |
| `cp315-jit` (`PYTHON_JIT=1`) | ON | `283.91 ms` (`7.8 µs`) | `73.56 b/s` (`+17.8%`) | `+0.00 MiB` | `702.8 MiB` (`+0.8 MiB`) | PASS |
| `cp315-mimalloc` | ON | `284.10 ms` (`8.2 µs`) | `68.07 b/s` (`+9.0%`) | `+1.19 MiB` | `707.3 MiB` (`+5.3 MiB`) | FAIL (VRAM noise > 0.5 MiB) |
| **`cp315t` (free-threaded)** | **OFF** | `283.85 ms` (`8.3 µs`) | **`223.90 b/s` (`+258.4%` / `3.58x`)** | **`+0.00 MiB`** | **`714.2 MiB` (`+12.1 MiB`)** | **PASS (Recommended)** |
