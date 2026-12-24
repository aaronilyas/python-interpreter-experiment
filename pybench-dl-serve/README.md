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
